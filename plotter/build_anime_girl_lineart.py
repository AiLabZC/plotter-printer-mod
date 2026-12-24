#!/usr/bin/env python3
"""
动漫插画 -> 写字机真单线线稿 (PNG + SVG + 零翘尾 Vyper G-code + 0.5mm 实笔预览)
结合：
  1. 多通道 DoG + 暗区亮线提取 + RGB 色彩梯度边界 -> 零黑块、零阴影、像素级忠实原画的纯黑白线稿
  2. Zhang-Suen 1像素真单线中心骨架细化 + 8-邻域切向连续追踪 + 顺滑支路合并 + TSP 路径排序
  3. 自动加载 brush_profile.json（v6 零翘尾回锋卸弹簧 + 床面微斜 Z 补偿 + M400 干脆落提笔）
"""

import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, gaussian_filter, label, sobel

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import brush_dynamics as bd
import vyper_plotter as vp
from build_deepseek_chan import (
    merge_nearby_chains,
    skeleton_to_polylines,
    smooth_chaikin,
    sort_polylines_tsp,
    zhang_suen_thinning,
)

Polyline = np.ndarray


def extract_clean_anime_lineart(src_path: Path, target_w: int = 1050) -> np.ndarray:
    """多通道提取纯黑白动漫线稿（去色块、去暗部实心黑块、保留黑底金色纹饰与精致五官）"""
    im = Image.open(src_path).convert("RGB")
    w0, h0 = im.size
    target_h = int(round(h0 * target_w / w0))
    im_r = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    rgb = np.asarray(im_r, dtype=np.float32)

    L = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    L_s1 = gaussian_filter(L, sigma=0.7)
    L_bg = gaussian_filter(L, sigma=2.6)
    L_bg_wide = gaussian_filter(L, sigma=5.0)

    dark_trough = L_bg - L_s1
    bright_ridge = L_s1 - L_bg
    on_dark = L_bg_wide < 92.0

    gx = np.sqrt(
        sobel(gaussian_filter(rgb[:, :, 0], 0.8), axis=1) ** 2
        + sobel(gaussian_filter(rgb[:, :, 1], 0.8), axis=1) ** 2
        + sobel(gaussian_filter(rgb[:, :, 2], 0.8), axis=1) ** 2
    )
    gy = np.sqrt(
        sobel(gaussian_filter(rgb[:, :, 0], 0.8), axis=0) ** 2
        + sobel(gaussian_filter(rgb[:, :, 1], 0.8), axis=0) ** 2
        + sobel(gaussian_filter(rgb[:, :, 2], 0.8), axis=0) ** 2
    )
    grad = np.hypot(gx, gy) / 4.0

    mask_dark = (dark_trough > 18.0) & (L_s1 < 228.0)
    mask_gold_on_dark = (bright_ridge > 18.0) & on_dark
    mask_edge = grad > 54.0
    combined = mask_dark | mask_gold_on_dark | mask_edge

    # 滤除极小孤立噪点（< 12 px），同时保留眼睛高光与细小花纹
    lbl, _ = label(combined)
    counts = np.bincount(lbl.ravel())
    keep = counts >= 12
    keep[0] = False
    return keep[lbl]


def write_svg(polylines: List[Polyline], width_mm: float, height_mm: float, x0: float, y0: float, out_svg: Path):
    """导出标准 1:1 毫米单位真单线 SVG"""
    parts = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm:.2f}mm" height="{height_mm:.2f}mm" '
        f'viewBox="0 0 {width_mm:.2f} {height_mm:.2f}">',
        f'  <g fill="none" stroke="#111111" stroke-width="0.35" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for p in polylines:
        if len(p) < 2:
            continue
        # SVG Y 向下
        cmds = [f"M {p[0,0]-x0:.2f} {height_mm-(p[0,1]-y0):.2f}"]
        for pt in p[1:]:
            cmds.append(f"L {pt[0]-x0:.2f} {height_mm-(pt[1]-y0):.2f}")
        parts.append(f'    <path d="{" ".join(cmds)}"/>')
    parts.extend(["  </g>", "</svg>"])
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def polylines_to_zerohook_gcode(
    polylines: List[Polyline],
    draw_speed: float = 2200.0,
    travel_speed: float = 4800.0,
    home_xy_first: bool = True,
) -> Tuple[List[str], dict]:
    """使用 brush_profile.json 生成零翘尾、床面微斜补偿、无抖动高速写字机 G-code"""
    prof = bd.load_brush_profile()
    bp = prof["bed_plane"]
    gp = prof["gel_pen_pressure"]
    uh = prof["zero_hook_unload"]

    ref_x = float(bp.get("ref_x", 133.0))
    ref_y = float(bp.get("ref_y", 146.0))
    z_touch_ref = float(bp.get("z_touch_ref", -13.73))
    sx_slope = float(bp.get("slope_x_per_mm", -0.0004))
    sy_slope = float(bp.get("slope_y_per_mm", -0.0028))
    z_med_off = float(gp.get("z_med_offset", -0.17))
    z_min = float(gp.get("z_min_clamp", -14.55))
    z_lift_clear = float(gp.get("z_lift_clear", 3.0))
    z_speed = float(gp.get("feed_z", 800.0))

    reb_mm = float(uh.get("rebound_mm", 0.22))
    ycancel = float(uh.get("y_cancel_mm", -0.08))
    unload_off = float(uh.get("unload_z_offset", 0.05))
    unload_feed = float(uh.get("unload_feed", 900.0))

    def _zt(x: float, y: float) -> float:
        return z_touch_ref + sx_slope * (x - ref_x) + sy_slope * (y - ref_y)

    def _zd(x: float, y: float) -> float:
        return max(z_min, _zt(x, y) + z_med_off)

    lines = [
        "; Anime Girl Single-Line Plotter G-code (v6 Zero-Hook + Bed Plane Comp)",
        "G21", "G90", "M211 S0", "M201 X1000 Y800 Z150",
    ]
    if home_xy_first:
        lines.extend(["G91", "G0 Z6.00 F600", "G90", "G28 X Y", "M211 S0"])
    lines.append(f"G0 Z8.00 F{z_speed:.0f}")

    draw_dist = 0.0
    travel_dist = 0.0
    cur_x, cur_y = 20.0, 20.0

    for p in polylines:
        if len(p) < 2:
            continue
        sx, sy = float(p[0, 0]), float(p[0, 1])
        jump = math.hypot(sx - cur_x, sy - cur_y)
        travel_dist += jump
        z_s = _zd(sx, sy)
        z_lift = round(_zt(sx, sy) + (z_lift_clear if jump <= 25.0 else z_lift_clear + 0.8), 2)

        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{travel_speed:.0f}")
        lines.append(f"G1 Z{z_s:.3f} F{z_speed:.0f}")
        last_z = z_s
        px, py = sx, sy
        prev_px, prev_py = sx, sy

        for pt in p[1:]:
            fx, fy = float(pt[0]), float(pt[1])
            draw_dist += math.hypot(fx - px, fy - py)
            z_cur = _zd(fx, fy)
            if abs(z_cur - last_z) > 0.04:
                lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_cur:.3f} F{draw_speed:.0f}")
                last_z = z_cur
            else:
                lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{draw_speed:.0f}")
            prev_px, prev_py = px, py
            px, py = fx, fy

        # 轻巧回锋卸弹簧（仅当弹簧有一定压缩时执行，防长/短横画末端上翘）
        z_ul = _zt(px, py) + unload_off
        if last_z < z_ul - 0.05:
            dx, dy = px - prev_px, py - prev_py
            L = math.hypot(dx, dy)
            if L > 1e-4:
                rx = px - reb_mm * (dx / L)
                ry = py - reb_mm * (dy / L) + ycancel
            else:
                rx, ry = px, py + ycancel
            lines.append(f"G1 X{rx:.3f} Y{ry:.3f} Z{z_ul:.3f} F{unload_feed:.0f}")

        lines.append(f"G0 Z{z_lift:.2f} F{z_speed:.0f}")
        cur_x, cur_y = px, py

    lines.extend(["G0 Z10.00 F960", "G0 X20.00 Y200.00 F4500", "M400", "M300 S1200 P150"])
    est_sec = (draw_dist / draw_speed + travel_dist / travel_speed) * 60.0 + len(polylines) * 0.28
    return lines, {
        "strokes": len(polylines),
        "draw_mm": draw_dist,
        "travel_mm": travel_dist,
        "lines": len(lines),
        "est_sec": est_sec,
    }


def main():
    src = Path("/Users/link/.gemini/antigravity/brain/12680325-3f2d-4458-b398-f71d87f40ee8/.user_uploaded/media_1798013623544_ef4c8f03.webp")
    out_dir = Path("/Users/link/Downloads/打印机/plotter")

    # 1. 提取高分辨率纯黑白线稿 PNG (1350px 宽，保留睫毛/瞳孔/五官/小雏菊花瓣之间的清晰留白！)
    bw = extract_clean_anime_lineart(src, target_w=1350)
    out_png_lineart = out_dir / "anime_girl_lineart.png"
    Image.fromarray(np.where(bw, 0, 255).astype(np.uint8)).save(out_png_lineart)
    print(f"[1/4 线稿提取完成] {out_png_lineart} ({bw.shape[1]}x{bw.shape[0]}, 墨线 {int(bw.sum())} px)")

    # 2. 直接 Zhang-Suen 细化（不做 binary_closing 避免细密发丝/花瓣/睫毛粘连出横桥！）
    skel = zhang_suen_thinning(bw)
    raw_paths = skeleton_to_polylines(skel)
    print(f"[2/4 单线骨架完成] 1px 骨架 {int(skel.sum())} px -> 原始折线 {len(raw_paths)} 条")

    # 3. 映射到 Vyper A4 竖放安全版心（X ∈ [24, 186], Y ∈ [18, 224]，高约 204mm，居中优雅留白！）
    all_px = np.vstack([np.asarray(p, dtype=float) for p in raw_paths if len(p) >= 2])
    px_min, py_min = float(all_px[:, 0].min()), float(all_px[:, 1].min())
    px_max, py_max = float(all_px[:, 0].max()), float(all_px[:, 1].max())
    pw, ph = px_max - px_min, py_max - py_min

    box_x0, box_x1 = 24.0, 186.0
    box_y0, box_y1 = 18.0, 224.0
    scale = min((box_x1 - box_x0) / pw, (box_y1 - box_y0) / ph)
    draw_w, draw_h = pw * scale, ph * scale
    ox = box_x0 + (box_x1 - box_x0 - draw_w) * 0.5
    oy = box_y0 + (box_y1 - box_y0 - draw_h) * 0.5

    mm_polys: List[Polyline] = []
    for p in raw_paths:
        if len(p) < 2:
            continue
        arr = np.asarray(p, dtype=float)
        x_mm = ox + (arr[:, 0] - px_min) * scale
        y_mm = oy + (py_max - arr[:, 1]) * scale
        poly = np.column_stack([x_mm, y_mm])
        seg_len = float(np.sum(np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))))
        if seg_len < 0.25:
            continue
        poly = vp.simplify_polyline(poly, 0.09)
        if len(poly) >= 2:
            mm_polys.append(poly)

    merged = merge_nearby_chains(mm_polys, max_gap_mm=0.45, max_angle_deg=55.0)
    clean_polys: List[Polyline] = []
    for p in merged:
        seg_len = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
        if seg_len < 0.30:
            continue
        q = smooth_chaikin(p, iters=1)
        q = vp.simplify_polyline(q, 0.08)
        if len(q) >= 2:
            clean_polys.append(q)

    ordered = sort_polylines_tsp(clean_polys, start_xy=(ox, oy + draw_h))
    pts = np.vstack(ordered)
    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
    print(f"[3/4 矢量化完成] {len(ordered)} 条平滑单线笔画 | 画幅 {max_x-min_x:.1f} × {max_y-min_y:.1f} mm | X=[{min_x:.1f},{max_x:.1f}], Y=[{min_y:.1f},{max_y:.1f}]")

    # 导出 SVG
    out_svg = out_dir / "anime_girl_lineart.svg"
    write_svg(ordered, max_x - min_x + 4.0, max_y - min_y + 4.0, min_x - 2.0, min_y - 2.0, out_svg)

    # 导出零翘尾 G-code
    gcode, stats = polylines_to_zerohook_gcode(ordered, draw_speed=2200.0, travel_speed=4800.0, home_xy_first=True)
    out_gcode = out_dir / "anime_girl_lineart.gcode"
    out_gcode.write_text("\n".join(gcode) + "\n", encoding="utf-8")
    print(
        f"[4/4 G-code 完成] {out_gcode} | {stats['strokes']} 笔 | {stats['lines']} 行 | "
        f"绘线总长 {stats['draw_mm']/1000:.2f} m | 预计约 {stats['est_sec']/60:.1f} 分钟"
    )

    # 生成模拟 0.5mm 中性笔落笔预览图（全图 + 脸部/上半身放大检视图！）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})
    # Full sheet preview
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 210, 245, facecolor="#ffffff", edgecolor="#222222", linewidth=1.4, zorder=1))
    for p in ordered:
        ax.plot(p[:, 0], p[:, 1], color="#18181f", linewidth=0.85, solid_capstyle="round", alpha=0.95, zorder=3)
    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 250)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Vyper Single-Line Plotter Preview ({max_x-min_x:.0f}×{max_y-min_y:.0f} mm)\n"
        f"{stats['strokes']} strokes | Draw {stats['draw_mm']/1000:.2f}m | Est ~{stats['est_sec']/60:.1f} min",
        fontsize=10, fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.25)

    # Upper-body & face macro zoom (verify eyes/hair/book/corset cleanliness!)
    ax2 = axes[1]
    ax2.set_facecolor("#ffffff")
    for p in ordered:
        ax2.plot(p[:, 0], p[:, 1], color="#18181f", linewidth=1.35, solid_capstyle="round", alpha=0.95)
    ax2.set_xlim(min_x + (max_x - min_x) * 0.12, max_x - (max_x - min_x) * 0.08)
    ax2.set_ylim(min_y + (max_y - min_y) * 0.48, max_y + 2.0)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_title("Face & Upper Body Single-Line Detail Check", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.25)

    plt.tight_layout()
    out_prev = out_dir / "preview_anime_girl_plotter.png"
    plt.savefig(out_prev, dpi=160)
    plt.close(fig)
    print(f"[预览图完成] {out_prev}")


if __name__ == "__main__":
    main()
