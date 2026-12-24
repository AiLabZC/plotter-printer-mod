#!/usr/bin/env python3
"""
动漫插画 -> 0.5mm 中性笔写字机【极简干净可画版】(约 700~950 笔, ~7 分钟!)
专为 0.5mm 笔尖优化：
  1. 填平粗墨线内部的微小空心珠链 (< 35px 孔洞)，彻底消除双线糖葫芦 (o-o-o)！
  2. 分区保细节：脸部五官区 (眼睛/鼻子/小嘴) 保留至 0.28mm 精细度；
     发丝/蕾丝/裙摆碎花区过滤 < 1.35mm 碎噪并适度简化，避免 0.5mm 墨水糊成一团！
  3. 自动套用 brush_profile.json (v6 零翘尾回锋卸弹簧 + 床面微斜 Z 补偿)
"""

import math
import sys
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label, sobel

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
from build_anime_girl_lineart import polylines_to_zerohook_gcode, write_svg
from build_deepseek_chan import (
    merge_nearby_chains,
    skeleton_to_polylines,
    smooth_chaikin,
    sort_polylines_tsp,
    zhang_suen_thinning,
)

Polyline = np.ndarray


def fill_small_holes(bw: np.ndarray, max_hole_px: int = 45) -> np.ndarray:
    """只填平粗线条内部极小的空心孔洞（彻底消除 Sobel 导致的 o-o-o 串珠双线！），保留真正的大镂空"""
    inv = ~bw
    lbl, n = label(inv)
    counts = np.bincount(lbl.ravel())
    small = (counts <= max_hole_px)
    small[0] = False
    # 排除接触图像边界的背景区域
    border_labels = set(lbl[0, :].tolist() + lbl[-1, :].tolist() + lbl[:, 0].tolist() + lbl[:, -1].tolist())
    for bl in border_labels:
        small[bl] = False
    return bw | small[lbl]


def extract_clean_plotter_bw(src_path: Path, target_w: int = 920) -> np.ndarray:
    """提取适合 0.5mm 笔尖的干净流畅单线稿（去黑块、去碎花糊团、去双线串珠）"""
    im = Image.open(src_path).convert("RGB")
    w0, h0 = im.size
    target_h = int(round(h0 * target_w / w0))
    im_r = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    rgb = np.asarray(im_r, dtype=np.float32)

    L = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    L_s1 = gaussian_filter(L, sigma=0.9)
    L_bg = gaussian_filter(L, sigma=3.0)
    L_bg_wide = gaussian_filter(L, sigma=5.5)

    dark_trough = L_bg - L_s1
    bright_ridge = L_s1 - L_bg
    on_dark = L_bg_wide < 88.0

    # 更柔和的色彩边缘阈值，只抓主轮廓，不抓阴影杂线
    gx = np.sqrt(
        sobel(gaussian_filter(rgb[:, :, 0], 1.1), axis=1) ** 2
        + sobel(gaussian_filter(rgb[:, :, 1], 1.1), axis=1) ** 2
        + sobel(gaussian_filter(rgb[:, :, 2], 1.1), axis=1) ** 2
    )
    gy = np.sqrt(
        sobel(gaussian_filter(rgb[:, :, 0], 1.1), axis=0) ** 2
        + sobel(gaussian_filter(rgb[:, :, 1], 1.1), axis=0) ** 2
        + sobel(gaussian_filter(rgb[:, :, 2], 1.1), axis=0) ** 2
    )
    grad = np.hypot(gx, gy) / 4.0

    mask_dark = (dark_trough > 20.0) & (L_s1 < 220.0)
    # 脸部五官保护区（原图顶部 5%~17%, 横向 38%~62%）：更灵敏地保留瞳孔、下眼睑、鼻尖和小嘴！
    h, w = L.shape
    face_roi = np.zeros_like(mask_dark)
    face_roi[int(h * 0.05):int(h * 0.17), int(w * 0.38):int(w * 0.62)] = True
    mask_face_fine = face_roi & (dark_trough > 13.5) & (L_s1 < 225.0)

    mask_gold_on_dark = (bright_ridge > 22.0) & on_dark
    mask_edge = grad > 68.0
    combined = mask_dark | mask_face_fine | mask_gold_on_dark | mask_edge

    # 1. 清除噪点（脸部五官区仅滤 <5px，其余区域滤 <14px）
    lbl, _ = label(combined)
    counts = np.bincount(lbl.ravel())
    keep_body = counts >= 14
    keep_body[0] = False
    keep_face = counts >= 5
    keep_face[0] = False
    bw = keep_body[lbl] | (face_roi & keep_face[lbl])

    # 2. 填平粗线内微小空心珠链（脸部仅填 <12px 保护眼睛高光，其余填 <45px）
    bw_body = fill_small_holes(bw, max_hole_px=45)
    bw_face = fill_small_holes(bw, max_hole_px=12)
    bw = np.where(face_roi, bw_face, bw_body)
    return bw


def main():
    src = Path("/Users/link/.gemini/antigravity/brain/12680325-3f2d-4458-b398-f71d87f40ee8/.user_uploaded/media_1798013623544_ef4c8f03.webp")
    out_dir = Path("/Users/link/Downloads/打印机/plotter")

    bw = extract_clean_plotter_bw(src, target_w=920)
    out_bw = out_dir / "anime_girl_simple_lineart.png"
    Image.fromarray(np.where(bw, 0, 255).astype(np.uint8)).save(out_bw)

    skel = zhang_suen_thinning(bw)
    raw_paths = skeleton_to_polylines(skel)
    print(f"[1/3 骨架] 1px 骨架 {int(skel.sum())} px -> 原始折线 {len(raw_paths)} 条")

    # 映射到 A4 竖放版心（稍大一点 118 × 214 mm，给 0.5mm 笔尖留足呼吸空间！）
    all_px = np.vstack([np.asarray(p, dtype=float) for p in raw_paths if len(p) >= 2])
    px_min, py_min = float(all_px[:, 0].min()), float(all_px[:, 1].min())
    px_max, py_max = float(all_px[:, 0].max()), float(all_px[:, 1].max())
    pw, ph = px_max - px_min, py_max - py_min

    box_x0, box_x1 = 22.0, 188.0
    box_y0, box_y1 = 15.0, 229.0
    scale = min((box_x1 - box_x0) / pw, (box_y1 - box_y0) / ph)
    draw_w, draw_h = pw * scale, ph * scale
    ox = box_x0 + (box_x1 - box_x0 - draw_w) * 0.5
    oy = box_y0 + (box_y1 - box_y0 - draw_h) * 0.5

    # 脸部精细保护区（归一化坐标：头部约在顶部 4%~16% 高度，中轴附近）
    face_y_min = oy + draw_h * 0.82
    face_y_max = oy + draw_h * 0.99
    face_x_min = ox + draw_w * 0.34
    face_x_max = ox + draw_w * 0.64

    def in_face(poly: np.ndarray) -> bool:
        mx, my = float(poly[:, 0].mean()), float(poly[:, 1].mean())
        return (face_x_min <= mx <= face_x_max) and (face_y_min <= my <= face_y_max)

    mm_polys: List[Polyline] = []
    for p in raw_paths:
        if len(p) < 2:
            continue
        arr = np.asarray(p, dtype=float)
        poly = np.column_stack([ox + (arr[:, 0] - px_min) * scale, oy + (py_max - arr[:, 1]) * scale])
        seg_len = float(np.sum(np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))))
        face = in_face(poly)
        if seg_len < (0.28 if face else 1.05):
            continue
        poly = vp.simplify_polyline(poly, 0.08 if face else 0.18)
        if len(poly) >= 2:
            mm_polys.append(poly)

    # 合并同向连续线条，大幅减少抬笔次数！
    merged = merge_nearby_chains(mm_polys, max_gap_mm=0.80, max_angle_deg=58.0)
    clean_polys: List[Polyline] = []
    for p in merged:
        seg_len = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
        face = in_face(p)
        if seg_len < (0.32 if face else 1.45):
            continue
        q = smooth_chaikin(p, iters=1)
        q = vp.simplify_polyline(q, 0.08 if face else 0.16)
        if len(q) >= 2:
            clean_polys.append(q)

    ordered = sort_polylines_tsp(clean_polys, start_xy=(ox, oy + draw_h))
    pts = np.vstack(ordered)
    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
    print(f"[2/3 简化矢量化] {len(ordered)} 条流畅单线 | 画幅 {max_x-min_x:.1f} × {max_y-min_y:.1f} mm")

    out_svg = out_dir / "anime_girl_simple.svg"
    write_svg(ordered, max_x - min_x + 4.0, max_y - min_y + 4.0, min_x - 2.0, min_y - 2.0, out_svg)

    gcode, stats = polylines_to_zerohook_gcode(ordered, draw_speed=2400.0, travel_speed=4800.0, home_xy_first=True)
    out_gcode = out_dir / "anime_girl_simple.gcode"
    out_gcode.write_text("\n".join(gcode) + "\n", encoding="utf-8")
    print(
        f"[3/3 G-code 完成] {out_gcode} | {stats['strokes']} 笔 | {stats['lines']} 行 | "
        f"绘线总长 {stats['draw_mm']/1000:.2f} m | 预计仅需 ~{stats['est_sec']/60:.1f} 分钟！"
    )

    # 真实 0.5mm 笔宽模拟预览（全图 + 脸部特写）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(13, 9.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 210, 245, facecolor="#ffffff", edgecolor="#222222", linewidth=1.4, zorder=1))
    for p in ordered:
        ax.plot(p[:, 0], p[:, 1], color="#18181f", linewidth=1.0, solid_capstyle="round", alpha=0.95, zorder=3)
    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 250)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"0.5mm Pen-Friendly Simplified Version ({max_x-min_x:.0f}×{max_y-min_y:.0f} mm)\n"
        f"{stats['strokes']} strokes | Draw {stats['draw_mm']/1000:.2f}m | Est ~{stats['est_sec']/60:.1f} min",
        fontsize=10, fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.25)

    ax2 = axes[1]
    ax2.set_facecolor("#ffffff")
    for p in ordered:
        ax2.plot(p[:, 0], p[:, 1], color="#18181f", linewidth=1.45, solid_capstyle="round", alpha=0.95)
    ax2.set_xlim(min_x + (max_x - min_x) * 0.14, max_x - (max_x - min_x) * 0.10)
    ax2.set_ylim(min_y + (max_y - min_y) * 0.52, max_y + 2.0)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_title("Face & Upper Body Check (Zero Double-Beads)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.25)

    plt.tight_layout()
    out_prev = out_dir / "preview_anime_girl_simple.png"
    plt.savefig(out_prev, dpi=160)
    plt.close(fig)
    print(f"[预览图完成] {out_prev}")


if __name__ == "__main__":
    main()
