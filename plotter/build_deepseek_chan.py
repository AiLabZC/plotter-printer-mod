#!/usr/bin/env python3
"""
DeepSeek 娘单线骨架矢量化 & Vyper 写字机 G-code 生成器 (build_deepseek_chan.py)
- 使用 Zhang-Suen 形态学细化算法提取【真 1 像素单线中心骨架】（彻底告别双线空心描边！）
- 8-邻域图追踪 + 端点/环路连续提取 + 短噪点滤除 + 同向切线平滑拼接 + RDP 简化
- 贪心最近邻路径排序（支持笔画翻转，大幅减少抬笔空移）
- 严格遵循 PLOTTER_MEMORY.md：固定写死 Z = -15.00 mm + 3.0/3.4/4.2 mm 弹簧笔防拖墨抬笔 + 开头自动 G28 X Y
"""

import json
import math
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp

Polyline = np.ndarray


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """向量化 Zhang-Suen 拓扑细化算法：把粗黑线精准压成 1 像素真单线中心骨架"""
    img = binary.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p2 = img[0:-2, 1:-1]
            p3 = img[0:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, 0:-2]
            p8 = img[1:-1, 0:-2]
            p9 = img[0:-2, 0:-2]
            center = img[1:-1, 1:-1]

            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def skeleton_to_polylines(skel: np.ndarray) -> List[List[Tuple[int, int]]]:
    """将 1 像素骨架按 8-邻域图精准追踪为【零断点连续折线】（先去除 L 形三角冗余斜边，再按最直切向连续追踪！）"""
    ys, xs = np.where(skel)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    if not pixels:
        return []

    # 建立邻接表，并去掉 4-邻域已连通的 L 形三角形冗余斜边（彻底消除弯角处虚假 deg=3 断线！）
    adj = {p: [] for p in pixels}
    dirs4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    dirs8 = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    for x, y in pixels:
        for dx, dy in dirs4:
            q = (x + dx, y + dy)
            if q in pixels:
                adj[(x, y)].append(q)
        for dx, dy in dirs8:
            q = (x + dx, y + dy)
            if q in pixels:
                # 若 (x+dx, y) 或 (x, y+dy) 也在骨架中，则 4-邻域已连通，跳过冗余斜边！
                if (x + dx, y) not in pixels and (x, y + dy) not in pixels:
                    adj[(x, y)].append(q)

    visited_edges = set()

    def mark_edge(a, b):
        visited_edges.add((a, b) if a < b else (b, a))

    def is_visited(a, b):
        return ((a, b) if a < b else (b, a)) in visited_edges

    def trace_continuous(start, first_next):
        """沿着最顺滑切向一气呵成追踪整条曲线（不断成虚线！）"""
        path = [start, first_next]
        mark_edge(start, first_next)
        cur = first_next
        while True:
            cands = [nb for nb in adj[cur] if not is_visited(cur, nb)]
            if not cands:
                break
            if len(cands) == 1:
                nxt = cands[0]
            else:
                # 选与前几步方向夹角最小（最直）的分支继续走
                ref = path[max(0, len(path) - 4)]
                vx, vy = cur[0] - ref[0], cur[1] - ref[1]
                vn = math.hypot(vx, vy) or 1.0
                best_nb, best_cos = cands[0], -2.0
                for nb in cands:
                    wx, wy = nb[0] - cur[0], nb[1] - cur[1]
                    wn = math.hypot(wx, wy) or 1.0
                    c = (vx * wx + vy * wy) / (vn * wn)
                    if c > best_cos:
                        best_cos, best_nb = c, nb
                nxt = best_nb
            mark_edge(cur, nxt)
            path.append(nxt)
            cur = nxt
            if cur == start:
                break
        return path

    polylines: List[List[Tuple[int, int]]] = []
    # 1) 优先从真正的端点（deg=1）起笔，一笔拉到底
    for node in [p for p, ns in adj.items() if len(ns) == 1]:
        for nb in adj[node]:
            if not is_visited(node, nb):
                polylines.append(trace_continuous(node, nb))
    # 2) 再从分叉点（deg>=3）起笔补全支路
    for node in [p for p, ns in adj.items() if len(ns) >= 3]:
        for nb in adj[node]:
            if not is_visited(node, nb):
                polylines.append(trace_continuous(node, nb))
    # 3) 最后补全纯闭合环（deg=2）
    for node, ns in adj.items():
        for nb in ns:
            if not is_visited(node, nb):
                polylines.append(trace_continuous(node, nb))

    return polylines


def merge_nearby_chains(polylines: List[Polyline], max_gap_mm: float = 0.55, max_angle_deg: float = 52.0) -> List[Polyline]:
    """合并端点几乎重合且切线方向顺滑相接的笔画，减少无谓抬笔并让长弧线一气呵成"""
    if len(polylines) <= 1:
        return polylines
    chains = [p.copy() for p in polylines]
    cos_min = math.cos(math.radians(max_angle_deg))

    def tangent_end(p: Polyline) -> np.ndarray:
        k = min(len(p) - 1, 3)
        v = p[-1] - p[-1 - k]
        n = float(np.hypot(v[0], v[1]))
        return v / n if n > 1e-6 else np.array([1.0, 0.0])

    def tangent_start(p: Polyline) -> np.ndarray:
        k = min(len(p) - 1, 3)
        v = p[k] - p[0]
        n = float(np.hypot(v[0], v[1]))
        return v / n if n > 1e-6 else np.array([1.0, 0.0])

    merged = True
    while merged:
        merged = False
        i = 0
        while i < len(chains):
            a = chains[i]
            best_j, best_mode, best_score = -1, 0, -1e9
            ae = a[-1]
            ta = tangent_end(a)
            for j in range(len(chains)):
                if i == j:
                    continue
                b = chains[j]
                # mode 1: a_end -> b_start
                d1 = float(np.hypot(b[0, 0] - ae[0], b[0, 1] - ae[1]))
                if d1 <= max_gap_mm:
                    c1 = float(np.dot(ta, tangent_start(b)))
                    if c1 >= cos_min and (c1 - d1 * 0.5) > best_score:
                        best_j, best_mode, best_score = j, 1, c1 - d1 * 0.5
                # mode 2: a_end -> b_end (reverse b)
                d2 = float(np.hypot(b[-1, 0] - ae[0], b[-1, 1] - ae[1]))
                if d2 <= max_gap_mm:
                    c2 = float(np.dot(ta, -tangent_end(b)))
                    if c2 >= cos_min and (c2 - d2 * 0.5) > best_score:
                        best_j, best_mode, best_score = j, 2, c2 - d2 * 0.5
            if best_j >= 0:
                b = chains.pop(best_j)
                if best_j < i:
                    i -= 1
                if best_mode == 2:
                    b = b[::-1]
                chains[i] = np.vstack([chains[i], b[1:] if np.hypot(*(b[0] - chains[i][-1])) < 0.08 else b])
                merged = True
            else:
                i += 1
    return chains


def smooth_chaikin(pts: Polyline, iters: int = 1) -> Polyline:
    if len(pts) <= 2 or iters <= 0:
        return pts
    closed = float(np.hypot(*(pts[0] - pts[-1]))) < 0.15
    cur = pts.copy()
    for _ in range(iters):
        if len(cur) <= 2:
            break
        nxt = [] if closed else [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        if closed:
            nxt.append(nxt[0])
        else:
            nxt.append(cur[-1])
        cur = np.asarray(nxt, dtype=float)
    return cur


def sort_polylines_tsp(polylines: List[Polyline], start_xy: Tuple[float, float]) -> List[Polyline]:
    """贪心最近邻路径规划（允许翻转笔画），显著减少空移总距离"""
    if not polylines:
        return []
    rem = list(polylines)
    out: List[Polyline] = []
    cur = np.array(start_xy, dtype=float)
    while rem:
        best_i, best_d, best_rev = 0, 1e18, False
        for idx, p in enumerate(rem):
            d0 = float(np.hypot(p[0, 0] - cur[0], p[0, 1] - cur[1]))
            if d0 < best_d:
                best_i, best_d, best_rev = idx, d0, False
            d1 = float(np.hypot(p[-1, 0] - cur[0], p[-1, 1] - cur[1]))
            if d1 < best_d:
                best_i, best_d, best_rev = idx, d1, True
        chosen = rem.pop(best_i)
        if best_rev:
            chosen = chosen[::-1]
        out.append(chosen)
        cur = chosen[-1]
    return out


def main():
    src_img = Path("/Users/link/.gemini/antigravity/brain/91ec045d-f55e-4bfd-b7b2-14b4eccbd8e8/deepseek_chan_lineart_v2_1797768645525.jpg")
    ws_img = Path("/Users/link/Downloads/打印机/plotter/deepseek_chan_lineart.jpg")
    shutil.copy2(src_img, ws_img)

    # 1. 读取线稿并缩放到最适合提取平滑骨架的分辨率 (~1000px 宽)
    im = Image.open(ws_img).convert("L")
    w0, h0 = im.size
    target_w = 1000
    target_h = int(round(h0 * target_w / w0))
    im = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    gray = np.asarray(im, dtype=np.uint8)

    # 二值化 + 轻度闭运算消除单像素断点，再做 Zhang-Suen 真单线细化
    bw = gray < 195
    bw = binary_closing(bw, structure=np.ones((2, 2)))
    print(f"[骨架提取中] 图像 {target_w}×{target_h}, 墨线像素 {int(bw.sum())}...")
    skel = zhang_suen_thinning(bw)
    print(f"[骨架提取完成] 1像素中心线共 {int(skel.sum())} 像素")

    raw_paths = skeleton_to_polylines(skel)
    print(f"[图追踪完成] 原始骨架折线 {len(raw_paths)} 条")

    # 2. 映射到 Vyper 安全纸面居中区域（保持 1:1 比例，画幅 ~148 × 188 mm，四边留白优雅）
    all_px = np.vstack([np.asarray(p, dtype=float) for p in raw_paths if len(p) >= 2])
    px_min, py_min = float(all_px[:, 0].min()), float(all_px[:, 1].min())
    px_max, py_max = float(all_px[:, 0].max()), float(all_px[:, 1].max())
    pw, ph = px_max - px_min, py_max - py_min

    # 目标安全版心：X ∈ [24, 184] (宽 160mm), Y ∈ [28, 224] (高 196mm)
    box_x0, box_x1 = 24.0, 184.0
    box_y0, box_y1 = 28.0, 224.0
    scale = min((box_x1 - box_x0) / pw, (box_y1 - box_y0) / ph)
    draw_w, draw_h = pw * scale, ph * scale
    ox = box_x0 + (box_x1 - box_x0 - draw_w) * 0.5
    oy = box_y0 + (box_y1 - box_y0 - draw_h) * 0.5

    mm_polys: List[Polyline] = []
    for p in raw_paths:
        if len(p) < 2:
            continue
        arr = np.asarray(p, dtype=float)
        # 图像 Y 向下 -> 写字机 Y 向上翻转！
        x_mm = ox + (arr[:, 0] - px_min) * scale
        y_mm = oy + (py_max - arr[:, 1]) * scale
        poly = np.column_stack([x_mm, y_mm])
        # 过滤极短单像素毛刺（< 0.35 mm，保留眼睛高光与小鲸鱼眼睛！）
        seg_len = float(np.sum(np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))))
        if seg_len < 0.35:
            continue
        poly = vp.simplify_polyline(poly, 0.12)
        if len(poly) >= 2:
            mm_polys.append(poly)

    # 合并平滑相连的支路，再做一次轻度 Chaikin 平滑 + RDP 简化
    merged = merge_nearby_chains(mm_polys, max_gap_mm=0.55, max_angle_deg=55.0)
    clean_polys: List[Polyline] = []
    for p in merged:
        seg_len = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
        if seg_len < 0.45:
            continue
        q = smooth_chaikin(p, iters=1)
        q = vp.simplify_polyline(q, 0.10)
        if len(q) >= 2:
            clean_polys.append(q)

    # 读取当前固定 Z 与停靠位
    cal = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json").read_text(encoding="utf-8"))
    fixed_z_down = float(cal.get("fixed_z_down", -15.0))
    p1 = cal["machine_home_ref"]["p1_major_left"]

    ordered = sort_polylines_tsp(clean_polys, start_xy=(float(p1[0]), float(p1[1])))
    pts = np.vstack(ordered)
    print(
        f"[矢量化完成] 合并后 {len(ordered)} 条平滑单线笔画 | "
        f"画幅 {pts[:,0].max()-pts[:,0].min():.1f} × {pts[:,1].max()-pts[:,1].min():.1f} mm | "
        f"X=[{pts[:,0].min():.1f}, {pts[:,0].max():.1f}], Y=[{pts[:,1].min():.1f}, {pts[:,1].max():.1f}]"
    )

    # 3. 生成写字机 G-code（固定 Z=-15.00 + 3.0/3.4/4.2mm 弹簧笔防拖墨抬笔 + 开头自动 G28 X Y）
    gcode, stats = vp.polylines_to_gcode_plane(
        ordered,
        fixed_z=fixed_z_down,
        home_xy_first=True,
        short_lift=3.0,
        normal_lift=3.4,
        long_lift=4.2,
        finish_z=fixed_z_down + 10.0,
        draw_speed=3000.0,
        travel_speed=4800.0,
        z_speed=960.0,
        z_accel=150,
        park_xy=(float(p1[0]), float(p1[1])),
    )
    out_gcode = Path("/Users/link/Downloads/打印机/plotter/deepseek_chan.gcode")
    out_gcode.write_text("\n".join(gcode) + "\n", encoding="utf-8")
    print(
        f"[G-code 已生成] {out_gcode} | 固定 Z={fixed_z_down:.2f} | "
        f"{stats['strokes']} 笔 | {stats['lines']} 行 | 绘制总长 {stats['draw_mm']/1000:.2f} m | "
        f"预计耗时约 ~{stats['est_sec']/60:.1f} 分钟！"
    )

    # 4. 生成高清写字机单线落笔效果预览图（模拟 0.5mm 蓝色中性笔在 A4 纸上的真实轨迹）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(8.8, 11.4), dpi=180)
    ax.add_patch(Rectangle((0, 0), 210, 245, facecolor="#ffffff", edgecolor="#222222", linewidth=1.5, zorder=1))
    for p in ordered:
        ax.plot(p[:, 0], p[:, 1], color="#143875", linewidth=1.15, solid_capstyle="round", alpha=0.95, zorder=3)
    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 250)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm) — Vyper Machine Coords")
    ax.set_ylabel("Y (mm) — Vyper Machine Coords")
    ax.set_title(
        f"DeepSeek-chan Single-Line Plotter Preview | {len(ordered)} strokes | "
        f"Fixed Z={fixed_z_down:.2f}mm | Est ~{stats['est_sec']/60:.1f} min",
        fontsize=10, fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.25)
    plt.tight_layout()
    out_png = "/Users/link/Downloads/打印机/plotter/preview_deepseek_chan_plotter.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[写字机预览图已生成] {out_png}")


if __name__ == "__main__":
    main()
