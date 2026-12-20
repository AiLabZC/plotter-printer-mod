#!/usr/bin/env python3
"""
福州大学《实验7 故障排查》左页实笔执行器 (run_exp7_left_affine.py)
- 使用三点实测精确仿射矩阵 (affine_xy_3x2) 直接映射到 G28 X Y 机械坐标
- 使用三点实测精确 Z 平面 (z_plane_abc) 全平面动态压笔补偿（彻底解决前后+左右斜率）
- 跳过「计算机网络」（subject=""）
- 稳健 Z 速度 (M201 Z100, F600)，不执行 G92
"""

import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu
import build_fzu_exp7 as exp7


def main():
    cal_path = Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    ref = cal["machine_home_ref"]
    affine_xy = np.asarray(ref["affine_xy_3x2"], dtype=float)  # (3, 2)
    za, zb, zc = [float(v) for v in ref["z_plane_abc"]]
    p1x, p1y, p1z = ref["p1_major_left"]

    # 1. 临时关闭旧的标定缩放，直接生成纯净「模板坐标」下的全部笔画
    orig_loader = fzu.load_fzu_paper_calibration
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    try:
        data = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_exp7.json").read_text(encoding="utf-8"))
        data["subject"] = ""  # 明确要求：不要写「计算机网络」那 5 个字
        data["right_page"] = ""
        left_tpl, _, meta = fzu.build_fzu_report_polylines(
            data, font_key="pen", body_font_mm=4.1, humanize=0.65, seed=42, typos_left=2, typos_right=0
        )
    finally:
        fzu.load_fzu_paper_calibration = orig_loader

    topo_tpl = exp7.build_exp7_topology_diagram()
    all_tpl = left_tpl + topo_tpl

    # 2. 精确三点仿射映射到真实 G28 机械坐标
    mapped_polys = []
    for p in all_tpl:
        if len(p) < 2:
            continue
        p_s = vp.simplify_polyline(p, 0.08)
        ones = np.ones((len(p_s), 1), dtype=float)
        xy_m = np.hstack([p_s, ones]) @ affine_xy
        mapped_polys.append(xy_m)

    # 安全边界检查
    all_pts = np.vstack(mapped_polys)
    xmin, ymin = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    xmax, ymax = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    print(f"[三点仿射范围核验] X=[{xmin:.1f}, {xmax:.1f}] mm, Y=[{ymin:.1f}, {ymax:.1f}] mm | 共 {len(mapped_polys)} 笔")
    assert 5.0 <= xmin and xmax <= 230.0 and 15.0 <= ymin and ymax <= 235.0, "超出 Vyper 安全行程！"

    # 3. 精确三点 Z 平面拟合（安全钳位 [-2.8, +0.8] mm）
    def z_down(x: float, y: float) -> float:
        return max(-2.8, min(0.8, za * x + zb * y + zc))

    def z_up(x: float, y: float) -> float:
        return z_down(x, y) + 2.4

    zs = [z_down(float(p[0, 0]), float(p[0, 1])) for p in mapped_polys]
    print(f"[Z 平面补偿范围] Z_down=[{min(zs):+.2f}, {max(zs):+.2f}] mm | Z_up 相对抬笔 +2.4mm")

    # 4. 生成稳健 G-code（不执行 G92！）
    lines = [
        "; Exp 7 Left Page - 3-point Affine XY + 3-point Plane Z (G28 machine coords, NO G92, NO subject)",
        "G21",
        "G90",
        "M211 S0",
        "M201 Z100",
    ]
    for p in mapped_polys:
        sx, sy = float(p[0, 0]), float(p[0, 1])
        lines.append(f"G0 Z{z_up(sx, sy):.2f} F600")
        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F4800")
        lines.append(f"G1 Z{z_down(sx, sy):.3f} F600")
        for x, y in p[1:]:
            fx, fy = float(x), float(y)
            lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_down(fx, fy):.3f} F2600")
    lines.extend([
        "G0 Z8.00 F600",
        f"G0 X{p1x:.2f} Y{p1y:.2f} F4200",
        "M400",
        "M300 S1200 P150",
    ])

    out_gcode = Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_left_affine.gcode")
    out_gcode.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[G-code 已保存] {out_gcode} ({len(lines)} 行)", flush=True)

    if "--dry-run" in sys.argv:
        return

    vp.stream_gcode_lines(lines)


if __name__ == "__main__":
    main()
