#!/usr/bin/env python3
"""
福州大学《实验7 故障排查》左页剩余部分：仪器 + 原理 + 手绘 SW/V 拓扑图
沿用已验证成功的：三点仿射 XY + 修正后 Z 平面 + 大号清晰手写 (5.0mm) + 随机不同风格划掉
"""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu
import build_fzu_exp7 as exp7


def main():
    cal = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json").read_text(encoding="utf-8"))
    ref = cal["machine_home_ref"]
    affine_xy = np.asarray(ref["affine_xy_3x2"], dtype=float)
    za, zb, zc_adj = [float(x) for x in ref["z_plane_abc_adj"]]

    # 临时关闭旧缩放，使用纯净模板坐标 + 放大清晰字号 (5.0mm)
    orig_loader = fzu.load_fzu_paper_calibration
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    orig_inst = dict(fzu.INSTRUMENTS_BOX)
    orig_princ = dict(fzu.PRINCIPLE_BOX)
    try:
        fzu.INSTRUMENTS_BOX.update(dict(first_x=49.5, x0=24.0, x1=195.0, y_start=149.5, y_min=135.0, line_pitch=7.2))
        fzu.PRINCIPLE_BOX.update(dict(first_x=24.0, x0=24.0, x1=195.0, y_start=122.0, y_min=86.0, line_pitch=7.4))
        data = {
            "instruments": "PC 机一台、H3C Cloud Lab (HCL) 仿真平台（路由器 RTA/RTB/RT1/RT2/RT3、交换机 SWA/SWB/SWC/SW1/SW2 及终端）。",
            "principle": (
                "自底向上分层排错，常用 H3C 诊断命令：\n"
                "1. 状态: ping、display interface brief、display ip interface brief、\n"
                "   display stp brief、display ip routing-table、display vrrp verbose、\n"
                "   display acl all、display current-configuration、display this。\n"
                "2. 跟踪: ip ttl-expires enable、ip unreachables enable 后用 tracert。"
            ),
        }
        tpl_polys, _, meta = fzu.build_fzu_report_polylines(
            data, font_key="pen", body_font_mm=4.7, humanize=0.55, seed=77, typos_left=2, typos_right=0
        )
    finally:
        fzu.INSTRUMENTS_BOX.update(orig_inst)
        fzu.PRINCIPLE_BOX.update(orig_princ)
        fzu.load_fzu_paper_calibration = orig_loader

    # 手绘 SW/V 拓扑图放在模板 Y=[39, 83]，与上面原理文本留出清晰白边
    topo_tpl = exp7.build_exp7_topology_diagram()
    all_tpl = tpl_polys + topo_tpl

    mapped = []
    for p in all_tpl:
        if len(p) < 2:
            continue
        p_s = vp.simplify_polyline(p, 0.08)
        ones = np.ones((len(p_s), 1), dtype=float)
        mapped.append(np.hstack([p_s, ones]) @ affine_xy)

    pts = np.vstack(mapped)
    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    print(f"[剩余部分范围核验] X=[{xmin:.1f}, {xmax:.1f}] mm, Y=[{ymin:.1f}, {ymax:.1f}] mm | 共 {len(mapped)} 笔")
    for w in meta["warnings"]:
        print("  [警告]", w)
    assert 5.0 <= xmin and xmax <= 220.0 and 15.0 <= ymin and ymax <= 220.0, "坐标越界！"

    def z_down(x, y):
        return max(-5.0, min(-1.2, za * x + zb * y + zc_adj))

    def z_up(x, y):
        return z_down(x, y) + 2.5

    zs = [z_down(float(p[0, 0]), float(p[0, 1])) for p in mapped]
    print(f"[Z 平面补偿范围] Z_down=[{min(zs):+.2f}, {max(zs):+.2f}] mm | Z_up 相对抬笔 +2.5mm")

    lines = [
        "; Exp 7 Left Page Remaining (Instruments + Principle + SW/V Topology)",
        "G21",
        "G90",
        "M211 S0",
        "M201 Z100",
        "G0 Z3.00 F600",
    ]
    for p in mapped:
        sx, sy = float(p[0, 0]), float(p[0, 1])
        lines.append(f"G0 Z{z_up(sx, sy):.2f} F600")
        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F4800")
        lines.append(f"G1 Z{z_down(sx, sy):.3f} F600")
        for x, y in p[1:]:
            fx, fy = float(x), float(y)
            lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_down(fx, fy):.3f} F2600")
    lines.extend([
        "G0 Z8.00 F600",
        "G0 X32.70 Y184.50 F4200",
        "M400",
        "M300 S1200 P150",
    ])

    out_gcode = Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_left_rest.gcode")
    out_gcode.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[G-code 已保存] {out_gcode} ({len(lines)} 行)", flush=True)

    if "--dry-run" in sys.argv:
        return

    vp.stream_gcode_lines(lines)


if __name__ == "__main__":
    main()
