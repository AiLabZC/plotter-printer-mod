#!/usr/bin/env python3
"""
福州大学《实验7 故障排查》专用生成器 (build_fzu_exp7.py)
- 全部采用真单线实心手写（零空心字）
- 左页（原理）下半部分自动绘制清晰的矢量网络拓扑示意图（公网 OSPF Area 0 + 私网1 RIPv2 + 私网2 SWC）
- 自动应用实测永久标定参数 (fzu_paper_calibration.json + a4_calibration.json)
"""

import json
import math
import random
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu
import single_stroke_font as ssf

Polyline = np.ndarray


def _circle(cx: float, cy: float, r: float, n: int = 20) -> Polyline:
    th = np.linspace(0, 2 * math.pi, n)
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])


def _box(cx: float, cy: float, w: float, h: float) -> Polyline:
    hw, hh = w * 0.5, h * 0.5
    return np.array([
        [cx - hw, cy - hh], [cx + hw, cy - hh],
        [cx + hw, cy + hh], [cx - hw, cy + hh],
        [cx - hw, cy - hh],
    ], dtype=float)


def _label(text: str, cx: float, cy: float, size: float = 2.6, align: str = "center") -> List[Polyline]:
    rng = random.Random(7)
    polys: List[Polyline] = []
    cur_x = 0.0
    for ch in text:
        c_p, adv = ssf.render_single_stroke_char(ch, cur_x, cy, size, rng=rng, humanize=0.15)
        polys.extend(c_p)
        cur_x += adv
    if not polys:
        return []
    pts = np.vstack(polys)
    px0, px1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    w = px1 - px0
    dx = (cx - w * 0.5 - px0) if align == "center" else (cx - px0)
    for p in polys:
        p[:, 0] += dx
    return polys


def _sw_icon(cx: float, cy: float, w: float = 6.8, h: float = 5.6) -> List[Polyline]:
    """按用户手绘样式绘制 SW 交换机图标：方框 + 内置上下左右四向十字箭头"""
    hw, hh = w * 0.5, h * 0.5
    ah_x, ah_y = w * 0.34, h * 0.34
    tip = min(w, h) * 0.14
    return [
        _box(cx, cy, w, h),
        # 水平双向箭头 <->
        np.array([[cx - ah_x, cy], [cx + ah_x, cy]], dtype=float),
        np.array([[cx - ah_x + tip, cy + tip * 0.85], [cx - ah_x, cy], [cx - ah_x + tip, cy - tip * 0.85]], dtype=float),
        np.array([[cx + ah_x - tip, cy + tip * 0.85], [cx + ah_x, cy], [cx + ah_x - tip, cy - tip * 0.85]], dtype=float),
        # 垂直双向箭头 ^v
        np.array([[cx, cy - ah_y], [cx, cy + ah_y]], dtype=float),
        np.array([[cx - tip * 0.85, cy + ah_y - tip], [cx, cy + ah_y], [cx + tip * 0.85, cy + ah_y - tip]], dtype=float),
        np.array([[cx - tip * 0.85, cy - ah_y + tip], [cx, cy - ah_y], [cx + tip * 0.85, cy - ah_y + tip]], dtype=float),
    ]


def _host_icon(cx: float, cy: float, w: float = 5.4, h: float = 4.8) -> List[Polyline]:
    """按用户手绘样式绘制 HCL 主机图标：方框 + 居中字母 V"""
    vw, vh = w * 0.22, h * 0.28
    return [
        _box(cx, cy, w, h),
        np.array([[cx - vw, cy + vh], [cx, cy - vh], [cx + vw, cy + vh]], dtype=float),
    ]


def build_exp7_topology_diagram() -> List[Polyline]:
    """
    在模板左页（原理）下半区 X∈[22, 198], Y∈[18, 76]（模板坐标系）绘制大字防糊单线 H3C 网络拓扑图
    - 专为 0.5mm 弹簧笔放大全部标注：中文标签 5.2~5.4mm，英文/数字标签 4.2~4.6mm，绝不糊成一团！
    """
    polys: List[Polyline] = []

    # 路由器节点 (圆 r=3.8mm)
    r_rt = 3.8
    nodes_rt = {
        "RT1": (104.0, 69.0),
        "RTA": (64.0,  59.0),
        "RT2": (104.0, 59.0),
        "RT3": (138.0, 59.0),
        "RTB": (172.0, 59.0),
    }
    for name, (x, y) in nodes_rt.items():
        polys.append(_circle(x, y, r_rt, 20))
        polys.append(np.array([[x - 1.8, y - 1.8], [x + 1.8, y + 1.8]], dtype=float))
        polys.append(np.array([[x - 1.8, y + 1.8], [x + 1.8, y - 1.8]], dtype=float))

    # 路由器放大标签 (4.2~4.5mm)
    polys.extend(_label("RT1 (1.1.1.1)", 104.0, 74.0, 4.3))
    polys.extend(_label("OSPF Area 0", 160.0, 69.5, 4.5))
    polys.extend(_label("RTA", 50.0, 59.5, 4.3))
    polys.extend(_label("RT2", 104.0, 50.2, 4.3))
    polys.extend(_label("RT3", 138.0, 50.2, 4.3))
    polys.extend(_label("RTB", 185.5, 59.5, 4.3))

    # 交换机节点：按手绘样式 方框 + 四向十字箭头（放大至 8.2×6.6mm）
    sw_w, sw_h = 8.2, 6.6
    nodes_sw = {
        "SWA": (46.0,  45.5),
        "SWB": (82.0,  45.5),
        "SW1": (46.0,  33.0),
        "SW2": (82.0,  33.0),
        "SWC": (172.0, 43.0),
    }
    for name, (x, y) in nodes_sw.items():
        polys.extend(_sw_icon(x, y, sw_w, sw_h))
    polys.extend(_label("SWA", 33.5, 44.0, 4.2))
    polys.extend(_label("SWB", 95.0, 44.0, 4.2))
    polys.extend(_label("SW1", 33.5, 31.5, 4.2))
    polys.extend(_label("SW2", 95.0, 31.5, 4.2))
    polys.extend(_label("SWC", 186.0, 41.5, 4.2))
    polys.extend(_label("RIPv2", 44.0, 52.8, 4.2))
    polys.extend(_label("私网1", 28.0, 62.5, 5.4))
    polys.extend(_label("私网2", 150.0, 46.5, 5.4))

    def link(p1: Tuple[float, float], p2: Tuple[float, float], pad1: float, pad2: float):
        x1, y1 = p1
        x2, y2 = p2
        d = math.hypot(x2 - x1, y2 - y1)
        if d <= pad1 + pad2 + 0.5:
            return
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        polys.append(np.array([
            [x1 + ux * pad1, y1 + uy * pad1],
            [x2 - ux * pad2, y2 - uy * pad2],
        ], dtype=float))

    link(nodes_rt["RTA"], nodes_rt["RT1"], r_rt, r_rt)
    link(nodes_rt["RT1"], nodes_rt["RT3"], r_rt, r_rt)
    link(nodes_rt["RTA"], nodes_rt["RT2"], r_rt, r_rt)
    link(nodes_rt["RT2"], nodes_rt["RT3"], r_rt, r_rt)
    link(nodes_rt["RT3"], nodes_rt["RTB"], r_rt, r_rt)

    link(nodes_rt["RTA"], nodes_sw["SWA"], r_rt, 4.3)
    link(nodes_rt["RTA"], nodes_sw["SWB"], r_rt, 4.3)
    link(nodes_sw["SWA"], nodes_sw["SWB"], 4.2, 4.2)
    link(nodes_sw["SWA"], nodes_sw["SW1"], 3.4, 3.4)
    link(nodes_sw["SWA"], nodes_sw["SW2"], 4.6, 4.6)
    link(nodes_sw["SWB"], nodes_sw["SW1"], 4.6, 4.6)
    link(nodes_sw["SWB"], nodes_sw["SW2"], 3.4, 3.4)

    # 终端主机：按手绘样式 方框 + 内置 V（放大至 6.6×5.6mm + 4.2~5.2mm 清晰标注）
    host_w, host_h = 6.6, 5.6
    pcs_1 = [
        ("V10", (28.0, 21.0), "SW1"),
        ("V20", (54.0, 21.0), "SW1"),
        ("V30-2", (76.0, 21.0), "SW2"),
        ("V30-1", (102.0, 21.0), "SW2"),
    ]
    for lbl, (x, y), sw in pcs_1:
        polys.extend(_host_icon(x, y, host_w, host_h))
        link(nodes_sw[sw], (x, y), 3.9, 3.3)
        polys.extend(_label(lbl, x, y - 7.8, 4.2))

    link(nodes_rt["RTB"], nodes_sw["SWC"], r_rt, 3.4)
    pcs_2 = [
        ("V10 教室", (152.0, 26.0)),
        ("V20 办公", (186.0, 26.0)),
    ]
    for lbl, (x, y) in pcs_2:
        polys.extend(_host_icon(x, y, host_w, host_h))
        link(nodes_sw["SWC"], (x, y), 4.2, 3.5)
        polys.extend(_label(lbl, x, y - 8.6, 5.2))

    return polys


def main():
    json_path = Path("/Users/link/Downloads/打印机/plotter/fzu_exp7.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))

    if "--skip-subject" in sys.argv:
        data["subject"] = ""

    # 左页用自然行楷笔锋 4.1mm（随机 2 处真实笔误划掉）；右页 3.85mm（随机 3 处不同风格划掉，共 5 处绝不重样！）
    left_only_data = dict(data, right_page="")
    left_polys, _, meta_l = fzu.build_fzu_report_polylines(
        left_only_data, font_key="pen", body_font_mm=4.1, humanize=0.65, seed=42, typos_left=2, typos_right=0
    )

    orig_box = dict(fzu.RIGHT_PAGE_BOX)
    fzu.RIGHT_PAGE_BOX.update(dict(first_x=222.0, x0=222.0, x1=412.0, y_start=266.0, y_min=46.0, line_pitch=6.1))
    right_only_data = {"right_page": data["right_page"]}
    _, right_polys, meta_r = fzu.build_fzu_report_polylines(
        right_only_data, font_key="pen", body_font_mm=3.85, humanize=0.60, seed=108, typos_left=0, typos_right=3
    )
    fzu.RIGHT_PAGE_BOX.update(orig_box)
    meta = {"warnings": meta_l["warnings"] + meta_r["warnings"]}

    # 把矢量拓扑图按实测标定参数 (sx, sy, dx, dy) 同样映射到实体左页坐标！
    fcal = fzu.load_fzu_paper_calibration()
    sx, sy = float(fcal["sx"]), float(fcal["sy"])
    cdx, cdy = float(fcal["dx"]), float(fcal["dy"])
    topo_raw = build_exp7_topology_diagram()
    topo_mapped = []
    for p in topo_raw:
        q = p.copy()
        q[:, 0] = q[:, 0] * sx + cdx
        q[:, 1] = 297.0 - (297.0 - q[:, 1]) * sy + cdy
        topo_mapped.append(q)

    left_all = left_polys + topo_mapped

    # 检查左右页安全范围
    for tag, ps in [("左页", left_all), ("右页", right_polys)]:
        pts = np.vstack(ps)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if tag == "右页":
            x0 -= 210.0; x1 -= 210.0
        print(f"[{tag}实测范围] X=[{x0:.1f}, {x1:.1f}] mm, Y=[{y0:.1f}, {y1:.1f}] mm | {len(ps)} 笔")
    for w in meta["warnings"]:
        print("  [警告]", w)

    # 生成高清模板叠底 PNG 预览图
    out_png = "/Users/link/Downloads/打印机/plotter/preview_fzu_exp7.png"
    fzu.save_fzu_overlay_preview(
        left_all, right_polys, [],
        out_png=out_png,
        mode_label="EXP 7 FAULT TROUBLESHOOTING (CALIBRATED PEN FLAIR + TYPOS + TOPOLOGY)",
    )

    # 导出左页 & 右页高速 G-code（均沿用已标定 A4 坐标系 origin_mode="bed"，自动左右 Z 斜率补偿）
    z_slope = fzu.load_z_slope_from_a4_cal()

    def build_page_gcode(polys_a3: List[Polyline], x_offset: float, out_path: Path):
        local = [
            vp.simplify_polyline(np.column_stack([p[:, 0] - x_offset, p[:, 1]]), 0.08)
            for p in polys_a3 if len(p) >= 2
        ]
        gcode, stats = vp.polylines_to_gcode(
            local,
            pen_up_z=2.0,
            pen_down_z=0.0,
            finish_z=12.0,
            draw_speed=2600.0,
            travel_speed=4800.0,
            z_speed=600.0,
            origin_mode="bed",
            z_slope_210=z_slope,
            park_xy=(20.70, 229.70),
        )
        gcode.insert(4, "M201 Z100 ; 稳健双Z加速度，绝不丢步")
        out_path.write_text("\n".join(gcode) + "\n", encoding="utf-8")
        return gcode, stats

    left_gcode, left_stats = build_page_gcode(
        left_all, 0.0, Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_left.gcode")
    )
    right_gcode, right_stats = build_page_gcode(
        right_polys, 210.0, Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_right.gcode")
    )
    print(f"[G-code 已生成] 左页 {left_stats['strokes']} 笔 ({left_stats['lines']} 行) | 右页 {right_stats['strokes']} 笔 ({right_stats['lines']} 行) | Z补偿={z_slope:+.2f}mm")

    if "--run-left" in sys.argv:
        print("[启动现场高速书写：第一面（左页）]", flush=True)
        vp.stream_gcode_lines(left_gcode)
    elif "--run-right" in sys.argv:
        print("[启动现场高速书写：第二面（右页）]", flush=True)
        vp.stream_gcode_lines(right_gcode)


if __name__ == "__main__":
    main()
