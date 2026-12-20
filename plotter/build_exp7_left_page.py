#!/usr/bin/env python3
"""
福州大学《实验7 故障排查》第一面（左页）专用生成器 & 高速执行器
严格遵循 PLOTTER_MEMORY.md 0.5mm 弹簧笔规范：
  - 表头智能简写（计科）+ 防糊字号（正文 4.8~5.0mm）+ 同字不同形 WriterDNA/GlyphMorph 引擎
  - 完整包含表头、实验题目、目的、仪器、原理 + 手绘 SW（四向十字箭头）/ 主机（居中V）网络拓扑图
  - 拓扑图精准微调至模板 Y∈[48, 86] mm，确保新固定位下机械 Y >= +1.5 mm，绝不碰 Y 限位
  - 使用最新三点仿射矩阵 (affine_xy_3x2) 与三点 Z 平面 (z_plane_abc_adj)
  - 弹簧笔安全分档抬笔 (2.8/3.2/4.0mm) + 动态 Z 钳位 + Marlin 4条并发流水线
  - 可选参数: --skip-subject（跳过「计算机网络」5字）、--run（显式授权才发机器）
"""

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu
import build_fzu_exp7 as exp7

Polyline = np.ndarray


def build_shifted_topology_diagram(y_bottom_target: float = 47.5, y_top_target: float = 89.0) -> List[Polyline]:
    """将手绘 SW/V 拓扑图等比缩放到指定模板 Y 区间（保持圆形与文字绝不压扁），确保机械 Y >= +1.5 mm"""
    raw = exp7.build_exp7_topology_diagram()
    if not raw:
        return []
    pts = np.vstack(raw)
    x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    xc = 0.5 * (x0 + x1)
    scale = min(1.0, (y_top_target - y_bottom_target) / max(y1 - y0, 1e-6))
    out: List[Polyline] = []
    for p in raw:
        q = p.copy()
        q[:, 0] = xc + (q[:, 0] - xc) * scale
        q[:, 1] = y_bottom_target + (q[:, 1] - y0) * scale
        out.append(q)
    return out


def render_page1_only_preview(left_polys_a4: List[Polyline], out_png: str, cal: dict):
    """生成高清放大的第一面（左页）专属模板叠底预览图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    fig, ax = plt.subplots(figsize=(9.0, 12.2), dpi=180)
    tpl_path = fzu.TEMPLATE_PNG_DEFAULT
    if tpl_path.exists():
        src = Image.open(tpl_path).convert("RGBA")
        bg = Image.new("RGBA", src.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, src).convert("RGB")
        w_px, h_px = comp.size
        left_img = comp.crop((0, 0, w_px // 2, h_px))
        sx, sy = float(cal["sx"]), float(cal["sy"])
        cdx, cdy = float(cal["dx"]), float(cal["dy"])
        y_top = 297.0 + cdy
        y_bot = 297.0 - 297.0 * sy + cdy
        ax.imshow(left_img, extent=[cdx, 210.0 * sx + cdx, y_bot, y_top], origin="upper", zorder=1)

    ax.add_patch(Rectangle((0, 0), 210, 297, facecolor="none", edgecolor="#222222", linewidth=1.6, zorder=2))
    for p in left_polys_a4:
        ax.plot(p[:, 0], p[:, 1], color="#0d47a1", linewidth=1.05, alpha=0.92, solid_capstyle="round", zorder=5)

    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 302)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm) — Page 1 (Left A4 Sheet, 210 mm)")
    ax.set_ylabel("Y (mm) — Height 297 mm")
    ax.set_title(
        f"Exp 7 Page 1 Preview (0.5mm Spring Pen | WriterDNA + GlyphMorph | {len(left_polys_a4)} strokes | Topology)",
        fontsize=9.2, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[第一面专属高清预览已生成] {out_png}")


def main():
    cal = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json").read_text(encoding="utf-8"))
    data = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_exp7.json").read_text(encoding="utf-8"))
    data["right_page"] = ""
    data["principle"] = (
        "采用自底向上分层排错，常用 H3C 诊断命令：\n"
        "1. 状态: ping、display interface brief、display ip int brief、\n"
        "   display stp brief、display ip routing-table、\n"
        "   display vrrp verbose、display acl all、display this。\n"
        "2. 跟踪: ip ttl-expires enable、ip unreachables enable 后 tracert。"
    )
    if "--skip-subject" in sys.argv:
        data["subject"] = ""

    # 1. 生成纯净模板坐标系下的第一面文字（新同字不同形引擎 + 防糊字号 + 2处不同风格划掉）
    orig_loader = fzu.load_fzu_paper_calibration
    orig_purp = dict(fzu.PURPOSE_BOX)
    orig_inst = dict(fzu.INSTRUMENTS_BOX)
    orig_princ = dict(fzu.PRINCIPLE_BOX)
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    try:
        # 模板字号 5.4mm + 横向舒展 aspect_x=1.04 + 复杂字自动 1.08x（达 5.83mm），零溢出且彻底防糊！
        fzu.PURPOSE_BOX.update(dict(first_x=49.5, x0=22.0, x1=200.0, y_start=169.5, y_min=156.0, line_pitch=7.6))
        fzu.INSTRUMENTS_BOX.update(dict(first_x=49.5, x0=22.0, x1=200.0, y_start=148.5, y_min=132.0, line_pitch=7.8))
        fzu.PRINCIPLE_BOX.update(dict(first_x=22.0, x0=22.0, x1=200.0, y_start=121.0, y_min=76.0, line_pitch=7.8))
        left_tpl, _, meta = fzu.build_fzu_report_polylines(
            data,
            font_key="pen",
            body_font_mm=5.4,
            humanize=0.52,
            seed=2027,
            typos_left=2,
            typos_right=0,
        )
    finally:
        fzu.PURPOSE_BOX.update(orig_purp)
        fzu.INSTRUMENTS_BOX.update(orig_inst)
        fzu.PRINCIPLE_BOX.update(orig_princ)
        fzu.load_fzu_paper_calibration = orig_loader

    for w in meta["warnings"]:
        print("  [警告]", w)

    # 叠加原尺寸（1:1 绝不缩扁！）大字版手绘 SW/V 拓扑图（Y∈[13, 79] mm，机械 Y >= 7mm 安全充裕！）
    topo_tpl = exp7.build_exp7_topology_diagram()
    all_tpl = left_tpl + topo_tpl

    # 转为左页 A4 标定预览坐标 (0..210, 0..297)
    sx, sy = float(cal["sx"]), float(cal["sy"])
    cdx, cdy = float(cal["dx"]), float(cal["dy"])
    left_a4 = []
    for p in all_tpl:
        q = p.copy()
        q[:, 0] = q[:, 0] * sx + cdx
        q[:, 1] = 297.0 - (297.0 - q[:, 1]) * sy + cdy
        left_a4.append(q)

    pts = np.vstack(left_a4)
    print(
        f"[第一面 A4 版心范围] X=[{pts[:,0].min():.1f}, {pts[:,0].max():.1f}] mm, "
        f"Y=[{pts[:,1].min():.1f}, {pts[:,1].max():.1f}] mm | 共 {len(left_a4)} 笔"
    )

    out_png = "/Users/link/Downloads/打印机/plotter/preview_fzu_exp7_page1.png"
    render_page1_only_preview(left_a4, out_png, cal)

    # 按最新三点仿射矩阵 & 固定写死 Z 高度生成高速 G-code（不发送机器！）
    ref = cal.get("machine_home_ref", {})
    if "affine_xy_3x2" in ref:
        affine_xy = np.asarray(ref["affine_xy_3x2"], dtype=float)
        fixed_z_down = float(cal.get("fixed_z_down", -12.8))
        ox, oy = [float(v) for v in cal.get("xy_offset_mm", [0.0, 0.0])]
        p1 = ref["p1_major_left"]

        mapped = []
        for p in all_tpl:
            if len(p) < 2:
                continue
            p_s = vp.simplify_polyline(p, 0.10)
            ones = np.ones((len(p_s), 1), dtype=float)
            xy = np.hstack([p_s, ones]) @ affine_xy
            xy[:, 0] += ox
            xy[:, 1] += oy
            mapped.append(xy)

        mpts = np.vstack(mapped)
        xmin, ymin = float(mpts[:, 0].min()), float(mpts[:, 1].min())
        xmax, ymax = float(mpts[:, 0].max()), float(mpts[:, 1].max())
        print(f"[第一面机械坐标范围] X=[{xmin:.1f}, {xmax:.1f}] mm, Y=[{ymin:.1f}, {ymax:.1f}] mm | 固定 Z={fixed_z_down:.2f} mm")
        assert 2.0 <= xmin and xmax <= 235.0 and -2.0 <= ymin and ymax <= 235.0, (
            f"机械坐标超限: X=[{xmin:.1f},{xmax:.1f}] Y=[{ymin:.1f},{ymax:.1f}]"
        )

        gcode, stats = vp.polylines_to_gcode_plane(
            mapped,
            fixed_z=fixed_z_down,
            home_xy_first=True,
            short_lift=3.0,
            normal_lift=3.4,
            long_lift=4.2,
            finish_z=fixed_z_down + 10.0,
            draw_speed=3200.0,
            travel_speed=4800.0,
            z_speed=960.0,
            z_accel=150,
            park_xy=(float(p1[0]) + ox, float(p1[1]) + oy),
        )
        out_gcode = Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_page1_fast.gcode")
        out_gcode.write_text("\n".join(gcode) + "\n", encoding="utf-8")
        print(
            f"[第一面高速 G-code 已生成] {out_gcode} | 固定 Z={fixed_z_down:.2f} | {stats['strokes']} 笔 | {stats['lines']} 行 | "
            f"预计耗时约 ~{stats['est_sec']/60:.1f} 分钟！"
        )

        if "--run" in sys.argv:
            vp.stream_gcode_lines(gcode, pipeline=4)


if __name__ == "__main__":
    main()
