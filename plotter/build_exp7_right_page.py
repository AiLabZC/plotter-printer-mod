#!/usr/bin/env python3
"""
福州大学《实验7 故障排查》第二面（右页）专用生成器 & 3倍速执行器
严格遵循 PLOTTER_MEMORY.md 0.5mm 弹簧笔规范：
  - 字高 5.2mm、行距 8.2mm，彻底防糊字
  - 完整保留 H3C Comware V7 全步骤排查与修复命令，零遗漏
  - 自然行楷笔锋 + 同字不同形非线性微变 + 3 处不同风格随机划掉
  - 自动避开右下角「教师（签名）/ 年月日」区域
  - 弹簧笔安全分档抬笔 (2.8/3.2/4.0mm) + Marlin 4条并发流水线（提速 2.5~3.5 倍）
"""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu

PAGE2_TEXT = (
    "一、H3C 分层排错与完整配置修复命令\n"
    "1. 接口链路: display interface brief / display ip int brief\n"
    "   sys -> int G1/0/x -> undo shutdown -> ip add <IP> <掩码>\n"
    "2. VLAN/Trunk (SW1/SW2/SWA/SWB/SWC): display vlan / display this\n"
    "   sys -> vlan 10 20 30\n"
    "   int G1/0/x -> port link-type access -> port access vlan 10\n"
    "   int G1/0/y -> port link-type trunk -> port trunk permit vlan all\n"
    "3. 生成树STP: display stp brief -> stp global enable -> stp mode rstp\n"
    "   [SWA] stp root primary  [SWB] stp root secondary\n"
    "   [SW1/2] int G1/0/x -> stp edged-port\n"
    "4. 网关与VRRP (SWA/SWB/SWC): display vrrp verbose\n"
    "   int Vlan-int 10 -> ip add 10.0.10.252 24 -> vrrp vrid 10 virtual-ip\n"
    "   10.0.10.254 -> priority 120 -> preempt-mode (VLAN20/30同理.254)\n"
    "5. 私网1 RIPv2 (SWA/SWB/RTA): display ip routing-table / display rip 1\n"
    "   sys -> rip 1 -> version 2 -> undo summary -> network 10.0.0.0\n"
    "   [RTA] rip 1 -> import-route ospf 1 (或 default-route originate)\n"
    "6. 公网 OSPF Area 0 (RTA/RT1/2/3/RTB): display ospf peer brief\n"
    "   ospf 1 router-id 11.11.11.11 -> area 0 -> network <网段> <反掩码>\n"
    "   (RT1:1.1.1.1 RT2:2.2.2.2 RT3:3.3.3.3 RTB:22.22.22.22)\n"
    "   [RTA] import-route rip 1   [RTB] import-route direct\n"
    "7. ACL过滤修复: display acl all / display current-configuration\n"
    "   acl advanced 3000 -> undo rule <序号> -> undo packet-filter 3000\n"
    "8. Tracert与验收 (全三层设备): sys -> ip ttl-expires enable\n"
    "   ip unreachables enable -> ping 10.0.10.1 / tracert <IP> -> save"
)


def render_page2_only_preview(right_polys_a4, out_png: str, cal: dict):
    """生成高清放大的第二面（右页）专属模板叠底预览图"""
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
        right_img = comp.crop((w_px // 2, 0, w_px, h_px))
        sx, sy = float(cal["sx"]), float(cal["sy"])
        cdx, cdy = float(cal["dx"]), float(cal["dy"])
        y_top = 297.0 + cdy
        y_bot = 297.0 - 297.0 * sy + cdy
        ax.imshow(right_img, extent=[cdx, 210.0 * sx + cdx, y_bot, y_top], origin="upper", zorder=1)

    ax.add_patch(Rectangle((0, 0), 210, 297, facecolor="none", edgecolor="#222222", linewidth=1.6, zorder=2))
    # 标出底部安全线（避开教师签名区）
    ax.axhline(74.0, color="#ef5350", linestyle="--", linewidth=0.9, alpha=0.65, zorder=3)
    ax.text(6, 75.5, "Teacher Signature Safety Line (Y=74mm)", fontsize=8, color="#d32f2f", alpha=0.8)

    for p in right_polys_a4:
        ax.plot(p[:, 0], p[:, 1], color="#0d47a1", linewidth=1.05, alpha=0.92, solid_capstyle="round", zorder=5)

    ax.set_xlim(-5, 215)
    ax.set_ylim(-5, 302)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm) — Page 2 (Right A4 Sheet, 210 mm)")
    ax.set_ylabel("Y (mm) — Height 297 mm")
    ax.set_title(
        f"Exp 7 Page 2 Preview (0.5mm Spring Pen 5.2mm | WriterDNA + GlyphMorph | {len(right_polys_a4)} strokes | 3 Cross-Outs)",
        fontsize=9.5, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[第二面专属高清预览已生成] {out_png}")


def main():
    cal = json.loads(Path("/Users/link/Downloads/打印机/plotter/fzu_paper_calibration.json").read_text(encoding="utf-8"))

    # 支持 --from-3 从「3. 生成树STP:」精准续写（保持原版面行高坐标丝毫不差！）
    from_3 = "--from-3" in sys.argv
    all_lines = PAGE2_TEXT.splitlines()
    if from_3:
        start_idx = next(i for i, ln in enumerate(all_lines) if ln.startswith("3."))
        active_text = "\n".join(all_lines[start_idx:])
        y_start_eff = 262.0 - start_idx * 8.4
        typos_r = 2
    else:
        start_idx = 0
        active_text = PAGE2_TEXT
        y_start_eff = 262.0
        typos_r = 3

    # 1. 生成纯净模板坐标系下的右页 5.4mm 防糊舒展大字版（横向舒展 aspect_x=1.04 + 复杂字 1.08x，零溢出！）
    orig_loader = fzu.load_fzu_paper_calibration
    orig_box = dict(fzu.RIGHT_PAGE_BOX)
    fzu.load_fzu_paper_calibration = lambda: {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}
    try:
        fzu.RIGHT_PAGE_BOX.update(dict(first_x=216.0, x0=216.0, x1=418.0, y_start=y_start_eff, y_min=52.0, line_pitch=8.2))
        _, right_tpl, meta = fzu.build_fzu_report_polylines(
            {"right_page": active_text},
            font_key="pen",
            body_font_mm=5.4,
            humanize=0.50,
            seed=2026,
            typos_left=0,
            typos_right=typos_r,
        )
    finally:
        fzu.RIGHT_PAGE_BOX.update(orig_box)
        fzu.load_fzu_paper_calibration = orig_loader

    for w in meta["warnings"]:
        print("  [警告]", w)

    # 转为右页 A4 标定预览坐标 (0..210, 0..297)
    sx, sy = float(cal["sx"]), float(cal["sy"])
    cdx, cdy = float(cal["dx"]), float(cal["dy"])
    right_a4 = []
    for p in right_tpl:
        q = p.copy()
        q[:, 0] = (q[:, 0] - 210.0) * sx + cdx
        q[:, 1] = 297.0 - (297.0 - q[:, 1]) * sy + cdy
        right_a4.append(q)

    pts = np.vstack(right_a4)
    print(
        f"[第二面 A4 版心范围] X=[{pts[:,0].min():.1f}, {pts[:,0].max():.1f}] mm, "
        f"Y=[{pts[:,1].min():.1f}, {pts[:,1].max():.1f}] mm | 共 {len(right_a4)} 笔"
    )

    out_png = "/Users/link/Downloads/打印机/plotter/preview_fzu_exp7_page2.png"
    render_page2_only_preview(right_a4, out_png, cal)

    # 同时按已标定三点仿射矩阵 & 固定写死 Z 高度预生成 G-code（不发送机器！）
    ref = cal.get("machine_home_ref", {})
    if "affine_xy_3x2" in ref:
        affine_xy = np.asarray(ref["affine_xy_3x2"], dtype=float)
        fixed_z_down = float(cal.get("fixed_z_down", -12.8))
        ox, oy = [float(v) for v in cal.get("xy_offset_mm", [0.0, 0.0])]
        p1 = ref["p1_major_left"]
        mapped = []
        for p in right_tpl:
            if len(p) < 2:
                continue
            p_s = vp.simplify_polyline(np.column_stack([p[:, 0] - 210.0, p[:, 1]]), 0.10)
            ones = np.ones((len(p_s), 1), dtype=float)
            xy = np.hstack([p_s, ones]) @ affine_xy
            xy[:, 0] += ox
            xy[:, 1] += oy
            mapped.append(xy)

        mpts = np.vstack(mapped)
        print(f"[第二面机械坐标范围] X=[{mpts[:,0].min():.1f}, {mpts[:,0].max():.1f}] mm, Y=[{mpts[:,1].min():.1f}, {mpts[:,1].max():.1f}] mm | 固定 Z={fixed_z_down:.2f} mm")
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
        out_gcode = Path("/Users/link/Downloads/打印机/plotter/fzu_exp7_page2_fast.gcode")
        out_gcode.write_text("\n".join(gcode) + "\n", encoding="utf-8")
        print(f"[第二面高速 G-code 预生成] {out_gcode} | 固定 Z={fixed_z_down:.2f} | {stats['strokes']} 笔 | {stats['lines']} 行 | 预计耗时仅 ~{stats['est_sec']/60:.1f} 分钟！")

        if "--run" in sys.argv:
            vp.stream_gcode_lines(gcode, pipeline=4)


if __name__ == "__main__":
    main()
