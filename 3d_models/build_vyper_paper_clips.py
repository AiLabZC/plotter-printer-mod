#!/usr/bin/env python3
"""
Anycubic Vyper 写字机热床纸张定位与防起拱压边夹套件 (Scheme 1 - 纯 3D 打印免五金/免支撑)
========================================================================================
基于实拍 Vyper 黑色磁吸热床 (260×260 mm，边缘厚 ~4.5 mm，兼容加装 PEI 钢板 5.1 mm) 与
A4 (210×297 mm) 摆放位置设计：
  - 左边留空约 14 mm，右边留空约 35 mm（实拍图 1/2 核实！）
  - 全部件按 U 型截面平躺打印（Z 向拉伸 32 mm），100% 零支撑，且层纹沿 U 型弹性臂连续走线不断裂！
  - 高出纸面仅 ~2.4 mm，绝不碰撞笔架或 X 车架。

整套 5 件一次同盘打印 (~34 g PLA):
  1. 2 × 左侧定位压边夹 (left_align_clip)  : 内置 14 mm 纸边定位挡肩 + 弹性压舌，两夹成一线自动拉直纸左边
  2. 1 × 顶边定位压边夹 (top_align_clip)   : 内置 8 mm 顶边挡肩 + 弹性压舌，与左侧双夹构成三点永久 L 直角基准
  3. 2 × 右侧加长压纸夹 (right_reach_clip) : 48 mm 加长低矮弹性压臂，跨过右侧 35 mm 裸露热床直压纸右缘，彻底消灭起拱！
"""

import math
from pathlib import Path
import numpy as np
import trimesh
from build123d import (
    Axis,
    BuildLine,
    BuildPart,
    BuildSketch,
    Compound,
    Location,
    Plane,
    Polyline,
    export_step,
    export_stl,
    extrude,
    fillet,
    make_face,
)

# ==============================================================================
# 参数区（单位 mm）— 可按实测热床厚度一键微调
# ==============================================================================
BED_THICKNESS = 4.6       # Vyper 黑色磁吸热床边缘标称厚度（弹性槽适配 4.2 ~ 5.3 mm）
CLIP_WIDTH = 32.0         # 单个压边夹沿热床边缘的宽度（打印高度 Z = 32 mm）
SPINE_THICK = 3.4         # 外侧 U 型弹性脊柱壁厚
BOTTOM_THICK = 2.8        # 热床下方托臂壁厚
TOP_BASE_THICK = 2.2      # 纸面上方压臂根部厚度（高出热床顶面仅 2.2~2.4 mm，绝不撞笔架！）


def make_align_clip(
    bed_grip_depth: float = 15.0,
    paper_stop_x: float = 14.0,
    tongue_len: float = 12.0,
    width: float = CLIP_WIDTH,
) -> object:
    """
    带物理定位挡肩的 U 型弹性压边夹（左定位夹 / 顶定位夹）：
    - 坐标系：X=0 为热床外边缘，X>0 向热床内侧延伸；Y=0 为热床底面，Y=BED_THICKNESS 为热床顶面(纸底面)
    - U 型热床卡槽：底部带微凸弹性抓点 (gap=4.15mm)，无须螺丝即可稳稳咬紧 4.2~5.3mm 热床边
    - 内置定位挡肩：在 X = paper_stop_x 处有 1.0mm 台阶，A4 纸边滑入弹性压舌后一顶即停、次次精准归位！
    """
    t = BED_THICKNESS
    s = SPINE_THICK
    b = BOTTOM_THICK
    tb = TOP_BASE_THICK
    x_tip = paper_stop_x + tongue_len

    # 2D 闭合外轮廓（逆时针），100% 纯 2D 拉伸 -> 零支撑 + 连续层纹高弹性
    pts = [
        # 外侧底角 -> 底臂外下缘 -> 底臂入口倒角
        (-s, -b),
        (bed_grip_depth + 2.0, -b),
        (bed_grip_depth + 4.0, -b + 1.4),
        (bed_grip_depth + 4.0, -0.3),
        # 底臂内上缘（含 0.35mm 弹性防滑咬合微凸点）
        (bed_grip_depth, 0.35),
        (bed_grip_depth - 4.0, 0.35),
        (bed_grip_depth - 6.0, 0.0),
        (0.0, 0.0),
        # 卡槽内脊柱竖壁 -> 热床顶面贴合区（同时兼作纸边挡肩！）
        (0.0, t),
        (paper_stop_x - 0.6, t),
        # 纸边定位挡肩（向上微抬 0.7mm 让纸边顶死在 X=paper_stop_x，不乱窜）
        (paper_stop_x, t + 0.55),
        # 弹性压纸舌下缘：从挡肩向前微向下预压 (-0.45mm)，套上热床后形成持续柔和向下的压纸弹力
        (x_tip - 2.5, t - 0.45),
        # 压舌前端微小上翘导纸口（方便单手把 A4 纸直接塞进去，且总高度不超 2.4mm）
        (x_tip, t + 0.35),
        (x_tip, t + 1.55),
        # 压臂顶面平滑回到外脊柱顶角（全程高出纸面 <= 2.4mm！）
        (paper_stop_x, t + 1.95),
        (0.0, t + tb),
        (-s, t + tb),
    ]

    with BuildPart() as bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        extrude(amount=width)
        # 给外脊柱两条长竖边做 1.2mm 圆角，手感顺滑、减少应力集中
        outer_edges = [
            e for e in bp.edges().filter_by(Axis.Z)
            if e.center().X < -s + 0.2
        ]
        if outer_edges:
            fillet(outer_edges, radius=1.2)
    return bp.part


def make_long_reach_clip(
    bed_grip_depth: float = 20.0,
    reach_x: float = 48.0,
    width: float = CLIP_WIDTH,
) -> object:
    """
    右侧加长弹性压纸夹（48 mm 超长低矮压臂）：
    - 专为 Vyper 右侧裸露 ~35 mm 黑色热床设计，压臂跨越 35 mm 裸露区后继续向内压住 A4 右缘 13 mm！
    - 根部厚 2.6 mm 渐变至前端 1.4 mm，预压 1.1 mm，套上热床后将整个纸张右侧中段/角部压得服服帖帖不起拱！
    - 底部加长至 22 mm 托臂抵消杠杆力矩，稳固不翘尾。
    """
    t = BED_THICKNESS
    s = SPINE_THICK + 0.4
    b = BOTTOM_THICK + 0.4
    tb = TOP_BASE_THICK + 0.4  # 根部 2.6mm，前端薄至 1.4mm

    pts = [
        (-s, -b),
        (bed_grip_depth + 2.0, -b),
        (bed_grip_depth + 4.5, -b + 1.6),
        (bed_grip_depth + 4.5, -0.3),
        # 底臂弹性抓紧微凸点
        (bed_grip_depth, 0.40),
        (bed_grip_depth - 5.0, 0.40),
        (bed_grip_depth - 7.5, 0.0),
        (0.0, 0.0),
        # 脊柱内竖壁 -> 顶部间隙（前段略高 0.4mm 不刮热床，后段平缓向下预压到纸面）
        (0.0, t + 0.2),
        (16.0, t + 0.4),
        (34.0, t - 0.35),
        # 接触纸张压区 (X = 36 ~ 46mm)，温柔向下预压 -0.9mm 提供稳定弹力
        (reach_x - 3.0, t - 0.90),
        # 导纸微翘口
        (reach_x, t - 0.05),
        (reach_x, t + 1.25),
        # 压臂顶面平滑渐厚回脊柱（全程高出纸面 <= 2.6mm，绝不撞 X 车架！）
        (34.0, t + 1.55),
        (16.0, t + 2.35),
        (0.0, t + tb),
        (-s, t + tb),
    ]

    with BuildPart() as bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        extrude(amount=width)
        outer_edges = [
            e for e in bp.edges().filter_by(Axis.Z)
            if e.center().X < -s + 0.2
        ]
        if outer_edges:
            fillet(outer_edges, radius=1.4)
    return bp.part


def render_preview(plate_stl: Path, single_parts: dict, out_png: Path):
    """生成清晰 3D 立体渲染 + 关键截面尺寸标注预览图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(12.5, 6.4), dpi=160)

    # 左图：整盘 5 件套等轴测 3D 预览
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    colors = ["#1976d2", "#1e88e5", "#2e7d32", "#ef6c00", "#f57c00"]
    for idx, (label, mesh) in enumerate(single_parts.items()):
        verts = mesh.vertices[mesh.faces]
        # 轻度下采样大面数网格保持绘图流畅
        if len(verts) > 2500:
            step = max(1, len(verts) // 2500)
            verts = verts[::step]
        poly = Poly3DCollection(verts, facecolor=colors[idx % len(colors)], edgecolor="#263238", linewidth=0.12, alpha=0.92)
        ax1.add_collection3d(poly)

    full_mesh = trimesh.load(str(plate_stl), force="mesh")
    bmin, bmax = full_mesh.bounds
    mid = (bmin + bmax) * 0.5
    span = float(np.max(bmax - bmin)) * 0.58
    ax1.set_xlim(mid[0] - span, mid[0] + span)
    ax1.set_ylim(mid[1] - span, mid[1] + span)
    ax1.set_zlim(0, span * 1.4)
    ax1.view_init(elev=30, azim=-55)
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    ax1.set_title("Full 5-Piece Print Plate (Zero Supports, Print Flat)", fontsize=10.5, fontweight="bold")

    # 右图：2D 截面与 Vyper 热床装配示意（一眼看懂怎么卡住热床+压平纸张！）
    ax2 = fig.add_subplot(1, 2, 2)
    # 画 4.6mm Vyper 热床截面示意
    ax2.add_patch(plt.Rectangle((0, 0), 54, BED_THICKNESS, facecolor="#37474f", edgecolor="#111", alpha=0.85, label="Vyper Heated Bed (4.6mm)"))
    ax2.plot([14, 54], [BED_THICKNESS + 0.15, BED_THICKNESS + 0.15], color="#fdd835", linewidth=2.5, label="A4 Paper Surface")

    # 叠加左定位夹截面（蓝）与右加长压纸夹截面（橙）
    l_pts = np.array([
        [-3.4, -2.8], [17, -2.8], [19, -1.4], [19, -0.3], [15, 0.35], [11, 0.35], [9, 0],
        [0, 0], [0, 4.6], [13.4, 4.6], [14.0, 5.15], [23.5, 4.15], [26.0, 4.95], [26.0, 6.15],
        [14.0, 6.55], [0, 6.8], [-3.4, 6.8], [-3.4, -2.8],
    ])
    ax2.fill(l_pts[:, 0], l_pts[:, 1], color="#1976d2", alpha=0.45, edgecolor="#0d47a1", linewidth=1.6, label="Left/Top Align Clip (14mm Paper Stop)")

    r_pts = np.array([
        [-3.8, -3.2], [22, -3.2], [24.5, -1.6], [24.5, -0.3], [20, 0.4], [15, 0.4], [12.5, 0],
        [0, 0], [0, 4.8], [16, 5.0], [34, 4.25], [45, 3.7], [48, 4.55], [48, 5.85],
        [34, 6.15], [16, 6.95], [0, 7.2], [-3.8, 7.2], [-3.8, -3.2],
    ])
    # 向下偏移 15mm 独立展示右加长夹截面
    ax2.add_patch(plt.Rectangle((0, -16), 54, BED_THICKNESS, facecolor="#37474f", edgecolor="#111", alpha=0.85))
    ax2.plot([35, 54], [-16 + BED_THICKNESS + 0.15, -16 + BED_THICKNESS + 0.15], color="#fdd835", linewidth=2.5)
    ax2.fill(r_pts[:, 0], r_pts[:, 1] - 16, color="#ef6c00", alpha=0.45, edgecolor="#bf360c", linewidth=1.6, label="Right Long-Reach Clip (48mm Arm)")

    ax2.annotate("Paper Stop\n(X=14mm)", xy=(14.0, 5.0), xytext=(15.5, 9.2),
                 arrowprops=dict(arrowstyle="->", color="#0d47a1"), fontsize=8.5, color="#0d47a1", fontweight="bold")
    ax2.annotate("Spring Tip\n(<=2.4mm high)", xy=(45.0, -11.5), xytext=(33.0, -7.2),
                 arrowprops=dict(arrowstyle="->", color="#bf360c"), fontsize=8.5, color="#bf360c", fontweight="bold")
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-8, 56)
    ax2.set_ylim(-22, 12)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.set_xlabel("Inward Distance from Bed Edge (mm)")
    ax2.set_ylabel("Height Cross-Section (mm)")
    ax2.set_title("Compliant Spring Clip Cross-Sections (Fits 4.2~5.3mm Bed)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[预览图已生成] {out_png}")


def main():
    out_dir = Path("/Users/link/Downloads/打印机/3d_models")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 构建 3 种功能件
    left_clip = make_align_clip(bed_grip_depth=15.0, paper_stop_x=14.0, tongue_len=12.0, width=CLIP_WIDTH)
    top_clip = make_align_clip(bed_grip_depth=14.0, paper_stop_x=8.0, tongue_len=13.0, width=CLIP_WIDTH)
    right_clip = make_long_reach_clip(bed_grip_depth=20.0, reach_x=48.0, width=CLIP_WIDTH)

    # 导出单个独立 STL（方便单独补打）
    export_stl(left_clip, str(out_dir / "vyper_clip_left_align.stl"))
    export_stl(top_clip, str(out_dir / "vyper_clip_top_align.stl"))
    export_stl(right_clip, str(out_dir / "vyper_clip_right_reach.stl"))

    # 2. 排布整盘 5 件套（2左 + 1顶 + 2右长臂），平铺 Z=[0, 32]，间距 >= 8mm，免支撑一次打完！
    placed = {
        "left_1":  left_clip.moved(Location((0.0,   0.0, 0.0))),
        "left_2":  left_clip.moved(Location((0.0,  20.0, 0.0))),
        "top_1":   top_clip.moved(Location((0.0,   40.0, 0.0))),
        "right_1": right_clip.moved(Location((42.0,  0.0, 0.0))),
        "right_2": right_clip.moved(Location((42.0, 22.0, 0.0))),
    }
    kit = Compound(children=list(placed.values()))
    plate_stl = out_dir / "vyper_paper_fixture_kit.stl"
    plate_step = out_dir / "vyper_paper_fixture_kit.step"
    export_stl(kit, str(plate_stl))
    export_step(kit, str(plate_step))

    # 3. Trimesh 严格水密性与质量核验
    total_vol_mm3 = 0.0
    part_meshes = {}
    print("=== 3D 几何与水密性核验 ===")
    for name, solid in placed.items():
        tmp_stl = out_dir / f"_tmp_{name}.stl"
        export_stl(solid, str(tmp_stl))
        m = trimesh.load(str(tmp_stl), force="mesh")
        tmp_stl.unlink()
        assert m.is_watertight and m.volume > 0, f"{name} 不是水密实体！"
        bmin, bmax = m.bounds
        mass_g = (m.volume / 1000.0) * 1.24  # PLA 1.24 g/cm³ (100% 实心上限)
        total_vol_mm3 += m.volume
        part_meshes[name] = m
        print(
            f"  {name:8s} | watertight={m.is_watertight} | faces={len(m.faces):4d} | "
            f"bbox=({bmax[0]-bmin[0]:.1f}x{bmax[1]-bmin[1]:.1f}x{bmax[2]-bmin[2]:.1f}mm) | "
            f"vol={m.volume/1000:.2f}cm³ (~{mass_g:.1f}g PLA)"
        )

    kit_mesh = trimesh.load(str(plate_stl), force="mesh")
    kbmin, kbmax = kit_mesh.bounds
    total_mass_g = (total_vol_mm3 / 1000.0) * 1.24
    print(
        f"[整盘 5 件套汇总] 占地 {kbmax[0]-kbmin[0]:.1f} × {kbmax[1]-kbmin[1]:.1f} × {kbmax[2]-kbmin[2]:.1f} mm | "
        f"总体积 {total_vol_mm3/1000:.2f} cm³ (~{total_mass_g:.1f} g PLA，建议 3 圈壁厚 / 100% 实心弹性最佳)"
    )

    preview_png = out_dir / "vyper_paper_fixture_preview.png"
    render_preview(plate_stl, part_meshes, preview_png)


if __name__ == "__main__":
    main()
