#!/usr/bin/env python3
"""
端正硬笔行书连笔签名渲染器 (xingshu_signatures.py)
=================================================
复用 brush_profile.json 中已实测标定的硬弹簧 0.5mm 中性笔参数：
  - 破除横平竖直：+11°~15° 拱势弧横 + 微弧挺拔竖画 + 圆转连笔
  - 真实粗细变化：重按慢行主笔 (-0.27mm / F720) ↔ 极细游丝牵丝 (0.00mm / F3800) ↔ 波捺轻入重腹尖出
  - 零翘尾收笔：重笔结束前自动回锋 0.22mm 卸载悬臂弹簧形变 + M400 干脆垂直提笔
  - 自动床面微斜补偿：任意纸面位置保持一致墨色与零翘尾

示例用法：
  # 现场书写 9.5mm 紧凑版「崔良睿海」
  python3 xingshu_signatures.py "崔良睿海" --size 9.5 --x 65 --y 145 --run

  # 现场书写 7.5mm 日常本小字版
  python3 xingshu_signatures.py "崔良睿海" --size 7.5 --x 65 --y 132 --run

  # 仅导出 G-code 供树莓派网页端上传
  python3 xingshu_signatures.py "崔良睿海" --size 9.5 --x 65 --y 145 -o cui_liang_rui_hai.gcode
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROFILE_PATH = Path(__file__).resolve().parent / "brush_profile.json"
CX_PX, CY_PX = 50.0, 62.0

# 精选端正硬笔行书连笔字形库（统一中宫紧凑、弧度俯仰、主笔舒展与游丝连笔）
XINGSHU_GLYPHS: Dict[str, List[List[Tuple[str, List[Tuple[float, float]]]]]] = {
    "崔": [
        [("heavy",  [(46.5, 11.5), (47.2, 19.5), (46.8, 27.5)])],
        [("heavy",  [(33.5, 20.0), (30.5, 30.5)]),
         ("heavy",  [(30.5, 30.5), (47.5, 24.5), (65.0, 18.8)]),
         ("qiansi", [(65.0, 18.8), (61.8, 26.0)])],
        [("taper",  [(44.0, 32.0), (36.0, 47.0), (26.0, 62.0)]),
         ("qiansi", [(26.0, 62.0), (32.5, 54.5), (37.5, 46.5)]),
         ("taper",  [(37.5, 46.5), (37.0, 72.0), (37.8, 97.5), (39.2, 121.0)])],
        [("heavy",  [(51.5, 29.0), (56.2, 35.5)]),
         ("qiansi", [(56.2, 35.5), (49.5, 39.5), (44.5, 43.0)]),
         ("heavy",  [(44.5, 43.0), (56.5, 39.8), (67.5, 37.5)]),
         ("qiansi", [(67.5, 37.5), (61.5, 39.5), (56.5, 41.2)]),
         ("heavy",  [(56.5, 41.2), (55.8, 56.0), (56.6, 70.0)])],
        [("med",    [(47.0, 51.5), (56.5, 49.0), (65.5, 47.2)]),
         ("qiansi", [(65.5, 47.2), (62.5, 52.5), (53.0, 56.5), (47.2, 60.5)]),
         ("med",    [(47.2, 60.5), (56.8, 58.2), (66.0, 56.2)]),
         ("qiansi", [(66.0, 56.2), (62.0, 62.0), (51.5, 67.5), (44.0, 72.5)]),
         ("heavy",  [(44.0, 72.5), (63.0, 69.2), (82.0, 65.2)])],
    ],
    "良": [
        [("heavy",  [(44.5, 11.0), (49.5, 16.5), (52.5, 21.0)])],
        [("heavy",  [(35.0, 29.5), (50.5, 25.5), (65.5, 23.0)]),
         ("heavy",  [(65.5, 23.0), (64.2, 36.5), (60.8, 50.5)])],
        [("med",    [(37.5, 40.5), (49.5, 38.0), (61.8, 36.2)]),
         ("qiansi", [(61.8, 36.2), (53.0, 44.5), (37.5, 53.0)]),
         ("med",    [(37.5, 53.0), (49.5, 50.8), (61.2, 49.2)])],
        [("heavy",  [(35.8, 29.5), (34.5, 64.0), (35.2, 99.0)]),
         ("taper",  [(35.2, 99.0), (46.5, 90.8), (58.0, 81.5)])],
        [("taper",  [(73.0, 51.5), (63.5, 59.5), (53.5, 67.5)])],
        [("swell",  [(43.5, 54.5), (56.5, 74.0), (71.5, 92.0), (88.5, 100.5)])],
    ],
    "睿": [
        [("heavy",  [(49.0, 8.5),  (49.5, 15.0), (49.2, 21.5)]),
         ("qiansi", [(49.2, 21.5), (49.5, 15.5)]),
         ("heavy",  [(49.5, 15.5), (58.0, 13.0), (66.0, 11.5)])],
        [("heavy",  [(26.5, 20.5), (23.5, 26.5), (20.8, 31.5)]),
         ("qiansi", [(20.8, 31.5), (24.0, 26.5), (27.5, 24.0)]),
         ("heavy",  [(27.5, 24.0), (53.0, 19.2), (79.0, 16.5)]),
         ("taper",  [(79.0, 16.5), (74.5, 22.5), (69.5, 27.5)])],
        [("med",    [(38.0, 32.0), (50.5, 29.8), (62.5, 28.0)]),
         ("qiansi", [(62.5, 28.0), (48.0, 32.5), (37.0, 36.0)]),
         ("taper",  [(37.0, 36.0), (31.5, 40.5), (26.5, 45.0)])],
        [("heavy",  [(62.5, 34.5), (67.8, 38.0), (72.5, 41.5)])],
        [("taper",  [(50.8, 36.5), (38.5, 52.5), (19.5, 69.0)])],
        [("swell",  [(52.0, 40.5), (67.0, 55.5), (86.0, 67.0)])],
        [("heavy",  [(39.0, 59.0), (37.8, 83.5), (38.8, 108.5)])],
        [("heavy",  [(39.0, 60.2), (52.0, 57.5), (64.8, 55.8)]),
         ("heavy",  [(64.8, 55.8), (65.0, 82.0), (63.0, 108.0)]),
         ("taper",  [(63.0, 108.0), (59.0, 104.2), (55.5, 100.8)])],
        [("med",    [(41.0, 72.5), (52.0, 70.5), (62.0, 69.2)]),
         ("qiansi", [(62.0, 69.2), (55.0, 77.0), (40.8, 85.0)]),
         ("med",    [(40.8, 85.0), (52.0, 83.0), (62.0, 81.8)]),
         ("qiansi", [(62.0, 81.8), (54.0, 92.0), (39.0, 102.5)]),
         ("heavy",  [(39.0, 102.5), (52.0, 100.5), (64.2, 99.0)])],
    ],
    "海": [
        [("heavy",  [(24.5, 19.5), (29.2, 24.0), (32.0, 28.0)])],
        [("heavy",  [(19.5, 44.5), (23.8, 48.0), (27.0, 51.0)]),
         ("qiansi", [(27.0, 51.0), (23.5, 68.5), (20.5, 87.0)]),
         ("taper",  [(20.5, 87.0), (28.0, 75.5), (36.5, 62.5)])],
        [("taper",  [(54.0, 11.5), (47.0, 27.0), (38.5, 41.5)]),
         ("qiansi", [(38.5, 41.5), (43.5, 33.5), (47.5, 26.0)]),
         ("heavy",  [(47.5, 26.0), (65.0, 22.0), (82.5, 19.5)])],
        [("heavy",  [(47.5, 42.0), (44.2, 61.0), (41.0, 79.0)]),
         ("heavy",  [(41.0, 79.0), (60.5, 81.5), (80.5, 86.2)])],
        [("heavy",  [(47.5, 42.5), (61.5, 39.5), (74.5, 37.5)]),
         ("heavy",  [(74.5, 37.5), (74.2, 69.0), (68.8, 99.0)]),
         ("taper",  [(68.8, 99.0), (63.0, 94.2), (57.5, 89.5)])],
        [("heavy",  [(55.5, 46.5), (60.2, 53.0)]),
         ("qiansi", [(60.2, 53.0), (57.2, 60.5), (54.5, 67.5)]),
         ("heavy",  [(54.5, 67.5), (60.2, 74.0)])],
        [("heavy",  [(34.0, 65.5), (62.5, 60.5), (89.5, 56.2)])],
    ],
}


def load_profile(path: Path = PROFILE_PATH) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "bed_plane": {"enabled": True, "ref_x": 133.0, "ref_y": 146.0, "z_touch_ref": -13.73,
                      "slope_x_per_mm": -0.0004, "slope_y_per_mm": -0.0028},
        "gel_pen_pressure": {"z_qiansi_offset": 0.0, "z_light_offset": -0.07, "z_med_offset": -0.17,
                             "z_heavy_offset": -0.27, "z_swell_offset": -0.30, "z_exit_offset": 0.05,
                             "z_lift_clear": 3.0, "z_min_clamp": -14.55,
                             "feed_heavy": 720.0, "feed_med": 1500.0, "feed_qiansi": 3800.0,
                             "feed_exit": 3500.0, "feed_z": 700.0, "feed_travel": 4200.0},
        "zero_hook_unload": {"enabled": True, "rebound_mm": 0.22, "y_cancel_mm": -0.08,
                             "unload_z_offset": 0.05, "unload_feed": 900.0, "sync_m400": True},
        "calligraphy_style": {"default_char_h_mm": 9.5, "pitch_ratio": 0.93},
    }


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 8) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, samples_per_seg + 1)[:, None]
        return pts[0] * (1.0 - t) + pts[1] * t
    p = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(p) - 3))
        for t in ts:
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.asarray(out, dtype=float)


def _resample(pts: np.ndarray, step: float = 0.45) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 2:
        return pts
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-4:
        return pts[:1]
    n = max(2, int(round(total / step)) + 1)
    sn = np.linspace(0.0, total, n)
    return np.column_stack([np.interp(sn, s, pts[:, 0]), np.interp(sn, s, pts[:, 1])])


def local_z_touch(x_mm: float, y_mm: float, prof: dict, z_override: Optional[float] = None) -> float:
    bp = prof.get("bed_plane") or {}
    base = float(z_override) if z_override is not None else float(bp.get("z_touch_ref", -13.73))
    if not bp.get("enabled", True):
        return base
    return (
        base
        + float(bp.get("slope_x_per_mm", -0.0004)) * (x_mm - float(bp.get("ref_x", 133.0)))
        + float(bp.get("slope_y_per_mm", -0.0028)) * (y_mm - float(bp.get("ref_y", 146.0)))
    )


def build_xingshu_gcode(
    text: str,
    x_start: float = 65.0,
    y_center: float = 145.0,
    char_h_mm: float = 9.5,
    pitch_mm: Optional[float] = None,
    z_touch_override: Optional[float] = None,
    profile: Optional[dict] = None,
) -> List[str]:
    """将已收录行书字形（其余汉字自动回退到 brush_dynamics v6 零翘尾引擎）生成完整 G-code"""
    prof = profile or load_profile()
    gp = prof["gel_pen_pressure"]
    uh = prof["zero_hook_unload"]
    style = prof.get("calligraphy_style") or {}

    scale = 112.0 / max(4.0, float(char_h_mm))
    pitch = float(pitch_mm) if pitch_mm is not None else round(char_h_mm * float(style.get("pitch_ratio", 0.93)), 2)

    z_touch0 = local_z_touch(x_start, y_center, prof, z_touch_override)
    z_lift = round(z_touch0 + float(gp.get("z_lift_clear", 3.0)), 2)
    z_min = float(gp.get("z_min_clamp", -14.55))
    z_speed = float(gp.get("feed_z", 700.0))
    travel_speed = float(gp.get("feed_travel", 4200.0))
    sync_m400 = bool(uh.get("sync_m400", True))

    def _seg_zf(stype: str, u: float, xm: float, ym: float) -> Tuple[float, float]:
        zt = local_z_touch(xm, ym, prof, z_touch_override)
        z_q = max(z_min, zt + float(gp["z_qiansi_offset"]))
        z_l = max(z_min, zt + float(gp["z_light_offset"]))
        z_m = max(z_min, zt + float(gp["z_med_offset"]))
        z_h = max(z_min, zt + float(gp["z_heavy_offset"]))
        z_s = max(z_min, zt + float(gp["z_swell_offset"]))
        z_e = max(z_min, zt + float(gp["z_exit_offset"]))
        f_h = float(gp["feed_heavy"])
        f_m = float(gp["feed_med"])
        f_q = float(gp["feed_qiansi"])
        f_e = float(gp["feed_exit"])

        if stype == "qiansi":
            return z_q, f_q
        if stype == "heavy":
            return z_h, f_h + 180.0 * u
        if stype == "med":
            return z_m, f_m + 300.0 * u
        if stype == "taper":
            if u < 0.55:
                return z_h, (f_h + 120.0) + 1000.0 * (u / 0.55)
            t = (u - 0.55) / 0.45
            return z_h + (z_e - z_h) * (t ** 1.4), 1850.0 + (f_e - 1850.0) * t
        if stype == "swell":
            if u < 0.30:
                t = u / 0.30
                return z_l + (z_s - z_l) * t, 1900.0 - (1900.0 - f_h) * t
            if u < 0.70:
                return z_s, f_h
            t = (u - 0.70) / 0.30
            return z_s + (z_e - z_s) * (t ** 1.4), 900.0 + (f_e - 900.0) * t
        return z_m, f_m

    lines: List[str] = [
        f"; xingshu_signatures.py '{text}' h={char_h_mm:.1f}mm pitch={pitch:.1f}mm (zero-hook v6)",
        "G21", "G90", "M211 S0", "M201 X1000 Y800 Z150",
        f"G0 Z{z_lift:.2f} F{z_speed:.0f}",
    ]
    if sync_m400:
        lines.append("M400")

    import brush_dynamics as bd

    for idx, ch in enumerate(text):
        xc = x_start + idx * pitch
        yc = y_center
        if ch.isspace():
            continue
        if ch not in XINGSHU_GLYPHS:
            # 未手工精修的汉字自动调用 brush_dynamics v6（同样具备零翘尾回锋卸弹簧 + 平面补偿！）
            zt_c = local_z_touch(xc, yc, prof, z_touch_override)
            cfg = bd.BrushConfig.from_profile(mode="kinematic", z_base_override=zt_c + float(gp["z_med_offset"]))
            lines.extend(bd.render_calligraphy_chars_gcode(
                ch, xc - char_h_mm * 0.45, yc - char_h_mm * 0.50, char_h_mm, pitch, cfg,
                lift_z=z_lift, draw_speed=float(gp["feed_med"]), travel_speed=travel_speed, z_speed=z_speed
            ))
            continue

        lines.append(f"; === {ch} ({xc:.1f}, {yc:.1f}) ===")
        for segs in XINGSHU_GLYPHS[ch]:
            pts0 = np.asarray(segs[0][1], dtype=float)
            sx = xc + (pts0[0, 0] - CX_PX) / scale
            sy = yc - (pts0[0, 1] - CY_PX) / scale
            first_z, _ = _seg_zf(segs[0][0], 0.0, sx, sy)
            lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{travel_speed:.0f}")
            if sync_m400:
                lines.append("M400")
            lines.append(f"G1 Z{first_z:.3f} F{z_speed:.0f}")
            if sync_m400:
                lines.append("M400")
            last_z = first_z
            last_pt = (sx, sy)
            prev_pt = (sx, sy)

            for stype, ctrl_px in segs:
                arr = np.asarray(ctrl_px, dtype=float)
                bed = np.column_stack([xc + (arr[:, 0] - CX_PX) / scale, yc - (arr[:, 1] - CY_PX) / scale])
                pts = _resample(_catmull_rom(bed, samples_per_seg=8), step=0.45)
                n = len(pts)
                for k in range(1, n):
                    u = k / max(1, n - 1)
                    fx, fy = float(pts[k, 0]), float(pts[k, 1])
                    z_tgt, f_val = _seg_zf(stype, u, fx, fy)
                    if abs(z_tgt - last_z) > 0.05:
                        lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_tgt:.3f} F{f_val:.0f}")
                        last_z = z_tgt
                    else:
                        lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{f_val:.0f}")
                    prev_pt = last_pt
                    last_pt = (fx, fy)

            # 回锋卸弹簧：彻底消除小字重笔提笔上翘！
            if uh.get("enabled", True):
                z_unload = local_z_touch(last_pt[0], last_pt[1], prof, z_touch_override) + float(uh.get("unload_z_offset", 0.05))
                if last_z < z_unload - 0.04:
                    dx, dy = last_pt[0] - prev_pt[0], last_pt[1] - prev_pt[1]
                    L = math.hypot(dx, dy)
                    reb = float(uh.get("rebound_mm", 0.22))
                    ycancel = float(uh.get("y_cancel_mm", -0.08))
                    if L > 1e-4:
                        rx = last_pt[0] - reb * (dx / L)
                        ry = last_pt[1] - reb * (dy / L) + ycancel
                    else:
                        rx, ry = last_pt[0], last_pt[1] + ycancel
                    lines.append(f"G1 X{rx:.3f} Y{ry:.3f} Z{z_unload:.3f} F{float(uh.get('unload_feed', 900.0)):.0f}")

            if sync_m400:
                lines.append("M400")
            lines.append(f"G0 Z{z_lift:.2f} F{z_speed:.0f}")
            if sync_m400:
                lines.append("M400")

    lines.extend(["G0 Z8.00 F960", "M400", "M300 S1400 P100"])
    return lines


def main():
    ap = argparse.ArgumentParser(description="端正硬笔行书连笔签名/文字生成与直写工具（零翘尾配置版）")
    ap.add_argument("text", type=str, help="要书写的文字（如 崔良睿海）")
    ap.add_argument("--size", type=float, default=9.5, help="字高 mm（默认 9.5；小本推荐 7.5）")
    ap.add_argument("--pitch", type=float, default=None, help="字距 mm（默认字高 × 0.93）")
    ap.add_argument("--x", type=float, default=65.0, help="首字中心 X 坐标 (mm)")
    ap.add_argument("--y", type=float, default=145.0, help="中心 Y 坐标 (mm)")
    ap.add_argument("--z-touch", type=float, default=None, help="手动覆盖参考触纸 Z（默认读取 brush_profile.json）")
    ap.add_argument("-o", "--out", type=str, default=None, help="导出 G-code 文件路径")
    ap.add_argument("--run", action="store_true", help="直接通过 Wi-Fi 发送给树莓派写字机书写")
    ap.add_argument("--wifi", type=str, default="192.168.1.107:8888", help="树莓派串口桥地址")
    args = ap.parse_args()

    gcode = build_xingshu_gcode(
        args.text, x_start=args.x, y_center=args.y,
        char_h_mm=args.size, pitch_mm=args.pitch, z_touch_override=args.z_touch,
    )
    if args.out:
        Path(args.out).write_text("\n".join(gcode) + "\n", encoding="utf-8")
        print(f"[已导出] {args.out} ({len(gcode)} 行)")
    if args.run:
        import vyper_plotter as vp
        vp.stream_gcode_lines(gcode, port=args.wifi)
    elif not args.out:
        print(f"[已生成] '{args.text}' 共 {len(gcode)} 行 G-code（加 -o 保存或 --run 现场书写）")


if __name__ == "__main__":
    main()
