#!/usr/bin/env python3
"""
Vyper 弹簧笔架 · 流畅单遍 3D 笔锋引擎 v5 (brush_dynamics.py)
============================================================
彻底告别“原地反复磨”与硬弹簧过压抖笔，专为【中性笔一气呵成流畅手写】与【软头秀丽笔纯 Z 压感】重新设计：
  1. 100% 单遍一气呵成（零来回反复磨、零突兀机械折角小尾巴）
  2. 极轻盈羽触笔压（默认 Z_base = -14.12 mm，仅轻压硬弹簧 0.22 mm，彻底消除笔尖粘滑抖动！）
  3. 消除 Marlin Z-Jerk (0.30 mm/s) 微段急刹抖动：
     - 方案 A (kinematic，中性笔首选)：笔画中段保持恒定轻 Z 高速丝滑走笔（零 Z 波动 = 零抖动！），
       仅在起笔做一次短促轻落，以及在撇/捺/钩/提末段做一次【单调线性抬 Z 飞出】，一气呵成拉出自然轻锋！
     - 方案 B (contour，软头秀丽笔/科学毛笔首选)：同样 100% 单遍不反复磨，用低通平滑后的
       MakeMeAHanzi 真实轮廓宽度曲线做大步长 (~1.2 mm) 顺滑连续 Z 深度控制。
  4. 保留自然舒展的行楷结构美化（轻度中宫收紧 + 5° 横画抗肩 + 样条圆滑，绝不僵硬）。
"""

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Polyline2D = np.ndarray  # shape (N, 2)

GRAPHICS_TXT_PATH = Path(__file__).resolve().parent / "data" / "makemeahanzi_graphics.txt"
PROFILE_JSON_PATH = Path(__file__).resolve().parent / "brush_profile.json"
_GRAPHICS_INDEX: Optional[Dict[str, dict]] = None
_CONTOUR_WIDTH_CACHE: Dict[str, List[np.ndarray]] = {}


def load_brush_profile(path: Path = PROFILE_JSON_PATH) -> dict:
    """加载持久化标定配置 brush_profile.json（不存在时返回实测安全默认值）"""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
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
        "calligraphy_style": {"kant_deg": 9.0, "tighten_core": 0.12, "resample_mm": 0.65},
    }


@dataclass
class BrushConfig:
    """v6 零翘尾硬弹簧中性笔 3D 笔锋配置（自动支持回锋卸弹簧 + 重慢轻快粗细对比 + 床面微斜补偿）"""
    mode: str = "off"                # "off" | "kinematic" | "contour"
    z_base: float = -13.90           # 基准书写 Z (mm；自动从 brush_profile.json 标定加载)
    z_light_offset: float = 0.17     # 极细游丝/临界触纸相对 z_base 的抬升 (+mm → Z_touch)
    z_heavy_offset: float = -0.10    # 重按慢行主笔相对 z_base 的下压 (-mm → 约 -0.27mm past touch，浓郁且不顶歪)
    exit_lift_extra: float = 0.22    # 撇/捺/钩/提出锋末端相对 Z_touch 额外抬离量 (+mm → 丝滑尖锋)
    z_min_clamp: float = -14.55      # 硬弹簧安全下限
    resample_mm: float = 0.70        # 流畅弧线步长 (mm)
    draw_speed: float = 1550.0       # 中等笔画基础书写速度 (mm/min；重笔自动降速至 ~750 增浓)
    exit_speed_scale: float = 2.20   # 撇/捺/钩出锋加速倍率（拉出真实粗→细变化！）
    structure_morph: bool = True     # 自然灵动行楷结构（中宫收紧 + 9° 扛肩 + 俯仰微弧）
    kant_deg: float = 9.0            # 横画扛肩角 (度)
    # 回锋卸弹簧防翘尾参数（彻底解决 7.5mm 小字收笔上翘！）
    unload_enabled: bool = True
    unload_rebound_mm: float = 0.22
    unload_y_cancel_mm: float = -0.08
    unload_z_offset_from_touch: float = 0.05
    unload_feed: float = 900.0
    sync_m400: bool = True
    # 床面微斜补偿（自动抹平前区 Y=12 与后区 Y=146 的 0.4mm 高度差）
    plane_comp_enabled: bool = True
    plane_ref_x: float = 133.0
    plane_ref_y: float = 146.0
    plane_slope_x: float = -0.0004
    plane_slope_y: float = -0.0028

    @classmethod
    def from_profile(cls, mode: str = "kinematic", z_base_override: Optional[float] = None) -> "BrushConfig":
        prof = load_brush_profile()
        bp = prof.get("bed_plane") or {}
        gp = prof.get("gel_pen_pressure") or {}
        uh = prof.get("zero_hook_unload") or {}
        st = prof.get("calligraphy_style") or {}
        zt = float(bp.get("z_touch_ref", -13.73))
        z_med = zt + float(gp.get("z_med_offset", -0.17))
        z_base = float(z_base_override) if z_base_override is not None else z_med
        z_light_off = abs(float(gp.get("z_med_offset", -0.17)))
        z_heavy_off = float(gp.get("z_heavy_offset", -0.27)) - float(gp.get("z_med_offset", -0.17))
        return cls(
            mode=mode,
            z_base=z_base,
            z_light_offset=z_light_off,
            z_heavy_offset=z_heavy_off,
            exit_lift_extra=max(0.05, float(gp.get("z_exit_offset", 0.05)) + 0.15),
            z_min_clamp=float(gp.get("z_min_clamp", -14.55)),
            resample_mm=float(st.get("resample_mm", 0.70)),
            draw_speed=float(gp.get("feed_med", 1500.0)),
            exit_speed_scale=float(gp.get("feed_exit", 3500.0)) / max(500.0, float(gp.get("feed_med", 1500.0))),
            kant_deg=float(st.get("kant_deg", 9.0)),
            unload_enabled=bool(uh.get("enabled", True)),
            unload_rebound_mm=float(uh.get("rebound_mm", 0.22)),
            unload_y_cancel_mm=float(uh.get("y_cancel_mm", -0.08)),
            unload_z_offset_from_touch=float(uh.get("unload_z_offset", 0.05)),
            unload_feed=float(uh.get("unload_feed", 900.0)),
            sync_m400=bool(uh.get("sync_m400", True)),
            plane_comp_enabled=bool(bp.get("enabled", True)),
            plane_ref_x=float(bp.get("ref_x", 133.0)),
            plane_ref_y=float(bp.get("ref_y", 146.0)),
            plane_slope_x=float(bp.get("slope_x_per_mm", -0.0004)),
            plane_slope_y=float(bp.get("slope_y_per_mm", -0.0028)),
        )

    def plane_delta(self, x_mm: float, y_mm: float) -> float:
        if not self.plane_comp_enabled:
            return 0.0
        return self.plane_slope_x * (x_mm - self.plane_ref_x) + self.plane_slope_y * (y_mm - self.plane_ref_y)

    def z_touch_light(self) -> float:
        return max(self.z_min_clamp, self.z_base + self.z_light_offset)

    def z_press(self) -> float:
        return max(self.z_min_clamp, self.z_base + self.z_heavy_offset)

    def z_unload_target(self, x_mm: float = 133.0, y_mm: float = 146.0) -> float:
        return self.z_base + self.z_light_offset + self.unload_z_offset_from_touch + self.plane_delta(x_mm, y_mm)

    def z_exit_top(self) -> float:
        return self.z_base + self.z_light_offset + self.exit_lift_extra


def build_spring_unload_gcode(
    prev_xy: Tuple[float, float],
    last_xy: Tuple[float, float],
    last_z: float,
    cfg: BrushConfig,
) -> Optional[str]:
    """重笔抬笔前回锋卸弹簧：抵消前置弹簧支架回弹，彻底消除小字末端上翘！"""
    if not cfg.unload_enabled:
        return None
    z_unload = cfg.z_unload_target(last_xy[0], last_xy[1])
    if last_z >= z_unload - 0.04:
        return None
    dx = last_xy[0] - prev_xy[0]
    dy = last_xy[1] - prev_xy[1]
    L = math.hypot(dx, dy)
    if L > 1e-4:
        rx = last_xy[0] - cfg.unload_rebound_mm * (dx / L)
        ry = last_xy[1] - cfg.unload_rebound_mm * (dy / L) + cfg.unload_y_cancel_mm
    else:
        rx = last_xy[0]
        ry = last_xy[1] + cfg.unload_y_cancel_mm
    return f"G1 X{rx:.3f} Y{ry:.3f} Z{z_unload:.3f} F{cfg.unload_feed:.0f}"


# ==============================================================================
# 1. 流畅样条平滑 & 自然行楷结构美化
# ==============================================================================
def _chaikin_smooth(pts: np.ndarray, iters: int = 2) -> np.ndarray:
    """柔和 Chaikin 切角平滑，消除机械折线感，同时保留起止点"""
    cur = np.asarray(pts, dtype=float)
    if len(cur) <= 2 or iters <= 0:
        return cur
    for _ in range(iters):
        if len(cur) <= 2:
            break
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            # 如果此处是明显锐角折笔（如横折/竖钩），保留转折力度不过度圆化
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        nxt.append(cur[-1])
        cur = np.asarray(nxt, dtype=float)
    return cur


def resample_smooth(pts: np.ndarray, step_mm: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """保留真实折角的同时按均匀较大步长重采样，确保 Marlin 规划器丝滑前瞻不抖动"""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr, np.zeros(len(arr), dtype=float)
    diffs = np.diff(arr, axis=0)
    seglen = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    tot = float(cum[-1])
    if tot < 1e-4:
        return arr[:2], np.array([0.0, 1.0])

    # 识别明显折角（>38°）强制保留为采样节点
    keep_s = [0.0]
    for i in range(1, len(arr) - 1):
        v1 = arr[i] - arr[i - 1]
        v2 = arr[i + 1] - arr[i]
        l1, l2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
        if l1 > 0.15 and l2 > 0.15:
            cos_a = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))))
            if math.degrees(math.acos(cos_a)) >= 36.0:
                keep_s.append(float(cum[i]))
    keep_s.append(tot)

    # 在每两段拐点之间按 step_mm 均匀插值
    s_samples = [0.0]
    for a, b in zip(keep_s[:-1], keep_s[1:]):
        span = b - a
        if span < 1e-4:
            continue
        n_seg = max(1, int(math.ceil(span / max(0.35, step_mm))))
        for k in range(1, n_seg + 1):
            s_samples.append(a + span * (k / n_seg))

    s_arr = np.asarray(s_samples, dtype=float)
    xs = np.interp(s_arr, cum, arr[:, 0])
    ys = np.interp(s_arr, cum, arr[:, 1])
    return np.column_stack([xs, ys]), s_arr / tot


def calligraphic_structure_morph(
    strokes_norm: Sequence[np.ndarray],
    kant_deg: float = 5.0,
    tighten_core: float = 0.10,
    aspect_x: float = 0.90,
    aspect_y: float = 1.04,
) -> List[np.ndarray]:
    """自然雅致的硬笔行楷结构：柔和中宫收紧 + 5° 横画抗肩 + 修长挺拔比例 + 笔画顺滑微弧"""
    if not strokes_norm:
        return []
    all_pts = np.vstack([np.asarray(s, dtype=float) for s in strokes_norm if len(s) >= 2])
    if len(all_pts) < 2:
        return [np.asarray(s, dtype=float) for s in strokes_norm]

    cx = 0.5 * (float(all_pts[:, 0].min()) + float(all_pts[:, 0].max()))
    cy = 0.5 * (float(all_pts[:, 1].min()) + float(all_pts[:, 1].max()))
    tan_k = math.tan(math.radians(kant_deg))

    out: List[np.ndarray] = []
    for st in strokes_norm:
        arr = np.asarray(st, dtype=float).copy()
        if len(arr) < 2:
            out.append(arr)
            continue
        # 轻度平滑消除原骨架锯齿（仅对非尖折点）
        if len(arr) >= 3:
            # 检测是否含尖锐折角，无尖角则做 1 轮柔和 Chaikin 平滑
            has_sharp = False
            for i in range(1, len(arr) - 1):
                v1, v2 = arr[i] - arr[i - 1], arr[i + 1] - arr[i]
                l1, l2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
                if l1 > 1e-4 and l2 > 1e-4:
                    c = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))))
                    if math.degrees(math.acos(c)) > 48.0:
                        has_sharp = True
                        break
            if not has_sharp:
                arr = _chaikin_smooth(arr, iters=1)

        dx = arr[:, 0] - cx
        dy = arr[:, 1] - cy
        r = np.hypot(dx, dy)
        r_norm = np.clip(r / 0.55, 0.0, 1.4)
        scale_r = 1.0 - tighten_core * (1.0 - np.clip(r_norm, 0.0, 1.15) ** 1.3)
        nx = cx + dx * scale_r * aspect_x
        ny = cy + dy * scale_r * aspect_y

        span_x = abs(float(arr[-1, 0] - arr[0, 0]))
        span_y = abs(float(arr[-1, 1] - arr[0, 1]))
        horiz_w = span_x / max(span_x + span_y, 1e-5)
        ny = ny + (nx - cx) * tan_k * (0.20 + 0.80 * horiz_w)

        # 长横自然微拱，手写感更足
        if horiz_w > 0.78 and span_x > 0.25 and len(arr) >= 2:
            u = np.linspace(0.0, 1.0, len(arr))
            ny = ny + np.sin(math.pi * u) * 0.012 * min(1.0, span_x / 0.55)

        out.append(np.column_stack([nx, ny]))
    return out


# ==============================================================================
# 2. 笔画类型识别（仅用于决定是否做末端单调出锋，绝不强插难看机械折线！）
# ==============================================================================
def _should_taper_exit(pts: np.ndarray) -> bool:
    """判断笔画末端是否为撇/捺/钩/提（适合一气呵成边加速边单调抬 Z 出锋）"""
    if len(pts) < 2:
        return False
    diffs = np.diff(pts, axis=0)
    tot = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    if tot < 2.2:
        return False
    k0 = max(0, int(len(pts) * 0.72))
    v = pts[-1] - pts[k0]
    if float(np.hypot(v[0], v[1])) < 1e-4:
        return False
    ang = math.degrees(math.atan2(v[1], v[0]))
    # 撇 (-168..-102°)、捺 (-68..-12°)、提 (+14..+76°)、左钩 (+105..+178°)
    return (-168.0 <= ang <= -102.0) or (-68.0 <= ang <= -12.0) or (14.0 <= ang <= 76.0) or (105.0 <= ang <= 178.0)


def _is_horizontal_stroke(pts: np.ndarray) -> bool:
    if len(pts) < 2:
        return False
    v = pts[-1] - pts[0]
    if float(np.hypot(v[0], v[1])) < 1.5:
        return False
    ang = math.degrees(math.atan2(v[1], v[0]))
    return -20.0 <= ang <= 25.0


# ==============================================================================
# 3. 方案 A（中性笔一气呵成流畅行楷） & 方案 B（软笔/秀丽笔纯单遍 Z 轮廓压感）
# ==============================================================================
def apply_kinematic_brush(pts: Polyline2D, cfg: BrushConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    【方案 A v5 · 中性笔一气呵成】：
      - 100% 单遍流畅前瞻，绝不原地磨蹭、绝不乱插突兀机械小角！
      - 中段恒定极轻 Z（横画略轻于竖画，但整笔中段 Z 保持平坦恒定 → Marlin 绝不触发 Z-jerk 急刹抖动！）
      - 仅在撇/捺/钩/提最后 26% 弧长上做【一次单调平滑斜抬 Z + 顺势提速】，笔尖丝滑离开纸面拉出自然尖锋！
    """
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr, np.full(len(arr), cfg.z_base, dtype=float), np.ones(len(arr), dtype=float)

    has_exit = _should_taper_exit(arr)
    is_horiz = _is_horizontal_stroke(arr)
    res, s = resample_smooth(arr, step_mm=cfg.resample_mm)
    n = len(res)

    # v6 真实粗细变化：竖画/主笔重按慢行 (z_press, 0.55× 慢速浓墨)，横画轻盈利落 (z_base, 1.0×)，整段中段 Z 平坦零抖动！
    z_mid = cfg.z_base if is_horiz else cfg.z_press()
    spd_mid = 1.00 if is_horiz else 0.58
    z_arr = np.full(n, z_mid, dtype=float)
    spd_arr = np.full(n, spd_mid, dtype=float)

    # 撇 / 捺 / 钩 / 提：末段 35% 顺势加速并单调斜抬至游丝临界高度，拉出尖锐轻锋（且自然卸完弹簧零翘尾！）
    if has_exit and n >= 3:
        z_top = cfg.z_exit_top()
        for i in range(n):
            si = float(s[i])
            if si >= 0.62:
                u = min(1.0, (si - 0.62) / 0.38)
                z_arr[i] = z_mid + (z_top - z_mid) * (u ** 1.35)
                spd_arr[i] = spd_mid + (cfg.exit_speed_scale - spd_mid) * u

    # 叠加床面微斜补偿（自动适配前后左右纸面）
    if cfg.plane_comp_enabled:
        for i in range(n):
            z_arr[i] += cfg.plane_delta(float(res[i, 0]), float(res[i, 1]))

    z_arr = np.maximum(cfg.z_min_clamp, z_arr)
    return res, z_arr, spd_arr


def apply_contour_brush(
    pts: Polyline2D,
    cfg: BrushConfig,
    width_profile: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    【方案 B v5 · 软笔/秀丽笔纯单遍轮廓 Z 压感】：
      - 彻底取消来回反复磨，同样 100% 单遍一气呵成！
      - 使用强平滑后的 MakeMeAHanzi 楷书轮廓宽度 p(s) 直接驱动单遍 Z 高度（步长 ~1.2 mm，平顺不抖动）
      - 轻压中性笔时呈现柔和提按；换上软头秀丽笔/科学毛笔时自动写出明显的粗细书法笔锋！
    """
    if width_profile is None or len(width_profile) < 2:
        return apply_kinematic_brush(pts, cfg)

    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr, np.full(len(arr), cfg.z_base, dtype=float), np.ones(len(arr), dtype=float)

    has_exit = _should_taper_exit(arr)
    res, s = resample_smooth(arr, step_mm=max(1.1, cfg.resample_mm))
    n = len(res)

    src_s = np.linspace(0.0, 1.0, len(width_profile))
    p = np.interp(s, src_s, width_profile)
    # 强平滑轮廓曲线，避免 Z 高频来回反向触发 Marlin Z-jerk 抖动
    if n >= 3:
        p = np.convolve(np.pad(p, 1, mode="edge"), [0.25, 0.50, 0.25], mode="valid")

    z_hi = cfg.z_touch_light()
    z_lo = cfg.z_press()
    z_arr = z_hi + p * (z_lo - z_hi)
    spd_arr = 1.15 - 0.30 * p  # 粗段微缓 (0.85×)，细段微快 (1.15×)，变化柔和不顿挫

    if has_exit and n >= 3:
        z_top = cfg.z_exit_top()
        for i in range(n):
            si = float(s[i])
            if si >= 0.75:
                u = min(1.0, (si - 0.75) / 0.25)
                z_arr[i] = max(z_arr[i], cfg.z_base + (z_top - cfg.z_base) * (u ** 1.15))
                spd_arr[i] = max(spd_arr[i], 1.0 + (cfg.exit_speed_scale - 1.0) * u)

    z_arr = np.maximum(cfg.z_min_clamp, z_arr)
    return res, z_arr, spd_arr


# ==============================================================================
# 4. MakeMeAHanzi 楷书轮廓解析器
# ==============================================================================
_SVG_TOKEN_RE = re.compile(r"[MLQCZmlqcz]|[-+]?(?:\d+\.?\d*|\.\d+)")


def _sample_svg_outline(path_d: str, samples_per_quad: int = 5) -> np.ndarray:
    tokens = _SVG_TOKEN_RE.findall(path_d)
    pts: List[Tuple[float, float]] = []
    i, cmd = 0, ""
    cx = cy = sx = sy = 0.0

    def _num() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < len(tokens):
        tk = tokens[i]
        if tk.isalpha():
            cmd = tk
            i += 1
            if cmd in ("Z", "z"):
                pts.append((sx, sy))
                cx, cy = sx, sy
            continue
        if cmd == "M":
            cx, cy = _num(), _num(); sx, sy = cx, cy; pts.append((cx, cy)); cmd = "L"
        elif cmd == "L":
            nx, ny = _num(), _num()
            for k in range(1, 3):
                t = k / 2.0
                pts.append((cx + (nx - cx) * t, cy + (ny - cy) * t))
            cx, cy = nx, ny
        elif cmd == "Q":
            qx, qy, nx, ny = _num(), _num(), _num(), _num()
            for k in range(1, samples_per_quad + 1):
                t = k / samples_per_quad; mt = 1.0 - t
                pts.append((mt * mt * cx + 2 * mt * t * qx + t * t * nx, mt * mt * cy + 2 * mt * t * qy + t * t * ny))
            cx, cy = nx, ny
        elif cmd == "C":
            x1, y1, x2, y2, nx, ny = _num(), _num(), _num(), _num(), _num(), _num()
            for k in range(1, samples_per_quad + 1):
                t = k / samples_per_quad; mt = 1.0 - t
                pts.append((
                    (mt ** 3) * cx + 3 * (mt ** 2) * t * x1 + 3 * mt * (t ** 2) * x2 + (t ** 3) * nx,
                    (mt ** 3) * cy + 3 * (mt ** 2) * t * y1 + 3 * mt * (t ** 2) * y2 + (t ** 3) * ny,
                ))
            cx, cy = nx, ny
        else:
            i += 1
    return np.asarray(pts, dtype=float) if pts else np.zeros((0, 2), dtype=float)


def _load_graphics_index() -> Dict[str, dict]:
    global _GRAPHICS_INDEX
    if _GRAPHICS_INDEX is not None:
        return _GRAPHICS_INDEX
    _GRAPHICS_INDEX = {}
    if not GRAPHICS_TXT_PATH.exists():
        return _GRAPHICS_INDEX
    with GRAPHICS_TXT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                ch = obj.get("character")
                if ch:
                    _GRAPHICS_INDEX[ch] = obj
            except Exception:
                continue
    return _GRAPHICS_INDEX


def get_hanzi_contour_width_profiles(ch: str, n_samples: int = 16) -> Optional[List[np.ndarray]]:
    if ch in _CONTOUR_WIDTH_CACHE:
        return _CONTOUR_WIDTH_CACHE[ch]
    entry = _load_graphics_index().get(ch)
    if not entry:
        return None
    strokes_svg = entry.get("strokes") or []
    medians = entry.get("medians") or []
    n_st = min(len(strokes_svg), len(medians))
    if n_st == 0:
        return None
    profiles: List[np.ndarray] = []
    for k in range(n_st):
        med = np.asarray(medians[k], dtype=float)
        out_pts = _sample_svg_outline(strokes_svg[k], samples_per_quad=5)
        if len(med) < 2 or len(out_pts) < 4:
            profiles.append(np.full(n_samples, 0.5, dtype=float))
            continue
        d = np.hypot(np.diff(med[:, 0]), np.diff(med[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        tot = float(cum[-1])
        if tot < 1e-3:
            profiles.append(np.full(n_samples, 0.5, dtype=float))
            continue
        s_grid = np.linspace(0.0, tot, n_samples)
        m_pts = np.column_stack([np.interp(s_grid, cum, med[:, 0]), np.interp(s_grid, cum, med[:, 1])])
        diff = m_pts[:, None, :] - out_pts[None, :, :]
        radii = np.sqrt(np.min(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2, axis=1))
        if len(radii) >= 3:
            radii = np.convolve(np.pad(radii, 1, mode="edge"), [0.25, 0.50, 0.25], mode="valid")
        profiles.append(np.clip((radii - 10.0) / (52.0 - 10.0), 0.0, 1.0))
    _CONTOUR_WIDTH_CACHE[ch] = profiles
    return profiles


def stroke_to_3d(
    pts: Polyline2D,
    cfg: BrushConfig,
    width_profile: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mode = (cfg.mode or "off").strip().lower()
    if mode == "off":
        arr = np.asarray(pts, dtype=float)
        return arr, np.full(len(arr), cfg.z_base, dtype=float), np.ones(len(arr), dtype=float)
    if mode == "contour":
        return apply_contour_brush(pts, cfg, width_profile=width_profile)
    return apply_kinematic_brush(pts, cfg)


def render_calligraphy_chars_gcode(
    chars: str,
    origin_x: float,
    origin_y: float,
    char_h: float,
    spacing_x: float,
    cfg: BrushConfig,
    lift_z: float = -10.50,
    draw_speed: float = 2600.0,
    travel_speed: float = 4800.0,
    z_speed: float = 960.0,
) -> List[str]:
    """用一气呵成流畅单遍路径生成汉字 3D G-code（不反复磨，零冗余 Z 指令防抖！）"""
    import single_stroke_font as ssf

    hanzi_db = ssf._load_hanzi_db()
    lines: List[str] = [f"; Fluid Single-Pass '{chars}' mode={cfg.mode} z_base={cfg.z_base:.2f}"]
    for ci, ch in enumerate(chars):
        raw_st = hanzi_db.get(ch)
        if not raw_st:
            continue
        norm_st = []
        for st in raw_st:
            arr = np.asarray(st, dtype=float)
            if len(arr) >= 2:
                if arr.max() > 2.0:
                    arr = arr / 1024.0
                norm_st.append(arr)
        if cfg.structure_morph and cfg.mode != "off":
            norm_st = calligraphic_structure_morph(norm_st, kant_deg=cfg.kant_deg)
        profs = get_hanzi_contour_width_profiles(ch, n_samples=16) if cfg.mode == "contour" else None
        cx = origin_x + ci * spacing_x
        for si, st_n in enumerate(norm_st):
            pts_mm = np.column_stack([cx + st_n[:, 0] * char_h, origin_y + st_n[:, 1] * char_h])
            wp = profs[si] if (profs and si < len(profs)) else None
            p3, z3, s3 = stroke_to_3d(pts_mm, cfg, width_profile=wp)
            if len(p3) < 2:
                continue
            lines.append(f"G0 Z{lift_z:.2f} F{z_speed:.0f}")
            if cfg.sync_m400:
                lines.append("M400")
            lines.append(f"G0 X{p3[0,0]:.3f} Y{p3[0,1]:.3f} F{travel_speed:.0f}")
            if cfg.sync_m400:
                lines.append("M400")
            lines.append(f"G1 Z{z3[0]:.3f} F{z_speed:.0f}")
            if cfg.sync_m400:
                lines.append("M400")
            prev_z = float(z3[0])
            for i in range(1, len(p3)):
                fv = max(650.0, draw_speed * float(s3[i]))
                zi = float(z3[i])
                # 关键防抖优化：仅当 Z 真正变化 (>0.04mm) 时才写 Z 参数！
                if abs(zi - prev_z) > 0.04:
                    lines.append(f"G1 X{p3[i,0]:.3f} Y{p3[i,1]:.3f} Z{zi:.3f} F{fv:.0f}")
                    prev_z = zi
                else:
                    lines.append(f"G1 X{p3[i,0]:.3f} Y{p3[i,1]:.3f} F{fv:.0f}")
            # 回锋卸弹簧零翘尾（重笔收笔前卸载悬臂弹簧形变）
            ul = build_spring_unload_gcode(
                (float(p3[-2, 0]), float(p3[-2, 1])),
                (float(p3[-1, 0]), float(p3[-1, 1])),
                prev_z,
                cfg,
            )
            if ul:
                lines.append(ul)
            if cfg.sync_m400:
                lines.append("M400")
            lines.append(f"G0 Z{lift_z:.2f} F{z_speed:.0f}")
            if cfg.sync_m400:
                lines.append("M400")
    return lines


def build_z_pressure_test_gcode(
    origin_x: float = 65.0,
    origin_y: float = 85.0,
    z_start: float = -13.50,
    z_end: float = -15.00,
    z_nom: float = -14.12,
    lift_z: float = -10.50,
    draw_speed: float = 2600.0,
    travel_speed: float = 4800.0,
    z_speed: float = 960.0,
    home_first: bool = False,
    camera_inspect_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[List[str], dict]:
    z_high, z_low = max(z_start, z_end), min(z_start, z_end)
    z_safe = max(z_high + 2.5, lift_z)
    lines: List[str] = [
        f"; Vyper Feather-Glide Single-Pass Z Test v5",
        "G21", "G90", "M211 S0", "M201 X1200 Y900 Z150",
    ]
    if home_first:
        lines.extend(["G91", "G0 Z6.00 F600", "G90", "G28 X Y", "G28 Z", "M211 S0"])
    lines.append(f"G0 Z{z_safe:.2f} F{z_speed:.0f}")

    # 1) 轻压斜坡线
    ramp_len, ramp_y = 42.0, origin_y + 24.0
    xs = np.linspace(origin_x, origin_x + ramp_len, 43)
    zs = np.linspace(z_start, z_end, 43)
    lines.extend([f"G0 X{xs[0]:.3f} Y{ramp_y:.3f} F{travel_speed:.0f}", f"G1 Z{zs[0]:.3f} F{z_speed:.0f}"])
    for i in range(1, len(xs)):
        lines.append(f"G1 X{xs[i]:.3f} Y{ramp_y:.3f} Z{zs[i]:.3f} F2200")
    lines.append(f"G0 Z{z_safe:.2f} F{z_speed:.0f}")

    for m_name, cx in [("off", origin_x), ("kinematic", origin_x + 17.5), ("contour", origin_x + 35.0)]:
        cfg = BrushConfig(mode=m_name, z_base=z_nom, z_min_clamp=min(z_low, z_nom - 0.50))
        lines.extend(render_calligraphy_chars_gcode("永", cx, origin_y + 1.0, 14.0, 17.5, cfg, lift_z=z_safe, draw_speed=draw_speed))

    lines.append(f"G0 Z{max(z_safe + 4.0, 8.0):.2f} F{z_speed:.0f}")
    if camera_inspect_xy is not None:
        lines.append(f"G0 X{camera_inspect_xy[0]:.2f} Y{camera_inspect_xy[1]:.2f} F{travel_speed:.0f}")
    lines.extend(["M400", "M300 S1200 P120"])
    return lines, {"origin": (origin_x, origin_y), "z_start": z_start, "z_end": z_end, "z_nom": z_nom, "step_zs": [], "strokes": 16, "lines": len(lines)}


def save_z_pressure_test_preview(gcode_lines: List[str], out_png: str, meta: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    segs, widths, colors = [], [], []
    cx, cy, cz = 0.0, 0.0, 10.0
    z_hi = max(meta.get("z_start", -13.5), meta.get("z_end", -14.5))
    z_lo = min(meta.get("z_start", -13.5), meta.get("z_end", -14.5))
    z_span = max(0.2, z_hi - z_lo)

    for ln in gcode_lines:
        s = ln.split(";", 1)[0].strip().upper()
        if not s.startswith(("G0 ", "G1 ")):
            continue
        mx, my, mz = re.search(r"X(-?\d*\.?\d+)", s), re.search(r"Y(-?\d*\.?\d+)", s), re.search(r"Z(-?\d*\.?\d+)", s)
        nx = float(mx.group(1)) if mx else cx
        ny = float(my.group(1)) if my else cy
        nz = float(mz.group(1)) if mz else cz
        if s.startswith("G1 ") and (mx or my) and (nx != cx or ny != cy):
            zm = 0.5 * (cz + nz)
            depth = max(0.0, min(1.0, (z_hi - zm) / z_span))
            segs.append([(cx, cy), (nx, ny)])
            widths.append(0.55 + depth * 2.0)
            colors.append(depth)
        cx, cy, cz = nx, ny, nz

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=160)
    ax.set_facecolor("#fafaf7")
    lc = LineCollection(segs, cmap="Greys", linewidths=widths, capstyle="round", joinstyle="round")
    lc.set_array(np.array(colors))
    lc.set_clim(-0.25, 1.05)
    ax.add_collection(lc)
    ax.autoscale()
    ax.margins(0.10)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.40)
    ax.set_title(meta.get("title", "Vyper v5 一气呵成流畅单遍笔锋预览"), fontsize=10.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def apply_brush_to_gcode_lines(
    lines: Sequence[str],
    fixed_z: float,
    brush_mode: str = "kinematic",
    base_z: Optional[float] = None,
) -> Tuple[List[str], List[int]]:
    """将任意上传的 2D G-code 实时升级为 v5 流畅单遍 3D 笔锋（零反复磨、零 Z-jerk 抖动）"""
    mode = (brush_mode or "off").strip().lower()
    if mode == "off" or not lines:
        return list(lines), [0] * len(lines)

    re_x = re.compile(r"X(-?\d*\.?\d+)", re.IGNORECASE)
    re_y = re.compile(r"Y(-?\d*\.?\d+)", re.IGNORECASE)
    re_z = re.compile(r"Z(-?\d*\.?\d+)", re.IGNORECASE)
    re_f = re.compile(r"F(-?\d*\.?\d+)", re.IGNORECASE)

    g1_xy_z_vals = set()
    for raw in lines:
        u = raw.split(";", 1)[0].strip().upper()
        if re.match(r"^G1(?:[^0-9]|$)", u) and (re_x.search(u) or re_y.search(u)) and re_z.search(u):
            g1_xy_z_vals.add(round(float(re_z.search(u).group(1)), 2))
            if len(g1_xy_z_vals) >= 4:
                return list(lines), list(range(len(lines)))

    ref_z = float(base_z) if base_z is not None else float(fixed_z)
    cfg = BrushConfig.from_profile(mode=mode, z_base_override=ref_z)
    # 网页端若用户手动设了 fixed_z，默认关闭跨区平面叠加或保留微斜补偿（仅当 base_z 为空时相对 ref_z 叠加）
    if base_z is not None:
        cfg.plane_comp_enabled = False
    cfg.z_min_clamp = min(cfg.z_min_clamp, ref_z - 0.50)

    out_lines: List[str] = []
    out_smap: List[int] = []
    stroke_pts: List[List[float]] = []
    stroke_f = cfg.draw_speed
    stroke_cnt = 0
    cx, cy, cz = 0.0, 0.0, ref_z + 4.0
    rel = False
    pen_down = False

    def flush_stroke():
        nonlocal stroke_pts, stroke_cnt
        if len(stroke_pts) >= 2:
            p3, z3, s3 = stroke_to_3d(np.asarray(stroke_pts, dtype=float), cfg)
            if cfg.sync_m400:
                out_lines.append("M400"); out_smap.append(stroke_cnt)
            out_lines.append(f"G1 Z{float(z3[0]):.3f} F700")
            out_smap.append(stroke_cnt)
            if cfg.sync_m400:
                out_lines.append("M400"); out_smap.append(stroke_cnt)
            prev_z = float(z3[0])
            for i in range(1, len(p3)):
                fv = max(650.0, stroke_f * float(s3[i]))
                zi = float(z3[i])
                if abs(zi - prev_z) > 0.04:
                    out_lines.append(f"G1 X{float(p3[i,0]):.3f} Y{float(p3[i,1]):.3f} Z{zi:.3f} F{fv:.0f}")
                    prev_z = zi
                else:
                    out_lines.append(f"G1 X{float(p3[i,0]):.3f} Y{float(p3[i,1]):.3f} F{fv:.0f}")
                stroke_cnt += 1
                out_smap.append(stroke_cnt)
            # 回锋卸弹簧零翘尾（保护小字横画末端绝不上翘！）
            ul = build_spring_unload_gcode(
                (float(p3[-2, 0]), float(p3[-2, 1])),
                (float(p3[-1, 0]), float(p3[-1, 1])),
                prev_z,
                cfg,
            )
            if ul:
                out_lines.append(ul); out_smap.append(stroke_cnt)
            if cfg.sync_m400:
                out_lines.append("M400"); out_smap.append(stroke_cnt)
        elif len(stroke_pts) == 1:
            out_lines.append(f"G1 Z{ref_z:.3f} F700")
            out_smap.append(stroke_cnt)
        stroke_pts = []

    for raw in lines:
        s = raw.split(";", 1)[0].strip()
        if not s:
            continue
        u = s.upper()
        if u.startswith("G90"):
            flush_stroke(); rel = False; out_lines.append(s); out_smap.append(stroke_cnt); continue
        if u.startswith("G91"):
            flush_stroke(); rel = True; out_lines.append(s); out_smap.append(stroke_cnt); continue
        is_g0 = bool(re.match(r"^G0(?:[^0-9]|$)", u))
        is_g1 = bool(re.match(r"^G1(?:[^0-9]|$)", u))
        if rel or (not is_g0 and not is_g1):
            flush_stroke(); out_lines.append(s); out_smap.append(stroke_cnt); continue

        mx, my, mz, mf = re_x.search(u), re_y.search(u), re_z.search(u), re_f.search(u)
        nx = float(mx.group(1)) if mx else cx
        ny = float(my.group(1)) if my else cy
        nz = float(mz.group(1)) if mz else cz
        if mf and is_g1 and (mx or my):
            stroke_f = float(mf.group(1))

        if is_g0:
            flush_stroke()
            if mz and nz > ref_z + 0.5:
                pen_down = False
            out_lines.append(s); out_smap.append(stroke_cnt); cx, cy, cz = nx, ny, nz; continue
        if mz and not mx and not my:
            if nz <= ref_z + 0.45:
                flush_stroke(); pen_down = True; stroke_pts = [[cx, cy]]; cz = nz
            else:
                flush_stroke(); pen_down = False; out_lines.append(s); out_smap.append(stroke_cnt); cz = nz
            continue
        if mx or my:
            if not pen_down:
                pen_down = True; stroke_pts = [[cx, cy]]
            if not stroke_pts:
                stroke_pts = [[cx, cy]]
            stroke_pts.append([nx, ny]); cx, cy, cz = nx, ny, nz; continue
        flush_stroke(); out_lines.append(s); out_smap.append(stroke_cnt)

    flush_stroke()
    return out_lines, out_smap
