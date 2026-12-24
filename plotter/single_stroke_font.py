#!/usr/bin/env python3
"""
单线实心手写矢量字库引擎 (single_stroke_font.py)
================================================
彻底告别 TrueType 双线空心字！
- 9,574 个常用简/繁体汉字：基于 MakeMeAHanzi 真人笔顺单线骨架 (medians) + 样条平滑
- 英文字母与数字：基于 Hershey 单线工程/手写矢量字体 (futural / scripts / cursive)
- 全套中文标点与大学物理/电工常用数学符号（，。、；：！？（）×÷±≈ΩΔμ°…等）
"""

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

Polyline = np.ndarray

HANZI_DB_PATH = Path(__file__).resolve().parent / "fonts" / "hanzi_single_stroke.json"
_HANZI_DB: Optional[Dict[str, list]] = None
_HERSHEY_CACHE: Dict[str, object] = {}


def _load_hanzi_db() -> Dict[str, list]:
    global _HANZI_DB
    if _HANZI_DB is None:
        if not HANZI_DB_PATH.exists():
            raise FileNotFoundError(f"单线汉字库不存在: {HANZI_DB_PATH}")
        _HANZI_DB = json.loads(HANZI_DB_PATH.read_text(encoding="utf-8"))
    return _HANZI_DB


def _get_hershey(style: str = "futural"):
    if style not in _HERSHEY_CACHE:
        from HersheyFonts import HersheyFonts
        hf = HersheyFonts()
        avail = hf.default_font_names
        chosen = style if style in avail else ("scripts" if "scripts" in avail else "futural")
        hf.load_default_font(chosen)
        hf.normalize_rendering(1.0)
        _HERSHEY_CACHE[style] = hf
    return _HERSHEY_CACHE[style]


def _smooth_stroke(pts: np.ndarray, subdiv: int = 2) -> np.ndarray:
    """对多点笔画做轻度 Chaikin 切角平滑，让撇捺弯钩如真实中性笔一样顺滑"""
    if len(pts) <= 2 or subdiv <= 0:
        return pts
    cur = pts.copy()
    for _ in range(subdiv):
        if len(cur) <= 2:
            break
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        nxt.append(cur[-1])
        cur = np.asarray(nxt, dtype=float)
    return cur


def _arc(cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float, n: int = 12) -> List[Tuple[float, float]]:
    th = np.linspace(math.radians(a0_deg), math.radians(a1_deg), n)
    return [(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in th]


# ==============================================================================
# 内置单线中文标点 & 大学物理/数学符号（归一化在 [0..1]×[0..1]，基线 y=0.05，顶 y=0.92）
# 返回 (strokes_list, advance_ratio)
# ==============================================================================
def _symbol_strokes(ch: str) -> Optional[Tuple[List[List[Tuple[float, float]]], float]]:
    if ch == "，":
        return ([[(0.32, 0.24), (0.36, 0.14), (0.24, -0.02)]], 0.70)
    if ch == "。":
        return ([_arc(0.30, 0.16, 0.11, 0.11, 0, 360, 14)], 0.75)
    if ch == "、":
        return ([[(0.22, 0.26), (0.42, 0.08)]], 0.70)
    if ch == "；":
        return ([[(0.34, 0.50), (0.34, 0.44)], [(0.34, 0.24), (0.36, 0.14), (0.24, -0.02)]], 0.70)
    if ch == "：":
        return ([[(0.32, 0.52), (0.32, 0.45)], [(0.32, 0.20), (0.32, 0.13)]], 0.65)
    if ch == "！":
        return ([[(0.34, 0.85), (0.34, 0.30)], [(0.34, 0.16), (0.34, 0.09)]], 0.65)
    if ch == "？":
        return ([_arc(0.36, 0.68, 0.16, 0.16, 160, -70, 12) + [(0.36, 0.34)], [(0.36, 0.16), (0.36, 0.09)]], 0.72)
    if ch == "（":
        return ([_arc(0.50, 0.46, 0.20, 0.44, 118, 242, 12)], 0.66)
    if ch == "(":
        return ([_arc(0.36, 0.46, 0.16, 0.42, 118, 242, 12)], 0.48)
    if ch == "）":
        return ([_arc(0.14, 0.46, 0.20, 0.44, -62, 62, 12)], 0.66)
    if ch == ")":
        return ([_arc(0.12, 0.46, 0.16, 0.42, -62, 62, 12)], 0.48)
    if ch == "《":
        return ([[(0.55, 0.82), (0.24, 0.46), (0.55, 0.10)], [(0.74, 0.82), (0.43, 0.46), (0.74, 0.10)]], 0.85)
    if ch == "》":
        return ([[(0.14, 0.82), (0.45, 0.46), (0.14, 0.10)], [(0.33, 0.82), (0.64, 0.46), (0.33, 0.10)]], 0.85)
    if ch in ("“", "「"):
        return ([[(0.32, 0.86), (0.22, 0.68)], [(0.52, 0.86), (0.42, 0.68)]], 0.65)
    if ch in ("”", "」"):
        return ([[(0.28, 0.86), (0.18, 0.68)], [(0.48, 0.86), (0.38, 0.68)]], 0.65)
    if ch == "—":
        return ([[(0.05, 0.45), (0.95, 0.45)]], 1.0)
    if ch == "…":
        return ([[(0.15, 0.18), (0.18, 0.18)], [(0.45, 0.18), (0.48, 0.18)], [(0.75, 0.18), (0.78, 0.18)]], 0.95)
    if ch == "·":
        return ([_arc(0.30, 0.45, 0.05, 0.05, 0, 360, 8)], 0.60)
    if ch == "×":
        return ([[(0.14, 0.20), (0.66, 0.72)], [(0.14, 0.72), (0.66, 0.20)]], 0.80)
    if ch == "÷":
        return ([[(0.10, 0.46), (0.70, 0.46)], [(0.40, 0.70), (0.40, 0.64)], [(0.40, 0.28), (0.40, 0.22)]], 0.80)
    if ch == "±":
        return ([[(0.12, 0.56), (0.68, 0.56)], [(0.40, 0.84), (0.40, 0.28)], [(0.12, 0.16), (0.68, 0.16)]], 0.82)
    if ch == "≈":
        t = np.linspace(0, 1, 13)
        w1 = [(0.08 + 0.66 * u, 0.58 + 0.08 * math.sin(2 * math.pi * u)) for u in t]
        w2 = [(0.08 + 0.66 * u, 0.34 + 0.08 * math.sin(2 * math.pi * u)) for u in t]
        return ([w1, w2], 0.82)
    if ch == "≠":
        return ([[(0.10, 0.58), (0.70, 0.58)], [(0.10, 0.34), (0.70, 0.34)], [(0.56, 0.80), (0.24, 0.12)]], 0.82)
    if ch == "≤":
        return ([[(0.64, 0.80), (0.14, 0.54), (0.64, 0.28)], [(0.14, 0.14), (0.64, 0.14)]], 0.80)
    if ch == "≥":
        return ([[(0.14, 0.80), (0.64, 0.54), (0.14, 0.28)], [(0.14, 0.14), (0.64, 0.14)]], 0.80)
    if ch == "°":
        return ([_arc(0.24, 0.76, 0.11, 0.11, 0, 360, 12)], 0.50)
    if ch == "Ω":
        body = [(0.10, 0.12), (0.30, 0.12)] + _arc(0.42, 0.50, 0.30, 0.34, 240, -60, 18) + [(0.54, 0.12), (0.74, 0.12)]
        return ([body], 0.86)
    if ch == "Δ":
        return ([[(0.10, 0.10), (0.42, 0.84), (0.74, 0.10), (0.10, 0.10)]], 0.84)
    if ch == "μ":
        return ([[(0.18, 0.62), (0.12, -0.08)], [(0.16, 0.30), (0.28, 0.14), (0.46, 0.16), (0.56, 0.36)], [(0.58, 0.62), (0.56, 0.12), (0.68, 0.12)]], 0.76)
    if ch == "π":
        return ([[(0.10, 0.62), (0.72, 0.62)], [(0.26, 0.62), (0.22, 0.12)], [(0.52, 0.62), (0.52, 0.14), (0.64, 0.12)]], 0.80)
    if ch == "λ":
        return ([[(0.20, 0.84), (0.66, 0.10)], [(0.42, 0.48), (0.16, 0.10)]], 0.80)
    if ch == "α":
        return ([[(0.66, 0.56), (0.42, 0.18), (0.22, 0.16), (0.14, 0.36), (0.22, 0.56), (0.42, 0.52), (0.66, 0.14)]], 0.78)
    if ch == "β":
        return ([[(0.20, -0.06), (0.24, 0.82)] + _arc(0.40, 0.68, 0.18, 0.14, 90, -90, 10) + _arc(0.42, 0.34, 0.22, 0.20, 90, -90, 10) + [(0.20, 0.14)]], 0.76)
    if ch == "Σ":
        return ([[(0.70, 0.82), (0.14, 0.82), (0.48, 0.46), (0.14, 0.10), (0.70, 0.10)]], 0.82)
    return None


def char_advance_single(ch: str, font_mm: float) -> float:
    if ch == " ":
        return font_mm * 0.42
    if ch == "\t":
        return font_mm * 1.6
    sym = _symbol_strokes(ch)
    if sym is not None:
        return font_mm * sym[1]
    if ord(ch) < 128:
        if ch in "il1I.,:;!'|":
            return font_mm * 0.38
        if ch in "mwMW":
            return font_mm * 0.78
        return font_mm * 0.58
    return font_mm * 1.00


# ==============================================================================
# 手写笔锋风格配置表（零空心，全部真单线！）
#   - neat : 工整工程体（MakeMeAHanzi 原骨架 + Hershey futural）
#   - pen  : 自然行楷手写 + 笔锋（扛肩微斜 + 起笔顿锋 + 笔断意连出锋 + Hershey scripts 手写英文）
#   - free : 潇洒行书手写 + 强笔锋 + 轻度连笔牵丝（Hershey cursive 手写英文）
# ==============================================================================
HANDWRITING_PRESETS = {
    "neat": {
        "hershey": "futural",
        "hershey_upper": "futural",
        "rise_y": 0.0,
        "slant_x": 0.0,
        "aspect_x": 1.0,
        "aspect_y": 1.0,
        "bow": 0.0,
        "entry_flick": 0.0,
        "exit_flick": 0.0,
        "ligature_prob": 0.0,
        "size_jitter": 0.03,
        "ang_deg": 1.5,
        "dy_mm": 0.14,
        "stroke_shift": 0.0,
        "warp_amp": 0.0,
        "aspect_jitter": 0.0,
        "stroke_len_jitter": 0.0,
        "stroke_rot_deg": 0.0,
    },
    "pen": {
        "hershey": "futural",        # 纯单线清爽手写英文（自然微右斜+手腕弧度，告别难认花体连笔）
        "hershey_upper": "futural",
        "rise_y": 0.075,             # 同一人固定「扛肩」基因 (~4.3°)
        "slant_x": 0.080,            # 同一人固定微右倾基因（中英文协调统一）
        "aspect_x": 1.08,            # 横向更舒展防糊（0.5mm 弹簧笔偏旁彻底拉开间隙）
        "aspect_y": 1.04,
        "bow": 0.034,                # 直线带柔和自然手腕微弧
        "entry_flick": 0.030,        # 克制的起笔轻顿入锋（绝不粘连相邻笔画）
        "exit_flick": 0.044,         # 利落短出锋（0.5mm 弹簧笔绝不糊字）
        "ligature_prob": 0.0,        # 彻底关闭软件人工牵丝连笔！每一笔干干净净
        "size_jitter": 0.080,        # 大小自然错落
        "ang_deg": 3.4,              # 单字轻微自由倾角
        "dy_mm": 0.28,               # 基线自然微起伏
        "stroke_shift": 0.020,       # 同字笔画相对位置微松弛（防内部小笔画漂出框）
        "warp_amp": 0.056,           # 2D 平滑非线性变形场：同字每次重心/偏旁宽窄各不相同！
        "aspect_jitter": 0.085,      # 同字每次宽窄高矮独立微变（绝不 1:1 复刻！）
        "stroke_len_jitter": 0.085,  # 每条笔画独立长短伸缩 ±8.5%
        "stroke_rot_deg": 3.2,       # 每条笔画独立微转角 ±3.2°
    },
    "free": {
        "hershey": "futural",
        "hershey_upper": "futural",
        "rise_y": 0.115,             # 更明显行书扛肩 (~6.5°)
        "slant_x": 0.125,            # 潇洒右倾
        "aspect_x": 0.92,
        "aspect_y": 1.08,
        "bow": 0.052,                # 更灵动的弧线张力
        "entry_flick": 0.075,        # 明显起笔锋芒
        "exit_flick": 0.115,         # 明显收笔勾挑出锋
        "ligature_prob": 0.15,       # 轻度行书牵丝
        "size_jitter": 0.105,        # 更自由的大小错落
        "ang_deg": 4.8,
        "dy_mm": 0.38,
        "stroke_shift": 0.034,
        "warp_amp": 0.082,           # 更强的同字不同形非线性手写变形
        "aspect_jitter": 0.11,
        "stroke_len_jitter": 0.11,
        "stroke_rot_deg": 4.6,
    },
}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-8 else np.array([1.0, 0.0])


def _apply_glyph_morph_field(
    strokes: List[np.ndarray],
    cx: float,
    cy: float,
    font_mm: float,
    warp_amp: float,
    rng: random.Random,
) -> List[np.ndarray]:
    """
    2D 平滑非线性空间扭曲场（同字不同形核心算法）：
    在保持「同一人笔迹风格基因」和笔画绝对平滑的前提下，每次出现都微调
    字符的左右偏旁宽窄、上下松紧、重心偏置与撇捺张开度，彻底消除打印机 1:1 复制感！
    """
    if warp_amp <= 0 or not strokes:
        return strokes
    amp = warp_amp * font_mm
    ax1, ax2, ax3 = rng.uniform(-1, 1) * amp, rng.uniform(-0.8, 0.8) * amp, rng.uniform(-0.8, 0.8) * amp
    ay1, ay2, ay3 = rng.uniform(-1, 1) * amp, rng.uniform(-0.8, 0.8) * amp, rng.uniform(-0.8, 0.8) * amp
    ph1, ph2 = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    norm = max(font_mm, 1.0)

    warped: List[np.ndarray] = []
    for st in strokes:
        p = st.copy()
        u = (p[:, 0] - cx) / norm
        v = (p[:, 1] - cy) / norm
        du = ax1 * np.sin(math.pi * v + ph1) + ax2 * (u * u - v * v) + ax3 * (u * v)
        dv = ay1 * np.sin(math.pi * u + ph2) + ay2 * (u * u - v * v) + ay3 * (u * v)
        p[:, 0] += du
        p[:, 1] += dv
        warped.append(p)
    return warped


def _apply_calligraphy_flair(
    strokes: List[np.ndarray],
    font_mm: float,
    preset: dict,
    rng: random.Random,
    is_hanzi: bool = True,
) -> List[np.ndarray]:
    """为单线笔画注入真实手写笔锋 + 笔画级独立运动学微变（长短/倾角/弧度/起收锋每次各不相同）"""
    if not strokes:
        return []
    bow_k = preset["bow"]
    entry_k = preset["entry_flick"]
    exit_k = preset["exit_flick"]
    shift_k = preset["stroke_shift"] * font_mm
    len_jit = preset.get("stroke_len_jitter", 0.0)
    rot_deg = preset.get("stroke_rot_deg", 0.0)
    lig_prob = preset["ligature_prob"] if is_hanzi else 0.0

    styled: List[np.ndarray] = []
    n_st = len(strokes)
    # 复杂多笔画汉字（>=10笔）自动克制起收锋长度，彻底防止 0.5mm 笔内部重叠糊字
    if is_hanzi and n_st >= 10:
        entry_k *= 0.65
        exit_k *= 0.65

    for idx, st in enumerate(strokes):
        pts = st.copy()
        if len(pts) < 2:
            continue

        # 1) 笔画级独立伸缩 + 独立微旋转 + 相对位置轻微松弛（彻底打破同字 1:1 复刻！）
        mid_pt = 0.5 * (pts[0] + pts[-1])
        if len_jit > 0:
            s_len = 1.0 + rng.uniform(-len_jit, len_jit)
            pts = (pts - mid_pt) * s_len + mid_pt
        if rot_deg > 0:
            r_ang = math.radians(rng.uniform(-rot_deg, rot_deg) * (1.0 if is_hanzi else 0.7))
            cr, sr = math.cos(r_ang), math.sin(r_ang)
            r_mat = np.array([[cr, -sr], [sr, cr]])
            pts = (pts - mid_pt) @ r_mat.T + mid_pt
        if shift_k > 0:
            sc = 1.0 if is_hanzi else 0.55
            pts[:, 0] += rng.uniform(-shift_k * sc, shift_k * sc)
            pts[:, 1] += rng.uniform(-shift_k * sc, shift_k * sc)

        # 2) 为笔直僵硬的笔画增加手腕自然微弧（横向微上拱，竖向微舒展）
        chord = pts[-1] - pts[0]
        chord_len = float(np.hypot(chord[0], chord[1]))
        if bow_k > 0 and chord_len > font_mm * 0.18:
            if len(pts) == 2:
                u = np.linspace(0.0, 1.0, 5)[:, None]
                pts = (1.0 - u) * pts[0] + u * pts[1]
            t_param = np.linspace(0.0, 1.0, len(pts))
            perp = np.array([-chord[1], chord[0]]) / max(chord_len, 1e-6)
            if abs(chord[0]) > abs(chord[1]) * 1.4:
                sign = 1.0 if perp[1] >= 0 else -1.0
                amp = chord_len * bow_k * rng.uniform(0.30, 1.25) * sign
            else:
                amp = chord_len * bow_k * rng.uniform(-1.1, 1.1)
            pts = pts + (np.sin(math.pi * t_param) * amp)[:, None] * perp[None, :]

        # 3) 起笔入锋轻顿（随机变化概率与切入角，有时利落直入、有时轻顿带锋）
        if is_hanzi and entry_k > 0 and chord_len > font_mm * 0.30 and rng.random() < 0.70:
            t0 = _unit(pts[1] - pts[0])
            ang_in = math.radians(rng.uniform(14.0, 32.0))
            ca, sa = math.cos(ang_in), math.sin(ang_in)
            d_in = np.array([t0[0] * ca - t0[1] * sa, t0[0] * sa + t0[1] * ca])
            elen = font_mm * entry_k * rng.uniform(0.45, 1.25)
            p_in = pts[0] - d_in * elen
            pts = np.vstack([p_in[None, :], pts])

        # 4) 收笔呼应出锋（每次出锋力度自然变化）
        if is_hanzi and exit_k > 0 and chord_len > font_mm * 0.18 and rng.random() < 0.75:
            t_end = _unit(pts[-1] - pts[-2])
            if idx + 1 < n_st and len(strokes[idx + 1]) >= 2:
                next_start = strokes[idx + 1][0]
                to_next = next_start - pts[-1]
                gap = float(np.hypot(to_next[0], to_next[1]))
                d_next = _unit(to_next)
                flick_dir = _unit(0.45 * t_end + 0.55 * d_next)
                flen = min(gap * 0.28, font_mm * exit_k * rng.uniform(0.45, 1.25))
            else:
                flick_dir = t_end
                flen = font_mm * exit_k * rng.uniform(0.45, 1.15)
            if flen > 0.06:
                p_out = pts[-1] + flick_dir * flen
                pts = np.vstack([pts, p_out[None, :]])

        styled.append(pts)

    # 5) 轻度连笔牵丝（pen 模式默认 0.0 彻底防 0.5mm 弹簧笔糊字）
    if lig_prob > 0 and len(styled) >= 2:
        merged: List[np.ndarray] = [styled[0]]
        max_gap = font_mm * 0.24
        for nxt in styled[1:]:
            prev = merged[-1]
            p_end, p_start = prev[-1], nxt[0]
            gap = float(np.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1]))
            if 0.05 < gap <= max_gap and rng.random() < lig_prob:
                mid = 0.5 * (p_end + p_start) + np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)]) * font_mm
                merged[-1] = np.vstack([prev, mid[None, :], nxt])
            else:
                merged.append(nxt)
        styled = merged

    return styled


def render_single_stroke_char(
    ch: str,
    x: float,
    y: float,
    font_mm: float,
    rng: Optional[random.Random] = None,
    humanize: float = 0.5,
    hershey_style: Optional[str] = None,
    preset_name: str = "pen",
) -> Tuple[List[Polyline], float]:
    """
    将任意单个字符渲染为【真正的单线实心手写笔画】（绝不空心！）。
    preset_name:
      - "pen"  : 自然行楷手写 + 笔锋（默认，扛肩 + 笔断意连出锋 + 手写英文）
      - "free" : 潇洒行书手写 + 强笔锋 + 轻度牵丝
      - "neat" : 工整工程体
    """
    if ch == " ":
        return [], font_mm * 0.42
    if ch == "\t":
        return [], font_mm * 1.6

    if rng is None:
        rng = random.Random(0)

    preset = HANDWRITING_PRESETS.get(preset_name, HANDWRITING_PRESETS["pen"])
    h_factor = max(0.0, humanize)

    # 笔画极少的汉字（如 一、二、十、人、大、口）手写时天然略小更耐看
    hanzi_db = _load_hanzi_db()
    is_hanzi = ch in hanzi_db
    complexity_scale = 1.0
    if is_hanzi and preset_name != "neat":
        n_st = len(hanzi_db[ch])
        if n_st <= 3:
            complexity_scale = 0.88
        elif n_st <= 5:
            complexity_scale = 0.94
        elif n_st >= 10:
            complexity_scale = 1.08

    scale_jit = complexity_scale * (1.0 + rng.uniform(-preset["size_jitter"], preset["size_jitter"]) * min(1.5, h_factor + 0.3))
    dy = rng.uniform(-preset["dy_mm"], preset["dy_mm"]) * h_factor
    ang = math.radians(rng.uniform(-preset["ang_deg"], preset["ang_deg"]) * h_factor)
    ca, sa = math.cos(ang), math.sin(ang)
    rot = np.array([[ca, -sa], [sa, ca]])

    raw_strokes: List[np.ndarray] = []
    adv_mm = char_advance_single(ch, font_mm)

    # 1) 9,574 汉字真人笔顺单线库
    if is_hanzi:
        em = 980.0
        s = (font_mm * scale_jit) / em
        for med in hanzi_db[ch]:
            if len(med) < 2:
                continue
            pts = np.asarray(med, dtype=float)
            pts = _smooth_stroke(pts, subdiv=1)
            pts[:, 0] = pts[:, 0] * s
            pts[:, 1] = pts[:, 1] * s
            raw_strokes.append(pts)
        adv_mm = font_mm * (0.98 if preset_name != "neat" else 1.04) * (0.92 + 0.08 * complexity_scale)

    # 2) 内置中文标点与物理/数学符号
    elif _symbol_strokes(ch) is not None:
        sym_strokes, adv_ratio = _symbol_strokes(ch)
        s = font_mm * scale_jit
        for st in sym_strokes:
            pts = np.asarray(st, dtype=float) * s
            raw_strokes.append(pts)
        adv_mm = font_mm * adv_ratio

    # 3) ASCII 英文/数字/基础符号 -> 清爽自然微右斜手写英文字体（与汉字等高协调）
    elif 33 <= ord(ch) <= 126:
        if ch.isupper() and preset_name != "neat":
            eff_hershey = preset.get("hershey_upper", "futural")
        else:
            eff_hershey = hershey_style or preset["hershey"]
        hf = _get_hershey(eff_hershey)
        h_strokes = list(hf.strokes_for_text(ch))
        if h_strokes:
            # 微调英文字高比例，与旁边的汉字视觉高度完全协调
            s = (font_mm * 0.88 * scale_jit) / 0.85
            xs = [pt[0] for st in h_strokes for pt in st]
            xmin_h, xmax_h = min(xs), max(xs)
            for st in h_strokes:
                pts = np.asarray(st, dtype=float)
                pts[:, 0] = (pts[:, 0] - xmin_h) * s
                pts[:, 1] = (pts[:, 1] - 0.22) * s
                raw_strokes.append(pts)
            gw = (xmax_h - xmin_h) * s
            gap_k = 0.13 if ch.islower() else 0.15
            adv_mm = max(gw + font_mm * gap_k, font_mm * 0.28)

    if not raw_strokes:
        return [], adv_mm

    # 施加同一人固定风格基因（扛肩+右倾）+ 每次独立的宽窄高矮微变 + 2D 非线性同字不同形变形场
    all_pts = np.vstack(raw_strokes)
    cx = float((all_pts[:, 0].min() + all_pts[:, 0].max()) * 0.5)
    cy = float((all_pts[:, 1].min() + all_pts[:, 1].max()) * 0.5)
    aj = preset.get("aspect_jitter", 0.0) * min(1.3, h_factor + 0.3)
    rise_y = preset["rise_y"] * (1.0 + rng.uniform(-0.25, 0.25) * h_factor)
    slant_x = preset["slant_x"] + rng.uniform(-0.035, 0.035) * h_factor
    ax = preset["aspect_x"] * (1.0 + rng.uniform(-aj, aj))
    ay = preset["aspect_y"] * (1.0 + rng.uniform(-aj * 0.8, aj * 0.8))

    transformed: List[np.ndarray] = []
    for pts in raw_strokes:
        p = pts.copy()
        dx_c = (p[:, 0] - cx) * ax
        dy_c = (p[:, 1] - cy) * ay
        nx = cx + dx_c + slant_x * dy_c
        ny = cy + dy_c + (rise_y * dx_c if is_hanzi else 0.0)
        p[:, 0], p[:, 1] = nx, ny
        if ang != 0.0:
            p = (p - np.array([cx, cy])) @ rot.T + np.array([cx, cy])
        transformed.append(p)

    # 同字不同形非线性变形场 + 笔画级独立伸缩/旋转/笔锋
    if preset_name != "neat":
        warp_amp = preset.get("warp_amp", 0.0) * min(1.3, h_factor + 0.25) * (1.0 if is_hanzi else 0.65)
        transformed = _apply_glyph_morph_field(transformed, cx, cy, font_mm, warp_amp, rng)
        transformed = _apply_calligraphy_flair(transformed, font_mm, preset, rng, is_hanzi=is_hanzi)

    out: List[Polyline] = []
    for p in transformed:
        q = p.copy()
        q[:, 0] += x
        q[:, 1] += y + dy
        out.append(q)

    adv_mm *= (1.0 + rng.uniform(-0.04, 0.05) * h_factor)
    return out, adv_mm


# ==============================================================================
# 真实笔误 + 6 种各不相同的手写划掉效果（每次划掉绝不重样！）
# ==============================================================================
COMMON_CONFUSABLES: Dict[str, List[str]] = {
    "排": ["非", "推", "拍"],
    "查": ["木", "茶", "直"],
    "路": ["陆", "各", "露"],
    "配": ["己", "记", "起"],
    "设": ["没", "投", "说"],
    "备": ["各", "条", "复"],
    "层": ["居", "尾", "屋"],
    "网": ["冈", "同", "岗"],
    "端": ["瑞", "喘"],
    "通": ["涌", "痛", "用"],
    "状": ["壮", "妆", "犬"],
    "态": ["太", "大", "志"],
    "接": ["按", "拉", "妾"],
    "口": ["日", "中"],
    "修": ["休", "条", "悠"],
    "复": ["夏", "备", "腹"],
    "环": ["坏", "怀", "杯"],
    "根": ["跟", "很", "恨"],
    "由": ["田", "甲", "申"],
    "过": ["寸", "讨", "付"],
    "滤": ["虑", "虚"],
    "定": ["宝", "实", "走"],
    "位": ["住", "拉", "立"],
    "测": ["侧", "则", "厕"],
    "试": ["式", "诚", "代"],
    "掌": ["常", "堂", "当"],
    "握": ["屋", "掘", "提"],
    "防": ["访", "仿", "放"],
    "冗": ["沉", "机"],
    "余": ["途", "除", "茶"],
    "邻": ["令", "领", "冷"],
    "主": ["王", "玉", "注"],
    "分": ["公", "八", "份"],
    "域": ["城", "或", "减"],
    "链": ["连", "练", "莲"],
    "物": ["特", "牧", "牛"],
    "理": ["埋", "里", "礼"],
    "仪": ["义", "仅", "议"],
    "器": ["哭", "品"],
    "跟": ["根", "很"],
    "踪": ["综", "宗"],
    "验": ["检", "险", "脸"],
    "收": ["改", "放", "叫"],
    "序": ["予", "存", "度"],
    "规": ["观", "现", "见"],
}

CROSSOUT_STYLES = [
    "double_strike",    # 1. 随手横划两道（略斜、长短不一）
    "slash_pair",       # 2. 快速双斜杠 //
    "hurried_x",        # 3. 潦草打叉 ×（两笔不对称带出锋）
    "zigzag_scribble",  # 4. 一笔来回锯齿涂掉
    "loop_scribble",    # 5. 一笔打圈乱涂
    "wave_strike",      # 6. 急促波浪线划掉 + 回撇
]


def _jiggle_curve(pts: np.ndarray, amp: float, rng: random.Random) -> np.ndarray:
    """给划掉笔画增加一点手腕微抖动，更自然"""
    if len(pts) <= 2 or amp <= 0:
        return pts
    out = pts.copy()
    out[1:-1, 0] += [rng.uniform(-amp, amp) for _ in range(len(pts) - 2)]
    out[1:-1, 1] += [rng.uniform(-amp, amp) for _ in range(len(pts) - 2)]
    return out


def generate_crossout_strokes(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    style: str,
    rng: random.Random,
) -> List[Polyline]:
    """针对错字包围盒 [x0, x1] × [y0, y1] 生成对应风格的纯手写划掉笔迹"""
    w = max(x1 - x0, 1.8)
    h = max(y1 - y0, 1.8)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    pad_x = w * rng.uniform(0.10, 0.22)
    pad_y = h * rng.uniform(0.06, 0.16)
    lx, rx = x0 - pad_x, x1 + pad_x
    by, ty = y0 - pad_y, y1 + pad_y

    if style == "double_strike":
        # 两道略有倾斜、高低错落、略带弧度的快横线
        strokes = []
        for dy_r in (rng.uniform(-0.14, -0.05), rng.uniform(0.08, 0.18)):
            y_l = cy + dy_r * h + rng.uniform(-0.18, 0.12) * h
            y_r = cy + dy_r * h + rng.uniform(-0.08, 0.22) * h
            u = np.linspace(0, 1, 7)
            bow = rng.uniform(-0.08, 0.12) * h
            xs = (lx + rng.uniform(-0.05, 0.12) * w) * (1 - u) + (rx + rng.uniform(-0.12, 0.08) * w) * u
            ys = y_l * (1 - u) + y_r * u + np.sin(math.pi * u) * bow
            strokes.append(_jiggle_curve(np.column_stack([xs, ys]), 0.06, rng))
        return strokes

    elif style == "slash_pair":
        # 两笔快速斜撇 //（右上向左下狠划两道）
        strokes = []
        for shift in (-0.16, 0.14):
            u = np.linspace(0, 1, 6)
            sx = cx + (shift + 0.34) * w + rng.uniform(-0.06, 0.06) * w
            ex = cx + (shift - 0.36) * w + rng.uniform(-0.06, 0.06) * w
            sy = ty + rng.uniform(-0.05, 0.08) * h
            ey = by + rng.uniform(-0.08, 0.05) * h
            bow = rng.uniform(-0.07, 0.07) * w
            xs = sx * (1 - u) + ex * u + np.sin(math.pi * u) * bow
            ys = sy * (1 - u) + ey * u
            strokes.append(_jiggle_curve(np.column_stack([xs, ys]), 0.05, rng))
        return strokes

    elif style == "hurried_x":
        # 潦草不对称打叉 ×（先撇后捺，带轻弧出锋）
        u = np.linspace(0, 1, 6)
        s1 = np.column_stack([
            (rx + rng.uniform(-0.05, 0.08) * w) * (1 - u) + (lx + rng.uniform(-0.08, 0.05) * w) * u,
            (ty + rng.uniform(-0.08, 0.08) * h) * (1 - u) + (by + rng.uniform(-0.08, 0.05) * h) * u + np.sin(math.pi * u) * rng.uniform(-0.08, 0.08) * h,
        ])
        s2 = np.column_stack([
            (lx + rng.uniform(-0.05, 0.10) * w) * (1 - u) + (rx + rng.uniform(-0.05, 0.12) * w) * u,
            (ty + rng.uniform(-0.12, 0.04) * h) * (1 - u) + (by + rng.uniform(-0.06, 0.10) * h) * u + np.sin(math.pi * u) * rng.uniform(-0.08, 0.08) * h,
        ])
        return [_jiggle_curve(s1, 0.06, rng), _jiggle_curve(s2, 0.06, rng)]

    elif style == "zigzag_scribble":
        # 一笔急促来回锯齿涂抹（Z 字连涂 4~5 折）
        n_turns = rng.randint(4, 6)
        pts = []
        tilt = rng.uniform(-0.15, 0.15)
        for i in range(n_turns):
            frac = i / (n_turns - 1)
            px = lx + frac * (rx - lx) + rng.uniform(-0.06, 0.06) * w
            py = (ty if i % 2 == 0 else by) + (frac - 0.5) * tilt * h + rng.uniform(-0.12, 0.12) * h
            pts.append([px, py])
        # 平滑折角让高速落笔更像真手腕挥动
        return [_smooth_stroke(np.asarray(pts, dtype=float), subdiv=1)]

    elif style == "loop_scribble":
        # 一笔连续椭圆形打圈乱涂（2.5~3.2 圈，略向右漂移）
        turns = rng.uniform(2.3, 3.1)
        t = np.linspace(0.0, turns * 2 * math.pi, 38)
        drift = np.linspace(-0.22, 0.24, len(t))
        rx_a = w * rng.uniform(0.36, 0.48)
        ry_a = h * rng.uniform(0.32, 0.44)
        phase = rng.uniform(0, 2 * math.pi)
        xs = cx + drift * w + rx_a * np.cos(t + phase) * (0.85 + 0.25 * np.sin(t * 0.4))
        ys = cy + ry_a * np.sin(t + phase) * (0.85 + 0.22 * np.cos(t * 0.35))
        return [_jiggle_curve(np.column_stack([xs, ys]), 0.05, rng)]

    else:  # "wave_strike"
        # 急促波浪线涂划 + 顺手回撇一小段
        t = np.linspace(0.0, 1.0, 20)
        cycles = rng.uniform(2.2, 3.3)
        xs = lx + (rx - lx) * t
        ys = cy + rng.uniform(-0.1, 0.1) * h + np.sin(t * cycles * 2 * math.pi) * (h * rng.uniform(0.18, 0.28)) + (t - 0.5) * rng.uniform(-0.15, 0.20) * h
        # 尾端回撇一小笔
        back_x = rx - w * rng.uniform(0.45, 0.72)
        back_y = cy + rng.uniform(-0.22, 0.22) * h
        pts = np.vstack([np.column_stack([xs, ys]), np.array([[back_x, back_y]])])
        return [_jiggle_curve(pts, 0.05, rng)]


def pick_realistic_typo_char(target_ch: str, rng: random.Random) -> Tuple[str, Optional[int]]:
    """
    为目标汉字挑选一个真实的笔误：
    - 50% 概率：写错成常见形近字 / 同音字
    - 50% 概率：写到一半（只写了前 2~4 笔）发现写错立刻划掉！（超级真实！）
    返回: (错误字符, 截断笔画数或 None)
    """
    hanzi_db = _load_hanzi_db()
    if target_ch in COMMON_CONFUSABLES and rng.random() < 0.55:
        cands = [c for c in COMMON_CONFUSABLES[target_ch] if c in hanzi_db]
        if cands:
            chosen = rng.choice(cands)
            # 偶尔形近字也只写了一半就反应过来划掉
            if len(hanzi_db[chosen]) >= 5 and rng.random() < 0.35:
                return chosen, rng.randint(2, min(4, len(hanzi_db[chosen]) - 1))
            return chosen, None

    # 否则写目标字或一个常用错字的前半截（半成品划掉）
    if target_ch in hanzi_db and len(hanzi_db[target_ch]) >= 5:
        return target_ch, rng.randint(2, min(4, len(hanzi_db[target_ch]) - 2))
    fallback = rng.choice(["的", "了", "不", "在", "有", "和", "一", "中"])
    return fallback, None


def render_crossed_out_typo(
    target_ch: str,
    x: float,
    y: float,
    font_mm: float,
    crossout_style: str,
    rng: random.Random,
    humanize: float = 0.65,
    hershey_style: Optional[str] = None,
    preset_name: str = "pen",
) -> Tuple[List[Polyline], float]:
    """在 (x, y) 处先写出一个逼真笔误，再叠加指定风格的划掉笔迹，返回 (总笔画, 占用宽度)"""
    wrong_ch, max_strokes = pick_realistic_typo_char(target_ch, rng)
    typo_polys, adv = render_single_stroke_char(
        wrong_ch, x, y, font_mm,
        rng=rng, humanize=humanize, hershey_style=hershey_style, preset_name=preset_name,
    )
    if max_strokes is not None and len(typo_polys) > max_strokes:
        typo_polys = typo_polys[:max_strokes]

    if not typo_polys:
        return [], 0.0

    all_pts = np.vstack(typo_polys)
    bx0, by0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    bx1, by1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    # 如果只写了半个字，包围盒略扩展到合理手写宽度方便自然划掉
    if bx1 - bx0 < font_mm * 0.45:
        bx1 = bx0 + font_mm * 0.62
    if by1 - by0 < font_mm * 0.45:
        by1 = by0 + font_mm * 0.65

    cross_strokes = generate_crossout_strokes(bx0, by0, bx1, by1, crossout_style, rng)
    # 划掉之后稍微空出一点间隙再写正确的字
    total_adv = max(adv, (bx1 - x) + font_mm * 0.25)
    return typo_polys + cross_strokes, total_adv


def text_to_single_stroke_with_profiles(
    text: str,
    font_mm: float = 8.0,
    line_spacing: float = 1.45,
    humanize: float = 0.55,
    seed: int = 42,
    hershey_style: Optional[str] = None,
    preset_name: str = "pen",
    n_profile_samples: int = 24,
) -> Tuple[List[Polyline], List[Optional[np.ndarray]]]:
    """
    同 text_to_single_stroke_polylines，但同步返回每条笔画对应的 MakeMeAHanzi 楷书轮廓宽度曲线
    (供 brush_dynamics.py 方案 B 'contour' 模式直接映射为 Z 轴压感深度；非汉字笔画对应 None)。
    """
    import brush_dynamics as bd

    rng = random.Random(seed)
    lines = text.replace("\\n", "\n").splitlines()
    out: List[Polyline] = []
    profiles: List[Optional[np.ndarray]] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        base_y = -idx * font_mm * line_spacing
        cur_x = rng.uniform(-0.3, 0.3) * humanize
        phase = rng.uniform(0.0, 2 * math.pi)
        for ci, ch in enumerate(line):
            wave = math.sin(phase + ci * 0.28) * 0.25 * humanize if preset_name != "neat" else 0.0
            c_polys, adv = render_single_stroke_char(
                ch, cur_x, base_y + wave, font_mm,
                rng=rng, humanize=humanize, hershey_style=hershey_style, preset_name=preset_name,
            )
            ch_profs = bd.get_hanzi_contour_width_profiles(ch, n_samples=n_profile_samples)
            for si, poly in enumerate(c_polys):
                out.append(poly)
                if ch_profs is not None and si < len(ch_profs):
                    profiles.append(ch_profs[si])
                else:
                    profiles.append(None)
            cur_x += adv
    return out, profiles


def text_to_single_stroke_polylines(
    text: str,
    font_mm: float = 8.0,
    line_spacing: float = 1.45,
    humanize: float = 0.55,
    seed: int = 42,
    hershey_style: Optional[str] = None,
    preset_name: str = "pen",
) -> List[Polyline]:
    """将多行中英文直接转为单线实心手写折线集合（含自然基线波浪起伏）"""
    rng = random.Random(seed)
    lines = text.replace("\\n", "\n").splitlines()
    out: List[Polyline] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        base_y = -idx * font_mm * line_spacing
        cur_x = rng.uniform(-0.3, 0.3) * humanize
        phase = rng.uniform(0.0, 2 * math.pi)
        for ci, ch in enumerate(line):
            # 整行柔和基线波浪（像真人无横线白纸书写）
            wave = math.sin(phase + ci * 0.28) * 0.25 * humanize if preset_name != "neat" else 0.0
            c_polys, adv = render_single_stroke_char(
                ch, cur_x, base_y + wave, font_mm,
                rng=rng, humanize=humanize, hershey_style=hershey_style, preset_name=preset_name,
            )
            out.extend(c_polys)
            cur_x += adv
    return out
