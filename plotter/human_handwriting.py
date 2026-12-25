#!/usr/bin/env python3
"""
Vyper 写字机 · 通用真人手写 3D 笔锋引擎 v15 (human_handwriting.py)
================================================================
面向 0.5 mm 硬双弹簧中性笔 + Marlin (M205 X7.00 Y7.00 Z0.30) 的通用硬笔行楷/行书引擎：
  1. 解剖级行楷结构塑形（v10.1 汉字几何与轻重提按 100% 锁定零回归！）。
  2. 几何感知 3D「游丝牵丝」智能连笔（margin=0.01, r<=0.12mm 严格零交叉！）。
  3. v15 巅峰拟真（Peak Human Realism）· 保留 v14 端正黄金圆 + 注入真实手写轻重与连笔笔势：
     - 零 Z 抖动方向性速度-墨重映射（Latin/数字 z_mid=0.0%！下行顿压 0.62× 浓实 >=420mm/min，上行/拱顶/出锋 1.18~1.30× 轻快）
     - 主竖笔升级 heavy (Z-0.31, f_h_lat≈600 抑爆防粗)，横杠保持 light (Z-0.24@1450)，弧环保持 med (Z-0.27@880)
     - 一笔回锋连写（h, n, b, r, u, p, y, d 消除拼装断口与多余抬笔卸力）+ 字级锁定防错位
     - 词级 AR(1) 腕弧漂移、自然 bigram 字距微调、混排中英基线/字高光学对齐 (cap_ratio 0.55→0.62)
     - 中文句号 `。` 物理最小空心半径 clamp>=0.56mm（7mm 亦清晰留孔不实心），保留 v10.1 3 次 rng 消耗
     - 保留 `/` 两侧 +0.10×h 留白、首笔冷启动预润 (F×0.72, Z-0.035mm) 与 live zero_hook_unload！
"""

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brush_dynamics as bd
import single_stroke_font as ssf

Polyline2D = np.ndarray
# stype ∈ {"heavy", "med", "taper", "swell", "hook", "qiansi"}
Breath = List[Tuple[str, np.ndarray]]


class AnnotatedBreath(list):
    """完全兼容 List[Tuple[str, np.ndarray]] 的 Breath 子类，附带逐段元数据（轮廓宽/字符/角点）。"""

    def __init__(self, items: Sequence[Tuple[str, np.ndarray]] = (), seg_meta: Optional[List[dict]] = None):
        super().__init__(items)
        self.seg_meta: List[dict] = list(seg_meta) if seg_meta is not None else [{} for _ in items]

    def append_seg(self, stype: str, pts: np.ndarray, meta: Optional[dict] = None) -> None:
        self.append((stype, pts))
        self.seg_meta.append(meta if meta is not None else {})


STYLE_PRESETS: Dict[str, dict] = {
    "xingkai": {
        "ligature_rate": 0.42,
        "kant_range": (5.0, 7.5),
        "kant_clamp": 11.0,
        "slant_range": (0.015, 0.042),
        "tighten_core": 0.095,
        "waist_box": 0.105,
        "aspect_x": 0.95,
        "aspect_y": 1.03,
        "stroke_rot_deg": 0.90,
        "box_rot_deg": 0.35,
        "stroke_scale_jit": 0.014,
        "warp_amp": 0.013,
        "hero_ext_h": 0.08,
        "hero_ext_v": 0.09,
        "hero_ext_na": 0.09,
        "bow_h_top": (0.020, 0.038),
        "bow_h_bot": (-0.012, 0.015),
        "bow_v": 0.024,
        "qiansi_bow": (0.06, 0.13),
        "max_qiansi_chain": 2,
        "allow_box_qiansi": False,
        "char_rot_clamp": 2.2,
        "char_rot_step": 1.2,
        "wave_amp": 0.024,
        "drift_clamp": 0.30,
        "latin_slant_deg": 0.6,
        "latin_cap_ratio": 0.55,
        "humanize": 1.0,
    },
    "xingshu": {
        "ligature_rate": 0.62,
        "kant_range": (7.0, 10.0),
        "kant_clamp": 11.5,
        "slant_range": (0.030, 0.062),
        "tighten_core": 0.11,
        "waist_box": 0.12,
        "aspect_x": 0.93,
        "aspect_y": 1.05,
        "stroke_rot_deg": 1.15,
        "box_rot_deg": 0.45,
        "stroke_scale_jit": 0.018,
        "warp_amp": 0.017,
        "hero_ext_h": 0.095,
        "hero_ext_v": 0.105,
        "hero_ext_na": 0.105,
        "bow_h_top": (0.025, 0.045),
        "bow_h_bot": (-0.014, 0.016),
        "bow_v": 0.030,
        "qiansi_bow": (0.07, 0.14),
        "max_qiansi_chain": 2,
        "allow_box_qiansi": False,
        "char_rot_clamp": 2.6,
        "char_rot_step": 1.35,
        "wave_amp": 0.028,
        "drift_clamp": 0.32,
        "latin_slant_deg": 1.6,
        "latin_cap_ratio": 0.55,
        "humanize": 1.12,
    },
    "neat": {
        "ligature_rate": 0.0,
        "kant_range": (2.6, 4.4),
        "kant_clamp": 6.0,
        "slant_range": (0.0, 0.018),
        "tighten_core": 0.06,
        "waist_box": 0.055,
        "aspect_x": 0.98,
        "aspect_y": 1.01,
        "stroke_rot_deg": 0.40,
        "box_rot_deg": 0.18,
        "stroke_scale_jit": 0.008,
        "warp_amp": 0.006,
        "hero_ext_h": 0.045,
        "hero_ext_v": 0.05,
        "hero_ext_na": 0.055,
        "bow_h_top": (0.010, 0.022),
        "bow_h_bot": (-0.006, 0.008),
        "bow_v": 0.012,
        "qiansi_bow": (0.05, 0.09),
        "max_qiansi_chain": 0,
        "allow_box_qiansi": False,
        "char_rot_clamp": 1.1,
        "char_rot_step": 0.6,
        "wave_amp": 0.012,
        "drift_clamp": 0.15,
        "latin_slant_deg": 0.0,
        "latin_cap_ratio": 0.55,
        "humanize": 0.55,
    },
    # 复刻用户真实硬笔中文手写 DNA（基于 床前明月光 实拍量化：陡峭扛肩、瘦长左倾、左小高右大低、舒展撇与挺拔竖弯钩、零蜘蛛网游丝）
    "user_cn": {
        "user_cn_dna": True,
        "ligature_rate": 0.0,
        "kant_range": (8.5, 12.6),
        "kant_clamp": 15.0,
        "kant_ar1": 0.42,
        "slant_range": (0.048, 0.105),
        "tighten_core": 0.105,
        "waist_box": 0.115,
        "aspect_x": 0.88,
        "aspect_y": 1.07,
        "stroke_rot_deg": 1.15,
        "box_rot_deg": 0.48,
        "stroke_scale_jit": 0.016,
        "warp_amp": 0.014,
        "hero_ext_h": 0.075,
        "hero_ext_v": 0.11,
        "hero_ext_na": 0.10,
        "pie_ext": 0.125,
        "lr_left_sx": 0.87,
        "lr_left_sy": 0.90,
        "lr_left_dy": 0.068,
        "lr_right_sx": 1.04,
        "lr_right_sy": 1.04,
        "lr_right_dy": -0.020,
        "inner_bar_trim": (0.84, 0.93),
        "inner_bar_tilt_deg": (2.0, 5.2),
        "bow_h_top": (0.024, 0.046),
        "bow_h_bot": (-0.008, 0.018),
        "bow_v": 0.028,
        "qiansi_bow": (0.05, 0.10),
        "max_qiansi_chain": 0,
        "allow_box_qiansi": False,
        "char_rot_clamp": 2.6,
        "char_rot_step": 1.35,
        "wave_amp": 0.030,
        "drift_clamp": 0.34,
        "latin_slant_deg": 0.8,
        "latin_cap_ratio": 0.56,
        "humanize": 1.06,
    },
}

_SLIM_CHARS = set("一十口日目丨卜厂刂八力刀几又了")
_WIDE_RIGHT_SWEEP_CHARS = set("之这近远道进过还边连运送追迷逃造遇选遗走是足起趁处天大人木来果火文交支更史丈尺")


# ==============================================================================
# 基础几何与折角保护工具
# ==============================================================================
def _poly_len(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))


def _cum_len(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return np.zeros(len(pts), dtype=float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])


def _dedup_close_pts(pts: np.ndarray, min_dist: float = 0.04) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    if len(arr) <= 2:
        return arr
    keep = [arr[0]]
    for k in range(1, len(arr) - 1):
        if float(np.hypot(arr[k, 0] - keep[-1][0], arr[k, 1] - keep[-1][1])) >= min_dist:
            keep.append(arr[k])
    if float(np.hypot(arr[-1, 0] - keep[-1][0], arr[-1, 1] - keep[-1][1])) >= 1e-4 or len(keep) == 1:
        keep.append(arr[-1])
    else:
        keep[-1] = arr[-1]
    return np.asarray(keep, dtype=float)


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 5) -> np.ndarray:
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
            out.append(0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            ))
    return np.asarray(out, dtype=float)


def _catmull_rom_tension(pts: np.ndarray, samples_per_seg: int = 4, tau: float = 0.24) -> np.ndarray:
    """低张力 Catmull-Rom 样条（tau=0.5 为圆滑标准样条；tau=0.16..0.28 保留手写快笔平颊与尖折！）。"""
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
        m1 = tau * (p2 - p0)
        m2 = tau * (p3 - p1)
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(p) - 3))
        for t in ts:
            t2, t3 = t * t, t * t * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            out.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    return np.asarray(out, dtype=float)


def _deround_loop_stroke(
    pts: np.ndarray,
    scale_w: float,
    scale_h: float,
    rng: random.Random,
    is_closed_loop: bool = False,
    strength: float = 1.0,
) -> np.ndarray:
    """
    v14 黄金平衡自然圆算子（Goldilocks Circles）：
    介于「机械 CAD 正圆」与「过歪土豆扁豆」之间的端正随性手写感！
      (a) 克制直立微倾 (±2.5°~6.5°) + 轻度非对称蛋形 (±0.085 / ±0.060)
      (b) 极柔和侧颊放松 (flat_k=0.10..0.22, sin^1.35) → 温和去圆规，零凹瘪/零折肘
      (c) 细微宽幅曲率呼吸 (sigma≈0.16n, amp=0.016..0.036) → 流畅自然无尖刺
      (d) 利落收口（闭合环：微细 1.5%~3.5% 缝隙 / 轻略出头 / 极小错位）
    """
    q = np.asarray(pts, dtype=float).copy()
    n = len(q)
    if n < 5:
        return q

    cx = float(q[:, 0].mean())
    cy = float(q[:, 1].mean())

    # (a) 克制直立微倾 + 轻度非对称蛋形
    egg_ang = math.radians(rng.uniform(2.5, 6.5) * rng.choice([-1.0, 1.0]) * strength)
    ce, se = math.cos(egg_ang), math.sin(egg_ang)
    Re = np.array([[ce, -se], [se, ce]])
    d = (q - np.array([cx, cy])) @ Re.T
    h_span = max(float(d[:, 1].max() - d[:, 1].min()), 1e-4)
    w_span = max(float(d[:, 0].max() - d[:, 0].min()), 1e-4)
    y_norm = np.clip((d[:, 1] - float(d[:, 1].mean())) / (0.5 * h_span), -1.0, 1.0)
    x_norm = np.clip((d[:, 0] - float(d[:, 0].mean())) / (0.5 * w_span), -1.0, 1.0)
    asym_x = rng.uniform(-0.085, 0.085) * strength
    asym_y = rng.uniform(-0.060, 0.060) * strength
    d[:, 0] *= (1.0 + asym_x * y_norm)
    d[:, 1] *= (1.0 + asym_y * x_norm)
    q = d @ Re + np.array([cx, cy])

    # (b) 极柔和侧颊放松（消除圆规对称感，但绝不出凹坑/折角！）
    span = max(4, int(round(n * rng.uniform(0.24, 0.34))))
    i0 = rng.randint(0, max(0, n - span - 1))
    i1 = min(n - 1, i0 + span)
    if i1 - i0 >= 3:
        p0, p1 = q[i0].copy(), q[i1].copy()
        flat_k = rng.uniform(0.10, 0.22) * min(1.0, strength)
        for k in range(i0 + 1, i1):
            t_k = (k - i0) / float(i1 - i0)
            chord_pt = (1.0 - t_k) * p0 + t_k * p1
            env = math.sin(math.pi * t_k) ** 1.35
            q[k] = q[k] + (chord_pt - q[k]) * (flat_k * env)

    # (c) 细微宽幅曲率呼吸（约为 v13.1 幅度的 ~0.30×，丝滑连续无尖刺）
    pinch_idx = rng.randint(max(1, int(n * 0.15)), min(n - 2, int(n * 0.85)))
    ctr = np.array([float(q[:, 0].mean()), float(q[:, 1].mean())])
    v_ref = q[pinch_idx] - ctr
    rn = float(np.hypot(v_ref[0], v_ref[1]))
    if rn > 1e-4:
        u_ref = v_ref / rn
        pinch_amp = min(scale_w, scale_h) * rng.uniform(0.016, 0.036) * strength
        sigma = max(2.2, n * 0.16)
        for k in range(n):
            if is_closed_loop:
                dk = min(abs(k - pinch_idx), max(1, n - 1 - abs(k - pinch_idx)))
            else:
                dk = abs(k - pinch_idx)
            w_g = math.exp(-0.5 * (dk / sigma) ** 2)
            if is_closed_loop:
                q[k] += u_ref * (pinch_amp * w_g)
            else:
                t_end_fade = math.sin(math.pi * (k / max(1, n - 1))) ** 0.65
                q[k] += u_ref * (pinch_amp * w_g * t_end_fade)

    # (d) 利落闭合环收口（极小缝隙 / 轻略出头 / 细微错位，拒绝明显台阶）
    if is_closed_loop:
        mode = rng.choice(["gap", "overshoot", "offset"])
        w_s = max(float(q[:, 0].max() - q[:, 0].min()), 1e-4)
        h_s = max(float(q[:, 1].max() - q[:, 1].min()), 1e-4)
        max_gap = 0.075 * max(w_s, h_s)
        if mode == "gap" and n >= 12:
            cut = max(1, int(round(n * rng.uniform(0.015, 0.035))))
            while cut > 1 and float(np.hypot(q[-1 - cut, 0] - q[0, 0], q[-1 - cut, 1] - q[0, 1])) > max_gap:
                cut -= 1
            if float(np.hypot(q[-1 - cut, 0] - q[0, 0], q[-1 - cut, 1] - q[0, 1])) <= max_gap:
                q = q[:-cut]
        elif mode == "overshoot" and n >= 4:
            t_end = q[-1] - q[-2]
            tn = float(np.hypot(t_end[0], t_end[1]))
            if tn > 1e-4:
                ext = min(scale_w, scale_h) * rng.uniform(0.025, 0.055) * strength
                q = np.vstack([q, (q[-1] + (t_end / tn) * ext)[None, :]])
        else:
            q[-1, 0] += rng.uniform(-0.022, 0.022) * scale_w * strength
            q[-1, 1] += rng.uniform(-0.022, 0.022) * scale_h * strength

    return q


def _turning_angles(pts: np.ndarray, min_seg_len: float = 0.08, end_margin: float = 0.0) -> Tuple[List[int], float]:
    """返回超过 0° 的内角点索引（过滤两端短毛刺）以及每个内点的转角列表与最大转角。"""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 3:
        return [], 0.0
    s = _cum_len(arr)
    tot = float(s[-1])
    idxs: List[int] = []
    max_ang = 0.0
    for k in range(1, len(arr) - 1):
        if end_margin > 0.0 and (s[k] < end_margin or (tot - s[k]) < end_margin):
            continue
        # 向前/向后找最近距离 >= min_seg_len 的锚点，避免 MMH 双近点稀释折角
        j0 = k - 1
        while j0 > 0 and (s[k] - s[j0]) < min_seg_len:
            j0 -= 1
        j1 = k + 1
        while j1 < len(arr) - 1 and (s[j1] - s[k]) < min_seg_len:
            j1 += 1
        v1 = arr[k] - arr[j0]
        v2 = arr[j1] - arr[k]
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        cos_a = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))))
        ang = math.degrees(math.acos(cos_a))
        if ang > max_ang:
            max_ang = ang
        idxs.append(k)
    return idxs, max_ang


def _find_corner_indices(
    pts: np.ndarray,
    angle_thresh_deg: float = 30.0,
    min_seg_len: float = 0.10,
    end_margin: float = 0.0,
) -> List[int]:
    """检测折角点（> angle_thresh_deg），并做局部非极大抑制（同一转折只取尖峰顶点）。"""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 3:
        return []
    s = _cum_len(arr)
    tot = float(s[-1])
    raw: List[Tuple[int, float]] = []
    for k in range(1, len(arr) - 1):
        if end_margin > 0.0 and (s[k] < end_margin or (tot - s[k]) < end_margin):
            continue
        j0 = k - 1
        while j0 > 0 and (s[k] - s[j0]) < min_seg_len:
            j0 -= 1
        j1 = k + 1
        while j1 < len(arr) - 1 and (s[j1] - s[k]) < min_seg_len:
            j1 += 1
        v1 = arr[k] - arr[j0]
        v2 = arr[j1] - arr[k]
        l1, l2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        cos_a = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))))
        ang = math.degrees(math.acos(cos_a))
        if ang >= angle_thresh_deg:
            raw.append((k, ang))
    if not raw:
        return []
    # 合并相邻（弧长距离 < min_seg_len * 1.4）的拐点簇，仅保留最大转角顶点
    merged: List[int] = []
    cluster: List[Tuple[int, float]] = [raw[0]]
    for item in raw[1:]:
        if s[item[0]] - s[cluster[-1][0]] < max(0.18, min_seg_len * 1.4):
            cluster.append(item)
        else:
            merged.append(max(cluster, key=lambda x: x[1])[0])
            cluster = [item]
    merged.append(max(cluster, key=lambda x: x[1])[0])
    return merged


def _chaikin_once(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    if len(arr) <= 2:
        return arr
    out = [arr[0]]
    for i in range(len(arr) - 1):
        out.append(0.75 * arr[i] + 0.25 * arr[i + 1])
        out.append(0.25 * arr[i] + 0.75 * arr[i + 1])
    out.append(arr[-1])
    return np.asarray(out, dtype=float)


def _smooth_preserve_corners(
    pts: np.ndarray,
    angle_thresh_deg: float = 30.0,
    min_seg_len: float = 0.12,
    iters: int = 1,
) -> np.ndarray:
    """在 >= angle_thresh_deg 折角处断开，仅对平滑子段做 iters 轮 Chaikin，再精确回接折角顶点！"""
    arr = _dedup_close_pts(pts, min_dist=0.05)
    if len(arr) < 3:
        return arr
    corners = _find_corner_indices(arr, angle_thresh_deg=angle_thresh_deg, min_seg_len=min_seg_len, end_margin=0.0)
    breaks = [0] + corners + [len(arr) - 1]
    out: List[np.ndarray] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        sub = arr[a : b + 1]
        if len(sub) >= 3:
            for _ in range(max(1, iters)):
                if len(sub) < 3:
                    break
                sub = _chaikin_once(sub)
        if not out:
            out.append(sub)
        else:
            out.append(sub[1:])
    return np.vstack(out)


def _resample_preserve_corners(
    pts: np.ndarray,
    step: float = 0.65,
    angle_thresh_deg: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """按均匀步长重采样同时严格保留折角顶点，并返回 (pts, s_norm, corner_s_list_mm)。"""
    arr = _dedup_close_pts(pts, min_dist=0.03)
    if len(arr) < 2:
        return arr, np.zeros(len(arr), dtype=float), []
    s = _cum_len(arr)
    total = float(s[-1])
    if total < 1e-4:
        return arr[:1], np.zeros(1, dtype=float), []

    c_idxs = _find_corner_indices(arr, angle_thresh_deg=angle_thresh_deg, min_seg_len=0.14, end_margin=0.12)
    corner_s = [float(s[k]) for k in c_idxs]
    keep_s = [0.0] + corner_s + [total]

    samples = [0.0]
    for a, b in zip(keep_s[:-1], keep_s[1:]):
        span = b - a
        if span < 1e-4:
            continue
        n_seg = max(1, int(math.ceil(span / max(0.32, step))))
        for k in range(1, n_seg + 1):
            samples.append(a + span * (k / n_seg))
    s_arr = np.asarray(samples, dtype=float)
    out = np.column_stack([np.interp(s_arr, s, arr[:, 0]), np.interp(s_arr, s, arr[:, 1])])
    return out, s_arr / total, corner_s


def _resample_simple(pts: np.ndarray, step: float = 0.30) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr
    s = _cum_len(arr)
    total = float(s[-1])
    if total < 1e-4:
        return arr[:1]
    n = max(2, int(round(total / max(0.18, step))) + 1)
    sn = np.linspace(0.0, total, n)
    return np.column_stack([np.interp(sn, s, arr[:, 0]), np.interp(sn, s, arr[:, 1])])


def _ang_deg(v: np.ndarray) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0]))) if float(np.hypot(v[0], v[1])) > 1e-5 else 0.0


def _segs_intersect(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    t_margin: float = 0.06,
    end_ignore_r: float = 0.0,
) -> bool:
    """判断线段 AB 与 CD 是否在内段相交（排除距 A/B 端点 < end_ignore_r 的贴合连接）。"""
    r = b - a
    s = d - c
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-9:
        return False
    ca = c - a
    t = float(ca[0] * s[1] - ca[1] * s[0]) / denom
    u = float(ca[0] * r[1] - ca[1] * r[0]) / denom
    if not (t_margin <= t <= 1.0 - t_margin and t_margin <= u <= 1.0 - t_margin):
        return False
    if end_ignore_r > 0.0:
        ip = a + t * r
        if float(np.hypot(ip[0] - a[0], ip[1] - a[1])) < end_ignore_r:
            return False
        if float(np.hypot(ip[0] - b[0], ip[1] - b[1])) < end_ignore_r:
            return False
    return True


def _poly_crosses_others(
    query_pts: np.ndarray,
    all_strokes: Sequence[np.ndarray],
    exclude_indices: Tuple[int, int],
    end_ignore_r: float,
    margin: float = 0.06,
) -> bool:
    """检测游丝弦/贝塞尔弧是否穿过字符中任意第三方笔画。"""
    q_min_x, q_max_x = float(query_pts[:, 0].min()), float(query_pts[:, 0].max())
    q_min_y, q_max_y = float(query_pts[:, 1].min()), float(query_pts[:, 1].max())
    p_a, p_b = query_pts[0], query_pts[-1]
    ex0, ex1 = exclude_indices

    for oi, op in enumerate(all_strokes):
        if oi == ex0 or oi == ex1 or len(op) < 2:
            continue
        o_min_x, o_max_x = float(op[:, 0].min()), float(op[:, 0].max())
        if o_max_x < q_min_x - 0.02 or o_min_x > q_max_x + 0.02:
            continue
        o_min_y, o_max_y = float(op[:, 1].min()), float(op[:, 1].max())
        if o_max_y < q_min_y - 0.02 or o_min_y > q_max_y + 0.02:
            continue
        # 1) 直线弦交叉检测
        for j in range(len(op) - 1):
            if _segs_intersect(p_a, p_b, op[j], op[j + 1], t_margin=margin, end_ignore_r=end_ignore_r):
                return True
        # 2) 贝塞尔弧逐段交叉检测
        if len(query_pts) > 2:
            for i in range(len(query_pts) - 1):
                for j in range(len(op) - 1):
                    if _segs_intersect(query_pts[i], query_pts[i + 1], op[j], op[j + 1], t_margin=margin, end_ignore_r=end_ignore_r):
                        return True
    return False


# ==============================================================================
# 汉字结构分析（围框检测、左右偏旁、垂露/悬针、复合笔画精确分类）
# ==============================================================================
def _detect_box_regions(strokes: Sequence[np.ndarray], h_eff: float) -> List[Tuple[float, float, float, float, set]]:
    """
    识别字符中封闭/半封闭方框（口/日/目/田/里/间/春下日/睿下目/海右毋 等）：
    返回 [(xmin, xmax, ymin, ymax, member_stroke_indices), ...]。
    """
    n = len(strokes)
    verts: List[Tuple[int, float, float, float]] = []  # (idx, x_mid, ymin, ymax)
    for i, p in enumerate(strokes):
        if len(p) < 2:
            continue
        ymin, ymax = float(p[:, 1].min()), float(p[:, 1].max())
        dy = ymax - ymin
        dx = float(p[:, 0].max() - p[:, 0].min())
        if dy >= 0.24 * h_eff and dy <= 0.85 * h_eff:
            # 普通竖画，或横折的右侧竖段
            if dx <= 0.22 * h_eff:
                verts.append((i, float(p[:, 0].mean()), ymin, ymax))
            else:
                # 检查是否含向下竖段（如 横折 / 横折钩）
                v_pts = p[p[:, 0] >= (float(p[:, 0].max()) - 0.16 * h_eff)]
                if len(v_pts) >= 2 and (float(v_pts[:, 1].max() - v_pts[:, 1].min()) >= 0.24 * h_eff):
                    verts.append((i, float(v_pts[:, 0].mean()), float(v_pts[:, 1].min()), float(v_pts[:, 1].max())))

    boxes: List[Tuple[float, float, float, float, set]] = []
    for a in range(len(verts)):
        ia, xa, ya0, ya1 = verts[a]
        for b in range(a + 1, len(verts)):
            ib, xb, yb0, yb1 = verts[b]
            if ia == ib:
                continue
            xl, xr = (xa, xb) if xa < xb else (xb, xa)
            span_x = xr - xl
            if not (0.14 * h_eff <= span_x <= 0.72 * h_eff):
                continue
            ov_lo = max(ya0, yb0)
            ov_hi = min(ya1, yb1)
            ov = ov_hi - ov_lo
            h_min = min(ya1 - ya0, yb1 - yb0)
            if h_min < 1e-4 or ov / h_min < 0.58:
                continue
            ymin_b, ymax_b = min(ya0, yb0), max(ya1, yb1)
            # 确认顶边有连接（横或横折），防止误把无关双竖（如 川/井/并/你）当方框
            has_top = False
            members = {ia, ib}
            for k, pk in enumerate(strokes):
                if len(pk) < 2:
                    continue
                kx0, kx1 = float(pk[:, 0].min()), float(pk[:, 0].max())
                ky0, ky1 = float(pk[:, 1].min()), float(pk[:, 1].max())
                cy_k = 0.5 * (ky0 + ky1)
                if kx0 <= xl + 0.14 * h_eff and kx1 >= xr - 0.14 * h_eff:
                    if ymax_b - 0.16 * h_eff <= ky1 <= ymax_b + 0.12 * h_eff:
                        has_top = True
                        members.add(k)
                    elif ymin_b - 0.10 * h_eff <= ky0 <= ymin_b + 0.14 * h_eff:
                        members.add(k)
                # 内部小横（日/目/里/田）
                elif (k not in members) and (xl - 0.06 * h_eff <= kx0) and (kx1 <= xr + 0.06 * h_eff):
                    if ymin_b + 0.05 * h_eff <= cy_k <= ymax_b - 0.05 * h_eff:
                        members.add(k)
            if has_top:
                boxes.append((xl, xr, ymin_b, ymax_b, members))
    return boxes


def _detect_lr_split(strokes: Sequence[np.ndarray], h_eff: float) -> Optional[Tuple[float, List[int], List[int]]]:
    """
    几何识别左右结构偏旁（如 海/清/涯/慢/你/如/知/邻/比/欢）：
    寻找最干净的垂直分界线 split_x，要求左部 >=1 笔、右部 >=2 笔，
    且除极端延伸外无横贯中线的大横画。
    """
    if len(strokes) < 3:
        return None
    all_p = np.vstack(strokes)
    x_min, x_max = float(all_p[:, 0].min()), float(all_p[:, 0].max())
    w_tot = x_max - x_min
    if w_tot < 0.42 * h_eff:
        return None

    # 若存在横贯全字超过 68% 的大横/大盖（如 春/天/存/若/崔/睿），排除为上下/独体结构
    for p in strokes:
        px_span = float(p[:, 0].max() - p[:, 0].min())
        py_span = float(p[:, 1].max() - p[:, 1].min())
        if px_span > w_tot * 0.70 and py_span < 0.25 * h_eff:
            return None

    # 候选分割位置：搜索中部 [x_min + 0.20*w, x_min + 0.62*w] 穿过最少笔画的 X
    best = None
    for frac in np.linspace(0.22, 0.60, 17):
        sx = x_min + w_tot * float(frac)
        left, right, cross = [], [], 0
        for i, p in enumerate(strokes):
            px0, px1 = float(p[:, 0].min()), float(p[:, 0].max())
            xc = 0.5 * (px0 + px1)
            if px0 < sx - 0.03 * h_eff and px1 > sx + 0.03 * h_eff:
                cross += 1
            elif xc <= sx:
                left.append(i)
            else:
                right.append(i)
        if cross > 0 or len(left) < 1 or len(right) < 2:
            continue
        l_max = max(float(strokes[i][:, 0].max()) for i in left)
        r_min = min(float(strokes[i][:, 0].min()) for i in right)
        gap = r_min - l_max
        # 左右部都须有明显高度或属于经典窄偏旁（氵/亻/讠/忄/口/女/矢）
        if gap < -0.06 * h_eff:
            continue
        # 优先选择 gap 明显且接近 0.34~0.50 位置的分界
        score = gap * 2.0 - abs(float(frac) - 0.38) * 0.25 * h_eff
        if best is None or score > best[0]:
            best = (score, 0.5 * (l_max + r_min), left, right)
    if best is None:
        return None
    return (best[1], best[2], best[3])


def _is_box_edge_vertical(si: int, strokes: Sequence[np.ndarray], boxes: Sequence[Tuple[float, float, float, float, set]], h_eff: float) -> bool:
    for xl, xr, yb, yt, members in boxes:
        p = strokes[si]
        dy = float(p[:, 1].max() - p[:, 1].min())
        dx = float(p[:, 0].max() - p[:, 0].min())
        if dy < 0.22 * h_eff or dx > 0.22 * h_eff:
            continue
        xm = float(p[:, 0].mean())
        ym = float(p[:, 1].mean())
        # 围框左右边竖，或完全位于封闭方框内部的竖画（如 田/由/申 中竖），均应写实黑垂露竖而非悬针
        if si in members and (abs(xm - xl) <= 0.14 * h_eff or abs(xm - xr) <= 0.14 * h_eff):
            return True
        if (xl - 0.04 * h_eff <= xm <= xr + 0.04 * h_eff) and (yb - 0.04 * h_eff <= ym <= yt + 0.04 * h_eff):
            return True
    return False


def _is_inside_box(
    p1: np.ndarray,
    p2: np.ndarray,
    boxes: Sequence[Tuple[float, float, float, float, set]],
    h_eff: float,
) -> bool:
    e, s = p1[-1], p2[0]
    mid = 0.5 * (e + s)
    for xl, xr, yb, yt, _ in boxes:
        pad = 0.08 * h_eff
        e_in = (xl - pad <= e[0] <= xr + pad) and (yb - pad <= e[1] <= yt + pad)
        s_in = (xl - pad <= s[0] <= xr + pad) and (yb - pad <= s[1] <= yt + pad)
        m_in = (xl - pad <= mid[0] <= xr + pad) and (yb - pad <= mid[1] <= yt + pad)
        if e_in and s_in and m_in:
            return True
    return False


def _classify_stroke_with_meta(
    si: int,
    pts: np.ndarray,
    all_strokes: Sequence[np.ndarray],
    boxes: Sequence[Tuple[float, float, float, float, set]],
    xuanzhen_idx: int,
    h_eff: float,
    hero_horiz_idx: int = -1,
) -> Tuple[str, dict]:
    """
    v10 轻重提按精确分类，返回 (stype, extra_meta)：
      - stype ∈ {'qiansi', 'light', 'med', 'heavy', 'fold', 'hook', 'taper', 'swell'}
      - 'fold' (横折/横折钩): 横段 light → 折角前重顿 → 竖段 heavy（可选 hook_u 锐勾出锋）
      - 'light': 非主/内部短横（轻盈疾走），与 'heavy'（点/主竖/右框壁/长主横）及 'swell' 形成鲜明粗细反差！
      - 左轻右重：围框左边竖 → 'med'，右边竖/主柱竖 → 'heavy'；围框底横 → 'med'
    """
    if len(pts) < 2:
        return "heavy", {}
    tot = _poly_len(pts)
    if tot < h_eff * 0.22:
        # 区分「短横/框内细横」(-12°..28°) → 轻盈 'light'（底封横 'med'），与「点画」(-180..-12° / >28°) → 'heavy' 重顿！
        a_short = _ang_deg(pts[-1] - pts[0])
        if -12.0 <= a_short <= 28.0:
            ym = float(pts[:, 1].mean())
            for xl, xr, yb, yt, members in boxes:
                if si in members and abs(ym - yb) <= 0.12 * h_eff:
                    return "med", {}
            return "light", {}
        return "heavy", {}  # 点画重顿

    s_cum = _cum_len(pts)
    start_serif_margin = max(0.04 * h_eff, 0.18 * tot)
    end_margin = 0.04 * h_eff
    c_idxs = _find_corner_indices(pts, angle_thresh_deg=35.0, min_seg_len=max(0.10, 0.04 * h_eff), end_margin=end_margin)
    body_corners = [c for c in c_idxs if float(s_cum[c]) >= start_serif_margin]

    body_start_idx = 0
    if c_idxs and float(s_cum[c_idxs[0]]) < start_serif_margin:
        body_start_idx = c_idxs[0]
    p_body = pts[body_start_idx:]
    v = p_body[-1] - p_body[0]
    tot_body = _poly_len(p_body)
    chord_body = float(np.hypot(v[0], v[1]))
    ratio = tot_body / max(chord_body, 1e-4)
    ang = _ang_deg(v)

    k0 = max(body_start_idx, int(len(pts) * 0.70))
    ang_end = _ang_deg(pts[-1] - pts[k0])

    max_turn_body = 40.0 if body_corners else 0.0
    is_compound = (ratio > 1.20) or (max_turn_body > 35.0)

    # 1. 复合笔画（横折 / 横折钩 → 'fold'；竖钩 / 竖弯钩 / 竖提 / 斜钩 → 'hook'）
    if is_compound:
        hook_u: Optional[float] = None
        if body_corners:
            last_c = body_corners[-1]
            tail = pts[last_c:]
            tail_len = _poly_len(tail)
            tail_ang = _ang_deg(tail[-1] - tail[0])
            if tail_len <= 0.26 * h_eff and (15.0 <= tail_ang <= 175.0):
                hook_u = max(0.78, min(0.94, 1.0 - tail_len / max(tot, 1e-4)))

            # 检查首段是否为横画且第一主折角转向下方（典型 横折 / 横折钩 / 明·月·口·日·目·田·思·故）
            fc = body_corners[0]
            first_seg = pts[body_start_idx : fc + 1]
            next_end = body_corners[1] if len(body_corners) >= 2 else len(pts) - 1
            down_seg = pts[fc : next_end + 1]
            a_first = _ang_deg(first_seg[-1] - first_seg[0])
            a_down = _ang_deg(down_seg[-1] - down_seg[0])
            first_len = _poly_len(first_seg)
            down_len = _poly_len(down_seg)
            if (-20.0 <= a_first <= 28.0) and (-125.0 <= a_down <= -50.0) and first_len >= 0.09 * h_eff and down_len >= 0.18 * h_eff:
                corner_u = max(0.16, min(0.72, float(s_cum[fc]) / max(tot, 1e-4)))
                extra: dict = {"corner_u": corner_u}
                if hook_u is not None and hook_u > corner_u + 0.10:
                    extra["hook_u"] = hook_u
                return "fold", extra

        if hook_u is not None:
            return "hook", {"hook_u": hook_u}
        # 其他如横撇 / 撇折：适度轻盈带折感
        return ("med" if (-20.0 <= _ang_deg(pts[min(len(pts)-1, body_start_idx+2)] - pts[body_start_idx]) <= 28.0) else "heavy"), {}

    # 2. 纯捺：轻入 → 重腹 → 轻出
    if (-62.0 <= ang <= -14.0) and tot_body >= h_eff * 0.34 and (ang_end >= ang - 22.0) and (ang_end <= 14.0):
        return "swell", {}

    # 3. 纯撇：重根 → 轻中 → 尖锋（排除围框内/边竖画如 田/由/申 中竖末端微弯！）
    is_box_v = _is_box_edge_vertical(si, all_strokes, boxes, h_eff)
    if (not is_box_v) and (-168.0 <= ang_end <= -104.0) and tot_body >= h_eff * 0.26:
        return "taper", {}

    # 4. 纯提：重根 → 轻快挑出
    if (18.0 <= ang_end <= 72.0) and tot_body >= h_eff * 0.22:
        return "taper", {}

    # 5. 独立悬针长竖（绝非围框边竖！）
    if (-104.0 <= ang <= -76.0) and tot_body >= h_eff * 0.56 and si == xuanzhen_idx and (not is_box_v):
        return "taper", {}

    # 6. 竖画：左轻右重 / 内轻外重！
    if -115.0 <= ang <= -65.0:
        xm = float(pts[:, 0].mean())
        for xl, xr, yb, yt, members in boxes:
            if si in members:
                if abs(xm - xl) <= 0.14 * h_eff and abs(xm - xr) > 0.14 * h_eff:
                    return "med", {}  # 围框左竖略轻，衬托右竖/主竖厚重！
                if abs(xm - xr) > 0.14 * h_eff and tot_body < 0.34 * h_eff:
                    return "med", {}  # 内部短竖略轻
        if tot_body < 0.28 * h_eff:
            return "med", {}
        return "heavy", {}

    # 7. 横画：横轻竖重！仅主长横 heavy、围框底横 med，其余非主/内部横画一律轻盈 light！
    if -18.0 <= ang <= 26.0:
        if si == hero_horiz_idx and tot_body >= h_eff * 0.56:
            return "heavy", {}
        ym = float(pts[:, 1].mean())
        for xl, xr, yb, yt, members in boxes:
            if si in members and abs(ym - yb) <= 0.12 * h_eff and tot_body >= 0.22 * h_eff:
                return "med", {}  # 封底横稳重托底，不压过竖画
        if tot_body >= h_eff * 0.62:
            return "med", {}
        return "light", {}

    # 8. 长点 / 心点 / 反捺（如 思/头 末点，0.22..0.34*h 向下顿点）：重顿实黑！
    if tot_body < h_eff * 0.34 and (-145.0 <= ang <= -18.0):
        return "heavy", {}

    return ("light" if tot_body < h_eff * 0.36 else "med"), {}


def _classify_stroke_v8(
    si: int,
    pts: np.ndarray,
    all_strokes: Sequence[np.ndarray],
    boxes: Sequence[Tuple[float, float, float, float, set]],
    xuanzhen_idx: int,
    h_eff: float,
) -> str:
    return _classify_stroke_with_meta(si, pts, all_strokes, boxes, xuanzhen_idx, h_eff)[0]


# ==============================================================================
# 几何感知 3D 游丝连笔（零交叉蜘蛛网！）
# ==============================================================================
def _make_qiansi_arc_v8(
    p_end: np.ndarray,
    p_start: np.ndarray,
    prev_pts: np.ndarray,
    h_eff: float,
    rng: random.Random,
    bow_range: Tuple[float, float] = (0.06, 0.13),
) -> np.ndarray:
    """生成克制自然的二次贝塞尔游丝弧（弧弓 ≤ 14% 弦长，控制点严格钳制在包围盒内）。"""
    chord = p_start - p_end
    L = float(np.hypot(chord[0], chord[1]))
    if L < 1e-4:
        return np.vstack([p_end, p_start])
    t_prev = prev_pts[-1] - prev_pts[max(0, len(prev_pts) - 3)]
    tn = float(np.hypot(t_prev[0], t_prev[1]))
    u_prev = (t_prev / tn) if tn > 1e-4 else (chord / L)
    perp = np.array([-chord[1] / L, chord[0] / L])
    bow = L * rng.uniform(bow_range[0], bow_range[1]) * (1.0 if float(np.dot(u_prev, perp)) >= 0.0 else -1.0)
    ctrl = 0.5 * (p_end + p_start) + perp * bow
    pad = 0.08 * h_eff
    ctrl[0] = max(min(float(p_end[0]), float(p_start[0])) - pad, min(max(float(p_end[0]), float(p_start[0])) + pad, float(ctrl[0])))
    ctrl[1] = max(min(float(p_end[1]), float(p_start[1])) - pad, min(max(float(p_end[1]), float(p_start[1])) + pad, float(ctrl[1])))
    ts = np.linspace(0.0, 1.0, 5)[:, None]
    return ((1.0 - ts) ** 2) * p_end + 2.0 * (1.0 - ts) * ts * ctrl + (ts ** 2) * p_start


def _try_build_qiansi(
    prev_idx: int,
    next_idx: int,
    prev_stype: str,
    all_strokes: Sequence[np.ndarray],
    boxes: Sequence[Tuple[float, float, float, float, set]],
    lr_split: Optional[Tuple[float, List[int], List[int]]],
    h_eff: float,
    rng: random.Random,
    lig_rate: float,
    preset: dict,
    chain_len: int,
    char_ligs: int,
    char_lig_cap: int,
    xuanzhen_idx: int,
    force_skip: bool = False,
) -> Optional[np.ndarray]:
    """严格执行 Allow/Deny 规则，合法才返回 5 点二次贝塞尔游丝弧，否则返回 None。"""
    if force_skip or lig_rate <= 0.0:
        return None
    if chain_len >= int(preset.get("max_qiansi_chain", 2)):
        return None
    if char_ligs >= char_lig_cap:
        return None
    # 硬禁：绝不从 捺 / 独立悬针竖 / 钩笔强拉长丝
    if prev_stype in ("swell", "hook") or prev_idx == xuanzhen_idx:
        return None

    p1, p2 = all_strokes[prev_idx], all_strokes[next_idx]
    if len(p1) < 2 or len(p2) < 2:
        return None
    e, s = p1[-1], p2[0]
    chord = s - e
    gap_mm = float(np.hypot(chord[0], chord[1]))
    g = gap_mm / max(h_eff, 1e-4)

    # 硬禁 1：过短 (<0.03*h) 或过长 (>0.38*h)
    if g < 0.03 or g > 0.38:
        return None

    # 硬禁 7：默认不在小封闭方框（日/目/田/口）内部连游丝
    if (not preset.get("allow_box_qiansi", False)) and _is_inside_box(p1, p2, boxes, h_eff):
        return None

    l1 = _poly_len(p1) / max(h_eff, 1e-4)
    a1 = _ang_deg(p1[-1] - p1[0])
    a2 = _ang_deg(p2[-1] - p2[0])
    t_end = p1[-1] - p1[max(0, len(p1) - 3)]
    tn = float(np.hypot(t_end[0], t_end[1]))
    u_end = (t_end / tn) if tn > 1e-4 else (chord / max(gap_mm, 1e-4))
    u_chord = chord / max(gap_mm, 1e-4)
    cos_rev = float(np.dot(u_end, u_chord))

    # 判断是否跨左右偏旁
    is_cross_lr = False
    if lr_split is not None:
        _, left_idxs, right_idxs = lr_split
        p1_l, p2_r = prev_idx in left_idxs, next_idx in right_idxs
        p1_r, p2_l = prev_idx in right_idxs, next_idx in left_idxs
        if (p1_l and p2_r) or (p1_r and p2_l):
            is_cross_lr = True
    elif (float(p2[:, 0].min()) > float(p1[:, 0].max()) + 0.02 * h_eff) and g > 0.24:
        is_cross_lr = True

    # 三类真实行书允许条件（均须通过第三方零交叉、避方框与偏旁检查！）
    rule_a_stacked_h = (
        (-12.0 <= a1 <= 26.0)
        and (-12.0 <= a2 <= 26.0)
        and (s[0] < e[0])
        and (0.04 * h_eff <= (e[1] - s[1]) <= 0.30 * h_eff)
        and (g <= 0.40)
        and (not is_cross_lr)
    )
    rule_b_dot_carry = (
        (l1 <= 0.28)
        and (g <= 0.32)
        and (s[1] <= e[1] + 0.10 * h_eff)
        and ((not is_cross_lr) or (g <= 0.28 and float(s[0] - e[0]) <= 0.28 * h_eff))
    )
    rule_c_short_turn = (
        (g <= 0.25)
        and (cos_rev > -0.35)
        and (not is_cross_lr)
    )

    if not (rule_a_stacked_h or rule_b_dot_carry or rule_c_short_turn):
        return None

    # 硬禁 4：长横向跳动且跨偏旁
    if is_cross_lr and abs(float(s[0] - e[0])) > 0.34 * h_eff:
        return None
    # 硬禁 6：锐角急回折（非叠横回带）
    if (not rule_a_stacked_h) and cos_rev < -0.52 and g > 0.22:
        return None

    # 概率门控（先筛选概率避免无谓求交）
    if rule_a_stacked_h:
        prob = min(0.84, 1.35 * lig_rate)
    elif rule_b_dot_carry:
        prob = min(0.88, 1.30 * lig_rate)
    else:
        prob = min(0.76, 1.05 * lig_rate)
    if rng.random() >= prob:
        return None

    # 构造弧线并对直线弦 + 弧段执行第三方笔画交叉硬拦截（严苛容差：margin=0.01, end_ignore<=0.12mm！）
    arc = _make_qiansi_arc_v8(e, s, p1, h_eff, rng, bow_range=preset.get("qiansi_bow", (0.06, 0.13)))
    if _poly_crosses_others(arc, all_strokes, (prev_idx, next_idx), end_ignore_r=min(0.12, 0.015 * h_eff), margin=0.01):
        return None
    return arc


# ==============================================================================
# 行楷骨架结构塑形（统一 1024 em-box + 折角保护 + 连续扛肩/收腰/左收右放）
# ==============================================================================
def _morph_hanzi_strokes_v8(
    raw_strokes_mm: List[np.ndarray],
    h_eff: float,
    rng: random.Random,
    preset: dict,
    kant_offset_deg: float = 0.0,
    kant_override_deg: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[Tuple[float, float, float, float, set]], Optional[Tuple[float, List[int], List[int]]], int]:
    """
    返回 (morphed_strokes, boxes, lr_split, xuanzhen_idx)。
    关键原则：所有全局姿态变形（扛肩/倾势/上紧下松/收腰）保持空间连续，
    因此 口/日/目/田/里 的四角 100% 紧闭不裂口！
    """
    if not raw_strokes_mm:
        return [], [], None, -1

    # 1. 折角保护平滑（30° 阈值，折点精确保留）
    smoothed: List[np.ndarray] = []
    for st in raw_strokes_mm:
        if len(st) < 2:
            continue
        smoothed.append(_smooth_preserve_corners(st, angle_thresh_deg=30.0, min_seg_len=max(0.10, 0.03 * h_eff)))
    if not smoothed:
        return [], [], None, -1

    # 2. 在原始坐标系识别围框、左右偏旁、主笔候选
    boxes = _detect_box_regions(smoothed, h_eff)
    lr_split = _detect_lr_split(smoothed, h_eff)
    box_member_set = set()
    for _, _, _, _, mem in boxes:
        box_member_set.update(mem)

    all_p = np.vstack(smoothed)
    cx = 0.5 * (float(all_p[:, 0].min()) + float(all_p[:, 0].max()))
    cy = 0.5 * (float(all_p[:, 1].min()) + float(all_p[:, 1].max()))

    # 选唯一主笔（优先级：纯捺 > 宽长横 > 独立悬针竖）
    hero_idx = -1
    hero_kind = ""
    best_na, best_h, best_v = h_eff * 0.34, h_eff * 0.58, h_eff * 0.56
    na_idx = h_idx = v_idx = -1
    for i, s in enumerate(smoothed):
        tot = _poly_len(s)
        v = s[-1] - s[0]
        chord = float(np.hypot(v[0], v[1]))
        ang = _ang_deg(v)
        k0 = max(0, int(len(s) * 0.70))
        ang_end = _ang_deg(s[-1] - s[k0])
        _, max_turn = _turning_angles(s, min_seg_len=max(0.10, 0.04 * h_eff), end_margin=0.04 * h_eff)
        is_comp = (tot / max(chord, 1e-4) > 1.20) or (max_turn > 35.0)
        if (not is_comp) and (-62.0 <= ang <= -14.0) and tot > best_na and (ang_end >= ang - 22.0) and (ang_end <= 14.0):
            best_na, na_idx = tot, i
        if (-18.0 <= ang <= 26.0) and tot > best_h:
            best_h, h_idx = tot, i
        if (not is_comp) and (-104.0 <= ang <= -76.0) and tot > best_v and (not _is_box_edge_vertical(i, smoothed, boxes, h_eff)):
            best_v, v_idx = tot, i

    if na_idx >= 0:
        hero_idx, hero_kind = na_idx, "na"
    elif h_idx >= 0:
        hero_idx, hero_kind = h_idx, "h"
    elif v_idx >= 0:
        hero_idx, hero_kind = v_idx, "v"

    # 3. 连续全局结构参数
    k_lo, k_hi = preset["kant_range"]
    k_base = rng.uniform(k_lo, k_hi) if kant_override_deg is None else float(kant_override_deg)
    kant_deg = max(0.0, min(preset["kant_clamp"], k_base + kant_offset_deg))
    tan_k = math.tan(math.radians(kant_deg))
    sl_lo, sl_hi = preset["slant_range"]
    slant_x = rng.uniform(sl_lo, sl_hi)
    tighten = float(preset["tighten_core"])
    ax = float(preset["aspect_x"])
    ay = float(preset["aspect_y"])
    waist_k = float(preset["waist_box"])
    ph1, ph2 = rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)
    warp_amp = h_eff * float(preset["warp_amp"])
    is_user_cn = bool(preset.get("user_cn_dna", False))

    # 识别左/右成员索引
    left_set = set(lr_split[1]) if lr_split is not None else set()
    right_set = set(lr_split[2]) if lr_split is not None else set()
    split_x = lr_split[0] if lr_split is not None else cx
    left_cy = (
        0.5 * (
            min(float(smoothed[j][:, 1].min()) for j in left_set)
            + max(float(smoothed[j][:, 1].max()) for j in left_set)
        )
        if left_set else cy
    )
    right_cy = (
        0.5 * (
            min(float(smoothed[j][:, 1].min()) for j in right_set)
            + max(float(smoothed[j][:, 1].max()) for j in right_set)
        )
        if right_set else cy
    )

    out: List[np.ndarray] = []
    for i, st in enumerate(smoothed):
        pts = st.copy()

        # (a) 左收右放（围绕偏旁分界线缩放，偏旁紧凑贴合不脱节！）
        if lr_split is not None:
            if is_user_cn:
                if i in left_set:
                    pts[:, 0] = split_x + (pts[:, 0] - split_x) * float(preset.get("lr_left_sx", 0.84))
                    pts[:, 1] = left_cy + (pts[:, 1] - left_cy) * float(preset.get("lr_left_sy", 0.82)) + h_eff * float(preset.get("lr_left_dy", 0.082))
                elif i in right_set:
                    pts[:, 0] = split_x + (pts[:, 0] - split_x) * float(preset.get("lr_right_sx", 1.07))
                    pts[:, 1] = right_cy + (pts[:, 1] - right_cy) * float(preset.get("lr_right_sy", 1.07)) + h_eff * float(preset.get("lr_right_dy", -0.024))
            else:
                if i in left_set:
                    pts[:, 0] = split_x + (pts[:, 0] - split_x) * 0.90
                    pts[:, 1] += h_eff * 0.032
                elif i in right_set:
                    pts[:, 0] = split_x + (pts[:, 0] - split_x) * 1.04
                    pts[:, 1] -= h_eff * 0.015

        # (a2) user_cn 专属：框内短横右端略留透气空隙 + 随势轻昂（复刻 月/明 内横灵动感！）
        if is_user_cn and len(pts) >= 2:
            v_ib = pts[-1] - pts[0]
            a_ib = _ang_deg(v_ib)
            if -14.0 <= a_ib <= 28.0:
                ym_ib = float(pts[:, 1].mean())
                x0_ib, x1_ib = float(pts[:, 0].min()), float(pts[:, 0].max())
                w_ib = x1_ib - x0_ib
                for xl, xr, yb, yt, members in boxes:
                    if (i in members) and (xl - 0.08 * h_eff <= x0_ib) and (x1_ib <= xr + 0.08 * h_eff):
                        if (yb + 0.14 * (yt - yb) <= ym_ib <= yt - 0.14 * (yt - yb)) and w_ib <= 0.95 * (xr - xl):
                            trim_lo, trim_hi = preset.get("inner_bar_trim", (0.83, 0.92))
                            tk = rng.uniform(trim_lo, trim_hi)
                            pts[:, 0] = pts[0, 0] + (pts[:, 0] - pts[0, 0]) * tk
                            ti_lo, ti_hi = preset.get("inner_bar_tilt_deg", (2.5, 6.0))
                            tan_ex = math.tan(math.radians(rng.uniform(ti_lo, ti_hi)))
                            pts[:, 1] += (pts[:, 0] - pts[0, 0]) * tan_ex
                            break

        # (b) 局部连续收腰（仅作用在围框区域内，绝不挤压 人/大/天 的舒展下盘！）
        for xl, xr, yb, yt, _ in boxes:
            bh = max(yt - yb, 0.2 * h_eff)
            bx_c = 0.5 * (xl + xr)
            pad_x, pad_y = 0.10 * h_eff, 0.08 * h_eff
            in_box = (
                (pts[:, 0] >= xl - pad_x) & (pts[:, 0] <= xr + pad_x)
                & (pts[:, 1] >= yb - pad_y) & (pts[:, 1] <= yt + pad_y)
            )
            if np.any(in_box):
                t_y = np.clip((yt - pts[in_box, 1]) / bh, 0.0, 1.0)
                pts[in_box, 0] = bx_c + (pts[in_box, 0] - bx_c) * (1.0 - waist_k * (t_y ** 1.15))

        # (c) 温和中宫收紧 + 上紧下松 + 连续扛肩剪切（全程连续，转角 100% 闭合！）
        # 提前识别纯捺（向右下长斜笔），避免扛肩把捺尾抬平上翘
        v_raw = pts[-1] - pts[0]
        ang_raw = _ang_deg(v_raw)
        is_na_stroke = (
            (-62.0 <= ang_raw <= -14.0)
            and (_poly_len(pts) >= h_eff * 0.34)
            and (_ang_deg(pts[-1] - pts[max(0, int(len(pts) * 0.70))]) >= ang_raw - 22.0)
        )
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        r = np.hypot(dx, dy)
        r_norm = np.clip(r / max(0.4, h_eff * 0.52), 0.0, 1.4)
        scale_r = 1.0 - tighten * (1.0 - np.clip(r_norm, 0.0, 1.15) ** 1.35)
        dy_asym = np.where(dy > 0.0, dy * 0.93, dy * 1.04)  # 上紧下松
        nx = cx + dx * scale_r * ax + slant_x * dy_asym
        ny = cy + dy_asym * scale_r * ay
        ny = ny + (nx - cx) * tan_k
        if is_na_stroke and len(pts) >= 2:
            # 锚定捺头，温和抵消捺尾被扛肩过度抬平的趋势，让波捺沉稳向右下方舒展收尖！
            s_na = _cum_len(np.column_stack([nx, ny]))
            u_na = s_na / max(float(s_na[-1]), 1e-4)
            ny = ny - np.maximum(0.0, nx - nx[0]) * tan_k * 0.72 * (u_na ** 1.1)
        pts = np.column_stack([nx, ny])

        # (d) 单一主笔舒展（锚定起笔端不脱位；按字随机微幅变化避免 处处/人人 等主笔千篇一律）
        if i == hero_idx and len(pts) >= 2:
            s_u = _cum_len(pts)
            u = s_u / max(float(s_u[-1]), 1e-4)
            hero_jit = rng.uniform(0.84, 1.18)
            if hero_kind == "v":
                pts[:, 1] -= h_eff * float(preset["hero_ext_v"]) * hero_jit * (u ** 1.35)
            elif hero_kind == "h":
                mid_x = 0.5 * (float(pts[0, 0]) + float(pts[-1, 0]))
                pts[:, 0] = mid_x + (pts[:, 0] - mid_x) * (1.0 + float(preset["hero_ext_h"]) * hero_jit)
            elif hero_kind == "na":
                vec = pts[-1] - pts[0]
                ext = float(preset["hero_ext_na"]) * hero_jit
                pts[:, 0] += vec[0] * ext * (u ** 1.25)
                pts[:, 1] += vec[1] * (ext * 0.92) * (u ** 1.25)

        # (d2) user_cn 专属：飘逸长撇伸展 + 挺拔竖弯钩（乚：平微翘底脚 + 近垂直挑钩！）
        if is_user_cn and len(pts) >= 3:
            tot_uc = _poly_len(pts)
            v_uc = pts[-1] - pts[0]
            ang_uc = _ang_deg(v_uc)
            k_tail = max(0, int(len(pts) * 0.72))
            ang_tail = _ang_deg(pts[-1] - pts[k_tail])
            s_uc = _cum_len(pts)
            u_uc = s_uc / max(float(s_uc[-1]), 1e-4)
            # 舒展斜撇（非围框边竖）
            if (
                (not _is_box_edge_vertical(i, smoothed, boxes, h_eff))
                and (-162.0 <= ang_tail <= -108.0)
                and tot_uc >= h_eff * 0.28
                and (tot_uc / max(float(np.hypot(v_uc[0], v_uc[1])), 1e-4) <= 1.20)
            ):
                p_ext = float(preset.get("pie_ext", 0.125)) * rng.uniform(0.82, 1.18)
                vec_t = pts[-1] - pts[max(0, len(pts) - 3)]
                vn_t = float(np.hypot(vec_t[0], vec_t[1]))
                if vn_t > 1e-4:
                    ut = vec_t / vn_t
                    pts[:, 0] += ut[0] * (h_eff * p_ext) * (u_uc ** 1.35)
                    pts[:, 1] += ut[1] * (h_eff * p_ext) * (u_uc ** 1.35)
            # 竖弯钩 乚（光/元/无/见/先/儿/电/也/他/地/流）
            c_swg = _find_corner_indices(pts, angle_thresh_deg=38.0, min_seg_len=max(0.10, 0.04 * h_eff), end_margin=0.04 * h_eff)
            if c_swg:
                c0_i = c_swg[0]
                a_drop = _ang_deg(pts[c0_i] - pts[0])
                foot_end = c_swg[1] if len(c_swg) >= 2 else (len(pts) - 1)
                foot_vec = pts[foot_end] - pts[c0_i]
                foot_len = float(np.hypot(foot_vec[0], foot_vec[1]))
                a_foot = _ang_deg(foot_vec)
                if (-120.0 <= a_drop <= -62.0) and (-18.0 <= a_foot <= 24.0) and foot_len >= 0.18 * h_eff:
                    # 水平底脚略向右伸展并轻扬 +3°..+6°
                    x_piv, y_piv = float(pts[c0_i, 0]), float(pts[c0_i, 1])
                    rise_tan = math.tan(math.radians(rng.uniform(3.0, 6.2)))
                    foot_ext = 1.0 + rng.uniform(0.08, 0.15)
                    for idx_f in range(c0_i + 1, len(pts)):
                        dx_f = float(pts[idx_f, 0]) - x_piv
                        if dx_f > 0.0:
                            if idx_f <= foot_end:
                                pts[idx_f, 0] = x_piv + dx_f * foot_ext
                            else:
                                pts[idx_f, 0] += (float(pts[foot_end, 0]) - (x_piv + (float(pts[foot_end, 0]) - x_piv) / foot_ext))
                            pts[idx_f, 1] += dx_f * rise_tan
                    # 末段若为向上挑钩，挺拔拉至近垂直（~86°..95°）
                    if len(c_swg) >= 2:
                        hk_i = c_swg[-1]
                        hk_vec = pts[-1] - pts[hk_i]
                        hk_len = float(np.hypot(hk_vec[0], hk_vec[1]))
                        if hk_len >= 0.045 * h_eff and _ang_deg(hk_vec) >= 30.0:
                            hk_ang = math.radians(rng.uniform(86.0, 94.0))
                            new_len = max(hk_len * 1.25, 0.18 * h_eff)
                            px_h, py_h = float(pts[hk_i, 0]), float(pts[hk_i, 1])
                            n_tail = len(pts) - 1 - hk_i
                            for jj in range(1, n_tail + 1):
                                frac = jj / float(n_tail)
                                pts[hk_i + jj, 0] = px_h + math.cos(hk_ang) * new_len * frac
                                pts[hk_i + jj, 1] = py_h + math.sin(hk_ang) * new_len * frac

        # (e) 逐子段自然微弧（折角两端 sin(0)=sin(pi)=0，保证折角尖锐不动摇！）
        c_idxs = _find_corner_indices(pts, angle_thresh_deg=30.0, min_seg_len=max(0.10, 0.04 * h_eff), end_margin=0.04 * h_eff)
        breaks = [0] + c_idxs + [len(pts) - 1]
        bowed_parts: List[np.ndarray] = []
        for ba, bb in zip(breaks[:-1], breaks[1:]):
            sub = pts[ba : bb + 1].copy()
            chord = sub[-1] - sub[0]
            clen = float(np.hypot(chord[0], chord[1]))
            if clen > h_eff * 0.22:
                if len(sub) == 2:
                    uu = np.linspace(0.0, 1.0, 5)[:, None]
                    sub = (1.0 - uu) * sub[0] + uu * sub[1]
                t_u = np.linspace(0.0, 1.0, len(sub))
                perp = np.array([-chord[1] / clen, chord[0] / clen])
                hw = abs(float(chord[0])) / max(abs(float(chord[0])) + abs(float(chord[1])), 1e-5)
                if hw > 0.72:
                    sign = 1.0 if perp[1] >= 0 else -1.0
                    is_bottom = float(sub[:, 1].mean()) < (cy - h_eff * 0.16)
                    if is_bottom:
                        lo, hi = preset["bow_h_bot"]
                    else:
                        lo, hi = preset["bow_h_top"]
                    amp = clen * rng.uniform(lo, hi) * sign
                else:
                    bv = float(preset["bow_v"])
                    amp = clen * rng.uniform(-bv, bv)
                sub = sub + (np.sin(math.pi * t_u) * amp)[:, None] * perp[None, :]
            if not bowed_parts:
                bowed_parts.append(sub)
            else:
                bowed_parts.append(sub[1:])
        pts = np.vstack(bowed_parts)

        # (f) 极克制单笔微变 + 连续低频 2D 微变形场（保住平行与转角闭合并消灭千字一面）
        is_box_or_h = (i in box_member_set) or (
            abs(float(pts[-1, 0] - pts[0, 0])) > abs(float(pts[-1, 1] - pts[0, 1])) * 1.8
        )
        r_lim = float(preset["box_rot_deg"] if is_box_or_h else preset["stroke_rot_deg"])
        s_lim = float(preset["stroke_scale_jit"]) * (0.55 if (i in box_member_set) else 1.0)
        mid = 0.5 * (pts[0] + pts[-1])
        ang_j = math.radians(rng.uniform(-r_lim, r_lim))
        ca, sa = math.cos(ang_j), math.sin(ang_j)
        R = np.array([[ca, -sa], [sa, ca]])
        pts = (pts - mid) * rng.uniform(1.0 - s_lim, 1.0 + s_lim) @ R.T + mid

        pts[:, 0] += warp_amp * np.sin((pts[:, 1] - cy) / max(1.0, h_eff * 0.65) * 2.1 + ph1)
        pts[:, 1] += warp_amp * np.cos((pts[:, 0] - cx) / max(1.0, h_eff * 0.65) * 2.1 + ph2)

        out.append(pts)

    # 在变形后的坐标上刷新 boxes / lr_split 以便游丝几何检测精确对齐
    boxes_out = _detect_box_regions(out, h_eff)
    lr_out = _detect_lr_split(out, h_eff)
    xz_idx = v_idx if (hero_idx == v_idx and hero_kind == "v") else -1
    return out, boxes_out, lr_out, xz_idx


# ==============================================================================
# 原生统一风格中文标点 & 比例协调手写英文/数字
# ==============================================================================
def _render_native_cjk_punct(
    ch: str,
    cur_x: float,
    y_char: float,
    s: float,
    rng: random.Random,
    R_char: np.ndarray,
) -> Optional[Tuple[List[Tuple[str, np.ndarray]], float]]:
    """统一手写风格中文标点（无 ssf 尺寸/倾角失配），返回 (segs, advance_mm)。"""
    def _rot_local(pts_xy: np.ndarray) -> np.ndarray:
        pivot = np.array([s * 0.22, s * 0.30])
        q = (pts_xy - pivot) @ R_char.T + pivot
        q[:, 0] += cur_x
        q[:, 1] += y_char
        return q

    if ch == "，":
        # v9 实墨锚定（heavy 稳落不飞空，杜绝实纸短逗号发虚；zero_hook_unload 保零翘尾）
        pts = _catmull_rom(np.array([
            [s * 0.16, s * 0.25 + rng.uniform(-0.015, 0.015) * s],
            [s * 0.195, s * 0.145],
            [s * 0.09, s * 0.02 + rng.uniform(-0.01, 0.015) * s],
        ]), samples_per_seg=5)
        return [("heavy", _rot_local(pts))], s * rng.uniform(0.45, 0.52)
    if ch == "。":
        # v15 端正圆润手写句号：物理最小半径 >=0.56mm（0.5mm 笔尖在 7mm 亦留出 >=0.62mm 清孔！）；严格保留 v10.1 的 3 次 rng 消耗！
        rx = max(0.56, s * 0.063 * rng.uniform(0.94, 1.06))
        ry = max(0.56, s * 0.063 * rng.uniform(0.94, 1.06))
        adv = s * rng.uniform(0.48, 0.55)
        local_rng = random.Random(int(rng.getstate()[1][0]) ^ round(cur_x * 100) ^ round(y_char * 100))
        th = np.linspace(0.0, 2.0 * math.pi, 19) + local_rng.uniform(-0.3, 0.3)
        cx_p, cy_p = s * 0.16, s * 0.125
        pts_raw = np.column_stack([cx_p + rx * np.cos(th), cy_p + ry * np.sin(th)])
        pts = _deround_loop_stroke(pts_raw, rx * 2.0, ry * 2.0, local_rng, is_closed_loop=True, strength=0.65)
        # 确保去圆轻微压扁后仍维持物理空心最小半径 >=0.56mm
        cur_rx = 0.5 * float(np.ptp(pts[:, 0]))
        cur_ry = 0.5 * float(np.ptp(pts[:, 1]))
        if cur_rx < 0.56 or cur_ry < 0.56:
            mx_p, my_p = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            if cur_rx < 0.56 and cur_rx > 1e-4:
                pts[:, 0] = mx_p + (pts[:, 0] - mx_p) * (0.56 / cur_rx)
            if cur_ry < 0.56 and cur_ry > 1e-4:
                pts[:, 1] = my_p + (pts[:, 1] - my_p) * (0.56 / cur_ry)
        return [("heavy", _rot_local(pts))], adv
    if ch == "、":
        pts = _catmull_rom(np.array([
            [s * 0.10, s * 0.25],
            [s * 0.23, s * 0.11],
        ]), samples_per_seg=4)
        return [("heavy", _rot_local(pts))], s * rng.uniform(0.44, 0.51)
    if ch == "·":
        # v9 扩至 r≈0.27mm (@8.5mm, 直径 0.54mm)，确保 0.5mm 中性笔滚珠充分出墨形成清晰圆点！
        th = np.linspace(0.0, 2.0 * math.pi, 11)
        r = s * 0.032
        pts = np.column_stack([s * 0.155 + r * np.cos(th), s * 0.44 + r * np.sin(th)])
        return [("heavy", _rot_local(pts))], s * rng.uniform(0.32, 0.37)
    if ch == "；":
        d1 = np.array([[s * 0.18, s * 0.46], [s * 0.17, s * 0.39]])
        c1 = _catmull_rom(np.array([[s * 0.17, s * 0.25], [s * 0.20, s * 0.145], [s * 0.10, s * 0.02]]), samples_per_seg=5)
        return [("heavy", _rot_local(d1)), ("heavy", _rot_local(c1))], s * rng.uniform(0.46, 0.52)
    if ch == "：":
        d1 = np.array([[s * 0.17, s * 0.50], [s * 0.16, s * 0.43]])
        d2 = np.array([[s * 0.17, s * 0.21], [s * 0.16, s * 0.14]])
        return [("heavy", _rot_local(d1)), ("heavy", _rot_local(d2))], s * rng.uniform(0.42, 0.48)
    if ch == "！":
        bar = _catmull_rom(np.array([[s * 0.19, s * 0.78], [s * 0.17, s * 0.31]]), samples_per_seg=4)
        dot = np.array([[s * 0.17, s * 0.17], [s * 0.16, s * 0.11]])
        return [("heavy", _rot_local(bar)), ("heavy", _rot_local(dot))], s * rng.uniform(0.44, 0.50)
    if ch == "？":
        th = np.linspace(math.radians(150), math.radians(-68), 11)
        arc = np.column_stack([s * 0.22 + s * 0.12 * np.cos(th), s * 0.64 + s * 0.13 * np.sin(th)])
        stem = np.vstack([arc, np.array([[s * 0.20, s * 0.32]])])
        dot = np.array([[s * 0.20, s * 0.17], [s * 0.19, s * 0.11]])
        return [("med", _rot_local(stem)), ("heavy", _rot_local(dot))], s * rng.uniform(0.50, 0.58)
    if ch == "（":
        th = np.linspace(math.radians(122), math.radians(238), 11)
        arc = np.column_stack([s * 0.34 + s * 0.16 * np.cos(th), s * 0.46 + s * 0.38 * np.sin(th)])
        return [("med", _rot_local(arc))], s * 0.46
    if ch == "）":
        th = np.linspace(math.radians(-58), math.radians(58), 11)
        arc = np.column_stack([s * 0.10 + s * 0.16 * np.cos(th), s * 0.46 + s * 0.38 * np.sin(th)])
        return [("med", _rot_local(arc))], s * 0.46
    if ch in ("“", "「"):
        p1 = np.array([[s * 0.18, s * 0.80], [s * 0.11, s * 0.65]])
        p2 = np.array([[s * 0.31, s * 0.80], [s * 0.24, s * 0.65]])
        return [("heavy", _rot_local(p1)), ("heavy", _rot_local(p2))], s * 0.46
    if ch in ("”", "」"):
        p1 = np.array([[s * 0.16, s * 0.80], [s * 0.09, s * 0.65]])
        p2 = np.array([[s * 0.29, s * 0.80], [s * 0.22, s * 0.65]])
        return [("heavy", _rot_local(p1)), ("heavy", _rot_local(p2))], s * 0.46
    if ch == "《":
        p1 = np.array([[s * 0.38, s * 0.78], [s * 0.16, s * 0.46], [s * 0.38, s * 0.14]])
        p2 = np.array([[s * 0.54, s * 0.78], [s * 0.32, s * 0.46], [s * 0.54, s * 0.14]])
        return [("med", _rot_local(p1)), ("med", _rot_local(p2))], s * 0.68
    if ch == "》":
        p1 = np.array([[s * 0.10, s * 0.78], [s * 0.32, s * 0.46], [s * 0.10, s * 0.14]])
        p2 = np.array([[s * 0.26, s * 0.78], [s * 0.48, s * 0.46], [s * 0.26, s * 0.14]])
        return [("med", _rot_local(p1)), ("med", _rot_local(p2))], s * 0.68
    if ch == "—":
        p = _catmull_rom(np.array([[s * 0.04, s * 0.46], [s * 0.48, s * 0.475], [s * 0.90, s * 0.485]]), samples_per_seg=4)
        return [("med", _rot_local(p))], s * 0.96
    if ch == "…":
        segs = []
        for dx in (0.14, 0.40, 0.66):
            th = np.linspace(0.2, 5.9, 6)
            r = s * 0.024
            segs.append(("heavy", _rot_local(np.column_stack([s * dx + r * np.cos(th), s * 0.16 + r * np.sin(th)]))))
        return segs, s * 0.84
    return None


# ==============================================================================
# v15 巅峰拟真 · 端正随性手写英文/数字库（一笔回锋连写 + 主竖重笔 + 轻重横杠）
#   说明：("stype", "retrace", [seg1_pts, seg2_pts, ...]) 分段各自做 Catmull-Rom 柔化后在交点精准拼接，
#         彻底消除底端过冲小圆环与两笔拼装断口，仅产生 1 次落笔与 0 次多余中间卸力！
# ==============================================================================
_LOOP_CHARS = set("o0OQabdegpq689CDGBPRSce35")
_CLOSED_LOOP_CHARS = set("o0OQ")

_CN_HAND_GLYPHS: Dict[str, List[tuple]] = {
    # ---- 数字 0–9（黄金自然圆 + 主竖重笔） ----
    "0": [
        ("med", [(0.26, 0.94), (0.11, 0.77), (0.08, 0.46), (0.12, 0.13), (0.26, -0.01), (0.41, 0.14), (0.44, 0.48), (0.40, 0.79), (0.26, 0.94)], True),
    ],
    "1": [
        ("heavy", [(0.16, 0.87), (0.18, 0.42), (0.16, 0.01)], True),
    ],
    "2": [
        ("med", [(0.08, 0.76), (0.22, 0.94), (0.42, 0.87), (0.44, 0.64), (0.29, 0.39), (0.14, 0.16), (0.06, 0.02), (0.29, 0.06), (0.48, 0.00), (0.55, 0.05)], True),
    ],
    "3": [
        ("med", [(0.11, 0.82), (0.28, 0.95), (0.44, 0.83), (0.36, 0.61), (0.20, 0.51), (0.43, 0.43), (0.50, 0.19), (0.34, 0.01), (0.12, 0.01), (0.07, 0.08)], True),
    ],
    "4": [
        ("med", [(0.35, 0.94), (0.18, 0.58), (0.07, 0.30), (0.33, 0.33), (0.56, 0.36)], True),
        ("heavy", [(0.42, 0.81), (0.38, 0.37), (0.36, -0.02)], True),
    ],
    "5": [
        ("med", [(0.15, 0.86), (0.11, 0.61), (0.10, 0.47), (0.30, 0.54), (0.46, 0.40), (0.44, 0.14), (0.26, -0.01), (0.10, 0.00)], True),
        ("light", [(0.13, 0.90), (0.33, 0.93), (0.50, 0.89)], True),
    ],
    "6": [
        ("med", [(0.42, 0.95), (0.21, 0.72), (0.08, 0.37), (0.10, 0.08), (0.27, -0.02), (0.44, 0.13), (0.43, 0.36), (0.25, 0.44), (0.11, 0.33)], True),
    ],
    "7": [
        ("light", [(0.08, 0.88), (0.29, 0.94), (0.48, 0.89)], True),
        ("med", [(0.48, 0.89), (0.34, 0.54), (0.23, 0.19), (0.17, -0.02)], True),
    ],
    "8": [
        # 端正微歪手写 8：上环略小、下环略丰，沿垂直中轴温和叠合，不扭歪
        ("med", [(0.28, 0.92), (0.15, 0.89), (0.11, 0.73), (0.20, 0.55), (0.38, 0.42), (0.45, 0.20), (0.32, 0.00), (0.14, 0.03), (0.09, 0.23), (0.20, 0.45), (0.37, 0.61), (0.41, 0.79), (0.28, 0.92)], True),
    ],
    "9": [
        ("med", [(0.41, 0.71), (0.31, 0.93), (0.13, 0.88), (0.08, 0.64), (0.18, 0.47), (0.36, 0.52), (0.42, 0.71)], True),
        ("heavy", [(0.41, 0.66), (0.35, 0.31), (0.26, 0.05), (0.19, -0.04)], True),
    ],

    # ---- 小写 a–z（一笔回锋连写 + 主竖 heavy + 自然轻重对比） ----
    "a": [
        ("med", [(0.40, 0.49), (0.24, 0.56), (0.10, 0.41), (0.08, 0.15), (0.19, 0.00), (0.34, 0.11), (0.41, 0.39), (0.41, 0.52), (0.43, 0.15), (0.47, 0.01)], True),
    ],
    "b": [
        # 一笔回锋连写：重竖直落 → 轻微偏右回提 → 舒展饱满肚弧
        ("heavy", "retrace", [
            [(0.13, 0.97), (0.11, 0.45), (0.12, 0.02)],
            [(0.136, 0.04), (0.14, 0.30), (0.27, 0.53), (0.44, 0.40), (0.43, 0.15), (0.26, 0.00), (0.13, 0.06)],
        ]),
    ],
    "c": [
        ("med", [(0.42, 0.48), (0.26, 0.55), (0.11, 0.40), (0.08, 0.17), (0.18, 0.01), (0.37, 0.03), (0.47, 0.12)], True),
    ],
    "d": [
        # 一笔回锋连写：柔弧肚 → 上提重竖（顶略出头）→ 沉稳直落收笔！
        ("med", "retrace", [
            [(0.41, 0.45), (0.25, 0.55), (0.10, 0.40), (0.08, 0.15), (0.19, 0.01), (0.36, 0.11), (0.42, 0.38), (0.435, 0.97)],
            [(0.452, 0.95), (0.445, 0.45), (0.45, 0.01)],
        ]),
    ],
    # 用户签名级 e（中横微扬 +4°..10°，扁平斜置发卡环！）
    "e": [
        ("med", [(0.08, 0.21), (0.28, 0.29), (0.46, 0.44), (0.37, 0.53), (0.18, 0.49), (0.09, 0.27), (0.15, 0.06), (0.34, 0.01), (0.50, 0.11)], True),
    ],
    "f": [
        ("heavy", [(0.40, 0.88), (0.29, 0.96), (0.20, 0.80), (0.18, 0.41), (0.17, -0.02)], True),
        ("light", [(0.08, 0.52), (0.24, 0.56), (0.39, 0.59)], True),
    ],
    "g": [
        ("med", [(0.39, 0.50), (0.23, 0.56), (0.10, 0.40), (0.08, 0.16), (0.19, 0.02), (0.36, 0.12), (0.41, 0.38)], True),
        ("heavy", [(0.42, 0.52), (0.38, 0.05), (0.32, -0.29), (0.18, -0.40), (0.11, -0.24)], True),
    ],
    # 用户签名级 h（一笔回锋连写：高直重竖 → 贴身偏右回提 → 扁平斜拱肩！）
    "h": [
        ("heavy", "retrace", [
            [(0.11, 0.97), (0.11, 0.44), (0.10, 0.01)],
            [(0.122, 0.04), (0.128, 0.27), (0.20, 0.47), (0.38, 0.51), (0.49, 0.37), (0.51, 0.13), (0.54, 0.01)],
        ]),
    ],
    "i": [
        ("med", [(0.16, 0.53), (0.16, 0.22), (0.17, 0.00)], True),
        ("heavy", "dot", (0.18, 0.78)),
    ],
    "j": [
        ("med", [(0.23, 0.53), (0.21, 0.08), (0.16, -0.32), (0.04, -0.42)], True),
        ("heavy", "dot", (0.25, 0.79)),
    ],
    "k": [
        ("heavy", [(0.12, 0.97), (0.12, 0.42), (0.11, 0.00)], True),
        ("med", [(0.40, 0.55), (0.23, 0.37), (0.13, 0.26)], True),
        ("med", [(0.17, 0.28), (0.32, 0.13), (0.45, 0.00)], True),
    ],
    "l": [
        ("heavy", [(0.15, 0.98), (0.14, 0.44), (0.15, 0.02)], True),
    ],
    "m": [
        ("med", [(0.08, 0.53), (0.08, 0.20), (0.09, 0.01), (0.12, 0.35), (0.24, 0.51), (0.35, 0.40), (0.36, 0.14), (0.37, 0.01), (0.41, 0.35), (0.54, 0.49), (0.64, 0.37), (0.66, 0.14), (0.69, 0.01)], True),
    ],
    "n": [
        # 一笔回锋连写：重竖直下 → 贴身回提 → 舒展 arch！
        ("heavy", "retrace", [
            [(0.09, 0.52), (0.10, 0.20), (0.11, 0.01)],
            [(0.128, 0.04), (0.134, 0.28), (0.20, 0.48), (0.38, 0.50), (0.47, 0.36), (0.48, 0.14), (0.52, 0.01)],
        ]),
    ],
    # 用户签名级 o（phone 实拍：端正微窄顺滑手写卵圆，顶部自然闭合）
    "o": [
        ("med", [(0.22, 0.54), (0.11, 0.41), (0.09, 0.19), (0.18, 0.01), (0.31, 0.05), (0.34, 0.28), (0.31, 0.46), (0.22, 0.54)], True),
    ],
    # 用户签名级 p（phone 实拍：一笔回锋连写！重竖下探 → 贴身偏右回提到肩 → 流畅斜 D 帆/水滴肚！）
    "p": [
        ("heavy", "retrace", [
            [(0.13, 0.60), (0.13, 0.08), (0.11, -0.45)],
            [(0.132, -0.40), (0.145, 0.12), (0.142, 0.56)],
            [(0.09, 0.59), (0.28, 0.50), (0.43, 0.32), (0.31, 0.16), (0.14, 0.08)],
        ]),
    ],
    "q": [
        ("med", [(0.39, 0.49), (0.23, 0.55), (0.09, 0.38), (0.09, 0.15), (0.21, 0.01), (0.36, 0.11), (0.41, 0.36)], True),
        ("heavy", [(0.42, 0.52), (0.41, 0.05), (0.39, -0.41)], True),
    ],
    "r": [
        # 一笔回锋连写：竖下 → 偏右轻提 → 顺势右挑肩！
        ("med", "retrace", [
            [(0.11, 0.52), (0.11, 0.21), (0.12, 0.01)],
            [(0.134, 0.04), (0.138, 0.32), (0.22, 0.48), (0.35, 0.52), (0.42, 0.46)],
        ]),
    ],
    "s": [
        ("med", [(0.39, 0.48), (0.23, 0.55), (0.10, 0.43), (0.18, 0.29), (0.36, 0.20), (0.40, 0.06), (0.22, -0.01), (0.09, 0.06)], True),
    ],
    "t": [
        ("heavy", [(0.23, 0.85), (0.22, 0.40), (0.24, 0.07), (0.34, 0.01), (0.43, 0.08)], True),
        ("light", [(0.07, 0.54), (0.24, 0.58), (0.42, 0.63)], True),
    ],
    "u": [
        # 一笔回锋连写：下弯兜底 → 上提至肩 → 顺势落右竖！
        ("med", "retrace", [
            [(0.09, 0.52), (0.09, 0.17), (0.18, 0.01), (0.35, 0.10), (0.43, 0.52)],
            [(0.448, 0.50), (0.446, 0.16), (0.46, 0.00)],
        ]),
    ],
    "v": [
        ("med", [(0.08, 0.53), (0.17, 0.21), (0.26, 0.01), (0.37, 0.27), (0.47, 0.54)], True),
    ],
    "w": [
        ("med", [(0.07, 0.53), (0.14, 0.18), (0.21, 0.02), (0.32, 0.26), (0.39, 0.40), (0.46, 0.18), (0.53, 0.01), (0.64, 0.27), (0.72, 0.53)], True),
    ],
    "x": [
        ("med", [(0.09, 0.51), (0.26, 0.25), (0.44, 0.01)], True),
        ("light", [(0.43, 0.52), (0.25, 0.26), (0.08, 0.01)], True),
    ],
    "y": [
        # 一笔回锋连写：柔和 U 碗上提至右肩 → 干脆直斜长尾收下！
        ("heavy", "retrace", [
            [(0.08, 0.52), (0.15, 0.18), (0.27, 0.08), (0.39, 0.26), (0.45, 0.52)],
            [(0.462, 0.50), (0.34, 0.10), (0.22, -0.22), (0.11, -0.45)],
        ]),
    ],
    "z": [
        ("med", [(0.09, 0.50), (0.26, 0.54), (0.43, 0.51), (0.25, 0.25), (0.08, 0.01), (0.27, 0.05), (0.45, 0.01)], True),
    ],

    # ---- 大写 A–Z（主竖 heavy + 轻横杠 light + 柔润弧 belly med） ----
    "A": [
        ("med", [(0.08, 0.00), (0.22, 0.48), (0.35, 0.94)], True),
        ("heavy", [(0.35, 0.94), (0.48, 0.46), (0.59, -0.01)], True),
        ("light", [(0.13, 0.34), (0.34, 0.38), (0.55, 0.40)], True),
    ],
    "B": [
        ("heavy", [(0.12, 0.94), (0.11, 0.46), (0.11, 0.01)], True),
        ("med", [(0.10, 0.89), (0.33, 0.94), (0.44, 0.77), (0.34, 0.56), (0.17, 0.49), (0.46, 0.41), (0.51, 0.17), (0.34, 0.01), (0.13, 0.02)], True),
    ],
    "C": [
        ("med", [(0.54, 0.83), (0.35, 0.96), (0.13, 0.75), (0.08, 0.38), (0.19, 0.05), (0.41, -0.01), (0.56, 0.11)], True),
    ],
    "D": [
        ("heavy", [(0.12, 0.94), (0.11, 0.46), (0.11, 0.01)], True),
        ("med", [(0.09, 0.87), (0.35, 0.94), (0.53, 0.65), (0.50, 0.23), (0.31, 0.01), (0.12, 0.04)], True),
    ],
    "E": [
        ("heavy", [(0.13, 0.94), (0.12, 0.46), (0.12, 0.02)], True),
        ("light", [(0.12, 0.92), (0.33, 0.95), (0.52, 0.92)], True),
        ("light", [(0.12, 0.50), (0.29, 0.53), (0.43, 0.52)], True),
        ("med", [(0.11, 0.03), (0.33, 0.01), (0.53, 0.05)], True),
    ],
    "F": [
        ("heavy", [(0.13, 0.94), (0.12, 0.46), (0.11, 0.00)], True),
        ("light", [(0.12, 0.91), (0.33, 0.95), (0.52, 0.93)], True),
        ("light", [(0.12, 0.49), (0.28, 0.52), (0.42, 0.52)], True),
    ],
    "G": [
        ("med", [(0.54, 0.83), (0.35, 0.95), (0.14, 0.75), (0.08, 0.37), (0.20, 0.04), (0.44, 0.00), (0.56, 0.20), (0.54, 0.41)], True),
        ("light", [(0.35, 0.42), (0.50, 0.43), (0.61, 0.41)], True),
    ],
    "H": [
        ("heavy", [(0.12, 0.94), (0.12, 0.46), (0.11, 0.00)], True),
        ("heavy", [(0.52, 0.94), (0.50, 0.46), (0.50, 0.01)], True),
        ("light", [(0.09, 0.48), (0.32, 0.52), (0.54, 0.52)], True),
    ],
    "I": [
        ("light", [(0.14, 0.92), (0.27, 0.94), (0.40, 0.93)], True),
        ("heavy", [(0.27, 0.93), (0.26, 0.46), (0.25, 0.02)], True),
        ("light", [(0.12, 0.03), (0.26, 0.01), (0.39, 0.04)], True),
    ],
    "J": [
        ("light", [(0.15, 0.91), (0.31, 0.95), (0.46, 0.93)], True),
        ("heavy", [(0.35, 0.92), (0.33, 0.40), (0.27, 0.05), (0.12, -0.02), (0.04, 0.11)], True),
    ],
    "K": [
        ("heavy", [(0.13, 0.94), (0.12, 0.46), (0.11, 0.00)], True),
        ("med", [(0.51, 0.92), (0.31, 0.65), (0.13, 0.45)], True),
        ("med", [(0.18, 0.48), (0.37, 0.22), (0.54, 0.00)], True),
    ],
    "L": [
        ("heavy", [(0.14, 0.94), (0.12, 0.44), (0.11, 0.03)], True),
        ("med", [(0.11, 0.03), (0.32, 0.01), (0.52, 0.05)], True),
    ],
    "M": [
        ("med", [(0.08, 0.01), (0.12, 0.50), (0.16, 0.94), (0.33, 0.53), (0.40, 0.35), (0.52, 0.67), (0.63, 0.93), (0.66, 0.44), (0.67, 0.01)], True),
    ],
    "N": [
        ("med", [(0.11, 0.01), (0.13, 0.48), (0.14, 0.94), (0.34, 0.46), (0.52, 0.02), (0.54, 0.49), (0.56, 0.95)], True),
    ],
    "O": [
        ("med", [(0.32, 0.95), (0.14, 0.80), (0.09, 0.46), (0.15, 0.12), (0.32, -0.01), (0.49, 0.13), (0.55, 0.48), (0.49, 0.81), (0.32, 0.95)], True),
    ],
    "P": [
        ("heavy", [(0.12, 0.94), (0.11, 0.46), (0.11, 0.00)], True),
        ("med", [(0.09, 0.89), (0.34, 0.94), (0.51, 0.76), (0.42, 0.52), (0.21, 0.45), (0.13, 0.48)], True),
    ],
    "Q": [
        ("med", [(0.32, 0.95), (0.14, 0.80), (0.09, 0.46), (0.15, 0.12), (0.32, -0.01), (0.49, 0.13), (0.55, 0.48), (0.49, 0.81), (0.32, 0.95)], True),
        ("med", [(0.37, 0.25), (0.50, 0.07), (0.62, -0.06)], True),
    ],
    "R": [
        ("heavy", [(0.12, 0.94), (0.11, 0.46), (0.11, 0.00)], True),
        ("med", [(0.09, 0.89), (0.34, 0.94), (0.49, 0.75), (0.41, 0.53), (0.21, 0.46), (0.13, 0.48)], True),
        ("med", [(0.24, 0.46), (0.41, 0.22), (0.56, 0.00)], True),
    ],
    "S": [
        ("med", [(0.51, 0.84), (0.33, 0.95), (0.13, 0.83), (0.15, 0.60), (0.36, 0.48), (0.52, 0.30), (0.46, 0.06), (0.24, -0.01), (0.09, 0.07)], True),
    ],
    "T": [
        ("light", [(0.06, 0.90), (0.32, 0.95), (0.58, 0.93)], True),
        ("heavy", [(0.32, 0.93), (0.31, 0.46), (0.29, 0.00)], True),
    ],
    "U": [
        ("med", [(0.11, 0.93), (0.10, 0.40), (0.18, 0.07), (0.35, -0.01), (0.52, 0.14), (0.55, 0.52), (0.56, 0.94)], True),
    ],
    "V": [
        ("med", [(0.08, 0.93), (0.20, 0.42), (0.31, 0.02), (0.44, 0.46), (0.57, 0.94)], True),
    ],
    "W": [
        ("med", [(0.06, 0.93), (0.15, 0.38), (0.22, 0.03), (0.34, 0.43), (0.41, 0.60), (0.49, 0.33), (0.58, 0.02), (0.70, 0.44), (0.78, 0.94)], True),
    ],
    "X": [
        ("med", [(0.09, 0.92), (0.32, 0.46), (0.54, 0.01)], True),
        ("light", [(0.52, 0.94), (0.31, 0.46), (0.09, 0.01)], True),
    ],
    "Y": [
        ("med", [(0.09, 0.93), (0.20, 0.66), (0.32, 0.45), (0.45, 0.70), (0.56, 0.94)], True),
        ("heavy", [(0.32, 0.45), (0.30, 0.21), (0.29, 0.00)], True),
    ],
    "Z": [
        ("med", [(0.09, 0.90), (0.32, 0.94), (0.53, 0.92), (0.31, 0.45), (0.09, 0.02), (0.32, 0.05), (0.54, 0.01)], True),
    ],

    # ---- 常用 ASCII 符号 ----
    ".": [("heavy", "dot", (0.14, 0.06))],
    ",": [("heavy", [(0.17, 0.14), (0.18, 0.03), (0.10, -0.14)], True)],
    ":": [("heavy", "dot", (0.16, 0.48)), ("heavy", "dot", (0.15, 0.10))],
    ";": [("heavy", "dot", (0.16, 0.48)), ("heavy", [(0.17, 0.15), (0.17, 0.03), (0.09, -0.14)], True)],
    "!": [("med", [(0.16, 0.94), (0.15, 0.55), (0.15, 0.27)], True), ("heavy", "dot", (0.15, 0.07))],
    "?": [
        ("med", [(0.10, 0.79), (0.24, 0.94), (0.42, 0.84), (0.38, 0.61), (0.25, 0.45), (0.24, 0.29)], True),
        ("heavy", "dot", (0.24, 0.07)),
    ],
    "+": [("light", [(0.08, 0.46), (0.28, 0.48), (0.47, 0.49)], True), ("med", [(0.27, 0.68), (0.26, 0.46), (0.26, 0.24)], True)],
    "-": [("light", [(0.08, 0.44), (0.25, 0.46), (0.41, 0.47)], True)],
    "=": [("light", [(0.08, 0.55), (0.28, 0.57), (0.47, 0.58)], True), ("light", [(0.08, 0.34), (0.28, 0.36), (0.47, 0.37)], True)],
    "/": [("med", [(0.39, 0.94), (0.23, 0.45), (0.08, -0.05)], True)],
    "(": [("med", [(0.32, 0.96), (0.17, 0.66), (0.13, 0.33), (0.21, 0.02), (0.33, -0.12)], True)],
    ")": [("med", [(0.11, 0.96), (0.26, 0.66), (0.30, 0.33), (0.22, 0.02), (0.10, -0.12)], True)],
    "[": [("med", [(0.32, 0.94), (0.15, 0.93), (0.14, 0.44), (0.14, -0.05), (0.32, -0.04)], False)],
    "]": [("med", [(0.11, 0.94), (0.28, 0.93), (0.27, 0.44), (0.27, -0.05), (0.10, -0.04)], False)],
    "_": [("light", [(0.06, -0.04), (0.29, -0.02), (0.52, -0.03)], True)],
    "%": [
        ("med", [(0.17, 0.89), (0.08, 0.79), (0.14, 0.66), (0.24, 0.75), (0.19, 0.88)], True),
        ("med", [(0.52, 0.90), (0.32, 0.45), (0.12, 0.01)], True),
        ("med", [(0.47, 0.29), (0.37, 0.17), (0.44, 0.05), (0.54, 0.14), (0.49, 0.28)], True),
    ],
    "'": [("heavy", [(0.15, 0.93), (0.13, 0.72)], True)],
    '"': [("heavy", [(0.12, 0.93), (0.10, 0.72)], True), ("heavy", [(0.27, 0.94), (0.25, 0.73)], True)],
    "*": [
        ("light", [(0.25, 0.82), (0.24, 0.47)], True),
        ("light", [(0.09, 0.74), (0.39, 0.55)], True),
        ("light", [(0.39, 0.75), (0.09, 0.55)], True),
    ],
    "#": [
        ("med", [(0.23, 0.90), (0.16, 0.06)], True),
        ("med", [(0.45, 0.90), (0.38, 0.06)], True),
        ("light", [(0.07, 0.63), (0.54, 0.65)], True),
        ("light", [(0.06, 0.34), (0.53, 0.36)], True),
    ],
    "<": [("med", [(0.44, 0.73), (0.10, 0.43), (0.44, 0.13)], False)],
    ">": [("med", [(0.10, 0.73), (0.44, 0.43), (0.10, 0.13)], False)],
    "&": [
        ("med", [(0.50, 0.37), (0.33, 0.06), (0.14, 0.04), (0.10, 0.25), (0.27, 0.50), (0.36, 0.78), (0.22, 0.92), (0.13, 0.74), (0.27, 0.43), (0.48, 0.04)], True),
    ],
    "@": [
        ("med", [(0.45, 0.51), (0.31, 0.60), (0.19, 0.43), (0.25, 0.21), (0.40, 0.25), (0.45, 0.49), (0.47, 0.23), (0.58, 0.25), (0.60, 0.55), (0.45, 0.82), (0.21, 0.78), (0.08, 0.43), (0.17, 0.07), (0.43, 0.00), (0.58, 0.10)], True),
    ],
}

# 多变体自然字形（直接对标用户实拍 phone vs python 同字异态 + 一笔回锋连写！）
_CN_HAND_VARIANTS: Dict[str, List[List[tuple]]] = {
    "p": [
        # Variant B (python 实拍：一笔回锋连写！重竖下探 → 偏右回提 → 舒展平颊 D 肚！)
        [
            ("heavy", "retrace", [
                [(0.12, 0.56), (0.12, 0.04), (0.10, -0.46)],
                [(0.122, -0.41), (0.136, 0.12), (0.138, 0.49)],
                [(0.13, 0.49), (0.29, 0.55), (0.42, 0.37), (0.36, 0.16), (0.16, 0.06)],
            ]),
        ],
    ],
    "o": [
        # Variant B (python 实拍：端正略宽柔和手写圆卵，与 Variant A 自然区分但不扭歪！)
        [
            ("med", [(0.27, 0.53), (0.13, 0.43), (0.09, 0.22), (0.18, 0.02), (0.34, 0.03), (0.44, 0.22), (0.40, 0.45), (0.27, 0.53)], True),
        ],
    ],
    "h": [
        [
            ("heavy", "retrace", [
                [(0.11, 0.99), (0.11, 0.44), (0.11, 0.01)],
                [(0.130, 0.04), (0.135, 0.28), (0.19, 0.48), (0.33, 0.52), (0.41, 0.36), (0.42, 0.14), (0.44, 0.00)],
            ]),
        ],
    ],
    "n": [
        [
            ("heavy", "retrace", [
                [(0.09, 0.53), (0.10, 0.20), (0.10, 0.00)],
                [(0.120, 0.03), (0.126, 0.28), (0.19, 0.51), (0.34, 0.47), (0.41, 0.31), (0.43, 0.12), (0.45, 0.01)],
            ]),
        ],
    ],
    "e": [
        # Variant B (中横微扬紧致折眼，尾梢平斜收出)
        [
            ("med", [(0.08, 0.23), (0.29, 0.30), (0.43, 0.43), (0.34, 0.52), (0.17, 0.47), (0.09, 0.27), (0.16, 0.05), (0.35, 0.00), (0.47, 0.13)], True),
        ],
    ],
    "y": [
        [
            ("heavy", "retrace", [
                [(0.07, 0.53), (0.16, 0.16), (0.30, 0.10), (0.44, 0.30), (0.49, 0.53)],
                [(0.502, 0.50), (0.38, 0.08), (0.24, -0.26), (0.14, -0.45)],
            ]),
        ],
    ],
    "t": [
        [
            ("heavy", [(0.26, 0.87), (0.23, 0.40), (0.23, 0.06), (0.32, 0.01), (0.40, 0.06)], True),
            ("light", [(0.08, 0.51), (0.24, 0.55), (0.41, 0.59)], True),
        ],
    ],
    "0": [
        [
            ("med", [(0.29, 0.93), (0.13, 0.75), (0.09, 0.43), (0.15, 0.10), (0.29, -0.01), (0.44, 0.12), (0.48, 0.45), (0.42, 0.77), (0.29, 0.93)], True),
        ],
    ],
    "8": [
        [
            ("med", [(0.27, 0.93), (0.14, 0.87), (0.11, 0.70), (0.21, 0.52), (0.37, 0.40), (0.44, 0.19), (0.30, 0.00), (0.13, 0.04), (0.10, 0.25), (0.22, 0.47), (0.38, 0.65), (0.40, 0.82), (0.27, 0.93)], True),
        ],
    ],
    "2": [
        [
            ("med", [(0.10, 0.71), (0.24, 0.92), (0.43, 0.84), (0.44, 0.61), (0.29, 0.37), (0.13, 0.15), (0.08, 0.03), (0.29, 0.02), (0.48, 0.05)], True),
        ],
    ],
    "4": [
        [
            ("med", [(0.37, 0.92), (0.21, 0.56), (0.07, 0.28), (0.32, 0.30), (0.54, 0.31)], True),
            ("heavy", [(0.40, 0.78), (0.39, 0.34), (0.38, -0.01)], True),
        ],
    ],
    "5": [
        [
            ("med", [(0.17, 0.88), (0.13, 0.64), (0.12, 0.47), (0.32, 0.52), (0.46, 0.37), (0.43, 0.13), (0.25, -0.01), (0.11, 0.01)], True),
            ("light", [(0.17, 0.90), (0.36, 0.92), (0.52, 0.90)], True),
        ],
    ],
}

_TIGHT_AFTER_LATIN = set("iljrt1.,:;'\"")
# v15 自然手写 bigram 字距微调（负数紧凑连贯，正数舒展透气）
_LATIN_KERNING_TIGHT = {
    ("t", "h"), ("h", "e"), ("l", "l"), ("o", "n"), ("p", "y"),
    ("p", "h"), ("h", "o"), ("w", "e"), ("w", "o"), ("r", "o"),
    ("t", "o"), ("t", "y"), ("2", "0"), ("1", "2"), ("2", "4"),
}
_LATIN_KERNING_LOOSE = {("0", "1"), ("7", "8"), ("r", "n"), ("c", "l"), ("v", "v")}
_FREE_BAR_CHARS = set("tfEFHA57")


def _build_retrace_polyline(sub_segs: List[List[Tuple[float, float]]], tau: float, rng: random.Random) -> np.ndarray:
    """分段独立做柔润样条后精准拼接，零底端过冲环、零多余抬笔卸力！"""
    parts: List[np.ndarray] = []
    # 每笔微微随机化回锋横偏 (+0.012..0.025)，避免每次完全重合或机械复制
    retrace_dx = rng.uniform(-0.004, 0.008)
    for si, sp in enumerate(sub_segs):
        rp = np.asarray(sp, dtype=float).copy()
        if si >= 1:
            rp[:, 0] += retrace_dx
        if len(rp) >= 3:
            arr = _catmull_rom_tension(rp, samples_per_seg=4, tau=tau)
        elif len(rp) == 2:
            t = np.linspace(0.0, 1.0, 5)[:, None]
            arr = (1.0 - t) * rp[0] + t * rp[1]
        else:
            arr = rp
        parts.append(arr)
    return np.vstack(parts)


def _latin_dir_feed_factor(dx: float, dy: float, u: float, is_open: bool, is_heavy: bool = False) -> float:
    """
    v15 零 Z 抖动方向性速度-墨重因子（kind=='latin' 专用，保持 z_mid=0.0%！）：
      - 下行重笔 (dy < -0.15*ds): 0.62×（墨色浓郁厚实，如真人实拍主竖！）
      - 上行/拱顶 (dy > +0.15*ds): 1.18× (heavy 可至 1.38× 突出粗竖轻拱反差！)
      - 平横: 1.08×（轻盈流畅）
      - 敞笔收尾 (u >= 0.82): 额外轻快提速至 1.26~1.30× 收锋！
    """
    ds = math.hypot(dx, dy)
    if ds < 1e-5:
        return 1.0
    sin_a = dy / ds
    if sin_a < -0.15:
        f_mul = 0.62
    elif sin_a > 0.15:
        f_mul = 1.38 if is_heavy else 1.18
    else:
        f_mul = 1.18 if is_heavy else 1.08
    if is_open and u >= 0.82:
        t_tail = (u - 0.82) / 0.18
        f_mul *= (1.0 + (0.28 if is_heavy else 0.18) * t_tail)
    return f_mul


def _render_latin_digit(
    ch: str,
    cur_x: float,
    y_char: float,
    char_h_mm: float,
    rng: random.Random,
    preset: dict,
    R_char: np.ndarray,
    prev_is_latin: bool = False,
    latin_slant_deg: Optional[float] = None,
    dup_mode: int = 0,
    prev_ch: str = "",
    word_y_off: float = 0.0,
    is_mixed_line: bool = False,
) -> Tuple[List[Tuple[str, np.ndarray]], float]:
    """
    v15 巅峰拟真英文/数字：
      - 保留 v14 黄金平衡自然圆（tilt ±2.5..6.5°, flat_k 0.10..0.22, 零凹瘪零过歪）
      - 主竖笔升级 heavy，一笔回锋连写消除拼装断口；字级变换锁定接缝不错位
      - 词级 AR(1) 腕弧 + bigram 字距微调 + 混排中英基线/字高光学对齐 (cap_ratio 0.55→0.62)
      - e 中横 / t 横杠微上扬，`/` 两侧显式留白 (+0.10×h)
    """
    base_cap = float(preset.get("latin_cap_ratio", 0.55))
    cap_ratio = max(base_cap, 0.62) if is_mixed_line else base_cap
    base_scale = cap_ratio * char_h_mm
    if dup_mode == 1:
        scale_h = base_scale * rng.uniform(0.90, 1.07)
        scale_w = scale_h * rng.uniform(0.86, 1.14)
        slant_off = rng.uniform(-2.6, 2.8)
        y_local = rng.uniform(-0.022, 0.022) * char_h_mm
    else:
        scale_h = base_scale * rng.uniform(0.92, 1.06)
        scale_w = scale_h * rng.uniform(0.88, 1.12)
        slant_off = rng.uniform(-2.2, 2.4)
        y_local = rng.uniform(-0.018, 0.018) * char_h_mm

    base_slant = float(preset["latin_slant_deg"]) if latin_slant_deg is None else latin_slant_deg
    slant = math.tan(math.radians(max(-4.2, min(4.6, base_slant + slant_off))))
    y_ratio = 0.155 if is_mixed_line else 0.19
    y_base_off = y_char + y_ratio * char_h_mm + word_y_off + y_local

    base_glyph = _CN_HAND_GLYPHS.get(ch)
    if base_glyph is not None:
        variants = _CN_HAND_VARIANTS.get(ch)
        if variants:
            pool = [base_glyph] + variants
            glyph = rng.choice(variants) if dup_mode == 1 else rng.choice(pool)
        else:
            glyph = base_glyph

        raw_scaled: List[Tuple[str, np.ndarray, bool]] = []
        g_rot = math.radians(rng.uniform(-2.2, 2.2))
        cg, sg = math.cos(g_rot), math.sin(g_rot)
        R_g = np.array([[cg, -sg], [sg, cg]])
        # 字级统一微缩放与微倾（锁定所有连接笔接缝不错位！）
        g_scale_jit = rng.uniform(0.97, 1.03)
        g_sub_ang = math.radians(rng.uniform(-1.4, 1.4))
        csg, ssg = math.cos(g_sub_ang), math.sin(g_sub_ang)
        R_gs = np.array([[csg, -ssg], [ssg, csg]])
        is_loop_ch = ch in _LOOP_CHARS
        is_closed_ch = ch in _CLOSED_LOOP_CHARS

        for item in glyph:
            stype = item[0]
            if item[1] == "dot":
                cx_d, cy_d = float(item[2][0]), float(item[2][1])
                cx_d += rng.uniform(-0.025, 0.030)
                cy_d += rng.uniform(-0.025, 0.030)
                th = np.linspace(0.0, 2.0 * math.pi, 9)
                r_d = max(0.045, 0.028 / max(cap_ratio, 0.3))
                q = np.column_stack([(cx_d + r_d * np.cos(th)) * scale_w, (cy_d + r_d * np.sin(th)) * scale_h])
                raw_scaled.append((stype, q, True))
                continue

            if item[1] == "retrace":
                tau_r = rng.uniform(0.36, 0.44)
                arr = _build_retrace_polyline(item[2], tau=tau_r, rng=rng)
                q = np.column_stack([arr[:, 0] * scale_w, arr[:, 1] * scale_h])
                raw_scaled.append((stype, q, False))
                continue

            raw_pts = np.asarray(item[1], dtype=float).copy()
            smooth = bool(item[2])
            # e 中横轻微上扬 (+4°..10° 活力感，贴合用户实拍！)
            if ch == "e" and len(raw_pts) >= 5:
                lift_e = rng.uniform(0.0, 0.032)
                raw_pts[1, 1] += lift_e * 0.45
                raw_pts[2, 1] += lift_e
            # t 横杠自然微上扬 (+5°..11°)
            is_free_bar = (stype == "light" and ch in _FREE_BAR_CHARS)
            if ch == "t" and is_free_bar and len(raw_pts) >= 2:
                bar_cx = 0.5 * float(raw_pts[0, 0] + raw_pts[-1, 0])
                bar_cy = 0.5 * float(raw_pts[0, 1] + raw_pts[-1, 1])
                t_ang = math.radians(rng.uniform(5.0, 11.0))
                ct, st_a = math.cos(t_ang), math.sin(t_ang)
                Rt = np.array([[ct, -st_a], [st_a, ct]])
                # 先归平再统一施加 +5°..11° 上扬
                base_dx = raw_pts[:, 0] - bar_cx
                raw_pts = np.column_stack([base_dx, np.zeros(len(raw_pts))]) @ Rt.T + np.array([bar_cx, bar_cy])

            if smooth and len(raw_pts) >= 3:
                tau = rng.uniform(0.38, 0.46) if is_loop_ch else rng.uniform(0.38, 0.47)
                arr = _catmull_rom_tension(raw_pts, samples_per_seg=4, tau=tau)
            else:
                arr = raw_pts.copy()
                if len(arr) == 2:
                    t = np.linspace(0.0, 1.0, 5)[:, None]
                    arr = (1.0 - t) * arr[0] + t * arr[1]

            q = np.column_stack([arr[:, 0] * scale_w, arr[:, 1] * scale_h])

            # v14 黄金平衡自然圆算子（端正微变，零凹瘪零过歪）
            if is_loop_ch and len(q) >= 6:
                span_qx = float(q[:, 0].max() - q[:, 0].min())
                span_qy = float(q[:, 1].max() - q[:, 1].min())
                if span_qx > scale_w * 0.14 and span_qy > scale_h * 0.14:
                    if is_closed_ch:
                        lo_str, hi_str = 0.78, 0.98
                    elif ch in ("8", "B", "R", "S", "3", "5"):
                        lo_str, hi_str = 0.40, 0.60
                    else:
                        lo_str, hi_str = 0.55, 0.75
                    q = _deround_loop_stroke(
                        q, scale_w, scale_h, rng,
                        is_closed_loop=is_closed_ch,
                        strength=rng.uniform(lo_str, hi_str),
                    )

            # 仅对悬浮横杠做极克制独立微偏；主连笔/接缝笔严格跟随字级变换！
            if is_free_bar:
                q[:, 0] += rng.uniform(-0.015, 0.015) * scale_w
                q[:, 1] += rng.uniform(-0.016, 0.016) * scale_h
            chord = q[-1] - q[0]
            clen = float(np.hypot(chord[0], chord[1]))
            if clen > scale_h * 0.22 and (not is_loop_ch) and (not is_free_bar):
                perp = np.array([-chord[1] / clen, chord[0] / clen])
                t_u = np.linspace(0.0, 1.0, len(q))
                amp = clen * rng.uniform(0.012, 0.028) * rng.choice([-1.0, 1.0])
                q = q + (np.sin(math.pi * t_u) * amp)[:, None] * perp[None, :]
            raw_scaled.append((stype, q, False))

        # 统一绕字形中心施加字级缩放/旋转/倾斜（零接缝裂口！）
        all_pre = np.vstack([q for _, q, _ in raw_scaled])
        gc = all_pre.mean(axis=0)
        scaled_all: List[Tuple[str, np.ndarray]] = []
        for stype, q, is_dot in raw_scaled:
            qq = q if is_dot else ((q - gc) * g_scale_jit @ R_gs.T + gc)
            qq[:, 0] += slant * qq[:, 1]
            qq = qq @ R_g.T @ R_char.T
            scaled_all.append((stype, qq))

        merged = np.vstack([q for _, q in scaled_all])
        x0_l = float(merged[:, 0].min())
        x1_l = float(merged[:, 0].max())
        vis_w = max(0.0, x1_l - x0_l)

        # v15 bigram 字距微调（仅对紧贴字母对生效，不影响 `/` 显式留白！）
        kern_x = 0.0
        if prev_is_latin and prev_ch and ch != "/" and prev_ch != "/":
            pair = (prev_ch.lower(), ch.lower())
            if pair in _LATIN_KERNING_TIGHT:
                kern_x = -char_h_mm * rng.uniform(0.022, 0.040)
            elif pair in _LATIN_KERNING_LOOSE:
                kern_x = char_h_mm * rng.uniform(0.022, 0.042)

        lead_pad = (char_h_mm * 0.10) if ch == "/" else kern_x
        segs: List[Tuple[str, np.ndarray]] = []
        for stype, q in scaled_all:
            qq = q.copy()
            qq[:, 0] = qq[:, 0] - x0_l + cur_x + lead_pad
            qq[:, 1] = qq[:, 1] + y_base_off
            segs.append((stype, qq))

        if ch == "/":
            track = lead_pad + char_h_mm * rng.uniform(0.10, 0.13)
        elif ch in "0123456789":
            track = kern_x + char_h_mm * rng.uniform(0.092, 0.132)
        elif ch in _TIGHT_AFTER_LATIN:
            track = kern_x + char_h_mm * rng.uniform(0.048, 0.090)
        elif prev_is_latin:
            track = kern_x + char_h_mm * rng.uniform(0.068, 0.118)
        else:
            track = char_h_mm * rng.uniform(0.072, 0.120)
        return segs, max(char_h_mm * 0.16, vis_w + max(char_h_mm * 0.028, track))

    # 罕见 ASCII 符号兜底（Hershey futural）
    hf = ssf._get_hershey("futural")
    h_strokes = list(hf.strokes_for_text(ch))
    if not h_strokes:
        return [], char_h_mm * 0.30
    scale_fb = (cap_ratio * char_h_mm) / 0.750
    xmin_raw = min(float(pt[0]) for st in h_strokes for pt in st)
    segs_fb: List[Tuple[str, np.ndarray]] = []
    all_fb = []
    for st in h_strokes:
        if len(st) < 2:
            continue
        q = np.asarray(st, dtype=float).copy()
        q[:, 0] = (q[:, 0] - xmin_raw) * scale_fb
        q[:, 1] = (q[:, 1] - 0.250) * scale_fb
        q[:, 0] += slant * q[:, 1]
        q = q @ R_char.T
        all_fb.append(q)
    if not all_fb:
        return [], char_h_mm * 0.30
    merged_fb = np.vstack(all_fb)
    x0_l, x1_l = float(merged_fb[:, 0].min()), float(merged_fb[:, 0].max())
    for q in all_fb:
        q[:, 0] = q[:, 0] - x0_l + cur_x
        q[:, 1] = q[:, 1] + y_base_off
        segs_fb.append(("med", q))
    return segs_fb, max(char_h_mm * 0.22, (x1_l - x0_l) + char_h_mm * 0.08)


# ==============================================================================
# 主排版接口：任意中英文多行文本 → 3D 连笔呼吸序列
# ==============================================================================
def text_to_human_breaths(
    text: str,
    x_start: float = 25.0,
    y_baseline: float = 145.0,
    char_h_mm: float = 8.5,
    line_spacing_mm: Optional[float] = None,
    max_width_mm: float = 165.0,
    ligature_rate: Optional[float] = None,
    seed: int = 42,
    use_custom_glyphs: bool = False,
    style: str = "xingkai",
) -> Tuple[List[Breath], dict]:
    """
    将任意中英文多行文本转换为【真人手写 3D 连笔呼吸序列 (Breaths)】：
      - style: 'xingkai'（默认端正硬笔行楷） | 'xingshu'（灵动行书） | 'neat'（工整清秀）
      - ligature_rate: 传入 None 时按 style 默认值 (xingkai=0.42, xingshu=0.62, neat=0.0)
      - use_custom_glyphs: 默认 False（统一 MMH 骨架避免风格断层），可显式开启
    """
    style_key = style if style in STYLE_PRESETS else "xingkai"
    preset = STYLE_PRESETS[style_key]
    eff_lig = float(preset["ligature_rate"]) if ligature_rate is None else max(0.0, min(1.0, float(ligature_rate)))

    rng = random.Random(seed)
    hanzi_db = ssf._load_hanzi_db()
    line_step = float(line_spacing_mm) if line_spacing_mm is not None else (char_h_mm * 1.55)

    custom_glyphs = {}
    if use_custom_glyphs:
        try:
            import xingshu_signatures as xs
            custom_glyphs = xs.XINGSHU_GLYPHS
        except Exception:
            custom_glyphs = {}

    breaths: List[Breath] = []
    cur_x = float(x_start)
    cur_y_line = float(y_baseline)
    char_count = 0
    line_idx = 0
    lig_count = 0
    missing_chars: List[str] = []

    wave_phase = rng.uniform(0.0, 6.28)
    wave_freq = rng.uniform(0.28, 0.42)
    drift_y = 0.0
    prev_rot_deg = 0.0
    idx_in_line = 0
    idx_in_clause = 0
    prev_ch = ""
    seen_counts: Dict[str, int] = {}
    prev_is_latin = False
    cur_latin_slant = float(preset["latin_slant_deg"])
    latin_word_y = 0.0
    is_user_cn = bool(preset.get("user_cn_dna", False))
    k_lo_p, k_hi_p = preset["kant_range"]
    cur_kant_deg = 0.5 * (float(k_lo_p) + float(k_hi_p))

    def _line_has_cjk(pos: int) -> bool:
        end_nl = text.find("\n", pos)
        seg = text[pos:] if end_nl < 0 else text[pos:end_nl]
        return any(c in hanzi_db for c in seg)

    cur_line_has_cjk = _line_has_cjk(0)

    def _new_line(jitter_x: float = 0.6, next_pos: int = 0):
        nonlocal cur_x, cur_y_line, wave_phase, wave_freq, drift_y, prev_rot_deg, idx_in_line, idx_in_clause, prev_is_latin, cur_latin_slant, latin_word_y, cur_line_has_cjk, cur_kant_deg, line_idx
        cur_x = float(x_start) + rng.uniform(-jitter_x * 0.85, jitter_x)
        cur_y_line -= line_step
        line_idx += 1
        wave_phase = rng.uniform(0.0, 6.28)
        wave_freq = rng.uniform(0.28, 0.42)
        drift_y = 0.0
        prev_rot_deg = 0.0
        idx_in_line = 0
        idx_in_clause = 0
        prev_is_latin = False
        cur_latin_slant = float(preset["latin_slant_deg"])
        latin_word_y = 0.0
        cur_line_has_cjk = _line_has_cjk(next_pos)
        cur_kant_deg = 0.5 * (float(k_lo_p) + float(k_hi_p))

    for ci_txt, ch in enumerate(text):
        if ch == "\r":
            continue
        if ch == "\n":
            _new_line(0.7, ci_txt + 1)
            prev_ch = ""
            continue
        if ch == " ":
            next_ch = text[ci_txt + 1] if (ci_txt + 1 < len(text)) else ""
            next_is_latin = bool(next_ch and (33 <= ord(next_ch) <= 126))
            if prev_is_latin and next_is_latin:
                cur_x += char_h_mm * 0.30
            elif next_is_latin or prev_is_latin:
                cur_x += char_h_mm * 0.24
            else:
                cur_x += char_h_mm * 0.40
            prev_ch = " "
            latin_word_y = 0.0
            continue
        if ch == "\t":
            cur_x += char_h_mm * 1.4
            prev_ch = "\t"
            latin_word_y = 0.0
            continue

        # 自动换行（预估下一个字符宽度，标点尽量不落行首孤悬除非极窄）
        is_cjk_punct = ch in "，。、；：！？）。”」》"
        est_w = char_h_mm * (0.48 if is_cjk_punct else (0.55 if ord(ch) < 128 else 0.90))
        if idx_in_line > 0 and (not is_cjk_punct) and (cur_x + est_w > x_start + max_width_mm):
            _new_line(0.6, ci_txt)

        # 有界整行行气波浪 + 相关联倾角（总上下起伏严格钳制 <= ±0.50mm）
        d_clamp = float(preset["drift_clamp"])
        drift_y = max(-d_clamp, min(d_clamp, 0.72 * drift_y + rng.uniform(-0.10, 0.10)))
        y_wave = math.sin(idx_in_line * wave_freq + wave_phase) * (char_h_mm * float(preset["wave_amp"])) + drift_y
        y_wave = max(-0.50, min(0.50, y_wave))

        rot_clamp = float(preset["char_rot_clamp"])
        rot_step = float(preset["char_rot_step"])
        char_rot_deg = max(-rot_clamp, min(rot_clamp, 0.52 * prev_rot_deg + rng.uniform(-rot_step, rot_step)))
        prev_rot_deg = char_rot_deg

        # 古诗句读韵律微呼吸：句首略微提气舒展 (1.03×)，句中随诗行轻柔起伏
        clause_mul = 1.03 if (idx_in_clause == 0 and ch in hanzi_db) else (
            1.0 + 0.022 * math.sin(idx_in_clause * 1.15 + wave_phase * 0.5) if ch in hanzi_db else 1.0
        )

        # 重复字符防复刻（相邻如 处处/慢慢，或同篇再次出现）
        occ = seen_counts.get(ch, 0)
        seen_counts[ch] = occ + 1
        is_adj_dup = (ch == prev_ch) and (ch.strip() != "")
        dup_size_mul = 1.0
        dup_kant_off = 0.0
        dup_y_off = 0.0
        dup_skip_lig_idx = -1
        if is_adj_dup:
            dup_size_mul = rng.uniform(0.92, 0.97)
            dup_kant_off = rng.choice([-1.5, 1.5]) * rng.uniform(0.75, 1.10)
            dup_y_off = -0.022 * char_h_mm
            dup_skip_lig_idx = rng.randint(0, 3)
        elif occ >= 1 and ch in hanzi_db:
            dup_size_mul = rng.uniform(0.96, 1.04)
            dup_kant_off = rng.uniform(-1.1, 1.1)

        y_char = cur_y_line + y_wave + dup_y_off
        ca, sa = math.cos(math.radians(char_rot_deg)), math.sin(math.radians(char_rot_deg))
        R_char = np.array([[ca, -sa], [sa, ca]])

        # A) 可选自定义精修字库（默认关闭）
        if ch in custom_glyphs:
            scale_c = 112.0 / (char_h_mm * dup_size_mul * rng.uniform(0.97, 1.03))
            raw_c: List[AnnotatedBreath] = []
            c_pts_all = []
            for segs in custom_glyphs[ch]:
                b = AnnotatedBreath()
                for stype, ctrl_px in segs:
                    arr = np.asarray(ctrl_px, dtype=float)
                    bx = (arr[:, 0] - 50.0) / scale_c
                    by = -(arr[:, 1] - 62.0) / scale_c
                    pts = _catmull_rom(np.column_stack([bx, by]), samples_per_seg=5) @ R_char.T
                    b.append_seg(stype, pts, {"char": ch, "kind": "custom", "char_idx": char_count, "line_idx": line_idx})
                    c_pts_all.append(pts)
                    if stype == "qiansi":
                        lig_count += 1
                raw_c.append(b)
            all_c = np.vstack(c_pts_all)
            min_cx, max_cx = float(all_c[:, 0].min()), float(all_c[:, 0].max())
            min_cy, max_cy = float(all_c[:, 1].min()), float(all_c[:, 1].max())
            y_off_c = (char_h_mm - (max_cy - min_cy)) * 0.48
            for b in raw_c:
                pb = AnnotatedBreath()
                for (stype, pts), meta in zip(b, b.seg_meta):
                    q = pts.copy()
                    q[:, 0] = q[:, 0] - min_cx + cur_x
                    q[:, 1] = q[:, 1] - min_cy + y_char + y_off_c
                    pb.append_seg(stype, q, meta)
                breaths.append(pb)
            cur_x += max(char_h_mm * 0.72, (max_cx - min_cx) + char_h_mm * rng.uniform(0.14, 0.21))
            char_count += 1
            idx_in_line += 1
            prev_ch = ch
            prev_is_latin = False
            continue

        # B) 9,574 汉字通用真人硬笔行楷引擎（统一 MMH 1024 em-box！）
        if ch in hanzi_db:
            meds = hanzi_db[ch]
            n_st = len(meds)
            # 轻度复杂度补偿（不再双重缩扁 口/日/心/一！）；user_cn 保留更生动的高低错落（光 偏小居高，月/明 瘦长下探）
            if is_user_cn:
                if n_st <= 4:
                    comp_s = 0.88
                elif n_st <= 6:
                    comp_s = 0.94
                elif n_st >= 11:
                    comp_s = 1.05
                else:
                    comp_s = 1.00
            elif n_st <= 2:
                comp_s = 0.94
            elif n_st <= 5:
                comp_s = 0.97
            elif n_st >= 12:
                comp_s = 1.04
            else:
                comp_s = 1.00
            h_eff = char_h_mm * comp_s * clause_mul * dup_size_mul * rng.uniform(0.96, 1.04)

            # 统一除以 1024.0 保留 MMH 原始视觉字面框比例
            raw_mm: List[np.ndarray] = []
            valid_stroke_indices: List[int] = []
            for mi, m in enumerate(meds):
                if len(m) < 2:
                    continue
                arr = np.asarray(m, dtype=float)
                if arr.max() > 2.0:
                    arr = arr / 1024.0
                raw_mm.append(arr * h_eff)
                valid_stroke_indices.append(mi)

            kant_ovr = None
            if is_user_cn:
                k_ar = float(preset.get("kant_ar1", 0.42))
                cur_kant_deg = k_ar * cur_kant_deg + (1.0 - k_ar) * rng.uniform(k_lo_p, k_hi_p)
                kant_ovr = cur_kant_deg

            morphed, boxes, lr_split, xz_idx = _morph_hanzi_strokes_v8(
                raw_mm, h_eff, rng, preset, kant_offset_deg=dup_kant_off, kant_override_deg=kant_ovr
            )
            if not morphed:
                cur_x += char_h_mm * 0.75
                continue

            # 统一 em-box 垂直锚定：y=0 → y_char + 0.12*char_h_mm（cy≈408 → 行中线 0.52*h）
            # 仅对跨出 em-box 极端的字做轻微垂直保护
            all_m = np.vstack(morphed)
            min_x, max_x = float(all_m[:, 0].min()), float(all_m[:, 0].max())
            vis_w = max_x - min_x
            cx_m = 0.5 * (min_x + max_x)
            cy_m = 0.40 * h_eff  # MMH optical midline
            y_anchor = y_char + 0.12 * char_h_mm + 0.5 * (char_h_mm - h_eff)

            # 中英文切换轻微呼吸留白
            if prev_is_latin:
                cur_x += char_h_mm * 0.08

            placed: List[np.ndarray] = []
            for p in morphed:
                q = (p - np.array([cx_m, cy_m])) @ R_char.T + np.array([cx_m, cy_m])
                q[:, 0] = q[:, 0] - min_x + cur_x
                q[:, 1] = q[:, 1] + y_anchor
                placed.append(q)

            # 在最终放置坐标刷新围框（用于精确 qiansi 避框检测）
            placed_boxes = _detect_box_regions(placed, h_eff)
            placed_lr = _detect_lr_split(placed, h_eff)

            # 读取 MakeMeAHanzi 真实轮廓宽度曲线（零 Z 成本，仅驱动进给速度 F 顿挫！）
            w_profiles = bd.get_hanzi_contour_width_profiles(ch, n_samples=16)

            # 找全字唯一最长主横（用于 横轻竖重 中的定海主横）
            hero_h_idx = -1
            best_hl = h_eff * 0.56
            for si_h, ph in enumerate(placed):
                vh = ph[-1] - ph[0]
                lh = _poly_len(ph)
                ch_h = float(np.hypot(vh[0], vh[1]))
                if lh / max(ch_h, 1e-4) <= 1.20 and (-18.0 <= _ang_deg(vh) <= 26.0) and lh > best_hl:
                    best_hl, hero_h_idx = lh, si_h

            st_pairs = [
                _classify_stroke_with_meta(si, p, placed, placed_boxes, xz_idx, h_eff, hero_horiz_idx=hero_h_idx)
                for si, p in enumerate(placed)
            ]
            stypes = [st for st, _ in st_pairs]
            st_extras = [ex for _, ex in st_pairs]

            char_lig_cap = min(3, max(1, len(placed) // 4))
            char_ligs = 0
            chain_len = 0
            cur_breath = AnnotatedBreath()

            for si, (p, stype, extra_m) in enumerate(zip(placed, stypes, st_extras)):
                orig_mi = valid_stroke_indices[si]
                wp = w_profiles[orig_mi] if (w_profiles and orig_mi < len(w_profiles)) else None
                seg_meta = {"char": ch, "kind": "hanzi", "w_prof": wp, "stroke_idx": si, "char_idx": char_count, "line_idx": line_idx}
                if is_user_cn:
                    seg_meta["style"] = "user_cn"
                if extra_m:
                    seg_meta.update(extra_m)
                if cur_breath:
                    force_skip = (is_adj_dup and si == dup_skip_lig_idx)
                    arc = _try_build_qiansi(
                        prev_idx=si - 1,
                        next_idx=si,
                        prev_stype=stypes[si - 1],
                        all_strokes=placed,
                        boxes=placed_boxes,
                        lr_split=placed_lr,
                        h_eff=h_eff,
                        rng=rng,
                        lig_rate=eff_lig,
                        preset=preset,
                        chain_len=chain_len,
                        char_ligs=char_ligs,
                        char_lig_cap=char_lig_cap,
                        xuanzhen_idx=xz_idx,
                        force_skip=force_skip,
                    )
                    if arc is not None:
                        cur_breath.append_seg("qiansi", arc, {"char": ch, "kind": "qiansi", "char_idx": char_count, "line_idx": line_idx})
                        cur_breath.append_seg(stype, p, seg_meta)
                        lig_count += 1
                        char_ligs += 1
                        chain_len += 1
                        continue
                    breaths.append(cur_breath)
                cur_breath = AnnotatedBreath()
                cur_breath.append_seg(stype, p, seg_meta)
                chain_len = 0

            if cur_breath:
                breaths.append(cur_breath)

            # 光学比例字距（窄字紧凑，宽捺/走字适度收拢避免与下字脱节）
            if ch == "一":
                cur_x += max(char_h_mm * 0.78, vis_w + char_h_mm * 0.14)
            elif ch in _SLIM_CHARS:
                cur_x += max(char_h_mm * 0.58, vis_w + char_h_mm * rng.uniform(0.11, 0.15))
            elif ch in _WIDE_RIGHT_SWEEP_CHARS or any(st == "swell" for st in stypes):
                cur_x += max(char_h_mm * 0.62, vis_w + char_h_mm * rng.uniform(0.11, 0.16))
            else:
                cur_x += max(char_h_mm * 0.58, vis_w + char_h_mm * rng.uniform(0.12, 0.17))

            char_count += 1
            idx_in_line += 1
            idx_in_clause += 1
            prev_ch = ch
            prev_is_latin = False
            continue

        # C) 原生统一风格中文标点
        punct_res = _render_native_cjk_punct(ch, cur_x, y_char, char_h_mm, rng, R_char)
        if punct_res is not None:
            p_segs, p_adv = punct_res
            # 紧接前字右侧略收半步，视觉更连贯；逗号/句号后自然换气微停顿（契合古诗节奏！）
            if ch in "，。、" and idx_in_line > 0:
                cur_x -= char_h_mm * 0.06
                for stype, qp in p_segs:
                    qp[:, 0] -= char_h_mm * 0.06
                    breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "punct", "char_idx": char_count, "line_idx": line_idx}]))
            else:
                for stype, qp in p_segs:
                    breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "punct", "char_idx": char_count, "line_idx": line_idx}]))
            clause_pause = char_h_mm * 0.10 if ch in "，；" else (char_h_mm * 0.05 if ch in "、。" else 0.0)
            cur_x += p_adv + clause_pause
            char_count += 1
            idx_in_line += 1
            if ch in "，。！？；":
                idx_in_clause = 0
            else:
                idx_in_clause += 1
            prev_ch = ch
            prev_is_latin = False
            continue

        # D) ASCII 英文 / 数字 / 符号（v15：一笔回锋 + 词级 AR(1) 腕弧 + bigram 字距 + 混排光学对齐！）
        if 33 <= ord(ch) <= 126:
            if (not prev_is_latin) and idx_in_line > 0 and prev_ch != " ":
                cur_x += char_h_mm * 0.07
                cur_latin_slant = float(preset["latin_slant_deg"]) + rng.uniform(-2.0, 2.2)
                latin_word_y = 0.0
            elif prev_is_latin:
                cur_latin_slant = 0.15 * cur_latin_slant + 0.85 * (float(preset["latin_slant_deg"]) + rng.uniform(-3.0, 3.4))
                w_lim = 0.055 * char_h_mm
                latin_word_y = max(-w_lim, min(w_lim, 0.65 * latin_word_y + rng.uniform(-0.024, 0.024) * char_h_mm))
            else:
                cur_latin_slant = float(preset["latin_slant_deg"]) + rng.uniform(-2.0, 2.2)
                latin_word_y = 0.0
            dup_mode = 1 if (is_adj_dup or (occ >= 1 and ch.isalnum())) else 0
            l_segs, l_adv = _render_latin_digit(
                ch, cur_x, y_char, char_h_mm, rng, preset, R_char,
                prev_is_latin=prev_is_latin, latin_slant_deg=cur_latin_slant, dup_mode=dup_mode,
                prev_ch=prev_ch, word_y_off=latin_word_y, is_mixed_line=cur_line_has_cjk,
            )
            for stype, qp in l_segs:
                breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "latin", "char_idx": char_count, "line_idx": line_idx}]))
            cur_x += l_adv
            char_count += 1
            idx_in_line += 1
            if ch in ",.!?;:":
                idx_in_clause = 0
            else:
                idx_in_clause += 1
            prev_ch = ch
            prev_is_latin = True
            continue

        # E) 其他少见符号兜底（经 ssf neat 比例缩放，不崩溃）
        sym_polys, sym_adv = ssf.render_single_stroke_char(ch, cur_x, y_char + 0.10 * char_h_mm, char_h_mm * 0.85, rng=random.Random(0), humanize=0.0, preset_name="neat")
        if sym_polys:
            for p in sym_polys:
                if len(p) >= 2:
                    breaths.append(AnnotatedBreath([("med", p)], [{"char": ch, "kind": "sym", "char_idx": char_count, "line_idx": line_idx}]))
            cur_x += max(char_h_mm * 0.40, sym_adv)
            char_count += 1
            idx_in_line += 1
            prev_ch = ch
            prev_is_latin = False
        else:
            missing_chars.append(ch)
            cur_x += char_h_mm * 0.45

    return breaths, {
        "chars": char_count,
        "breaths": len(breaths),
        "ligatures": lig_count,
        "style": style_key,
        "ligature_rate": eff_lig,
        "missing": missing_chars,
    }


# ==============================================================================
# Marlin Z-jerk 安全量化 3D G-code 编译器（完整保留 live profile 与零翘尾卸弹簧）
# ==============================================================================
def _quantized_ramp_z(z0: float, z1: float, frac: float, steps: int = 3) -> float:
    """将单调出锋抬升量化为 <= steps 级阶梯，避免 Z_jerk=0.30 微步抖动。"""
    t = max(0.0, min(1.0, frac))
    if steps <= 1:
        return z1 if t >= 0.5 else z0
    if steps == 2:
        if t < 0.45:
            return z0 + 0.50 * (z1 - z0)
        return z1
    # 3 级单调非线性阶梯（平滑加速离开纸面）
    if t < 0.34:
        return z0 + 0.30 * (z1 - z0)
    if t < 0.70:
        return z0 + 0.65 * (z1 - z0)
    return z1


def breaths_to_gcode(
    breaths: Sequence[Breath],
    z_touch_override: Optional[float] = None,
    profile: Optional[dict] = None,
    park_xy: Tuple[float, float] = (20.0, 200.0),
    end_z: float = 10.0,
    include_wrapper: bool = True,
    cold_start: Optional[bool] = None,
) -> List[str]:
    """
    将 3D 呼吸序列编译为【零翘尾 + 粗细游丝 + Z-jerk 安全量化 + 轮廓宽变速 + 床面补偿】G-code。
    """
    prof = profile if profile is not None else bd.load_brush_profile()
    bp = prof["bed_plane"]
    gp = prof["gel_pen_pressure"]
    uh = prof["zero_hook_unload"]
    cs = prof.get("calligraphy_style") or {}

    ref_x = float(bp["ref_x"])
    ref_y = float(bp["ref_y"])
    z_touch_ref = float(z_touch_override) if z_touch_override is not None else float(bp["z_touch_ref"])
    sx_slope = float(bp["slope_x_per_mm"])
    sy_slope = float(bp["slope_y_per_mm"])
    plane_on = bool(bp.get("enabled", True))

    z_min = float(gp["z_min_clamp"])
    z_lift_clear = float(gp["z_lift_clear"])
    z_speed = float(gp["feed_z"])
    travel_speed = float(gp["feed_travel"])
    z_q_off = float(gp["z_qiansi_offset"])
    z_l_off = float(gp["z_light_offset"])
    z_m_off = float(gp["z_med_offset"])
    z_h_off = float(gp["z_heavy_offset"])
    z_s_off = float(gp["z_swell_offset"])
    z_e_off = float(gp["z_exit_offset"])
    f_h = float(gp["feed_heavy"])
    f_m = float(gp["feed_med"])
    f_l = float(gp.get("feed_light", f_m * 1.45))
    f_q = float(gp["feed_qiansi"])
    f_e = float(gp["feed_exit"])
    body_step = max(0.45, float(cs.get("resample_mm", 0.65)))
    sync_m400 = bool(uh.get("sync_m400", True))

    def _zt(x: float, y: float) -> float:
        if not plane_on:
            return z_touch_ref
        return z_touch_ref + sx_slope * (x - ref_x) + sy_slope * (y - ref_y)

    def _seg_z_levels(zt: float) -> Tuple[float, float, float, float, float, float]:
        return (
            max(z_min, zt + z_q_off),
            max(z_min, zt + z_l_off),
            max(z_min, zt + z_m_off),
            max(z_min, zt + z_h_off),
            max(z_min, zt + z_s_off),
            max(z_min, zt + z_e_off),
        )

    def _z_at(
        stype: str,
        u: float,
        zt: float,
        seg_len_mm: float,
        hook_u: Optional[float] = None,
        corner_u: float = 0.45,
        is_user_cn_st: bool = False,
    ) -> float:
        z_q, z_l, z_m, z_h, z_s, z_e = _seg_z_levels(zt)
        if stype == "qiansi":
            return z_q
        if stype == "light":
            return z_m if is_user_cn_st else z_l
        if stype == "med":
            return z_m
        if stype == "heavy":
            return z_h
        if stype == "fold":
            # 横轻 → 折角前重顿 (corner_u - 0.08) → 竖重 → 可选钩尖收轻 (z_q)！仅 1~2 次 Z 跳变！
            if u < max(0.12, corner_u - 0.08):
                return z_m if is_user_cn_st else z_l
            if hook_u is not None and u >= hook_u:
                return max(z_min, min(z_q, z_e))
            return z_h
        if stype == "hook":
            hu = hook_u if hook_u is not None else 0.88
            if u < hu:
                return z_h
            z_hook_end = max(z_min, min(z_q, z_e))
            return z_hook_end
        if stype == "taper":
            if is_user_cn_st:
                # user_cn 硬笔果断：重根延至 0.34，中长撇尾亦止于 z_q 保持实墨利落不飘虚！
                if u < 0.34:
                    return z_h
                if u < 0.78:
                    return z_m
                return max(z_min, min(z_q, z_e)) if seg_len_mm < 4.8 else z_e
            # v10 真·粗细渐收：粗根 (u<0.26 heavy) → 轻灵中锋 (0.26..0.70 light) → 锐锋抬出（短撇止于 z_q 防飞空！）
            if u < 0.26:
                return z_h
            if u < 0.70:
                return z_l
            return max(z_min, min(z_q, z_e)) if seg_len_mm < 2.6 else z_e
        if stype == "swell":
            # v10 波捺：轻入 (u<0.26) → 重腹压深 (0.26..0.72) → 轻快收锋（仅 2 次量化跳变！）
            if u < 0.26:
                return z_l
            if u < 0.72:
                return z_s
            return max(z_min, min(z_q, z_e)) if seg_len_mm < 2.6 else z_e
        return z_m

    def _target_f(
        stype: str,
        u: float,
        w_u: Optional[float],
        near_corner: bool,
        hook_u: Optional[float] = None,
        corner_u: float = 0.45,
        kind: str = "",
        dx: float = 0.0,
        dy: float = 0.0,
        is_open_latin: bool = True,
    ) -> float:
        if stype == "qiansi":
            return f_q
        # v15 拉丁/数字零 Z 抖动方向性速度-墨重映射（绝不改动汉字 F！）
        if kind == "latin":
            if stype == "light":
                f_base = f_l * (0.96 + 0.14 * math.sin(math.pi * u))
                return max(420.0, min(f_q, f_base))
            if stype == "heavy":
                # 主竖 heavy 基准取 ~600mm/min（非汉字 280！），下行顿压至 >=420 浓实，上行/拱顶轻快至 ~820~980！
                f_base = max(560.0, f_m * 0.68)
                f_dir = _latin_dir_feed_factor(dx, dy, u, is_open=is_open_latin, is_heavy=True)
                return max(420.0, min(f_q, f_base * f_dir))
            # med（弧环 / 对角笔）：下行 0.62× ≈ 545，上行 1.18× ≈ 1040！
            f_dir = _latin_dir_feed_factor(dx, dy, u, is_open=is_open_latin, is_heavy=False)
            return max(420.0, min(f_q, f_m * f_dir))
        if stype == "light":
            f_base = f_l * (0.95 + 0.12 * math.sin(math.pi * u))
        elif stype == "heavy":
            f_base = f_h * (0.94 + 0.16 * math.sin(math.pi * u))
        elif stype == "med":
            f_base = f_m * (0.92 + 0.16 * math.sin(math.pi * u))
        elif stype == "fold":
            if u < max(0.12, corner_u - 0.10):
                f_base = f_l
            elif u <= min(0.88, corner_u + 0.10):
                f_base = f_h * 0.88  # 折角重顿停蓄
            elif hook_u is not None and u >= hook_u:
                f_base = min(f_q, max(f_l, f_e * 0.72))
            else:
                f_base = f_h * 1.06
        elif stype == "hook":
            hu = hook_u if hook_u is not None else 0.88
            if u < hu:
                f_base = f_h * 1.08
            else:
                t_hk = (u - hu) / max(1e-4, 1.0 - hu)
                f_base = f_h + (min(f_q, f_e * 0.78) - f_h) * t_hk
        elif stype == "taper":
            if u < 0.26:
                f_base = f_h * 1.08
            elif u < 0.70:
                f_base = f_h + (f_l - f_h) * ((u - 0.26) / 0.44)
            else:
                f_base = f_l + (min(f_q, f_e * 0.85) - f_l) * ((u - 0.70) / 0.30)
        elif stype == "swell":
            if u < 0.26:
                f_base = f_l - (f_l - f_h * 0.82) * (u / 0.26)
            elif u < 0.72:
                f_base = f_h * 0.82  # 最慢浓墨重腹 (~262 mm/min)
            else:
                f_base = f_h * 0.82 + (min(f_q, f_e * 0.85) - f_h * 0.82) * ((u - 0.72) / 0.28)
        else:
            f_base = f_m
        # MakeMeAHanzi 轮廓宽度微调进给（限幅 <=1.08× 保轻笔连续不虚断）
        if w_u is not None and stype in ("heavy", "med", "light", "hook", "fold"):
            f_base *= (1.08 - 0.30 * max(0.0, min(1.0, float(w_u))))
        # 起笔微顿（前 18% 弧长温和降速至 0.86×）
        if u < 0.18 and stype in ("heavy", "med", "light", "hook", "fold", "taper"):
            f_base *= (0.86 + 0.14 * (u / 0.18))
        if near_corner and stype != "qiansi":
            f_base *= 0.82
        return max(200.0, min(f_q, f_base))

    def _slew_f(target: float, prev: float, max_accel: float = 650.0, max_decel: float = 950.0) -> float:
        if prev <= 0.0:
            return target
        diff = target - prev
        if diff > max_accel:
            return prev + max_accel
        if diff < -max_decel:
            return prev - max_decel
        return target

    lines: List[str] = []
    if include_wrapper:
        lines.extend([
            f"; Human-Like 3D Handwriting Engine v15 (Profile={prof.get('version', 'live')} | Z_ref={z_touch_ref:.3f})",
            "G21", "G90", "M211 S0", "M201 X1000 Y800 Z150",
            "G0 Z8.00 F960",
        ])
        if sync_m400:
            lines.append("M400")

    first_breath_done = (False if cold_start is None else (not cold_start))
    for b in breaths:
        if not b:
            continue
        is_cold_start = not first_breath_done
        first_breath_done = True
        seg_metas = getattr(b, "seg_meta", None) or [{} for _ in b]
        # 按整口气质心计算一次床面基准（避免笔内触发床面斜率微 Z 指令！）
        all_bp = np.vstack([pts for _, pts in b if len(pts) >= 1])
        zt_breath = _zt(float(all_bp[:, 0].mean()), float(all_bp[:, 1].mean()))

        p0 = b[0][1][0]
        sx, sy = float(p0[0]), float(p0[1])
        first_len = _poly_len(b[0][1])
        m0 = seg_metas[0] if isinstance(seg_metas[0], dict) else {}
        first_hu = m0.get("hook_u")
        first_cu = float(m0.get("corner_u", 0.45))
        first_z = _z_at(b[0][0], 0.0, zt_breath, first_len, hook_u=first_hu, corner_u=first_cu, is_user_cn_st=(m0.get("style") == "user_cn"))
        # v13 首笔冷启动预润：整笔温和下压 -0.035mm（零额外 mid-stroke Z 抖动，钳制 >= z_min），防空闲后首字母发虚！
        prime_dz = -0.035 if is_cold_start else 0.0
        first_z = max(z_min, first_z + prime_dz)

        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{travel_speed:.0f}")
        if sync_m400:
            lines.append("M400")
        lines.append(f"G1 Z{first_z:.3f} F{z_speed:.0f}")
        if sync_m400:
            lines.append("M400")

        last_z = first_z
        last_pt = (sx, sy)
        prev_pt = (sx, sy)
        last_f = -1.0
        last_stype = b[0][0]
        last_had_hook = first_hu is not None
        cold_seg_count = 0

        for si_b, ((stype, raw_pts), meta) in enumerate(zip(b, seg_metas)):
            if len(raw_pts) < 2:
                continue
            seg_len = _poly_len(raw_pts)
            md = meta if isinstance(meta, dict) else {}
            hook_u = md.get("hook_u")
            corner_u = float(md.get("corner_u", 0.45))
            if stype == "qiansi":
                pts = _resample_simple(raw_pts, step=max(0.55, seg_len / 4.0))
                s_arr = _cum_len(pts)
                s_norm = s_arr / max(float(s_arr[-1]), 1e-4)
                corner_s: List[float] = []
            else:
                pts, s_norm, corner_s = _resample_preserve_corners(raw_pts, step=body_step, angle_thresh_deg=30.0)
                s_arr = s_norm * max(float(_poly_len(pts)), 1e-4)

            w_prof = md.get("w_prof")
            w_src_s = np.linspace(0.0, 1.0, len(w_prof)) if (w_prof is not None and len(w_prof) >= 2) else None
            seg_kind = str(md.get("kind", ""))
            ch_lat = str(md.get("char", ""))
            is_open_lat = (ch_lat not in _CLOSED_LOOP_CHARS)
            is_uc_st = (md.get("style") == "user_cn")

            n = len(pts)
            for k in range(1, n):
                u = float(s_norm[k])
                fx, fy = float(pts[k, 0]), float(pts[k, 1])
                z_tgt = max(z_min, _z_at(stype, u, zt_breath, seg_len, hook_u=hook_u, corner_u=corner_u, is_user_cn_st=is_uc_st) + prime_dz)
                w_u = float(np.interp(u, w_src_s, w_prof)) if w_src_s is not None else None
                sk = float(s_arr[k])
                near_corner = any(abs(sk - cs_mm) <= 0.55 for cs_mm in corner_s)
                seg_dx = fx - float(pts[k - 1, 0])
                seg_dy = fy - float(pts[k - 1, 1])

                f_tgt = _target_f(
                    stype, u, w_u, near_corner, hook_u=hook_u, corner_u=corner_u,
                    kind=seg_kind, dx=seg_dx, dy=seg_dy, is_open_latin=is_open_lat,
                )
                # user_cn 硬笔果断：折角顿笔略沉实，轻横不飘虚
                if is_uc_st:
                    if stype == "light":
                        f_tgt = max(200.0, min(f_tgt, f_m * 1.12))
                    elif near_corner and stype in ("fold", "hook"):
                        f_tgt = max(200.0, f_tgt * 0.88)
                # 首笔前 3 段温和降速 ×0.72 滚珠充分出墨（下限 >=200）
                if is_cold_start and cold_seg_count < 3 and stype != "qiansi":
                    f_tgt = max(200.0, f_tgt * 0.72)
                cold_seg_count += 1
                f_val = _slew_f(f_tgt, last_f, max_accel=650.0, max_decel=950.0)
                if stype == "qiansi" and last_f > 0.0 and k == 1:
                    f_val = _slew_f(f_tgt, last_f, max_accel=1100.0, max_decel=1100.0)
                last_f = f_val

                dz = abs(z_tgt - last_z)
                need_z = (dz >= 0.06) and (
                    stype in ("taper", "swell", "hook", "fold", "qiansi") or (si_b > 0 and k == 1)
                )
                if need_z:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_tgt:.3f} F{f_val:.0f}")
                    last_z = z_tgt
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{f_val:.0f}")
                prev_pt = last_pt
                last_pt = (fx, fy)
                last_stype = stype
                last_had_hook = (hook_u is not None)

        # 回锋卸弹簧零翘尾（taper/swell/hook 或带 hook 的 fold 已抬至 >= z_q 则不触发多余回锋！）
        if uh.get("enabled", True):
            already_lifted = (
                (last_stype in ("taper", "swell", "hook")) or (last_stype == "fold" and last_had_hook)
            ) and (last_z >= zt_breath + z_l_off)
            z_ul = zt_breath + float(uh["unload_z_offset"])
            if (not already_lifted) and (last_z < z_ul - 0.04):
                dx, dy = last_pt[0] - prev_pt[0], last_pt[1] - prev_pt[1]
                L = math.hypot(dx, dy)
                reb = float(uh["rebound_mm"])
                ycancel = float(uh["y_cancel_mm"])
                if L > 1e-4:
                    rx = last_pt[0] - reb * (dx / L)
                    ry = last_pt[1] - reb * (dy / L) + ycancel
                else:
                    rx, ry = last_pt[0], last_pt[1] + ycancel
                lines.append(f"G1 X{rx:.3f} Y{ry:.3f} Z{z_ul:.3f} F{float(uh['unload_feed']):.0f}")

        z_lift = round(_zt(last_pt[0], last_pt[1]) + z_lift_clear, 2)
        if sync_m400:
            lines.append("M400")
        lines.append(f"G0 Z{z_lift:.2f} F{z_speed:.0f}")
        if sync_m400:
            lines.append("M400")

    if include_wrapper:
        lines.extend([
            f"G0 Z{max(8.0, float(end_z)):.2f} F960",
            f"G0 X{park_xy[0]:.2f} Y{park_xy[1]:.2f} F4500",
            "M400",
            "M300 S1400 P100",
        ])
    return lines


# ==============================================================================
# 写实 0.5mm 中性笔高分辨率预览（含 Before/After 对比辅助）
# ==============================================================================
def _plot_breaths_on_ax(ax, breaths: Sequence[Breath], title: str, profile: Optional[dict] = None) -> None:
    """v10 写实预览：按实时 brush_profile.json 的 (Z_off, F) 映射真实轻重粗细与墨色深浅！"""
    prof = profile if profile is not None else bd.load_brush_profile()
    gp = prof["gel_pen_pressure"]
    z_q = float(gp["z_qiansi_offset"])
    z_l = float(gp["z_light_offset"])
    z_m = float(gp["z_med_offset"])
    z_h = float(gp["z_heavy_offset"])
    z_s = float(gp["z_swell_offset"])
    z_span = max(0.12, abs(z_s - z_q))
    f_h = float(gp["feed_heavy"])
    f_m = float(gp["feed_med"])
    f_l = float(gp.get("feed_light", f_m * 1.45))
    f_q = float(gp["feed_qiansi"])

    def _zf_style(z_off: float, feed: float) -> Tuple[float, float]:
        depth = max(0.0, min(1.0, (z_q - z_off) / z_span))
        dwell = max(0.0, min(1.0, (math.log(max(300.0, f_q)) - math.log(max(300.0, feed))) / max(0.3, math.log(f_q / max(300.0, f_h * 0.8)))))
        ink = 0.62 * depth + 0.38 * dwell
        return 0.44 + 2.22 * (ink ** 1.05), 0.24 + 0.74 * (ink ** 0.85)

    ax.set_facecolor("#fbfaf6")
    for b in breaths:
        seg_metas = getattr(b, "seg_meta", None) or [{} for _ in b]
        for (stype, pts), meta in zip(b, seg_metas):
            if len(pts) < 2:
                continue
            c = _resample_simple(pts, step=0.25)
            n = len(c)
            md = meta if isinstance(meta, dict) else {}
            wp = md.get("w_prof")
            w_src = np.linspace(0.0, 1.0, len(wp)) if (wp is not None and len(wp) >= 2) else None
            hook_u = md.get("hook_u")
            corner_u = float(md.get("corner_u", 0.45))
            for i in range(n - 1):
                u = i / max(1, n - 2)
                w_boost = 0.0
                if w_src is not None and stype in ("heavy", "med", "light", "hook", "fold"):
                    w_boost = 0.28 * (float(np.interp(u, w_src, wp)) - 0.35)
                if md.get("kind") == "latin":
                    ch_lat = str(md.get("char", ""))
                    sdx = float(c[i + 1, 0] - c[i, 0])
                    sdy = float(c[i + 1, 1] - c[i, 1])
                    is_open_lat = (ch_lat not in _CLOSED_LOOP_CHARS)
                    if stype == "light":
                        lw, alpha = _zf_style(z_l, f_l * (0.96 + 0.14 * math.sin(math.pi * u)))
                        lw = max(0.70, lw)
                    elif stype == "heavy":
                        f_eff = max(420.0, min(f_q, max(560.0, f_m * 0.68) * _latin_dir_feed_factor(sdx, sdy, u, is_open_lat, True)))
                        lw, alpha = _zf_style(z_h, f_eff)
                        lw = max(1.15, lw * 0.96)
                    else:
                        f_eff = max(420.0, min(f_q, f_m * _latin_dir_feed_factor(sdx, sdy, u, is_open_lat, False)))
                        lw, alpha = _zf_style(z_m, f_eff)
                        lw = max(0.88, lw)
                elif stype == "qiansi":
                    lw, alpha = _zf_style(z_q, f_q)
                elif stype == "light":
                    if md.get("style") == "user_cn":
                        lw, alpha = _zf_style(z_m, min(f_l, f_m * 1.12))
                        lw = max(1.00, lw + w_boost * 0.55)
                    else:
                        lw, alpha = _zf_style(z_l, f_l)
                        lw = max(0.72, lw + w_boost * 0.45)
                elif stype == "med":
                    lw, alpha = _zf_style(z_m, f_m)
                    lw = max(1.05, lw + w_boost * 0.65)
                elif stype == "heavy":
                    lw, alpha = _zf_style(z_h, f_h)
                    lw = max(1.65, lw + w_boost)
                elif stype == "fold":
                    if u < max(0.12, corner_u - 0.08):
                        lw, alpha = _zf_style(z_l, f_l)
                    elif hook_u is not None and u >= hook_u:
                        t = (u - hook_u) / max(1e-4, 1.0 - hook_u)
                        lw0, a0 = _zf_style(z_h, f_h)
                        lwq, aq = _zf_style(z_q, f_q * 0.7)
                        lw, alpha = lw0 + (lwq - lw0) * t, a0 + (aq - a0) * t
                    else:
                        lw, alpha = _zf_style(z_h, f_h * (0.88 if abs(u - corner_u) <= 0.10 else 1.0))
                elif stype == "hook":
                    hu = hook_u if hook_u is not None else 0.88
                    if u < hu:
                        lw, alpha = _zf_style(z_h, f_h)
                        lw = max(1.60, lw + w_boost * 0.8)
                    else:
                        t = (u - hu) / max(1e-4, 1.0 - hu)
                        lw0, a0 = _zf_style(z_h, f_h)
                        lwq, aq = _zf_style(z_q, f_q * 0.75)
                        lw, alpha = lw0 + (lwq - lw0) * t, a0 + (aq - a0) * t
                elif stype == "taper":
                    if md.get("style") == "user_cn":
                        if u < 0.34:
                            lw, alpha = _zf_style(z_h, f_h)
                        elif u < 0.78:
                            t = (u - 0.34) / 0.44
                            lwh, ah = _zf_style(z_h, f_h)
                            lwm, am = _zf_style(z_m, f_m)
                            lw, alpha = lwh + (lwm - lwh) * t, ah + (am - ah) * t
                        else:
                            t = (u - 0.78) / 0.22
                            lwm, am = _zf_style(z_m, f_m)
                            lw, alpha = lwm * (1.0 - 0.38 * t), am * (1.0 - 0.28 * t)
                    elif u < 0.26:
                        lw, alpha = _zf_style(z_h, f_h)
                    elif u < 0.70:
                        t = (u - 0.26) / 0.44
                        lwh, ah = _zf_style(z_h, f_h)
                        lwl, al = _zf_style(z_l, f_l)
                        lw, alpha = lwh + (lwl - lwh) * t, ah + (al - ah) * t
                    else:
                        t = (u - 0.70) / 0.30
                        lwl, al = _zf_style(z_l, f_l)
                        lw, alpha = lwl * (1.0 - 0.55 * t), al * (1.0 - 0.45 * t)
                elif stype == "swell":
                    if u < 0.26:
                        t = u / 0.26
                        lwl, al = _zf_style(z_l, f_l)
                        lws, as_ = _zf_style(z_s, f_h * 0.82)
                        lw, alpha = lwl + (lws - lwl) * t, al + (as_ - al) * t
                    elif u < 0.72:
                        lw, alpha = _zf_style(z_s, f_h * 0.82)
                    else:
                        t = (u - 0.72) / 0.28
                        lws, as_ = _zf_style(z_s, f_h * 0.82)
                        lw, alpha = lws * (1.0 - 0.68 * (t ** 1.2)), as_ * (1.0 - 0.52 * (t ** 1.2))
                else:
                    lw, alpha = _zf_style(z_m, f_m)
                ax.plot(c[i : i + 2, 0], c[i : i + 2, 1], color="#15161c", linewidth=max(0.35, lw), solid_capstyle="round", alpha=max(0.18, min(0.98, alpha)))
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.06)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.25, color="#8a8a80")
    ax.set_title(title, fontsize=10.5, pad=6)


def save_human_preview(
    breaths: Sequence[Breath],
    out_png: str,
    title: str = "Human-Like 3D Handwriting v15 Preview",
    profile: Optional[dict] = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 自适应画幅（单行宽扁 / 多行舒展）
    pts_all = [pts for b in breaths for _, pts in b if len(pts) >= 1]
    if pts_all:
        arr = np.vstack(pts_all)
        span_x = max(20.0, float(arr[:, 0].max() - arr[:, 0].min()))
        span_y = max(12.0, float(arr[:, 1].max() - arr[:, 1].min()))
        fig_w = max(10.0, min(16.0, span_x / 9.0 + 1.5))
        fig_h = max(3.4, min(8.0, fig_w * (span_y / span_x) + 1.1))
    else:
        fig_w, fig_h = 10.0, 3.6

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    if pts_all:
        _plot_breaths_on_ax(ax, breaths, title, profile=profile)
    else:
        ax.set_facecolor("#fbfaf6")
        ax.set_title(title + " (empty)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="通用真人手写 3D 连笔引擎 v15（v10.1 轻重行楷 + 巅峰拟真英文数字：一笔回锋/下行浓重上行轻快/黄金自然圆）")
    ap.add_argument("text", type=str, help="要书写的文字（支持 \\n 换行）")
    ap.add_argument("--size", type=float, default=8.5, help="字高 mm（默认 8.5mm 日常手写尺寸）")
    ap.add_argument("--x", type=float, default=30.0, help="起点 X (mm)")
    ap.add_argument("--y", type=float, default=145.0, help="首行基线 Y (mm)")
    ap.add_argument("--line-spacing", type=float, default=None, help="行距 mm（默认 1.55 × 字高）")
    ap.add_argument("--max-width", type=float, default=160.0, help="最大行宽 (mm)")
    ap.add_argument("--style", type=str, default="xingkai", choices=sorted(STYLE_PRESETS.keys()), help="书写风格: xingkai / xingshu / neat")
    ap.add_argument("--ligature", type=float, default=None, help="覆盖自动游丝连笔概率 0~1（默认随风格）")
    ap.add_argument("--custom-glyphs", action="store_true", help="启用 xingshu_signatures 自定义字形库（默认关闭保持统一）")
    ap.add_argument("--seed", type=int, default=42, help="手写随机种子")
    ap.add_argument("--z-touch", type=float, default=None, help="手动覆盖参考触纸 Z")
    ap.add_argument("--end-z", type=float, default=10.0, help="写完后抬笔安全 Z (mm)")
    ap.add_argument("--park-x", type=float, default=20.0, help="写完后停靠 X (mm)")
    ap.add_argument("--park-y", type=float, default=200.0, help="写完后停靠 Y (mm)")
    ap.add_argument("--preview", type=str, default=None, help="导出预览图 PNG")
    ap.add_argument("-o", "--out", type=str, default=None, help="导出 G-code 文件")
    ap.add_argument("--run", action="store_true", help="直接发送给树莓派写字机书写")
    ap.add_argument("--wifi", type=str, default="192.168.1.107:8888", help="树莓派地址")
    args = ap.parse_args()

    txt = args.text.replace("\\n", "\n")
    breaths, meta = text_to_human_breaths(
        txt,
        x_start=args.x,
        y_baseline=args.y,
        char_h_mm=args.size,
        line_spacing_mm=args.line_spacing,
        max_width_mm=args.max_width,
        ligature_rate=args.ligature,
        seed=args.seed,
        use_custom_glyphs=args.custom_glyphs,
        style=args.style,
    )
    print(
        f"[真人手写 v15:{meta['style']}] 共 {meta['chars']} 字 | {meta['breaths']} 次落笔 | "
        f"自动游丝连笔 {meta['ligatures']} 处 (rate={meta['ligature_rate']:.2f})"
    )
    if meta.get("missing"):
        print(f"[提示] 跳过未收录字符: {''.join(meta['missing'])}")
    if args.preview:
        save_human_preview(
            breaths,
            args.preview,
            title=f"Human-Like 3D v15 ({meta['style']}) | {meta['chars']} chars | {meta['ligatures']} clean qiansi",
        )
        print(f"[预览图] {args.preview}")
    gcode = breaths_to_gcode(
        breaths,
        z_touch_override=args.z_touch,
        park_xy=(args.park_x, args.park_y),
        end_z=args.end_z,
    )
    if args.out:
        Path(args.out).write_text("\n".join(gcode) + "\n", encoding="utf-8")
        print(f"[G-code] {args.out} ({len(gcode)} 行)")
    if args.run:
        import vyper_plotter as vp
        vp.stream_gcode_lines(gcode, port=args.wifi)


if __name__ == "__main__":
    main()
