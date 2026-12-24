#!/usr/bin/env python3
"""
Vyper 写字机 · 通用真人手写 3D 笔锋引擎 v8 (human_handwriting.py)
================================================================
面向 0.5 mm 硬双弹簧中性笔 + Marlin (M205 X7.00 Y7.00 Z0.30) 的通用硬笔行楷/行书引擎：
  1. 解剖级行楷结构塑形（兼容 9,574 汉字统一 MMH 1024 em-box 基准）：
     - 折角保护平滑（30° 阈值，切角分段平滑后精确回接顶点，口/日/目/田 绝不圆钝或裂口）
     - 同字一致连续扛肩剪切（xingkai +5°~7.5° / xingshu +7°~10°），保留平行横画与紧闭转角
     - 真实收腰（围框/日/目/口/田/月 连续梯形微收，不挤压 人/大/天 舒展下盘）
     - 左收右放（自动识别左右结构偏旁，左偏旁紧凑略高、右部舒展稳落）+ 上紧下松 + 单一主笔适度伸展
     - 同字防复刻（相邻/重复字自动错开大小、扛肩角、基线微差与连笔节奏）
  2. 几何感知 3D「游丝牵丝」智能连笔（零乱切蜘蛛网！）：
     - 严格交叉检测：直线弦与贝塞尔弧均不得穿过任何第三方笔画
     - 跨偏旁长跳拦截、封闭小方框保护（日/目/田/口 默认内部不连）、链长 ≤ 2 处（单字上限）
     - 仅保留真实行书三类天然承接：叠横回带 / 点画顺带 / 近距转折承接（克制弧度）
  3. 复合笔画精确分类 + Marlin Z-jerk 安全量化 3D 压感：
     - 区分复合折钩（横折/横折钩/竖提/竖弯钩），杜绝把折笔误判为 swell 或中途抬笔擦钩！
     - 识别 悬针竖 vs 垂露竖，垂露竖/框边竖实黑稳落；hook 仅末段 22% 挑出锋
     - 中段 Z 严格平坦（床面斜率按笔画质心量化），仅在 taper/swell/hook 出锋末段 ≤ 2~3 级单调阶梯抬升
     - 复用 MakeMeAHanzi 真实轮廓宽度曲线调制 **进给速度 F**（零 Z 成本实现顿挫笔意！）+ 折角 0.78× 顿笔 + 邻段 ΔF 限幅
     - 完整保留 live brush_profile.json 与 zero_hook_unload 零翘尾回锋卸弹簧！
  4. 统一整行行气 + 原生中文标点 + 比例协调手写英文/数字（无 ssf 双重随机化）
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
        "latin_slant_deg": 7.5,
        "latin_cap_ratio": 0.50,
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
        "latin_slant_deg": 8.8,
        "latin_cap_ratio": 0.50,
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
        "latin_slant_deg": 3.5,
        "latin_cap_ratio": 0.50,
        "humanize": 0.55,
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
) -> Tuple[str, Optional[float]]:
    """
    精确区分复合折钩笔画并返回 (stype, hook_u)：
      - 忽略起笔 <18% 弧长处的 MMH 楷书小顿锋折角（确保 崔[3] 撇等不被误判为复合折笔！）
      - 'hook' 返回精确 hook_u = clip(1 - tail_len/tot, 0.78, 0.94)，保住 目/明 等右下角实黑！
    """
    if len(pts) < 2:
        return "heavy", None
    tot = _poly_len(pts)
    if tot < h_eff * 0.22:
        return "heavy", None

    s_cum = _cum_len(pts)
    # 忽略起笔 <18% 弧长处的小顿锋/起笔饰角，避免 撇/捺 被误判为复合折笔
    start_serif_margin = max(0.04 * h_eff, 0.18 * tot)
    end_margin = 0.04 * h_eff
    c_idxs = _find_corner_indices(pts, angle_thresh_deg=35.0, min_seg_len=max(0.10, 0.04 * h_eff), end_margin=end_margin)
    body_corners = [c for c in c_idxs if float(s_cum[c]) >= start_serif_margin]

    # 计算主段 chord / ratio（跳过起笔 <18% 小饰角）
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

    max_turn_body = 0.0
    if body_corners:
        max_turn_body = 40.0
    is_compound = (ratio > 1.20) or (max_turn_body > 35.0)

    # 1. 复合笔画（横折 / 横折钩 / 竖钩 / 竖提 / 竖弯钩 / 撇折 / 撇点）
    if is_compound:
        if body_corners:
            last_c = body_corners[-1]
            tail = pts[last_c:]
            tail_len = _poly_len(tail)
            tail_ang = _ang_deg(tail[-1] - tail[0])
            # 末端短钩/短提：主体实黑直到角点，仅末段真实钩尖挑出！
            if tail_len <= 0.26 * h_eff and (15.0 <= tail_ang <= 175.0):
                hook_u = max(0.78, min(0.94, 1.0 - tail_len / max(tot, 1e-4)))
                return "hook", hook_u
        return "heavy", None

    # 2. 纯捺：向右下伸展且末端平出（绝非复合折钩）
    if (-62.0 <= ang <= -14.0) and tot_body >= h_eff * 0.34 and (ang_end >= ang - 22.0) and (ang_end <= 14.0):
        return "swell", None

    # 3. 纯撇：向左下伸展（>= 0.26*h；排除围框内/边竖画如 田/由/申 中竖末端微弯！）
    is_box_v = _is_box_edge_vertical(si, all_strokes, boxes, h_eff)
    if (not is_box_v) and (-168.0 <= ang_end <= -104.0) and tot_body >= h_eff * 0.26:
        return "taper", None

    # 4. 纯提：向右上挑（>= 0.22*h）
    if (18.0 <= ang_end <= 72.0) and tot_body >= h_eff * 0.22:
        return "taper", None

    # 5. 独立悬针长竖（绝非围框边竖！）
    if (-104.0 <= ang <= -76.0) and tot_body >= h_eff * 0.56 and si == xuanzhen_idx and (not is_box_v):
        return "taper", None

    # 6. 普通垂露竖 / 略斜竖画：实黑稳落
    if -115.0 <= ang <= -65.0:
        return "heavy", None

    # 7. 横画：长主横稳重实黑，普通横画轻灵
    if -18.0 <= ang <= 26.0:
        return ("heavy" if tot_body >= h_eff * 0.58 else "med"), None

    return "med", None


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

    # 构造弧线并对直线弦 + 弧段执行第三方笔画交叉硬拦截（收紧容差：margin=0.02, end_ignore<=0.20mm！）
    arc = _make_qiansi_arc_v8(e, s, p1, h_eff, rng, bow_range=preset.get("qiansi_bow", (0.06, 0.13)))
    if _poly_crosses_others(arc, all_strokes, (prev_idx, next_idx), end_ignore_r=min(0.20, 0.025 * h_eff), margin=0.02):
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
    kant_deg = max(0.0, min(preset["kant_clamp"], rng.uniform(k_lo, k_hi) + kant_offset_deg))
    tan_k = math.tan(math.radians(kant_deg))
    sl_lo, sl_hi = preset["slant_range"]
    slant_x = rng.uniform(sl_lo, sl_hi)
    tighten = float(preset["tighten_core"])
    ax = float(preset["aspect_x"])
    ay = float(preset["aspect_y"])
    waist_k = float(preset["waist_box"])
    ph1, ph2 = rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)
    warp_amp = h_eff * float(preset["warp_amp"])

    # 识别左/右成员索引
    left_set = set(lr_split[1]) if lr_split is not None else set()
    right_set = set(lr_split[2]) if lr_split is not None else set()
    split_x = lr_split[0] if lr_split is not None else cx

    out: List[np.ndarray] = []
    for i, st in enumerate(smoothed):
        pts = st.copy()

        # (a) 左收右放（围绕偏旁分界线缩放，偏旁紧凑贴合不脱节！）
        if lr_split is not None:
            if i in left_set:
                pts[:, 0] = split_x + (pts[:, 0] - split_x) * 0.90
                pts[:, 1] += h_eff * 0.032
            elif i in right_set:
                pts[:, 0] = split_x + (pts[:, 0] - split_x) * 1.04
                pts[:, 1] -= h_eff * 0.015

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

        # (d) 单一主笔舒展（锚定起笔端不脱位）
        if i == hero_idx and len(pts) >= 2:
            s_u = _cum_len(pts)
            u = s_u / max(float(s_u[-1]), 1e-4)
            if hero_kind == "v":
                pts[:, 1] -= h_eff * float(preset["hero_ext_v"]) * (u ** 1.35)
            elif hero_kind == "h":
                mid_x = 0.5 * (float(pts[0, 0]) + float(pts[-1, 0]))
                pts[:, 0] = mid_x + (pts[:, 0] - mid_x) * (1.0 + float(preset["hero_ext_h"]))
            elif hero_kind == "na":
                vec = pts[-1] - pts[0]
                ext = float(preset["hero_ext_na"])
                pts[:, 0] += vec[0] * ext * (u ** 1.25)
                pts[:, 1] += vec[1] * (ext * 0.92) * (u ** 1.25)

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
        pts = _catmull_rom(np.array([
            [s * 0.16, s * 0.24 + rng.uniform(-0.015, 0.015) * s],
            [s * 0.19, s * 0.14],
            [s * 0.09, s * 0.02 + rng.uniform(-0.01, 0.015) * s],
        ]), samples_per_seg=5)
        return [("taper", _rot_local(pts))], s * rng.uniform(0.42, 0.48)
    if ch == "。":
        th = np.linspace(0.30, 6.02, 13)
        rx = s * 0.068 * rng.uniform(0.90, 1.10)
        ry = s * 0.064 * rng.uniform(0.90, 1.10)
        cx_p, cy_p = s * 0.16, s * 0.125
        pts = np.column_stack([cx_p + rx * np.cos(th), cy_p + ry * np.sin(th)])
        return [("med", _rot_local(pts))], s * rng.uniform(0.46, 0.52)
    if ch == "、":
        pts = _catmull_rom(np.array([
            [s * 0.10, s * 0.24],
            [s * 0.23, s * 0.11],
        ]), samples_per_seg=4)
        return [("heavy", _rot_local(pts))], s * rng.uniform(0.42, 0.49)
    if ch == "·":
        # 居中微小圆圈（r≈0.15mm @8.5mm，0.5mm 笔尖轻画稳出实心感圆点，高度对齐 v8·2026 中线）
        th = np.linspace(0.0, 2.0 * math.pi, 9)
        r = s * 0.018
        pts = np.column_stack([s * 0.145 + r * np.cos(th), s * 0.44 + r * np.sin(th)])
        return [("heavy", _rot_local(pts))], s * rng.uniform(0.28, 0.33)
    if ch == "；":
        d1 = np.array([[s * 0.18, s * 0.46], [s * 0.17, s * 0.39]])
        c1 = _catmull_rom(np.array([[s * 0.17, s * 0.24], [s * 0.20, s * 0.14], [s * 0.10, s * 0.02]]), samples_per_seg=5)
        return [("heavy", _rot_local(d1)), ("taper", _rot_local(c1))], s * rng.uniform(0.44, 0.50)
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


def _render_latin_digit(
    ch: str,
    cur_x: float,
    y_char: float,
    char_h_mm: float,
    rng: random.Random,
    preset: dict,
    R_char: np.ndarray,
    prev_is_latin: bool = False,
) -> Tuple[List[Tuple[str, np.ndarray]], float]:
    """直接读取 Hershey futural 原始归一化矢量（零双重随机化、保留 exact x-height/cap-height、折角保护平滑圆弧）。"""
    hf = ssf._get_hershey("futural")
    h_strokes = list(hf.strokes_for_text(ch))
    if not h_strokes:
        return [], char_h_mm * 0.34

    # Hershey futural 精确度量：基线 y=0.250，小写 x-height=0.500 (0.25..0.75)，大写/数字 cap-height=0.750 (0.25..1.00)
    cap_ratio = float(preset.get("latin_cap_ratio", 0.50))
    scale_l = (cap_ratio * char_h_mm) / 0.750
    slant = math.tan(math.radians(float(preset["latin_slant_deg"]) + rng.uniform(-0.9, 0.9)))
    y_base_off = y_char + 0.21 * char_h_mm

    xs = [float(pt[0]) for st in h_strokes for pt in st]
    xmin_raw = min(xs)

    scaled_all: List[np.ndarray] = []
    segs: List[Tuple[str, np.ndarray]] = []
    for st in h_strokes:
        if len(st) < 2:
            continue
        q = np.asarray(st, dtype=float).copy()
        q[:, 0] = (q[:, 0] - xmin_raw) * scale_l
        q[:, 1] = (q[:, 1] - 0.250) * scale_l
        # 保护尖角（>=55° 如 v/2-BL/4/7/M/N/A/z）的同时用 2 轮 Chaikin 把 0/6/8/9/3/a/c/e/o/s 磨圆！
        if len(q) >= 4:
            q = _smooth_preserve_corners(q, angle_thresh_deg=55.0, min_seg_len=max(0.08, 0.04 * char_h_mm), iters=2)
        # 统一自然微右倾
        q[:, 0] += slant * q[:, 1]
        chord = q[-1] - q[0]
        clen = float(np.hypot(chord[0], chord[1]))
        if clen > char_h_mm * 0.24:
            perp = np.array([-chord[1] / clen, chord[0] / clen])
            t_u = np.linspace(0.0, 1.0, len(q))
            q = q + (np.sin(math.pi * t_u) * (clen * rng.uniform(-0.010, 0.010)))[:, None] * perp[None, :]
        q = q @ R_char.T
        scaled_all.append(q)

    if not scaled_all:
        return [], char_h_mm * 0.30
    merged = np.vstack(scaled_all)
    x0_l = float(merged[:, 0].min())
    x1_l = float(merged[:, 0].max())
    vis_w = max(0.0, x1_l - x0_l)
    for q in scaled_all:
        q[:, 0] = q[:, 0] - x0_l + cur_x
        q[:, 1] = q[:, 1] + y_base_off
        L = _poly_len(q)
        stype = "heavy" if L < char_h_mm * 0.16 else "med"
        segs.append((stype, q))

    track = char_h_mm * (rng.uniform(0.055, 0.080) if prev_is_latin else rng.uniform(0.068, 0.092))
    return segs, max(char_h_mm * 0.22, vis_w + track)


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
    lig_count = 0
    missing_chars: List[str] = []

    wave_phase = rng.uniform(0.0, 6.28)
    wave_freq = rng.uniform(0.28, 0.42)
    drift_y = 0.0
    prev_rot_deg = 0.0
    idx_in_line = 0
    prev_ch = ""
    seen_counts: Dict[str, int] = {}
    prev_is_latin = False

    def _new_line(jitter_x: float = 0.6):
        nonlocal cur_x, cur_y_line, wave_phase, wave_freq, drift_y, prev_rot_deg, idx_in_line, prev_is_latin
        cur_x = float(x_start) + rng.uniform(-jitter_x * 0.7, jitter_x)
        cur_y_line -= line_step
        wave_phase = rng.uniform(0.0, 6.28)
        wave_freq = rng.uniform(0.28, 0.42)
        drift_y = 0.0
        prev_rot_deg = 0.0
        idx_in_line = 0
        prev_is_latin = False

    for ci_txt, ch in enumerate(text):
        if ch == "\r":
            continue
        if ch == "\n":
            _new_line(0.7)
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
            continue
        if ch == "\t":
            cur_x += char_h_mm * 1.4
            prev_ch = "\t"
            continue

        # 自动换行（预估下一个字符宽度，标点尽量不落行首孤悬除非极窄）
        is_cjk_punct = ch in "，。、；：！？）。”」》"
        est_w = char_h_mm * (0.48 if is_cjk_punct else (0.55 if ord(ch) < 128 else 0.90))
        if idx_in_line > 0 and (not is_cjk_punct) and (cur_x + est_w > x_start + max_width_mm):
            _new_line(0.6)

        # 有界整行行气波浪 + 相关联倾角（总上下起伏严格钳制 <= ±0.50mm）
        d_clamp = float(preset["drift_clamp"])
        drift_y = max(-d_clamp, min(d_clamp, 0.68 * drift_y + rng.uniform(-0.10, 0.10)))
        y_wave = math.sin(idx_in_line * wave_freq + wave_phase) * (char_h_mm * float(preset["wave_amp"])) + drift_y
        y_wave = max(-0.50, min(0.50, y_wave))

        rot_clamp = float(preset["char_rot_clamp"])
        rot_step = float(preset["char_rot_step"])
        char_rot_deg = max(-rot_clamp, min(rot_clamp, 0.45 * prev_rot_deg + rng.uniform(-rot_step, rot_step)))
        prev_rot_deg = char_rot_deg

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
                    b.append_seg(stype, pts, {"char": ch, "kind": "custom"})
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
            # 轻度复杂度补偿（不再双重缩扁 口/日/心/一！）
            if n_st <= 2:
                comp_s = 0.94
            elif n_st <= 5:
                comp_s = 0.97
            elif n_st >= 12:
                comp_s = 1.04
            else:
                comp_s = 1.00
            h_eff = char_h_mm * comp_s * dup_size_mul * rng.uniform(0.96, 1.04)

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

            morphed, boxes, lr_split, xz_idx = _morph_hanzi_strokes_v8(
                raw_mm, h_eff, rng, preset, kant_offset_deg=dup_kant_off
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

            st_pairs = [
                _classify_stroke_with_meta(si, p, placed, placed_boxes, xz_idx, h_eff)
                for si, p in enumerate(placed)
            ]
            stypes = [st for st, _ in st_pairs]
            hook_us = [hu for _, hu in st_pairs]

            char_lig_cap = min(3, max(1, len(placed) // 4))
            char_ligs = 0
            chain_len = 0
            cur_breath = AnnotatedBreath()

            for si, (p, stype, hu) in enumerate(zip(placed, stypes, hook_us)):
                orig_mi = valid_stroke_indices[si]
                wp = w_profiles[orig_mi] if (w_profiles and orig_mi < len(w_profiles)) else None
                seg_meta = {"char": ch, "kind": "hanzi", "w_prof": wp, "stroke_idx": si}
                if hu is not None:
                    seg_meta["hook_u"] = hu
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
                        cur_breath.append_seg("qiansi", arc, {"char": ch, "kind": "qiansi"})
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
            prev_ch = ch
            prev_is_latin = False
            continue

        # C) 原生统一风格中文标点
        punct_res = _render_native_cjk_punct(ch, cur_x, y_char, char_h_mm, rng, R_char)
        if punct_res is not None:
            p_segs, p_adv = punct_res
            # 紧接前字右侧略收半步，视觉更连贯
            if ch in "，。、" and idx_in_line > 0:
                cur_x -= char_h_mm * 0.06
                for stype, qp in p_segs:
                    qp[:, 0] -= char_h_mm * 0.06
                    breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "punct"}]))
            else:
                for stype, qp in p_segs:
                    breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "punct"}]))
            cur_x += p_adv
            char_count += 1
            idx_in_line += 1
            prev_ch = ch
            prev_is_latin = False
            continue

        # D) ASCII 英文 / 数字 / 符号（统一手写斜度与 0.50× 字高协调）
        if 33 <= ord(ch) <= 126:
            if (not prev_is_latin) and idx_in_line > 0 and prev_ch != " ":
                cur_x += char_h_mm * 0.04
            l_segs, l_adv = _render_latin_digit(ch, cur_x, y_char, char_h_mm, rng, preset, R_char, prev_is_latin=prev_is_latin)
            for stype, qp in l_segs:
                breaths.append(AnnotatedBreath([(stype, qp)], [{"char": ch, "kind": "latin"}]))
            cur_x += l_adv
            char_count += 1
            idx_in_line += 1
            prev_ch = ch
            prev_is_latin = True
            continue

        # E) 其他少见符号兜底（经 ssf neat 比例缩放，不崩溃）
        sym_polys, sym_adv = ssf.render_single_stroke_char(ch, cur_x, y_char + 0.10 * char_h_mm, char_h_mm * 0.85, rng=random.Random(0), humanize=0.0, preset_name="neat")
        if sym_polys:
            for p in sym_polys:
                if len(p) >= 2:
                    breaths.append(AnnotatedBreath([("med", p)], [{"char": ch, "kind": "sym"}]))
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

    def _z_at(stype: str, u: float, zt: float, seg_len_mm: float, hook_u: float = 0.88) -> float:
        z_q, z_l, z_m, z_h, z_s, z_e = _seg_z_levels(zt)
        if stype == "qiansi":
            return z_q
        if stype == "heavy":
            return z_h
        if stype == "med":
            return z_m
        if stype == "hook":
            if u < hook_u:
                return z_h
            # 钩尖仅抬至临界触纸 z_q（不飞离到 +0.35mm 空气中！），确保硬弹簧中性笔钩锋清晰显墨！
            z_hook_end = max(z_min, min(z_q, z_e))
            ramp_steps = 2 if (seg_len_mm * (1.0 - hook_u) >= 1.4) else 1
            return _quantized_ramp_z(z_h, z_hook_end, (u - hook_u) / max(1e-4, 1.0 - hook_u), steps=ramp_steps)
        if stype == "taper":
            if u < 0.58:
                return z_h
            ramp_steps = 3 if seg_len_mm >= 4.2 else (2 if seg_len_mm >= 2.2 else 1)
            return _quantized_ramp_z(z_h, z_e, (u - 0.58) / 0.42, steps=ramp_steps)
        if stype == "swell":
            if u < 0.25:
                return z_l
            if u < 0.72:
                return z_s
            ramp_steps = 3 if seg_len_mm >= 4.5 else (2 if seg_len_mm >= 2.4 else 1)
            return _quantized_ramp_z(z_s, z_e, (u - 0.72) / 0.28, steps=ramp_steps)
        return z_m

    def _target_f(stype: str, u: float, w_u: Optional[float], near_corner: bool, hook_u: float = 0.88) -> float:
        if stype == "qiansi":
            return f_q
        if stype == "heavy":
            f_base = f_h + 180.0 * math.sin(math.pi * u)
        elif stype == "med":
            f_base = f_m * (0.90 + 0.20 * math.sin(math.pi * u))
        elif stype == "hook":
            if u < hook_u:
                f_base = f_h + 150.0
            else:
                t_hk = (u - hook_u) / max(1e-4, 1.0 - hook_u)
                f_base = f_h + (f_e * 0.78 - f_h) * t_hk
        elif stype == "taper":
            f_base = (f_h + 120.0 + 480.0 * (u / 0.58)) if u < 0.58 else (f_h + 600.0 + (f_e - (f_h + 600.0)) * ((u - 0.58) / 0.42))
        elif stype == "swell":
            if u < 0.25:
                f_base = f_m - (f_m - f_h * 0.85) * (u / 0.25)
            elif u < 0.72:
                f_base = f_h * 0.85
            else:
                f_base = f_h * 0.85 + (f_e - f_h * 0.85) * ((u - 0.72) / 0.28)
        else:
            f_base = f_m
        # MakeMeAHanzi 真实轮廓宽度调制进给速度（零 Z 成本，起笔/粗腹/收顿更浓厚）
        if w_u is not None and stype in ("heavy", "med", "hook"):
            f_base *= (1.28 - 0.52 * max(0.0, min(1.0, float(w_u))))
        if near_corner and stype != "qiansi":
            f_base *= 0.78
        return max(420.0, min(f_q, f_base))

    def _slew_f(target: float, prev: float, max_step: float = 400.0) -> float:
        if prev <= 0.0:
            return target
        diff = target - prev
        if diff > max_step:
            return prev + max_step
        if diff < -max_step:
            return prev - max_step
        return target

    lines: List[str] = [
        f"; Human-Like 3D Handwriting Engine v8 (Profile={prof.get('version', 'live')} | Z_ref={z_touch_ref:.3f})",
        "G21", "G90", "M211 S0", "M201 X1000 Y800 Z150",
        "G0 Z8.00 F960",
    ]
    if sync_m400:
        lines.append("M400")

    for b in breaths:
        if not b:
            continue
        seg_metas = getattr(b, "seg_meta", None) or [{} for _ in b]
        # 按整口气质心计算一次床面基准（避免笔内触发床面斜率微 Z 指令！）
        all_bp = np.vstack([pts for _, pts in b if len(pts) >= 1])
        zt_breath = _zt(float(all_bp[:, 0].mean()), float(all_bp[:, 1].mean()))

        p0 = b[0][1][0]
        sx, sy = float(p0[0]), float(p0[1])
        first_len = _poly_len(b[0][1])
        first_hu = float(seg_metas[0].get("hook_u", 0.88)) if isinstance(seg_metas[0], dict) else 0.88
        first_z = _z_at(b[0][0], 0.0, zt_breath, first_len, hook_u=first_hu)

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

        for si_b, ((stype, raw_pts), meta) in enumerate(zip(b, seg_metas)):
            if len(raw_pts) < 2:
                continue
            seg_len = _poly_len(raw_pts)
            hook_u = float(meta.get("hook_u", 0.88)) if isinstance(meta, dict) else 0.88
            if stype == "qiansi":
                pts = _resample_simple(raw_pts, step=max(0.55, seg_len / 4.0))
                s_arr = _cum_len(pts)
                s_norm = s_arr / max(float(s_arr[-1]), 1e-4)
                corner_s: List[float] = []
            else:
                pts, s_norm, corner_s = _resample_preserve_corners(raw_pts, step=body_step, angle_thresh_deg=30.0)
                s_arr = s_norm * max(float(_poly_len(pts)), 1e-4)

            w_prof = meta.get("w_prof") if isinstance(meta, dict) else None
            w_src_s = np.linspace(0.0, 1.0, len(w_prof)) if (w_prof is not None and len(w_prof) >= 2) else None

            n = len(pts)
            for k in range(1, n):
                u = float(s_norm[k])
                fx, fy = float(pts[k, 0]), float(pts[k, 1])
                z_tgt = _z_at(stype, u, zt_breath, seg_len, hook_u=hook_u)
                w_u = float(np.interp(u, w_src_s, w_prof)) if w_src_s is not None else None
                sk = float(s_arr[k])
                near_corner = any(abs(sk - cs_mm) <= 0.55 for cs_mm in corner_s)

                f_tgt = _target_f(stype, u, w_u, near_corner, hook_u=hook_u)
                # 进出 qiansi 允许平滑过渡，但避免相邻段瞬间跳变 >400 mm/min
                f_val = _slew_f(f_tgt, last_f, max_step=400.0)
                if stype == "qiansi" and last_f > 0.0 and k == 1:
                    f_val = _slew_f(f_tgt, last_f, max_step=900.0)
                last_f = f_val

                dz = abs(z_tgt - last_z)
                # 平段 Z 阈值 0.06mm，出锋/游丝切换阈值 0.06mm（彻底根除微步 Z 抖动！）
                need_z = (dz >= 0.06) and (
                    stype in ("taper", "swell", "hook", "qiansi") or (si_b > 0 and k == 1)
                )
                if need_z:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{z_tgt:.3f} F{f_val:.0f}")
                    last_z = z_tgt
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{f_val:.0f}")
                prev_pt = last_pt
                last_pt = (fx, fy)
                last_stype = stype

        # 回锋卸弹簧零翘尾（同一参考 zt_breath；taper/swell/hook 已抬至 >= z_l 则不触发多余回锋！）
        if uh.get("enabled", True):
            already_lifted = (last_stype in ("taper", "swell", "hook")) and (last_z >= zt_breath + z_l_off)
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
def _plot_breaths_on_ax(ax, breaths: Sequence[Breath], title: str) -> None:
    ax.set_facecolor("#fbfaf6")
    for b in breaths:
        seg_metas = getattr(b, "seg_meta", None) or [{} for _ in b]
        for (stype, pts), meta in zip(b, seg_metas):
            if len(pts) < 2:
                continue
            c = _resample_simple(pts, step=0.25)
            n = len(c)
            wp = meta.get("w_prof") if isinstance(meta, dict) else None
            w_src = np.linspace(0.0, 1.0, len(wp)) if (wp is not None and len(wp) >= 2) else None
            for i in range(n - 1):
                u = i / max(1, n - 2)
                w_boost = 0.0
                if w_src is not None and stype in ("heavy", "med", "hook"):
                    w_boost = 0.38 * (float(np.interp(u, w_src, wp)) - 0.35)
                if stype == "qiansi":
                    lw, alpha = 0.48, 0.25
                elif stype == "heavy":
                    lw = max(1.35, 1.92 + w_boost)
                    alpha = 0.93
                elif stype == "hook":
                    hook_u = float(meta.get("hook_u", 0.88)) if isinstance(meta, dict) else 0.88
                    if u < hook_u:
                        lw, alpha = max(1.40, 1.90 + w_boost), 0.93
                    else:
                        t = (u - hook_u) / max(1e-4, 1.0 - hook_u)
                        lw = 1.90 * (1.0 - 0.56 * (t ** 1.25))
                        alpha = 0.93 - 0.28 * (t ** 1.25)
                elif stype == "taper":
                    if u < 0.58:
                        lw, alpha = 1.92 - 0.16 * (u / 0.58), 0.93
                    else:
                        t = (u - 0.58) / 0.42
                        lw = 1.76 * (1.0 - 0.68 * (t ** 1.35))
                        alpha = 0.93 - 0.48 * (t ** 1.4)
                elif stype == "swell":
                    if u < 0.25:
                        t = u / 0.25
                        lw, alpha = 1.02 + 1.18 * t, 0.64 + 0.30 * t
                    elif u < 0.72:
                        lw, alpha = 2.20, 0.95
                    else:
                        t = (u - 0.72) / 0.28
                        lw = 2.20 * (1.0 - 0.68 * (t ** 1.35))
                        alpha = 0.95 - 0.46 * (t ** 1.4)
                else:
                    lw = max(1.05, 1.46 + w_boost * 0.75)
                    alpha = 0.85
                ax.plot(c[i : i + 2, 0], c[i : i + 2, 1], color="#15161c", linewidth=lw, solid_capstyle="round", alpha=alpha)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.06)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.25, color="#8a8a80")
    ax.set_title(title, fontsize=10.5, pad=6)


def save_human_preview(
    breaths: Sequence[Breath],
    out_png: str,
    title: str = "Human-Like 3D Handwriting v8 Preview",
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
        _plot_breaths_on_ax(ax, breaths, title)
    else:
        ax.set_facecolor("#fbfaf6")
        ax.set_title(title + " (empty)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="通用真人手写 3D 连笔引擎 v8（解剖行楷 + 零交叉游丝 + Z-jerk 安全 + 零翘尾）")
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
        f"[真人手写 v8:{meta['style']}] 共 {meta['chars']} 字 | {meta['breaths']} 次落笔 | "
        f"自动游丝连笔 {meta['ligatures']} 处 (rate={meta['ligature_rate']:.2f})"
    )
    if meta.get("missing"):
        print(f"[提示] 跳过未收录字符: {''.join(meta['missing'])}")
    if args.preview:
        save_human_preview(
            breaths,
            args.preview,
            title=f"Human-Like 3D v8 ({meta['style']}) | {meta['chars']} chars | {meta['ligatures']} clean qiansi",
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
