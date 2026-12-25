#!/usr/bin/env python3
"""
Vyper 写字机 · 左侧摄像头闭环实时检测与自动补笔/压深引擎 (closed_loop_writer.py)
================================================================================
基于左侧前置摄像头 (rotate=90, dx(Z) ≈ -39.5 - 0.021*Z mm) 的实时写字监控与闭环纠正：
  1. 复用 human_handwriting.py (style='user_cn' / 'xingkai')，零重复实现，零破坏原有笔锋。
  2. 单条持久 TCP :8888 串口桥接 (pipeline=4, M400 同步拍帧, M410 急停保护)，绝不混用 HTTP /command。
  3. 后台守护线程每 3.5s 心跳保活 /api/cam/snapshot，防止 CameraHub 8s 空闲停 ffmpeg。
  4. 纯 PIL + numpy + scipy.ndimage 检测（无需 cv2）：
     - 按字符精确 G-code 轨迹采样掩膜，计算 coverage / mean_dark / p90_dark / stray_ratio
     - 区分 SOLID / FAINT / AIR_DROPOUT / STRAY_ANOMALY，自动调整 dz_corr（严格钳制 >= z_min_clamp）
     - 行尾低空顺滑右移扫查末尾 3~4 字，尽量避免不必要的高抬笔 Z 浪费
  5. 输出 events.jsonl、summary.json 与带骨架叠加/判定徽章的 audit_strip.png。
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brush_dynamics as bd
import human_handwriting as hh

_Z_RE = re.compile(r"Z(-?\d+(?:\.\d+)?)")
_X_RE = re.compile(r"X(-?\d+(?:\.\d+)?)")
_Y_RE = re.compile(r"Y(-?\d+(?:\.\d+)?)")


# ==============================================================================
# 数据结构与相机投影模型
# ==============================================================================
@dataclass
class CharItem:
    char_idx: int
    line_idx: int
    char: str
    kind: str
    breaths: List[hh.AnnotatedBreath]
    bbox: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax) mm
    sample_pts: np.ndarray  # (N, 2) mm 沿笔画重采样点（用于精确覆盖率评估）
    retries: int = 0
    verdict: str = "PENDING"
    last_dz: float = 0.0
    final_metrics: dict = field(default_factory=dict)

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])


@dataclass
class LeftCamModel:
    width: int = 720
    height: int = 1280
    rotate: int = 90
    dx_mm: float = -39.27       # #119 live '+' crosshair cal @ Z=-6mm (left mount => negative)
    dy_mm: float = -4.02        # #119 live '+' crosshair cal @ Z=-6mm
    px_per_mm_x: float = 10.307 # #119 5mm shift verified (du=-51.53px)
    px_per_mm_y: float = 10.487 # #119 5mm shift verified (dv=+52.44px)
    theta_deg: float = 0.36     # #119 0.36° axis residual (virtually plumb)
    cx: float = 360.0
    cy: float = 640.0
    u_min_px: int = 40
    u_max_px: int = 680
    v_min_px: int = 320         # #119 屏蔽顶部黑色 X 横梁遮挡区
    v_max_px: int = 1240
    sweet_half_u: float = 200.0

    def world_to_px(self, x: float, y: float, x_pen: float, y_pen: float) -> Tuple[float, float]:
        wx = float(x) - (float(x_pen) + self.dx_mm)
        wy = float(y) - (float(y_pen) + self.dy_mm)
        if abs(self.theta_deg) > 1e-4:
            rad = math.radians(self.theta_deg)
            ct, st = math.cos(rad), math.sin(rad)
            rx = wx * ct - wy * st
            ry = wx * st + wy * ct
        else:
            rx, ry = wx, wy
        u = self.cx + rx * self.px_per_mm_x
        v = self.cy - ry * self.px_per_mm_y
        return u, v

    def is_bbox_observable(
        self,
        bbox: Tuple[float, float, float, float],
        x_pen: float,
        y_pen: float,
        margin_px: float = 12.0,
    ) -> bool:
        x0, y0, x1, y1 = bbox
        for wx, wy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            u, v = self.world_to_px(wx, wy, x_pen, y_pen)
            if not (
                self.u_min_px + margin_px <= u <= self.u_max_px - margin_px
                and self.v_min_px + margin_px <= v <= self.v_max_px - margin_px
            ):
                return False
        return True

    def is_in_sweet_spot(
        self,
        bbox: Tuple[float, float, float, float],
        x_pen: float,
        y_pen: float,
    ) -> bool:
        if not self.is_bbox_observable(bbox, x_pen, y_pen):
            return False
        uc, _ = self.world_to_px(0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]), x_pen, y_pen)
        return abs(uc - self.cx) <= self.sweet_half_u


@dataclass
class DetectorConfig:
    r_tol_mm: float = 0.9           # ~9.4px @ 10.4px/mm，避免邻字近距干扰，兼容软对焦
    hp_sigma: float = 18.0          # #119 高斯高通阴影抑制 (gaussian_filter(gray, 18) - gray)
    use_highpass: bool = True
    thresh_ink: float = 10.0        # 高通后采样点邻域最大暗差 >= 10 记为出墨 (#119 hp_pk≈27.2)
    thresh_solid: float = 15.0      # 高通平均暗差 >= 15 才判 SOLID (实墨 20~28；虚写 6~13；空写 <3)
    thresh_heavy: float = 34.0      # 连续 >=4 字极深时温和回调 dz_corr +0.015
    air_cov_thresh: float = 0.25
    solid_cov_thresh: float = 0.78
    thresh_stray_dark: float = 24.0
    thresh_stray_ratio: float = 0.08
    min_stray_px: int = 90
    pad_mm: float = 3.0


@dataclass
class EvalResult:
    verdict: str                    # SOLID | FAINT | AIR_DROPOUT | STRAY_ANOMALY
    coverage: float
    mean_dark: float
    p90_dark: float
    bg: float
    stray_ratio: float
    stray_px: int
    roi_box_px: Tuple[int, int, int, int]
    exp_mask: np.ndarray            # (h, w) bool within ROI
    crop_rgb: np.ndarray            # (h, w, 3) uint8
    sample_uv_local: np.ndarray     # (N, 2) float within ROI
    sample_inked: np.ndarray        # (N,) bool


# ==============================================================================
# 字符分组与安全 G-code 生成（100% 复用 human_handwriting.py）
# ==============================================================================
def _resample_stroke_points(pts: np.ndarray, step_mm: float = 0.35) -> np.ndarray:
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return arr
    diffs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(diffs)])
    tot = float(s[-1])
    if tot < 1e-4:
        return arr[:1]
    n = max(2, int(math.ceil(tot / max(0.15, step_mm))) + 1)
    sn = np.linspace(0.0, tot, n)
    return np.column_stack([np.interp(sn, s, arr[:, 0]), np.interp(sn, s, arr[:, 1])])


def group_breaths_by_char(breaths: Sequence[hh.AnnotatedBreath], sample_step_mm: float = 0.35) -> List[CharItem]:
    """按 seg_meta['char_idx'] / ['line_idx'] 无损聚合每个字符（严格区分重复字 00/ll/处处！）。"""
    groups: Dict[Tuple[int, int], List[hh.AnnotatedBreath]] = {}
    order: List[Tuple[int, int]] = []
    for b in breaths:
        if not b:
            continue
        sm = getattr(b, "seg_meta", None) or [{}]
        m0 = sm[0] if isinstance(sm[0], dict) else {}
        cidx = int(m0.get("char_idx", len(order)))
        lidx = int(m0.get("line_idx", 0))
        key = (lidx, cidx)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(b)

    items: List[CharItem] = []
    for lidx, cidx in order:
        bs = groups[(lidx, cidx)]
        m0 = (getattr(bs[0], "seg_meta", None) or [{}])[0]
        ch_str = str(m0.get("char", "?"))
        kind = str(m0.get("kind", "hanzi"))
        all_pts = []
        s_pts = []
        for b in bs:
            sm = getattr(b, "seg_meta", None) or [{} for _ in b]
            for (stype, pts), md in zip(b, sm):
                if len(pts) >= 1:
                    all_pts.append(pts)
                if stype != "qiansi" and len(pts) >= 2:
                    s_pts.append(_resample_stroke_points(pts, step_mm=sample_step_mm))
        if not all_pts:
            continue
        merged = np.vstack(all_pts)
        bbox = (
            float(merged[:, 0].min()),
            float(merged[:, 1].min()),
            float(merged[:, 0].max()),
            float(merged[:, 1].max()),
        )
        samples = np.vstack(s_pts) if s_pts else merged[:1]
        items.append(CharItem(
            char_idx=cidx,
            line_idx=lidx,
            char=ch_str,
            kind=kind,
            breaths=bs,
            bbox=bbox,
            sample_pts=samples,
        ))
    return items


def clamp_gcode_z(lines: Sequence[str], z_min_clamp: float) -> List[str]:
    """最终硬安全网：确保任意输出 G-code 中绝不含 G28 Z 且所有 Z >= z_min_clamp！"""
    out: List[str] = []
    for raw in lines:
        s = raw.strip()
        if re.match(r"^G28\b.*\bZ\b", s, flags=re.IGNORECASE):
            raise RuntimeError(f"SAFETY_BLOCK: forbidden G28 Z command: {s}")
        m = _Z_RE.search(s)
        if m:
            zv = float(m.group(1))
            if zv < z_min_clamp:
                s = _Z_RE.sub(f"Z{z_min_clamp:.3f}", s, count=1)
        out.append(s)
    return out


def build_char_gcode(
    item: CharItem,
    base_profile: dict,
    dz_corr: float,
    cold_start: bool,
) -> List[str]:
    """用 base_profile + dz_corr 编译单个字符的 G-code（不带全局头尾，严格遵循床面斜率与零翘尾！）。"""
    z_min_clamp = float(base_profile["gel_pen_pressure"]["z_min_clamp"])
    adj_prof = copy.deepcopy(base_profile)
    adj_prof["bed_plane"]["z_touch_ref"] = float(base_profile["bed_plane"]["z_touch_ref"]) + float(dz_corr)
    raw = hh.breaths_to_gcode(
        item.breaths,
        profile=adj_prof,
        include_wrapper=False,
        cold_start=cold_start,
    )
    return clamp_gcode_z(raw, z_min_clamp=z_min_clamp)


def extract_last_xy(lines: Sequence[str], fallback: Tuple[float, float]) -> Tuple[float, float]:
    lx, ly = fallback
    for s in lines:
        code = s.split(";")[0].strip()
        if not (code.startswith("G0") or code.startswith("G1")):
            continue
        mx = _X_RE.search(code)
        my = _Y_RE.search(code)
        if mx:
            lx = float(mx.group(1))
        if my:
            ly = float(my.group(1))
    return lx, ly


def bed_z_touch(profile: dict, x: float, y: float) -> float:
    bp = profile["bed_plane"]
    if not bool(bp.get("enabled", True)):
        return float(bp["z_touch_ref"])
    return (
        float(bp["z_touch_ref"])
        + float(bp["slope_x_per_mm"]) * (x - float(bp["ref_x"]))
        + float(bp["slope_y_per_mm"]) * (y - float(bp["ref_y"]))
    )


# ==============================================================================
# 纯 PIL + numpy + scipy.ndimage 实时墨迹检测器（无 cv2 依赖）
# ==============================================================================
def _rasterize_item_mask(
    item: CharItem,
    cam: LeftCamModel,
    x_pen: float,
    y_pen: float,
    ox: int,
    oy: int,
    rw: int,
    rh: int,
    line_width_px: int,
) -> np.ndarray:
    mask_im = Image.new("L", (rw, rh), 0)
    dr = ImageDraw.Draw(mask_im)
    lw = max(1, int(line_width_px))
    for b in item.breaths:
        for stype, pts in b:
            if stype == "qiansi" or len(pts) < 2:
                continue
            uv = [
                (cam.world_to_px(float(p[0]), float(p[1]), x_pen, y_pen)[0] - ox,
                 cam.world_to_px(float(p[0]), float(p[1]), x_pen, y_pen)[1] - oy)
                for p in pts
            ]
            dr.line(uv, fill=255, width=lw, joint="curve")
    return np.asarray(mask_im) > 0


def evaluate_char_ink(
    gray: np.ndarray,
    rgb: np.ndarray,
    cam: LeftCamModel,
    x_pen: float,
    y_pen: float,
    target: CharItem,
    all_drawn: Sequence[CharItem],
    cfg: DetectorConfig,
) -> EvalResult:
    """
    评估目标字符在左侧摄像头画面中的真实出墨状态：
      - 用精确笔画采样点 + r_tol_mm 容差圆盘评估 coverage & mean_dark
      - 用排除所有已写字符掩膜后的纯背景环估算 bg 与 stray_ratio
    """
    ih, iw = gray.shape[:2]
    px_scale = 0.5 * (abs(cam.px_per_mm_x) + abs(cam.px_per_mm_y))
    pad_mm = max(cfg.pad_mm, cfg.r_tol_mm * 2.2)

    x0, y0, x1, y1 = target.bbox
    corners = [
        cam.world_to_px(x0 - pad_mm, y0 - pad_mm, x_pen, y_pen),
        cam.world_to_px(x1 + pad_mm, y0 - pad_mm, x_pen, y_pen),
        cam.world_to_px(x0 - pad_mm, y1 + pad_mm, x_pen, y_pen),
        cam.world_to_px(x1 + pad_mm, y1 + pad_mm, x_pen, y_pen),
    ]
    us = [c[0] for c in corners]
    vs = [c[1] for c in corners]
    ox = max(0, int(math.floor(min(us))))
    oy = max(cam.v_min_px, int(math.floor(min(vs))))
    ex = min(iw, int(math.ceil(max(us))))
    ey = min(ih, int(math.ceil(max(vs))))
    if ex - ox < 8 or ey - oy < 8:
        empty_m = np.zeros((1, 1), dtype=bool)
        empty_c = np.zeros((1, 1, 3), dtype=np.uint8)
        return EvalResult(
            verdict="AIR_DROPOUT", coverage=0.0, mean_dark=0.0, p90_dark=0.0, bg=180.0,
            stray_ratio=0.0, stray_px=0, roi_box_px=(ox, oy, ex, ey),
            exp_mask=empty_m, crop_rgb=empty_c,
            sample_uv_local=np.zeros((0, 2)), sample_inked=np.zeros((0,), dtype=bool),
        )

    rw, rh = ex - ox, ey - oy
    roi_gray = gray[oy:ey, ox:ex].astype(np.float32)
    roi_rgb = rgb[oy:ey, ox:ex].copy()

    lw_px = max(2, int(round(0.55 * px_scale)))
    r_tol_px = max(1, int(round(cfg.r_tol_mm * px_scale)))
    # 构造圆形膨胀核（用于目标笔画预期掩膜与临字屏蔽）
    ky, kx = np.ogrid[-r_tol_px : r_tol_px + 1, -r_tol_px : r_tol_px + 1]
    disk = (kx * kx + ky * ky) <= (r_tol_px * r_tol_px)

    core_mask = _rasterize_item_mask(target, cam, x_pen, y_pen, ox, oy, rw, rh, lw_px)
    exp_mask = ndimage.binary_dilation(core_mask, structure=disk)

    other_mask = np.zeros((rh, rw), dtype=bool)
    for other in all_drawn:
        if other.char_idx == target.char_idx and other.line_idx == target.line_idx:
            continue
        # 快速包围盒剔除
        if (other.bbox[2] + pad_mm < x0 - pad_mm or other.bbox[0] - pad_mm > x1 + pad_mm
                or other.bbox[3] + pad_mm < y0 - pad_mm or other.bbox[1] - pad_mm > y1 + pad_mm):
            continue
        om = _rasterize_item_mask(other, cam, x_pen, y_pen, ox, oy, rw, rh, lw_px)
        other_mask |= ndimage.binary_dilation(om, structure=disk)

    bg_mask = ~(exp_mask | other_mask)
    if int(bg_mask.sum()) >= 40:
        bg_val = float(np.percentile(roi_gray[bg_mask], 85))
    else:
        border = np.zeros((rh, rw), dtype=bool)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        bg_val = float(np.percentile(roi_gray[border], 85))

    if cfg.use_highpass:
        # #119 笔罩阴影消除：平滑背景 (sigma≈18) 减去原图（仅对非墨背景区域温和估计，防止粗墨团自身拉低局部均值！）
        sig = max(6.0, float(cfg.hp_sigma))
        # 对整帧局部扩展 ROI 做一次平滑背景估算（比截断 ROI 边缘更稳！）
        pad_bg = int(round(sig * 2.0))
        bx0, by0 = max(0, ox - pad_bg), max(0, oy - pad_bg)
        bx1, by1 = min(iw, ex + pad_bg), min(ih, ey + pad_bg)
        sub_g = gray[by0:by1, bx0:bx1].astype(np.float32)
        bg_smooth = ndimage.gaussian_filter(sub_g, sigma=sig, mode="nearest")
        local_bg = bg_smooth[oy - by0 : ey - by0, ox - bx0 : ex - bx0]
        dark = local_bg - roi_gray
    else:
        dark = bg_val - roi_gray
    # 对整幅 ROI 做局部圆盘最大值滤波 → 每个笔画采样点 O(1) 查邻域最大暗差！
    dark_max = ndimage.maximum_filter(dark, footprint=disk)

    uv_local = []
    sample_vals = []
    for sp in target.sample_pts:
        u, v = cam.world_to_px(float(sp[0]), float(sp[1]), x_pen, y_pen)
        lu, lv = u - ox, v - oy
        iu = int(round(lu))
        iv = int(round(lv))
        if 0 <= iu < rw and 0 <= iv < rh:
            uv_local.append((lu, lv))
            sample_vals.append(float(dark_max[iv, iu]))

    if not sample_vals:
        uv_arr = np.zeros((0, 2), dtype=float)
        inked_arr = np.zeros((0,), dtype=bool)
        coverage = mean_dark = p90_dark = 0.0
    else:
        vals_np = np.asarray(sample_vals, dtype=float)
        inked_arr = vals_np >= cfg.thresh_ink
        coverage = float(np.mean(inked_arr))
        mean_dark = float(np.mean(np.maximum(0.0, vals_np)))
        p90_dark = float(np.percentile(np.maximum(0.0, vals_np), 90))
        uv_arr = np.asarray(uv_local, dtype=float)

    # 检测预期范围外的意外大墨团 / 拖拽异常
    bg_cnt = int(bg_mask.sum())
    if bg_cnt > 0:
        stray_mask = bg_mask & (dark >= cfg.thresh_stray_dark)
        stray_px = int(stray_mask.sum())
        stray_ratio = float(stray_px) / float(bg_cnt)
    else:
        stray_px = 0
        stray_ratio = 0.0

    if stray_ratio > cfg.thresh_stray_ratio and stray_px >= cfg.min_stray_px:
        verdict = "STRAY_ANOMALY"
    elif coverage < cfg.air_cov_thresh:
        verdict = "AIR_DROPOUT"
    elif coverage < cfg.solid_cov_thresh or mean_dark < cfg.thresh_solid:
        verdict = "FAINT"
    else:
        verdict = "SOLID"

    return EvalResult(
        verdict=verdict,
        coverage=coverage,
        mean_dark=mean_dark,
        p90_dark=p90_dark,
        bg=bg_val,
        stray_ratio=stray_ratio,
        stray_px=stray_px,
        roi_box_px=(ox, oy, ex, ey),
        exp_mask=exp_mask,
        crop_rgb=roi_rgb,
        sample_uv_local=uv_arr,
        sample_inked=inked_arr,
    )


# ==============================================================================
# 单条持久 TCP :8888 客户端（pipeline=4 + M400 + M410）与摄像头保活客户端
# ==============================================================================
class PersistentMarlinClient:
    def __init__(self, host: str, port: int = 8888, pipeline: int = 4, timeout: float = 45.0):
        self.host = host
        self.port = port
        self.pipeline = max(1, int(pipeline))
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self._buf = b""
        self._inflight = 0
        self.sent_lines: int = 0

    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=15.0)
        self.sock.settimeout(self.timeout)
        self._buf = b""
        self._inflight = 0
        # 读取并丢弃可能残留的欢迎行（非阻塞）
        self.sock.setblocking(False)
        try:
            while self.sock.recv(4096):
                pass
        except BlockingIOError:
            pass
        except OSError:
            pass
        self.sock.setblocking(True)
        self.sock.settimeout(self.timeout)

    def _read_ok(self) -> None:
        assert self.sock is not None
        while True:
            while b"\n" in self._buf:
                raw_line, self._buf = self._buf.split(b"\n", 1)
                txt = raw_line.decode("utf-8", errors="ignore").strip()
                low = txt.lower()
                if low == "ok" or low.startswith("ok "):
                    self._inflight = max(0, self._inflight - 1)
                    return
                if low.startswith("error:") or "!! " in low:
                    raise RuntimeError(f"Marlin error: {txt}")
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("TCP :8888 connection closed unexpectedly by host")
            self._buf += chunk

    def send_lines(self, lines: Sequence[str]) -> None:
        assert self.sock is not None
        for raw in lines:
            code = raw.split(";")[0].strip()
            if not code:
                continue
            self.sock.sendall((code + "\n").encode("ascii"))
            self._inflight += 1
            self.sent_lines += 1
            if code.upper() == "M400":
                while self._inflight > 0:
                    self._read_ok()
            elif self._inflight >= self.pipeline:
                self._read_ok()

    def flush(self) -> None:
        while self._inflight > 0:
            self._read_ok()

    def sync_wait(self) -> None:
        self.send_lines(["M400"])
        self.flush()

    def emergency_stop(self) -> None:
        if self.sock is None:
            return
        try:
            self.sock.sendall(b"M410\n")
        except OSError:
            pass

    def safe_lift_and_close(self, lift_z: float = 125.0) -> None:
        if self.sock is None:
            return
        try:
            self.flush()
            self.send_lines([f"G0 Z{max(10.0, float(lift_z)):.2f} F960", "M400"])
        except Exception:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.sock = None


class CameraClient:
    """独立于 SERIAL.lock 的 HTTP 摄像头客户端，含 3.5s 保活心跳线程防 ffmpeg 8s  idle 断开。"""

    def __init__(self, host: str, http_port: int = 80, rotate: int = 90, keepalive_s: float = 3.5):
        port_part = "" if int(http_port) == 80 else f":{int(http_port)}"
        self.url = f"http://{host}{port_part}/api/cam/snapshot?rotate={int(rotate)}"
        self.keepalive_s = keepalive_s
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_fetch = 0.0
        self._lock = threading.Lock()

    def start_keepalive(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._keepalive_loop, daemon=True)
        self._thread.start()

    def stop_keepalive(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _fetch_bytes(self, timeout: float = 8.0) -> bytes:
        req = urllib.request.Request(self.url, headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        with self._lock:
            self._last_fetch = time.monotonic()
        return data

    def _keepalive_loop(self) -> None:
        while not self._stop_evt.wait(1.0):
            with self._lock:
                elapsed = time.monotonic() - self._last_fetch
            if elapsed >= self.keepalive_s:
                try:
                    self._fetch_bytes(timeout=5.0)
                except Exception:
                    pass

    def capture_fresh(self, settle_s: float = 0.32) -> Tuple[np.ndarray, np.ndarray]:
        if settle_s > 0.0:
            time.sleep(settle_s)
        last_err: Optional[Exception] = None
        for _ in range(2):
            try:
                raw = self._fetch_bytes(timeout=8.0)
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                rgb = np.asarray(im)
                gray = np.asarray(im.convert("L"))
                return gray, rgb
            except Exception as e:
                last_err = e
                time.sleep(0.35)
        raise RuntimeError(f"Camera snapshot failed after retry: {last_err}")


# ==============================================================================
# 标注审计图生成
# ==============================================================================
def _load_audit_font(size: int = 13) -> ImageFont.ImageFont:
    for fp in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_audit_tile(item: CharItem, ev: EvalResult, dz_corr: float, tag: str) -> Image.Image:
    """绘制单个字符检测卡片：实拍 ROI + 采样点绿/红叠加 + 判定徽章与参数。"""
    base = Image.fromarray(ev.crop_rgb.copy()).convert("RGB")
    scale = max(1, min(3, int(round(140.0 / max(1, max(base.width, base.height))))))
    tile_w = max(204, base.width * scale + 20)
    tile_h = base.height * scale + 62
    canvas = Image.new("RGB", (tile_w, tile_h), (248, 247, 242))
    dr = ImageDraw.Draw(canvas)

    badge_colors = {
        "SOLID": (34, 139, 68),
        "FAINT": (214, 136, 18),
        "AIR_DROPOUT": (200, 44, 44),
        "STRAY_ANOMALY": (150, 40, 180),
    }
    bc = badge_colors.get(ev.verdict, (80, 80, 80))

    big = base.resize((base.width * scale, base.height * scale), Image.Resampling.NEAREST)
    ox_i = (tile_w - big.width) // 2
    canvas.paste(big, (ox_i, 4))

    # 叠加采样点（绿=出墨，红=缺墨）
    for (lu, lv), ok in zip(ev.sample_uv_local, ev.sample_inked):
        px = ox_i + lu * scale
        py = 4 + lv * scale
        col = (30, 210, 90) if ok else (240, 55, 55)
        dr.ellipse((px - 2, py - 2, px + 2, py + 2), fill=col)

    font_s = _load_audit_font(12)
    y_txt = base.height * scale + 8
    dr.rectangle((4, y_txt, tile_w - 4, y_txt + 17), fill=bc)
    dr.text((8, y_txt + 2), f"#{item.char_idx} {tag} [{ev.verdict}]", fill=(255, 255, 255), font=font_s)
    dr.text(
        (6, y_txt + 20),
        f"cov={ev.coverage*100:.0f}% dk={ev.mean_dark:.0f} p90={ev.p90_dark:.0f}",
        fill=(25, 25, 25), font=font_s,
    )
    dr.text(
        (6, y_txt + 36),
        f"dz={dz_corr:+.3f} str={ev.stray_ratio*100:.1f}% r={item.retries}",
        fill=(60, 60, 60), font=font_s,
    )
    return canvas


def save_audit_strip(tiles: Sequence[Image.Image], out_png: Path, max_cols: int = 6) -> None:
    if not tiles:
        return
    cols = min(max_cols, len(tiles))
    rows = int(math.ceil(len(tiles) / float(cols)))
    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    pad = 8
    cw = cols * tw + (cols + 1) * pad
    ch = rows * th + (rows + 1) * pad
    sheet = Image.new("RGB", (cw, ch), (232, 230, 224))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (pad + c * (tw + pad), pad + r * (th + pad)))
    sheet.save(out_png)


# ==============================================================================
# 主闭环执行器
# ==============================================================================
def run_closed_loop(
    items: Sequence[CharItem],
    profile: dict,
    cam_model: LeftCamModel,
    det_cfg: DetectorConfig,
    marlin: Optional[PersistentMarlinClient],
    cam: Optional[CameraClient],
    log_dir: Path,
    initial_dz: float = 0.0,
    max_retries: int = 2,
    dz_step_faint: float = -0.06,
    dz_step_air: float = -0.10,
    dz_min: float = -0.45,
    settle_s: float = 0.32,
    park_xy: Tuple[float, float] = (20.0, 200.0),
    end_z: float = 125.0,
    check_z: Optional[float] = -6.0,
    safe_x_max: float = 205.0,
    continue_on_stray: bool = False,
    dry_run: bool = False,
) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    events_path = log_dir / "events.jsonl"
    events: List[dict] = []
    tiles: List[Image.Image] = []

    gp = profile["gel_pen_pressure"]
    z_lift_clear = float(gp["z_lift_clear"])
    z_min_clamp = float(gp["z_min_clamp"])
    travel_f = float(gp["feed_travel"])
    z_f = float(gp["feed_z"])

    def _log(evt: dict) -> None:
        evt["ts"] = round(time.time(), 3)
        events.append(evt)
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evt, ensure_ascii=False) + "\n")

    # 按行分组
    lines_map: Dict[int, List[CharItem]] = {}
    for it in items:
        lines_map.setdefault(it.line_idx, []).append(it)
    line_ids = sorted(lines_map.keys())

    if events_path.exists():
        events_path.unlink()

    # 允许显式传入正 initial_dz（如 +0.25 故意浅写自恢复测试）；自动回调上限仍锁死 <= 0.0
    dz_corr = max(float(dz_min), min(0.60, float(initial_dz)))
    consecutive_heavy = 0
    drawn_chars: List[CharItem] = []
    wrote_first = False
    cur_xy = (float(items[0].cx), float(items[0].cy)) if items else park_xy
    halted_reason: Optional[str] = None
    total_retries = 0
    total_gcode_lines = 0

    def _check_z_at(x: float, y: float) -> float:
        if check_z is not None:
            return round(max(z_min_clamp, float(check_z)), 2)
        return round(max(z_min_clamp, bed_z_touch(profile, x, y) + z_lift_clear), 2)

    def _send(lines_g: List[str]) -> None:
        nonlocal total_gcode_lines
        total_gcode_lines += len(lines_g)
        if not dry_run and marlin is not None:
            marlin.send_lines(lines_g)

    def _inspect_and_correct(target: CharItem, allow_peek_move: bool = False) -> Tuple[bool, Optional[str]]:
        """返回 (should_continue, halt_reason_or_None)。"""
        nonlocal dz_corr, consecutive_heavy, cur_xy, total_retries
        assert cam is not None

        if allow_peek_move:
            peek_x = max(cur_xy[0], min(safe_x_max, target.cx - cam_model.dx_mm))
            peek_y = target.cy - cam_model.dy_mm
            zc = _check_z_at(peek_x, peek_y)
            _send([
                f"G0 Z{zc:.2f} F{z_f:.0f}",
                f"G0 X{peek_x:.3f} Y{peek_y:.3f} F{travel_f:.0f}",
                "M400",
            ])
            cur_xy = (peek_x, peek_y)
        else:
            if not dry_run and marlin is not None:
                marlin.sync_wait()

        # 若仍不可观测则先移到目标正上方观测位
        if not cam_model.is_bbox_observable(target.bbox, cur_xy[0], cur_xy[1]):
            peek_x = min(safe_x_max, target.cx - cam_model.dx_mm)
            peek_y = target.cy - cam_model.dy_mm
            zc = _check_z_at(peek_x, peek_y)
            _send([f"G0 Z{zc:.2f} F{z_f:.0f}", f"G0 X{peek_x:.3f} Y{peek_y:.3f} F{travel_f:.0f}", "M400"])
            cur_xy = (peek_x, peek_y)

        attempt = 0
        while True:
            gray, rgb = cam.capture_fresh(settle_s=settle_s)
            ev = evaluate_char_ink(gray, rgb, cam_model, cur_xy[0], cur_xy[1], target, drawn_chars, det_cfg)
            target.final_metrics = {
                "coverage": round(ev.coverage, 3),
                "mean_dark": round(ev.mean_dark, 1),
                "p90_dark": round(ev.p90_dark, 1),
                "bg": round(ev.bg, 1),
                "stray_ratio": round(ev.stray_ratio, 4),
                "stray_px": ev.stray_px,
            }
            tag = f"a{attempt}" if attempt > 0 else "init"
            tiles.append(render_audit_tile(target, ev, dz_corr, tag))
            _log({
                "event": "inspect",
                "char_idx": target.char_idx,
                "line_idx": target.line_idx,
                "char": target.char,
                "attempt": attempt,
                "verdict": ev.verdict,
                "dz_corr": round(dz_corr, 3),
                "pen_xy": [round(cur_xy[0], 2), round(cur_xy[1], 2)],
                **target.final_metrics,
            })

            if ev.verdict == "SOLID":
                target.verdict = "FIXED" if attempt > 0 else "SOLID"
                if ev.mean_dark >= det_cfg.thresh_heavy:
                    consecutive_heavy += 1
                    if consecutive_heavy >= 4:
                        new_dz = min(0.0, dz_corr + 0.015)
                        if abs(new_dz - dz_corr) > 1e-4:
                            _log({"event": "dz_relax", "old": round(dz_corr, 3), "new": round(new_dz, 3)})
                            dz_corr = new_dz
                        consecutive_heavy = 0
                else:
                    consecutive_heavy = 0
                return True, None

            if ev.verdict == "STRAY_ANOMALY":
                target.verdict = "STRAY_ANOMALY"
                consecutive_heavy = 0
                save_audit_strip(tiles, log_dir / "audit_strip.png")
                if not continue_on_stray:
                    return False, f"STRAY_ANOMALY on char #{target.char_idx} ({target.char}): stray_ratio={ev.stray_ratio:.3f}, px={ev.stray_px}"
                return True, None

            # FAINT 或 AIR_DROPOUT → 自动补笔压深重试
            consecutive_heavy = 0
            limit = max(3, int(max_retries)) if ev.verdict == "AIR_DROPOUT" else int(max_retries)
            if attempt >= limit:
                target.verdict = f"{ev.verdict}_EXHAUSTED"
                if ev.verdict == "AIR_DROPOUT":
                    save_audit_strip(tiles, log_dir / "audit_strip.png")
                    return False, f"AIR_DROPOUT persisted after {limit} retries on char #{target.char_idx} ({target.char})"
                return True, None

            step = float(dz_step_air) if ev.verdict == "AIR_DROPOUT" else float(dz_step_faint)
            new_dz = max(float(dz_min), dz_corr + step)
            _log({
                "event": "retry",
                "char_idx": target.char_idx,
                "char": target.char,
                "reason": ev.verdict,
                "attempt": attempt + 1,
                "dz_old": round(dz_corr, 3),
                "dz_new": round(new_dz, 3),
            })
            dz_corr = new_dz
            target.retries += 1
            total_retries += 1
            target.last_dz = dz_corr
            attempt += 1

            # 重写目标字符并移回摄像头中心复核！
            re_gc = build_char_gcode(target, profile, dz_corr=dz_corr, cold_start=False)
            _send(re_gc)
            peek_x = min(safe_x_max, target.cx - cam_model.dx_mm)
            peek_y = target.cy - cam_model.dy_mm
            zc = _check_z_at(peek_x, peek_y)
            _send([
                f"G0 Z{zc:.2f} F{z_f:.0f}",
                f"G0 X{peek_x:.3f} Y{peek_y:.3f} F{travel_f:.0f}",
                "M400",
            ])
            cur_xy = (peek_x, peek_y)

    # ---- 执行闭环书写 ----
    try:
        if not dry_run and marlin is not None and cam is not None:
            marlin.connect()
            cam.start_keepalive()

        init_gc = clamp_gcode_z([
            "G21", "G90", "M211 S0", "M201 X1000 Y800 Z150",
            "G0 Z8.00 F960", "M400",
        ], z_min_clamp=z_min_clamp)
        _send(init_gc)

        for lid in line_ids:
            line_chars = lines_map[lid]
            pending: List[CharItem] = []

            for ch_item in line_chars:
                is_first = not wrote_first
                wrote_first = True
                ch_item.last_dz = dz_corr
                ch_gc = build_char_gcode(
                    ch_item, profile, dz_corr=dz_corr,
                    cold_start=(is_first and abs(dz_corr) < 1e-6),
                )
                _send(ch_gc)
                cur_xy = extract_last_xy(ch_gc, cur_xy)
                drawn_chars.append(ch_item)
                pending.append(ch_item)

                if dry_run:
                    ch_item.verdict = "DRY_RUN"
                    continue

                # 零抬笔流式检测：凡已落入左侧镜头甜蜜区的待检字符立刻验收/纠正！
                still_pending: List[CharItem] = []
                for p in pending:
                    if cam_model.is_in_sweet_spot(p.bbox, cur_xy[0], cur_xy[1]):
                        ok, reason = _inspect_and_correct(p, allow_peek_move=False)
                        if not ok:
                            halted_reason = reason
                            break
                    else:
                        still_pending.append(p)
                pending = still_pending
                if halted_reason:
                    break

            if halted_reason:
                break

            # 行尾低空顺滑右移扫查：逐一验收末尾未被自然覆盖的 3~4 字！
            if not dry_run:
                while pending:
                    p = pending.pop(0)
                    if cam_model.is_in_sweet_spot(p.bbox, cur_xy[0], cur_xy[1]):
                        ok, reason = _inspect_and_correct(p, allow_peek_move=False)
                    else:
                        ok, reason = _inspect_and_correct(p, allow_peek_move=True)
                    if not ok:
                        halted_reason = reason
                        break
            if halted_reason:
                break

        if halted_reason:
            _log({"event": "safe_halt", "reason": halted_reason})
            if not dry_run and marlin is not None:
                marlin.safe_lift_and_close(lift_z=125.0)
        else:
            footer_gc = clamp_gcode_z([
                f"G0 Z{max(10.0, float(end_z)):.2f} F960",
                f"G0 X{park_xy[0]:.2f} Y{park_xy[1]:.2f} F4500",
                "M400",
                "M300 S1400 P100",
            ], z_min_clamp=z_min_clamp)
            _send(footer_gc)
            if not dry_run and marlin is not None:
                marlin.flush()
                marlin.sock.close()
                marlin.sock = None

    except KeyboardInterrupt:
        halted_reason = "KeyboardInterrupt"
        _log({"event": "abort", "reason": halted_reason})
        if not dry_run and marlin is not None:
            marlin.emergency_stop()
            marlin.safe_lift_and_close(lift_z=125.0)
    except Exception as exc:
        halted_reason = f"Exception: {exc}"
        _log({"event": "error", "reason": halted_reason})
        if not dry_run and marlin is not None:
            marlin.emergency_stop()
            marlin.safe_lift_and_close(lift_z=125.0)
        raise
    finally:
        if cam is not None:
            cam.stop_keepalive()

    if tiles:
        save_audit_strip(tiles, log_dir / "audit_strip.png")

    verdict_counts: Dict[str, int] = {}
    for it in items:
        verdict_counts[it.verdict] = verdict_counts.get(it.verdict, 0) + 1

    summary = {
        "dry_run": dry_run,
        "chars_total": len(items),
        "lines_total": len(line_ids),
        "gcode_lines_emitted": total_gcode_lines,
        "total_retries": total_retries,
        "final_dz_corr": round(dz_corr, 3),
        "verdict_counts": verdict_counts,
        "halted": halted_reason is not None,
        "halted_reason": halted_reason,
        "events_path": str(events_path),
        "audit_strip_path": str(log_dir / "audit_strip.png") if tiles else None,
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ==============================================================================
# CLI 入口
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Vyper 左侧摄像头实时闭环写字与自动补笔/压深引擎")
    ap.add_argument("--text", type=str, required=True, help="待书写文本（支持 \\n 换行）")
    ap.add_argument("--style", type=str, default="user_cn", choices=sorted(hh.STYLE_PRESETS.keys()))
    ap.add_argument("--size", type=float, default=9.0, help="字高 mm")
    ap.add_argument("--x", type=float, default=48.0, help="起点 X mm")
    ap.add_argument("--y", type=float, default=105.0, help="首行基线 Y mm")
    ap.add_argument("--line-spacing", type=float, default=None, help="行距 mm")
    ap.add_argument("--max-width", type=float, default=130.0, help="最大行宽 mm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host", type=str, default="192.168.1.107")
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--http-port", type=int, default=80)
    ap.add_argument("--rotate", type=int, default=90)
    ap.add_argument("--dx-mm", type=float, default=-39.27, help="X_cam - X_pen mm (#119 left mount cal)")
    ap.add_argument("--dy-mm", type=float, default=-4.02, help="Y_cam - Y_pen mm (#119 left mount cal)")
    ap.add_argument("--px-per-mm-x", type=float, default=10.307)
    ap.add_argument("--px-per-mm-y", type=float, default=10.487)
    ap.add_argument("--theta-deg", type=float, default=0.36)
    ap.add_argument("--v-min-px", type=int, default=320)
    ap.add_argument("--initial-dz", type=float, default=0.0, help="起始 Z 偏移（可用于测试浅写自恢复！）")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--dz-step-faint", type=float, default=-0.06)
    ap.add_argument("--dz-step-air", type=float, default=-0.10)
    ap.add_argument("--dz-min", type=float, default=-0.45)
    ap.add_argument("--r-tol-mm", type=float, default=0.9)
    ap.add_argument("--hp-sigma", type=float, default=18.0)
    ap.add_argument("--no-highpass", action="store_true")
    ap.add_argument("--thresh-ink", type=float, default=10.0)
    ap.add_argument("--thresh-solid", type=float, default=15.0)
    ap.add_argument("--thresh-heavy", type=float, default=34.0)
    ap.add_argument("--thresh-stray", type=float, default=0.08)
    ap.add_argument("--settle-s", type=float, default=0.32)
    ap.add_argument("--park-x", type=float, default=65.0)
    ap.add_argument("--park-y", type=float, default=170.0)
    ap.add_argument("--end-z", type=float, default=125.0)
    ap.add_argument("--check-z", type=float, default=-6.0, help="观测/补笔移动高度 mm（默认 -6.0 匹配 #119 标定，~8mm 离纸）")
    ap.add_argument("--continue-on-stray", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log-dir", type=str, default=str(Path(__file__).resolve().parent / "closed_loop_logs"))
    args = ap.parse_args()

    prof = bd.load_brush_profile()
    txt = args.text.replace("\\n", "\n")
    breaths, meta = hh.text_to_human_breaths(
        txt,
        x_start=args.x,
        y_baseline=args.y,
        char_h_mm=args.size,
        line_spacing_mm=args.line_spacing,
        max_width_mm=args.max_width,
        seed=args.seed,
        style=args.style,
    )
    items = group_breaths_by_char(breaths)
    print(f"[closed_loop] style={args.style} chars={len(items)} breaths={len(breaths)} missing={meta.get('missing', [])}")

    cam_model = LeftCamModel(
        rotate=args.rotate,
        dx_mm=args.dx_mm,
        dy_mm=args.dy_mm,
        px_per_mm_x=args.px_per_mm_x,
        px_per_mm_y=args.px_per_mm_y,
        theta_deg=args.theta_deg,
        v_min_px=args.v_min_px,
    )
    det_cfg = DetectorConfig(
        r_tol_mm=args.r_tol_mm,
        hp_sigma=args.hp_sigma,
        use_highpass=(not args.no_highpass),
        thresh_ink=args.thresh_ink,
        thresh_solid=args.thresh_solid,
        thresh_heavy=args.thresh_heavy,
        thresh_stray_ratio=args.thresh_stray,
    )
    marlin = None if args.dry_run else PersistentMarlinClient(args.host, port=args.port)
    cam = None if args.dry_run else CameraClient(args.host, http_port=args.http_port, rotate=args.rotate)
    cam_desc = f"http://{args.host}{'' if int(args.http_port) == 80 else f':{args.http_port}'}/api/cam/snapshot?rotate={int(args.rotate)}"
    print(f"[closed_loop] cam={cam_desc} dx={args.dx_mm} dy={args.dy_mm} ppm=({args.px_per_mm_x},{args.px_per_mm_y}) check_z={args.check_z} initial_dz={args.initial_dz}")

    summary = run_closed_loop(
        items=items,
        profile=prof,
        cam_model=cam_model,
        det_cfg=det_cfg,
        marlin=marlin,
        cam=cam,
        log_dir=Path(args.log_dir),
        initial_dz=args.initial_dz,
        max_retries=args.max_retries,
        dz_step_faint=args.dz_step_faint,
        dz_step_air=args.dz_step_air,
        dz_min=args.dz_min,
        settle_s=args.settle_s,
        park_xy=(args.park_x, args.park_y),
        end_z=args.end_z,
        check_z=args.check_z,
        continue_on_stray=args.continue_on_stray,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["halted"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
