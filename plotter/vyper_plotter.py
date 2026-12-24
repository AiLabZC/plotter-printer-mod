#!/usr/bin/env python3
"""
Anycubic Vyper Mac 写字机控制工具 (vyper_plotter.py)
====================================================
专为刷入自定义 Marlin 2.1 CNC/Laser 固件的 Anycubic Vyper 设计，原生运行于 macOS：
  1. status    : 只读检测 Vyper USB 连接、固件信息、当前坐标与限位状态（不移动电机）
  2. calibrate : 键盘交互点动对刀（移动笔尖轻触纸面设为写字原点）
  3. text      : 中英文/多行文字直接转矢量路径（支持空心轮廓或斜线实心填充）
  4. svg       : SVG 矢量图转写字机 G-code（支持 path/rect/circle/line/polyline/polygon）
  5. demo      : 内置校准网格、星形、螺旋、你好 Vyper 测试图
  6. stream    : 将任意 .gcode 文件安全流式发送到 Vyper（带实时进度与 Ctrl+C 急停自动抬笔）

默认工作流（最安全、不碰纸夹）：
  - 先把笔尖移到纸张左下角并轻轻接触纸面（可用 calibrate 模式或手拧丝杆）
  - 运行带 --run 的命令，程序会自动将当前点设为 (0,0,0) → 抬笔 → 按最优路径书写 → 完成后抬笔 15mm 返回原点！
"""

import argparse
import fcntl
import glob
import math
import os
import re
import select
import signal
import socket
import struct
import sys
import termios
import time
import tty
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# ==============================================================================
# 1. macOS 串口通信封装（零第三方依赖，直接调用 termios + IOSSIOSPEED）
# ==============================================================================
IOSSIOSPEED = 0x80045402

DEFAULT_FONTS = {
    "light": "/System/Library/Fonts/STHeiti Light.ttc",
    "hei":   "/System/Library/Fonts/STHeiti Medium.ttc",
    "song":  "/System/Library/Fonts/Supplemental/Songti.ttc",
    "sans":  "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "arial": "/System/Library/Fonts/Supplemental/Arial.ttf",
}


def parse_wifi_target(spec: str) -> Tuple[str, int]:
    """解析 ESP3D Wi-Fi 目标地址，支持 192.168.1.50 / 192.168.1.50:8888 / tcp://192.168.1.50:8888"""
    s = spec.strip()
    for prefix in ("tcp://", "wifi://", "socket://"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
    if ":" in s:
        host, p = s.rsplit(":", 1)
        return host.strip(), int(p)
    return s, 8888


def is_wifi_spec(port: Optional[str]) -> bool:
    if not port:
        return False
    p = port.strip()
    if p.startswith("/dev/"):
        return False
    return p.lower().startswith(("tcp://", "wifi://", "socket://")) or bool(
        re.fullmatch(r"[A-Za-z0-9._-]+(:\d+)?", p)
    )


def find_vyper_port(explicit_port: Optional[str] = None) -> str:
    if explicit_port:
        if is_wifi_spec(explicit_port):
            return explicit_port.strip()
        if not os.path.exists(explicit_port):
            raise FileNotFoundError(f"指定的串口不存在: {explicit_port}")
        return explicit_port
    # 环境变量 VYPER_WIFI 支持全局无线模式
    env_wifi = os.environ.get("VYPER_WIFI", "").strip()
    if env_wifi:
        return env_wifi
    # 如果本地存在 wifi_config.json 且优先无线（或未插 USB 线），自动使用 ESP3D Wi-Fi
    wifi_cfg = Path(__file__).resolve().parent / "wifi_config.json"
    candidates = sorted(
        p for p in glob.glob("/dev/cu.*")
        if any(k in p.lower() for k in ("usbserial", "wchusbserial", "ch34", "slab", "cp210", "ftdi"))
    )
    if not candidates and wifi_cfg.exists():
        import json
        cfg = json.loads(wifi_cfg.read_text(encoding="utf-8"))
        if cfg.get("host"):
            return f"{cfg['host']}:{cfg.get('port', 8888)}"
    if not candidates:
        all_cu = sorted(glob.glob("/dev/cu.*"))
        raise RuntimeError(
            "未检测到 Vyper USB 串口（/dev/cu.usbserial-*），也未指定 --wifi ESP3D 地址。\n"
            f"当前系统可见串口: {all_cu}"
        )
    return candidates[0]


class VyperSerial:
    """统一通信封装：透明支持 macOS USB 串口 (/dev/cu.*) 与 ESP3D Wi-Fi TCP (IP:8888)"""
    def __init__(self, port: Optional[str] = None, baud: int = 115200):
        self.port = find_vyper_port(port)
        self.baud = baud
        self.is_tcp = is_wifi_spec(self.port)
        self.fd: Optional[int] = None
        self.sock: Optional[socket.socket] = None

    def write_raw(self, data: bytes):
        if self.is_tcp:
            self.sock.sendall(data)
        else:
            os.write(self.fd, data)

    def read_raw(self, n: int = 4096) -> bytes:
        if self.is_tcp:
            try:
                return self.sock.recv(n)
            except BlockingIOError:
                return b""
        return os.read(self.fd, n)

    def open(self):
        if self.is_tcp:
            host, tcp_port = parse_wifi_target(self.port)
            s = socket.create_connection((host, tcp_port), timeout=5.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setblocking(False)
            self.sock = s
            self.fd = s.fileno()
            time.sleep(0.25)
            self._drain(0.25)
        else:
            self.fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(self.fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            fcntl.ioctl(self.fd, IOSSIOSPEED, struct.pack("I", self.baud))
            time.sleep(1.5)
            self._drain(0.3)
        # 轻量握手验证
        resp = self.send("M115", timeout=3.5)
        if "FIRMWARE_NAME" not in resp and "ok" not in resp:
            resp = self.send("M115", timeout=3.5)
        if "ok" not in resp:
            raise RuntimeError(f"连接 {self.port} 无有效 Marlin 响应，收到: {resp!r}")
        mode_tag = f"Wi-Fi {self.port}" if self.is_tcp else f"{self.port} @ {self.baud}"
        for line in resp.splitlines():
            if "FIRMWARE_NAME" in line:
                print(f"[已连接] {mode_tag} -> {line[:95]}")
                break

    def _drain(self, seconds: float = 0.2) -> str:
        buf = b""
        t_end = time.time() + seconds
        while time.time() < t_end:
            if select.select([self.fd], [], [], 0.05)[0]:
                chunk = self.read_raw(4096)
                if not chunk:
                    break
                buf += chunk
        return buf.decode("utf-8", errors="replace")

    def send(self, gcode: str, timeout: float = 20.0) -> str:
        clean = gcode.split(";")[0].strip()
        if not clean:
            return "ok"
        self.write_raw((clean + "\n").encode("ascii", errors="ignore"))
        buf = b""
        t_end = time.time() + timeout
        while time.time() < t_end:
            if select.select([self.fd], [], [], 0.05)[0]:
                chunk = self.read_raw(4096)
                if chunk:
                    buf += chunk
                    text = buf.decode("utf-8", errors="replace")
                    if any(ln.strip() == "ok" or ln.strip().startswith("ok ") for ln in text.splitlines()):
                        return text
                    if "Error:" in text or "!!" in text:
                        raise RuntimeError(f"固件报错 ({clean}): {text.strip()}")
                elif self.is_tcp:
                    raise ConnectionError(f"ESP3D Wi-Fi 连接已断开 ({self.port})")
        raise TimeoutError(f"指令超时 ({clean}): 已收到 {buf.decode('utf-8', errors='replace')!r}")

    def emergency_lift(self, lift_mm: float = 12.0):
        """Ctrl+C 急停并自动抬笔，防止笔尖在纸上渗墨"""
        if self.fd is None:
            return
        try:
            self.write_raw(b"M410\n")  # Emergency Parser 立即急停队列
            time.sleep(0.15)
            self._drain(0.2)
            self.send("G91", timeout=3.0)
            self.send(f"G0 Z{lift_mm:.2f} F600", timeout=5.0)
            self.send("G90", timeout=3.0)
            print(f"\n[安全急停] 已停止运动并将笔抬高 +{lift_mm:.1f} mm。")
        except Exception as e:
            print(f"\n[安全急停异常] {e}")

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
            self.fd = None
        elif self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ==============================================================================
# 2. 矢量路径处理：文字转路径 / 填充阴影线 / SVG 解析 / 路径排序优化
# ==============================================================================
Polyline = np.ndarray  # shape (N, 2)


def hatch_polygons(polygons: List[Polyline], spacing: float = 0.6, angle_deg: float = 45.0) -> List[Polyline]:
    """用扫描线法为封闭多边形生成斜线实心填充（支持带孔洞的中文字形，奇偶规则）"""
    if spacing <= 0 or not polygons:
        return []
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    rot = np.array([[ca, -sa], [sa, ca]])
    inv = rot.T

    rot_polys = [p @ rot.T for p in polygons if len(p) >= 3]
    if not rot_polys:
        return []

    all_y = np.concatenate([p[:, 1] for p in rot_polys])
    y_min, y_max = float(all_y.min()), float(all_y.max())

    # 收集所有多边形边
    edges = []
    for p in rot_polys:
        pts = p if np.allclose(p[0], p[-1]) else np.vstack([p, p[0]])
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if y1 != y2:
                edges.append((x1, y1, x2, y2))

    hatches: List[Polyline] = []
    y = y_min + spacing * 0.5
    flip = False
    while y < y_max:
        xs = []
        for x1, y1, x2, y2 in edges:
            if (y1 <= y < y2) or (y2 <= y < y1):
                t = (y - y1) / (y2 - y1)
                xs.append(x1 + t * (x2 - x1))
        xs.sort()
        segs = []
        for i in range(0, len(xs) - 1, 2):
            xa, xb = xs[i], xs[i + 1]
            if xb - xa > 0.15:
                segs.append((xa, xb))
        if flip:
            segs.reverse()
        for xa, xb in segs:
            pts = np.array([[xb, y], [xa, y]] if flip else [[xa, y], [xb, y]])
            hatches.append(pts @ inv.T)
        flip = not flip
        y += spacing
    return hatches


def text_to_polylines(
    text: str,
    font_key: str = "pen",
    line_spacing: float = 1.35,
    fill_spacing: float = 0.0,
    fill_angle: float = 45.0,
) -> List[Polyline]:
    """将中英文多行文本转为矢量折线（默认 pen 自然行楷笔锋，零空心！）"""
    if font_key in ("pen", "free", "neat", "stroke", "single", "stroke-futural", "stroke-cursive", "cursive", "stroke-hand"):
        import single_stroke_font as ssf
        if font_key in ("free", "stroke-cursive", "cursive", "stroke-hand"):
            pname = "free"
        elif font_key in ("neat", "stroke-futural"):
            pname = "neat"
        else:
            pname = "pen"
        hstyle = ssf.HANDWRITING_PRESETS[pname]["hershey"]
        return ssf.text_to_single_stroke_polylines(
            text, font_mm=10.0, line_spacing=line_spacing, humanize=0.65, hershey_style=hstyle, preset_name=pname
        )

    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    font_path = DEFAULT_FONTS.get(font_key, font_key)
    if not os.path.exists(font_path):
        # 回退查找可用中文字体
        for fp in DEFAULT_FONTS.values():
            if os.path.exists(fp):
                font_path = fp
                break
    prop = FontProperties(fname=font_path)

    lines = text.replace("\\n", "\n").splitlines()
    raw_polys: List[Polyline] = []
    font_size = 20.0
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        y_offset = -idx * font_size * line_spacing
        tp = TextPath((0, y_offset), line, size=font_size, prop=prop)
        for poly in tp.to_polygons():
            if len(poly) >= 2:
                # 闭合轮廓
                if not np.allclose(poly[0], poly[-1], atol=1e-4):
                    poly = np.vstack([poly, poly[0]])
                raw_polys.append(np.asarray(poly, dtype=float))

    result = list(raw_polys)
    if fill_spacing > 0:
        # 填充线间距需先在归一化前换算，这里在外部缩放后再做更精确 -> 返回原始轮廓即可
        pass
    return result


def svg_to_polylines(svg_path: str, sample_step_px: float = 1.2) -> List[Polyline]:
    """解析常见 SVG 文件（path/line/polyline/polygon/rect/circle/ellipse）为矢量折线"""
    from svgpathtools import svg2paths2

    paths, _, svg_attrs = svg2paths2(svg_path)
    polylines: List[Polyline] = []
    for path in paths:
        for sub in path.continuous_subpaths():
            length = sub.length()
            if length <= 1e-6:
                continue
            n_pts = max(2, int(math.ceil(length / sample_step_px)) + 1)
            pts = []
            for i in range(n_pts):
                c = sub.point(i / (n_pts - 1))
                # SVG Y 轴向下，转为写字机 Y 轴向上
                pts.append([c.real, -c.imag])
            arr = np.asarray(pts, dtype=float)
            # 简单抽稀极近重复点
            keep = [arr[0]]
            for p in arr[1:]:
                if np.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > 1e-4:
                    keep.append(p)
            if len(keep) >= 2:
                polylines.append(np.asarray(keep, dtype=float))
    return polylines


def demo_polylines(name: str) -> List[Polyline]:
    """内置测试与校准图形"""
    if name == "grid":
        # 60x60mm 校准方框 + 十字准星 + 中心圆 + 4角标记
        polys = [
            np.array([[0, 0], [60, 0], [60, 60], [0, 60], [0, 0]], dtype=float),
            np.array([[30, 5], [30, 55]], dtype=float),
            np.array([[5, 30], [55, 30]], dtype=float),
        ]
        th = np.linspace(0, 2 * math.pi, 73)
        polys.append(np.column_stack([30 + 18 * np.cos(th), 30 + 18 * np.sin(th)]))
        polys.append(np.column_stack([30 + 8 * np.cos(th), 30 + 8 * np.sin(th)]))
        return polys
    elif name == "star":
        pts = []
        for i in range(11):
            r = 45.0 if i % 2 == 0 else 18.0
            a = math.radians(90 + i * 36)
            pts.append([50 + r * math.cos(a), 50 + r * math.sin(a)])
        return [np.array(pts, dtype=float)]
    elif name == "spiral":
        t = np.linspace(0, 10 * math.pi, 600)
        r = 3.0 + 1.4 * t
        return [np.column_stack([50 + r * np.cos(t), 50 + r * np.sin(t)])]
    elif name == "hello":
        return text_to_polylines("你好 Vyper!\nHello Plotter", font_key="light")
    else:
        raise ValueError(f"未知 demo: {name}（可选: grid, star, spiral, hello）")


# ==============================================================================
# 2.5 大幅面纸张排版 & 分区拼接引擎 (支持 A3 / A3-landscape / A4)
# ==============================================================================
PAPER_SPECS = {
    # (设计画布宽, 设计画布高, 是否横向画布需自动旋转90°竖向进纸)
    "a3":           (297.0, 420.0, False),
    "a3-landscape": (420.0, 297.0, True),
    "a3-land":      (420.0, 297.0, True),
    "a4":           (210.0, 297.0, False),
    "a4-landscape": (297.0, 210.0, True),
    "a4-land":      (297.0, 210.0, True),
}


def _clip_segment_liang_barsky(
    x0: float, y0: float, x1: float, y1: float,
    xmin: float, ymin: float, xmax: float, ymax: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Liang-Barsky 精确线段裁剪，返回裁剪后的 (cx0, cy0, cx1, cy1) 或 None"""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p) < 1e-12:
            if q < -1e-9:
                return None
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    if t0 > t1 + 1e-12:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def clip_polylines_to_rect(
    polylines: List[Polyline],
    xmin: float, ymin: float, xmax: float, ymax: float,
) -> List[Polyline]:
    """将折线集合精确裁剪到矩形区域，并保持区段内笔画连续不断裂"""
    clipped: List[Polyline] = []
    eps = 1e-4
    for poly in polylines:
        if len(poly) < 2:
            continue
        cur_pts: List[List[float]] = []
        for i in range(len(poly) - 1):
            seg = _clip_segment_liang_barsky(
                float(poly[i, 0]), float(poly[i, 1]),
                float(poly[i + 1, 0]), float(poly[i + 1, 1]),
                xmin - eps, ymin - eps, xmax + eps, ymax + eps,
            )
            if seg is None:
                if len(cur_pts) >= 2:
                    clipped.append(np.asarray(cur_pts, dtype=float))
                cur_pts = []
                continue
            sx, sy, ex, ey = seg
            # 钳位到精确边界，避免 -0.0001
            sx = min(max(sx, xmin), xmax)
            sy = min(max(sy, ymin), ymax)
            ex = min(max(ex, xmin), xmax)
            ey = min(max(ey, ymin), ymax)
            if math.hypot(ex - sx, ey - sy) < 1e-5:
                continue
            if not cur_pts:
                cur_pts = [[sx, sy], [ex, ey]]
            else:
                if math.hypot(sx - cur_pts[-1][0], sy - cur_pts[-1][1]) <= 1e-3:
                    cur_pts.append([ex, ey])
                else:
                    if len(cur_pts) >= 2:
                        clipped.append(np.asarray(cur_pts, dtype=float))
                    cur_pts = [[sx, sy], [ex, ey]]
        if len(cur_pts) >= 2:
            clipped.append(np.asarray(cur_pts, dtype=float))
    return clipped


def layout_on_paper(
    polylines: List[Polyline],
    paper: str,
    margin: float = 15.0,
    target_width: Optional[float] = None,
    target_height: Optional[float] = None,
    align: str = "center",
    x0: float = 0.0,
    y0: float = 0.0,
    auto_rotate: bool = True,
) -> Tuple[List[Polyline], Tuple[float, float], Tuple[float, float], bool]:
    """
    将矢量路径排版到标准纸张（如 A3 297×420 mm）。
    返回: (纸面绝对坐标路径, 实际画面(W,H), 物理进纸尺寸(sheet_W, sheet_H), 是否执行了90°旋转)
    """
    if not polylines:
        raise ValueError("没有提取到任何可绘制的矢量路径！")
    design_w, design_h, is_landscape = PAPER_SPECS[paper]
    usable_w = max(design_w - 2.0 * margin, 10.0)
    usable_h = max(design_h - 2.0 * margin, 10.0)

    all_pts = np.vstack(polylines)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    w, h = max(float(xmax - xmin), 1e-6), max(float(ymax - ymin), 1e-6)

    if target_width is not None:
        scale = target_width / w
    elif target_height is not None:
        scale = target_height / h
    else:
        scale = min(usable_w / w, usable_h / h)

    if w * scale > usable_w + 1e-6 or h * scale > usable_h + 1e-6:
        scale = min(usable_w / w, usable_h / h)
        print(f"[纸面限幅] 超出 {paper.upper()} 安全边距区域({usable_w:.0f}×{usable_h:.0f}mm)，已自动等比缩放到 {w*scale:.1f}×{h*scale:.1f} mm")

    art_w, art_h = w * scale, h * scale
    if align == "center":
        ox = (design_w - art_w) * 0.5 + x0
        oy = (design_h - art_h) * 0.5 + y0
    else:
        ox = margin + x0
        oy = margin + y0

    placed: List[Polyline] = []
    for p in polylines:
        placed.append(np.column_stack([(p[:, 0] - xmin) * scale + ox, (p[:, 1] - ymin) * scale + oy]))

    rotated = False
    sheet_w, sheet_h = design_w, design_h
    if is_landscape and auto_rotate:
        # 逆时针旋转 90° 落到 297×420 竖放纸面，避免 420mm 宽纸卡住 Vyper 两侧 Z 龙门立柱
        rot_placed: List[Polyline] = []
        for p in placed:
            rot_placed.append(np.column_stack([design_h - p[:, 1], p[:, 0]]))
        placed = rot_placed
        sheet_w, sheet_h = design_h, design_w
        art_w, art_h = art_h, art_w
        rotated = True

    return placed, (art_w, art_h), (sheet_w, sheet_h), rotated


def make_reg_cross(cx: float, cy: float, half: float = 1.5) -> List[Polyline]:
    """生成微小十字对位标记（3mm×3mm），方便下一分区用笔尖直接肉眼对准"""
    return [
        np.array([[cx - half, cy], [cx + half, cy]], dtype=float),
        np.array([[cx, cy - half], [cx, cy + half]], dtype=float),
    ]


def build_paper_tiles(
    sheet_polys: List[Polyline],
    sheet_size: Tuple[float, float],
    margin: float = 15.0,
    tile_max: float = 215.0,
    tile_layout: str = "auto",
    reg_marks: bool = True,
) -> Tuple[List[dict], int, int]:
    """
    将纸面路径智能切分为适配 Vyper (≤245×245mm) 的分区。
    - tile_layout="auto": 根据实际画面范围计算最少移纸次数（如宽≤215mm 仅需 1×2 移纸一次，满版 A3 自动 2×2）
    - tile_layout="1x2" / "2x2" / "2x1" / "1x1": 强制按指定网格切分可写区域
    """
    sheet_w, sheet_h = sheet_size
    all_pts = np.vstack(sheet_polys)
    ax0, ay0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    ax1, ay1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())

    if tile_layout == "auto":
        bx0, by0, bx1, by1 = ax0, ay0, ax1, ay1
        nx = max(1, int(math.ceil((bx1 - bx0) / tile_max)))
        ny = max(1, int(math.ceil((by1 - by0) / tile_max)))
    else:
        m = re.fullmatch(r"(\d+)[xX](\d+)", tile_layout.strip())
        if not m:
            raise ValueError(f"无效的 --tile-layout: {tile_layout}（示例: auto, 1x2, 2x2）")
        nx, ny = int(m.group(1)), int(m.group(2))
        bx0, by0 = margin, margin
        bx1, by1 = sheet_w - margin, sheet_h - margin

    tw = (bx1 - bx0) / nx
    th = (by1 - by0) / ny
    if tw > 235.0 or th > 235.0:
        raise ValueError(
            f"单分区尺寸 {tw:.1f}×{th:.1f} mm 超出 Vyper 安全行程 (235×235 mm)！"
            "请改用 --tile-layout auto 或增大分区数（如 2x2）。"
        )

    tiles: List[dict] = []
    idx = 0
    for r in range(ny):          # r=0 下排 -> r=ny-1 上排
        for c in range(nx):      # c=0 左列 -> c=nx-1 右列
            idx += 1
            tx0 = bx0 + c * tw
            tx1 = bx0 + (c + 1) * tw
            ty0 = by0 + r * th
            ty1 = by0 + (r + 1) * th

            clipped_sheet = clip_polylines_to_rect(sheet_polys, tx0, ty0, tx1, ty1)
            local_polys = [np.column_stack([p[:, 0] - tx0, p[:, 1] - ty0]) for p in clipped_sheet]

            marks_sheet: List[Tuple[float, float, str]] = []
            marks_local: List[Polyline] = []
            if reg_marks and (nx * ny > 1) and local_polys:
                if c + 1 < nx:
                    marks_local.extend(make_reg_cross(tw, 0.0, half=1.5))
                    marks_sheet.append((tx1, ty0, f"右区#{idx + 1}原点"))
                if r + 1 < ny:
                    marks_local.extend(make_reg_cross(0.0, th, half=1.5))
                    marks_sheet.append((tx0, ty1, f"上区#{idx + nx}原点"))

            # 对齐指引文字
            if r == 0 and c == 0:
                align_hint = f"将笔尖轻触纸面坐标 X={tx0:.1f}mm, Y={ty0:.1f}mm（距纸张左边 {tx0:.1f}mm、底边 {ty0:.1f}mm）"
            elif c > 0:
                align_hint = (
                    f"向左移动 A3 纸约 {tw:.1f}mm，将笔尖精准对准【分区#{idx - 1}】右下角画出的十字 '+' "
                    f"(纸面 X={tx0:.1f}, Y={ty0:.1f}mm)"
                )
            else:
                align_hint = (
                    f"沿热床向后/前移动 A3 纸约 {th:.1f}mm，将笔尖精准对准【分区#{idx - nx}】左上角画出的十字 '+' "
                    f"(纸面 X={tx0:.1f}, Y={ty0:.1f}mm)"
                )

            tiles.append({
                "index": idx,
                "row": r + 1,
                "col": c + 1,
                "rect": (tx0, ty0, tx1, ty1),
                "size": (tw, th),
                "sheet_polys": clipped_sheet,
                "local_polys": local_polys,
                "marks_local": marks_local,
                "marks_sheet": marks_sheet,
                "align_hint": align_hint,
            })
    return tiles, nx, ny


def save_paper_preview(
    tiles: List[dict],
    sheet_size: Tuple[float, float],
    margin: float,
    paper_label: str,
    rotated: bool,
    out_png: str,
):
    """渲染完整 A3/A4 纸面排版 + 分区网格 + 对位十字预览图"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    sheet_w, sheet_h = sheet_size
    aspect = sheet_h / max(sheet_w, 1.0)
    fig_w = 7.5
    fig_h = max(6.0, min(11.0, fig_w * aspect * 0.92))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)

    # 纸张底板
    ax.add_patch(Rectangle((0, 0), sheet_w, sheet_h, facecolor="#ffffff", edgecolor="#222222", linewidth=1.8, zorder=1))
    ax.add_patch(
        Rectangle(
            (margin, margin), sheet_w - 2 * margin, sheet_h - 2 * margin,
            facecolor="none", edgecolor="#b0bec5", linestyle="--", linewidth=0.9, zorder=2,
        )
    )

    palette = ["#e3f2fd", "#e8f5e9", "#fff3e0", "#f3e5f5", "#e0f7fa", "#fce4ec"]
    stroke_colors = ["#1565c0", "#2e7d32", "#e65100", "#6a1b9a", "#00695c", "#ad1457"]
    total_strokes = 0

    for t in tiles:
        tx0, ty0, tx1, ty1 = t["rect"]
        idx = t["index"]
        bg = palette[(idx - 1) % len(palette)]
        sc = stroke_colors[(idx - 1) % len(stroke_colors)]

        ax.add_patch(
            Rectangle(
                (tx0, ty0), tx1 - tx0, ty1 - ty0,
                facecolor=bg, alpha=0.35, edgecolor=sc, linestyle="-.", linewidth=1.1, zorder=3,
            )
        )
        for p in t["sheet_polys"]:
            ax.plot(p[:, 0], p[:, 1], color=sc, linewidth=1.2, zorder=4)
            total_strokes += 1

        # 分区原点绿点与标签
        ax.scatter([tx0], [ty0], color="#2e7d32", s=45, zorder=6)
        ax.text(
            tx0 + 4.0, ty1 - 5.0,
            f"Tile #{idx} (R{t['row']}C{t['col']})\n{tx1-tx0:.0f}x{ty1-ty0:.0f}mm\nOrigin({tx0:.1f},{ty0:.1f})",
            fontsize=7.5, color=sc, va="top", ha="left", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=sc, alpha=0.82, linewidth=0.7),
            zorder=7,
        )
        # 对位十字红点
        for mx, my, _ in t["marks_sheet"]:
            ax.plot([mx - 4, mx + 4], [my, my], color="#d32f2f", linewidth=1.2, zorder=8)
            ax.plot([mx, mx], [my - 4, my + 4], color="#d32f2f", linewidth=1.2, zorder=8)

    ax.set_xlim(-12, sheet_w + 12)
    ax.set_ylim(-16, sheet_h + 14)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_xlabel(f"X - Vyper Gantry Width (mm) | Paper {sheet_w:.0f} mm")
    ax.set_ylabel(f"Y - Vyper Bed Feed Direction (mm) | Paper {sheet_h:.0f} mm")
    rot_tag = " [Auto-Rotated 90deg for Vyper Gantry]" if rotated else ""
    ax.set_title(
        f"Vyper {paper_label.upper()} Mode ({sheet_w:.0f}x{sheet_h:.0f}mm){rot_tag}\n"
        f"{len(tiles)} Tile(s) | {total_strokes} clipped strokes | Green=Tile Origin, Red+=Align Cross",
        fontsize=9.5,
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[纸面分区预览图已生成] {out_png}")


def fit_and_offset(
    polylines: List[Polyline],
    target_width: Optional[float] = None,
    target_height: Optional[float] = None,
    max_size: float = 180.0,
    x0: float = 0.0,
    y0: float = 0.0,
) -> Tuple[List[Polyline], Tuple[float, float]]:
    """统一缩放并平移到左下角 (x0, y0)，返回缩放后路径及 (实际宽, 实际高)"""
    if not polylines:
        raise ValueError("没有提取到任何可绘制的矢量路径！")
    all_pts = np.vstack(polylines)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    w, h = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)

    if target_width is not None:
        scale = target_width / w
    elif target_height is not None:
        scale = target_height / h
    else:
        scale = min(max_size / w, max_size / h) if max(w, h) > max_size else 1.0

    # 安全限制不超过 Vyper 有效打印范围
    if w * scale > 235.0 or h * scale > 235.0:
        scale = min(235.0 / w, 235.0 / h)
        print(f"[自动限幅] 尺寸超出 Vyper 平台，已自动缩放到 {w*scale:.1f} × {h*scale:.1f} mm")

    out = []
    for p in polylines:
        np_p = np.column_stack([(p[:, 0] - xmin) * scale + x0, (p[:, 1] - ymin) * scale + y0])
        out.append(np_p)
    return out, (w * scale, h * scale)


def simplify_polyline(pts: Polyline, tol: float = 0.08) -> Polyline:
    """Ramer-Douglas-Peucker 轻度抽稀，减少冗余微段、写字更流畅"""
    if len(pts) <= 2:
        return pts
    start, end = pts[0], pts[-1]
    vec = end - start
    seg_len = np.hypot(vec[0], vec[1])
    if seg_len < 1e-9:
        dists = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        dists = np.abs(vec[0] * (start[1] - pts[:, 1]) - (start[0] - pts[:, 0]) * vec[1]) / seg_len
    idx = int(np.argmax(dists))
    if dists[idx] > tol:
        left = simplify_polyline(pts[: idx + 1], tol)
        right = simplify_polyline(pts[idx:], tol)
        return np.vstack([left[:-1], right])
    return np.vstack([start, end])


def optimize_paths(polylines: List[Polyline], merge_tol: float = 0.15) -> List[Polyline]:
    """贪心最近邻排序 + 自动反转笔画方向 + 合并极近连接，大幅减少空移抬笔"""
    remaining = [simplify_polyline(p, 0.08) for p in polylines if len(p) >= 2]
    if not remaining:
        return []
    ordered: List[Polyline] = []
    cur = np.array([0.0, 0.0])
    while remaining:
        best_i, best_d, best_rev = 0, float("inf"), False
        for i, p in enumerate(remaining):
            d_start = float(np.hypot(p[0, 0] - cur[0], p[0, 1] - cur[1]))
            if d_start < best_d:
                best_i, best_d, best_rev = i, d_start, False
            d_end = float(np.hypot(p[-1, 0] - cur[0], p[-1, 1] - cur[1]))
            if d_end < best_d:
                best_i, best_d, best_rev = i, d_end, True
        chosen = remaining.pop(best_i)
        if best_rev:
            chosen = chosen[::-1].copy()
        if ordered and best_d <= merge_tol:
            ordered[-1] = np.vstack([ordered[-1], chosen[1:]])
        else:
            ordered.append(chosen)
        cur = ordered[-1][-1]
    return ordered


def polylines_to_gcode(
    polylines: List[Polyline],
    pen_up_z: float = 4.0,
    pen_down_z: float = 0.0,
    finish_z: float = 15.0,
    draw_speed: float = 1800.0,
    travel_speed: float = 4500.0,
    z_speed: float = 600.0,
    origin_mode: str = "current",
    z_slope_210: float = 0.0,
    park_xy: Tuple[float, float] = (0.0, 0.0),
    brush_cfg=None,
    stroke_profiles: Optional[List[Optional[np.ndarray]]] = None,
) -> Tuple[List[str], dict]:
    """生成干净、安全的 Marlin 写字机 G-code（支持左右床面 Z 斜率补偿 + 可选 3D 笔锋开关）"""
    def _z_at(x: float) -> float:
        if z_slope_210 == 0.0:
            return pen_down_z
        return pen_down_z + z_slope_210 * (max(0.0, min(210.0, x)) / 210.0)

    use_brush = brush_cfg is not None and getattr(brush_cfg, "mode", "off") != "off"
    if use_brush:
        import brush_dynamics as bd

    lines = [
        f"; Generated by vyper_plotter.py for Anycubic Vyper (brush={brush_cfg.mode if use_brush else 'off'})",
        "G21 ; 毫米模式",
        "G90 ; 绝对坐标",
        "M211 S0 ; 关闭软限位以支持自由纸面坐标与负向压笔",
    ]
    if origin_mode == "current":
        lines.append("G92 X0 Y0 Z0 ; 将当前笔尖触纸位置设为 (0,0,0)")
    lines.append(f"G0 Z{pen_up_z:.2f} F{z_speed:.0f} ; 先抬笔")

    draw_dist = 0.0
    travel_dist = 0.0
    cur_x, cur_y = park_xy

    for idx, p in enumerate(polylines):
        sx, sy = float(p[0, 0]), float(p[0, 1])
        travel_dist += math.hypot(sx - cur_x, sy - cur_y)
        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{travel_speed:.0f}")
        if use_brush:
            wp = stroke_profiles[idx] if (stroke_profiles and idx < len(stroke_profiles)) else None
            p3, z3, s3 = bd.stroke_to_3d(p, brush_cfg, width_profile=wp)
            # 叠加斜率补偿（如有）
            slope_off0 = _z_at(float(p3[0, 0])) - pen_down_z
            last_emitted_z = float(z3[0]) + slope_off0
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
            lines.append(f"G1 Z{last_emitted_z:.3f} F{z_speed:.0f}")
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
            px, py = float(p3[0, 0]), float(p3[0, 1])
            prev_px, prev_py = px, py
            for k in range(1, len(p3)):
                fx, fy = float(p3[k, 0]), float(p3[k, 1])
                fz = float(z3[k]) + (_z_at(fx) - pen_down_z)
                f_val = max(650.0, draw_speed * float(s3[k]))
                draw_dist += math.hypot(fx - px, fy - py)
                if abs(fz - last_emitted_z) > 0.04:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{fz:.3f} F{f_val:.0f}")
                    last_emitted_z = fz
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{f_val:.0f}")
                prev_px, prev_py = px, py
                px, py = fx, fy
            ul = bd.build_spring_unload_gcode((prev_px, prev_py), (px, py), last_emitted_z, brush_cfg)
            if ul:
                lines.append(ul)
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
        else:
            lines.append(f"G1 Z{_z_at(sx):.3f} F{z_speed:.0f}")
            px, py = sx, sy
            for x, y in p[1:]:
                fx, fy = float(x), float(y)
                draw_dist += math.hypot(fx - px, fy - py)
                if z_slope_210 != 0.0:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{_z_at(fx):.3f} F{draw_speed:.0f}")
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{draw_speed:.0f}")
                px, py = fx, fy
        lines.append(f"G0 Z{pen_up_z:.2f} F{z_speed:.0f}")
        cur_x, cur_y = px, py

    lines.append(f"G0 Z{finish_z:.2f} F{z_speed:.0f} ; 书写完成抬笔")
    lines.append(f"G0 X{park_xy[0]:.2f} Y{park_xy[1]:.2f} F{travel_speed:.0f} ; 返回安全停靠点")
    lines.append("M400 ; 等待运动完成")
    lines.append("M300 S1200 P150 ; 蜂鸣提示完成")

    est_min = (draw_dist / draw_speed) + (travel_dist / travel_speed) + (len(polylines) * 2 * abs(pen_up_z - pen_down_z) / z_speed)
    stats = {
        "strokes": len(polylines),
        "draw_mm": draw_dist,
        "travel_mm": travel_dist,
        "lines": len(lines),
        "est_sec": est_min * 60.0,
    }
    return lines, stats


def save_preview(polylines: List[Polyline], stats: dict, dims: Tuple[float, float], out_png: str):
    """渲染高清晰画前预览图（蓝色=落笔线条，浅红虚线=抬笔空移）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    cur = np.array([0.0, 0.0])
    for i, p in enumerate(polylines):
        ax.plot([cur[0], p[0, 0]], [cur[1], p[0, 1]], color="#ff8a80", linestyle="--", linewidth=0.6, alpha=0.55)
        ax.plot(p[:, 0], p[:, 1], color="#1565c0", linewidth=1.3)
        cur = p[-1]
    ax.scatter([0], [0], color="#2e7d32", s=50, zorder=5, label="Origin (0,0) Pen Start")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(
        f"Vyper Plotter Preview | {dims[0]:.1f} × {dims[1]:.1f} mm | "
        f"{stats['strokes']} strokes | Draw {stats['draw_mm']:.0f}mm | Est ~{stats['est_sec']:.0f}s",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[预览图已生成] {out_png}")


def polylines_to_gcode_plane(
    polylines: List[Polyline],
    z_plane_abc: Optional[Tuple[float, float, float]] = None,
    z_clamp: Tuple[float, float] = (-5.2, 1.0),
    short_lift: float = 3.6,
    normal_lift: float = 4.0,
    long_lift: float = 4.6,
    finish_z: float = 8.0,
    draw_speed: float = 3200.0,
    travel_speed: float = 4800.0,
    z_speed: float = 960.0,
    z_accel: int = 150,
    park_xy: Tuple[float, float] = (32.70, 184.50),
    fixed_z: Optional[float] = None,
    home_xy_first: bool = True,
    home_z_first: bool = True,
    brush_cfg=None,
    stroke_profiles: Optional[List[Optional[np.ndarray]]] = None,
) -> Tuple[List[str], dict]:
    """
    专为 0.5mm 弹簧笔优化的高速 G-code 生成器：
    - 当 fixed_z 非空时：使用【固定写死 Z 高度】模式（默认 Z=-2.00mm，基于加长光电遮光板 G28 Z 零点）；
    - 当 brush_cfg.mode != 'off' 时：自动启用 3D 笔锋提按（kinematic 方案 A / contour 方案 B）；
    - 当 home_xy_first / home_z_first=True 时：先相对抬笔，再执行 G28 X Y 与 G28 Z 自动回零并关闭软限位 M211 S0；
    - 依据跳转距离安全分档抬笔（3.6 / 4.0 / 4.6 mm），彻底防 0.5mm 弹簧笔拖墨。
    """
    use_brush = brush_cfg is not None and getattr(brush_cfg, "mode", "off") != "off"
    if use_brush:
        import brush_dynamics as bd
    if fixed_z is not None:
        fz = float(fixed_z)
        def _zd(x: float, y: float) -> float:
            return fz
    else:
        assert z_plane_abc is not None, "必须提供 fixed_z 或 z_plane_abc"
        za, zb, zc = z_plane_abc
        def _zd(x: float, y: float) -> float:
            return max(z_clamp[0], min(z_clamp[1], za * x + zb * y + zc))

    mode_tag = f"Fixed Z={fixed_z:.2f}mm" if fixed_z is not None else "3-Point Plane Z"
    if use_brush:
        mode_tag += f" + Brush:{brush_cfg.mode}"
    lines = [
        f"; Fast G-code for 0.5mm Spring Pen ({mode_tag}, vyper_plotter.py)",
        "G21",
        "G90",
        "M211 S0",
        f"M201 X1000 Y800 Z{z_accel}",
    ]
    if home_xy_first or home_z_first:
        lines.extend(["G91", "G0 Z6.00 F600 ; 回零前先相对安全抬笔", "G90"])
    if home_xy_first:
        lines.append("G28 X Y ; 自动归正 XY 机械零点")
    if home_z_first:
        lines.append("G28 Z ; 加长双光电门自动归零 Z（悬空安全抬笔位）")
        lines.append("M211 S0 ; 允许负 Z 落笔（Z=-2.00）")
    lines.append(f"G0 Z{finish_z:.2f} F{z_speed:.0f}")
    draw_dist = 0.0
    travel_dist = 0.0
    cur_x, cur_y = park_xy
    prev_end_z = finish_z

    for idx, p in enumerate(polylines):
        sx, sy = float(p[0, 0]), float(p[0, 1])
        jump = math.hypot(sx - cur_x, sy - cur_y)
        travel_dist += jump
        if idx == 0 or jump > 25.0:
            lift = long_lift
        elif jump <= 6.0:
            lift = short_lift
        else:
            lift = normal_lift

        z_s = _zd(sx, sy)
        z_safe = max(prev_end_z, z_s) + lift
        if idx > 0:
            lines.append(f"G0 Z{z_safe:.2f} F{z_speed:.0f}")
        lines.append(f"G0 X{sx:.3f} Y{sy:.3f} F{travel_speed:.0f}")
        if use_brush:
            wp = stroke_profiles[idx] if (stroke_profiles and idx < len(stroke_profiles)) else None
            p3, z3, s3 = bd.stroke_to_3d(p, brush_cfg, width_profile=wp)
            z_off0 = _zd(float(p3[0, 0]), float(p3[0, 1])) - brush_cfg.z_base
            last_z = float(z3[0]) + z_off0
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
            lines.append(f"G1 Z{last_z:.3f} F{z_speed:.0f}")
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
            px, py = float(p3[0, 0]), float(p3[0, 1])
            prev_px, prev_py = px, py
            for k in range(1, len(p3)):
                fx, fy = float(p3[k, 0]), float(p3[k, 1])
                fz = float(z3[k]) + (_zd(fx, fy) - brush_cfg.z_base)
                f_val = max(650.0, draw_speed * float(s3[k]))
                draw_dist += math.hypot(fx - px, fy - py)
                if abs(fz - last_z) > 0.04:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{fz:.3f} F{f_val:.0f}")
                    last_z = fz
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{f_val:.0f}")
                prev_px, prev_py = px, py
                px, py = fx, fy
            ul = bd.build_spring_unload_gcode((prev_px, prev_py), (px, py), last_z, brush_cfg)
            if ul:
                lines.append(ul)
            if getattr(brush_cfg, "sync_m400", False):
                lines.append("M400")
            prev_end_z = max(last_z, _zd(px, py))
        else:
            lines.append(f"G1 Z{z_s:.3f} F{z_speed:.0f}")
            px, py = sx, sy
            for x, y in p[1:]:
                fx, fy = float(x), float(y)
                draw_dist += math.hypot(fx - px, fy - py)
                if fixed_z is not None:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} F{draw_speed:.0f}")
                else:
                    lines.append(f"G1 X{fx:.3f} Y{fy:.3f} Z{_zd(fx, fy):.3f} F{draw_speed:.0f}")
                px, py = fx, fy
            prev_end_z = _zd(px, py)
        cur_x, cur_y = px, py

    lines.extend([
        f"G0 Z{finish_z:.2f} F{z_speed:.0f}",
        f"G0 X{park_xy[0]:.2f} Y{park_xy[1]:.2f} F{min(travel_speed, 5000):.0f}",
        "M400",
        "M300 S1200 P150",
    ])
    est_sec = (draw_dist / draw_speed + travel_dist / travel_speed) * 60.0 + len(polylines) * 0.28
    stats = {
        "strokes": len(polylines),
        "draw_mm": draw_dist,
        "travel_mm": travel_dist,
        "lines": len(lines),
        "est_sec": est_sec,
    }
    return lines, stats


# ==============================================================================
# 3. 安全高速流水线流式发送 G-code（Marlin 规划队列并发 + Ctrl+C 急停抬笔）
# ==============================================================================
def _esp3d_upload_bytes(host: str, remote_name: str, data: bytes, timeout: float = 4.0):
    """非阻塞后台上传轻量文件到 ESP3D flash（供手机端实时同步轨迹，绝不占用 Marlin 串口！）"""
    import subprocess, tempfile
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        try:
            subprocess.run(
                ["curl", "-s", "--max-time", str(timeout), "-F", "path=/",
                 "-F", f"myfile=@{tmp_path};filename={remote_name}", f"http://{host}/files"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout + 1.0,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except Exception:
        pass


def stream_gcode_lines(
    lines: List[str],
    port: Optional[str] = None,
    baud: int = 115200,
    pipeline: int = 4,
    job_name: str = "live_plot.gcode",
    mode: str = "fzu",
    face: int = 1,
):
    import json as _json, re as _re, threading
    vyper = VyperSerial(port=port, baud=baud)
    vyper.open()

    aborted = False
    esp_host = vyper.port.split(":")[0] if vyper.is_tcp else None

    exec_lines = [ln.split(";")[0].strip() for ln in lines if ln.split(";")[0].strip()]
    total = len(exec_lines)
    # 预先生成精简预览轨迹 /preview.gcode 并统计总笔画段数（供手机端实时观看！）
    compact_lines = [";PEN"]
    total_strokes = 0
    for ln in exec_lines:
        u = ln.upper()
        if u.startswith(("G0 ", "G1 ")):
            mx = _re.search(r"X(-?\d*\.?\d+)", u)
            my = _re.search(r"Y(-?\d*\.?\d+)", u)
            if mx and my:
                tag = "G1" if u.startswith("G1 ") else "G0"
                compact_lines.append(f"{tag} X{float(mx.group(1)):.2f} Y{float(my.group(1)):.2f}")
                if tag == "G1":
                    total_strokes += 1

    live_state = {"x": 0.0, "y": 0.0, "z": 0.0, "stroke": 0, "line": 0}
    last_push_ts = 0.0
    push_lock = threading.Lock()

    def _push_live(active: bool, blocking: bool = False):
        nonlocal last_push_ts
        if not esp_host:
            return
        now = time.time()
        if not blocking and (now - last_push_ts < 8.0):
            return
        last_push_ts = now
        payload = _json.dumps({
            "active": active,
            "name": job_name,
            "mode": mode,
            "face": face,
            "x": round(live_state["x"], 2),
            "y": round(live_state["y"], 2),
            "z": round(live_state["z"], 2),
            "line": live_state["line"],
            "total": total,
            "stroke": live_state["stroke"],
            "totalStrokes": total_strokes,
            "pct": min(100, round(live_state["line"] * 100.0 / max(1, total))),
            "ts": int(now),
        }, separators=(",", ":")).encode("utf-8")
        if blocking:
            _esp3d_upload_bytes(esp_host, "/live_state.json", payload, timeout=3.0)
        else:
            def _bg():
                if push_lock.acquire(blocking=False):
                    try:
                        _esp3d_upload_bytes(esp_host, "/live_state.json", payload, timeout=3.0)
                    finally:
                        push_lock.release()
            threading.Thread(target=_bg, daemon=True).start()

    if esp_host and total_strokes > 0:
        preview_bytes = ("\n".join(compact_lines) + "\n").encode("ascii", errors="ignore")
        threading.Thread(
            target=lambda: (_esp3d_upload_bytes(esp_host, "/preview.gcode", preview_bytes, timeout=8.0), _push_live(True, blocking=True)),
            daemon=True,
        ).start()

    def handle_sigint(signum, frame):
        nonlocal aborted
        aborted = True
        _push_live(False, blocking=True)
        vyper.emergency_lift(12.0)
        vyper.close()
        sys.exit(130)

    old_handler = signal.signal(signal.SIGINT, handle_sigint)
    try:
        t0 = time.time()
        print(f"[校准提醒] 0.5mm 弹簧笔模式：请确保无旧 calibrate 进程占串口，且当前纸面 XY/Z 平面已校准！")
        print(f"[开始高速流水线书写] 共 {total} 条指令 (并发队列={pipeline})，随时按 Ctrl+C 急停并自动抬笔...")

        in_flight = 0
        acked = 0
        sent = 0
        rx_buf = ""
        last_cmd = ""

        def _pump_acks(block_timeout: float):
            nonlocal in_flight, acked, rx_buf
            t_end = time.time() + block_timeout
            recovered = False
            while in_flight > 0:
                # 先消费 rx_buf 里已收到但尚未处理的全部 ok（TCP 粘包常一次收到多条 ok\n！）
                consumed = False
                while "\n" in rx_buf and in_flight > 0:
                    ln, rx_buf = rx_buf.split("\n", 1)
                    s = ln.strip()
                    if s == "ok" or s.startswith("ok "):
                        in_flight = max(0, in_flight - 1)
                        acked += 1
                        consumed = True
                        if acked % 40 == 0 or acked == total:
                            pct = acked * 100.0 / total
                            elapsed = time.time() - t0
                            print(f"\r  进度: {acked:5d}/{total} ({pct:5.1f}%) | 已耗时 {elapsed:5.1f}s | {last_cmd:<32s}", end="", flush=True)
                    elif "Error:" in s or "!!" in s:
                        raise RuntimeError(f"固件报错 ({last_cmd}): {s}")
                if consumed or in_flight <= 0:
                    return
                rem = t_end - time.time()
                if rem <= 0:
                    if vyper.is_tcp and not recovered:
                        # ESP8266 偶发丢 1 个 ok 时自动发 M400 重同步，避免长任务误卡死
                        recovered = True
                        vyper.write_raw(b"M400\n")
                        in_flight = 1
                        t_end = time.time() + 15.0
                        continue
                    raise TimeoutError(f"指令超时 ({last_cmd}): 已收到 {rx_buf!r}")
                if select.select([vyper.fd], [], [], min(0.02, rem))[0]:
                    chunk = vyper.read_raw(4096)
                    if chunk:
                        rx_buf += chunk.decode("utf-8", errors="replace")
                    elif vyper.is_tcp:
                        raise ConnectionError(f"ESP3D Wi-Fi 连接断开 ({vyper.port})")

        for cmd in exec_lines:
            if aborted:
                break
            # M400/G28 等同步指令前先排空在途队列
            is_sync = cmd.startswith(("M400", "G28", "M300"))
            if is_sync:
                while in_flight > 0:
                    _pump_acks(60.0)
            while in_flight >= max(1, pipeline):
                _pump_acks(60.0)
            vyper.write_raw((cmd + "\n").encode("ascii", errors="ignore"))
            last_cmd = cmd
            in_flight += 1
            sent += 1
            u = cmd.upper()
            if u.startswith(("G0 ", "G1 ")):
                mx = _re.search(r"X(-?\d*\.?\d+)", u)
                my = _re.search(r"Y(-?\d*\.?\d+)", u)
                mz = _re.search(r"Z(-?\d*\.?\d+)", u)
                if mx:
                    live_state["x"] = float(mx.group(1))
                if my:
                    live_state["y"] = float(my.group(1))
                if mz:
                    live_state["z"] = float(mz.group(1))
                if u.startswith("G1 ") and mx and my:
                    live_state["stroke"] += 1
            live_state["line"] = acked
            _push_live(True, blocking=False)
            if is_sync:
                while in_flight > 0:
                    _pump_acks(60.0)

        while in_flight > 0 and not aborted:
            _pump_acks(60.0)
        live_state["line"] = total
        live_state["stroke"] = total_strokes
        _push_live(False, blocking=True)

        print("\n[全部完成] 笔已安全抬起并返回停靠点！")
    finally:
        if aborted:
            _push_live(False, blocking=True)
        signal.signal(signal.SIGINT, old_handler)
        vyper.close()


# ==============================================================================
# 4. 只读状态检测 (status) & 交互式键盘对刀模式 (calibrate)
# ==============================================================================
def run_status(port: Optional[str] = None, baud: int = 115200):
    vyper = VyperSerial(port=port, baud=baud)
    vyper.open()
    try:
        m114 = vyper.send("M114", timeout=5.0).strip()
        m119 = vyper.send("M119", timeout=5.0).strip()
        print("当前坐标 (M114):")
        for ln in m114.splitlines():
            if ln.strip() and ln.strip() != "ok":
                print(f"  {ln.strip()}")
        print("限位状态 (M119):")
        for ln in m119.splitlines():
            if ln.strip() and ln.strip() != "ok":
                print(f"  {ln.strip()}")
    finally:
        vyper.close()


def run_calibrate(port: Optional[str] = None, baud: int = 115200):
    vyper = VyperSerial(port=port, baud=baud)
    vyper.open()
    vyper.send("M211 S0")
    vyper.send("G91")

    step = 1.0
    print(
        "\n==================== Vyper 写字机交互对刀模式 ====================\n"
        "  W / S 或 ↑ / ↓ : Y 后 / 前移动    A / D 或 ← / → : X 左 / 右移动\n"
        "  U / J          : Z 抬笔 / 落笔\n"
        "  1 / 2 / 3 / 4  : 切换步距 -> 0.2 mm / 1 mm / 5 mm / 20 mm\n"
        "  X : 只设当前点为 XY 原点 (G92 X0 Y0，保留已调好的 Z 高度！)\n"
        "  Z : 只设当前点为 Z=0 落笔高度 (G92 Z0，不动 XY)\n"
        "  0 : 同时设 XYZ 为原点 (G92 X0 Y0 Z0)   P : 查看坐标 (M114)\n"
        "  T : 抬笔+4mm/落笔0mm 测试             H : 仅 XY 归零 (G28 X Y)\n"
        "  Q : 保持当前笔尖位置退出               E : 抬笔 +10mm 后退出\n"
        "==================================================================\n"
        f"当前步距: {step} mm（方向键在中文输入法下也能直接用！WASD 请切英文输入法）"
    )

    def jog(axis: str, delta: float, feed: int):
        vyper.send("G91")
        vyper.send(f"G0 {axis}{delta:.2f} F{feed}")

    fd_in = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd_in)
    try:
        tty.setraw(fd_in)
        while True:
            raw_ch = sys.stdin.read(1)
            # 兼容终端方向键转义序列 (\x1b[A / B / C / D)，中文输入法下也能用！
            if raw_ch == "\x1b":
                if select.select([fd_in], [], [], 0.05)[0]:
                    seq = sys.stdin.read(2)
                    arrow_map = {"[A": "w", "[B": "s", "[C": "d", "[D": "a"}
                    ch = arrow_map.get(seq, "")
                else:
                    ch = ""
            else:
                ch = raw_ch.lower()

            if ch == "q":
                vyper.send("G90")
                sys.stdout.write("\r\n[退出] 已保持当前笔尖位置。\r\n")
                break
            elif ch in ("e", "\x03"):
                vyper.send("G91")
                vyper.send("G0 Z10 F600")
                vyper.send("G90")
                sys.stdout.write("\r\n[退出] 已抬笔 +10mm。\r\n")
                break
            elif ch == "1":
                step = 0.2; sys.stdout.write(f"\r\n[步距] {step} mm\r\n")
            elif ch == "2":
                step = 1.0; sys.stdout.write(f"\r\n[步距] {step} mm\r\n")
            elif ch == "3":
                step = 5.0; sys.stdout.write(f"\r\n[步距] {step} mm\r\n")
            elif ch == "4":
                step = 20.0; sys.stdout.write(f"\r\n[步距] {step} mm\r\n")
            elif ch == "w":
                jog("Y", step, 2400); sys.stdout.write(f"\r\n  Y +{step}mm\r\n")
            elif ch == "s":
                jog("Y", -step, 2400); sys.stdout.write(f"\r\n  Y -{step}mm\r\n")
            elif ch == "d":
                jog("X", step, 2400); sys.stdout.write(f"\r\n  X +{step}mm\r\n")
            elif ch == "a":
                jog("X", -step, 2400); sys.stdout.write(f"\r\n  X -{step}mm\r\n")
            elif ch == "u":
                jog("Z", step, 400); sys.stdout.write(f"\r\n  Z +{step}mm (抬笔)\r\n")
            elif ch == "j":
                jog("Z", -step, 400); sys.stdout.write(f"\r\n  Z -{step}mm (落笔)\r\n")
            elif ch == "h":
                sys.stdout.write("\r\n[执行 G28 X Y（仅 XY 归零，保护笔尖不碰 Z）...]\r\n")
                vyper.send("G90"); vyper.send("G28 X Y", timeout=60.0); vyper.send("G91")
                sys.stdout.write("  G28 X Y 完成！\r\n")
            elif ch == "x":
                vyper.send("G92 X0 Y0")
                sys.stdout.write("\r\n[已设 XY 原点] X=0, Y=0（Z 落笔高度保持不变！）\r\n")
            elif ch == "z":
                vyper.send("G92 Z0")
                sys.stdout.write("\r\n[已设 Z=0 落笔高度]（XY 坐标保持不变！）\r\n")
            elif ch == "0":
                vyper.send("G92 X0 Y0 Z0")
                sys.stdout.write("\r\n[已设 XYZ 原点] X=0, Y=0, Z=0\r\n")
            elif ch == "t":
                jog("Z", 4.0, 600); vyper.send("M400"); time.sleep(0.3)
                jog("Z", -4.0, 600); vyper.send("M400")
                sys.stdout.write("\r\n[测试] 抬笔 +4mm 并回落完成\r\n")
            elif ch == "p":
                pos = vyper.send("M114").replace("\n", " ").strip()
                sys.stdout.write(f"\r\n[坐标] {pos}\r\n")
            sys.stdout.flush()
    finally:
        termios.tcsetattr(fd_in, termios.TCSADRAIN, old_tty)
        vyper.close()


# ==============================================================================
# 5. CLI 命令行入口
# ==============================================================================
def add_common_plot_args(p: argparse.ArgumentParser):
    p.add_argument("--paper", choices=["a3", "a3-landscape", "a3-land", "a4", "a4-landscape", "a4-land"], default=None,
                   help="标准纸张分区拼接模式: a3(297×420竖放) / a3-landscape(横向自动旋转适配Vyper龙门) / a4")
    p.add_argument("--margin", type=float, default=15.0, help="纸张四周留白边距 (mm，默认 15)")
    p.add_argument("--align", choices=["center", "bottom-left"], default="center", help="纸张排版对齐方式 (默认 center)")
    p.add_argument("--tile-max", type=float, default=215.0, help="单分区最大尺寸 (mm，默认 215，安全适配 Vyper 245mm 行程)")
    p.add_argument("--tile-layout", type=str, default="auto", help="分区网格: auto(自动最少移纸) 或 1x2 / 2x2")
    p.add_argument("--tile", type=str, default=None, help="只书写/导出指定分区编号（例如 1 或 2,4），默认全部")
    p.add_argument("--no-reg-marks", action="store_true", help="关闭分区接缝处的 3mm 十字对位标记")
    p.add_argument("--no-rotate", action="store_true", help="a3-landscape 模式下不自动旋转 90°（仅用于自定义大行程机台）")
    p.add_argument("--width", type=float, default=None, help="目标宽度 (mm)，高度等比缩放")
    p.add_argument("--height", type=float, default=None, help="目标高度 (mm)，宽度等比缩放")
    p.add_argument("--x0", type=float, default=0.0, help="起点 X 偏移 (mm)")
    p.add_argument("--y0", type=float, default=0.0, help="起点 Y 偏移 (mm)")
    p.add_argument("--fill", type=float, default=0.0, help="实心斜线填充间距 (mm)，例如 0.6；0 表示仅描轮廓")
    p.add_argument("--fill-angle", type=float, default=45.0, help="斜线填充角度 (度，默认 45)")
    p.add_argument("--pen-up", type=float, default=4.0, help="抬笔 Z 高度 (mm，默认 4.0)")
    p.add_argument("--pen-down", type=float, default=0.0, help="落笔 Z 高度 (mm，默认 0.0；可微调如 -0.3 加压)")
    p.add_argument("--draw-speed", type=float, default=1800.0, help="书写速度 (mm/min，默认 1800)")
    p.add_argument("--travel-speed", type=float, default=4500.0, help="抬笔空移速度 (mm/min，默认 4500)")
    p.add_argument("--z-speed", type=float, default=600.0, help="抬落笔速度 (mm/min，默认 600)")
    p.add_argument("--brush-mode", choices=["off", "kinematic", "contour"], default="off",
                   help="3D 弹簧笔锋开关: off(关闭) / kinematic(方案A 运动学3D笔锋) / contour(方案B 楷书轮廓宽度→Z压感)")
    p.add_argument("--brush-light", type=float, default=0.22, help="笔锋轻锋相对落笔 Z 的抬升量 (+mm，硬弹簧默认 0.22)")
    p.add_argument("--brush-heavy", type=float, default=-0.20, help="笔锋重按/顿笔相对落笔 Z 的下压量 (-mm，硬弹簧默认 -0.20)")
    p.add_argument("--brush-exit-lift", type=float, default=0.65, help="撇/捺/钩出锋末端额外抬 Z 量 (+mm，硬弹簧默认 0.65)")
    p.add_argument("--origin-mode", choices=["current", "bed"], default="current", help="current=当前笔尖即(0,0,0)；bed=沿用当前已设坐标系")
    p.add_argument("-o", "--out", type=str, default=None, help="导出 G-code 文件路径（分区模式下作为文件名前缀）")
    p.add_argument("--preview", type=str, default=None, help="导出预览 PNG 路径")
    p.add_argument("--run", action="store_true", help="直接通过 USB 或 ESP3D Wi-Fi 发送给 Vyper 现场书写")
    p.add_argument("--port", type=str, default=None, help="手动指定 USB 串口或 Wi-Fi 地址（如 192.168.1.50:8888）")
    p.add_argument("--wifi", type=str, default=None, help="通过 ESP3D Wi-Fi 无线连接（如 192.168.1.50，默认端口 8888）")


def main():
    parser = argparse.ArgumentParser(description="Anycubic Vyper Mac 写字机控制工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="只读检测 Vyper 连接（USB 或 ESP3D Wi-Fi）、固件与坐标（不移动电机）")
    p_st.add_argument("--port", type=str, default=None)
    p_st.add_argument("--wifi", type=str, default=None, help="ESP3D Wi-Fi 地址（如 192.168.1.50）")

    p_cal = sub.add_parser("calibrate", help="键盘交互点动对刀（移动笔尖触纸设原点）")
    p_cal.add_argument("--port", type=str, default=None)
    p_cal.add_argument("--wifi", type=str, default=None, help="ESP3D Wi-Fi 地址（如 192.168.1.50）")

    p_txt = sub.add_parser("text", help="中英文文字直接转写字路径（默认真单线实心手写，支持多行 \\n）")
    p_txt.add_argument("content", type=str, help="要书写的文字内容，多行可用 \\n 分隔")
    p_txt.add_argument("--font", type=str, default="stroke",
                       help="字体: stroke(单线实心手写,默认)/stroke-cursive(单线英文手写)/light/hei/song/arial")
    p_txt.add_argument("--line-spacing", type=float, default=1.35, help="多行行距倍数 (默认 1.35)")
    add_common_plot_args(p_txt)

    p_svg = sub.add_parser("svg", help="SVG 矢量图转写字机 G-code")
    p_svg.add_argument("file", type=str, help="SVG 文件路径")
    add_common_plot_args(p_svg)

    p_demo = sub.add_parser("demo", help="生成/书写内置测试图 (grid / star / spiral / hello)")
    p_demo.add_argument("name", choices=["grid", "star", "spiral", "hello"])
    add_common_plot_args(p_demo)

    p_str = sub.add_parser("stream", help="直接流式发送现有 .gcode 文件到 Vyper")
    p_str.add_argument("file", type=str, help=".gcode 文件路径")
    p_str.add_argument("--port", type=str, default=None)
    p_str.add_argument("--wifi", type=str, default=None, help="ESP3D Wi-Fi 地址（如 192.168.1.50）")

    p_pt = sub.add_parser("pressure-test", help="生成/执行 Z 压感阶梯测试卡 + 「永」字三模式笔锋对比")
    p_pt.add_argument("--origin-x", type=float, default=55.0, help="测试卡左下角 X (mm，默认 55)")
    p_pt.add_argument("--origin-y", type=float, default=128.0, help="测试卡左下角 Y (mm，默认 128)")
    p_pt.add_argument("--z-start", type=float, default=0.40, help="斜坡起始最轻 Z (mm，默认 +0.40)")
    p_pt.add_argument("--z-end", type=float, default=-2.60, help="斜坡终点最深 Z (mm，默认 -2.60)")
    p_pt.add_argument("--z-nom", type=float, default=-1.60, help="基准书写 Z (mm，默认 -1.60)")
    p_pt.add_argument("--home-first", action="store_true", help="书写前自动执行 G28 X Y Z")
    p_pt.add_argument("-o", "--out", type=str, default="/Users/link/Downloads/打印机/plotter/z_pressure_test.gcode")
    p_pt.add_argument("--preview", type=str, default="/Users/link/Downloads/打印机/plotter/preview_z_pressure_test.png")
    p_pt.add_argument("--run", action="store_true", help="直接流式发送到写字机执行")
    p_pt.add_argument("--port", type=str, default=None)
    p_pt.add_argument("--wifi", type=str, default=None)

    p_fzu = sub.add_parser("fzu", help="福州大学 A3 科实验报告专用模板填写（支持对折 A4 / 整张 A3、拟人手写体、模板叠底预览）")
    p_fzu.add_argument("json_file", type=str, help="报告内容 JSON 文件路径（参考 fzu_report_example.json）")
    p_fzu.add_argument("--mode", choices=["folded", "flat"], default="folded",
                       help="folded=对折成A4写左页再翻面写右页(推荐,零横向拼接)；flat=整张A3摊平自动旋转90°分区")
    p_fzu.add_argument("--page", choices=["both", "left", "right"], default="both", help="folded 模式下选择写左页/右页/全部")
    p_fzu.add_argument("--anchor", choices=["a4", "landmark", "edge"], default="a4",
                       help="folded 模式对位基准: a4=沿用已标定的A4坐标系直写(默认,整页一次完成); landmark=印刷专业下划线左端; edge=纸边尺量")
    p_fzu.add_argument("--font", type=str, default="stroke",
                       help="字体: stroke(单线实心笔顺,默认,不空心!)/stroke-cursive(单线连笔英文)/hand/kai/xingkai")
    p_fzu.add_argument("--body-size", type=float, default=4.5, help="正文字高 (mm，默认 4.5)")
    p_fzu.add_argument("--humanize", type=float, default=0.6, help="拟人手写自然抖动强度 (0=工整机械, 0.6=自然手写, 1.0=奔放)")
    p_fzu.add_argument("--seed", type=int, default=42, help="手写随机种子（保证预览与实际书写完全一致）")
    p_fzu.add_argument("--typos", type=int, default=2, help="每页随机写错并不同风格划掉的次数（0=关闭，默认 2）")
    p_fzu.add_argument("--dx", type=float, default=0.0, help="全局 X 偏位微调 (mm，适配不同印刷批次裁边误差)")
    p_fzu.add_argument("--dy", type=float, default=0.0, help="全局 Y 偏位微调 (mm)")
    p_fzu.add_argument("--tile", type=str, default=None, help="只书写/导出指定分区编号（如 1 或 2,3）")
    p_fzu.add_argument("--no-reg-marks", action="store_true", help="关闭分区对位十字 '+'")
    p_fzu.add_argument("--pen-up", type=float, default=3.5, help="抬笔 Z 高度 (mm，默认 3.5)")
    p_fzu.add_argument("--pen-down", type=float, default=0.0, help="落笔 Z 高度 (mm，默认 0.0；可微调如 -0.25)")
    p_fzu.add_argument("--draw-speed", type=float, default=1800.0, help="书写速度 (mm/min，默认 1800)")
    p_fzu.add_argument("--travel-speed", type=float, default=4500.0, help="空移速度 (mm/min，默认 4500)")
    p_fzu.add_argument("--z-speed", type=float, default=700.0, help="抬落笔速度 (mm/min，默认 700)")
    p_fzu.add_argument("--origin-mode", choices=["current", "bed"], default="current")
    p_fzu.add_argument("-o", "--out", type=str, default=None, help="导出 G-code 文件名前缀")
    p_fzu.add_argument("--preview", type=str, default=None, help="导出福州大学模板叠底预览 PNG 路径")
    p_fzu.add_argument("--run", action="store_true", help="启动交互引导对位并直接发送给 Vyper 现场书写")
    p_fzu.add_argument("--port", type=str, default=None)
    p_fzu.add_argument("--wifi", type=str, default=None, help="ESP3D Wi-Fi 地址（如 192.168.1.50）")

    args = parser.parse_args()
    if getattr(args, "wifi", None):
        args.port = args.wifi

    if args.cmd == "status":
        run_status(port=args.port)
        return

    if args.cmd == "calibrate":
        run_calibrate(port=args.port)
        return

    if args.cmd == "stream":
        lines = Path(args.file).read_text(encoding="utf-8", errors="ignore").splitlines()
        stream_gcode_lines(lines, port=args.port)
        return

    if args.cmd == "pressure-test":
        import brush_dynamics as bd
        lines, meta = bd.build_z_pressure_test_gcode(
            origin_x=args.origin_x,
            origin_y=args.origin_y,
            z_start=args.z_start,
            z_end=args.z_end,
            z_nom=args.z_nom,
            home_first=args.home_first,
        )
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if args.preview:
            bd.save_z_pressure_test_preview(lines, args.preview, meta)
        print(f"[Z 压感测试卡已生成] {args.out} | Z {meta['z_start']:+.2f}→{meta['z_end']:+.2f} mm | {meta['strokes']} 笔")
        if args.run:
            stream_gcode_lines(lines, port=args.port, job_name="z_pressure_test.gcode")
        return

    if args.cmd == "fzu":
        import json
        import fzu_template as fzu

        data = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        left_polys, right_polys, meta = fzu.build_fzu_report_polylines(
            data,
            font_key=args.font,
            body_font_mm=args.body_size,
            humanize=args.humanize,
            seed=args.seed,
            dx=args.dx,
            dy=args.dy,
            typos_left=args.typos,
            typos_right=args.typos,
        )
        print(
            f"\n[福州大学 A3 实验报告模板] 字体: {Path(meta['font_path']).name} | "
            f"左页 {meta['left_strokes']} 笔 | 右页 {meta['right_strokes']} 笔"
            + (f"（原理自动溢出续写至右页 {meta['overflow_lines']} 行）" if meta["overflow_lines"] else "")
        )
        for w in meta["warnings"]:
            print(f"  [注意] {w}")

        out_base = Path(args.out) if args.out else Path(args.json_file).with_suffix(".gcode")
        out_stem = out_base.with_suffix("")
        selected_ids = {int(x.strip()) for x in args.tile.split(",") if x.strip()} if args.tile else None

        run_queue = []
        preview_boxes = []

        if args.mode == "folded":
            all_tiles = []
            if args.page in ("both", "left") and left_polys:
                all_tiles.extend(
                    fzu.split_folded_a4_page(
                        left_polys, "left", x_offset_on_a3=0.0, preferred_split_y=132.0,
                        reg_marks=not args.no_reg_marks, anchor=args.anchor
                    )
                )
            if args.page in ("both", "right") and right_polys:
                all_tiles.extend(
                    fzu.split_folded_a4_page(
                        right_polys, "right", x_offset_on_a3=210.0, preferred_split_y=160.0,
                        reg_marks=not args.no_reg_marks, anchor=args.anchor
                    )
                )

            print(f"[对折 A4 模式] 共生成 {len(all_tiles)} 个书写区域（X 方向零拼接，自动按行缝切分不腰斩文字）：")
            for idx, t in enumerate(all_tiles, 1):
                preview_boxes.append((f"{t['page']}_{t['part']}", t["a3_rect"], t["marks_a3"], t["origin_a3"]))
                if selected_ids is not None and idx not in selected_ids:
                    continue
                is_single = args.font in ("pen", "free", "neat", "stroke", "single", "stroke-futural", "stroke-cursive", "cursive", "stroke-hand")
                if is_single:
                    # 单线汉字保持真人笔顺书写，仅做轻度抽稀，出墨顺畅且观看体验像真人手写！
                    opt_local = [simplify_polyline(p, 0.05) for p in t["local_polys"] if len(p) >= 2]
                else:
                    opt_local = optimize_paths(t["local_polys"])
                if t["marks_local"]:
                    opt_local = opt_local + t["marks_local"]
                use_bed = t.get("use_bed_origin", False)
                z_slope = fzu.load_z_slope_from_a4_cal() if use_bed else 0.0
                gcode, stats = polylines_to_gcode(
                    opt_local,
                    pen_up_z=args.pen_up,
                    pen_down_z=args.pen_down,
                    draw_speed=args.draw_speed,
                    travel_speed=args.travel_speed,
                    z_speed=args.z_speed,
                    origin_mode="bed" if use_bed else args.origin_mode,
                    z_slope_210=z_slope,
                    park_xy=(0.0, 297.0) if use_bed else (0.0, 0.0),
                )
                tile_file = Path(f"{out_stem}_part{idx}_{t['page']}_{t['part']}.gcode")
                tile_file.write_text("\n".join(gcode) + "\n", encoding="utf-8")
                print(
                    f"  - 分区 #{idx} [{t['title']}] | 尺寸 {t['size'][0]:.1f}×{t['size'][1]:.1f}mm | "
                    f"{stats['strokes']}段 ~{stats['est_sec']:.0f}s"
                )
                print(f"    G-code: {tile_file}")
                print(f"    对位指引: {t['align_hint']}")
                run_queue.append((idx, t["title"], t["size"], t["align_hint"], gcode, stats))
        else:
            # flat 模式：整张 A3 (420×297) 自动逆时针旋转 90° 到 297×420 竖放进纸
            combined = left_polys + right_polys
            rot_polys = [np.column_stack([297.0 - p[:, 1], p[:, 0]]) for p in combined]
            tiles, nx, ny = build_paper_tiles(
                rot_polys,
                sheet_size=(297.0, 420.0),
                margin=10.0,
                tile_max=215.0,
                tile_layout="auto",
                reg_marks=not args.no_reg_marks,
            )
            print(f"[整张 A3 摊平模式] 已自动旋转 90° 竖向进纸 (297×420mm)，分区网格 {nx}×{ny}：")
            for t in tiles:
                idx = t["index"]
                if not t["local_polys"]:
                    continue
                # 反旋转回 420×297 坐标用于叠底预览
                tx0, ty0, tx1, ty1 = t["rect"]
                a3_rect = (ty0, 297.0 - tx1, ty1, 297.0 - tx0)
                a3_marks = [(my, 297.0 - mx) for mx, my, _ in t["marks_sheet"]]
                preview_boxes.append((f"R{t['row']}C{t['col']}", a3_rect, a3_marks))
                if selected_ids is not None and idx not in selected_ids:
                    continue
                is_single = args.font in ("pen", "free", "neat", "stroke", "single", "stroke-futural", "stroke-cursive", "cursive", "stroke-hand")
                if is_single:
                    # 单线汉字保持真人笔顺书写，仅做轻度抽稀，出墨顺畅且观看体验像真人手写！
                    opt_local = [simplify_polyline(p, 0.05) for p in t["local_polys"] if len(p) >= 2]
                else:
                    opt_local = optimize_paths(t["local_polys"])
                if t["marks_local"]:
                    opt_local = opt_local + t["marks_local"]
                use_bed = t.get("use_bed_origin", False)
                z_slope = fzu.load_z_slope_from_a4_cal() if use_bed else 0.0
                gcode, stats = polylines_to_gcode(
                    opt_local,
                    pen_up_z=args.pen_up,
                    pen_down_z=args.pen_down,
                    draw_speed=args.draw_speed,
                    travel_speed=args.travel_speed,
                    z_speed=args.z_speed,
                    origin_mode="bed" if use_bed else args.origin_mode,
                    z_slope_210=z_slope,
                    park_xy=(0.0, 297.0) if use_bed else (0.0, 0.0),
                )
                tile_file = Path(f"{out_stem}_flat_tile{idx}_R{t['row']}C{t['col']}.gcode")
                tile_file.write_text("\n".join(gcode) + "\n", encoding="utf-8")
                title = f"摊平分区 R{t['row']}C{t['col']}"
                print(
                    f"  - 分区 #{idx} [{title}] | 尺寸 {t['size'][0]:.1f}×{t['size'][1]:.1f}mm | "
                    f"{stats['strokes']}段 ~{stats['est_sec']:.0f}s"
                )
                print(f"    G-code: {tile_file}")
                print(f"    对位指引: {t['align_hint']}")
                run_queue.append((idx, title, t["size"], t["align_hint"], gcode, stats))

        preview_path = args.preview or f"{out_stem}_fzu_preview.png"
        fzu.save_fzu_overlay_preview(
            left_polys,
            right_polys,
            preview_boxes,
            out_png=preview_path,
            mode_label="FOLDED A4×2" if args.mode == "folded" else "FLAT A3 ROTATED",
        )

        if args.run:
            print(f"\n[准备开始书写 福州大学实验报告] 共 {len(run_queue)} 个分区。")
            for step_i, (idx, title, size, hint, gcode, stats) in enumerate(run_queue, 1):
                print("\n" + "=" * 70)
                print(f"第 {step_i}/{len(run_queue)} 步 -> 分区 #{idx} [{title}]")
                print(f"对位指引: {hint}")
                print(f"尺寸: {size[0]:.1f} × {size[1]:.1f} mm | 预计耗时 ~{stats['est_sec']:.0f} 秒")
                print("=" * 70)
                while True:
                    ans = input("笔尖已轻触本区原点 -> [回车]开写 | [c]键盘对刀微调 | [s]跳过 | [q]退出: ").strip().lower()
                    if ans == "c":
                        run_calibrate(port=args.port)
                    elif ans == "s":
                        print(f"[跳过] 分区 #{idx}")
                        break
                    elif ans == "q":
                        print("[已中止] 可随时用 --tile 指定区号继续。")
                        return
                    elif ans == "":
                        stream_gcode_lines(gcode, port=args.port)
                        break
            print("\n[福州大学实验报告全部书写完成！]")
        return

    stroke_profiles = None
    brush_cfg = None
    if getattr(args, "brush_mode", "off") != "off":
        import brush_dynamics as bd
        brush_cfg = bd.BrushConfig(
            mode=args.brush_mode,
            z_base=args.pen_down,
            z_light_offset=args.brush_light,
            z_heavy_offset=args.brush_heavy,
            exit_lift_extra=args.brush_exit_lift,
            z_min_clamp=min(-4.2, args.pen_down + args.brush_heavy - 0.8),
        )

    if args.cmd == "text":
        if brush_cfg is not None and brush_cfg.mode == "contour" and args.font in ("pen", "free", "neat", "stroke", "single", "stroke-futural", "stroke-cursive", "cursive", "stroke-hand"):
            import single_stroke_font as ssf
            pname = "free" if args.font in ("free", "stroke-cursive", "cursive", "stroke-hand") else ("neat" if args.font in ("neat", "stroke-futural") else "pen")
            hstyle = ssf.HANDWRITING_PRESETS[pname]["hershey"]
            raw, stroke_profiles = ssf.text_to_single_stroke_with_profiles(
                args.content, font_mm=10.0, line_spacing=args.line_spacing, humanize=0.65, hershey_style=hstyle, preset_name=pname
            )
        else:
            raw = text_to_polylines(args.content, font_key=args.font, line_spacing=args.line_spacing)
    elif args.cmd == "svg":
        raw = svg_to_polylines(args.file)
    elif args.cmd == "demo":
        raw = demo_polylines(args.name)
    else:
        raise SystemExit(1)

    # ---- 分支 A: 大幅面纸张分区拼接模式 (--paper a3 / a3-landscape / a4) ----
    if args.paper:
        sheet_polys, art_dims, sheet_size, rotated = layout_on_paper(
            raw,
            paper=args.paper,
            margin=args.margin,
            target_width=args.width,
            target_height=args.height,
            align=args.align,
            x0=args.x0,
            y0=args.y0,
            auto_rotate=not args.no_rotate,
        )
        if args.fill and args.fill > 0:
            # 在分区裁剪前生成满版斜线填充，确保跨区接缝处阴影线完美对齐
            hatches = hatch_polygons(sheet_polys, spacing=args.fill, angle_deg=args.fill_angle)
            sheet_polys = sheet_polys + hatches

        tiles, nx, ny = build_paper_tiles(
            sheet_polys,
            sheet_size=sheet_size,
            margin=args.margin,
            tile_max=args.tile_max,
            tile_layout=args.tile_layout,
            reg_marks=not args.no_reg_marks,
        )

        selected_ids = None
        if args.tile:
            selected_ids = {int(x.strip()) for x in args.tile.split(",") if x.strip()}

        rot_msg = "（横向画面已自动旋转 90° 竖向进纸，避免卡住 Vyper 龙门）" if rotated else ""
        print(
            f"\n[{args.paper.upper()} 分区模式] 纸张 {sheet_size[0]:.0f}×{sheet_size[1]:.0f} mm | "
            f"实际画面 {art_dims[0]:.1f}×{art_dims[1]:.1f} mm | 分区网格 {nx}×{ny} (共 {len(tiles)} 区){rot_msg}"
        )

        out_base = Path(args.out) if args.out else Path(f"/Users/link/Downloads/打印机/plotter/last_{args.cmd}_{args.paper}.gcode")
        out_stem = out_base.with_suffix("")
        run_queue = []

        for t in tiles:
            idx = t["index"]
            if selected_ids is not None and idx not in selected_ids:
                continue
            if not t["local_polys"]:
                print(f"  - 分区 #{idx} (R{t['row']}C{t['col']}): 空白区域，自动跳过")
                continue

            opt_local = optimize_paths(t["local_polys"])
            if t["marks_local"]:
                # 对位十字追加在最后画，方便肉眼观察位置
                opt_local = opt_local + t["marks_local"]

            gcode, stats = polylines_to_gcode(
                opt_local,
                pen_up_z=args.pen_up,
                pen_down_z=args.pen_down,
                draw_speed=args.draw_speed,
                travel_speed=args.travel_speed,
                z_speed=args.z_speed,
                origin_mode=args.origin_mode,
            )
            tile_file = Path(f"{out_stem}_tile{idx}_R{t['row']}C{t['col']}.gcode")
            tile_file.write_text("\n".join(gcode) + "\n", encoding="utf-8")
            tx0, ty0, tx1, ty1 = t["rect"]
            mark_info = f" | 含对位十字: {', '.join(m[2] for m in t['marks_sheet'])}" if t["marks_sheet"] else ""
            print(
                f"  - 分区 #{idx} (R{t['row']}C{t['col']}) | 范围 X[{tx0:.1f},{tx1:.1f}] Y[{ty0:.1f},{ty1:.1f}] "
                f"| 尺寸 {tx1-tx0:.1f}×{ty1-ty0:.1f}mm | {stats['strokes']}段 ~{stats['est_sec']:.0f}s{mark_info}"
            )
            print(f"    G-code: {tile_file}")
            print(f"    对位指引: {t['align_hint']}")
            run_queue.append((t, gcode, stats, tile_file))

        preview_path = args.preview or f"{out_stem}_preview.png"
        save_paper_preview(tiles, sheet_size, args.margin, args.paper, rotated, preview_path)

        if args.run:
            print(f"\n[准备开始 {args.paper.upper()} 分区引导书写] 共 {len(run_queue)} 个有效分区。")
            for step_i, (t, gcode, stats, tile_file) in enumerate(run_queue, 1):
                print("\n" + "=" * 68)
                print(f"当前进度: 第 {step_i}/{len(run_queue)} 步 -> 分区 #{t['index']} (R{t['row']}C{t['col']})")
                print(f"对位指引: {t['align_hint']}")
                print(f"本区尺寸: {t['size'][0]:.1f} × {t['size'][1]:.1f} mm | 预计耗时 ~{stats['est_sec']:.0f} 秒")
                print("=" * 68)
                while True:
                    ans = input("请确认笔尖已轻触本区原点 -> [回车]开写 | [c]键盘对刀微调 | [s]跳过本区 | [q]退出: ").strip().lower()
                    if ans == "c":
                        run_calibrate(port=args.port)
                    elif ans == "s":
                        print(f"[跳过] 分区 #{t['index']}")
                        break
                    elif ans == "q":
                        print("[已中止] 剩余分区未执行（可随时用 --tile 指定区号续写）。")
                        return
                    elif ans == "":
                        stream_gcode_lines(gcode, port=args.port)
                        break
                    else:
                        print("请输入 回车 / c / s / q。")
            print(f"\n[{args.paper.upper()} 全部拼接书写完成！]")
        return

    # ---- 分支 B: 单区自由写字模式（原有行为完全保留） ----
    if args.cmd == "text":
        default_w = args.width if (args.width or args.height) else 120.0
        polys, dims = fit_and_offset(raw, target_width=default_w, target_height=args.height, x0=args.x0, y0=args.y0)
    else:
        polys, dims = fit_and_offset(raw, target_width=args.width, target_height=args.height, x0=args.x0, y0=args.y0)

    if args.fill and args.fill > 0:
        hatches = hatch_polygons(polys, spacing=args.fill, angle_deg=args.fill_angle)
        polys = polys + hatches

    if not (brush_cfg is not None and brush_cfg.mode == "contour" and stroke_profiles is not None):
        polys = optimize_paths(polys)
    gcode, stats = polylines_to_gcode(
        polys,
        pen_up_z=args.pen_up,
        pen_down_z=args.pen_down,
        draw_speed=args.draw_speed,
        travel_speed=args.travel_speed,
        z_speed=args.z_speed,
        origin_mode=args.origin_mode,
        brush_cfg=brush_cfg,
        stroke_profiles=stroke_profiles,
    )

    print(
        f"[生成完毕] 尺寸: {dims[0]:.1f} × {dims[1]:.1f} mm | "
        f"笔画: {stats['strokes']} 段 | 书写总长: {stats['draw_mm']:.1f} mm | "
        f"空移: {stats['travel_mm']:.1f} mm | 预计耗时: {stats['est_sec']:.0f} 秒"
    )

    out_gcode = args.out or f"/Users/link/Downloads/打印机/plotter/last_{args.cmd}.gcode"
    Path(out_gcode).write_text("\n".join(gcode) + "\n", encoding="utf-8")
    print(f"[G-code 已保存] {out_gcode}")

    if args.preview:
        save_preview(polys, stats, dims, args.preview)

    if args.run:
        stream_gcode_lines(gcode, port=args.port)


if __name__ == "__main__":
    main()
