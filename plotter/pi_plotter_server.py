#!/usr/bin/env python3
"""
Anycubic Vyper Raspberry Pi Pen Plotter Host Server
===================================================
- Direct PL011 hardware UART (/dev/serial0 @ 115200) — zero packet loss
- True server-side background G-code streaming (closing browser NEVER stops printing!)
- 100% compatible with pen_control_pi.html + ESP3D /command, /files, /live_state.json, /preview.gcode
- TCP port 8888 raw serial bridge for Mac CLI scripts (vyper_plotter.py --host 192.168.1.107)
- Optional moving-camera feedback uses Pillow and NumPy.
"""

import json
import os
import re
import select
import socket
import subprocess
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

APP_DIR = Path(__file__).resolve().parent
STORAGE_DIR = APP_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UI_FILE = APP_DIR / "pen_control_pi.html"

import glob

VISION = None
# Serial ownership for a vision run includes camera exposure and pen-up checks.
MACHINE_GATE = threading.RLock()
RAW_CLIENT = threading.Event()

def vision_busy():
    return VISION is not None and VISION.busy


SERIAL_DEV = os.environ.get("PLOTTER_SERIAL", "auto")
HTTP_PORT = int(os.environ.get("PLOTTER_HTTP_PORT", "80"))
TCP_PORT = int(os.environ.get("PLOTTER_TCP_PORT", "8888"))


def detect_serial_dev(preferred: str = "auto") -> str:
    if preferred and preferred != "auto" and os.path.exists(preferred):
        return preferred
    for pattern in ("/dev/serial/by-id/usb-*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return os.path.realpath(matches[0])
    return "/dev/ttyUSB0"  # Never fall back to the screen UART on USB loss.


class SerialBridge:
    """Thread-safe USB / hardware UART controller for Marlin (@ 115200) with USB hotplug auto-reconnect."""

    def __init__(self, dev: str = SERIAL_DEV):
        self.preferred_dev = dev
        self.dev = detect_serial_dev(dev)
        self.fd = None
        self.rdev = None
        self.lock = threading.RLock()
        self.rx_buf = b""
        try:
            self._open()
        except OSError:
            pass

    def _close_locked(self):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
            self.rdev = None
            self.rx_buf = b""

    def _is_fd_stale_locked(self) -> bool:
        if self.fd is None:
            return True
        try:
            cur_dev = detect_serial_dev(self.preferred_dev)
            if cur_dev != self.dev:
                return True
            st_path = os.stat(self.dev)
            st_fd = os.fstat(self.fd)
            if st_path.st_rdev != st_fd.st_rdev:
                return True
            # Check for HUP/ERR on disconnected USB-serial
            p = select.poll()
            p.register(self.fd, select.POLLERR | select.POLLHUP | select.POLLNVAL)
            if p.poll(0):
                return True
            return False
        except OSError:
            return True

    def _open(self):
        with self.lock:
            self._close_locked()
            self.dev = detect_serial_dev(self.preferred_dev)
            fd = os.open(self.dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0
            attrs[4] = termios.B115200
            attrs[5] = termios.B115200
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            self.fd = fd
            self.rdev = os.fstat(fd).st_rdev
            self.rx_buf = b""
            # Give CH340 USB-serial a brief moment to settle after reconnect
            time.sleep(0.35)
            self._drain()

    def ensure_open(self):
        with self.lock:
            if self._is_fd_stale_locked():
                self._open()

    def is_open(self) -> bool:
        with self.lock:
            if self._is_fd_stale_locked():
                self._close_locked()
                try:
                    self._open()
                except OSError:
                    return False
            return self.fd is not None

    def _drain(self):
        if self.fd is None:
            return
        while True:
            try:
                c = os.read(self.fd, 4096)
                if not c:
                    break
            except BlockingIOError:
                break
            except OSError:
                break
        self.rx_buf = b""

    def write_raw(self, data: bytes):
        self.ensure_open()
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            try:
                n = os.write(self.fd, view[sent:])
                sent += n
            except BlockingIOError:
                select.select([], [self.fd], [], 0.1)
            except OSError:
                if vision_busy():
                    raise
                self._open()
                n = os.write(self.fd, view[sent:])
                sent += n

    def emergency_stop(self):
        """Send Marlin M410 quickstop immediately (uses Marlin EMERGENCY_PARSER)."""
        try:
            self.write_raw(b"\nM410\n")
        except Exception:
            pass

    def send_gcode(self, cmd: str, timeout: float = 35.0) -> str:
        clean = cmd.split(";", 1)[0].strip()
        if not clean:
            return "ok"
        exclusive = vision_busy() and VISION.owner is threading.current_thread()
        for attempt in range(1 if exclusive else 2):
            with self.lock:
                try:
                    if vision_busy() and not exclusive:
                        raise RuntimeError("视觉任务占用串口")
                    if exclusive and VISION.stop_flag.is_set():
                        raise RuntimeError("视觉任务已停止")
                    self.ensure_open()
                    self._drain()
                    self.write_raw((clean + "\n").encode("ascii", "ignore"))
                    lines = []
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < timeout:
                        r, _, _ = select.select([self.fd], [], [], 0.15)
                        if r:
                            try:
                                chunk = os.read(self.fd, 4096)
                            except BlockingIOError:
                                continue
                            if not chunk:
                                # USB device disconnected (EOF) -> close & reconnect
                                raise OSError("Serial EOF (printer disconnected/restarted)")
                            self.rx_buf += chunk
                            while b"\n" in self.rx_buf:
                                raw_ln, self.rx_buf = self.rx_buf.split(b"\n", 1)
                                ln = raw_ln.decode("utf-8", "replace").strip()
                                if not ln:
                                    continue
                                lines.append(ln)
                                low = ln.lower()
                                if low == "ok" or low.startswith("ok "):
                                    return "\n".join(lines)
                                if low.startswith("error:"):
                                    return "\n".join(lines)
                    if exclusive:
                        raise TimeoutError("主板应答超时，已中止视觉任务")
                    # Timeout recovery with M400
                    self.write_raw(b"\nM400\n")
                    t1 = time.monotonic()
                    while time.monotonic() - t1 < 5.0:
                        r, _, _ = select.select([self.fd], [], [], 0.15)
                        if r:
                            try:
                                chunk = os.read(self.fd, 4096)
                            except BlockingIOError:
                                continue
                            if not chunk:
                                raise OSError("Serial EOF during M400 recovery")
                            self.rx_buf += chunk
                            while b"\n" in self.rx_buf:
                                raw_ln, self.rx_buf = self.rx_buf.split(b"\n", 1)
                                ln = raw_ln.decode("utf-8", "replace").strip()
                                if ln:
                                    lines.append(ln)
                                if ln.lower() == "ok" or ln.lower().startswith("ok "):
                                    return "\n".join(lines)
                    raise TimeoutError(f"Serial timeout waiting for ok on: {clean}")
                except OSError:
                    self._close_locked()
                    if not exclusive and attempt == 0:
                        time.sleep(0.8)
                        continue
                    raise


class PrintJobManager:
    """Server-side background G-code streamer immune to browser disconnects."""

    RE_X = re.compile(r"X(-?\d*\.?\d+)", re.IGNORECASE)
    RE_Y = re.compile(r"Y(-?\d*\.?\d+)", re.IGNORECASE)
    RE_Z = re.compile(r"Z(-?\d*\.?\d+)", re.IGNORECASE)
    RE_Z_SUB = re.compile(r"([Zz])(-?\d*\.?\d+)")

    def __init__(self, ser: SerialBridge):
        self.ser = ser
        self.lock = threading.Lock()
        self.thread = None
        self.stop_flag = False
        self.pause_flag = False

        self.active = False
        self.paused = False
        self.done = False
        self.error = ""
        self.name = ""
        self.mode = "fzu"
        self.face = 1
        self.fixed_z = -2.0
        self.base_z = None
        self.lines = []
        self.line_stroke_map = []
        self.total_strokes = 0
        self.line_idx = 0
        self.stroke_idx = 0
        self.pos = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.started_at = 0.0

    def snapshot(self) -> dict:
        with self.lock:
            total = len(self.lines)
            pct = min(100, round((self.line_idx / total) * 100)) if total else 0
            return {
                "active": bool(self.active or self.paused),
                "running": bool(self.active),
                "paused": bool(self.paused),
                "done": bool(self.done),
                "error": self.error,
                "serverManaged": True,
                "name": self.name,
                "mode": self.mode,
                "face": self.face,
                "fixedZ": round(self.fixed_z, 3),
                "x": round(self.pos["x"], 2),
                "y": round(self.pos["y"], 2),
                "z": round(self.pos["z"], 2),
                "line": self.line_idx,
                "total": total,
                "stroke": int(self.stroke_idx),
                "totalStrokes": int(self.total_strokes),
                "pct": pct,
                "ts": int(time.time()),
            }

    def start(self, payload: dict):
        with MACHINE_GATE, self.lock:
            if vision_busy():
                raise RuntimeError("视觉任务运行中")
            if self.active:
                raise RuntimeError("Job already running")
            lines = payload.get("lines") or []
            if not lines:
                raise ValueError("No G-code lines provided")
            self.fixed_z = float(payload.get("fixedZ", -2.0))
            bz = payload.get("baseZ")
            self.base_z = float(bz) if bz is not None else None
            brush_mode = str(payload.get("brushMode") or "off").strip().lower()
            smap = payload.get("lineStrokeMap") or [0] * len(lines)
            if brush_mode in ("kinematic", "contour"):
                try:
                    import brush_dynamics as bd
                    lines, smap = bd.apply_brush_to_gcode_lines(
                        lines, fixed_z=self.fixed_z, brush_mode=brush_mode, base_z=self.base_z
                    )
                    print(f"[brush] applied mode={brush_mode}, expanded to {len(lines)} lines", flush=True)
                except Exception as exc:
                    print(f"[brush] skipped ({exc})", flush=True)
            self.lines = lines
            self.line_stroke_map = smap
            self.name = str(payload.get("name") or "job.gcode")
            self.mode = str(payload.get("mode") or "fzu")
            self.face = int(payload.get("face") or 1)
            self.total_strokes = int(smap[-1] if (brush_mode != "off" and smap) else (payload.get("totalStrokes") or 0))
            self.line_idx = int(payload.get("startLine") or 0)
            self.stroke_idx = (
                self.line_stroke_map[self.line_idx]
                if 0 <= self.line_idx < len(self.line_stroke_map)
                else 0
            )
            self.active = True
            self.paused = False
            self.done = False
            self.error = ""
            self.stop_flag = False
            self.pause_flag = False
            self.started_at = time.time()

            compact = payload.get("compactText")
            if compact:
                (STORAGE_DIR / "preview.gcode").write_text(compact, encoding="utf-8")

            self.thread = threading.Thread(target=self._run_loop, args=(False,), daemon=True)
            self.thread.start()

    def pause(self):
        if vision_busy():
            VISION.pause_flag.set()
            return
        with self.lock:
            if not self.active:
                return
            self.pause_flag = True

    def resume(self, fixed_z=None):
        with self.lock:
            if self.active or not self.paused or not self.lines:
                return
            if fixed_z is not None:
                self.fixed_z = float(fixed_z)
            self.active = True
            self.paused = False
            self.pause_flag = False
            self.stop_flag = False
            self.error = ""
            self.thread = threading.Thread(target=self._run_loop, args=(True,), daemon=True)
            self.thread.start()

    def stop(self):
        if vision_busy():
            VISION.stop()
            return
        with self.lock:
            was_running = self.active or self.paused
            self.stop_flag = True
            self.pause_flag = False
            self.active = False
            self.paused = False
            self.done = False
            fz = self.fixed_z
        self.ser.emergency_stop()
        if was_running:
            try:
                time.sleep(0.15)
                self.ser.send_gcode("G90", timeout=5.0)
                self.ser.send_gcode(f"G0 Z{fz + 6.0:.2f} F960", timeout=10.0)
            except Exception:
                pass

    def _run_loop(self, is_resume: bool):
        try:
            with self.lock:
                lines = self.lines
                smap = self.line_stroke_map
                z_delta = (
                    round(self.fixed_z - self.base_z, 3)
                    if (self.base_z is not None)
                    else 0.0
                )
                fz = self.fixed_z
                idx = self.line_idx
                px, py = self.pos["x"], self.pos["y"]

            if is_resume:
                self.ser.send_gcode("G90")
                next_ln = lines[idx].upper() if idx < len(lines) else ""
                next_draw_no_z = bool(re.match(r"^G1(?:[^0-9]|$)", next_ln)) and (
                    not re.search(r"\bZ-?\d", next_ln)
                )
                self.ser.send_gcode(f"G0 Z{fz + 3.4:.2f} F960")
                self.ser.send_gcode(f"G0 X{px:.2f} Y{py:.2f} F4200")
                if next_draw_no_z:
                    self.ser.send_gcode(f"G1 Z{fz:.2f} F960")

            stream_rel = False
            while idx < len(lines):
                with self.lock:
                    if self.stop_flag:
                        return
                    if self.pause_flag:
                        self.active = False
                        self.paused = True
                        break
                    fz = self.fixed_z
                    z_delta = (
                        round(self.fixed_z - self.base_z, 3)
                        if (self.base_z is not None)
                        else 0.0
                    )

                ln = lines[idx]
                u = ln.upper()
                if u.startswith("G90"):
                    stream_rel = False
                elif u.startswith("G91"):
                    stream_rel = True

                if (
                    z_delta != 0.0
                    and not stream_rel
                    and re.match(r"^G[01](?:[^0-9]|$)", u)
                    and re.search(r"\bZ-?\d", u)
                ):
                    ln = self.RE_Z_SUB.sub(
                        lambda m: f"{m.group(1)}{float(m.group(2)) + z_delta:.3f}",
                        ln,
                        count=1,
                    )

                self.ser.send_gcode(ln, timeout=45.0)

                mx = self.RE_X.search(ln)
                my = self.RE_Y.search(ln)
                mz = self.RE_Z.search(ln)
                idx += 1
                with self.lock:
                    if mx:
                        self.pos["x"] = float(mx.group(1))
                    if my:
                        self.pos["y"] = float(my.group(1))
                    if mz:
                        self.pos["z"] = float(mz.group(1))
                    self.line_idx = idx
                    self.stroke_idx = smap[idx - 1] if (idx - 1) < len(smap) else self.total_strokes

            with self.lock:
                paused_now = self.paused
                stopped_now = self.stop_flag
                fz = self.fixed_z

            if paused_now and not stopped_now:
                self.ser.send_gcode("G90", timeout=10.0)
                self.ser.send_gcode(f"G0 Z{fz + 4.2:.2f} F960", timeout=10.0)
                return

            if not stopped_now and idx >= len(lines):
                self.ser.send_gcode("M400", timeout=60.0)
                self.ser.send_gcode("G90", timeout=10.0)
                self.ser.send_gcode(f"G0 Z{fz + 10.0:.2f} F960", timeout=15.0)
                self.ser.send_gcode("M300 S1200 P120", timeout=10.0)
                with self.lock:
                    self.active = False
                    self.paused = False
                    self.done = True
                    self.stroke_idx = self.total_strokes
        except Exception as e:
            with self.lock:
                self.active = False
                self.paused = True
                self.error = str(e)
                fz = self.fixed_z
            try:
                self.ser.send_gcode("G90", timeout=5.0)
                self.ser.send_gcode(f"G0 Z{fz + 4.2:.2f} F960", timeout=10.0)
            except Exception:
                pass


def parse_multipart_file(content_type: str, body: bytes):
    """Minimal RFC7578 multipart/form-data extractor (stdlib-only, Python 3.11-3.14)."""
    m = re.search(r'boundary=([^;\s]+)', content_type or "")
    if not m:
        return None, None
    boundary = m.group(1).strip('"').encode("utf-8")
    parts = body.split(b"--" + boundary)
    for part in parts:
        if b"Content-Disposition:" not in part or b"filename=" not in part:
            continue
        sep = b"\r\n\r\n"
        idx = part.find(sep)
        if idx < 0:
            continue
        hdr = part[:idx].decode("utf-8", "replace")
        data = part[idx + 4 :]
        if data.endswith(b"\r\n"):
            data = data[:-2]
        fm = re.search(r'filename="([^"]+)"', hdr)
        if fm:
            fname = os.path.basename(fm.group(1).lstrip("/"))
            return fname, data
    return None, None


class CameraHub:
    """Single shared V4L2 MJPG reader broadcasting frames to unlimited streams, snapshots, and CV loops."""

    def __init__(self, dev: str = "/dev/video0", width: int = 1280, height: int = 720, fps: int = 15):
        self.dev = dev
        self.width = width
        self.height = height
        self.fps = fps
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.latest_frame = b""
        self.frame_seq = 0
        self.last_request = 0.0
        self.frame_time = 0.0
        self.running = False
        self.proc = None
        self.thread = None

    def ensure_started(self):
        with self.lock:
            self.last_request = time.monotonic()
            if self.running and self.thread and self.thread.is_alive():
                return
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        while self.running:
            with self.lock:
                if time.monotonic() - self.last_request > 8:
                    self.running = False
                    self.latest_frame = b""
                    return
            if not os.path.exists(self.dev):
                time.sleep(1.0)
                continue
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-probesize", "32768", "-analyzeduration", "0",
                    "-f", "v4l2", "-input_format", "mjpeg",
                    "-framerate", str(self.fps),
                    "-video_size", f"{self.width}x{self.height}",
                    "-i", self.dev,
                    "-c:v", "copy", "-f", "mjpeg", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self.proc = proc
            buf = b""
            try:
                while self.running and time.monotonic() - self.last_request < 8:
                    chunk = proc.stdout.read(8192)
                    if not chunk:
                        break
                    buf += chunk
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            buf = b""
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi < 0:
                            if soi > 0:
                                buf = buf[soi:]
                            break
                        frame = buf[soi : eoi + 2]
                        buf = buf[eoi + 2 :]
                        with self.cond:
                            self.latest_frame = frame
                            self.frame_time = time.monotonic()
                            self.frame_seq += 1
                            self.cond.notify_all()
            except Exception:
                pass
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                self.proc = None
            time.sleep(0.5)

    def get_snapshot(self, timeout: float = 5.0) -> bytes:
        self.ensure_started()
        with self.cond:
            if not self.cond.wait_for(lambda: self.latest_frame and time.monotonic() - self.frame_time < 1, timeout):
                raise RuntimeError("No camera frame available")
            return self.latest_frame

    def iter_frames(self):
        self.ensure_started()
        last_seq = -1
        while True:
            with self.cond:
                self.last_request = time.monotonic()
                if self.frame_seq == last_seq:
                    self.cond.wait(timeout=2.0)
                if not self.latest_frame or self.frame_seq == last_seq:
                    continue
                last_seq = self.frame_seq
                frame = self.latest_frame
            yield frame


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "192.168.1.107"


class DwinDisplayBridge:
    """
    Live DWIN T5L DGUS II Controller on /dev/serial0 (115200 bps).
    Drives the custom Swiss Minimalist 5-page UI (build_pi_swiss_dwin.py):
      - Syncs live IP, X/Y/Z, Fixed Z, Step, Job Progress, Endstops, Serial & Camera status
      - Listens for VP 0x2000 touch return key codes and executes real Vyper G-code / job actions
    """

    VP_CMD       = 0x2000
    VP_IP_STATUS = 0x1000
    VP_POS_X     = 0x1020
    VP_POS_Y     = 0x1030
    VP_POS_Z     = 0x1040
    VP_FIXED_Z   = 0x1050
    VP_JOB_STATE = 0x1060
    VP_STEP_TXT  = 0x1070
    VP_ENDSTOPS  = 0x1080
    VP_JOB_NAME  = 0x10A0
    VP_JOB_PCT   = 0x10D0
    VP_JOB_LINES = 0x10E0
    VP_JOB_BAR   = 0x1100
    VP_SER_INFO  = 0x1120
    VP_CAM_INFO  = 0x1140
    VP_TOAST     = 0x1160

    LANDMARKS = {
        0x0019: ("P1", 16.30, 188.00),
        0x001A: ("P2", 179.80, 188.00),
        0x001B: ("P3", 18.80, 114.00),
    }

    def __init__(self, dev: str = "/dev/serial0"):
        self.dev = dev
        self.fd = None
        self.lock = threading.Lock()
        self.connected = False
        self.fw_ver = ""
        self.page = 0
        self.step_mm = 10.0
        self.pos = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.fixed_z = self._load_saved_z()
        self.endstops_str = "点击[刷新]读取 M119"
        self.toast = "树莓派已连接 · 随时可写字"
        self.last_sent = {}
        self.last_key = 0
        self.last_rx_ts = 0.0
        self.hw_pic_id = -1
        self.brightness = None
        self.last_key_vp = None
        self.last_page_reply = 0.0
        self.splash_handled = False
        self.needs_sync = False

    def _load_saved_z(self) -> float:
        p = STORAGE_DIR / "fixed_z.json"
        if p.exists():
            try:
                return float(json.loads(p.read_text(encoding="utf-8")).get("fixed_z", -15.40))
            except Exception:
                pass
        return -15.40

    def _save_fixed_z(self):
        (STORAGE_DIR / "fixed_z.json").write_text(
            json.dumps({"fixed_z": round(self.fixed_z, 3)}), encoding="utf-8"
        )

    def start(self):
        # Safety: never open /dev/serial0 if main printer SERIAL is using it
        if os.path.realpath(SERIAL.dev) == os.path.realpath(self.dev):
            print("[dwin] skipped: /dev/serial0 is currently used by printer", flush=True)
            return
        if not os.path.exists(self.dev):
            return
        threading.Thread(target=self._rx_loop, daemon=True).start()
        threading.Thread(target=self._tx_loop, daemon=True).start()

    def _open(self) -> bool:
        with self.lock:
            if self.fd is not None:
                return True
            try:
                fd = os.open(self.dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
                a = termios.tcgetattr(fd)
                a[0] = 0
                a[1] = 0
                a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
                a[3] = 0
                a[4] = termios.B115200
                a[5] = termios.B115200
                termios.tcsetattr(fd, termios.TCSANOW, a)
                self.fd = fd
                return True
            except OSError:
                return False

    def _write_pkt(self, payload: bytes):
        if self.fd is None:
            return
        pkt = b"\x5a\xa5" + bytes([len(payload)]) + payload
        with self.lock:
            try:
                while pkt:
                    if not select.select([], [self.fd], [], 0.3)[1]:
                        return False
                    sent = os.write(self.fd, pkt)
                    if sent <= 0:
                        return False
                    pkt = pkt[sent:]
                return True
            except OSError:
                return False

    def goto_page(self, pg: int):
        self.page = pg
        self._write_pkt(bytes([0x82, 0x00, 0x84, 0x5A, 0x01, (pg >> 8) & 0xFF, pg & 0xFF]))

    def beep(self, units_8ms: int = 10):
        # DWIN T5L buzzer register 0x00A0 (value in 8ms ticks)
        self._write_pkt(bytes([0x82, 0x00, 0xA0, 0x00, max(1, min(255, units_8ms))]))

    def write_text(self, vp: int, text: str, max_bytes: int = 24, gbk: bool = True, force: bool = False):
        if not force and self.last_sent.get(vp) == text:
            return
        enc = "gbk" if gbk else "ascii"
        raw = text.encode(enc, "replace")[:max_bytes].decode(enc, "ignore").encode(enc)
        padded = raw.ljust(max_bytes + (max_bytes % 2) + 2, b"\x00")
        if self._write_pkt(bytes([0x82, vp >> 8, vp & 255]) + padded):
            self.last_sent[vp] = text

    def _probe_and_init(self):
        if not self._open():
            return
        # Only the RX thread consumes replies.
        self._write_pkt(bytes.fromhex("83 00 0F 01"))
        self._write_pkt(bytes.fromhex("83 00 14 01"))
        self._write_pkt(bytes.fromhex("83 00 80 02"))

    def _configure_display(self):
        self._write_pkt(bytes([0x82, 0, 0x82, 55, 55, 0, 100]))
        self._write_pkt(bytes.fromhex("83 00 31 01"))
        self.last_sent.clear()
        self._sync_all(force=True)

    def _sync_pos_from_marlin(self):
        if vision_busy():
            return
        if JOBS.active:
            st = JOBS.snapshot()
            self.pos["x"] = st["x"]
            self.pos["y"] = st["y"]
            self.pos["z"] = st["z"]
            return
        try:
            resp = SERIAL.send_gcode("M114", timeout=3.0)
            mx = re.search(r"X:(-?\d*\.?\d+)", resp)
            my = re.search(r"Y:(-?\d*\.?\d+)", resp)
            mz = re.search(r"Z:(-?\d*\.?\d+)", resp)
            if mx:
                self.pos["x"] = float(mx.group(1))
            if my:
                self.pos["y"] = float(my.group(1))
            if mz:
                self.pos["z"] = float(mz.group(1))
        except Exception:
            pass

    def _read_endstops(self):
        try:
            resp = SERIAL.send_gcode("M119", timeout=4.0)
            parts = []
            for key, lbl in [("x_min", "X"), ("y_min", "Y"), ("z_min", "Z"), ("z2_min", "Z2")]:
                m = re.search(rf"{key}:\s*(\w+)", resp)
                if m:
                    st = "TRIG" if "trig" in m.group(1).lower() else "open"
                    parts.append(f"{lbl}:{st}")
            self.endstops_str = " ".join(parts) if parts else "M119 无响应"
        except Exception as e:
            self.endstops_str = f"ERR {str(e)[:20]}"

    def _sync_all(self, force: bool = False):
        if self.fd is None:
            return
        st = JOBS.snapshot()
        if vision_busy():
            state_txt = "视觉检查"
        elif st["running"]:
            state_txt = "正在书写"
            self.pos["x"], self.pos["y"], self.pos["z"] = st["x"], st["y"], st["z"]
        elif st["paused"]:
            state_txt = "已暂停"
        elif st["done"]:
            state_txt = "书写完成"
        else:
            state_txt = "待命就绪"

        ip = get_local_ip()
        pct = st["pct"]
        filled = min(24, max(0, round(pct * 24 / 100)))
        bar = "|" * filled + "." * (24 - filled)

        ser_txt = f"USB {os.path.basename(SERIAL.dev)} {'OK' if SERIAL.fd is not None else 'OFF'}"
        cam_txt = "网页相机 " + ip + "/cam"
        if not self.connected:
            state_txt = "仅显示"
        self.write_text(self.VP_IP_STATUS, ("ONLINE " if self.connected else "RX OFF ") + ip, 26, gbk=False, force=force)
        self.write_text(self.VP_POS_X, f"{self.pos['x']:.2f}", 10, gbk=False, force=force)
        self.write_text(self.VP_POS_Y, f"{self.pos['y']:.2f}", 10, gbk=False, force=force)
        self.write_text(self.VP_POS_Z, f"{self.pos['z']:.2f}", 10, gbk=False, force=force)
        self.write_text(self.VP_FIXED_Z, f"{self.fixed_z:.2f} mm", 14, gbk=False, force=force)
        self.write_text(self.VP_JOB_STATE, state_txt, 16, gbk=True, force=force)
        self.write_text(self.VP_STEP_TXT, f"{self.step_mm:g} mm", 8, gbk=False, force=force)
        self.write_text(self.VP_ENDSTOPS, self.endstops_str, 34, gbk=False, force=force)
        self.write_text(self.VP_JOB_NAME, st["name"] or "未加载 G-code（网页端下发）", 34, gbk=True, force=force)
        self.write_text(self.VP_JOB_PCT, f"{pct}%", 8, gbk=False, force=force)
        self.write_text(self.VP_JOB_LINES, f"{st['line']} / {st['total']} 行", 24, gbk=True, force=force)
        self.write_text(self.VP_JOB_BAR, bar, 26, gbk=False, force=force)
        self.write_text(self.VP_SER_INFO, ser_txt, 34, gbk=False, force=force)
        self.write_text(self.VP_CAM_INFO, cam_txt, 34, gbk=True, force=force)
        self.write_text(self.VP_TOAST, self.toast if self.connected else "回传中断，屏幕控制和急停不可用", 34, gbk=True, force=force)

    def _tx_loop(self):
        time.sleep(0.6)
        self._probe_and_init()
        self._sync_pos_from_marlin()
        self._read_endstops()
        tick = 0
        fallback = False
        while True:
            try:
                if time.monotonic() - self.last_page_reply > 8:
                    self.connected = False
                if not self.connected:
                    if tick % 4 == 0:
                        self._probe_and_init()
                    if tick >= 4 and self.fd is not None:
                        if not fallback:
                            self.goto_page(0)
                            self._configure_display()
                            fallback = True
                        if tick % 8 == 0 and not JOBS.active:
                            self._sync_pos_from_marlin()
                        self._sync_all(force=tick % 40 == 0)
                else:
                    fallback = False
                    if self.needs_sync:
                        self.needs_sync = False
                        self._configure_display()
                    if tick % 4 == 0:
                        self._write_pkt(bytes.fromhex("83 00 14 01"))
                        self._write_pkt(bytes.fromhex("83 00 31 01"))
                    if tick % 8 == 0 and not JOBS.active:
                        self._sync_pos_from_marlin()
                    self._sync_all(force=False)
                tick += 1
            except Exception as exc:
                print(f"[dwin] sync failed: {exc}", flush=True)
            time.sleep(0.5)

    def _on_frame(self, frame):
        if len(frame) < 6 or frame[0] != 0x83 or len(frame) != 4 + 2 * frame[3]:
            return
        vp = int.from_bytes(frame[1:3], "big")
        if vp == 0x80 and frame[3] == 2:
            # Disable standby while retaining audio, upload and display rotation.
            if frame[7] & 4:
                self._write_pkt(bytes([0x82, 0, 0x80, 0x5A, 0, 0, frame[7] & 0x1B]))
            return
        if frame[3] != 1:
            return
        value = int.from_bytes(frame[4:6], "big")
        if vp == 0x000F:
            self.fw_ver = f"v{frame[4]:02x}.{frame[5]:02x}"
        elif vp == 0x0031:
            self.brightness = frame[5]
        elif vp == 0x0014:
            self.last_page_reply = time.monotonic()
            if not self.connected:
                self.needs_sync = True
            self.connected = True
            self.hw_pic_id = value
            if value in (50, 114):
                if not self.splash_handled:
                    self.splash_handled = True
                    self.goto_page(0)
                    self.needs_sync = True
                    self._write_pkt(bytes.fromhex("83 00 80 02"))
            elif value == 5:
                # Older installed panels still have a local link to the retired preview.
                self.goto_page(4)
            elif value <= 4:
                self.page = value
                self.splash_handled = False
        elif vp in (self.VP_CMD, 0):
            # Old Swiss touch records upload to 0000. Never write to this system VP.
            if value not in self.TOUCH_KEYS or not self.connected:
                return
            self.last_key_vp = vp
            self.last_key = value
            print(f"[dwin-touch] vp={vp:04X} key={value:04X}", flush=True)
            threading.Thread(target=self._handle_key, args=(value,), daemon=True).start()

    TOUCH_KEYS = {1, 2, 3, 4, 0x41, *range(0x11, 0x1E), *range(0x21, 0x2A),
                  *range(0x31, 0x35), *range(0x90, 0x97)}

    def _rx_loop(self):
        rx_buf = b""
        while True:
            if self.fd is None:
                time.sleep(0.5)
                continue
            try:
                r, _, _ = select.select([self.fd], [], [], 0.2)
                if not r:
                    continue
                chunk = os.read(self.fd, 1024)
                if not chunk:
                    continue
                self.last_rx_ts = time.monotonic()
                rx_buf += chunk
                while True:
                    idx = rx_buf.find(b"\x5a\xa5")
                    if idx < 0:
                        rx_buf = rx_buf[-1:] if rx_buf.endswith(b"\x5a") else b""
                        break
                    if idx > 0:
                        rx_buf = rx_buf[idx:]
                    if len(rx_buf) < 4:
                        break
                    plen = rx_buf[2]
                    if plen not in (3, 6, 8):
                        rx_buf = rx_buf[1:]
                        continue
                    if len(rx_buf) < 3 + plen:
                        break
                    frame = rx_buf[3 : 3 + plen]
                    rx_buf = rx_buf[3 + plen :]
                    self._on_frame(frame)
            except (BlockingIOError, OSError):
                time.sleep(0.1)

    def _handle_key(self, key: int):
        try:
            self.beep(4)
            if vision_busy() and key < 0x90 and key not in (2, 0x32):
                self.toast = "视觉任务中，请在网页查看"
                return
            # Page switch notices
            if key in (0x95, 0x96):
                self.goto_page(4)
                self.toast = "请在网页查看相机"
                self._sync_all(force=True)
                return
            if 0x0090 <= key <= 0x0094:
                self.page = key - 0x0090
                if self.page == 2 and not JOBS.active:
                    self._read_endstops()
                self._sync_all(force=True)
                return

            # Emergency STOP always works even while printing!
            if key == 0x0002:
                JOBS.stop()
                self.toast = "已触发急停 M410 并抬笔"
                self._sync_all(force=True)
                return

            # Live Z micro-adjust while printing (Page 3)
            if key == 0x0033:
                self.fixed_z = round(self.fixed_z - 0.1, 3)
                JOBS.fixed_z = self.fixed_z
                self.toast = f"实时压深 Z -> {self.fixed_z:.2f}"
                self._sync_all(force=True)
                return
            if key == 0x0034:
                self.fixed_z = round(self.fixed_z + 0.1, 3)
                JOBS.fixed_z = self.fixed_z
                self.toast = f"实时抬轻 Z -> {self.fixed_z:.2f}"
                self._sync_all(force=True)
                return

            # Print Pause / Start / Resume
            if key == 0x0032:
                JOBS.pause()
                self.toast = "正在暂停并抬笔..."
                self._sync_all(force=True)
                return
            if key == 0x0031:
                st = JOBS.snapshot()
                if st["paused"]:
                    JOBS.resume(fixed_z=self.fixed_z)
                    self.toast = "继续书写中..."
                elif not st["running"]:
                    prev = STORAGE_DIR / "preview.gcode"
                    if prev.exists():
                        raw = [ln.split(";", 1)[0].strip() for ln in prev.read_text("utf-8", "ignore").splitlines()]
                        lines = [ln for ln in raw if ln]
                        if lines:
                            JOBS.start({
                                "lines": lines,
                                "name": "preview.gcode",
                                "fixedZ": self.fixed_z,
                                "totalStrokes": len(lines),
                            })
                            self.toast = "已启动上次缓存的 G-code"
                        else:
                            self.toast = "缓存 G-code 为空，请从网页下发"
                    else:
                        self.toast = "请先从网页 192.168.1.107 传任务"
                self._sync_all(force=True)
                return

            # Block manual motion while print job is active
            if JOBS.active:
                self.toast = "正在书写中，请先暂停再手动移动"
                self._sync_all(force=True)
                return

            if key == 0x0001:  # Safe XY Home
                self.toast = "正在执行安全 XY 回零..."
                self._sync_all(force=True)
                SERIAL.send_gcode("G90")
                SERIAL.send_gcode("G28 X Y", timeout=45.0)
                self._sync_pos_from_marlin()
                self.toast = "XY 回零完成（未动 Z）"
            elif key == 0x0003:  # Unlock motors M84
                SERIAL.send_gcode("M84")
                self.toast = "已释放电机，可手推热床放纸"
            elif key == 0x0004:  # Beep test
                self.beep(15)
                SERIAL.send_gcode("M300 S1200 P120")
                self.toast = "蜂鸣器测试正常"
            elif key in (0x0011, 0x0012, 0x0013, 0x0014):
                self.step_mm = {0x0011: 1.0, 0x0012: 5.0, 0x0013: 10.0, 0x0014: 30.0}[key]
                self.toast = f"移轴步距切换为 {self.step_mm:g} mm"
            elif key in (0x0015, 0x0016, 0x0017, 0x0018):
                axis, sign = {
                    0x0015: ("Y", +1), 0x0016: ("Y", -1),
                    0x0017: ("X", -1), 0x0018: ("X", +1),
                }[key]
                delta = sign * self.step_mm
                SERIAL.send_gcode("M211 S0")
                SERIAL.send_gcode("G91")
                SERIAL.send_gcode(f"G0 {axis}{delta:.2f} F3600")
                SERIAL.send_gcode("G90")
                self._sync_pos_from_marlin()
                self.toast = f"已移动 {axis}{delta:+.1f} mm"
            elif key in self.LANDMARKS:
                name, lx, ly = self.LANDMARKS[key]
                SERIAL.send_gcode("M211 S0")
                SERIAL.send_gcode("G90")
                SERIAL.send_gcode(f"G0 Z{self.fixed_z + 4.0:.2f} F960")
                SERIAL.send_gcode(f"G0 X{lx:.2f} Y{ly:.2f} F4200")
                self._sync_pos_from_marlin()
                self.toast = f"已到达校准点 {name} ({lx:.1f},{ly:.1f})"
            elif key == 0x001C:  # Pen Up (+4.0 mm above fixed_z)
                z_up = round(self.fixed_z + 4.0, 2)
                SERIAL.send_gcode("M211 S0")
                SERIAL.send_gcode("G90")
                SERIAL.send_gcode(f"G0 Z{z_up:.2f} F960")
                self._sync_pos_from_marlin()
                self.toast = f"已抬笔至 Z={z_up:.2f}"
            elif key == 0x001D:  # Pen Down to fixed_z
                SERIAL.send_gcode("M211 S0")
                SERIAL.send_gcode("G90")
                SERIAL.send_gcode(f"G1 Z{self.fixed_z:.2f} F600")
                self._sync_pos_from_marlin()
                self.toast = f"已落笔至固定 Z={self.fixed_z:.2f}"
            elif key in (0x0021, 0x0022, 0x0023, 0x0024, 0x0025, 0x0026):
                dz = {
                    0x0021: -0.5, 0x0022: -0.2, 0x0023: -0.05,
                    0x0024: +0.5, 0x0025: +0.2, 0x0026: +0.05,
                }[key]
                SERIAL.send_gcode("M211 S0")
                SERIAL.send_gcode("G91")
                SERIAL.send_gcode(f"G0 Z{dz:.2f} F600")
                SERIAL.send_gcode("G90")
                self._sync_pos_from_marlin()
                self.toast = f"Z 轴微调 {dz:+.2f} -> {self.pos['z']:.2f}"
            elif key == 0x0027:  # Set fixed Z = current Z - 0.2
                self._sync_pos_from_marlin()
                self.fixed_z = round(self.pos["z"] - 0.2, 2)
                self.toast = f"已设固定书写 Z = {self.fixed_z:.2f}"
            elif key == 0x0028:  # Save fixed Z
                self._save_fixed_z()
                self.toast = f"已永久保存默认 Z = {self.fixed_z:.2f}"
            elif key == 0x0029:  # Refresh M119
                self._read_endstops()
                self.toast = "已刷新光电限位状态"
            elif key == 0x0041:  # Refresh camera & serial
                self._sync_pos_from_marlin()
                self._read_endstops()
                self.toast = "串口与视觉相机状态已刷新"
            self._sync_all(force=True)
        except Exception as e:
            self.toast = f"操作异常: {str(e)[:22]}"
            self._sync_all(force=True)

    def status_dict(self) -> dict:
        return {
            "dev": self.dev,
            "connected": self.connected,
            "fw_ver": self.fw_ver,
            "page": self.page,
            "hw_pic_id": self.hw_pic_id,
            "brightness": self.brightness,
            "last_key_vp": self.last_key_vp,
            "page_reply_age_s": round(time.monotonic() - self.last_page_reply, 2) if self.last_page_reply else None,
            "fixed_z": self.fixed_z,
            "step_mm": self.step_mm,
            "last_key": f"0x{self.last_key:04X}",
            "endstops": self.endstops_str,
        }


SERIAL = SerialBridge(SERIAL_DEV)
JOBS = PrintJobManager(SERIAL)
CAM = CameraHub()
try:
    from plotter_vision import Vision
    VISION = Vision(CAM, SERIAL, JOBS, APP_DIR / "vision_data")
except ImportError as exc:
    print(f"[vision] disabled: {exc}", flush=True)
DWIN = DwinDisplayBridge("/dev/serial0")


class PlotterHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # Keep journald clean

    def _send(self, code: int, body: bytes, content_type: str = "text/plain; charset=utf-8"):
        self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html", "/pen.html"):
            if UI_FILE.exists():
                self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"UI file missing")
            return

        if path == "/vision":
            self._send(200, (APP_DIR / "vision.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/vision":
            try:
                if VISION is None:
                    raise RuntimeError("视觉模块未载入，请检查 Pillow 和 NumPy")
                key = parse_qs(parsed.query).get("key", ["fzu_1"])[0]
                self._send_json(200, {"ok":True, **VISION.status(key)})
            except Exception as exc:
                self._send_json(400, {"ok":False,"error":str(exc)})
            return

        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "hostname": socket.gethostname(),
                "serial_dev": SERIAL.dev,
                "serial_open": SERIAL.is_open(),
                "job": JOBS.snapshot(),
            })
            return

        if path == "/api/state" or path == "/live_state.json":
            self._send_json(200, JOBS.snapshot())
            return

        if path == "/api/endstops":
            try:
                resp = SERIAL.send_gcode("M119", timeout=6.0)
                self._send_json(200, {"ok": True, "raw": resp})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/dwin/status":
            self._send_json(200, {"ok": True, "dwin": DWIN.status_dict()})
            return

        if path == "/api/dwin/beep":
            DWIN.beep(12)
            self._send_json(200, {"ok": True})
            return

        if path == "/cam":
            html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VYPER 实时摄像头与移轴</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#111;color:#eee;font-family:-apple-system,"PingFang SC",sans-serif;display:flex;flex-direction:column;height:100vh;overflow:hidden}
  header{display:flex;align-items:center;justify-content:space-between;padding:8px 14px;background:#181818;border-bottom:1px solid #2e2e2e;font-size:13px;flex:none}
  header a,header button{color:#fff;background:#2a2a2a;border:1px solid #484848;padding:5px 11px;text-decoration:none;cursor:pointer;font-size:12px}
  header button:hover,header a:hover{background:#3a3a3a}
  .main{flex:1;display:flex;min-height:0;overflow:hidden}
  .wrap{flex:1;container-type:size;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative;background:#000}
  .wrap img{width:100cqh;height:100cqw;flex:none;transform:rotate(270deg);object-fit:contain;background:#000}
  .cross{position:absolute;inset:0;pointer-events:none;display:none}
  .cross.on{display:block}
  .cross::before{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:rgba(255,64,64,.72)}
  .cross::after{content:"";position:absolute;top:50%;left:0;right:0;height:1px;background:rgba(255,64,64,.72)}
  .cam-tag{position:absolute;left:10px;bottom:10px;background:rgba(0,0,0,.62);border:1px solid rgba(255,255,255,.16);padding:4px 8px;font:11px ui-monospace,Menlo,monospace;color:#ddd;pointer-events:none}
  .panel{width:276px;flex:none;background:#161616;border-left:1px solid #2e2e2e;display:flex;flex-direction:column;overflow-y:auto}
  .sec{padding:10px 12px;border-bottom:1px solid #2a2a2a}
  .lbl{font-size:10px;letter-spacing:.08em;color:#999;font-weight:700;margin-bottom:6px;display:flex;justify-content:space-between;align-items:center}
  .coords{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;font-family:ui-monospace,Menlo,monospace}
  .cbox{background:#1f1f1f;border:1px solid #333;padding:6px 8px;text-align:center}
  .cbox span{display:block;font-size:10px;color:#888}
  .cbox b{font-size:13px;color:#fff}
  .steps{display:grid;grid-template-columns:repeat(5,1fr);gap:4px}
  .steps.z{grid-template-columns:repeat(4,1fr)}
  .panel button{background:#242424;color:#eee;border:1px solid #3b3b3b;padding:8px 0;font-size:12px;cursor:pointer;user-select:none}
  .panel button:hover{background:#323232}
  .panel button:active{background:#444}
  .panel button.on{background:#f0f0f0;color:#111;border-color:#f0f0f0;font-weight:700}
  .jog{display:grid;grid-template-columns:3fr 1fr;gap:8px}
  .dpad{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}
  .dpad button{height:48px;font-size:18px;font-weight:600}
  .dpad .sp{visibility:hidden}
  .zcol{display:grid;grid-template-rows:1fr 1fr;gap:4px}
  .zcol button{height:48px;font-size:13px;font-weight:700}
  .utils{display:grid;grid-template-columns:repeat(3,1fr);gap:4px}
  .utils .stop{background:#b71c1c;border-color:#d32f2f;color:#fff;font-weight:700}
  .utils .stop:hover{background:#d32f2f}
  .hint{font-size:11px;color:#888;line-height:1.45}
  .st-ok{color:#66bb6a}.st-err{color:#ef5350}
  @media(max-width:720px){
    .main{flex-direction:column}
    .panel{width:100%;border-left:none;border-top:1px solid #2e2e2e;max-height:46vh}
    .dpad button,.zcol button{height:42px}
  }
</style></head><body>
<header>
  <div><b>VYPER 视觉移轴</b> · /dev/video0</div>
  <div style="display:flex;gap:6px;flex-wrap:wrap">
    <button onclick="document.getElementById('cx').classList.toggle('on')">十字准星</button>
    <a href="/api/cam/snapshot?rotate=270" target="_blank">抓拍 720P</a>
    <a href="/">← 控制台</a>
  </div>
</header>
<div class="main">
  <div class="wrap">
    <img id="v" src="/api/cam/stream" alt="camera stream">
    <div id="cx" class="cross on"></div>
    <div id="tag" class="cam-tag">状态: 就绪 · 笔尖偏移 X_cam = X_pen + 37mm</div>
  </div>
  <aside class="panel">
    <div class="sec">
      <div class="lbl"><span>实时坐标 (mm)</span><span id="conn" class="st-ok" style="cursor:pointer" onclick="refreshPos()">↻ 刷新</span></div>
      <div class="coords">
        <div class="cbox"><span>X</span><b id="px">--</b></div>
        <div class="cbox"><span>Y</span><b id="py">--</b></div>
        <div class="cbox"><span>Z</span><b id="pz">--</b></div>
      </div>
    </div>
    <div class="sec">
      <div class="lbl"><span>XY 步长 (mm)</span></div>
      <div class="steps" id="xySteps"></div>
    </div>
    <div class="sec">
      <div class="lbl"><span>Z 步长 (mm)</span></div>
      <div class="steps z" id="zSteps"></div>
    </div>
    <div class="sec">
      <div class="lbl"><span>方向移动 &amp; 升降</span></div>
      <div class="jog">
        <div class="dpad">
          <div class="sp"></div>
          <button onclick="jog('Y',1)" title="W / ↑">↑</button>
          <div class="sp"></div>
          <button onclick="jog('X',-1)" title="A / ←">←</button>
          <button onclick="refreshPos()" title="刷新坐标" style="font-size:11px;color:#aaa">M114</button>
          <button onclick="jog('X',1)" title="D / →">→</button>
          <div class="sp"></div>
          <button onclick="jog('Y',-1)" title="S / ↓">↓</button>
          <div class="sp"></div>
        </div>
        <div class="zcol">
          <button onclick="jogZ(1)" title="U / PageUp">Z+</button>
          <button onclick="jogZ(-1)" title="J / PageDown">Z−</button>
        </div>
      </div>
    </div>
    <div class="sec">
      <div class="utils">
        <button onclick="safeHome()">归零 XY</button>
        <button onclick="quickZ(10)">抬笔 +10</button>
        <button class="stop" onclick="estop()">STOP</button>
      </div>
    </div>
    <div class="sec hint">
      键盘快捷键：<b>W/A/S/D</b> 或 <b>方向键</b> 移 XY，<b>U/J</b> 升/降 Z。<br>
      提示：画面已 270° 转正，红十字为摄像头中心（非笔尖，笔尖在左侧 37mm）。
    </div>
  </aside>
</div>
<script>
const XYS=[0.5,1,5,10,20], ZS=[0.1,0.5,1,5];
let xyStep=5, zStep=1, q=Promise.resolve();
const el=id=>document.getElementById(id);

function renderSteps(){
  el('xySteps').innerHTML=XYS.map(v=>`<button class="${xyStep===v?'on':''}" onclick="xyStep=${v};renderSteps()">${v}</button>`).join('');
  el('zSteps').innerHTML=ZS.map(v=>`<button class="${zStep===v?'on':''}" onclick="zStep=${v};renderSteps()">${v}</button>`).join('');
}
function parsePos(t){
  const mx=t.match(/X:(-?\\d+\\.\\d+)/), my=t.match(/Y:(-?\\d+\\.\\d+)/), mz=t.match(/Z:(-?\\d+\\.\\d+)/);
  if(mx) el('px').textContent=parseFloat(mx[1]).toFixed(2);
  if(my) el('py').textContent=parseFloat(my[1]).toFixed(2);
  if(mz) el('pz').textContent=parseFloat(mz[1]).toFixed(2);
}
async function tx(cmd){
  const r=await fetch('/command?commandText='+encodeURIComponent(cmd),{cache:'no-store'});
  const t=await r.text();
  if(!r.ok) throw new Error(t||'ERR');
  if(/X:-?\\d/.test(t)) parsePos(t);
  return t;
}
function run(cmds, label){
  if(label) el('tag').textContent='执行: '+label;
  q=q.then(async()=>{
    for(const c of cmds) await tx(c);
    await tx('M114');
    el('conn').textContent='● 在线'; el('conn').className='st-ok';
    el('tag').textContent=`就绪 · X:${el('px').textContent} Y:${el('py').textContent} Z:${el('pz').textContent}`;
  }).catch(e=>{
    el('conn').textContent='● 断开'; el('conn').className='st-err';
    el('tag').textContent='出错: '+e.message;
  });
}
function refreshPos(){ run([], '读取坐标'); }
function jog(a,s){ const d=(xyStep*s).toFixed(2); run(['M211 S0','G91',`G0 ${a}${d} F${xyStep>=10?3600:2400}`,'G90'], `${a}${s>0?'+':''}${d}`); }
function jogZ(s){ const d=(zStep*s).toFixed(2); run(['M211 S0','G91',`G0 Z${d} F480`,'G90'], `Z${s>0?'+':''}${d}`); }
function quickZ(d){ run(['M211 S0','G91',`G0 Z${d.toFixed(2)} F600`,'G90'], `抬笔 +${d}`); }
function safeHome(){ run(['M211 S0','G91','G0 Z6.00 F600','G90','G28 X Y','M211 S0','M400'], '归零 XY'); }
async function estop(){
  el('tag').textContent='急停中...';
  try{ await fetch('/api/print/stop',{method:'POST',cache:'no-store'}); }catch(e){}
  run(['G91','G0 Z10.00 F600','G90'], '已急停抬笔');
}
window.addEventListener('keydown',e=>{
  if(e.target&&(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA')) return;
  const k=e.key.toLowerCase();
  if(k==='arrowup'||k==='w'){e.preventDefault();jog('Y',1);}
  else if(k==='arrowdown'||k==='s'){e.preventDefault();jog('Y',-1);}
  else if(k==='arrowleft'||k==='a'){e.preventDefault();jog('X',-1);}
  else if(k==='arrowright'||k==='d'){e.preventDefault();jog('X',1);}
  else if(k==='u'||k==='pageup'){e.preventDefault();jogZ(1);}
  else if(k==='j'||k==='pagedown'){e.preventDefault();jogZ(-1);}
});
renderSteps();
refreshPos();
</script>
</body></html>""".encode("utf-8")
            self._send(200, html, "text/html; charset=utf-8")
            return

        if path == "/api/cam/snapshot":
            try:
                frame = CAM.get_snapshot(timeout=6.0)
                rot = (parse_qs(parsed.query).get("rotate") or [""])[0]
                if rot in ("90", "180", "270", "-90"):
                    import io
                    from PIL import Image
                    op = {
                        "90": Image.Transpose.ROTATE_270,
                        "180": Image.Transpose.ROTATE_180,
                        "270": Image.Transpose.ROTATE_90,
                        "-90": Image.Transpose.ROTATE_90,
                    }[rot]
                    buf = io.BytesIO()
                    with Image.open(io.BytesIO(frame)) as im:
                        im.transpose(op).save(buf, "JPEG", quality=95)
                    frame = buf.getvalue()
                self._send(200, frame, "image/jpeg")
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/cam/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                for frame in CAM.iter_frames():
                    hdr = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    )
                    self.wfile.write(hdr + frame + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if path == "/command":
            qs = parse_qs(parsed.query)
            cmd = (qs.get("commandText") or qs.get("cmd") or [""])[0].strip()
            if not cmd:
                self._send(400, b"missing commandText")
                return
            if cmd.upper() == "M410":
                JOBS.stop()
                self._send(200, b"ok")
                return
            try:
                resp = SERIAL.send_gcode(cmd, timeout=45.0)
                self._send(200, resp.encode("utf-8"))
            except Exception as e:
                self._send(500, f"ERR: {e}".encode("utf-8"))
            return

        # Serve stored JSON/G-code files (/points.json, /preview.gcode, etc.)
        fname = os.path.basename(unquote(path).lstrip("/"))
        target = STORAGE_DIR / fname
        if fname and target.is_file():
            ctype = "application/json; charset=utf-8" if fname.endswith(".json") else "text/plain; charset=utf-8"
            self._send(200, target.read_bytes(), ctype)
            return

        self._send(404, b"Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length) if length > 0 else b""

        if path == "/api/vision":
            try:
                if VISION is None:
                    raise RuntimeError("视觉模块不可用")
                if not self.headers.get("Content-Type","").startswith("application/json"):
                    raise ValueError("需要 JSON")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    raise ValueError("请从树莓派的视觉校准页操作")
                payload = json.loads(body)
                if payload.get("op") in ("stop","pause"):
                    result = VISION.command(payload)
                else:
                    with MACHINE_GATE:
                        if RAW_CLIENT.is_set():
                            raise RuntimeError("请先断开 TCP 串口客户端")
                        result = VISION.command(payload)
                self._send_json(200, {"ok":True, **result})
            except Exception as exc:
                self._send_json(400, {"ok":False, "error":str(exc)})
            return

        if path == "/files":
            fname, data = parse_multipart_file(self.headers.get("Content-Type", ""), body)
            if not fname or data is None:
                self._send(400, b"invalid multipart upload")
                return
            if fname == "live_state.json":
                # Ignore client-side live_state overwrites when server manages print
                self._send_json(200, {"ok": True, "ignored": True})
                return
            (STORAGE_DIR / fname).write_bytes(data)
            self._send_json(200, {"ok": True, "file": fname, "size": len(data)})
            return

        if path == "/api/print/start":
            try:
                payload = json.loads(body.decode("utf-8"))
                JOBS.start(payload)
                self._send_json(200, {"ok": True, "state": JOBS.snapshot()})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/print/pause":
            JOBS.pause()
            self._send_json(200, {"ok": True, "state": JOBS.snapshot()})
            return

        if path == "/api/print/resume":
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except Exception:
                payload = {}
            JOBS.resume(fixed_z=payload.get("fixedZ"))
            self._send_json(200, {"ok": True, "state": JOBS.snapshot()})
            return

        if path == "/api/print/stop":
            JOBS.stop()
            self._send_json(200, {"ok": True, "state": JOBS.snapshot()})
            return

        self._send(404, b"Not Found")


def run_tcp_bridge():
    """Raw TCP:8888 <-> /dev/serial0 bridge for Mac vyper_plotter.py CLI scripts."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", TCP_PORT))
    srv.listen(2)
    while True:
        conn, _ = srv.accept()
        conn.setblocking(False)
        with MACHINE_GATE:
            if vision_busy():
                conn.close()
                continue
            RAW_CLIENT.set()
        try:
            with SERIAL.lock:
                while True:
                    r, _, _ = select.select([conn, SERIAL.fd], [], [], 0.2)
                    if conn in r:
                        data = conn.recv(4096)
                        if not data:
                            break
                        SERIAL.write_raw(data)
                    if SERIAL.fd in r:
                        try:
                            sdata = os.read(SERIAL.fd, 4096)
                            if sdata:
                                conn.sendall(sdata)
                        except BlockingIOError:
                            pass
        except Exception:
            pass
        finally:
            RAW_CLIENT.clear()
            try:
                conn.close()
            except Exception:
                pass


def main():
    t_tcp = threading.Thread(target=run_tcp_bridge, daemon=True)
    t_tcp.start()
    DWIN.start()
    httpd = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), PlotterHTTPHandler)
    print(f"[vyper-pi] HTTP :{HTTP_PORT} | TCP bridge :{TCP_PORT} | serial={SERIAL.dev} | dwin=/dev/serial0", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
