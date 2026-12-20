#!/usr/bin/env python3
"""
Anycubic Vyper Mac USB Serial G-Code Streamer & Pen Aligner
===========================================================
Zero-dependency pure Python 3 streamer for macOS (uses POSIX termios + IOSSIOSPEED).
Works with any Marlin G-code (from text2gcode.py, Inkscape, vpype, DrawingBotV3, etc.).

Quick Usage:
  # 1. Interactive pen alignment + bounding-box check + write:
  python3 send_gcode.py output/sample_test.gcode --align

  # 2. Directly write using current pen position as (0,0,0):
  python3 send_gcode.py output/sample_test.gcode --origin-here

  # 3. Air-trace bounding box only (pen lifted):
  python3 send_gcode.py output/sample_test.gcode --box-only
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import os
import re
import select
import signal
import struct
import sys
import termios
import time
from pathlib import Path
from typing import List, Optional, Tuple

# macOS ioctl constant for setting arbitrary baud rates cleanly
IOSSIOSPEED = 0x80045402

COORD_RE = re.compile(r"([XYZ])(-?\d+(?:\.\d+)?)")


def find_default_port() -> Optional[str]:
    patterns = [
        "/dev/cu.usbserial-*",
        "/dev/cu.wchusbserial*",
        "/dev/cu.SLAB_USBtoUART*",
        "/dev/cu.usbmodem*",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


class MacSerial:
    """Zero-dependency non-blocking macOS USB serial helper."""

    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self._configure()
        self._rx_buf = ""

    def _configure(self) -> None:
        attrs = termios.tcgetattr(self.fd)
        # Raw 8N1, no flow control, no echo
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        if sys.platform == "darwin":
            fcntl.ioctl(self.fd, IOSSIOSPEED, struct.pack("I", self.baud))
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def drain(self, wait_s: float = 0.6) -> List[str]:
        lines: List[str] = []
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if not r:
                continue
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                continue
            if not data:
                break
            self._rx_buf += data.decode("utf-8", errors="replace")
            while "\n" in self._rx_buf:
                line, self._rx_buf = self._rx_buf.split("\n", 1)
                line = line.strip()
                if line:
                    lines.append(line)
        return lines

    def send_cmd(self, cmd: str, timeout_s: float = 30.0, verbose: bool = False) -> List[str]:
        clean = cmd.split(";", 1)[0].strip()
        if not clean:
            return []
        if verbose:
            print(f"  >> {clean}")
        payload = (clean + "\n").encode("ascii", errors="ignore")
        os.write(self.fd, payload)

        responses: List[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            r, _, _ = select.select([self.fd], [], [], 0.1)
            if not r:
                continue
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                continue
            if not data:
                continue
            self._rx_buf += data.decode("utf-8", errors="replace")
            while "\n" in self._rx_buf:
                line, self._rx_buf = self._rx_buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                responses.append(line)
                if verbose:
                    print(f"  << {line}")
                low = line.lower()
                if low == "ok" or low.startswith("ok "):
                    return responses
                if "busy: processing" in low:
                    # Extend timeout during long G28 / G4 / M400 moves
                    deadline = time.monotonic() + timeout_s
                if low.startswith("error:") or "!! " in low:
                    raise RuntimeError(f"Marlin reported error on '{clean}': {line}")

        raise TimeoutError(f"Timed out ({timeout_s}s) waiting for 'ok' after '{clean}'")

    def emergency_lift(self) -> None:
        """Stop motion immediately and lift pen safely off the paper."""
        try:
            os.write(self.fd, b"M410\nG91\nG0 Z10 F600\nG90\n")
            time.sleep(0.3)
        except OSError:
            pass

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


def parse_gcode_file(path: Path) -> Tuple[List[str], Optional[Tuple[float, float, float, float]]]:
    """Strip comments/blank lines and compute X/Y bounding box."""
    cmds: List[str] = []
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    cur_x, cur_y = 0.0, 0.0
    found_xy = False

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        cmds.append(code)
        upper = code.upper()
        if upper.startswith(("G0 ", "G1 ", "G00 ", "G01 ")):
            matches = dict(COORD_RE.findall(upper))
            if "X" in matches or "Y" in matches:
                if "X" in matches:
                    cur_x = float(matches["X"])
                if "Y" in matches:
                    cur_y = float(matches["Y"])
                # Ignore finish move back to X0 if we already saw writing coords
                if not (cur_x == 0.0 and found_xy):
                    min_x = min(min_x, cur_x)
                    max_x = max(max_x, cur_x)
                    min_y = min(min_y, cur_y)
                    max_y = max(max_y, cur_y)
                    found_xy = True

    bbox = (min_x, min_y, max_x, max_y) if found_xy else None
    return cmds, bbox


def trace_bounding_box(ser: MacSerial, bbox: Tuple[float, float, float, float], z_up: float = 5.0) -> None:
    min_x, min_y, max_x, max_y = bbox
    print(f"[Box] Air-tracing X[{min_x:.1f}..{max_x:.1f}] Y[{min_y:.1f}..{max_y:.1f}] mm at Z={z_up:.1f} mm...")
    seq = [
        "G21",
        "G90",
        "M211 S0",
        f"G0 Z{z_up:.2f} F600",
        f"G0 X{min_x:.2f} Y{min_y:.2f} F4200",
        f"G0 X{max_x:.2f} Y{min_y:.2f} F4200",
        f"G0 X{max_x:.2f} Y{max_y:.2f} F4200",
        f"G0 X{min_x:.2f} Y{max_y:.2f} F4200",
        f"G0 X{min_x:.2f} Y{min_y:.2f} F4200",
        "M400",
    ]
    for c in seq:
        ser.send_cmd(c)
    print("[Box] Done! Verify the pen stayed inside your paper.")


def interactive_align(
    ser: MacSerial,
    bbox: Optional[Tuple[float, float, float, float]],
    z_up: float,
) -> bool:
    """
    Interactive terminal jogger so the user can lower the pen tip gently onto the
    paper's bottom-left origin, set (0,0,0), trace the bounding box, and launch!
    Returns True to proceed with streaming, False to quit.
    """
    ser.send_cmd("G21")
    ser.send_cmd("M211 S0")
    print(
        "\n=== Vyper Pen Alignment Mode ===\n"
        "Commands:\n"
        "  x+10 / x-5 / y+20 / y-10 / z+1 / z-0.5 / z-0.1   Relative jog (mm)\n"
        "  up          Lift pen (+4 mm relative)   | down   Lower pen (-4 mm relative)\n"
        "  zero        Set current pen tip as (0,0,0) [G92 X0 Y0 Z0]\n"
        "  home        Home X/Y/Z [G28]            | pos    Query position [M114]\n"
        "  box         Air-trace G-code bounds     | go     START WRITING!\n"
        "  q           Lift pen safely and quit\n"
    )
    jog_re = re.compile(r"^([xyz])\s*([+-]?\d+(?:\.\d+)?)$", re.IGNORECASE)

    while True:
        try:
            raw = input("align> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting alignment mode.")
            return False

        if not raw:
            continue
        low = raw.lower()

        if low in ("q", "quit", "exit"):
            ser.send_cmd("G91")
            ser.send_cmd(f"G0 Z{max(z_up, 8.0):.2f} F600")
            ser.send_cmd("G90")
            return False

        if low in ("go", "start", "run", "print", "write"):
            return True

        if low == "zero":
            ser.send_cmd("G92 X0 Y0 Z0")
            print("  Origin set: current pen tip = (X0, Y0, Z0).")
            continue

        if low == "home":
            print("  Homing X/Y/Z (make sure pen won't crash into bed!)...")
            ser.send_cmd("G28", timeout_s=60.0)
            continue

        if low == "pos":
            resp = ser.send_cmd("M114")
            for r in resp:
                if not r.lower().startswith("ok"):
                    print(f"  {r}")
            continue

        if low == "up":
            ser.send_cmd("G91")
            ser.send_cmd(f"G0 Z{z_up:.2f} F600")
            ser.send_cmd("G90")
            continue

        if low == "down":
            ser.send_cmd("G91")
            ser.send_cmd(f"G1 Z-{z_up:.2f} F600")
            ser.send_cmd("G90")
            continue

        if low == "box":
            if bbox is None:
                print("  No X/Y bounding box found in file.")
            else:
                trace_bounding_box(ser, bbox, z_up=max(z_up, 5.0))
            continue

        m = jog_re.match(raw)
        if m:
            axis = m.group(1).upper()
            val = float(m.group(2))
            feed = 600 if axis == "Z" else 3000
            ser.send_cmd("G91")
            ser.send_cmd(f"G0 {axis}{val:.3f} F{feed}")
            ser.send_cmd("G90")
            continue

        # Allow sending raw Marlin G-code directly (e.g., M300, G0 X50 Y50)
        if raw[0].upper() in ("G", "M"):
            resp = ser.send_cmd(raw.upper(), verbose=True)
            if not resp:
                print("  (sent)")
            continue

        print("  Unknown command. Try: x+10, y-5, z-0.5, zero, box, go, q")


def stream_gcode(ser: MacSerial, cmds: List[str], origin_here: bool = False) -> None:
    if origin_here:
        print("[Start] Setting current position as (0,0,0) via G92 X0 Y0 Z0")
        ser.send_cmd("G92 X0 Y0 Z0")

    total = len(cmds)
    t0 = time.monotonic()
    print(f"[Stream] Sending {total} G-code lines... (Press Ctrl+C to emergency-stop & lift pen)")

    for idx, cmd in enumerate(cmds, 1):
        ser.send_cmd(cmd, timeout_s=60.0)
        if idx % 20 == 0 or idx == total:
            elapsed = time.monotonic() - t0
            pct = (idx / total) * 100.0
            sys.stdout.write(f"\r  Progress: [{idx}/{total}] {pct:5.1f}% | Elapsed: {elapsed:5.1f}s")
            sys.stdout.flush()

    print(f"\n[Done] Completed {total} lines in {time.monotonic() - t0:.1f}s.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream Marlin G-code to Anycubic Vyper over macOS USB serial.")
    ap.add_argument("gcode", nargs="?", type=Path, help="Path to .gcode file")
    ap.add_argument("--port", type=str, default=None, help="Serial device (auto-detects /dev/cu.usbserial-*)")
    ap.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    ap.add_argument("--align", action="store_true", help="Open interactive pen-alignment jogger before writing")
    ap.add_argument("--box-only", action="store_true", help="Only air-trace the G-code bounding box (pen up)")
    ap.add_argument("--origin-here", action="store_true", help="Send G92 X0 Y0 Z0 before streaming")
    ap.add_argument("--z-up", type=float, default=5.0, help="Safe pen-up Z height for box trace / align (default: 5.0)")
    args = ap.parse_args()

    if not args.gcode and not args.align:
        ap.error("Provide a .gcode file path (or use --align for interactive jogging).")

    cmds: List[str] = []
    bbox: Optional[Tuple[float, float, float, float]] = None
    if args.gcode:
        if not args.gcode.exists():
            print(f"Error: File not found: {args.gcode}", file=sys.stderr)
            sys.exit(1)
        cmds, bbox = parse_gcode_file(args.gcode)
        print(f"[File] {args.gcode.name}: {len(cmds)} commands" + (
            f" | Bounds X[{bbox[0]:.1f}..{bbox[2]:.1f}] Y[{bbox[1]:.1f}..{bbox[3]:.1f}] mm" if bbox else ""
        ))

    port = args.port or find_default_port()
    if not port:
        print("Error: No USB serial port found (/dev/cu.usbserial-*). Check USB cable.", file=sys.stderr)
        sys.exit(1)

    print(f"[Serial] Connecting to {port} @ {args.baud} baud...")
    ser = MacSerial(port, baud=args.baud)

    def handle_sigint(_signum, _frame):
        print("\n[ABORT] Ctrl+C detected — stopping motion & lifting pen +10 mm!")
        ser.emergency_lift()
        ser.close()
        sys.exit(130)

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        # Wait briefly for Marlin boot banner or flush residual bytes
        time.sleep(1.5)
        boot = ser.drain(0.6)
        if boot:
            for b in boot[:3]:
                print(f"  [Boot] {b}")
        # Verify handshake with M115
        info = ser.send_cmd("M115", timeout_s=5.0)
        fw_line = next((x for x in info if "FIRMWARE_NAME" in x), "Marlin connected")
        print(f"[Ready] {fw_line[:95]}")

        if args.box_only:
            if bbox is None:
                print("Error: No X/Y coordinates found to trace.", file=sys.stderr)
                sys.exit(1)
            trace_bounding_box(ser, bbox, z_up=args.z_up)
            return

        if args.align:
            proceed = interactive_align(ser, bbox, z_up=args.z_up)
            if not proceed or not cmds:
                return

        if cmds:
            stream_gcode(ser, cmds, origin_here=args.origin_here)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
