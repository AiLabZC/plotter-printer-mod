#!/usr/bin/env python3
"""
Anycubic Vyper Single-Line Chinese + English Text-to-G-Code Converter
=====================================================================
Converts mixed Chinese, English, numbers, and punctuation into clean
single-stroke Marlin G-code (real Chinese calligraphy stroke order from
Make Me a Hanzi + Hershey single-line English fonts), plus PNG & SVG preview!

Usage examples:
  python3 text2gcode.py --text "你好，Anycubic Vyper！\nHello Pen Plotter 2026" --size 12
  python3 text2gcode.py --file article.txt --size 8 --en-font cursive --jitter 0.25 -o output/letter.gcode
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

Point = Tuple[float, float]
Stroke = List[Point]

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"


# ==============================================================================
# 1. Hershey Single-Line Font Loader (.jhf)
# ==============================================================================
def load_hershey_jhf(path: Path) -> Dict[str, Tuple[float, float, List[Stroke]]]:
    """
    Parse standard Hershey .jhf file (ASCII 32..126).
    Returns mapping: char -> (left_x, right_x, strokes) in Hershey units
    (where Y is converted to +Y UP, baseline = 0.0, cap height ~ 1.0).
    """
    raw_records: List[str] = []
    with path.open("r", encoding="ascii", errors="ignore") as f:
        buf = ""
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            # New glyph starts with 5-char numeric ID (or spaces + digits)
            if len(line) >= 8 and line[:5].strip().isdigit() and line[5:8].strip().isdigit():
                if buf:
                    raw_records.append(buf)
                buf = line
            else:
                buf += line
        if buf:
            raw_records.append(buf)

    glyphs: Dict[str, Tuple[float, float, List[Stroke]]] = {}
    # Standard Hershey cap height: top = -12, baseline = +9 -> height = 21 units
    scale = 1.0 / 21.0
    baseline_y = 9.0

    for idx, rec in enumerate(raw_records):
        code = 32 + idx
        if code > 126:
            break
        n_pairs = int(rec[5:8].strip())
        coords = rec[8:]
        if len(coords) < 2:
            continue
        left = (ord(coords[0]) - ord("R")) * scale
        right = (ord(coords[1]) - ord("R")) * scale

        strokes: List[Stroke] = []
        cur: Stroke = []
        i = 2
        pairs_read = 1
        while pairs_read < n_pairs and i + 1 < len(coords):
            c0, c1 = coords[i], coords[i + 1]
            i += 2
            pairs_read += 1
            if c0 == " " and c1 == "R":
                if len(cur) >= 2:
                    strokes.append(cur)
                cur = []
            else:
                x = (ord(c0) - ord("R")) * scale
                y = (baseline_y - (ord(c1) - ord("R"))) * scale
                cur.append((x, y))
        if len(cur) >= 2:
            strokes.append(cur)

        glyphs[chr(code)] = (left, right, strokes)

    return glyphs


# ==============================================================================
# 2. Single-Line Chinese Full-Width Punctuation (normalized to [0..1] x [0..1])
# ==============================================================================
def _circle_pts(cx: float, cy: float, r: float, n: int = 12) -> Stroke:
    return [
        (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
        for i in range(n + 1)
    ]


CN_PUNCTUATION: Dict[str, Tuple[float, List[Stroke]]] = {
    "，": (0.65, [[(0.28, 0.22), (0.32, 0.16), (0.28, 0.08), (0.20, 0.02)]]),
    "。": (0.65, [_circle_pts(0.28, 0.14, 0.09, 12)]),
    "、": (0.65, [[(0.20, 0.24), (0.34, 0.10)]]),
    "！": (0.60, [[(0.28, 0.88), (0.28, 0.28)], _circle_pts(0.28, 0.10, 0.04, 8)]),
    "？": (0.72, [
        [(0.18, 0.72), (0.24, 0.85), (0.40, 0.88), (0.52, 0.78), (0.50, 0.62), (0.36, 0.48), (0.34, 0.30)],
        _circle_pts(0.34, 0.10, 0.04, 8),
    ]),
    "：": (0.55, [_circle_pts(0.26, 0.56, 0.04, 8), _circle_pts(0.26, 0.18, 0.04, 8)]),
    "；": (0.55, [_circle_pts(0.26, 0.56, 0.04, 8), [(0.26, 0.24), (0.28, 0.14), (0.20, 0.04)]]),
    "（": (0.60, [[(0.45, 0.92), (0.30, 0.74), (0.24, 0.48), (0.30, 0.22), (0.45, 0.04)]]),
    "）": (0.60, [[(0.15, 0.92), (0.30, 0.74), (0.36, 0.48), (0.30, 0.22), (0.15, 0.04)]]),
    "“": (0.65, [[(0.26, 0.86), (0.18, 0.74), (0.20, 0.64)], [(0.48, 0.86), (0.40, 0.74), (0.42, 0.64)]]),
    "”": (0.65, [[(0.18, 0.86), (0.24, 0.74), (0.18, 0.64)], [(0.40, 0.86), (0.46, 0.74), (0.40, 0.64)]]),
    "‘": (0.45, [[(0.26, 0.86), (0.18, 0.74), (0.20, 0.64)]]),
    "’": (0.45, [[(0.18, 0.86), (0.24, 0.74), (0.18, 0.64)]]),
    "《": (0.85, [[(0.44, 0.82), (0.18, 0.48), (0.44, 0.14)], [(0.70, 0.82), (0.44, 0.48), (0.70, 0.14)]]),
    "》": (0.85, [[(0.15, 0.82), (0.41, 0.48), (0.15, 0.14)], [(0.41, 0.82), (0.67, 0.48), (0.41, 0.14)]]),
    "—": (1.00, [[(0.05, 0.48), (0.95, 0.48)]]),
    "·": (0.50, [_circle_pts(0.25, 0.48, 0.045, 8)]),
    "…": (1.00, [_circle_pts(0.20, 0.18, 0.035, 6), _circle_pts(0.50, 0.18, 0.035, 6), _circle_pts(0.80, 0.18, 0.035, 6)]),
    "　": (1.00, []),
}


# ==============================================================================
# 3. Stroke Smoothing & Handwriting Naturalness
# ==============================================================================
def chaikin_smooth(stroke: Stroke, iterations: int = 1) -> Stroke:
    """Gentle Chaikin corner-cutting smoothing while preserving endpoints."""
    pts = list(stroke)
    for _ in range(iterations):
        if len(pts) < 3:
            break
        nxt = [pts[0]]
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        nxt.append(pts[-1])
        pts = nxt
    return pts


def simplify_stroke(stroke: Stroke, min_dist: float = 0.12) -> Stroke:
    """Drop redundant tiny points shorter than min_dist mm (keeps endpoints)."""
    if len(stroke) <= 2:
        return stroke
    out = [stroke[0]]
    min_d2 = min_dist * min_dist
    for pt in stroke[1:-1]:
        dx = pt[0] - out[-1][0]
        dy = pt[1] - out[-1][1]
        if dx * dx + dy * dy >= min_d2:
            out.append(pt)
    out.append(stroke[-1])
    return out


# ==============================================================================
# 4. Mixed Chinese + English Layout Engine
# ==============================================================================
class TextPlotter:
    def __init__(self, en_font: str = "sans"):
        hanzi_path = DATA_DIR / "hanzi_medians.json"
        if not hanzi_path.exists():
            raise FileNotFoundError(f"Missing Chinese stroke database: {hanzi_path}")
        self.hanzi: Dict[str, List[List[List[float]]]] = json.loads(hanzi_path.read_text(encoding="utf-8"))

        jhf_name = "hershey_cursive.jhf" if en_font == "cursive" else "hershey_sans.jhf"
        jhf_path = DATA_DIR / jhf_name
        if not jhf_path.exists():
            raise FileNotFoundError(f"Missing Hershey font: {jhf_path}")
        self.hershey = load_hershey_jhf(jhf_path)

    def get_char_glyph(self, ch: str) -> Tuple[float, List[Stroke], bool]:
        """
        Return (advance_units, strokes_normalized, is_hanzi)
        where strokes are normalized to X in [0..advance], Y in [0..1] (+Y UP).
        """
        if ch in self.hanzi:
            # Make Me a Hanzi: X in [0..1024], Y in [-124..900] (+Y UP)
            raw_strokes = self.hanzi[ch]
            norm_strokes: List[Stroke] = []
            for st in raw_strokes:
                if len(st) < 2:
                    continue
                pts = [(p[0] / 1024.0, (p[1] + 124.0) / 1024.0) for p in st]
                pts = chaikin_smooth(pts, iterations=1)
                norm_strokes.append(pts)
            return 1.0, norm_strokes, True

        if ch in CN_PUNCTUATION:
            adv, strokes = CN_PUNCTUATION[ch]
            return adv, strokes, True

        if ch in self.hershey:
            left, right, strokes = self.hershey[ch]
            en_scale = 0.78
            adv = max(0.24, (right - left) * en_scale)
            # Uniformly scale X & Y so letter proportions stay crisp and match Hanzi baseline (Y=0.16)
            shifted = [[((x - left) * en_scale, y * en_scale + 0.16) for (x, y) in st] for st in strokes]
            return adv, shifted, False

        if ch == "\t":
            return 2.0, [], False

        # Fallback: unknown symbol -> empty box placeholder with warning
        print(f"[Warn] Character not in single-line font (skipped): {ch!r}", file=sys.stderr)
        return 0.7, [], False

    def layout_text(
        self,
        text: str,
        size_mm: float = 10.0,
        max_width_mm: float = 180.0,
        max_height_mm: float = 180.0,
        margin_x: float = 10.0,
        margin_y: float = 10.0,
        char_spacing: float = 1.10,
        line_spacing: float = 1.55,
        jitter: float = 0.0,
        seed: int = 42,
    ) -> Tuple[List[Stroke], Tuple[float, float, float, float]]:
        """
        Lay out mixed CN/EN text from TOP-LEFT downward inside [0..max_width_mm] x [0..max_height_mm].
        Note: In Marlin coordinates, +Y is toward back/top of paper, so line 1 starts near the top!
        """
        rng = random.Random(seed)
        usable_w = max_width_mm - 2 * margin_x
        line_step = size_mm * line_spacing

        # Tokenize per paragraph so English words wrap cleanly without splitting mid-word
        def tokenize_para(para: str) -> List[str]:
            tokens: List[str] = []
            buf = ""
            for ch in para:
                if ch.isascii() and (ch.isalnum() or ch in "'-_."):
                    buf += ch
                else:
                    if buf:
                        tokens.append(buf)
                        buf = ""
                    tokens.append(ch)
            if buf:
                tokens.append(buf)
            return tokens

        def token_width_mm(tok: str) -> float:
            w = 0.0
            for ch in tok:
                adv, _, is_cn = self.get_char_glyph(ch)
                sp = char_spacing if is_cn else 1.0
                w += adv * size_mm * sp
            return w

        lines: List[str] = []
        for para in text.splitlines():
            if not para.strip():
                lines.append("")
                continue
            cur_line = ""
            cur_w = 0.0
            for tok in tokenize_para(para):
                tw = token_width_mm(tok)
                if cur_line and cur_w + tw > usable_w:
                    lines.append(cur_line.rstrip())
                    if tok == " ":
                        cur_line = ""
                        cur_w = 0.0
                    else:
                        cur_line = tok
                        cur_w = tw
                else:
                    cur_line += tok
                    cur_w += tw
            if cur_line:
                lines.append(cur_line.rstrip())

        # Start top line near top of bounding area (so Y stays >= margin_y)
        total_h = max(size_mm, len(lines) * line_step)
        top_y = min(max_height_mm - margin_y, margin_y + total_h)
        if total_h > (max_height_mm - 2 * margin_y):
            print(
                f"[Warn] Text height ({total_h:.1f} mm) exceeds work area height ({max_height_mm - 2*margin_y:.1f} mm). "
                f"Consider reducing --size or increasing --height.",
                file=sys.stderr,
            )

        all_strokes: List[Stroke] = []
        min_x, min_y = float("inf"), float("inf")
        max_x, max_y = float("-inf"), float("-inf")

        for line_idx, line in enumerate(lines):
            y_base = top_y - (line_idx + 1) * line_step + (line_step - size_mm) * 0.5
            x_cursor = margin_x
            # Subtle per-line baseline drift when jitter > 0
            line_drift = rng.uniform(-0.3, 0.3) * jitter * size_mm * 0.15

            prev_is_cn = None
            for ch in line:
                adv, glyph_strokes, is_cn = self.get_char_glyph(ch)
                # Gentle typographic gap at Chinese<->English boundary (skip if space or punctuation)
                if prev_is_cn is not None and prev_is_cn != is_cn and ch not in (" ", "\t") and ch not in CN_PUNCTUATION:
                    x_cursor += size_mm * 0.12
                sp = char_spacing if is_cn else 1.0
                char_w = adv * size_mm
                prev_is_cn = is_cn if ch not in (" ", "\t") else None

                # Optional natural handwriting variation
                if jitter > 0.0:
                    sc = 1.0 + rng.uniform(-0.07, 0.07) * jitter
                    ang = math.radians(rng.uniform(-4.5, 4.5) * jitter)
                    dx_j = rng.uniform(-0.04, 0.04) * size_mm * jitter
                    dy_j = rng.uniform(-0.06, 0.06) * size_mm * jitter + line_drift
                else:
                    sc, ang, dx_j, dy_j = 1.0, 0.0, 0.0, 0.0

                ca, sa = math.cos(ang), math.sin(ang)
                cx_ref, cy_ref = char_w * 0.5, size_mm * 0.5

                for st in glyph_strokes:
                    placed: Stroke = []
                    for gx, gy in st:
                        lx = gx * size_mm * sc - cx_ref
                        ly = gy * size_mm * sc - cy_ref
                        rx = lx * ca - ly * sa + cx_ref + x_cursor + dx_j
                        ry = lx * sa + ly * ca + cy_ref + y_base + dy_j
                        placed.append((rx, ry))
                    placed = simplify_stroke(placed, min_dist=0.12)
                    if len(placed) >= 2:
                        all_strokes.append(placed)
                        for px, py in placed:
                            min_x = min(min_x, px)
                            max_x = max(max_x, px)
                            min_y = min(min_y, py)
                            max_y = max(max_y, py)

                x_cursor += char_w * sp

        if not all_strokes:
            return [], (0.0, 0.0, 0.0, 0.0)

        # Shift everything smoothly so bottom-left sits neatly at (margin_x, margin_y)
        shift_y = margin_y - min_y if min_y < margin_y else 0.0
        if shift_y != 0.0:
            all_strokes = [[(x, y + shift_y) for (x, y) in st] for st in all_strokes]
            min_y += shift_y
            max_y += shift_y

        return all_strokes, (min_x, min_y, max_x, max_y)


# ==============================================================================
# 5. G-Code, SVG, and PNG Preview Exporters
# ==============================================================================
def strokes_to_gcode(
    strokes: List[Stroke],
    bbox: Tuple[float, float, float, float],
    z_up: float = 4.0,
    z_down: float = 0.0,
    draw_speed: int = 1800,
    travel_speed: int = 4500,
    z_speed: int = 600,
    pen_dwell_ms: int = 40,
    trace_box: bool = False,
    set_origin_here: bool = False,
) -> Tuple[str, float]:
    min_x, min_y, max_x, max_y = bbox
    lines: List[str] = [
        "; ======================================================================",
        "; Anycubic Vyper Single-Line Pen Plotter G-Code (Marlin 2.1)",
        f"; Strokes: {len(strokes)} | Bounds: X[{min_x:.2f}..{max_x:.2f}] Y[{min_y:.2f}..{max_y:.2f}] mm",
        f"; Size: {max_x - min_x:.1f} x {max_y - min_y:.1f} mm | Pen Up Z={z_up:.2f}, Down Z={z_down:.2f}",
        "; ======================================================================",
        "G21            ; Millimeters",
        "G90            ; Absolute coordinates",
        "M211 S0        ; Disable software endstops (allows flexible pen Z zero)",
    ]
    if set_origin_here:
        lines.append("G92 X0 Y0 Z0   ; Treat current pen-touching-paper spot as (0,0,0)")

    lines.append(f"G0 Z{z_up:.2f} F{z_speed} ; Lift pen safely")

    if trace_box and strokes:
        lines += [
            "; --- Bounding-box dry-run preview (pen stays UP) ---",
            f"G0 X{min_x:.2f} Y{min_y:.2f} F{travel_speed}",
            f"G0 X{max_x:.2f} Y{min_y:.2f} F{travel_speed}",
            f"G0 X{max_x:.2f} Y{max_y:.2f} F{travel_speed}",
            f"G0 X{min_x:.2f} Y{max_y:.2f} F{travel_speed}",
            f"G0 X{min_x:.2f} Y{min_y:.2f} F{travel_speed}",
            "G4 S2          ; 2-second pause after box trace",
        ]

    draw_dist = 0.0
    travel_dist = 0.0
    cur_x, cur_y = 0.0, 0.0

    for st in strokes:
        x0, y0 = st[0]
        travel_dist += math.hypot(x0 - cur_x, y0 - cur_y)
        lines.append(f"G0 X{x0:.3f} Y{y0:.3f} F{travel_speed}")
        lines.append(f"G1 Z{z_down:.2f} F{z_speed}")
        if pen_dwell_ms > 0:
            lines.append(f"G4 P{pen_dwell_ms}")
        px, py = x0, y0
        for x, y in st[1:]:
            draw_dist += math.hypot(x - px, y - py)
            lines.append(f"G1 X{x:.3f} Y{y:.3f} F{draw_speed}")
            px, py = x, y
        lines.append(f"G0 Z{z_up:.2f} F{z_speed}")
        cur_x, cur_y = px, py

    lines += [
        "; --- Finish: lift pen high and present page ---",
        f"G0 Z{max(z_up + 10.0, 15.0):.2f} F{z_speed}",
        f"G0 X0 Y{min(max_y + 20.0, 220.0):.2f} F{travel_speed}",
        "M400           ; Wait for all moves to complete",
        "M300 S1200 P180 ; Done beep!",
    ]

    est_sec = (
        (draw_dist / max(1, draw_speed)) * 60.0
        + (travel_dist / max(1, travel_speed)) * 60.0
        + len(strokes) * (2.0 * abs(z_up - z_down) / max(1, z_speed) * 60.0 + pen_dwell_ms / 1000.0)
    )
    return "\n".join(lines) + "\n", est_sec


def export_svg(strokes: List[Stroke], width_mm: float, height_mm: float, out_path: Path) -> None:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" '
        f'viewBox="0 0 {width_mm} {height_mm}">',
        f'  <rect x="0" y="0" width="{width_mm}" height="{height_mm}" fill="#ffffff" stroke="#cccccc" stroke-width="0.4"/>',
        '  <g fill="none" stroke="#102a5c" stroke-width="0.45" stroke-linecap="round" stroke-linejoin="round">',
    ]
    for st in strokes:
        # SVG Y is down -> invert Y relative to height_mm
        d = "M " + " L ".join(f"{x:.2f},{height_mm - y:.2f}" for x, y in st)
        parts.append(f'    <path d="{d}"/>')
    parts += ["  </g>", "</svg>"]
    out_path.write_text("\n".join(parts), encoding="utf-8")


def export_png_preview(
    strokes: List[Stroke],
    bbox: Tuple[float, float, float, float],
    width_mm: float,
    height_mm: float,
    out_path: Path,
) -> bool:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    px_per_mm = 7.0
    pad = 36
    img_w = int(width_mm * px_per_mm) + 2 * pad
    img_h = int(height_mm * px_per_mm) + 2 * pad
    im = Image.new("RGB", (img_w, img_h), (245, 246, 248))
    draw = ImageDraw.Draw(im)

    def to_px(x_mm: float, y_mm: float) -> Tuple[float, float]:
        return pad + x_mm * px_per_mm, pad + (height_mm - y_mm) * px_per_mm

    # Draw paper area + 10mm grid
    p0 = to_px(0, height_mm)
    p1 = to_px(width_mm, 0)
    draw.rectangle([p0, p1], fill=(255, 255, 255), outline=(140, 150, 165), width=2)
    for gx in range(10, int(width_mm), 10):
        draw.line([to_px(gx, 0), to_px(gx, height_mm)], fill=(238, 241, 246), width=1)
    for gy in range(10, int(height_mm), 10):
        draw.line([to_px(0, gy), to_px(width_mm, gy)], fill=(238, 241, 246), width=1)

    # Draw bounding box of writing
    min_x, min_y, max_x, max_y = bbox
    if strokes:
        b0 = to_px(min_x, max_y)
        b1 = to_px(max_x, min_y)
        draw.rectangle([b0, b1], outline=(255, 165, 80), width=2)

    # Draw faint pen-up travel lines first
    cur = (0.0, 0.0)
    for st in strokes:
        draw.line([to_px(*cur), to_px(*st[0])], fill=(225, 232, 242), width=1)
        cur = st[-1]

    # Draw ink strokes
    for st in strokes:
        pts = [to_px(x, y) for x, y in st]
        draw.line(pts, fill=(18, 48, 118), width=3, joint="curve")

    # Origin marker (0,0)
    ox, oy = to_px(0, 0)
    draw.ellipse((ox - 5, oy - 5, ox + 5, oy + 5), fill=(220, 40, 40))
    draw.text((ox + 8, oy - 14), "(0,0) Origin", fill=(200, 30, 30))
    draw.text(
        (pad, 10),
        f"Vyper Single-Line Plotter Preview | {len(strokes)} strokes | "
        f"Content: {max_x - min_x:.1f} x {max_y - min_y:.1f} mm | Area: {width_mm:.0f} x {height_mm:.0f} mm",
        fill=(40, 45, 55),
    )
    im.save(out_path)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Chinese + English text to single-line Marlin G-code.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help=r"Text to write (supports \n for new lines)")
    src.add_argument("--file", type=Path, help="UTF-8 text file to write")
    ap.add_argument("-o", "--output", type=Path, default=SCRIPT_DIR / "output/plot.gcode", help="Output .gcode path")
    ap.add_argument("--size", type=float, default=12.0, help="Character height in mm (default: 12)")
    ap.add_argument("--width", type=float, default=180.0, help="Paper/work area width in mm (default: 180)")
    ap.add_argument("--height", type=float, default=160.0, help="Paper/work area height in mm (default: 160)")
    ap.add_argument("--margin", type=float, default=10.0, help="Margin in mm (default: 10)")
    ap.add_argument("--char-spacing", type=float, default=1.12, help="Character spacing multiplier (default: 1.12)")
    ap.add_argument("--line-spacing", type=float, default=1.55, help="Line spacing multiplier (default: 1.55)")
    ap.add_argument("--en-font", choices=["sans", "cursive"], default="sans", help="English single-line font")
    ap.add_argument("--jitter", type=float, default=0.0, help="Handwriting jitter 0.0 (neat) .. 0.6 (handwritten)")
    ap.add_argument("--z-up", type=float, default=4.0, help="Pen-up Z height in mm (default: 4.0)")
    ap.add_argument("--z-down", type=float, default=0.0, help="Pen-down Z height in mm (default: 0.0)")
    ap.add_argument("--draw-speed", type=int, default=1800, help="Drawing feedrate mm/min (default: 1800)")
    ap.add_argument("--travel-speed", type=int, default=4500, help="Travel feedrate mm/min (default: 4500)")
    ap.add_argument("--z-speed", type=int, default=600, help="Z lift/lower speed mm/min (default: 600)")
    ap.add_argument("--dwell", type=int, default=40, help="Pause ms after pen down (default: 40)")
    ap.add_argument("--trace-box", action="store_true", help="Air-trace bounding box before writing")
    ap.add_argument("--origin-here", action="store_true", help="Insert G92 X0 Y0 Z0 at start of G-code")
    args = ap.parse_args()

    text = args.file.read_text(encoding="utf-8") if args.file else args.text.replace("\\n", "\n")

    plotter = TextPlotter(en_font=args.en_font)
    strokes, bbox = plotter.layout_text(
        text=text,
        size_mm=args.size,
        max_width_mm=args.width,
        max_height_mm=args.height,
        margin_x=args.margin,
        margin_y=args.margin,
        char_spacing=args.char_spacing,
        line_spacing=args.line_spacing,
        jitter=args.jitter,
    )
    if not strokes:
        print("Error: No writable strokes generated!", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    gcode, est_sec = strokes_to_gcode(
        strokes,
        bbox,
        z_up=args.z_up,
        z_down=args.z_down,
        draw_speed=args.draw_speed,
        travel_speed=args.travel_speed,
        z_speed=args.z_speed,
        pen_dwell_ms=args.dwell,
        trace_box=args.trace_box,
        set_origin_here=args.origin_here,
    )
    args.output.write_text(gcode, encoding="utf-8")

    min_x, min_y, max_x, max_y = bbox
    canvas_w = max(args.width, math.ceil(max_x + args.margin))
    canvas_h = max(args.height, math.ceil(max_y + args.margin))

    svg_path = args.output.with_suffix(".svg")
    export_svg(strokes, canvas_w, canvas_h, svg_path)

    png_path = args.output.with_name(args.output.stem + "_preview.png")
    has_png = export_png_preview(strokes, bbox, canvas_w, canvas_h, png_path)
    print(f"G-code saved : {args.output}")
    print(f"SVG saved    : {svg_path}")
    if has_png:
        print(f"PNG preview  : {png_path}")
    print(f"Strokes      : {len(strokes)}")
    print(f"Writing area : X[{min_x:.1f}..{max_x:.1f}] Y[{min_y:.1f}..{max_y:.1f}] mm ({max_x-min_x:.1f} x {max_y-min_y:.1f} mm)")
    print(f"Est. time    : {est_sec:.0f} s ({est_sec/60.0:.1f} min)")


if __name__ == "__main__":
    main()
