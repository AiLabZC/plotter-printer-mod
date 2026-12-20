#!/usr/bin/env python3
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/link/Downloads/打印机/plotter")
import vyper_plotter as vp
import fzu_template as fzu

test_data = {
    "subject": "大学物理",
    "major": "自动化",
    "grade": "2024",
    "student_id": "102401234",
    "class_name": "01",
    "group": "3",
    "name": "张三",
    "year": "2026",
    "month": "12",
    "day": "19",
    "partner": "李四",
    "title": "惠斯通电桥测中值电阻",
    "purpose": "掌握电桥测电阻原理。",
    "instruments": "电桥、电源、检流计。",
    "principle": "平衡条件: Rx = (R1 / R2) × R0",
    "right_page": "",
}

left_polys, _, meta = fzu.build_fzu_report_polylines(
    test_data, font_key="stroke", body_font_mm=4.5, humanize=0.35, seed=42
)

fcal = fzu.load_fzu_paper_calibration()
sx, sy = float(fcal["sx"]), float(fcal["sy"])
cdx, cdy = float(fcal["dx"]), float(fcal["dy"])

def map_rect(x0, y0, x1, y1):
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)
    pts[:, 0] = pts[:, 0] * sx + cdx
    pts[:, 1] = 297.0 - (297.0 - pts[:, 1]) * sy + cdy
    return pts

rect_purpose = map_rect(49.0, 160.0, 197.0, 180.0)
rect_inst    = map_rect(49.0, 138.5, 197.0, 157.5)
rect_princ   = map_rect(24.0,  48.0, 197.0, 127.0)

# 先写表头文字（一眼立刻确认最上面是否精准落在线上！），再画三个定位框与正文示例
all_polys = [vp.simplify_polyline(p, 0.06) for p in left_polys if len(p) >= 2] + [
    rect_purpose, rect_inst, rect_princ
]

pts_all = np.vstack(all_polys)
xmin, ymin = pts_all.min(axis=0)
xmax, ymax = pts_all.max(axis=0)
print(f"[范围核验] X=[{xmin:.1f}, {xmax:.1f}] mm, Y=[{ymin:.1f}, {ymax:.1f}] mm | 共 {len(all_polys)} 笔")
assert 5.0 <= xmin and xmax <= 205.0 and 50.0 <= ymin and ymax <= 290.0, "坐标超出安全范围！"

fzu.save_fzu_overlay_preview(
    all_polys, [], [],
    out_png="/Users/link/Downloads/打印机/plotter/preview_fzu_live_test.png",
    mode_label="FAST LIVE LEFT TEST (CALIBRATED)",
)

z_slope = fzu.load_z_slope_from_a4_cal()
gcode, stats = vp.polylines_to_gcode(
    all_polys,
    pen_up_z=1.8,
    pen_down_z=0.0,
    finish_z=12.0,
    draw_speed=3000.0,
    travel_speed=6000.0,
    z_speed=1000.0,
    origin_mode="bed",
    z_slope_210=z_slope,
    park_xy=(0.0, 297.0),
)
# 提速关键：提高 Z 轴加速度到 200 mm/s²（原默认 50 太慢），抬落笔提速 3~4 倍！
gcode.insert(4, "M201 Z200 ; 轻载写字模式提高Z抬落笔加速度")

Path("/Users/link/Downloads/打印机/plotter/live_fzu_left_test.gcode").write_text(
    "\n".join(gcode) + "\n", encoding="utf-8"
)
print(f"[开始高速实笔测试] {stats['strokes']} 笔 | 书写长 {stats['draw_mm']:.0f}mm | Z抬笔 1.8mm | Z补偿={z_slope:+.2f}mm", flush=True)

v = vp.VyperSerial()
v.open()
try:
    m114 = v.send("M114").strip().splitlines()[0]
    print("[开写前 M114]", m114, flush=True)
    exec_lines = [ln.split(";")[0].strip() for ln in gcode if ln.split(";")[0].strip()]
    total = len(exec_lines)
    t0 = time.time()
    for i, cmd in enumerate(exec_lines, 1):
        v.send(cmd, timeout=60.0)
        if i % 150 == 0 or i == total:
            print(f"  进度: {i}/{total} ({i*100/total:.1f}%) | {time.time()-t0:.1f}s | {cmd}", flush=True)
    print(f"[高速实笔测试全部完成！] 总耗时 {time.time()-t0:.1f} 秒，笔已抬至 Z=12mm 回到 A4 左上角。", flush=True)
finally:
    v.close()
