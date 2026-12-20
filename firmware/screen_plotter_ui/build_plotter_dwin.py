#!/usr/bin/env python3
"""
Anycubic Vyper 写字机/CNC 专用定制触控屏固件生成器 (build_plotter_dwin.py)
==========================================================================
基于官方 Vyper-lcd v2.4.5 (DWIN T5L 480×800) 制作，100% 适配当前主板 Marlin 2.1 CNC/Laser 固件：
  1. 完整中文「VYPER 智能写字机」现代界面（主界面 / 脱机写字文件 / 书写状态 / 笔压速度微调 / 手动对刀 / 系统关于）
  2. 像素级对齐原厂 14ShowFile.bin 动态文字与 51.icl 图标（文件列表、进度%、速度%、Z偏置、步距高亮、补光灯）
  3. 安全升级 13TouchFile.bin：
       - 将 Page 8 危险的「全部归零 (G28 含Z轴易撞笔)」拆分为两个安全独立按钮：
         左半「X 轴归零 (G28 X, key=5)」+ 右半「Y 轴归零 (G28 Y, key=9)」
       - 禁用 Page 7 无用的「温度」按钮 (key=0)，防止误触进入空页面
  4. 严格遵循 DWIN T5L 硬件 JPEG 解码规范打包 32.icl（4:2:0 基线、SOS 0xFF 4字节对齐、8B DMA 零尾、CRC16-MODBUS）
"""

import io
import os
import shutil
import struct
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

STOCK_DWIN = Path("/Users/link/.gemini/antigravity/brain/ff2807f4-ea15-455c-829f-c9ab13e00ca4/scratch/vyper_245_lcd/DWIN_SET")
OUT_ROOT = Path("/Users/link/Downloads/打印机/firmware/screen_plotter_ui")
OUT_DWIN = OUT_ROOT / "DWIN_SET"

W, H = 480, 800

# 配色体系（与原厂 14ShowFile 深色动态字体 & 51.icl 图标完美融合）
BG       = (237, 242, 248)   # 清爽极浅蓝灰底色（匹配原厂 51.icl 浅灰融合）
HDR_BG   = (230, 237, 246)   # 顶栏底色
HDR_LINE = (198, 210, 226)
NAVY     = (36, 68, 120)     # 主深蓝（与 51.icl 图标色系高度统一）
NAVY_DK  = (24, 48, 90)
BLUE_ACT = (46, 98, 184)     # 按下高亮蓝
CARD_BG  = (250, 252, 255)   # 按钮白底卡片
CARD_BD  = (56, 94, 152)     # 按钮描边
SLOT_BG  = (206, 216, 229)   # 动态读数框底色（与原厂完全一致保证文字清晰！）
MUTED_BG = (224, 230, 238)   # 禁用/免加热区域
MUTED_TX = (130, 144, 164)
TEXT_DK  = (28, 44, 68)
TEXT_SUB = (86, 104, 130)
WHITE    = (255, 255, 255)
GREEN    = (22, 138, 92)
AMBER    = (196, 120, 20)
RED      = (194, 54, 54)


# ==============================================================================
# 1. 字体加载
# ==============================================================================
def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/STHeiti Medium.ttc" if bold else "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_centered_text(dr: ImageDraw.ImageDraw, rect: Tuple[int, int, int, int], text: str, font, fill):
    x0, y0, x1, y1 = rect
    bbox = dr.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = x0 + (x1 - x0 - tw) / 2 - bbox[0]
    ty = y0 + (y1 - y0 - th) / 2 - bbox[1]
    dr.text((tx, ty), text, font=font, fill=fill)


def draw_rrect(dr: ImageDraw.ImageDraw, rect: Tuple[int, int, int, int], radius: int = 12, fill=CARD_BG, outline=CARD_BD, width: int = 2):
    dr.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)


def draw_header(dr: ImageDraw.ImageDraw, title: str, show_back: bool = True, pressed_back: bool = False):
    dr.rectangle((0, 0, W, 86), fill=HDR_BG)
    dr.line((0, 86, W, 86), fill=HDR_LINE, width=2)
    dr.text((28, 26), title, font=get_font(30, bold=True), fill=NAVY_DK)
    if show_back:
        # 返回箭头区域对齐原厂 (300..478, 0..88)
        bx0, by0, bx1, by1 = 382, 16, 456, 70
        bg = BLUE_ACT if pressed_back else CARD_BG
        fg = WHITE if pressed_back else NAVY
        draw_rrect(dr, (bx0, by0, bx1, by1), radius=10, fill=bg, outline=NAVY, width=2)
        # 简洁 U 型返回箭头
        cx, cy = 419, 43
        dr.line((cx - 14, cy - 6, cx + 10, cy - 6), fill=fg, width=4)
        dr.arc((cx + 2, cy - 6, cx + 20, cy + 12), start=270, end=90, fill=fg, width=4)
        dr.line((cx - 10, cy + 12, cx + 11, cy + 12), fill=fg, width=4)
        dr.polygon([(cx - 20, cy - 6), (cx - 8, cy - 14), (cx - 8, cy + 2)], fill=fg)


def draw_pen_emblem(dr: ImageDraw.ImageDraw, cx: int, cy: int, scale: float = 1.0, color=NAVY, accent=BLUE_ACT):
    """矢量钢笔/写字机龙门徽标"""
    s = scale
    # 外圆环 + 纸页折角
    r = int(68 * s)
    dr.ellipse((cx - r, cy - r, cx + r, cy + r), fill=WHITE, outline=color, width=max(2, int(4 * s)))
    # 纸张波浪书写线
    pts = [(cx - int(36*s), cy + int(32*s)), (cx - int(16*s), cy + int(24*s)),
           (cx + int(4*s), cy + int(36*s)), (cx + int(34*s), cy + int(26*s))]
    dr.line(pts, fill=accent, width=max(2, int(4 * s)))
    # 斜向钢笔尖
    pen = [
        (cx - int(14*s), cy + int(22*s)),  # 笔尖
        (cx - int(4*s),  cy - int(8*s)),
        (cx + int(28*s), cy - int(40*s)),
        (cx + int(42*s), cy - int(26*s)),
        (cx + int(10*s), cy + int(6*s)),
    ]
    dr.polygon(pen, fill=color)
    # 笔尖高光中缝
    dr.line((cx - int(11*s), cy + int(19*s), cx + int(10*s), cy - int(2*s)), fill=WHITE, width=max(1, int(2 * s)))


def draw_icon_doc(dr, cx, cy, fg):
    dr.rounded_rectangle((cx - 22, cy - 26, cx + 22, cy + 26), radius=5, outline=fg, width=3)
    for dy in (-10, 2, 14):
        dr.line((cx - 13, cy + dy, cx + 13, cy + dy), fill=fg, width=3)


def draw_icon_jog(dr, cx, cy, fg):
    dr.line((cx - 26, cy, cx + 26, cy), fill=fg, width=4)
    dr.line((cx, cy - 26, cx, cy + 26), fill=fg, width=4)
    dr.polygon([(cx, cy - 32), (cx - 8, cy - 20), (cx + 8, cy - 20)], fill=fg)
    dr.polygon([(cx, cy + 32), (cx - 8, cy + 20), (cx + 8, cy + 20)], fill=fg)
    dr.polygon([(cx - 32, cy), (cx - 20, cy - 8), (cx - 20, cy + 8)], fill=fg)
    dr.polygon([(cx + 32, cy), (cx + 20, cy - 8), (cx + 20, cy + 8)], fill=fg)


def draw_icon_pen_z(dr, cx, cy, fg):
    # 笔尖上下高度微调图标
    dr.polygon([(cx, cy + 24), (cx - 11, cy + 4), (cx - 11, cy - 24), (cx + 11, cy - 24), (cx + 11, cy + 4)], outline=fg, width=3)
    dr.line((cx - 26, cy + 26, cx + 26, cy + 26), fill=fg, width=3)
    dr.line((cx + 24, cy - 18, cx + 24, cy + 12), fill=fg, width=3)
    dr.polygon([(cx + 24, cy - 24), (cx + 18, cy - 14), (cx + 30, cy - 14)], fill=fg)
    dr.polygon([(cx + 24, cy + 18), (cx + 18, cy + 8), (cx + 30, cy + 8)], fill=fg)


def draw_icon_gear(dr, cx, cy, fg):
    import math
    for i in range(8):
        a = math.radians(i * 45)
        x1, y1 = cx + 20 * math.cos(a), cy + 20 * math.sin(a)
        x2, y2 = cx + 28 * math.cos(a), cy + 28 * math.sin(a)
        dr.line((x1, y1, x2, y2), fill=fg, width=6)
    dr.ellipse((cx - 21, cy - 21, cx + 21, cy + 21), outline=fg, width=6)
    dr.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=BG if fg == NAVY else BLUE_ACT)


def draw_icon_speed(dr, cx, cy, fg):
    dr.arc((cx - 24, cy - 24, cx + 24, cy + 24), start=140, end=40, fill=fg, width=4)
    dr.line((cx, cy, cx + 14, cy - 12), fill=fg, width=4)
    dr.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=fg)


def draw_icon_motor_off(dr, cx, cy, fg):
    dr.rounded_rectangle((cx - 22, cy - 18, cx + 22, cy + 18), radius=6, outline=fg, width=3)
    draw_centered_text(dr, (cx - 22, cy - 18, cx + 22, cy + 18), "OFF", get_font(16, True), fg)


# ==============================================================================
# 2. 各功能页面渲染器 (严格对齐 13TouchFile.bin 触控区 & 14ShowFile.bin 显示区)
# ==============================================================================
def render_page_main(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    # 顶栏状态条（替代无用的 0°C 热端/热床图标）
    dr.rectangle((0, 0, W, 72), fill=NAVY_DK)
    draw_centered_text(dr, (0, 0, W, 72), "VYPER 智能写字机 · CNC 终端", get_font(24, True), WHITE)

    # 中部定制写字机徽标
    draw_pen_emblem(dr, W // 2, 200, scale=1.0)
    draw_centered_text(dr, (0, 286, W, 336), "ANYCUBIC VYPER", get_font(32, True), NAVY_DK)
    draw_centered_text(dr, (0, 338, W, 372), "单线手写 · A4/A3 写字机 · 4轴 CNC", get_font(18, False), TEXT_SUB)

    # 4 个主卡片（严格对齐 Page 0/1 触控区 & Page 35 按下效果）
    cards = [
        ((32, 424, 228, 586), "脱机写字", "SD卡选G-code", draw_icon_doc),
        ((252, 424, 448, 586), "笔压微调", "Z偏置 / 准备", draw_icon_pen_z),
        ((32, 600, 228, 762), "对刀控制", "移轴 / 速度 / 灯", draw_icon_jog),
        ((252, 600, 448, 762), "系统设置", "声音 / 关于", draw_icon_gear),
    ]
    for rect, title, sub, icon_fn in cards:
        fill = BLUE_ACT if pressed else CARD_BG
        fg = WHITE if pressed else NAVY
        sub_c = (210, 228, 255) if pressed else TEXT_SUB
        draw_rrect(dr, rect, radius=14, fill=fill, outline=CARD_BD, width=2)
        cx = (rect[0] + rect[2]) // 2
        icon_fn(dr, cx, rect[1] + 54, fg)
        draw_centered_text(dr, (rect[0], rect[1] + 94, rect[2], rect[1] + 130), title, get_font(26, True), fg)
        draw_centered_text(dr, (rect[0], rect[1] + 128, rect[2], rect[1] + 154), sub, get_font(15, False), sub_c)
    return im


def render_page_files(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "写字文稿 (SD卡)", show_back=True, pressed_back=pressed)

    # 5 个文件名槽位（严格对齐原厂 Page 2 y=104..474）
    for y0 in (104, 183, 264, 345, 424):
        draw_rrect(dr, (34, y0, 448, y0 + 54), radius=8, fill=SLOT_BG, outline=(182, 196, 214), width=1)

    # 翻页 & 刷新
    nav = [
        ((34, 498, 158, 574), "上一页"),
        ((178, 498, 302, 574), "刷新"),
        ((322, 498, 448, 574), "下一页"),
    ]
    for rect, lbl in nav:
        fill = BLUE_ACT if pressed else CARD_BG
        fg = WHITE if pressed else NAVY
        draw_rrect(dr, rect, radius=10, fill=fill, outline=CARD_BD, width=2)
        draw_centered_text(dr, rect, lbl, get_font(22, True), fg)

    # 开始书写 & 断电续写
    btn1 = (34, 592, 448, 672)
    draw_rrect(dr, btn1, radius=12, fill=BLUE_ACT if pressed else NAVY, outline=NAVY_DK, width=2)
    draw_centered_text(dr, btn1, "开始书写选中文件", get_font(26, True), WHITE)

    btn2 = (34, 690, 448, 768)
    draw_rrect(dr, btn2, radius=12, fill=BLUE_ACT if pressed else CARD_BG, outline=CARD_BD, width=2)
    draw_centered_text(dr, btn2, "断电续写", get_font(24, True), WHITE if pressed else NAVY)
    return im


def render_page_status(is_paused: bool = False, pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "书写已暂停" if is_paused else "正在书写中...", show_back=False)

    # 4 个活动状态框（严格对齐原厂 Page 3/4 动态文字坐标！）
    labels = [
        ((28, 110, 232, 138), "当前文稿", (28, 144, 232, 200), ""),
        ((248, 110, 452, 138), "书写速度", (248, 144, 452, 200), "%"),
        ((28, 218, 232, 246), "已用时间", (28, 252, 232, 308), ""),
        ((248, 218, 452, 246), "书写进度", (248, 252, 452, 308), "%"),
    ]
    for lrect, title, brect, suffix in labels:
        draw_centered_text(dr, lrect, title, get_font(20, True), TEXT_DK)
        draw_rrect(dr, brect, radius=8, fill=SLOT_BG, outline=(182, 196, 214), width=1)
        if suffix:
            dr.text((brect[2] - 34, brect[1] + 15), suffix, font=get_font(22, True), fill=NAVY)

    # 底部原两格温度区改为写字机模式提示条
    draw_rrect(dr, (28, 344, 452, 418), radius=10, fill=(224, 235, 248), outline=(170, 192, 218), width=1)
    draw_centered_text(dr, (28, 348, 452, 384), "写字机模式 · 无需加热（实时可调 Z 笔压与速度）", get_font(17, True), NAVY)
    draw_centered_text(dr, (28, 382, 452, 414), "提示：若局部偏淡，点下方【笔压/速度微调】实时下压 Z", get_font(15, False), TEXT_SUB)

    # 3 个主按钮（严格对齐原厂 Page 3/4 触控区）
    b1 = (28, 464, 450, 552)
    b2 = (28, 568, 450, 658)
    b3 = (28, 670, 450, 760)
    fill1 = BLUE_ACT if pressed else (GREEN if is_paused else CARD_BG)
    fg1 = WHITE if (pressed or is_paused) else NAVY
    draw_rrect(dr, b1, radius=12, fill=fill1, outline=GREEN if is_paused else CARD_BD, width=2)
    draw_centered_text(dr, b1, "继续书写" if is_paused else "暂停书写", get_font(26, True), fg1)

    fill2 = RED if pressed else CARD_BG
    fg2 = WHITE if pressed else RED
    draw_rrect(dr, b2, radius=12, fill=fill2, outline=RED, width=2)
    draw_centered_text(dr, b2, "停止书写", get_font(26, True), fg2)

    fill3 = BLUE_ACT if pressed else CARD_BG
    fg3 = WHITE if pressed else NAVY
    draw_rrect(dr, b3, radius=12, fill=fill3, outline=CARD_BD, width=2)
    draw_centered_text(dr, b3, "笔压 / 速度微调", get_font(26, True), fg3)
    return im


def render_page_adjust(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "笔压与速度微调", show_back=True, pressed_back=pressed)

    # 顶部 2 行原温度项灰化标注（避免用户误解）
    for y0, lbl in ((163, "挤出温控"), (225, "热床温控")):
        dr.text((28, y0 + 13), lbl, font=get_font(20, False), fill=MUTED_TX)
        draw_rrect(dr, (164, y0, 434, y0 + 48), radius=6, fill=MUTED_BG, outline=(200, 208, 218), width=1)
        draw_centered_text(dr, (164, y0, 434, y0 + 48), "写字模式免加热", get_font(17, False), MUTED_TX)

    # 活跃项：书写速度 & 辅助 PWM（严格对齐原厂 Page 5 坐标）
    for y0, lbl in ((300, "书写速度"), (374, "辅助PWM")):
        dr.text((28, y0 + 13), lbl, font=get_font(22, True), fill=TEXT_DK)
        draw_rrect(dr, (164, y0, 434, y0 + 48), radius=6, fill=SLOT_BG, outline=(170, 186, 206), width=1)
        dr.text((396, y0 + 12), "%", font=get_font(22, True), fill=NAVY)

    # Z 轴笔压微调 (- 0.05 / + 0.05 mm)，严格对齐 k2(166,442-237,510) 和 k3(361,437-432,505)
    dr.text((28, 460), "Z 笔压微调", font=get_font(22, True), fill=NAVY_DK)
    draw_rrect(dr, (166, 444, 236, 504), radius=8, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
    draw_centered_text(dr, (166, 444, 236, 504), "-", get_font(34, True), WHITE if pressed else NAVY)
    draw_rrect(dr, (244, 444, 354, 504), radius=6, fill=SLOT_BG, outline=(170, 186, 206), width=1)
    draw_rrect(dr, (362, 444, 434, 504), radius=8, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
    draw_centered_text(dr, (362, 444, 434, 504), "+", get_font(34, True), WHITE if pressed else NAVY)

    # 补光灯切换（严格对齐 k4(168,514-438,586) & 51.icl LED 图标 @ (280,532)）
    dr.text((28, 536), "补光灯切换", font=get_font(22, True), fill=TEXT_DK)
    draw_rrect(dr, (168, 518, 434, 584), radius=10, fill=BLUE_ACT if pressed else CARD_BG, outline=CARD_BD, width=2)

    # 确定保存按钮 k7(102,633-372,705)
    btn_ok = (104, 634, 374, 704)
    draw_rrect(dr, btn_ok, radius=12, fill=BLUE_ACT if pressed else NAVY, outline=NAVY_DK, width=2)
    draw_centered_text(dr, btn_ok, "确定并保存 (M500)", get_font(24, True), WHITE)
    return im


def render_page_tools(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "对刀与控制", show_back=True, pressed_back=pressed)

    # 5 个行按钮严格对齐原厂 Page 7 触控区:
    # k2(26,137-449,248), k3(25,254-444,367)[禁用], k4(29,372-444,481), k6(30,491-449,604)[LED@72,515], k5(28,611-453,717)
    rows = [
        ((30, 140, 448, 244), "手动对刀 (XY / Z 移轴)", "dot", True, draw_icon_jog),
        ((30, 258, 448, 362), "温度控制 (写字模式免加热)", "disabled", False, None),
        ((30, 376, 448, 480), "书写速度调节 (%)", "normal", True, draw_icon_speed),
        ((30, 494, 448, 598), "补光灯开关", "led", True, None),  # 左侧 (72,515) 留给 51.icl 动态灯泡图标
        ((30, 612, 448, 716), "释放电机 (手推放纸)", "normal", True, draw_icon_motor_off),
    ]
    for rect, label, kind, enabled, icon_fn in rows:
        if not enabled:
            draw_rrect(dr, rect, radius=12, fill=MUTED_BG, outline=(202, 210, 222), width=1)
            draw_centered_text(dr, rect, label, get_font(22, False), MUTED_TX)
            continue
        fill = BLUE_ACT if pressed else CARD_BG
        fg = WHITE if pressed else NAVY
        draw_rrect(dr, rect, radius=12, fill=fill, outline=CARD_BD, width=2)
        if icon_fn:
            icon_fn(dr, rect[0] + 62, (rect[1] + rect[3]) // 2, fg)
            draw_centered_text(dr, (rect[0] + 100, rect[1], rect[2] - 16, rect[3]), label, get_font(25, True), fg)
        else:
            # LED 按钮：左侧 72..135 留空给 51.icl 灯泡动态图
            draw_centered_text(dr, (rect[0] + 115, rect[1], rect[2] - 16, rect[3]), label, get_font(25, True), fg)
    return im


def render_page_move(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "手动对刀 (移轴)", show_back=True, pressed_back=pressed)

    # 步距栏（严格对齐 51.icl 图标 61/62/63 @ (147,156), (243,156), (339,156)，尺寸 91×47！）
    dr.text((28, 166), "步距 mm", font=get_font(22, True), fill=TEXT_DK)
    for (x0, lbl) in ((147, "0.1"), (243, "1.0"), (339, "10")):
        rect = (x0, 156, x0 + 90, 203)
        draw_rrect(dr, rect, radius=6, fill=BLUE_ACT if pressed else SLOT_BG, outline=CARD_BD, width=1)
        draw_centered_text(dr, rect, lbl, get_font(22, True), WHITE if pressed else NAVY_DK)

    # XY 方向十字按键（严格对齐 Page 8 触控区！）
    # k6 Y+(126,250-187,321), k8 Y-(126,379-189,451), k2 X-(41,316-121,385), k4 X+(191,321-268,383)
    xy_btns = [
        ((122, 248, 192, 320), "Y+", "后"),
        ((122, 380, 192, 452), "Y-", "前"),
        ((38,  316, 120, 384), "X-", "左"),
        ((194, 316, 272, 384), "X+", "右"),
    ]
    for rect, main_l, sub_l in xy_btns:
        fill = BLUE_ACT if pressed else CARD_BG
        fg = WHITE if pressed else NAVY
        draw_rrect(dr, rect, radius=10, fill=fill, outline=NAVY, width=2)
        draw_centered_text(dr, (rect[0], rect[1] + 4, rect[2], rect[1] + 42), main_l, get_font(24, True), fg)
        draw_centered_text(dr, (rect[0], rect[1] + 38, rect[2], rect[3] - 4), sub_l, get_font(16, False), WHITE if pressed else TEXT_SUB)
    # XY 中心标示
    draw_centered_text(dr, (124, 324, 190, 376), "XY", get_font(20, True), MUTED_TX)

    # Z 抬笔 / 落笔按钮（严格对齐 k12(368,253-437,328) & k10(363,372-435,451)）
    z_up = (356, 248, 444, 328)
    z_dn = (356, 372, 444, 452)
    draw_rrect(dr, z_up, radius=10, fill=GREEN if pressed else CARD_BG, outline=GREEN, width=2)
    draw_centered_text(dr, (z_up[0], z_up[1] + 8, z_up[2], z_up[1] + 44), "Z+", get_font(26, True), WHITE if pressed else GREEN)
    draw_centered_text(dr, (z_up[0], z_up[1] + 44, z_up[2], z_up[3] - 6), "抬笔", get_font(18, True), WHITE if pressed else GREEN)

    draw_rrect(dr, z_dn, radius=10, fill=AMBER if pressed else CARD_BG, outline=AMBER, width=2)
    draw_centered_text(dr, (z_dn[0], z_dn[1] + 8, z_dn[2], z_dn[1] + 44), "Z-", get_font(26, True), WHITE if pressed else AMBER)
    draw_centered_text(dr, (z_dn[0], z_dn[1] + 44, z_dn[2], z_dn[3] - 6), "落笔", get_font(18, True), WHITE if pressed else AMBER)

    # 安全升级底栏：已拆分为两个独立安全按钮（X 轴归零 key=5 & Y 轴归零 key=9），绝不触发危险的 G28 Z！
    hx = (44, 548, 232, 636)
    hy = (248, 548, 436, 636)
    draw_rrect(dr, hx, radius=12, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
    draw_centered_text(dr, hx, "X 轴归零", get_font(24, True), WHITE if pressed else NAVY)

    draw_rrect(dr, hy, radius=12, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
    draw_centered_text(dr, hy, "Y 轴归零", get_font(24, True), WHITE if pressed else NAVY)

    # 底部安全提示卡片
    draw_rrect(dr, (34, 668, 446, 756), radius=10, fill=(224, 236, 248), outline=(170, 192, 218), width=1)
    draw_centered_text(dr, (34, 676, 446, 714), "安全保护：已禁用 Z 轴归零防止撞断笔尖", get_font(18, True), NAVY)
    draw_centered_text(dr, (34, 714, 446, 748), "微调笔压请点主界面【笔压微调】(±0.05mm)", get_font(16, False), TEXT_SUB)
    return im


def render_page_speed(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "书写速度调节", show_back=True, pressed_back=pressed)

    # 严格对齐原厂 Page 10 四个数值槽和 -/+ 位置
    blocks = [
        ("当前辅助 PWM / 风扇", 136, False),
        ("目标辅助 PWM / 风扇", 252, True),
        ("当前全局书写速度",     378, False),
        ("目标全局书写速度",     494, True),
    ]
    for title, y_top, has_pm in blocks:
        draw_centered_text(dr, (80, y_top - 30, 400, y_top - 2), title, get_font(20, True), TEXT_DK)
        draw_rrect(dr, (124, y_top, 356, y_top + 56), radius=8, fill=SLOT_BG, outline=(172, 188, 208), width=1)
        dr.text((314, y_top + 14), "%", font=get_font(22, True), fill=NAVY)
        if has_pm:
            draw_rrect(dr, (40, y_top, 110, y_top + 56), radius=8, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
            draw_centered_text(dr, (40, y_top, 110, y_top + 56), "-", get_font(32, True), WHITE if pressed else NAVY)
            draw_rrect(dr, (370, y_top, 440, y_top + 56), radius=8, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
            draw_centered_text(dr, (370, y_top, 440, y_top + 56), "+", get_font(32, True), WHITE if pressed else NAVY)

    btn_ok = (44, 632, 440, 712)
    draw_rrect(dr, btn_ok, radius=12, fill=BLUE_ACT if pressed else NAVY, outline=NAVY_DK, width=2)
    draw_centered_text(dr, btn_ok, "确认应用速度", get_font(26, True), WHITE)
    return im


def render_page_system(pressed: bool = False, audio_on: bool = True) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "系统设置", show_back=True, pressed_back=pressed)

    # 严格对齐 Page 11 / 117: k2(30,196-443,312), k4(26,323-442,431), k5(29,446-444,561)
    audio_lbl = "蜂 鸣 器 提 示 音（开）" if audio_on else "蜂 鸣 器 提 示 音（关）"
    btns = [
        ((32, 200, 444, 308), "语  言  (中 / EN)"),
        ((32, 326, 444, 434), audio_lbl),
        ((32, 452, 444, 560), "关 于 写 字 机"),
    ]
    for rect, lbl in btns:
        draw_rrect(dr, rect, radius=12, fill=BLUE_ACT if pressed else CARD_BG, outline=CARD_BD, width=2)
        draw_centered_text(dr, (rect[0] + 24, rect[1], rect[2] - 24, rect[3]), lbl, get_font(26, True), WHITE if pressed else NAVY)
    return im


def render_page_about(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "关于写字机", show_back=True, pressed_back=pressed)

    # 严格对齐 Page 13 的固件版本动态显示框 (y≈300..350)
    rows = [
        ("设备名称", 160, "Anycubic Vyper 智能写字机"),
        ("主板固件版本", 270, ""),   # 留空由 Marlin 动态填入 TXT_VERSION!
        ("有效书写幅面", 380, "245 × 245 × 260 mm (支持 A4/A3)"),
        ("扩展能力", 490, "单线手写 · 4轴 CNC · 激光 PWM"),
    ]
    for title, y0, val in rows:
        draw_centered_text(dr, (40, y0, 440, y0 + 30), title, get_font(20, True), TEXT_DK)
        draw_rrect(dr, (44, y0 + 34, 436, y0 + 84), radius=8, fill=SLOT_BG, outline=(176, 192, 212), width=1)
        if val:
            draw_centered_text(dr, (44, y0 + 34, 436, y0 + 84), val, get_font(20, True), NAVY_DK)
    return im


def render_page_prepare(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "笔压与准备", show_back=True, pressed_back=pressed)

    # k2(17,227-457,338) 是唯一有效入口（k3预热/k4换丝在无热端固件下自动忽略）
    b_lvl = (28, 228, 452, 336)
    draw_rrect(dr, b_lvl, radius=14, fill=BLUE_ACT if pressed else CARD_BG, outline=NAVY, width=2)
    draw_icon_pen_z(dr, 88, 282, WHITE if pressed else NAVY)
    draw_centered_text(dr, (130, 228, 440, 336), "Z 轴笔压微调 / 调平", get_font(26, True), WHITE if pressed else NAVY)

    # 下方改为实用写字机操作小贴士卡片（取代无用的预热/换丝按钮）
    guide = (28, 376, 452, 690)
    draw_rrect(dr, guide, radius=14, fill=CARD_BG, outline=(182, 198, 218), width=2)
    draw_centered_text(dr, (28, 392, 452, 432), "Vyper 写字机快捷流程", get_font(22, True), NAVY_DK)
    dr.line((54, 438, 426, 438), fill=HDR_LINE, width=2)
    tips = [
        "1. 进【对刀控制】->【手动对刀】调笔尖",
        "2. 轻触纸面后，也可接 Mac 运行脚本",
        "3. 脱机写字：将 .gcode 拷入主板 SD 卡",
        "4. 写字中点【笔压微调】可 ±0.05mm 加压",
        "5. 换纸时点【释放电机】轻松手推热床",
    ]
    y = 456
    for t in tips:
        dr.text((50, y), t, font=get_font(18, False), fill=TEXT_DK)
        y += 42
    return im


def render_page_level_menu(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "笔压与调平", show_back=True, pressed_back=pressed)

    # k2(26,233-441,348) 自动调平, k3(27,358-442,473) Z轴补偿
    b1 = (30, 236, 446, 344)
    b2 = (30, 360, 446, 468)
    draw_rrect(dr, b1, radius=12, fill=BLUE_ACT if pressed else CARD_BG, outline=CARD_BD, width=2)
    draw_centered_text(dr, b1, "应变片探针检测 (自动调平)", get_font(24, True), WHITE if pressed else NAVY)

    draw_rrect(dr, b2, radius=12, fill=BLUE_ACT if pressed else NAVY, outline=NAVY_DK, width=2)
    draw_centered_text(dr, b2, "Z 轴笔压微调 (±0.05 mm)", get_font(25, True), WHITE)
    return im


def render_page_zoffset(pressed: bool = False) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_header(dr, "Z 轴笔压微调", show_back=True, pressed_back=pressed)

    draw_centered_text(dr, (40, 178, 440, 224), "每次微调 ±0.05 mm（负值=加重笔压）", get_font(20, True), TEXT_SUB)

    # 严格对齐 Page 17: k2(59,274-157,352) -, 数值框(168..324), k3(334,267-432,344) +, k4(75,394-407,485) 确认
    draw_rrect(dr, (58, 272, 156, 350), radius=10, fill=AMBER if pressed else CARD_BG, outline=AMBER, width=2)
    draw_centered_text(dr, (58, 272, 156, 350), "- 压笔", get_font(24, True), WHITE if pressed else AMBER)

    draw_rrect(dr, (168, 276, 322, 346), radius=8, fill=SLOT_BG, outline=(170, 186, 206), width=1)

    draw_rrect(dr, (334, 272, 432, 350), radius=10, fill=GREEN if pressed else CARD_BG, outline=GREEN, width=2)
    draw_centered_text(dr, (334, 272, 432, 350), "+ 抬笔", get_font(24, True), WHITE if pressed else GREEN)

    btn_save = (76, 396, 406, 482)
    draw_rrect(dr, btn_save, radius=12, fill=BLUE_ACT if pressed else NAVY, outline=NAVY_DK, width=2)
    draw_centered_text(dr, btn_save, "保存笔压补偿 (M500)", get_font(25, True), WHITE)
    return im


# ==============================================================================
# 3. DWIN T5L 硬件 JPEG 编码 & DGUS_3 .icl 打包器（含 CRC16-MODBUS 校验）
# ==============================================================================
def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
    return crc


def encode_t5l_jpeg_entry(im: Image.Image, quality: int = 88) -> bytes:
    """将 PIL Image 编码为 DWIN T5L 硬件解码器兼容的 ICL 条目 (10B头 + SOS 4字节对齐 + 8B DMA零尾)"""
    rgb = im.convert("RGB")
    w, h = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, subsampling=2, progressive=False, optimize=False)
    jpg = buf.getvalue()

    # 定位 SOS (0xFFDA)
    sos = jpg.find(b"\xff\xda")
    assert sos > 0, "Invalid JPEG: missing SOS marker"
    sos_len = struct.unpack(">H", jpg[sos + 2 : sos + 4])[0]
    orig_hdr_end = sos + 2 + sos_len

    # T5L 规范：(10 + f1) 必须 4 字节对齐，通过在 SOS 尾部补 0xFF 实现
    pad_sos = (4 - ((10 + orig_hdr_end) % 4)) % 4
    new_sos_len = sos_len + pad_sos
    hdr_bytes = jpg[: sos + 2] + struct.pack(">H", new_sos_len) + jpg[sos + 4 : orig_hdr_end] + (b"\xff" * pad_sos)
    f1 = len(hdr_bytes)
    assert (10 + f1) % 4 == 0

    scan_raw = jpg[orig_hdr_end:]
    # 末尾至少补 8 个 0x00 并对齐 4 字节（T5L DMA 要求）
    padded_scan_len = ((len(scan_raw) + 8 + 3) // 4) * 4
    scan_bytes = scan_raw + b"\x00" * (padded_scan_len - len(scan_raw))

    entry_hdr = struct.pack(">HHHI", w, h, f1, len(scan_bytes))
    entry = entry_hdr + hdr_bytes + scan_bytes
    assert len(entry) % 4 == 0
    return entry


def repack_icl_with_overrides(stock_icl_path: Path, overrides: Dict[int, Image.Image], out_icl_path: Path):
    """读取原厂 32.icl，仅替换指定页码，保留其余全部页面字节，重新计算偏移与 CRC16"""
    raw = stock_icl_path.read_bytes()
    assert raw[:6] == b"DGUS_3"
    non_empty_count = struct.unpack(">H", raw[13:15])[0]
    first_off = struct.unpack(">I", raw[16:20])[0]
    n_slots = (first_off - 16) // 4

    old_offs = [struct.unpack(">I", raw[16 + i * 4 : 20 + i * 4])[0] for i in range(n_slots)]

    # 提取每个槽位的原始条目字节
    entries: List[bytes] = []
    for i in range(n_slots):
        o = old_offs[i]
        if o == 0:
            entries.append(b"")
        else:
            w, h, f1, sl = struct.unpack(">HHHI", raw[o : o + 10])
            entries.append(raw[o : o + 10 + f1 + sl])

    # 替换自定义页面（quality=80，画面清晰且确保 32.icl 远小于 19×256KB = 4,980,736B 绝不越界覆盖 51.icl！）
    for pg, img in overrides.items():
        entries[pg] = encode_t5l_jpeg_entry(img, quality=80)

    # 重新拼装偏移表与正文
    new_offs = []
    cur = 16 + n_slots * 4
    body = bytearray()
    valid_cnt = 0
    for e in entries:
        if not e:
            new_offs.append(0)
        else:
            new_offs.append(cur)
            body.extend(e)
            cur += len(e)
            valid_cnt += 1

    table = b"".join(struct.pack(">I", o) for o in new_offs)
    payload_after_crc = struct.pack(">IBHB", 8 + len(table) + len(body), raw[12], valid_cnt, raw[15]) + table + bytes(body)
    crc = crc16_modbus(payload_after_crc)
    final_bytes = b"DGUS_3" + struct.pack("<H", crc) + payload_after_crc

    max_32_bytes = (51 - 32) * 262144  # Block 32..50 = 19 * 256KB = 4,980,736 B
    assert len(final_bytes) < max_32_bytes, f"32.icl ({len(final_bytes)} B) exceeds NOR flash slot before 51.icl ({max_32_bytes} B)!"
    out_icl_path.write_bytes(final_bytes)
    print(
        f"[32.icl 打包完成] {out_icl_path} ({len(final_bytes)/1024/1024:.2f} MB / 上限 {max_32_bytes/1024/1024:.2f} MB, "
        f"余量 {(max_32_bytes-len(final_bytes))/1024:.0f} KB, 替换 {len(overrides)} 页, CRC=0x{crc:04x})"
    )
    return final_bytes


# ==============================================================================
# 4. 安全升级 13TouchFile.bin（拆分 Page 8 危险 G28 为独立 X归零 + Y归零）
# ==============================================================================
def patch_touch_file(stock_touch: Path, out_touch: Path):
    data = bytearray(stock_touch.read_bytes())
    assert data[-2:] == b"\xff\xff", "Unexpected 13TouchFile terminator"

    found_p8_home = False
    found_p7_temp = False

    for off in range(0, len(data) - 31, 16):
        pg, x0, y0, x1, y1, nxt, eff, mode, ctype = struct.unpack(">HHHHHHHBB", data[off : off + 16])
        if mode not in (0xFE, 0xFF):
            continue
        vp, val = struct.unpack(">HxxH", data[off + 16 : off + 22])

        # 1) Page 8 原「全部归零」(key=17, 47..435, 550..636) -> 左半改为「X 轴归零」(key=5, 44..232)
        if pg == 8 and val == 17 and x0 == 47 and y0 == 550:
            struct.pack_into(">HHHH", data, off + 2, 44, 548, 232, 636)
            struct.pack_into(">H", data, off + 20, 5)  # key=5 -> G28 X
            found_p8_home = True

        # 2) Page 7 原「温度」(key=3, 25..444, 254..367) -> 禁用 (key=0, eff=0xFF00)
        if pg == 7 and val == 3 and x0 == 25 and y0 == 254:
            struct.pack_into(">H", data, off + 12, 0xFF00)  # no press highlight
            struct.pack_into(">H", data, off + 20, 0)       # key=0 ignored by Marlin
            found_p7_temp = True

    assert found_p8_home, "Failed to locate Page 8 Home button in 13TouchFile.bin!"
    assert found_p7_temp, "Failed to locate Page 7 Temp button in 13TouchFile.bin!"

    # 在末尾 0xFFFF 之前插入新按钮：Page 8 右半「Y 轴归零」(key=9, 248..436, 548..636, eff=42)
    y_home_rec = struct.pack(
        ">HHHHHHHBBHxxH",
        8, 248, 548, 436, 636, 0xFF00, 42, 0xFE, 0x05, 0xFE10, 9
    ) + (b"\x00" * 10)
    assert len(y_home_rec) == 32

    patched = bytes(data[:-2]) + y_home_rec + b"\xff\xff"
    out_touch.write_bytes(patched)
    print(f"[13TouchFile.bin 升级完成] Page 8 拆分为安全 X归零(key=5) + Y归零(key=9)，并禁用 Page 7 温度键 ({len(patched)} B)")


def main():
    OUT_DWIN.mkdir(parents=True, exist_ok=True)

    # 1. 先自检：空替换重打包原厂 32.icl 必须 100% 字节一致！
    test_icl = OUT_ROOT / "_selftest_32.icl"
    repacked = repack_icl_with_overrides(STOCK_DWIN / "32.icl", {}, test_icl)
    orig = (STOCK_DWIN / "32.icl").read_bytes()
    assert repacked == orig, "CRITICAL: DGUS_3 ICL round-trip mismatch!"
    test_icl.unlink()
    print("[自检通过] DGUS_3 32.icl 无损重打包 100% 字节一致！")

    # 2. 生成全部写字机定制页面（正常态 + 按下高亮态）
    custom_pages: Dict[int, Image.Image] = {
        0:  render_page_main(False),
        1:  render_page_main(False),
        35: render_page_main(True),

        2:  render_page_files(False),
        36: render_page_files(True),

        3:  render_page_status(is_paused=True, pressed=False),
        4:  render_page_status(is_paused=False, pressed=False),
        38: render_page_status(is_paused=True, pressed=True),

        5:  render_page_adjust(False),
        39: render_page_adjust(True),

        7:  render_page_tools(False),
        41: render_page_tools(True),

        8:  render_page_move(False),
        42: render_page_move(True),

        10: render_page_speed(False),
        44: render_page_speed(True),

        11:  render_page_system(False, audio_on=True),
        117: render_page_system(False, audio_on=False),
        13:  render_page_about(False),
        45:  render_page_system(True, audio_on=True),

        15: render_page_prepare(False),
        46: render_page_prepare(True),

        16: render_page_level_menu(False),
        47: render_page_level_menu(True),

        17: render_page_zoffset(False),
        48: render_page_zoffset(True),
    }

    # 3. 复制其余核心 DWIN 刷机文件（只保留纯 ASCII 文件名，确保 FAT32 100% 兼容且刷机极快）
    core_files = [
        "0_DWIN_ASC.HZK",
        "14ShowFile.bin",
        "22_Config.bin",
        "24_GBK24_宋体.HZK",
        "51.icl",
        "DWINOS_动画.bin",
        "T5LCFG.CFG",
    ]
    # 注意：部分 DWIN Bootloader 对非 ASCII 文件名敏感，但字库/OS前缀数字必须保留！
    rename_map = {
        "24_GBK24_宋体.HZK": "24_GBK24.HZK",
        "DWINOS_动画.bin":   "DWINOS_ANIM.bin",
    }
    for fname in core_files:
        src = STOCK_DWIN / fname
        dst = OUT_DWIN / rename_map.get(fname, fname)
        shutil.copy2(src, dst)

    # 4. 打包定制 32.icl & 升级版 13TouchFile.bin
    repack_icl_with_overrides(STOCK_DWIN / "32.icl", custom_pages, OUT_DWIN / "32.icl")
    patch_touch_file(STOCK_DWIN / "13TouchFile.bin", OUT_DWIN / "13TouchFile.bin")

    # 5. 生成高清晰 UI 预览总览图（12 个核心页面）
    preview_order = [1, 2, 4, 5, 7, 8, 10, 11, 13, 15, 16, 17]
    cols, tw, th = 4, 240, 400
    rows = (len(preview_order) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + 18) + 18, rows * (th + 38) + 18), (28, 34, 46))
    dr = ImageDraw.Draw(sheet)
    lbl_font = get_font(16, True)
    for idx, pnum in enumerate(preview_order):
        r, c = divmod(idx, cols)
        x = 18 + c * (tw + 18)
        y = 18 + r * (th + 38)
        sheet.paste(custom_pages[pnum].resize((tw, th), Image.Resampling.LANCZOS), (x, y + 26))
        dr.text((x + 4, y + 4), f"Page {pnum}", font=lbl_font, fill=(140, 210, 255))

    preview_png = OUT_ROOT / "preview_plotter_ui.png"
    sheet.save(preview_png)
    print(f"[预览总览图已生成] {preview_png}")

    # 列出最终 DWIN_SET 内容
    print("\n=== 最终定制 DWIN_SET 文件清单 ===")
    total_sz = 0
    for p in sorted(OUT_DWIN.iterdir()):
        sz = p.stat().st_size
        total_sz += sz
        print(f"  {sz:10d}  {p.name}")
    print(f"总大小: {total_sz / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
