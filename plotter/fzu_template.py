#!/usr/bin/env python3
"""
福州大学 A3 科实验报告专用模板引擎 (fzu_template.py)
====================================================
基于实测模板尺寸 (420 × 297 mm 横向 A3 对折页)：
  - 左半页 (X ∈ [0, 210] mm) : 科目/专业/级/学号/班/组/姓名/日期/同组者/实验题目/目的/仪器/原理
  - 右半页 (X ∈ [210, 420] mm): 续写区（自动避开右下角「教师签名 / 年月日」区域）

两种适配 Vyper (245×245 mm) 的放纸模式：
  1. folded（默认推荐）：将 A3 沿中缝对折成 A4 (210×297 mm)，宽度完全落在 Vyper 行程内，
     零横向拼接，自动按行缝切分为上/下区（不把任何一行字腰斩），左页移纸一次、翻面写右页！
  2. flat  ：整张 A3 摊平不折叠，自动逆时针旋转 90° 落到 297×420 mm 竖放纸面穿过龙门，自动分区拼接。
"""

import glob
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

Polyline = np.ndarray

A3_W = 420.0
A3_H = 297.0
TEMPLATE_PNG_DEFAULT = Path(__file__).resolve().parent / "templates" / "fzu_lab_report_a3.png"

# ==============================================================================
# 1. 实测 福州大学 A3 模板精确坐标表 (单位 mm，原点在整张 A3 左下角)
# ==============================================================================
# 常用长专业/课程自然简写表（0.5mm 弹簧笔防糊字：短横线优先简写，或向左自然延伸，绝不压缩成蚂蚁字！）
SMART_FIELD_ABBREVS: Dict[str, str] = {
    "计算机科学与技术": "计科",
    "软件工程": "软工",
    "网络空间安全": "网安",
    "人工智能": "人工智能",
    "电子信息工程": "电信",
    "通信工程": "通信",
    "数据科学与大数据技术": "大数据",
    "信息安全": "信安",
}

# (x_start, x_end, y_base, max_font_mm, align, overflow_dir)
# overflow_dir: "left"=允许向横线左外侧延伸绝不碰右侧印刷字; "right"=允许向右侧延伸; "both"=居中两侧延伸
FZU_HEADER_FIELDS: Dict[str, Tuple[float, float, float, float, str, str]] = {
    "subject":    (89.8,  132.1, 228.5, 6.8, "center", "left"),   # _______ 科实验报告
    "major":      (19.7,   38.6, 212.1, 6.6, "right",  "left"),   # _____ 专业 (允许向左延伸，绝不压成小字)
    "grade":      (52.1,   70.5, 212.1, 6.0, "center", "both"),   # _____ 级
    "student_id": (92.7,  111.2, 212.1, 5.6, "center", "both"),   # 学号 _____
    "class_name": (112.8, 130.8, 212.1, 6.0, "center", "both"),   # _____ 班
    "group":      (145.5, 164.0, 212.1, 6.0, "center", "both"),   # 第 ___ 组
    "name":       (184.2, 202.5, 212.1, 6.6, "left",   "right"),  # 姓名 _____ (实纸约6.0mm，向右自然舒展绝不糊)
    "year":       (42.2,   77.1, 200.6, 5.8, "center", "both"),   # 做实验日期 _____ 年
    "month":      (84.9,  110.3, 200.6, 5.8, "center", "both"),   # _____ 月
    "day":        (117.7, 140.3, 200.6, 5.8, "center", "both"),   # _____ 日
    "partner":    (184.2, 202.5, 200.6, 6.6, "left",   "right"),  # 同组者 _____
    "title":      (20.0,  200.0, 176.5, 7.2, "center", "both"),   # 实验题目下方居中（避开印刷字与目的行）
}

# 正文区域参数（0.5mm 弹簧笔防糊规范：默认行距 >= 8.0mm，字高 >= 5.5mm！）
PURPOSE_BOX = dict(first_x=49.5, x0=24.0, x1=196.0, y_start=171.0, y_min=156.0, line_pitch=8.0)
INSTRUMENTS_BOX = dict(first_x=49.5, x0=24.0, x1=196.0, y_start=149.5, y_min=135.0, line_pitch=8.0)
PRINCIPLE_BOX = dict(first_x=24.0, x0=24.0, x1=196.0, y_start=122.0, y_min=48.0, line_pitch=8.2)
RIGHT_PAGE_BOX = dict(first_x=222.0, x0=222.0, x1=402.0, y_start=264.0, y_min=48.0, line_pitch=8.2)

# 印刷基准对位点（用于实体福大纸张 3 点缩放/偏移标定）
LEFT_LANDMARK_A4 = (19.7, 211.7)  # 左页「_____ 专业」下划线最左端精确坐标
FZU_CALIBRATION_PATH = Path(__file__).resolve().parent / "fzu_paper_calibration.json"
A4_CALIBRATION_PATH = Path(__file__).resolve().parent / "a4_calibration.json"


def load_fzu_paper_calibration() -> dict:
    """读取实体福大实验纸的实测仿射缩放/偏移参数 (sx, sy, dx, dy)"""
    if FZU_CALIBRATION_PATH.exists():
        try:
            return json.loads(FZU_CALIBRATION_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"sx": 1.0, "sy": 1.0, "dx": 0.0, "dy": 0.0, "calibrated": False}


def load_z_slope_from_a4_cal() -> float:
    """从 a4_calibration.json 读取右侧床面相对左侧的柔和 Z 补偿量 (mm per 210mm)"""
    if A4_CALIBRATION_PATH.exists():
        try:
            cal = json.loads(A4_CALIBRATION_PATH.read_text(encoding="utf-8"))
            dz = float(cal.get("calibration_summary", {}).get("dz_mm", 0.0))
            # 保守取 60% 防止过抬或过压（例如实测 +0.50 -> 柔和补偿 +0.30）
            return max(-0.8, min(0.8, dz * 0.6))
        except Exception:
            pass
    return 0.0


# ==============================================================================
# 2. 手写 / 楷体 / 常用中文字体自动解析（兼容 macOS AssetsV2 动态路径）
# ==============================================================================
_FONT_CACHE: Dict[str, str] = {}

FONT_SEARCH_PATTERNS = {
    "hand":    ["/System/Library/AssetsV2/**/Hanzipen.ttc"],
    "kai":     ["/System/Library/AssetsV2/**/Kaiti.ttc", "/System/Library/AssetsV2/**/BiauKai.ttc"],
    "xingkai": ["/System/Library/AssetsV2/**/Xingkai.ttc"],
    "lingwai": ["/System/Library/AssetsV2/**/LingWaiSC-Medium.otf"],
    "light":   ["/System/Library/Fonts/STHeiti Light.ttc"],
    "hei":     ["/System/Library/Fonts/STHeiti Medium.ttc"],
    "song":    ["/System/Library/Fonts/Supplemental/Songti.ttc"],
    "sans":    ["/System/Library/Fonts/Hiragino Sans GB.ttc"],
    "arial":   ["/System/Library/Fonts/Supplemental/Arial.ttf"],
}


def resolve_font_path(font_key: str = "hand") -> str:
    if font_key in _FONT_CACHE:
        return _FONT_CACHE[font_key]
    if os.path.exists(font_key):
        _FONT_CACHE[font_key] = font_key
        return font_key

    patterns = FONT_SEARCH_PATTERNS.get(font_key, [])
    for pat in patterns:
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            _FONT_CACHE[font_key] = matches[0]
            return matches[0]

    # 依次回退
    for fallback in ("hand", "kai", "light", "song"):
        for pat in FONT_SEARCH_PATTERNS[fallback]:
            matches = sorted(glob.glob(pat, recursive=True))
            if matches:
                _FONT_CACHE[font_key] = matches[0]
                return matches[0]
    raise FileNotFoundError(f"未找到可用中文字体: {font_key}")


# ==============================================================================
# 3. 拟人手写排版引擎（逐字渲染 + 自动换行 + 轻微手写抖动）
# ==============================================================================
def _char_advance(ch: str, font_mm: float) -> float:
    if ch == " ":
        return font_mm * 0.42
    if ch == "\t":
        return font_mm * 1.6
    code = ord(ch)
    if code < 128:
        if ch in "il1I.,:;!'|":
            return font_mm * 0.36
        if ch in "mwMW":
            return font_mm * 0.78
        return font_mm * 0.56
    if ch in "，。、；：！？）》】」":
        return font_mm * 0.75
    if ch in "（《【「":
        return font_mm * 0.78
    return font_mm * 1.04


def _render_char_polys(
    ch: str,
    x: float,
    y: float,
    font_mm: float,
    prop,
    rng: random.Random,
    humanize: float,
    single_stroke_style: Optional[str] = None,
) -> Tuple[List[Polyline], float]:
    """将单个字符渲染为矢量路径（single_stroke_style 非空时使用真单线手写笔锋，绝不空心！）"""
    if single_stroke_style is not None:
        import single_stroke_font as ssf
        # single_stroke_style 格式: "pen" / "free" / "neat"
        preset_name = single_stroke_style if single_stroke_style in ssf.HANDWRITING_PRESETS else "pen"
        hershey_s = ssf.HANDWRITING_PRESETS[preset_name]["hershey"]
        return ssf.render_single_stroke_char(
            ch, x, y, font_mm, rng=rng, humanize=humanize, hershey_style=hershey_s, preset_name=preset_name
        )

    from matplotlib.textpath import TextPath

    adv = _char_advance(ch, font_mm)
    if ch.isspace():
        return [], adv

    # TextPath 的 size 大致对应 em 高度
    scale_jitter = 1.0 + (rng.uniform(-0.04, 0.04) * humanize if humanize > 0 else 0.0)
    eff_size = font_mm * scale_jitter
    tp = TextPath((0.0, 0.0), ch, size=eff_size, prop=prop)
    raw_polys = tp.to_polygons()
    if not raw_polys:
        return [], adv

    # 计算字符真实边界用于居中微调与旋转
    all_pts = np.vstack(raw_polys)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    gw = float(xmax - xmin)
    cx = (xmin + xmax) * 0.5
    cy = (ymin + ymax) * 0.5

    dy = rng.uniform(-0.22, 0.22) * humanize if humanize > 0 else 0.0
    ang = math.radians(rng.uniform(-2.2, 2.2) * humanize) if humanize > 0 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    rot = np.array([[ca, -sa], [sa, ca]])

    # 居中到字符槽位，避免中文标点偏左
    slot_w = max(adv, gw + font_mm * 0.08)
    x_shift = x + max(0.0, (slot_w - gw) * 0.25) - xmin

    out: List[Polyline] = []
    for poly in raw_polys:
        if len(poly) < 2:
            continue
        pts = np.asarray(poly, dtype=float)
        if not np.allclose(pts[0], pts[-1], atol=1e-4):
            pts = np.vstack([pts, pts[0]])
        if ang != 0.0:
            pts = (pts - np.array([cx, cy])) @ rot.T + np.array([cx, cy])
        pts[:, 0] += x_shift
        pts[:, 1] += y + dy
        out.append(pts)

    actual_adv = slot_w * (1.0 + (rng.uniform(-0.03, 0.04) * humanize if humanize > 0 else 0.0))
    return out, actual_adv


def render_single_line_in_box(
    text: str,
    x0: float,
    x1: float,
    y_base: float,
    max_font_mm: float,
    prop,
    rng: random.Random,
    humanize: float = 0.6,
    align: str = "center",
    single_stroke_style: Optional[str] = None,
    min_font_mm: float = 6.2,
    overflow_dir: str = "both",
    auto_abbrev: bool = True,
) -> List[Polyline]:
    """
    在单行填空框 [x0, x1] 内书写文字（适配 0.5mm 弹簧笔防糊原则）：
    - 字号下限受 min_font_mm (默认 4.8mm) 保护，绝不把字压缩成糊成一团的蚂蚁字；
    - 若横线太短，先尝试常见自然简写（如 计算机科学与技术 -> 计科），仍超宽则按 overflow_dir
      优雅地向横线外侧（如左侧空边）延伸，确保清晰易读且绝不撞右侧印刷文字！
    """
    text = text.strip()
    if not text:
        return []
    box_w = max(x1 - x0 - 0.6, 4.0)
    est_w = sum(_char_advance(c, max_font_mm) for c in text)
    if auto_abbrev and est_w > box_w * 1.15 and text in SMART_FIELD_ABBREVS:
        text = SMART_FIELD_ABBREVS[text]
        est_w = sum(_char_advance(c, max_font_mm) for c in text)

    font_mm = max_font_mm
    if est_w > box_w:
        font_mm = max(min_font_mm, max_font_mm * (box_w / est_w) * 0.96)

    polys: List[Polyline] = []
    cur_x = 0.0
    for ch in text:
        c_polys, adv = _render_char_polys(
            ch, cur_x, y_base, font_mm, prop, rng, humanize * 0.7, single_stroke_style=single_stroke_style
        )
        polys.extend(c_polys)
        cur_x += adv

    if not polys:
        return []
    all_pts = np.vstack(polys)
    px0, px1 = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    actual_w = px1 - px0

    # 若仍宽于下划线：不强行压扁，而是顺着 overflow_dir 自然延伸（不碰相邻印刷字）
    if actual_w > box_w:
        if overflow_dir == "left":
            dx = x1 - 0.5 - px1  # 右缘贴紧横线末端（如「专业」左侧），向左自然舒展
        elif overflow_dir == "right":
            dx = x0 + 0.5 - px0  # 左缘贴紧横线起点（如「姓名」右侧），向右自然舒展
        else:
            dx = x0 + (x1 - x0 - actual_w) * 0.5 - px0
    elif align == "center":
        dx = x0 + (x1 - x0 - actual_w) * 0.5 - px0
    elif align == "right":
        dx = x1 - 0.8 - px1
    else:
        dx = x0 + 0.8 - px0

    for p in polys:
        p[:, 0] += dx
    return polys


def wrap_text_lines(text: str, first_w: float, line_w: float, font_mm: float) -> List[str]:
    """支持中英文混排、显式换行 \\n、自动按可用宽度断行（避免行首孤立标点）"""
    no_line_start = set("，。、；：！？）》】」.,;:!?)")
    paragraphs = text.replace("\\n", "\n").split("\n")
    lines: List[str] = []
    is_first = True

    for para in paragraphs:
        if not para.strip():
            lines.append("")
            is_first = False
            continue
        cur = ""
        cur_w = 0.0
        limit = first_w if is_first else line_w
        for ch in para:
            cw = _char_advance(ch, font_mm)
            if cur and cur_w + cw > limit and ch not in no_line_start:
                lines.append(cur)
                cur = ch
                cur_w = cw
                is_first = False
                limit = line_w
            else:
                cur += ch
                cur_w += cw
        if cur:
            lines.append(cur)
            is_first = False
    return lines


def render_paragraph_lines(
    lines: List[str],
    first_x: float,
    x0: float,
    y_start: float,
    y_min: float,
    line_pitch: float,
    font_mm: float,
    prop,
    rng: random.Random,
    humanize: float,
    single_stroke_style: Optional[str] = None,
    x1_limit: Optional[float] = None,
    typo_budget: Optional[List[int]] = None,
    style_pool: Optional[List[str]] = None,
) -> Tuple[List[Polyline], List[str], float]:
    """
    逐行渲染到矩形框内；当 typo_budget[0] > 0 时，在自然汉字位置随机插入
    「写错半个字/形近字 -> 每次不同风格划掉 -> 紧接着写对」效果，且严格不超出右边界！
    """
    import single_stroke_font as ssf

    # 先挑出本段落适合安插自然笔误的候选位置 (line_idx, char_idx)
    typo_spots: Dict[Tuple[int, int], str] = {}
    if (
        single_stroke_style in ("pen", "free")
        and typo_budget is not None
        and typo_budget[0] > 0
    ):
        hanzi_db = ssf._load_hanzi_db()
        candidates = []
        for li, line in enumerate(lines):
            if y_start - li * line_pitch < y_min:
                break
            # 计算该行剩余空间是否足够再塞一个划掉的错字（绝不撞右边距）
            lx_est = first_x if li == 0 else x0
            est_w = sum(_char_advance(c, font_mm) for c in line)
            if x1_limit is not None and (lx_est + est_w + font_mm * 1.45 > x1_limit):
                continue
            for ci, ch in enumerate(line):
                # 避开行首标点/序号，只选行中自然汉字（优先选有形近字库或较复杂汉字）
                if ci >= 2 and ci < len(line) - 1 and ch in hanzi_db:
                    weight = 3 if ch in ssf.COMMON_CONFUSABLES else 1
                    candidates.extend([(li, ci)] * weight)

        if candidates:
            picked_lines = set()
            rng.shuffle(candidates)
            for li, ci in candidates:
                if typo_budget[0] <= 0:
                    break
                if li in picked_lines:
                    continue  # 同一行最多 1 个笔误，绝不扎堆显得假
                picked_lines.add(li)
                if style_pool is not None and len(style_pool) > 0:
                    st = style_pool.pop(0)
                else:
                    st = rng.choice(ssf.CROSSOUT_STYLES)
                typo_spots[(li, ci)] = st
                typo_budget[0] -= 1

    polys: List[Polyline] = []
    y = y_start
    overflow: List[str] = []
    for idx, line in enumerate(lines):
        if y < y_min:
            overflow = lines[idx:]
            break
        if line.strip():
            # 手写行首轻微自然偏移 + 柔和波浪基线（像真人无横线自然手写）
            lx = (first_x if idx == 0 else x0) + (rng.uniform(-0.45, 0.45) * humanize if humanize > 0 else 0.0)
            slope = rng.uniform(-0.003, 0.003) * humanize if humanize > 0 else 0.0
            phase = rng.uniform(0.0, 2 * math.pi)
            cur_x = lx
            for ci, ch in enumerate(line):
                wave = math.sin(phase + ci * 0.25) * 0.22 * humanize if (single_stroke_style in ("pen", "free") and humanize > 0) else 0.0
                cy = y + (cur_x - lx) * slope + wave
                if (idx, ci) in typo_spots:
                    st_name = typo_spots[(idx, ci)]
                    h_style = ssf.HANDWRITING_PRESETS[single_stroke_style]["hershey"]
                    t_polys, t_adv = ssf.render_crossed_out_typo(
                        ch, cur_x, cy, font_mm, st_name, rng,
                        humanize=humanize, hershey_style=h_style, preset_name=single_stroke_style,
                    )
                    polys.extend(t_polys)
                    cur_x += t_adv
                c_polys, adv = _render_char_polys(
                    ch, cur_x, cy, font_mm, prop, rng, humanize, single_stroke_style=single_stroke_style
                )
                polys.extend(c_polys)
                cur_x += adv
        y -= line_pitch
    return polys, overflow, y


# ==============================================================================
# 4. 整份 福州大学 A3 实验报告排版主入口
# ==============================================================================
def build_fzu_report_polylines(
    data: dict,
    font_key: str = "pen",
    body_font_mm: float = 5.5,
    humanize: float = 0.65,
    seed: int = 42,
    dx: float = 0.0,
    dy: float = 0.0,
    typos_left: int = 0,
    typos_right: int = 0,
) -> Tuple[List[Polyline], List[Polyline], dict]:
    """
    根据 JSON 报告内容生成左页 & 右页的完整矢量路径（单位 mm，A3 420×297 绝对坐标）。
    默认 font_key="pen" 使用【自然行楷笔锋单线手写】（零空心、带扛肩与笔断意连出锋）；
    可选 "free"（潇洒行书连笔）、"neat"（工整单线）。
    typos_left / typos_right 控制左右页随机写错并各不相同划掉的次数（如各 2~3 处）。
    """
    import single_stroke_font as ssf

    single_style: Optional[str] = None
    prop = None
    if font_key in ("pen", "stroke", "single", "xingkai-pen"):
        single_style = "pen"
        font_path = "SingleStroke-Pen(行楷笔锋+手写英文)"
    elif font_key in ("free", "stroke-free", "stroke-cursive", "cursive", "stroke-hand"):
        single_style = "free"
        font_path = "SingleStroke-Free(潇洒行书+强笔锋连笔)"
    elif font_key in ("neat", "stroke-neat", "stroke-futural"):
        single_style = "neat"
        font_path = "SingleStroke-Neat(工整单线)"
    else:
        from matplotlib.font_manager import FontProperties
        font_path = resolve_font_path(font_key)
        prop = FontProperties(fname=font_path)

    rng = random.Random(seed)
    # 打乱全部 6 种划掉风格池，保证整份报告每次划掉都绝不重样！
    style_pool = list(ssf.CROSSOUT_STYLES)
    rng.shuffle(style_pool)
    style_pool.extend(random.Random(seed + 999).sample(ssf.CROSSOUT_STYLES, len(ssf.CROSSOUT_STYLES)))

    left_budget = [max(0, int(typos_left))]
    right_budget = [max(0, int(typos_right))]

    left_polys: List[Polyline] = []
    right_polys: List[Polyline] = []
    warnings: List[str] = []

    # 1) 顶部所有填空下划线字段（自动防糊保护：不压缩成小字，短横线自动简写或向外自然延伸）
    for key, (x0, x1, y_base, max_f, align, ov_dir) in FZU_HEADER_FIELDS.items():
        val = str(data.get(key, "") or "").strip()
        if val:
            left_polys.extend(
                render_single_line_in_box(
                    val, x0, x1, y_base, max_f, prop, rng,
                    humanize=humanize, align=align, single_stroke_style=single_style,
                    min_font_mm=4.6 if key == "student_id" else 4.9,
                    overflow_dir=ov_dir, auto_abbrev=True,
                )
            )

    # 2) （目 的）
    purpose_txt = str(data.get("purpose", "") or "").strip()
    if purpose_txt:
        b = PURPOSE_BOX
        p_font = min(body_font_mm, 4.5)
        lines = wrap_text_lines(purpose_txt, b["x1"] - b["first_x"], b["x1"] - b["x0"], p_font)
        pitch = b["line_pitch"]
        if len(lines) > 3:
            avail_h = b["y_start"] - b["y_min"] + 4.0
            pitch = max(4.6, avail_h / len(lines))
            p_font = min(p_font, pitch * 0.72)
            lines = wrap_text_lines(purpose_txt, b["x1"] - b["first_x"], b["x1"] - b["x0"], p_font)
        p_budget = [1] if left_budget[0] >= 2 else [0]
        before = p_budget[0]
        p_polys, ov, _ = render_paragraph_lines(
            lines, b["first_x"], b["x0"], b["y_start"], b["y_min"], pitch, p_font, prop, rng, humanize,
            single_stroke_style=single_style, x1_limit=b["x1"], typo_budget=p_budget, style_pool=style_pool,
        )
        left_budget[0] -= (before - p_budget[0])
        left_polys.extend(p_polys)
        if ov:
            warnings.append(f"（目的）文字过长，超出部分（{len(ov)}行）被截断，建议精简或减小 --body-size")

    # 3) （仪 器）
    inst_txt = str(data.get("instruments", "") or "").strip()
    if inst_txt:
        b = INSTRUMENTS_BOX
        i_font = min(body_font_mm, 4.5)
        lines = wrap_text_lines(inst_txt, b["x1"] - b["first_x"], b["x1"] - b["x0"], i_font)
        pitch = b["line_pitch"]
        if len(lines) > 3:
            avail_h = b["y_start"] - b["y_min"] + 3.5
            pitch = max(4.6, avail_h / len(lines))
            i_font = min(i_font, pitch * 0.72)
            lines = wrap_text_lines(inst_txt, b["x1"] - b["first_x"], b["x1"] - b["x0"], i_font)
        i_budget = [1] if left_budget[0] >= 2 else [0]
        before = i_budget[0]
        i_polys, ov, _ = render_paragraph_lines(
            lines, b["first_x"], b["x0"], b["y_start"], b["y_min"], pitch, i_font, prop, rng, humanize,
            single_stroke_style=single_style, x1_limit=b["x1"], typo_budget=i_budget, style_pool=style_pool,
        )
        left_budget[0] -= (before - i_budget[0])
        left_polys.extend(i_polys)
        if ov:
            warnings.append(f"（仪器）文字过长，超出部分（{len(ov)}行）被截断，建议精简或减小 --body-size")

    # 4) （原 理）— 超出左页自动无缝续写到右页顶部！
    principle_txt = str(data.get("principle", "") or "").strip()
    overflow_to_right: List[str] = []
    if principle_txt:
        b = PRINCIPLE_BOX
        pitch = max(body_font_mm * 1.62, b["line_pitch"])
        lines = wrap_text_lines(principle_txt, b["x1"] - b["first_x"], b["x1"] - b["x0"], body_font_mm)
        pr_polys, overflow_to_right, _ = render_paragraph_lines(
            lines, b["first_x"], b["x0"], b["y_start"], b["y_min"], pitch, body_font_mm, prop, rng, humanize,
            single_stroke_style=single_style, x1_limit=b["x1"], typo_budget=left_budget, style_pool=style_pool,
        )
        left_polys.extend(pr_polys)

    # 5) 右半页（续写原理溢出 + right_page 正文，自动避开右下角教师签名区）
    rb = RIGHT_PAGE_BOX
    r_pitch = max(body_font_mm * 1.62, rb["line_pitch"])
    right_lines: List[str] = []
    if overflow_to_right:
        right_lines.extend(overflow_to_right)
        right_lines.append("")
    right_txt = str(data.get("right_page", "") or "").strip()
    if right_txt:
        right_lines.extend(wrap_text_lines(right_txt, rb["x1"] - rb["x0"], rb["x1"] - rb["x0"], body_font_mm))

    if right_lines:
        r_polys, r_ov, _ = render_paragraph_lines(
            right_lines, rb["first_x"], rb["x0"], rb["y_start"], rb["y_min"], r_pitch, body_font_mm, prop, rng, humanize,
            single_stroke_style=single_style, x1_limit=rb["x1"], typo_budget=right_budget, style_pool=style_pool,
        )
        right_polys.extend(r_polys)
        if r_ov:
            warnings.append(f"右页正文超出教师签名区上方安全线，溢出 {len(r_ov)} 行，建议减小 --body-size（如 4.0）")

    # 6) 自动叠加实体福大实验纸标定参数 (fzu_paper_calibration.json) + 命令行微调 (--dx / --dy)
    fcal = load_fzu_paper_calibration()
    sx = float(fcal.get("sx", 1.0))
    sy = float(fcal.get("sy", 1.0))
    cdx = float(fcal.get("dx", 0.0)) + dx
    cdy = float(fcal.get("dy", 0.0)) + dy
    if sx != 1.0 or sy != 1.0 or cdx != 0.0 or cdy != 0.0:
        # 左页围绕 A4 左上角 (0, 297) 缩放平移；右页围绕 (210, 297) 缩放平移
        for p in left_polys:
            p[:, 0] = p[:, 0] * sx + cdx
            p[:, 1] = 297.0 - (297.0 - p[:, 1]) * sy + cdy
        for p in right_polys:
            p[:, 0] = 210.0 + (p[:, 0] - 210.0) * sx + cdx
            p[:, 1] = 297.0 - (297.0 - p[:, 1]) * sy + cdy

    meta = {
        "font_path": font_path,
        "left_strokes": len(left_polys),
        "right_strokes": len(right_polys),
        "overflow_lines": len(overflow_to_right),
        "warnings": warnings,
        "paper_cal": fcal,
    }
    return left_polys, right_polys, meta


# ==============================================================================
# 5. 对折模式 (folded: A4 210×297) 智能行缝切分（绝不腰斩文字！）
# ==============================================================================
def split_folded_a4_page(
    page_polys: List[Polyline],
    page_name: str,
    x_offset_on_a3: float,
    preferred_split_y: float = 132.0,
    tile_max: float = 248.0,
    reg_marks: bool = True,
    anchor: str = "a4",
) -> List[dict]:
    """
    将单侧 A4 页 (210×297 mm) 切分为 1 或 2 个完全适配 Vyper 的区域：
    - 实测 Vyper 纵向连续行程 255mm (Y∈[42,297])，因此整页几乎 100% 一次写完无需移纸！
    - anchor="a4"（默认推荐）：直接使用已标定的 A4 坐标系 (左上角=0,297，左下=0,42)，
      不发 G92 覆盖原点，直接落笔即对齐！
    - anchor="landmark"：以左页「_____ 专业」下划线左端 (19.7, 211.7) 为当前点原点。
    - anchor="edge"：以当前区左下角为原点。
    """
    from vyper_plotter import clip_polylines_to_rect, make_reg_cross

    if not page_polys:
        return []

    a4_polys = [np.column_stack([p[:, 0] - x_offset_on_a3, p[:, 1]]) for p in page_polys]
    all_pts = np.vstack(a4_polys)
    ax0, ay0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    ax1, ay1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    total_h = ay1 - ay0

    tx0 = min(15.0, max(0.0, math.floor(ax0)))
    tx1 = min(210.0, max(tx0 + 185.0, math.ceil(ax1) + 1.0))
    label_cn = "左页(正面)" if page_name == "left" else "右页(翻面)"

    if anchor == "a4" or total_h <= tile_max - 4.0:
        ty0 = max(42.0 if anchor == "a4" else 0.0, math.floor(ay0) - 2.0)
        ty1 = min(297.0, math.ceil(ay1) + 2.0)
        if anchor == "a4":
            ox, oy = 0.0, 0.0
            local = a4_polys
            origin_a3 = (x_offset_on_a3, 297.0)
            align_hint = (
                f"【已标定 A4 坐标系直写】将对折后的 {label_cn} 对准刚才标定的 A4 纸位置放平固定"
                f"（左上角对齐笔尖当前 (0, 297)），直接按回车即可整页一次写完！"
            )
        elif page_name == "left" and anchor == "landmark":
            ox, oy = LEFT_LANDMARK_A4
            local = [np.column_stack([p[:, 0] - ox, p[:, 1] - oy]) for p in a4_polys]
            origin_a3 = (ox + x_offset_on_a3, oy)
            align_hint = (
                "【零尺子精准对位】将对折后的 A4 左页(正面)平铺固定（保证「专业」下方留出约 170mm 热床行程），"
                "把笔尖直接轻触印刷的「_____ 专业」下划线【最左端点】即可！"
            )
        else:
            ox, oy = tx0, ty0
            local = [np.column_stack([p[:, 0] - ox, p[:, 1] - oy]) for p in a4_polys]
            origin_a3 = (ox + x_offset_on_a3, oy)
            align_hint = (
                f"将对折后的 A4 {label_cn}摆正平铺，笔尖轻触距纸左边 {ox:.1f}mm、底边 {oy:.1f}mm 处"
            )
        return [{
            "page": page_name,
            "part": "full",
            "title": f"{label_cn} 整页一次完成",
            "a4_rect": (tx0, ty0, tx1, ty1),
            "a3_rect": (tx0 + x_offset_on_a3, ty0, tx1 + x_offset_on_a3, ty1),
            "origin_a3": origin_a3,
            "use_bed_origin": (anchor == "a4"),
            "size": (tx1 - tx0, ty1 - ty0),
            "local_polys": local,
            "marks_local": [],
            "marks_a3": [],
            "align_hint": align_hint,
        }]

    # 寻找不穿字的空白行缝 Y 坐标
    y_lo = max(ay1 - (tile_max - 6.0), ay0 + 20.0)
    y_hi = min(ay0 + (tile_max - 6.0), ay1 - 20.0)
    best_y = preferred_split_y
    if y_lo < y_hi:
        candidates = np.arange(y_lo, y_hi + 0.1, 0.5)
        y_ranges = [(float(p[:, 1].min()), float(p[:, 1].max())) for p in a4_polys]
        best_score = (10**9, 10**9)
        for yc in candidates:
            hits = sum(1 for a, b in y_ranges if a - 0.3 <= yc <= b + 0.3)
            score = (hits, abs(float(yc) - preferred_split_y))
            if score < best_score:
                best_score = score
                best_y = float(yc)

    y_bot0 = max(0.0, math.floor(ay0) - 2.0)
    y_top1 = min(297.0, math.ceil(ay1) + 2.0)

    # 左页 landmark 模式优先先写上半区（对准「_____ 专业」下划线左端），再画下半区接续！
    if page_name == "left" and anchor == "landmark":
        zones = [
            ("top", f"{label_cn} 上半区(含表头)", best_y, y_top1),
            ("bot", f"{label_cn} 下半区(原理续写)", y_bot0, best_y),
        ]
    else:
        zones = [
            ("bot", f"{label_cn} 下半区", y_bot0, best_y),
            ("top", f"{label_cn} 上半区", best_y, y_top1),
        ]

    out_tiles: List[dict] = []
    for z_idx, (part, title, ty0, ty1) in enumerate(zones):
        clipped = clip_polylines_to_rect(a4_polys, tx0, ty0, tx1, ty1)
        if not clipped:
            continue
        marks_local: List[Polyline] = []
        marks_a3: List[Tuple[float, float]] = []

        if page_name == "left" and anchor == "landmark":
            if part == "top":
                ox, oy = LEFT_LANDMARK_A4
                if reg_marks:
                    # 在上半区左下角 (tx0, best_y) 画微小 '+' 作为下半区原点
                    marks_local.extend(make_reg_cross(tx0 - ox, best_y - oy, half=1.5))
                    marks_a3.append((tx0 + x_offset_on_a3, best_y))
                align_hint = (
                    "【零尺子精准对位】将对折后的 A4 左页(正面)平铺固定，"
                    "把笔尖直接轻触印刷的「_____ 专业」下划线【最左端点】即可！"
                )
            else:
                ox, oy = tx0, best_y
                align_hint = (
                    f"沿 Y 轴滑动纸张约 {best_y - y_bot0:.1f}mm，将笔尖精准对准【左页上半区】左下角画出的 '+' 中心 "
                    f"(距纸左边 {tx0:.1f}mm、底边 {best_y:.1f}mm)"
                )
        else:
            ox, oy = tx0, ty0
            if part == "bot" and reg_marks:
                marks_local.extend(make_reg_cross(0.0, ty1 - ty0, half=1.5))
                marks_a3.append((tx0 + x_offset_on_a3, ty1))
            if part == "bot":
                align_hint = f"将对折后的 A4 {label_cn}摆正平铺，笔尖轻触距纸左边 {tx0:.1f}mm、底边 {ty0:.1f}mm 处"
            else:
                align_hint = (
                    f"沿 Y 轴滑动纸张约 {best_y - y_bot0:.1f}mm，将笔尖精准对准【{label_cn}下半区】左上角画出的 '+' 中心 "
                    f"(距纸左边 {tx0:.1f}mm、底边 {ty0:.1f}mm)"
                )

        local = [np.column_stack([p[:, 0] - ox, p[:, 1] - oy]) for p in clipped]
        out_tiles.append({
            "page": page_name,
            "part": part,
            "title": title,
            "a4_rect": (tx0, ty0, tx1, ty1),
            "a3_rect": (tx0 + x_offset_on_a3, ty0, tx1 + x_offset_on_a3, ty1),
            "origin_a3": (ox + x_offset_on_a3, oy),
            "size": (tx1 - tx0, ty1 - ty0),
            "local_polys": local,
            "marks_local": marks_local,
            "marks_a3": marks_a3,
            "align_hint": align_hint,
        })
    return out_tiles


# ==============================================================================
# 6. 真实模板叠底预览图生成器（蓝笔墨水直接叠加到福州大学模板 PNG 上！）
# ==============================================================================
def save_fzu_overlay_preview(
    left_polys: List[Polyline],
    right_polys: List[Polyline],
    tiles_a3_rects: List[Tuple[str, Tuple[float, float, float, float], List[Tuple[float, float]]]],
    out_png: str,
    template_png: Optional[Path] = None,
    mode_label: str = "FOLDED A4×2",
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    tpl_path = template_png or TEMPLATE_PNG_DEFAULT
    fig, ax = plt.subplots(figsize=(12.6, 9.0), dpi=180)

    if tpl_path.exists():
        src = Image.open(tpl_path).convert("RGBA")
        bg = Image.new("RGBA", src.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, src).convert("RGB")
        fcal = load_fzu_paper_calibration()
        if fcal.get("calibrated"):
            # 将左/右半页模板底图分别按实测 sx, sy, dx, dy 贴合到真实纸张坐标，保证预览图所见即所得！
            sx, sy = float(fcal["sx"]), float(fcal["sy"])
            cdx, cdy = float(fcal["dx"]), float(fcal["dy"])
            w_px, h_px = comp.size
            left_img = comp.crop((0, 0, w_px // 2, h_px))
            right_img = comp.crop((w_px // 2, 0, w_px, h_px))
            y_top = 297.0 + cdy
            y_bot = 297.0 - 297.0 * sy + cdy
            ax.imshow(left_img, extent=[cdx, 210.0 * sx + cdx, y_bot, y_top], origin="upper", zorder=1)
            ax.imshow(right_img, extent=[210.0 + cdx, 210.0 + 210.0 * sx + cdx, y_bot, y_top], origin="upper", zorder=1)
        else:
            ax.imshow(comp, extent=[0, A3_W, 0, A3_H], origin="upper", zorder=1)
    else:
        ax.add_patch(Rectangle((0, 0), A3_W, A3_H, facecolor="#ffffff", edgecolor="#222", linewidth=1.5, zorder=1))

    # A3 外框 & 中间对折线
    ax.add_patch(Rectangle((0, 0), A3_W, A3_H, facecolor="none", edgecolor="#333333", linewidth=1.6, zorder=2))
    ax.plot([210, 210], [0, A3_H], color="#90a4ae", linestyle="--", linewidth=1.1, zorder=2)
    ax.text(210, A3_H + 2.5, "Center Fold Line (X=210mm)", ha="center", va="bottom", fontsize=8, color="#607d8b")

    # 分区示意框与原点标记（标签放到框外上方，绝不遮挡正文预览！）
    box_colors = ["#00897b", "#fb8c00", "#8e24aa", "#3949ab"]
    for i, item in enumerate(tiles_a3_rects):
        label, (rx0, ry0, rx1, ry1), marks = item[0], item[1], item[2]
        orig = item[3] if len(item) > 3 else (rx0, ry0)
        c = box_colors[i % len(box_colors)]
        ax.add_patch(
            Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, facecolor="none", edgecolor=c, linestyle="-.", linewidth=0.95, alpha=0.85, zorder=3)
        )
        ax.scatter([orig[0]], [orig[1]], color="#2e7d32", s=48, zorder=9)
        ax.text(
            rx0 + 1.5, ry1 + 1.5,
            f"#{i+1} {label} ({rx1-rx0:.0f}x{ry1-ry0:.0f}mm)",
            fontsize=7.3, color=c, va="bottom", ha="left", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=c, alpha=0.88, linewidth=0.6),
            zorder=10,
        )
        for mx, my in marks:
            ax.plot([mx - 3.5, mx + 3.5], [my, my], color="#d32f2f", linewidth=1.2, zorder=9)
            ax.plot([mx, mx], [my - 3.5, my + 3.5], color="#d32f2f", linewidth=1.2, zorder=9)

    # 蓝黑中性笔墨水色叠底笔迹
    for p in left_polys:
        ax.plot(p[:, 0], p[:, 1], color="#0d47a1", linewidth=0.85, alpha=0.92, zorder=5)
    for p in right_polys:
        ax.plot(p[:, 0], p[:, 1], color="#0d47a1", linewidth=0.85, alpha=0.92, zorder=5)

    ax.set_xlim(-8, A3_W + 8)
    ax.set_ylim(-8, A3_H + 10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm) — A3 Landscape Width 420 mm (Left Page 0..210 | Right Page 210..420)")
    ax.set_ylabel("Y (mm) — Height 297 mm")
    ax.set_title(
        f"FZU Lab Report A3 Overlay Preview [{mode_label}] | "
        f"Left {len(left_polys)} + Right {len(right_polys)} strokes | Green=Origin, Red+=Align Cross",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[福州大学模板叠底预览已生成] {out_png}")
