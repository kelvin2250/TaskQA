"""Generate clean, compact overview 16:9 PowerPoint slide for TaskQA 2B Top 1."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT_PATH = Path(r"d:\TaskQA\docs\slides\TaskQA_2B_Pipeline_Top1.pptx")

# Palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_MINT_BG = RGBColor(0xF0, 0xFA, 0xF8)
C_MINT_SOFT = RGBColor(0xF5, 0xFB, 0xF9)
C_MINT_BORDER = RGBColor(0x99, 0xDD, 0xD3)
C_MINT_BORDER2 = RGBColor(0xBC, 0xE5, 0xDF)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_BRIGHT = RGBColor(0x14, 0xB8, 0xA6)
C_BLUE = RGBColor(0x03, 0x69, 0xA1)
C_BLUE_BRIGHT = RGBColor(0x02, 0x84, 0xC7)
C_BLUE_BG = RGBColor(0xEA, 0xF4, 0xFD)
C_BLUE_BORDER = RGBColor(0xB9, 0xDE, 0xF9)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_BODY = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_GRAY = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xDC, 0xE7, 0xEB)
C_CHIP_BG = RGBColor(0xF4, 0xF8, 0xFA)
C_CHIP_BD = RGBColor(0xD5, 0xE2, 0xE8)

FONT = "Segoe UI"


def add_round_rect(slide, x, y, w, h, fill, border=None, border_pt=1.1, radius=0.08):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_rect(slide, x, y, w, h, fill):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(slide, x, y, w, h, text="", size=12, bold=False, color=C_INK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    if text:
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb, tf


def add_rich_runs(p, segments, size=11.0, default_color=C_BODY):
    for seg in segments:
        txt, is_b = seg[0], seg[1]
        col = seg[2] if len(seg) > 2 and seg[2] is not None else default_color
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = is_b
        r.font.color.rgb = col


def add_pill(slide, x, y, w, h, text, bg, fg, border=None, border_pt=0.9, size=9.5, bold=True, radius=0.22):
    shp = add_round_rect(slide, x, y, w, h, bg, border=border, border_pt=border_pt, radius=radius)
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.0)
    tf.margin_bottom = Inches(0.0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = fg
    return shp


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.3333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE

    # Top accent bar
    add_rect(slide, 0, 0, 8.0, 0.055, C_TEAL)
    add_rect(slide, 8.0, 0, 5.3333, 0.055, C_BLUE_BRIGHT)

    # HEADER LEFT
    add_textbox(slide, 0.54, 0.40, 7.2, 0.28, "BLP-2027 TASK 2B  ·  MULTILINGUAL CULTURAL QA", size=10.5, bold=True, color=C_TEAL)
    add_textbox(slide, 0.54, 0.68, 7.2, 0.62, "Pipeline TaskQA — Top 1", size=30, bold=True, color=C_INK)

    # HEADER RIGHT — HERO CARD
    add_round_rect(slide, 8.55, 0.36, 4.24, 1.00, C_MINT_BG, border=C_MINT_BORDER, border_pt=1.3, radius=0.12)
    add_pill(slide, 8.78, 0.50, 1.24, 0.31, "TOP 1 EVALAI", C_TEAL, C_WHITE, size=9.8, radius=0.45)
    add_textbox(slide, 10.12, 0.42, 2.48, 0.48, "0,581211", size=26, bold=True, color=C_TEAL, align=PP_ALIGN.RIGHT)
    _, tf_hs = add_textbox(slide, 8.78, 0.96, 3.82, 0.28, align=PP_ALIGN.RIGHT)
    add_rich_runs(tf_hs.paragraphs[0], [
        ("Macro BERTScore F1 (Dev-test, 14/12/2026) · ", False, C_BODY),
        ("+1,78", True, C_TEAL),
        (" vs Top 1 cũ", False, C_BODY),
    ], size=9.6, default_color=C_BODY)

    # Header divider
    add_rect(slide, 0.54, 1.54, 12.25, 0.015, C_BORDER)

    # BACKBONE BANNER (Pillar 5: LLM chuyên ngôn ngữ Ấn Độ)
    by = 1.76
    bh = 0.86
    add_round_rect(slide, 0.54, by, 12.25, bh, C_MINT_SOFT, border=C_MINT_BORDER2, border_pt=1.2, radius=0.10)
    add_rect(slide, 0.54, by + 0.05, 0.06, bh - 0.10, C_TEAL)
    add_pill(slide, 0.76, by + 0.26, 1.62, 0.34, "CHỌN BACKBONE LLM", C_TEAL, C_WHITE, size=8.8, radius=0.18)
    add_textbox(slide, 2.52, by + 0.14, 5.55, 0.28, "Hướng đến LLM chuyên ngôn ngữ Ấn Độ", size=12.5, bold=True, color=C_INK)
    _, tf_bb = add_textbox(slide, 2.52, by + 0.44, 5.05, 0.28)
    add_rich_runs(tf_bb.paragraphs[0], [
        ("So sánh nhiều họ LLM → chọn ", False, C_MUTED),
        ("Krutrim-2-12B", True, C_INK),
        (" tối ưu tiếng Ấn Độ", False, C_MUTED),
    ], size=10.2, default_color=C_MUTED)

    # Backbone comparison chips on right
    bb_items = [
        ("Qwen3", False, 0.74),
        ("Gemma-4", False, 0.88),
        ("Ministral-3", False, 0.96),
        ("Sarvam", False, 0.78),
        ("✓ Krutrim-2-12B", True, 1.38),
    ]
    bx = 7.72
    for label, sel, bw in bb_items:
        add_pill(
            slide, bx, by + 0.27, bw, 0.32, label,
            C_MINT_BG if sel else C_WHITE,
            C_TEAL if sel else C_GRAY,
            border=C_TEAL if sel else C_CHIP_BD,
            border_pt=1.3 if sel else 0.9,
            size=9.2, bold=sel, radius=0.18,
        )
        bx += bw + 0.07

    # 4-STEP PIPELINE CARDS
    cy = 2.86
    ch = 3.56
    cw = 2.83
    gap = 0.31
    xs = [0.54 + i * (cw + gap) for i in range(4)]

    # Chevrons
    for i, col in enumerate([C_TEAL, C_BLUE_BRIGHT, C_TEAL]):
        ax = xs[i] + cw + 0.085
        shp = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(ax), Inches(cy + ch / 2 - 0.13), Inches(0.14), Inches(0.26))
        shp.fill.solid()
        shp.fill.fore_color.rgb = col
        shp.line.fill.background()

    steps = [
        ("BƯỚC 01", "Training trên QA", "rsLoRA / LoRI", False, [
            [("Tinh chỉnh ", False), ("LoRA", True, C_INK), (" trên tập QA train đã làm sạch và cân bằng 4 ngôn ngữ.", False)],
        ]),
        ("BƯỚC 02", "RAG trên QA Train", "BM25 + BGE-M3 + RRF", True, [
            [("Truy xuất ", False), ("QA mẫu", True, C_INK), (" từ tập train, ưu tiên đúng ", False), ("ngôn ngữ & vùng", True, C_INK), (".", False)],
            [("Kết hợp từ khóa (", False), ("BM25", True, C_INK), (") và ngữ nghĩa (", False), ("BGE-M3", True, C_INK), (") qua ", False), ("RRF", True, C_INK), (".", False)],
        ]),
        ("BƯỚC 03", "RAG Wikipedia", "External Data + Reranker", True, [
            [("Bổ sung đoạn ", False), ("Wikipedia", True, C_INK), (" cùng ngôn ngữ khi thiếu mẫu train sát.", False)],
            [("Chấm lại bằng ", False), ("BGE-Reranker", True, C_INK), (", chỉ giữ tối đa ", False), ("1 đoạn", True, C_INK), (" đạt ngưỡng.", False)],
        ]),
        ("BƯỚC 04", "Giải mã MBR", "CULTURA-MBR v2", False, [
            [("Sinh nhiều bản nháp đa góc nhìn từ cùng một ", False), ("Krutrim-2-12B", True, C_INK), (".", False)],
            [("Chọn ", False), ("1 đáp án", True, C_INK), (" tối ưu ", False), ("Layer-9 BERTScore", True, C_INK), (" và chuẩn hệ chữ.", False)],
        ]),
    ]

    for idx, (s_lbl, s_title, s_pill, is_blue, bullets) in enumerate(steps):
        sx = xs[idx]
        acc = C_BLUE_BRIGHT if is_blue else C_TEAL
        txt_acc = C_BLUE if is_blue else C_TEAL
        p_bg = C_BLUE_BG if is_blue else C_MINT_BG
        p_bd = C_BLUE_BORDER if is_blue else C_MINT_BORDER

        add_round_rect(slide, sx, cy, cw, ch, C_WHITE, border=C_BORDER, border_pt=1.2, radius=0.05)
        add_rect(slide, sx + 0.22, cy + 0.22, 0.36, 0.045, acc)
        add_textbox(slide, sx + 0.22, cy + 0.38, cw - 0.44, 0.22, s_lbl, size=9.2, bold=True, color=txt_acc)
        add_textbox(slide, sx + 0.22, cy + 0.62, cw - 0.44, 0.36, s_title, size=15.5, bold=True, color=C_INK)
        add_pill(slide, sx + 0.22, cy + 1.04, 1.88, 0.28, s_pill, p_bg, txt_acc, border=p_bd, size=9.2, radius=0.18)

        by_cur = cy + 1.54
        for b_segs in bullets:
            dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(sx + 0.23), Inches(by_cur + 0.09), Inches(0.07), Inches(0.07))
            dot.fill.solid()
            dot.fill.fore_color.rgb = C_BLUE_BRIGHT if is_blue else C_TEAL_BRIGHT
            dot.line.fill.background()

            _, tf_b = add_textbox(slide, sx + 0.36, by_cur, cw - 0.56, 0.84)
            add_rich_runs(tf_b.paragraphs[0], b_segs, size=11.0, default_color=C_BODY)
            by_cur += 0.94

    # FOOTER
    add_rect(slide, 0.54, 6.66, 12.25, 0.015, C_BORDER)
    add_pill(slide, 0.54, 6.82, 1.18, 0.32, "SINGLE MODEL", C_INK, C_WHITE, size=8.8, radius=0.18)
    _, tf_f = add_textbox(slide, 1.84, 6.85, 6.20, 0.28)
    add_rich_runs(tf_f.paragraphs[0], [
        ("Một Krutrim-2-12B", True, C_INK),
        (" duy nhất cho Bangla, English, Assamese và Hindi", False, C_BODY),
    ], size=11.0, default_color=C_BODY)

    chips = [
        ("as 58,24", False, 0.84),
        ("bn 58,40", False, 0.84),
        ("en 63,76", False, 0.84),
        ("hi 52,08", False, 0.80),
        ("Script 100%", True, 1.02),
    ]
    cx = 8.17
    for label, is_t, chw in chips:
        add_pill(
            slide, cx, 6.82, chw, 0.32, label,
            C_MINT_BG if is_t else C_CHIP_BG,
            C_TEAL if is_t else C_INK,
            border=C_MINT_BORDER if is_t else C_CHIP_BD,
            size=9.6, bold=True, radius=0.18,
        )
        cx += chw + 0.07

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Saved compact PowerPoint: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
