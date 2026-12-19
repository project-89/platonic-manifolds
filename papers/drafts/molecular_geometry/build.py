"""Typeset the working manuscript. ReportLab draws all plots as vectors in the PDF."""
from pathlib import Path
from io import BytesIO
import json
import re
import subprocess
import tempfile
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

BASE = Path(__file__).resolve().parent
DATA = json.loads((BASE / "evidence.json").read_bytes())
PAGES = (BASE / "MANUSCRIPT.md").read_text().strip().split("\n---\n")
TITLE = PAGES[0].splitlines()[0][2:]
WIDTH, HEIGHT, MARGIN = 612, 848, 60
W = WIDTH - 2 * MARGIN
INK, DARK, MUTED = "#192B39", "#183950", "#435E6D"
TEAL, RUST, RULE, LIGHT = "#006B63", "#A24322", "#BDD0D3", "#E1F1EE"
STEM = DATA["i5"]["strata"]["stem"]


def fonts():
    mac = Path("/System/Library/Fonts/Supplemental")
    linux = Path("/usr/share/fonts/truetype/dejavu")
    for name, apple, dejavu in [
        ("Book", "Georgia", "DejaVuSerif"), ("Em", "Georgia Italic", "DejaVuSerif-Italic"),
        ("Strong", "Georgia Bold", "DejaVuSerif-Bold"),
        ("Sans", "Arial", "DejaVuSans"), ("Label", "Arial Bold", "DejaVuSans-Bold")
    ]:
        path = mac / (apple + ".ttf") if mac.exists() else linux / (dejavu + ".ttf")
        fm.registerFont(TTFont(name, str(path)))
    fm.registerFontFamily("Book", normal="Book", italic="Em", bold="Strong", boldItalic="Strong")
    fm.registerFontFamily("Sans", normal="Sans", italic="Sans", bold="Label", boldItalic="Label")


def label(c, x, y, text, size=10, font="Sans", color=INK, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align](x, y, text)


def line(c, x, y, x2, y2, color=RULE, size=.65):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(size)
    c.line(x, y, x2, y2)


def bar(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, fill=1, stroke=0)


def transfer(c):
    # Vertical link marks the one learned transformation shared by all queries.
    for x, title, first, second, color in [
        (0, "01    REFERENCE PAIRS", "Molecular coordinates", "Model states for known names", DARK),
        (193, "02    FIT ONCE", "Orthogonal map", "from the paired rows", RUST),
        (353, "03    TEST", "Projected vector", "in the frozen model", TEAL),
    ]:
        label(c, x, 124, title, 9, "Label", color)
        line(c, x, 116, x+139, 116, color, 1.4)
        label(c, x, 96, first, 10, "Label", color)
        label(c, x, 81, second, 9.6)
    def arrow(x, end, y):
        line(c, x, y, end, y, MUTED, 1)
        for dy in (-3, 3):
            line(c, end-5, y+dy, end, y, MUTED, 1)
    arrow(152, 182, 91)
    arrow(300, 343, 91)
    line(c, 257, 73, 257, 51, RUST, 1)
    for dx in (-3, 3):
        line(c, 257+dx, 56, 257, 51, RUST, 1)
    label(c, 0, 36, "Held-out bond graph", 10.5, "Label", TEAL)
    label(c, 0, 19, "No query name or label", 10)
    arrow(123, 183, 36)
    label(c, 193, 35, "Apply the same map", 10.5, "Label", RUST)
    label(c, 193, 19, "No new fit", 10)
    arrow(304, 343, 36)
    label(c, 353, 35, "Match or intervene", 10.5, "Label", TEAL)
    label(c, 353, 19, "Score against text", 10)
    line(c, 417, 51, 417, 72, TEAL)
    for dx in (-3, 3):
        line(c, 417+dx, 56, 417, 51, TEAL, 1)
    line(c, 0, 6, W, 6)


def classes(c):
    a = DATA["e7c"]
    b = a["controls"]
    rows = [("Wrong-class donor", b["wrong_class"]["mean_b"], MUTED),
            ("Molecular graph", a["mean_a"], TEAL),
            ("Name features only", b["name_only"]["mean_b"], MUTED),
            ("Nearest class center", b["class_centroid"]["mean_b"], RUST)]
    label(c, 0, 130, "SOURCE OF THE PATCH", 9, "Label", MUTED)
    label(c, W, 130, "DONOR CLASS GENERATED", 9, "Label", MUTED, "right")
    for j in range(6):
        x = 142 + j*59
        line(c, x, 22, x, 119)
        label(c, x, 7, f"{10*j}%", 9, "Sans", MUTED, "center")
    for i, (name, ratio, color) in enumerate(rows):
        y = 105 - i*24
        label(c, 0, y-3, name, 10.5, "Label" if i == 1 else "Sans", color)
        bar(c, 142, y-6, ratio*590, 12, color)
        label(c, W, y-3, f"{ratio:.2%}", 10.5, "Label", color, "right")


def triple(c):
    case = DATA["example"]
    for i, (name, cid) in enumerate(zip(case["names"], case["ids"])):
        x = (i+.5)*W/3
        c.drawImage(str(BASE / "figures" / (cid+".png")), x-76, 146, 152, 76)
        label(c, x, 134, name, 11, "Label", INK, "center")
        label(c, x, 121, cid, 8.3, "Sans", MUTED, "center")
    for x, title, matrix in [(0, "A    Named-state cosine", case["state"]),
                             (254, "B    Log probability per token", case["patched"])]:
        line(c, x, 111, x+238, 111, DARK, 1)
        label(c, x, 95, title, 10, "Label", DARK)
        label(c, x, 78, "Source", 9, "Sans", MUTED)
        for i, name in enumerate(case["names"]):
            label(c, x+88+i*59, 78, name, 9, "Label", MUTED, "center")
            y = 58 - i*21
            label(c, x, y, name, 9.7)
            line(c, x, y-6, x+238, y-6)
            row = matrix[i]
            for j, value in enumerate(row):
                winner = value == max(row)
                mid = x+88+j*59
                if winner:
                    bar(c, mid-28, y-5, 56, 19, LIGHT)
                label(c, mid, y, f"{value:.3f}", 10, "Label" if winner else "Sans",
                      TEAL if winner else INK, "center")


def states(c):
    rows = [("state", "live", "Molecular graph", TEAL),
            ("state", "fixed", "Fixed edges", MUTED),
            ("state", "fp", "Fingerprint", MUTED),
            ("state", "live_shuffle", "Shuffled pairs", DARK),
            ("residual", "live", "Molecular graph", RUST),
            ("residual", "live_shuffle", "Shuffled pairs", DARK)]
    label(c, 0, 181, "A    ORIGINAL TARGET", 9.3, "Label", DARK)
    label(c, 0, 79, "B    AFTER SPELLING ADJUSTMENT", 9.3, "Label", DARK)
    def pos(f):
        return 144 + (f-.2)*943
    for i in range(20, 51, 5):
        x = pos(i/100)
        label(c, x, 6, f"{i}%", 9, "Sans", MUTED, "center")
        for a, b in [(90, 173), (18, 71)]:
            line(c, x, a, x, b)
    for a, b in [(90, 173), (18, 71)]:
        c.setDash([2, 2])
        line(c, pos(1/3), a, pos(1/3), b, RUST, .95)
        c.setDash()
    label(c, pos(1/3), 181, "Chance 33.33%", 9, "Label", RUST, "center")
    for (target, key, title, color), y in zip(rows, [161, 141, 121, 101, 57, 34]):
        a = STEM[target][key]
        label(c, 0, y-3, title, 10.6, "Label" if key == "live" else "Sans", color)
        line(c, pos(a["low"]), y, pos(a["high"]), y, color, 1.7)
        c.setFillColor(HexColor(color))
        c.circle(pos(a["mean"]), y, 4, fill=1, stroke=0)
        label(c, W, y-3, f"{a['mean']:.2%}", 10.5, "Label", color, "right")


def choices(c):
    a = STEM["switches"]["live"]
    total = 822
    items = [(total - a["changed"], "Unchanged", "#526B79"),
             (a["improved"], "Became correct", TEAL),
             (a["harmed"], "Became wrong", RUST),
             (a["wrong_to_wrong"], "Wrong to wrong", "#665A87")]
    x = 0
    for i, (n, name, color) in enumerate(items):
        width = n/total*W
        bar(c, x, 72, width-1, 20, color)
        x += width
        col = i*126
        bar(c, col, 48, 9, 9, color)
        label(c, col+15, 48, name, 10, "Label", color)
        label(c, col+15, 23, str(n), 18, "Strong", color)
    line(c, 0, 9, W, 9)


def isomer_steering(c):
    iso = DATA["isomer_steering"]["l14"]
    g = iso["gates"]
    c14 = iso["format_a_cut14_controls"]
    dep = iso["format_a_exploratory_depth"]
    fb = iso["format_b_diagnostics"]
    panel_a = [
        ("S4-A replace (mu-cal, PASS)", g["S4_A"]["live"], TEAL, True),
        ("Static topo add (control)", c14["topo_static_full_add"], MUTED, False),
        ("S3-topo add (PASS)", g["S3_topo"]["live"], TEAL, True),
        ("S3-morgan add (FAIL)", g["S3_morgan"]["live"], DARK, False),
        ("L14 replace (prior-cal)", c14["topo_live_replace_prior"], MUTED, False),
        ("S3-topo label swap", g["S3_topo"]["swap"], RUST, True),
    ]
    panel_b = [
        ("Format A cut21 topo add", dep["cut21"]["topo_live_add"]["primary"], TEAL, True),
        ("Format A ml_14_20 topo add", dep["ml_14_20"]["topo_live_add"]["primary"], TEAL, False),
        ("Format A cut21 label swap", dep["cut21"]["topo_live_add_swap"]["primary"], RUST, True),
        ("Format B cut21 set b4 (tok 0)", fb["cut21_b4"]["live"], DARK, False),
        ("Format B S5 cut21 pooled (FAIL)", g["S5_cut21"]["live"], MUTED, False),
    ]
    label(c, 0, 215, "A    PREREGISTERED CUT14 (FORMAT A)", 9.0, "Label", DARK)
    label(c, 0, 102, "B    EXPLORATORY DEPTH VS. FORMAT B", 9.0, "Label", DARK)
    def pos(f):
        return 192 + f * 242
    for i in range(0, 101, 20):
        x = pos(i / 100)
        label(c, x, 4, f"{i}%", 8.8, "Sans", MUTED, "center")
        for a, b in [(118, 209), (16, 95)]:
            line(c, x, a, x, b)
    for a, b in [(118, 209), (16, 95)]:
        c.setDash([2, 2])
        line(c, pos(0.5), a, pos(0.5), b, RUST, .95)
        c.setDash()
    label(c, pos(0.5), 215, "Chance 50%", 8.9, "Label", RUST, "center")
    for (title, entry, color, bold), y in zip(panel_a, [201, 186, 171, 156, 141, 126]):
        label(c, 0, y - 3, title, 9.6, "Label" if bold else "Sans", color)
        lo, hi = entry["ind_ci"]
        if hi > lo:
            line(c, pos(lo), y, pos(hi), y, color, 1.7)
        c.setFillColor(HexColor(color))
        c.circle(pos(entry["ind"]), y, 3.6, fill=1, stroke=0)
        label(c, W, y - 3, f"{entry['ind']:.2%}", 9.8, "Label", color, "right")
    for (title, entry, color, bold), y in zip(panel_b, [87, 72, 57, 42, 27]):
        label(c, 0, y - 3, title, 9.6, "Label" if bold else "Sans", color)
        lo, hi = entry["ind_ci"]
        if hi > lo:
            line(c, pos(lo), y, pos(hi), y, color, 1.7)
        c.setFillColor(HexColor(color))
        c.circle(pos(entry["ind"]), y, 3.6, fill=1, stroke=0)
        label(c, W, y - 3, f"{entry['ind']:.2%}", 9.8, "Label", color, "right")


def prefix_branch(c):
    l15 = DATA["isomer_steering"]["l15"]
    curve = l15["block1_cut21"]["decay_curve"]
    b3 = l15["block3_cut21"]
    b2_colon = l15["block2"]["cut21_colon_single"]["ind"]

    # Panel A: Prefix-length decay & persistent stream (Block 1, cut21)
    label(c, 0, 202, "A    PREFIX-LENGTH DECAY (BLOCK 1)", 9.0, "Label", DARK)
    c.setFillColor(HexColor(TEAL))
    c.circle(5, 189, 3.0, fill=1, stroke=0)
    label(c, 12, 186, "Pos-matched single", 8.1, "Label", TEAL)
    c.setStrokeColor(HexColor(MUTED))
    c.setLineWidth(1.1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.circle(116, 189, 2.8, fill=1, stroke=1)
    label(c, 123, 186, "Fixed K=0 vec", 8.1, "Sans", MUTED)
    bar(c, 2.5, 173.5, 5.2, 5.2, DARK)
    label(c, 12, 173, "Persistent stream (α=1)", 8.1, "Label", DARK)
    c.setDash([2, 2])
    line(c, 127, 176, 141, 176, RUST, 1.0)
    c.setDash()
    label(c, 145, 173, "Chance 50%", 8.1, "Label", RUST)

    def px(k):
        return 36 + (k / 10.0) * 172

    def py(f):
        return 30 + ((f - 0.40) / 0.55) * 131

    for pct in range(40, 95, 10):
        y = py(pct / 100.0)
        if pct == 50:
            c.setDash([2, 2])
            line(c, 31, y, 216, y, RUST, 0.95)
            c.setDash()
        else:
            line(c, 31, y, 216, y)
        label(c, 27, y - 3, f"{pct}%", 8.1, "Sans", MUTED, "right")
    for pt in curve:
        x = px(pt["k"])
        line(c, x, 30, x, 26, MUTED, 0.65)
        label(c, x, 16, str(pt["k"]), 8.4, "Sans", MUTED, "center")
    label(c, 122, 3, "Shared tokens K before branch", 8.2, "Sans", MUTED, "center")

    def draw_series(key, color, width, dashed=False, marker="circle"):
        pts = [(px(pt["k"]), py(pt[key]["ind"]), py(pt[key]["ind_ci"][0]), py(pt[key]["ind_ci"][1])) for pt in curve]
        if dashed:
            c.setDash([3, 2])
        for (x1, y1, _, _), (x2, y2, _, _) in zip(pts, pts[1:]):
            line(c, x1, y1, x2, y2, color, width)
        if dashed:
            c.setDash()
        for x, y, ylo, yhi in pts:
            line(c, x, ylo, x, yhi, color, 1.0)
            if marker == "square":
                bar(c, x - 2.6, y - 2.6, 5.2, 5.2, color)
            elif marker == "open":
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(1.1)
                c.setFillColor(HexColor("#FFFFFF"))
                c.circle(x, y, 2.9, fill=1, stroke=1)
            else:
                c.setFillColor(HexColor(color))
                c.circle(x, y, 3.4, fill=1, stroke=0)

    draw_series("fixed_k0", MUTED, 1.1, dashed=True, marker="open")
    draw_series("stream_a1", DARK, 1.4, dashed=False, marker="square")
    draw_series("single", TEAL, 1.8, dashed=False, marker="circle")

    y0_st = curve[0]["stream_a1"]["ind"]
    y0_sg = curve[0]["single"]["ind"]
    y1_sg = curve[1]["single"]["ind"]
    y10_st = curve[-1]["stream_a1"]["ind"]
    y10_sg = curve[-1]["single"]["ind"]
    label(c, px(0) + 6, py(0.90) + 3, f"{y0_st:.1%}", 8.0, "Label", DARK)
    label(c, px(0) + 8, py(0.715), f"{y0_sg:.1%}", 8.0, "Label", TEAL)
    label(c, px(1), py(0.43), f"{y1_sg:.1%}", 8.0, "Label", TEAL, "center")
    label(c, px(10) + 5, py(y10_st) + 6, f"{y10_st:.1%}", 8.0, "Label", DARK, "right")
    label(c, px(10) + 5, py(y10_sg) - 12, f"{y10_sg:.1%}", 8.0, "Label", TEAL, "right")

    # Panel B: Locked L9 full-sentence sets (Block 2 colon single -> Block 3 branch single)
    label(c, 244, 202, "B    LOCKED L9 SETS: COLON TO BRANCH", 9.0, "Label", DARK)
    c.setFillColor(HexColor(MUTED))
    c.circle(248, 189, 2.5, fill=1, stroke=0)
    label(c, 254, 186, "Colon", 8.0, "Sans", MUTED)
    c.setFillColor(HexColor(TEAL))
    c.circle(290, 189, 3.2, fill=1, stroke=0)
    label(c, 297, 186, "Branch PASS (6/8)", 8.0, "Label", TEAL)
    c.setFillColor(HexColor(RUST))
    c.circle(394, 189, 3.2, fill=1, stroke=0)
    label(c, 401, 186, "Miss (2/8)", 8.0, "Label", RUST)

    def rx(f):
        return 314 + ((f - 0.40) / 0.60) * 140

    for pct in (40, 60, 80, 100):
        x = rx(pct / 100.0)
        line(c, x, 30, x, 176)
        label(c, x, 16, f"{pct}%", 8.4, "Sans", MUTED, "center")
    c.setDash([2, 2])
    line(c, rx(0.50), 30, rx(0.50), 176, RUST, 0.95)
    c.setDash()
    label(c, 384, 3, "Individual accuracy (*2–3 retains K=2)", 8.0, "Sans", MUTED, "center")

    set_order = sorted(("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"),
                       key=lambda s: b3["by_set"][s]["b3_live"]["ind"], reverse=True)
    rows = [("Pooled a1..b4", b2_colon, b3["branch_single"]["ind"], b3["branch_single"]["ind_ci"], TEAL, True, 168)]
    line(c, 244, 158, W, 158, DARK, 0.7)
    for sn, y in zip(set_order, [147, 132, 117, 102, 87, 72, 57, 42]):
        item = b3["by_set"][sn]
        star = "*" if item["pair_k_after_stem"]["2-3"] > 0 else ""
        color = TEAL if item["breadth_pass"] else RUST
        rows.append((f"{sn} (K={item['k_shared']}{star})", item["b2_single_ind"],
                     item["b3_live"]["ind"], item["b3_live"]["ind_ci"], color, bool(item["breadth_pass"]), y))

    for title, c_ind, b_ind, b_ci, color, bold, y in rows:
        label(c, 244, y - 3, title, 8.7, "Label" if bold else "Sans", color if bold else INK)
        line(c, rx(c_ind), y, rx(b_ind), y, color, 1.3)
        c.setFillColor(HexColor(MUTED))
        c.circle(rx(c_ind), y, 2.5, fill=1, stroke=0)
        line(c, rx(b_ci[0]), y, rx(b_ci[1]), y, color, 1.7)
        c.setFillColor(HexColor(color))
        c.circle(rx(b_ind), y, 3.5, fill=1, stroke=0)
        label(c, W, y - 3, f"{b_ind:.1%}", 8.8, "Label", color, "right")


def cross_family(c):
    l16 = DATA["isomer_steering"]["l16"]
    o_b1 = l16["olmo2_cut24"]["l16_block1"]
    curve = o_b1["decay_curve"]
    ctrl = o_b1["controls"]
    o_b3 = l16["olmo2_cut24"]["l16_block3"]
    o_b2_colon = l16["olmo2_cut24"]["l16_block2"]["colon_single"]["ind"]
    q_b3 = l16["qwen_cut21_l16"]["block3"]

    # Panel A: OLMo-2-1124-7B Block 1 prefix-length decay & fixed-K=0 survival (L16_FRESH)
    label(c, 0, 202, "A    OLMO-2 BLOCK 1 DECAY (L16_FRESH)", 8.8, "Label", DARK)
    c.setFillColor(HexColor(TEAL))
    c.circle(5, 189, 3.0, fill=1, stroke=0)
    label(c, 12, 186, "Pos-matched single", 8.0, "Label", TEAL)
    c.setStrokeColor(HexColor(DARK))
    c.setLineWidth(1.1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.circle(115, 189, 2.8, fill=1, stroke=1)
    label(c, 122, 186, "Fixed K=0 vec", 8.0, "Label", DARK)
    bar(c, 2.5, 173.5, 5.2, 5.2, RUST)
    label(c, 12, 173, "Stream K=0,10 (α=1)", 8.0, "Label", RUST)
    c.setDash([2, 2])
    line(c, 126, 176, 140, 176, RUST, 1.0)
    c.setDash()
    label(c, 144, 173, "Chance 50%", 8.0, "Label", RUST)

    def px(k):
        return 36 + (k / 10.0) * 172

    def py(f):
        return 30 + ((f - 0.40) / 0.50) * 130

    for pct in range(40, 95, 10):
        y = py(pct / 100.0)
        if pct == 50:
            c.setDash([2, 2])
            line(c, 31, y, 216, y, RUST, 0.95)
            c.setDash()
        else:
            line(c, 31, y, 216, y)
        label(c, 27, y - 3, f"{pct}%", 8.1, "Sans", MUTED, "right")
    for pt in curve:
        x = px(pt["k"])
        line(c, x, 30, x, 26, MUTED, 0.65)
        label(c, x, 16, str(pt["k"]), 8.4, "Sans", MUTED, "center")
    label(c, 122, 3, "Shared tokens K before branch", 8.2, "Sans", MUTED, "center")

    def draw_series(key, color, width, dashed=False, marker="circle"):
        pts = [(px(pt["k"]), py(pt[key]["ind"]), py(pt[key]["ind_ci"][0]), py(pt[key]["ind_ci"][1])) for pt in curve]
        if dashed:
            c.setDash([3, 2])
        for (x1, y1, _, _), (x2, y2, _, _) in zip(pts, pts[1:]):
            line(c, x1, y1, x2, y2, color, width)
        if dashed:
            c.setDash()
        for x, y, ylo, yhi in pts:
            line(c, x, ylo, x, yhi, color, 1.0)
            if marker == "open":
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(1.15)
                c.setFillColor(HexColor("#FFFFFF"))
                c.circle(x, y, 3.0, fill=1, stroke=1)
            else:
                c.setFillColor(HexColor(color))
                c.circle(x, y, 3.4, fill=1, stroke=0)

    draw_series("fixed_k0", DARK, 1.25, dashed=True, marker="open")
    draw_series("single", TEAL, 1.8, dashed=False, marker="circle")

    for k_val, item in ((0, ctrl["k0_stream_a1"]), (10, ctrl["k10_stream_a1"])):
        x, y = px(k_val), py(item["ind"])
        line(c, x, py(item["ind_ci"][0]), x, py(item["ind_ci"][1]), RUST, 1.0)
        bar(c, x - 2.6, y - 2.6, 5.2, 5.2, RUST)

    label(c, px(0) + 6, py(ctrl["k0_stream_a1"]["ind"]) + 2, f"{ctrl['k0_stream_a1']['ind']:.1%}", 8.0, "Label", RUST)
    label(c, px(1) + 7, py(curve[1]["fixed_k0"]["ind"]) + 1, f"{curve[1]['fixed_k0']['ind']:.1%}", 8.0, "Label", DARK)
    label(c, px(1), py(0.435), f"{curve[1]['single']['ind']:.1%}", 8.0, "Label", TEAL, "center")
    label(c, px(10) + 4, py(0.61), f"{curve[-1]['single']['ind']:.1%}", 8.0, "Label", TEAL, "right")
    label(c, px(10) - 7, py(ctrl["k10_stream_a1"]["ind"]) - 3, f"{ctrl['k10_stream_a1']['ind']:.1%}", 8.0, "Label", RUST, "right")

    # Panel B: L16_FRESH full sentences across both model families (OLMo-2 cut24 vs Qwen2.5 cut21)
    label(c, 244, 202, "B    L16_FRESH SETS: OLMO-2 vs QWEN", 8.8, "Label", DARK)
    c.setFillColor(HexColor(TEAL))
    c.circle(248, 189, 3.1, fill=1, stroke=0)
    label(c, 254, 186, "OLMo-2 PASS", 7.8, "Label", TEAL)
    c.setFillColor(HexColor(RUST))
    c.circle(320, 189, 3.1, fill=1, stroke=0)
    label(c, 326, 186, "Invert", 7.8, "Label", RUST)
    c.setStrokeColor(HexColor(DARK))
    c.setLineWidth(1.1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.rect(361, 186.5, 5.0, 5.0, fill=1, stroke=1)
    label(c, 369, 186, "Qwen2.5", 7.8, "Label", DARK)
    c.setFillColor(HexColor(MUTED))
    c.circle(416, 189, 2.2, fill=1, stroke=0)
    label(c, 421, 186, "OLMo colon", 7.8, "Sans", MUTED)

    def rx(f):
        return 314 + ((f - 0.25) / 0.75) * 136

    for pct in (30, 50, 70, 90):
        x = rx(pct / 100.0)
        if pct == 50:
            c.setDash([2, 2])
            line(c, x, 30, x, 176, RUST, 0.95)
            c.setDash()
        else:
            line(c, x, 30, x, 176)
        label(c, x, 16, f"{pct}%", 8.4, "Sans", MUTED, "center")
    label(c, 382, 3, "Individual accuracy (OLMo-2 % at right)", 8.0, "Sans", MUTED, "center")

    set_order = sorted(("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"),
                       key=lambda s: o_b3["by_set"][s]["b3_live"]["ind"], reverse=True)
    rows = [("Pooled a1..b4", o_b2_colon, o_b3["branch_single"]["ind"], o_b3["branch_single"]["ind_ci"],
             q_b3["branch_single"]["ind"], TEAL, True, 168)]
    line(c, 244, 158, W, 158, DARK, 0.7)
    for sn, y in zip(set_order, [147, 132, 117, 102, 87, 72, 57, 42]):
        item = o_b3["by_set"][sn]
        q_ind = q_b3["by_set"][sn]["b3_live"]["ind"]
        star = "*" if sn in ("a2", "b1") else ""
        color = TEAL if item["breadth_pass"] else RUST
        rows.append((f"{sn} (K={item['k_shared']}{star})", item["b2_single_ind"],
                     item["b3_live"]["ind"], item["b3_live"]["ind_ci"], q_ind, color, bool(item["breadth_pass"]), y))

    for title, c_ind, o_ind, o_ci, q_ind, color, bold, y in rows:
        label(c, 244, y - 3, title, 8.7, "Label" if bold else "Sans", color if bold else INK)
        line(c, rx(c_ind), y, rx(o_ind), y, color, 1.25)
        c.setFillColor(HexColor(MUTED))
        c.circle(rx(c_ind), y, 2.3, fill=1, stroke=0)
        line(c, rx(o_ci[0]), y, rx(o_ci[1]), y, color, 1.7)
        c.setFillColor(HexColor(color))
        c.circle(rx(o_ind), y, 3.4, fill=1, stroke=0)
        qx = rx(q_ind)
        c.setStrokeColor(HexColor(DARK))
        c.setLineWidth(1.1)
        c.setFillColor(HexColor("#FFFFFF"))
        c.rect(qx - 2.5, y - 2.5, 5.0, 5.0, fill=1, stroke=1)
        label(c, W, y - 3, f"{o_ind:.1%}", 8.8, "Label", color, "right")


PLOTS = {"transfer": (transfer, 138), "classes": (classes, 143), "triple": (triple, 226),
         "states": (states, 193), "choices": (choices, 99), "isomer_steering": (isomer_steering, 226),
         "prefix_branch": (prefix_branch, 212), "cross_family": (cross_family, 212)}


def export_plots():
    with tempfile.TemporaryDirectory() as tmp:
        for name, (paint, h) in PLOTS.items():
            path = Path(tmp) / (name + ".pdf")
            c = Canvas(str(path), (W+8, h+8), invariant=1)
            c.translate(4, 4)
            paint(c)
            c.save()
            subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "215", str(path),
                            str(BASE / "figures" / name)], check=True)


def markup(s):
    s = escape(s)
    s = re.sub(r"^\*\*((?:PRELIMINARY|PROVEN|MEASURED|HYPOTHESIS).*?)\*\*",
               r'<font name="Label" size="9.2" color="#006B63">\1</font>', s)
    s = re.sub(r'\[([^\]]+)\]\((https://[^)]+)\)', r'<a color="#006B63" href="\2"><u>\1</u></a>', s)
    s = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'\*(.*?)\*', r'<i>\1</i>', s)
    for token, rep in [("ᵀ", "<super>T</super>"), ("ⱼ", "<sub>j</sub>")]:
        s = s.replace(token, rep)
    s = re.sub(r'⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: "<super>−" +
               m[1].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")) + "</super>", s)
    return s


def paragraph(s, width, size, leading, font="Book", color=INK, align=0):
    style = ParagraphStyle("text", fontName=font, fontSize=size, leading=leading,
                           textColor=HexColor(color), alignment=align, splitLongWords=False,
                           allowWidows=False, allowOrphans=False)
    p = Paragraph(markup(s), style)
    _, h = p.wrap(width, HEIGHT)
    return p, h


def table(c, text, y, scale):
    rows = [[s.strip() for s in row.strip("|").split("|")] for row in text.splitlines()]
    align = [2 if t.endswith(":") else 0 for t in rows.pop(1)]
    fractions = {2: [.42, .58], 3: [.47, .26, .27], 4: [.40, .24, .22, .14]}[len(align)]
    if "Molecular anchors" in rows[0]:
        fractions = [.30, .31, .39]
    line(c, MARGIN, y, WIDTH-MARGIN, y, DARK, 1)
    for i, row in enumerate(rows):
        base_sz = (9.1 if not i else 9.4) if len(align) == 4 else (9.7 if not i else 10.3)
        lead = 11.4 if len(align) == 4 else 12.6
        parts = [paragraph(t, W*f-12, base_sz*scale, lead*scale,
                           "Label" if i == 0 else "Sans", DARK if not i else INK, a)
                 for t, f, a in zip(row, fractions, align)]
        high = max(h for p, h in parts)
        x = MARGIN
        for (p, h), f in zip(parts, fractions):
            p.drawOn(c, x+5, y-(high+h)/2-(3 if len(align) == 4 else 4))
            x += W*f
        y -= high+(6 if len(align) == 4 else 8)
        line(c, MARGIN, y, WIDTH-MARGIN, y, TEAL if i == 0 else RULE)
    return y-7


def layout(c, page, num, scale=1):
    y = HEIGHT-66
    first = num == 1
    last = num == len(PAGES)
    if not first:
        label(c, MARGIN, HEIGHT-38, TITLE, 9.6, "Em", MUTED)
    else:
        label(c, MARGIN, HEIGHT-38, "PROJECT 89     /     PLATONIC MANIFOLDS", 9.1, "Label", TEAL)
    label(c, WIDTH-MARGIN, HEIGHT-38, "RESEARCH ARTICLE     /     WORKING DRAFT", 8.4, "Label", MUTED, "right")
    line(c, MARGIN, HEIGHT-47, WIDTH-MARGIN, HEIGHT-47)
    line(c, MARGIN, 44, WIDTH-MARGIN, 44)
    label(c, MARGIN, 28, "Michael Sharpe     ·     Project 89     /     Green Loom Association", 8.7, "Sans", MUTED)
    label(c, WIDTH-MARGIN, 28, f"{num:02d}    /    {len(PAGES):02d}", 9, "Label", DARK, "right")
    for k, s in enumerate(page.strip().split("\n\n")):
        gap, before = 9.4, 0
        size, leading, font, color = 11.15, 15.95, "Book", INK
        if s.startswith("!["):
            name = re.search(r"figures/(.*)\.png", s)[1]
            paint, h = PLOTS[name]
            y -= h+2
            c.saveState()
            c.translate(MARGIN, y)
            paint(c)
            c.restoreState()
            y -= 4
            continue
        if s.startswith("|"):
            y = table(c, s, y-2, scale)
            continue
        if s.startswith("# "):
            s = s[2:]
            size, leading, font, color, gap = 30, 36, "Strong", DARK, 6
        elif first and k == 1:
            s = s.strip("*")
            size, leading, font, color, gap = 13.0, 17, "Em", TEAL, 16
        elif first and k in (2, 3):
            size, leading, font, color, gap = 10.6, 14, ("Label" if k == 2 else "Sans"), MUTED, (2 if k == 2 else 12)
        elif s.startswith("## "):
            s = s[3:]
            size, leading, font, color, gap = 19.5, 24, "Strong", DARK, 15
            if first:
                size, leading, before, gap = 16, 20, 7, 8
                if s == "Abstract":
                    line(c, MARGIN, y, WIDTH-MARGIN, y, TEAL, 1)
                    size, leading, font, color, before = 11.6, 15, "Label", TEAL, 12
                    s = s.upper()
        elif s.startswith("### "):
            s = s[4:]
            size, leading, font, color, before, gap = 13.6, 17, "Strong", TEAL, 5, 7
        elif s.startswith(("*Figure", "*Table")):
            s = s.strip("*")
            size, leading, font, color, gap = 9.55, 12.4, "Sans", MUTED, 12
            s = re.sub(r"^((?:Figure|Table) \d+\.)", r"**\1**", s)
        elif last and s.startswith("["):
            size, leading, gap = 10.65, 14.15, 9.2
        elif first and s.startswith("**Evidence"):
            size, leading, font, color = 9.8, 13.2, "Sans", MUTED
            line(c, MARGIN, y, WIDTH-MARGIN, y)
            before = 9
        y -= before*scale
        p, h = paragraph(s, W, size*scale, leading*scale, font, color)
        p.drawOn(c, MARGIN, y-h)
        y -= h + gap*scale
    return y


def main():
    fonts()
    export_plots()
    c = Canvas(str(BASE / "main.pdf"), (WIDTH, HEIGHT), invariant=1, pageCompression=1)
    c.setTitle(TITLE)
    c.setAuthor("Michael Sharpe")
    c.setSubject("A 2D molecular query, a named-reference map and a frozen recipient")
    c.setCreator("Project 89")
    for num, page in enumerate(PAGES, 1):
        heading = page.strip().splitlines()[0].lstrip("# ")
        c.bookmarkPage(str(num))
        c.addOutlineEntry(heading, str(num))
        for factor in range(101, 89, -1):
            scale = factor/100
            probe = Canvas(BytesIO(), (WIDTH, HEIGHT))
            if layout(probe, page, num, scale) >= 55:
                break
        bottom = layout(c, page, num, scale)
        print(f"{num:2d}  {scale:4.2f}  bottom {bottom:3.0f}  {heading}")
        if bottom < 50:
            raise ValueError("Text encroaches on footer")
        c.showPage()
    c.save()


if __name__ == "__main__":
    main()
