#!/usr/bin/env python3
"""Generate publication-quality vector PDF and PNG figures for the CC-LLM ACL 2026 paper draft.

Uses libcairo + libpangocairo via ctypes (no matplotlib dependency required) and real
empirical metrics extracted from repository logs and JSON reports.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Minimal Cairo + PangoCairo ctypes bindings
# ---------------------------------------------------------------------------
_cairo = ctypes.CDLL("libcairo.so.2")
_pango = ctypes.CDLL("libpango-1.0.so.0")
_pangocairo = ctypes.CDLL("libpangocairo-1.0.so.0")
_gobject = ctypes.CDLL("libgobject-2.0.so.0")

c_void_p = ctypes.c_void_p
c_double = ctypes.c_double
c_int = ctypes.c_int
c_char_p = ctypes.c_char_p

_cairo.cairo_pdf_surface_create.argtypes = [c_char_p, c_double, c_double]
_cairo.cairo_pdf_surface_create.restype = c_void_p
_cairo.cairo_create.argtypes = [c_void_p]
_cairo.cairo_create.restype = c_void_p
_cairo.cairo_destroy.argtypes = [c_void_p]
_cairo.cairo_surface_finish.argtypes = [c_void_p]
_cairo.cairo_surface_destroy.argtypes = [c_void_p]
_cairo.cairo_save.argtypes = [c_void_p]
_cairo.cairo_restore.argtypes = [c_void_p]
_cairo.cairo_set_source_rgba.argtypes = [c_void_p, c_double, c_double, c_double, c_double]
_cairo.cairo_set_line_width.argtypes = [c_void_p, c_double]
_cairo.cairo_set_dash.argtypes = [c_void_p, ctypes.POINTER(c_double), c_int, c_double]
_cairo.cairo_move_to.argtypes = [c_void_p, c_double, c_double]
_cairo.cairo_line_to.argtypes = [c_void_p, c_double, c_double]
_cairo.cairo_rectangle.argtypes = [c_void_p, c_double, c_double, c_double, c_double]
_cairo.cairo_arc.argtypes = [c_void_p, c_double, c_double, c_double, c_double, c_double]
_cairo.cairo_new_path.argtypes = [c_void_p]
_cairo.cairo_close_path.argtypes = [c_void_p]
_cairo.cairo_fill.argtypes = [c_void_p]
_cairo.cairo_fill_preserve.argtypes = [c_void_p]
_cairo.cairo_stroke.argtypes = [c_void_p]
_cairo.cairo_stroke_preserve.argtypes = [c_void_p]
_cairo.cairo_translate.argtypes = [c_void_p, c_double, c_double]
_cairo.cairo_rotate.argtypes = [c_void_p, c_double]

_pangocairo.pango_cairo_create_layout.argtypes = [c_void_p]
_pangocairo.pango_cairo_create_layout.restype = c_void_p
_pangocairo.pango_cairo_show_layout.argtypes = [c_void_p, c_void_p]
_pango.pango_font_description_from_string.argtypes = [c_char_p]
_pango.pango_font_description_from_string.restype = c_void_p
_pango.pango_font_description_free.argtypes = [c_void_p]
_pango.pango_layout_set_font_description.argtypes = [c_void_p, c_void_p]
_pango.pango_layout_set_markup.argtypes = [c_void_p, c_char_p, c_int]
_pango.pango_layout_set_text.argtypes = [c_void_p, c_char_p, c_int]
_pango.pango_layout_set_width.argtypes = [c_void_p, c_int]
_pango.pango_layout_set_alignment.argtypes = [c_void_p, c_int]
_pango.pango_layout_get_pixel_size.argtypes = [c_void_p, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
_gobject.g_object_unref.argtypes = [c_void_p]

PANGO_SCALE = 1024
ALIGN_LEFT, ALIGN_CENTER, ALIGN_RIGHT = 0, 1, 2


def hex_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, alpha)


class Canvas:
    def __init__(self, pdf_path: Path, width: float, height: float):
        self.pdf_path = pdf_path
        self.width = width
        self.height = height
        self.surface = _cairo.cairo_pdf_surface_create(str(pdf_path).encode(), width, height)
        self.cr = _cairo.cairo_create(self.surface)
        self.set_color("#FFFFFF")
        _cairo.cairo_rectangle(self.cr, 0, 0, width, height)
        _cairo.cairo_fill(self.cr)

    def set_color(self, color: str, alpha: float = 1.0):
        r, g, b, a = hex_rgba(color, alpha)
        _cairo.cairo_set_source_rgba(self.cr, r, g, b, a)

    def set_dash(self, dashes=None):
        if not dashes:
            _cairo.cairo_set_dash(self.cr, None, 0, 0.0)
        else:
            arr = (c_double * len(dashes))(*dashes)
            _cairo.cairo_set_dash(self.cr, arr, len(dashes), 0.0)

    def rounded_rect(self, x, y, w, h, r=6.0, fill=None, stroke=None, lw=1.0, dash=None, fill_alpha=1.0):
        r = min(r, w / 2.0, h / 2.0)
        _cairo.cairo_new_path(self.cr)
        _cairo.cairo_arc(self.cr, x + w - r, y + r, r, -math.pi / 2, 0)
        _cairo.cairo_arc(self.cr, x + w - r, y + h - r, r, 0, math.pi / 2)
        _cairo.cairo_arc(self.cr, x + r, y + h - r, r, math.pi / 2, math.pi)
        _cairo.cairo_arc(self.cr, x + r, y + r, r, math.pi, 3 * math.pi / 2)
        _cairo.cairo_close_path(self.cr)
        if fill is not None:
            self.set_color(fill, fill_alpha)
            if stroke is not None:
                _cairo.cairo_fill_preserve(self.cr)
            else:
                _cairo.cairo_fill(self.cr)
        if stroke is not None:
            self.set_color(stroke)
            _cairo.cairo_set_line_width(self.cr, lw)
            self.set_dash(dash)
            _cairo.cairo_stroke(self.cr)
            self.set_dash(None)

    def line(self, x1, y1, x2, y2, color="#333333", lw=1.0, dash=None, alpha=1.0):
        _cairo.cairo_new_path(self.cr)
        _cairo.cairo_move_to(self.cr, x1, y1)
        _cairo.cairo_line_to(self.cr, x2, y2)
        self.set_color(color, alpha)
        _cairo.cairo_set_line_width(self.cr, lw)
        self.set_dash(dash)
        _cairo.cairo_stroke(self.cr)
        self.set_dash(None)

    def polyline(self, pts, color="#333333", lw=1.5, dash=None, alpha=1.0):
        if len(pts) < 2:
            return
        _cairo.cairo_new_path(self.cr)
        _cairo.cairo_move_to(self.cr, pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            _cairo.cairo_line_to(self.cr, x, y)
        self.set_color(color, alpha)
        _cairo.cairo_set_line_width(self.cr, lw)
        self.set_dash(dash)
        _cairo.cairo_stroke(self.cr)
        self.set_dash(None)

    def arrow(self, x1, y1, x2, y2, color="#374151", lw=1.3, head=5.5, dash=None):
        self.line(x1, y1, x2, y2, color=color, lw=lw, dash=dash)
        ang = math.atan2(y2 - y1, x2 - x1)
        a1 = ang + math.pi * 0.82
        a2 = ang - math.pi * 0.82
        _cairo.cairo_new_path(self.cr)
        _cairo.cairo_move_to(self.cr, x2, y2)
        _cairo.cairo_line_to(self.cr, x2 + head * math.cos(a1), y2 + head * math.sin(a1))
        _cairo.cairo_line_to(self.cr, x2 + head * math.cos(a2), y2 + head * math.sin(a2))
        _cairo.cairo_close_path(self.cr)
        self.set_color(color)
        _cairo.cairo_fill(self.cr)

    def circle(self, cx, cy, r, fill=None, stroke=None, lw=1.0):
        _cairo.cairo_new_path(self.cr)
        _cairo.cairo_arc(self.cr, cx, cy, r, 0, 2 * math.pi)
        if fill is not None:
            self.set_color(fill)
            if stroke is not None:
                _cairo.cairo_fill_preserve(self.cr)
            else:
                _cairo.cairo_fill(self.cr)
        if stroke is not None:
            self.set_color(stroke)
            _cairo.cairo_set_line_width(self.cr, lw)
            _cairo.cairo_stroke(self.cr)

    def text(
        self,
        x,
        y,
        txt: str,
        font="DejaVu Sans 8.5",
        color="#111827",
        anchor="nw",
        max_width=None,
        align=ALIGN_LEFT,
        markup=False,
        angle=0.0,
    ):
        layout = _pangocairo.pango_cairo_create_layout(self.cr)
        desc = _pango.pango_font_description_from_string(font.encode())
        _pango.pango_layout_set_font_description(layout, desc)
        if max_width is not None:
            _pango.pango_layout_set_width(layout, int(max_width * PANGO_SCALE))
        _pango.pango_layout_set_alignment(layout, align)
        encoded = txt.encode("utf-8")
        if markup:
            _pango.pango_layout_set_markup(layout, encoded, -1)
        else:
            _pango.pango_layout_set_text(layout, encoded, -1)
        pw, ph = c_int(), c_int()
        _pango.pango_layout_get_pixel_size(layout, ctypes.byref(pw), ctypes.byref(ph))
        w, h = pw.value, ph.value

        dx, dy = 0.0, 0.0
        if "e" in anchor:
            dx = -w
        elif "w" not in anchor:
            dx = -w / 2.0
        if "s" in anchor:
            dy = -h
        elif "n" not in anchor:
            dy = -h / 2.0

        _cairo.cairo_save(self.cr)
        self.set_color(color)
        _cairo.cairo_translate(self.cr, x, y)
        if angle != 0.0:
            _cairo.cairo_rotate(self.cr, angle)
        _cairo.cairo_move_to(self.cr, dx, dy)
        _pangocairo.pango_cairo_show_layout(self.cr, layout)
        _cairo.cairo_restore(self.cr)

        _pango.pango_font_description_free(desc)
        _gobject.g_object_unref(layout)
        return w, h

    def finish(self):
        _cairo.cairo_destroy(self.cr)
        _cairo.cairo_surface_finish(self.surface)
        _cairo.cairo_surface_destroy(self.surface)
        png_prefix = str(self.pdf_path.with_suffix(""))
        subprocess.run(
            ["pdftoppm", "-png", "-r", "200", "-singlefile", str(self.pdf_path), png_prefix],
            check=True,
        )


# ---------------------------------------------------------------------------
# Figure 1: Overall CC-LLM Architecture & 3-Stage CPT Pipeline
# ---------------------------------------------------------------------------
def build_fig1():
    W, H = 820, 410
    c = Canvas(FIG_DIR / "fig1_architecture.pdf", W, H)

    # Panel A: Semantic Vocab & Feature Lexicon (x: 10..250)
    c.rounded_rect(10, 10, 242, 300, r=8, fill="#F8FAFC", stroke="#CBD5E1", lw=1.0)
    c.text(131, 20, "<b>(a) Hanzi Vocab &amp; Feature Lookup</b>", font="DejaVu Sans 8.4", color="#0F172A", anchor="n", markup=True)

    c.rounded_rect(22, 42, 218, 48, r=5, fill="#EFF6FF", stroke="#3B82F6", lw=1.0)
    c.text(131, 49, "<b>Semantic Vocab Restructuring</b>", font="DejaVu Sans 7.6", color="#1E3A8A", anchor="n", markup=True)
    c.text(131, 63, "151,643 → 154,019 tokens (28,134 Hanzi)", font="DejaVu Sans 6.7", color="#1E40AF", anchor="n")
    c.text(131, 75, "Prune 17,255 multi-Hanzi; Mean-init 19,605", font="DejaVu Sans 6.5", color="#334155", anchor="n")

    c.arrow(131, 90, 131, 104, color="#475569")

    c.rounded_rect(22, 106, 218, 36, r=5, fill="#FFFFFF", stroke="#64748B", lw=1.0)
    c.text(131, 113, "Hanzi Tokens: <span foreground='#2563EB'>yin2</span>  +  <span foreground='#DC2626'>hang2 / xing2</span>", font="DejaVu Sans 7.2", color="#111827", anchor="n", markup=True)
    c.text(131, 127, "Token IDs → <i>feature_index.pt</i> (S=17 slots)", font="DejaVu Sans 6.6", color="#475569", anchor="n", markup=True)

    c.arrow(76, 142, 76, 158, color="#2563EB")
    c.arrow(186, 142, 186, 158, color="#059669")

    # Phonetic & Glyph feature boxes
    c.rounded_rect(22, 160, 105, 74, r=5, fill="#FEF2F2", stroke="#EF4444", lw=1.0)
    c.text(74.5, 167, "<b>K=16 Pinyin Slots</b>", font="DejaVu Sans 7.1", color="#991B1B", anchor="n", markup=True)
    c.text(74.5, 181, "xing2 / hang2 / ...", font="DejaVu Sans 6.6", color="#7F1D1D", anchor="n")
    c.text(74.5, 194, "Pinyin + Initial +", font="DejaVu Sans 6.5", color="#334155", anchor="n")
    c.text(74.5, 205, "Final + Tone (d=256)", font="DejaVu Sans 6.5", color="#334155", anchor="n")
    c.text(74.5, 218, "MLP_p → d_model", font="DejaVu Sans 6.6", color="#991B1B", anchor="n")

    c.rounded_rect(135, 160, 105, 74, r=5, fill="#ECFDF5", stroke="#10B981", lw=1.0)
    c.text(187.5, 167, "<b>1 Glyph Slot</b>", font="DejaVu Sans 7.1", color="#065F46", anchor="n", markup=True)
    c.text(187.5, 181, "6 strokes, rad #144", font="DejaVu Sans 6.6", color="#064E3B", anchor="n")
    c.text(187.5, 194, "Strokes + Radical +", font="DejaVu Sans 6.5", color="#334155", anchor="n")
    c.text(187.5, 205, "Structure (d=256)", font="DejaVu Sans 6.5", color="#334155", anchor="n")
    c.text(187.5, 218, "MLP_g → d_model", font="DejaVu Sans 6.6", color="#065F46", anchor="n")

    c.arrow(74.5, 234, 112, 252, color="#475569")
    c.arrow(187.5, 234, 150, 252, color="#475569")

    c.rounded_rect(22, 254, 218, 44, r=5, fill="#FFFBEB", stroke="#D97706", lw=1.0)
    c.text(131, 262, "<b>Static Feature Memory F^(0)</b>", font="DejaVu Sans 7.5", color="#92400E", anchor="n", markup=True)
    c.text(131, 277, "Shape: [B, T, 17, d_model] + binary mask", font="DejaVu Sans 6.6", color="#78350F", anchor="n")

    # Panel B: Causal Feature Context Encoder (x: 264..518)
    c.rounded_rect(264, 10, 254, 300, r=8, fill="#F8FAFC", stroke="#CBD5E1", lw=1.0)
    c.text(391, 20, "<b>(b) Causal Feature Context Encoder</b>", font="DejaVu Sans 8.4", color="#0F172A", anchor="n", markup=True)

    # Shared-4L sub-box
    c.rounded_rect(276, 42, 230, 88, r=5, fill="#FFFFFF", stroke="#94A3B8", lw=1.0, dash=[3, 2])
    c.text(285, 49, "<b>Shared-4L</b> (18.1M ctx params)", font="DejaVu Sans 7.3", color="#334155", anchor="nw", markup=True)
    c.rounded_rect(286, 68, 112, 50, r=4, fill="#EDE9FE", stroke="#7C3AED", lw=1.0)
    c.text(342, 75, "<b>C1 (4L Causal)</b>", font="DejaVu Sans 7.2", color="#5B21B6", anchor="n", markup=True)
    c.text(342, 89, "d_c=512, 8H, RoPE", font="DejaVu Sans 6.5", color="#4C1D95", anchor="n")
    c.text(342, 101, "Slot-equivariant ΔM", font="DejaVu Sans 6.5", color="#4C1D95", anchor="n")
    c.arrow(398, 93, 422, 93, color="#7C3AED")
    c.rounded_rect(424, 75, 72, 36, r=4, fill="#F5F3FF", stroke="#7C3AED", lw=1.0)
    c.text(460, 93, "<b>M</b> → All\nPGCA layers", font="DejaVu Sans 6.7", color="#5B21B6", anchor="c", align=ALIGN_CENTER, markup=True)

    # Hierarchical-12L sub-box
    c.rounded_rect(276, 142, 230, 156, r=5, fill="#F0FDF4", stroke="#16A34A", lw=1.1)
    c.text(285, 149, "<b>Hierarchical-12L (Default)</b> (54.3M ctx)", font="DejaVu Sans 7.2", color="#14532D", anchor="nw", markup=True)

    stages = [
        ("C1 (4L)", "M1", "L9–12", 172, "#DCFCE7", "#15803D"),
        ("C2 (4L)", "M2", "L13–16", 214, "#DCFCE7", "#15803D"),
        ("C3 (4L)", "M3", "L17", 256, "#DCFCE7", "#15803D"),
    ]
    for idx, (cname, mname, lrange, yy, bg, fg) in enumerate(stages):
        c.rounded_rect(286, yy, 88, 30, r=4, fill=bg, stroke=fg, lw=1.0)
        c.text(330, yy + 15, f"<b>{cname}</b>", font="DejaVu Sans 7.2", color=fg, anchor="c", markup=True)
        c.arrow(374, yy + 15, 404, yy + 15, color=fg)
        c.rounded_rect(406, yy + 2, 88, 26, r=4, fill="#FFFFFF", stroke=fg, lw=0.9)
        c.text(450, yy + 15, f"<b>{mname}</b> → {lrange}", font="DejaVu Sans 6.9", color=fg, anchor="c", markup=True)
        if idx < 2:
            c.arrow(330, yy + 30, 330, yy + 42, color=fg)

    # Arrow from Panel A F^(0) into Panel B C1
    c.arrow(240, 276, 285, 190, color="#D97706", lw=1.3)

    # Panel C: Parallel PGCA Decoder Layer & Auxiliary Heads (x: 530..810)
    c.rounded_rect(530, 10, 280, 300, r=8, fill="#F8FAFC", stroke="#CBD5E1", lw=1.0)
    c.text(670, 20, "<b>(c) Parallel PGCA Backbone &amp; Aux Heads</b>", font="DejaVu Sans 8.4", color="#0F172A", anchor="n", markup=True)

    # Top outputs: LM Head & Aux Heads
    c.rounded_rect(544, 42, 104, 21, r=4, fill="#EFF6FF", stroke="#3B82F6", lw=0.9)
    c.text(596, 52.5, "<b>LM Head (CLM)</b>", font="DejaVu Sans 6.7", color="#1E3A8A", anchor="c", markup=True)
    c.rounded_rect(662, 42, 134, 21, r=4, fill="#FEF2F2", stroke="#EF4444", lw=0.9)
    c.text(729, 52.5, "<b>Aux Heads (Phon+Glyph)</b>", font="DejaVu Sans 6.6", color="#991B1B", anchor="c", markup=True)

    # Post-Norm + MLP
    c.rounded_rect(588, 78, 154, 25, r=4, fill="#FFFFFF", stroke="#475569", lw=1.0)
    c.text(665, 90.5, "Post-Norm + SwiGLU MLP", font="DejaVu Sans 7.2", color="#1E293B", anchor="c")
    c.arrow(628, 78, 598, 63, color="#334155")
    c.arrow(702, 78, 725, 63, color="#DC2626")

    # Parallel Sum
    c.circle(665, 128, 11, fill="#FEF3C7", stroke="#D97706", lw=1.1)
    c.text(665, 128, "<b>+</b>", font="DejaVu Sans 9.5", color="#92400E", anchor="c", markup=True)
    c.arrow(665, 117, 665, 103, color="#334155")

    # Self-Attn and PGCA boxes
    c.rounded_rect(542, 154, 106, 48, r=5, fill="#DBEAFE", stroke="#2563EB", lw=1.0)
    c.text(595, 164, "<b>Qwen3 Self-Attn</b>", font="DejaVu Sans 7.2", color="#1E3A8A", anchor="n", markup=True)
    c.text(595, 180, "16Q / 8KV, RoPE", font="DejaVu Sans 6.5", color="#1E40AF", anchor="n")

    c.rounded_rect(678, 154, 116, 48, r=5, fill="#D1FAE5", stroke="#059669", lw=1.1)
    c.text(736, 162, "<b>PGCA Cross-Attn</b>", font="DejaVu Sans 7.2", color="#065F46", anchor="n", markup=True)
    c.text(736, 176, "Q=H_l, KV=M_s(l)", font="DejaVu Sans 6.5", color="#064E3B", anchor="n")
    c.text(736, 188, "W_O=0 init, No Gate", font="DejaVu Sans 6.4", color="#047857", anchor="n")

    c.arrow(595, 154, 655, 133, color="#2563EB")
    c.arrow(736, 154, 675, 133, color="#059669")

    # Arrow from Memory M2 in Panel B to PGCA
    c.arrow(494, 229, 678, 182, color="#16A34A", lw=1.2, dash=[4, 2])

    # Input RMSNorm & Backbone H_l
    c.rounded_rect(608, 224, 114, 24, r=4, fill="#FFFFFF", stroke="#475569", lw=1.0)
    c.text(665, 236, "Input RMSNorm", font="DejaVu Sans 7.2", color="#1E293B", anchor="c")
    c.arrow(636, 224, 595, 202, color="#2563EB")
    c.arrow(694, 224, 736, 202, color="#059669")

    c.rounded_rect(598, 268, 134, 28, r=5, fill="#E2E8F0", stroke="#475569", lw=1.0)
    c.text(665, 282, "<b>Backbone Hidden H_l</b>", font="DejaVu Sans 7.4", color="#0F172A", anchor="c", markup=True)
    c.arrow(665, 268, 665, 248, color="#334155")

    # Residual skip around attention
    c.polyline([(732, 282), (801, 282), (801, 128), (676, 128)], color="#64748B", lw=1.0, dash=[3, 2])

    # Panel D: Bottom Training Pipeline
    c.rounded_rect(10, 322, 800, 78, r=8, fill="#F8FAFC", stroke="#CBD5E1", lw=1.0)
    c.text(22, 330, "<b>(d) Three-Stage Continual Pretraining &amp; Downstream Adaptation</b>", font="DejaVu Sans 8.4", color="#0F172A", anchor="nw", markup=True)

    pipe = [
        (22, 138, "Phase 1: Align", "Backbone only (1B tok)\nPGCA frozen & bypassed", "#E0F2FE", "#0369A1"),
        (180, 144, "Phase 2-A: Adapt", "Branch + Aux (100M tok)\nBackbone frozen, lr=5e-5", "#DCFCE7", "#15803D"),
        (344, 150, "Phase 2-B: Joint CPT", "Full model (9.9B tok)\nlr=1e-5 / branch 3e-5", "#EDE9FE", "#6D28D9"),
        (514, 136, "General-SFT (-INS)", "106k COIG+Tulu3\nall-linear LoRA + merge", "#FEF3C7", "#B45309"),
        (670, 128, "Task LoRA + Gate", "CSC / CGEC / ACT\nDev stop >= 90% check", "#FCE7F3", "#BE185D"),
    ]
    for i, (px, pw, title, desc, bg, fg) in enumerate(pipe):
        c.rounded_rect(px, 349, pw, 42, r=5, fill=bg, stroke=fg, lw=1.0)
        c.text(px + pw / 2, 353, f"<b>{title}</b>", font="DejaVu Sans 7.3", color=fg, anchor="n", markup=True)
        c.text(px + pw / 2, 367, desc, font="DejaVu Sans 6.4", color="#1E293B", anchor="n", align=ALIGN_CENTER)
        if i < len(pipe) - 1:
            nx = pipe[i + 1][0]
            c.arrow(px + pw, 370, nx, 370, color="#475569", lw=1.2)

    c.finish()


# ---------------------------------------------------------------------------
# Figure 2: Continual Pretraining Validation Trajectories (from logging.jsonl)
# ---------------------------------------------------------------------------
def draw_axes(c: Canvas, x0, y0, w, h, x_ticks, y_ticks, xlabel, ylabel, title, title_font="DejaVu Sans 8.4"):
    c.rounded_rect(x0, y0, w, h, r=0, fill="#FFFFFF", stroke="#CBD5E1", lw=0.8)
    for _val, lbl, frac in y_ticks:
        yy = y0 + h - frac * h
        c.line(x0, yy, x0 + w, yy, color="#E2E8F0", lw=0.7)
        c.line(x0 - 3, yy, x0, yy, color="#475569", lw=0.9)
        c.text(x0 - 6, yy, lbl, font="DejaVu Sans 7.2", color="#334155", anchor="e")
    for _val, lbl, frac in x_ticks:
        xx = x0 + frac * w
        c.line(xx, y0, xx, y0 + h, color="#E2E8F0", lw=0.7)
        c.line(xx, y0 + h, xx, y0 + h + 3, color="#475569", lw=0.9)
        c.text(xx, y0 + h + 6, lbl, font="DejaVu Sans 7.0", color="#334155", anchor="n", align=ALIGN_CENTER)
    c.line(x0, y0 + h, x0 + w, y0 + h, color="#334155", lw=1.0)
    c.line(x0, y0, x0, y0 + h, color="#334155", lw=1.0)
    c.text(x0 + w / 2, y0 - 10, f"<b>{title}</b>", font=title_font, color="#0F172A", anchor="s", markup=True)
    if xlabel:
        c.text(x0 + w / 2, y0 + h + 21, xlabel, font="DejaVu Sans 7.6", color="#1E293B", anchor="n")
    if ylabel:
        c.text(x0 - 36, y0 + h / 2, ylabel, font="DejaVu Sans 7.6", color="#1E293B", anchor="c", angle=-math.pi / 2)


def get_step_tokens(log_path: str):
    rows = [json.loads(l) for l in (ROOT / log_path).open() if l.strip()]
    cum = 0.0
    pts = []
    for r in rows:
        if "eval_loss" in r:
            pts.append((cum / 1e9, r))
        elif "loss" in r:
            cum += float(r.get("clm_tokens") or 0.0)
    return pts


def build_fig2():
    W, H = 740, 278
    c = Canvas(FIG_DIR / "fig2_cpt_curves.pdf", W, H)

    r2_j_pts = get_step_tokens("outputs/experiments/rnd2/training/Qwen3-1.7B-Base-PGCA-CPT/joint/v0-20261023-114945/logging.jsonl")
    r1_j_pts = get_step_tokens("outputs/experiments/rnd1/Qwen3-1.7B-Base-PGCA-CPT/joint/v0-20261020-023826/logging.jsonl")
    sh_j_pts = get_step_tokens("outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT/joint/v0-20261123-155511/logging.jsonl")

    # Panel (a)
    x0, y0, pw, ph = 58, 32, 290, 200
    ymin, ymax = 1.84, 1.91
    xmax = 5.1
    y_ticks = [(v, f"{v:.2f}", (v - ymin) / (ymax - ymin)) for v in [1.84, 1.85, 1.86, 1.87, 1.88, 1.89, 1.90, 1.91]]
    x_ticks = [(v, f"{v:.0f}B", v / xmax) for v in [0, 1, 2, 3, 4, 5]]
    draw_axes(c, x0, y0, pw, ph, x_ticks, y_ticks, "Phase 2-B Cumulative CLM Tokens", "Validation CLM Loss", "(a) Joint Continual Pretraining Convergence")

    def plot_series(pts_xy, color, lw=1.7, dash=None, marker=False):
        screen_pts = [(x0 + (tx / xmax) * pw, y0 + ph - ((ty - ymin) / (ymax - ymin)) * ph) for tx, ty in pts_xy]
        c.polyline(screen_pts, color=color, lw=lw, dash=dash)
        if marker:
            for sx, sy in screen_pts:
                c.circle(sx, sy, 2.2, fill=color)

    plot_series([(tx, r["eval_clm_loss"]) for tx, r in r2_j_pts], "#2563EB", lw=2.0, marker=True)
    plot_series([(tx, r["eval_clm_loss"]) for tx, r in r1_j_pts], "#F59E0B", lw=1.6, dash=[4, 2])
    plot_series([(tx, r["eval_clm_loss"]) for tx, r in sh_j_pts], "#10B981", lw=2.0, marker=True)

    last_r2 = r2_j_pts[-1]
    sx_r2 = x0 + (last_r2[0] / xmax) * pw
    sy_r2 = y0 + ph - ((last_r2[1]["eval_clm_loss"] - ymin) / (ymax - ymin)) * ph
    c.text(sx_r2 - 4, sy_r2 - 10, "1.8492 (4.86B)", font="DejaVu Sans 7.0", color="#1D4ED8", anchor="se")

    # Legend in Panel (a)
    c.rounded_rect(x0 + 82, y0 + 8, 200, 50, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.8)
    c.line(x0 + 90, y0 + 19, x0 + 108, y0 + 19, color="#2563EB", lw=2.0)
    c.text(x0 + 112, y0 + 19, "rnd2 (L11–16, Aux On, B=256)", font="DejaVu Sans 6.6", color="#1E293B", anchor="w")
    c.line(x0 + 90, y0 + 33, x0 + 108, y0 + 33, color="#F59E0B", lw=1.6, dash=[4, 2])
    c.text(x0 + 112, y0 + 33, "rnd1 (L11–16, Aux On, B=64)", font="DejaVu Sans 6.6", color="#1E293B", anchor="w")
    c.line(x0 + 90, y0 + 47, x0 + 108, y0 + 47, color="#10B981", lw=2.0)
    c.text(x0 + 112, y0 + 47, "Shared (L9–17, Aux Off, B=256)", font="DejaVu Sans 6.6", color="#1E293B", anchor="w")

    c.rounded_rect(x0 + 82, y0 + 64, 200, 22, r=4, fill="#EFF6FF", stroke="#93C5FD", lw=0.7)
    c.text(x0 + 182, y0 + 75, "Phase 1 (1B): 2.9439 → 2.0526; 2-A: 1.9017", font="DejaVu Sans 6.2", color="#1E40AF", anchor="c")

    # Panel (b): Auxiliary & Token Accuracies
    x1, pw2 = 428, 290
    ymin2, ymax2 = 0.0, 0.65
    xmax2 = 5.1
    y_ticks2 = [(v, f"{int(round(v*100))}%", (v - ymin2) / (ymax2 - ymin2)) for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
    x_ticks2 = [(v, f"{v:.0f}B", v / xmax2) for v in [0, 1, 2, 3, 4, 5]]
    draw_axes(c, x1, y0, pw2, ph, x_ticks2, y_ticks2, "Phase 2 Tokens (0–0.1B: 2-A; >0.1B: 2-B)", "Validation Accuracy", "(b) Token &amp; Auxiliary Accuracies (rnd2)")

    w2a = (0.1 / xmax2) * pw2
    c.rounded_rect(x1, y0, max(w2a, 6.0), ph, r=0, fill="#DCFCE7", stroke=None, fill_alpha=0.55)
    c.line(x1 + w2a, y0, x1 + w2a, y0 + ph, color="#16A34A", lw=0.8, dash=[3, 2])

    r2_a_pts = get_step_tokens("outputs/experiments/rnd2/training/Qwen3-1.7B-Base-PGCA-CPT/adaptation/v0-20261023-101846/logging.jsonl")
    offset_2a = r2_a_pts[-1][0]
    combined = r2_a_pts + [(offset_2a + tx, r) for tx, r in r2_j_pts[1:]]

    metrics = [
        ("eval_token_acc", "Next Token (59.9%)", "#0F172A", 2.0),
        ("eval_structure_accuracy", "Structure (49.7%)", "#2563EB", 1.7),
        ("eval_stroke_count_accuracy", "Stroke Count (28.2%)", "#059669", 1.7),
        ("eval_phon_accuracy", "Phonetic Set (18.4%)", "#DC2626", 1.7),
        ("eval_radical_stroke_accuracy", "Radical-Stroke (13.3%)", "#9333EA", 1.7),
    ]
    for key, _lbl, col, lw in metrics:
        pts = [(x1 + (tx / xmax2) * pw2, y0 + ph - ((r[key] - ymin2) / (ymax2 - ymin2)) * ph) for tx, r in combined if r.get(key) is not None]
        c.polyline(pts, color=col, lw=lw)
        if pts:
            c.circle(pts[0][0], pts[0][1], 2.0, fill=col)
            c.circle(pts[-1][0], pts[-1][1], 2.2, fill=col)

    # Compact 2-column legend in the completely empty band between 31% and 47% (y = y0+56..y0+104)
    ly = y0 + 58
    c.rounded_rect(x1 + 24, ly, 256, 44, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.8, fill_alpha=0.96)
    col_coords = [
        (x1 + 32, ly + 11, metrics[0]),
        (x1 + 32, ly + 23, metrics[1]),
        (x1 + 32, ly + 35, metrics[2]),
        (x1 + 158, ly + 11, metrics[3]),
        (x1 + 158, ly + 23, metrics[4]),
    ]
    for lx, lyy, (_k, lbl, col, _lw) in col_coords:
        c.line(lx, lyy, lx + 12, lyy, color=col, lw=2.0)
        c.text(lx + 16, lyy, lbl, font="DejaVu Sans 6.3", color="#1E293B", anchor="w")

    c.finish()


# ---------------------------------------------------------------------------
# Figure 3: Mechanistic Probes
# ---------------------------------------------------------------------------
def build_fig3():
    W, H = 790, 272
    c = Canvas(FIG_DIR / "fig3_pgca_mechanisms.pdf", W, H)

    probe = json.loads((ROOT / "outputs/experiments/rnd2/p0_pgca_probe/probe_summary.json").read_text())
    unif = json.loads((ROOT / "outputs/experiments/rnd2/p0_uniform_pgca/uniform_summary.json").read_text())
    grad = json.loads((ROOT / "outputs/experiments/rnd2/p0_pgca_probe/gradient_alignment.json").read_text())

    # Panel (a): Causal Interventions (Normal vs Uniform vs Off)
    x0, y0, pw, ph = 52, 32, 200, 198
    ymin, ymax = 1.85, 2.40
    y_ticks = [(v, f"{v:.2f}", (v - ymin) / (ymax - ymin)) for v in [1.85, 1.95, 2.05, 2.15, 2.25, 2.35]]
    draw_axes(c, x0, y0, pw, ph, [], y_ticks, "", "Validation CLM NLL (lower is better)", "(a) Causal PGCA Interventions", title_font="DejaVu Sans 8.1")

    bars = [
        ("Normal\nPGCA", unif["normal_nll"], "#2563EB"),
        ("Uniform\nAttn", unif["uniform_nll"], "#F59E0B"),
        ("PGCA\nOff", unif["off_nll"], "#EF4444"),
    ]
    bw = 38
    gap = 20
    start_x = x0 + 23
    for i, (lbl, val, col) in enumerate(bars):
        bx = start_x + i * (bw + gap)
        bh = ((val - ymin) / (ymax - ymin)) * ph
        by = y0 + ph - bh
        c.rounded_rect(bx, by, bw, bh, r=3, fill=col, stroke="#1E293B", lw=0.6, fill_alpha=0.9)
        c.text(bx + bw / 2, by - 4, f"<b>{val:.4f}</b>", font="DejaVu Sans 7.0", color="#0F172A", anchor="s", markup=True)
        c.text(bx + bw / 2, y0 + ph + 5, lbl, font="DejaVu Sans 7.0", color="#334155", anchor="n", align=ALIGN_CENTER)

    # Annotation box neatly above all bars (y0+5..y0+35 corresponds to NLL 2.31..2.39, well above 2.2386!)
    c.rounded_rect(x0 + 6, y0 + 5, 188, 29, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.7)
    c.text(x0 + 100, y0 + 11, "Uniform − Normal = +0.0780 (313/314)", font="DejaVu Sans 6.1", color="#92400E", anchor="n")
    c.text(x0 + 100, y0 + 22, "Off − Normal = +0.2621 (512 seq: +0.1795)", font="DejaVu Sans 6.1", color="#991B1B", anchor="n")

    # Panel (b): Layer-wise r_l and Polyphone Top-1
    x1, pw2 = 310, 200
    layers = ["11", "12", "13", "14", "15", "16"]
    y_ticks2 = [(v, f"{v:.1f}", v / 0.9) for v in [0.0, 0.2, 0.4, 0.6, 0.8]]
    x_ticks2 = [(i, f"L{l}", (i + 0.5) / 6.0) for i, l in enumerate(layers)]
    draw_axes(c, x1, y0, pw2, ph, x_ticks2, y_ticks2, "PGCA Backbone Layer", "Ratio / Accuracy", "(b) Norm Ratio &amp; Polyphone Top-1", title_font="DejaVu Sans 8.1")

    r_vals = [probe["layers"][l]["pgca_sa_norm_ratio"]["mean"] for l in layers]
    p_vals = [probe["polyphones"]["layers"][l]["polyphone_top1"] for l in layers]
    bw2 = 18
    for i, l in enumerate(layers):
        cx = x1 + ((i + 0.5) / 6.0) * pw2
        bh = (r_vals[i] / 0.9) * ph
        c.rounded_rect(cx - bw2 / 2, y0 + ph - bh, bw2, bh, r=2, fill="#93C5FD", stroke="#2563EB", lw=0.7)
        if i == 0:
            # Place 0.32 inside top of bar so it never collides with 42% red dot above it
            c.text(cx, y0 + ph - bh + 5, f"{r_vals[i]:.2f}", font="DejaVu Sans 6.1", color="#1E3A8A", anchor="n")
        else:
            c.text(cx, y0 + ph - bh - 3, f"{r_vals[i]:.2f}", font="DejaVu Sans 6.2", color="#1E40AF", anchor="s")

    poly_pts = [(x1 + ((i + 0.5) / 6.0) * pw2, y0 + ph - (p_vals[i] / 0.9) * ph) for i in range(len(layers))]
    c.polyline(poly_pts, color="#DC2626", lw=1.9)
    for i, (px, py) in enumerate(poly_pts):
        c.circle(px, py, 2.8, fill="#DC2626", stroke="#FFFFFF", lw=0.7)
        c.text(px, py - 6, f"{int(round(p_vals[i]*100))}%", font="DejaVu Sans 6.4", color="#991B1B", anchor="s")

    c.rounded_rect(x1 + 8, y0 + 6, 136, 29, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.7)
    c.rounded_rect(x1 + 14, y0 + 12, 10, 6.5, r=1, fill="#93C5FD", stroke="#2563EB", lw=0.6)
    c.text(x1 + 28, y0 + 15, "||PGCA|| / ||SelfAttn||", font="DejaVu Sans 6.4", color="#1E293B", anchor="w")
    c.line(x1 + 14, y0 + 27, x1 + 24, y0 + 27, color="#DC2626", lw=1.8)
    c.text(x1 + 28, y0 + 27, "Polyphone Top-1 (n=100)", font="DejaVu Sans 6.4", color="#1E293B", anchor="w")

    # Panel (c): Aux vs. CLM Gradient Cosine
    x2, pw3 = 574, 200
    c.rounded_rect(x2, y0, pw3, ph, r=0, fill="#FFFFFF", stroke="#CBD5E1", lw=0.8)
    c.text(x2 + pw3 / 2, y0 - 10, "<b>(c) Aux vs. CLM Gradient Cosine</b>", font="DejaVu Sans 8.1", color="#0F172A", anchor="s", markup=True)

    groups = [
        ("pgca_q_proj", "PGCA Q"),
        ("feature_embedding", "Feat Emb"),
        ("pgca_v_proj", "PGCA V"),
        ("context_encoder", "Ctx Enc"),
        ("pgca_o_proj", "PGCA O"),
    ]
    cmin, cmax = -0.36, 0.25
    zero_x = x2 + ((0.0 - cmin) / (cmax - cmin)) * pw3
    for v in [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2]:
        xx = x2 + ((v - cmin) / (cmax - cmin)) * pw3
        c.line(xx, y0, xx, y0 + ph, color="#CBD5E1" if v != 0 else "#334155", lw=0.7 if v != 0 else 1.1)
        c.text(xx, y0 + ph + 5, f"{v:+.1f}" if v != 0 else "0", font="DejaVu Sans 6.8", color="#334155", anchor="n")
    c.text(x2 + pw3 / 2, y0 + ph + 21, "Cosine Similarity with CLM Gradient", font="DejaVu Sans 7.5", color="#1E293B", anchor="n")

    row_h = ph / len(groups)
    for idx, (gkey, glabel) in enumerate(groups):
        ry = y0 + idx * row_h + row_h * 0.5
        if idx > 0:
            c.line(x2, y0 + idx * row_h, x2 + pw3, y0 + idx * row_h, color="#F1F5F9", lw=0.7)
        c.text(x2 - 5, ry, glabel, font="DejaVu Sans 7.1", color="#1E293B", anchor="e")

        ph_cos = grad["tasks"]["phonetic"]["groups"][gkey]["cosine_with_clm"]
        gl_cos = grad["tasks"]["glyph"]["groups"][gkey]["cosine_with_clm"]

        for off, val, col in [(-7.5, ph_cos, "#DC2626"), (2.5, gl_cos, "#059669")]:
            vx = x2 + ((val - cmin) / (cmax - cmin)) * pw3
            bx = min(zero_x, vx)
            bw_i = abs(vx - zero_x)
            c.rounded_rect(bx, ry + off, max(bw_i, 1.5), 7.5, r=1.5, fill=col, stroke=None, fill_alpha=0.88)
            lbl_x = vx - 3 if val < 0 else vx + 3
            anc = "e" if val < 0 else "w"
            c.text(lbl_x, ry + off + 3.8, f"{val:+.2f}", font="DejaVu Sans 6.0", color=col, anchor=anc)

    c.rounded_rect(x2 + 122, y0 + 6, 72, 28, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.7)
    c.rounded_rect(x2 + 127, y0 + 11, 8, 6, r=1, fill="#DC2626")
    c.text(x2 + 139, y0 + 14, "Phonetic", font="DejaVu Sans 6.5", color="#1E293B", anchor="w")
    c.rounded_rect(x2 + 127, y0 + 23, 8, 6, r=1, fill="#059669")
    c.text(x2 + 139, y0 + 26, "Glyph", font="DejaVu Sans 6.5", color="#1E293B", anchor="w")

    c.finish()


# ---------------------------------------------------------------------------
# Figure 4: General Benchmarks & CLUE Subtasks (Base-INS vs Shared-INS)
# ---------------------------------------------------------------------------
def build_fig4():
    W, H = 760, 265
    c = Canvas(FIG_DIR / "fig4_benchmarks.pdf", W, H)

    # Panel (a): MMLU, ARC-C, GSM8K, CMMLU (%)
    x0, y0, pw, ph = 48, 32, 240, 188
    ymin, ymax = 35.0, 86.0
    y_ticks = [(v, f"{int(v)}%", (v - ymin) / (ymax - ymin)) for v in [35, 45, 55, 65, 75, 85]]
    benches = [
        ("MMLU\n(5-shot)", 62.997, 63.225, "+0.23"),
        ("ARC-C\n(0-shot)", 44.369, 45.222, "+0.85"),
        ("GSM8K\n(5-shot)", 67.551, 68.234, "+0.68"),
        ("CMMLU\n(5-shot)", 66.526, 62.519, "−4.01"),
    ]
    x_ticks = [(i, b[0], (i + 0.5) / 4.0) for i, b in enumerate(benches)]
    draw_axes(c, x0, y0, pw, ph, x_ticks, y_ticks, "", "Score (%)", "(a) General Benchmarks", title_font="DejaVu Sans 8.2")

    bw = 19
    for i, (_name, bval, sval, delta) in enumerate(benches):
        cx = x0 + ((i + 0.5) / 4.0) * pw
        hb = ((bval - ymin) / (ymax - ymin)) * ph
        hs = ((sval - ymin) / (ymax - ymin)) * ph
        c.rounded_rect(cx - bw - 1.5, y0 + ph - hb, bw, hb, r=2, fill="#94A3B8", stroke="#475569", lw=0.6)
        c.rounded_rect(cx + 1.5, y0 + ph - hs, bw, hs, r=2, fill="#2563EB", stroke="#1D4ED8", lw=0.6)
        top_y = min(y0 + ph - hb, y0 + ph - hs)
        dcol = "#059669" if delta.startswith("+") else "#DC2626"
        c.text(cx, top_y - 12, f"<b>{delta}</b>", font="DejaVu Sans 6.7", color=dcol, anchor="s", markup=True)
        c.text(cx - bw / 2 - 1.5, y0 + ph - hb - 2, f"{bval:.1f}", font="DejaVu Sans 6.0", color="#334155", anchor="s")
        c.text(cx + bw / 2 + 1.5, y0 + ph - hs - 2, f"{sval:.1f}", font="DejaVu Sans 6.0", color="#1E40AF", anchor="s")

    # Legend cleanly in top band (75%..85% is completely clear of bars and labels!)
    c.rounded_rect(x0 + 8, y0 + 5, 224, 24, r=4, fill="#F8FAFC", stroke="#CBD5E1", lw=0.7)
    c.rounded_rect(x0 + 14, y0 + 13.5, 8, 7, r=1, fill="#94A3B8")
    c.text(x0 + 25, y0 + 17, "Base-INS (1641)", font="DejaVu Sans 6.4", color="#1E293B", anchor="w")
    c.rounded_rect(x0 + 116, y0 + 13.5, 8, 7, r=1, fill="#2563EB")
    c.text(x0 + 127, y0 + 17, "Shared-INS (1000)", font="DejaVu Sans 6.4", color="#1E293B", anchor="w")

    # Panel (b): CLUE 9 Subtasks (%)
    x1, pw2 = 342, 404
    clue = [
        ("WSC", 38.49, 59.87, "+21.4"),
        ("CMRC*", 32.01, 40.62, "+8.6"),
        ("TNEWS", 8.02, 12.18, "+4.2"),
        ("CSL", 50.00, 50.00, "0.0"),
        ("C3", 60.95, 57.73, "−3.2"),
        ("CHID", 42.65, 34.54, "−8.1"),
        ("AFQMC", 39.50, 31.00, "−8.5"),
        ("CMNLI", 57.59, 46.89, "−10.7"),
        ("IFLYTEK", 25.78, 13.20, "−12.6"),
    ]
    ymin2, ymax2 = 0.0, 72.0
    y_ticks2 = [(v, f"{int(v)}%", (v - ymin2) / (ymax2 - ymin2)) for v in [0, 15, 30, 45, 60]]
    x_ticks2 = [(i, t[0], (i + 0.5) / len(clue)) for i, t in enumerate(clue)]
    draw_axes(c, x1, y0, pw2, ph, x_ticks2, y_ticks2, "CLUE 0-shot Tasks (*CMRC2018 reports F1; others Accuracy)", "Score (%)", "(b) CLUE Subtask Differentiation (Base-INS vs. Shared-INS)", title_font="DejaVu Sans 8.2")

    bw2 = 14
    for i, (_t, bval, sval, delta) in enumerate(clue):
        cx = x1 + ((i + 0.5) / len(clue)) * pw2
        hb = ((bval - ymin2) / (ymax2 - ymin2)) * ph
        hs = ((sval - ymin2) / (ymax2 - ymin2)) * ph
        c.rounded_rect(cx - bw2 - 1, y0 + ph - hb, bw2, hb, r=1.5, fill="#94A3B8", stroke="#475569", lw=0.5)
        c.rounded_rect(cx + 1, y0 + ph - hs, bw2, hs, r=1.5, fill="#2563EB", stroke="#1D4ED8", lw=0.5)
        top_y = min(y0 + ph - hb, y0 + ph - hs)
        dcol = "#059669" if delta.startswith("+") else ("#64748B" if delta == "0.0" else "#DC2626")
        c.text(cx, top_y - 3, f"<b>{delta}</b>", font="DejaVu Sans 6.4", color=dcol, anchor="s", markup=True)

    c.finish()


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("Generated figures in", FIG_DIR)
