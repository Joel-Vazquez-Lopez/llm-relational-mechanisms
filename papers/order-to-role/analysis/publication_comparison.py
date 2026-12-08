#!/usr/bin/env python
"""Side-by-side comparisons of the original and publication versions of the Paper II figures.

Renders both versions at the width they occupy in the ACL layout (the original scaled to that width, as
includegraphics does), at 150 dpi of the printed size, and
writes original | publication panels to results/figures/publication/comparison/.

    python papers/order-to-role/analysis/publication_comparison.py
"""
from __future__ import annotations

import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = "papers/order-to-role/results/figures"
PAIRS = [  # (original PDF, publication name, paper slot)
    ("paper/fig2b_role_code_by_layer.pdf", "fig2b_role_code_by_layer", "main: Fig. role code by layer"),
    ("paper/fig7_heldout_forest.pdf", "fig7_heldout_forest", "main: held-out claims"),
    ("paper/fig3b_question_to_answer.pdf", "fig3b_question_to_answer", "main or appendix: layers"),
    ("paper/fig8_head_repair.pdf", "fig8_head_repair", "main: heads"),
    ("fig10_otr17_role_direction.pdf", "fig10_otr17_role_direction", "main: role direction"),
    ("fig13_otr18_compass_Gemma.pdf", "fig13_otr18_compass_Gemma", "main: compass"),
    ("fig13_otr18_compass_all.pdf", "fig13_otr18_compass_all", "appendix: geometry"),
    ("paper/fig1b_failing_question_test0.pdf", "fig1b_failing_question_test0", "appendix: behaviour"),
    ("paper/fig4b_layer_order.pdf", "fig4b_layer_order", "appendix: frozen layers"),
    ("fig16_otr20_attention.pdf", "fig16_otr20_attention", "appendix: attention"),
    ("fig14_fullsentence.pdf", "fig14_fullsentence", "appendix: full sentence"),
    ("fig15_sp_battery.pdf", "fig15_sp_battery", "appendix: question families"),
    ("paper/fig7_heldout_forest.pdf", "fig7_heldout_forest_text_c4", "text-based C4 cell (kept, not preferred)"),
]


def page_width(pdf):
    info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True, check=True).stdout
    line = next(x for x in info.splitlines() if x.startswith("Page size"))
    return float(line.split()[2]) / 72


def render(pdf, width_in=None):
    """Render at 150 dpi of the printed size: if width_in is given, scale the page to that width,
    as LaTeX does with width=\\columnwidth or \\textwidth."""
    dpi = 150 if width_in is None else 150 * width_in / page_width(pdf)
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "x")
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf, base], check=True)
        return Image.open(base + ".png").convert("RGB")


def main():
    out = os.path.join(ROOT, "publication", "comparison")
    os.makedirs(out, exist_ok=True)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for orig, name, _ in PAIRS:
        pub_pdf = os.path.join(ROOT, "publication", f"{name}.pdf")
        width = page_width(pub_pdf)  # the publication version is drawn at its printed width
        a = render(os.path.join(ROOT, orig), width)
        b = render(pub_pdf)
        pad, head = 30, 40
        w = a.width + b.width + 3 * pad
        h = max(a.height, b.height) + head + 2 * pad
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(a, (pad, head + pad))
        canvas.paste(b, (2 * pad + a.width, head + pad))
        d = ImageDraw.Draw(canvas)
        d.text((pad, 10), f"original ({orig})", fill=(90, 90, 90), font=font)
        d.text((2 * pad + a.width, 10), f"publication ({name}.pdf)", fill=(90, 90, 90), font=font)
        d.line([(pad + a.width + pad // 2, head), (pad + a.width + pad // 2, h - pad)], fill=(210, 210, 210), width=2)
        canvas.save(os.path.join(out, f"{name}_compare.png"))
        print("wrote", name)


if __name__ == "__main__":
    main()
