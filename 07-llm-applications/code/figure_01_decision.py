"""Draws images/01-decision.svg for lesson 7.1. Plain Python, no packages and no input files.

python figure_01_decision.py [output.svg]       # default: ../images/01-decision.svg
"""
import sys
from pathlib import Path

OUT = Path(__file__).parent.parent / "images" / "01-decision.svg"
W, H = 780, 400
cols = [
    (20, "#257de0", ["Facts are missing", "or out of date"], ["Paste the right page", "into the prompt by hand"],
     "Now right?", ["RAG", "(paste it all, if it is short)"]),
    (275, "#f47230", ["Facts are fine,", "the form is wrong"], ["Write the rule and", "a few good examples"],
     "Still wrong, or too costly?", ["Fine-tune", "(if it is fixed: keep the prompt)"]),
    (530, "#00b894", ["It needs exact work:", "a sum, a count, a rule"], ["Ask: could ordinary", "code do this?"],
     "Yes?", ["None of these", "(use code or a database)"]),
]
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
     'font-family="Helvetica, Arial, sans-serif" role="img" '
     'aria-label="Three kinds of bad reply, the cheap test for each, and what to build">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
def text(x, y, s, size=14, weight="normal", fill="#191919"):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="middle">{s}</text>')
def arrow(x, y1, y2):
    o.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2-7}" stroke="#666666" stroke-width="1.5"/>'
             f'<path d="M{x-5} {y2-8} L{x+5} {y2-8} L{x} {y2} Z" fill="#666666"/>')
o.append('<rect x="215" y="14" width="350" height="40" rx="6" fill="#efefef"/>')
text(390, 39, "Read 20 bad replies. What is wrong with them?", 15, "bold")
o.append('<path d="M390 54 V72 M135 72 H645" stroke="#666666" stroke-width="1.5" fill="none"/>')
for x, c, why, test, q, build in cols:
    m = x + 115
    arrow(m, 72, 94)
    o.append(f'<rect x="{x}" y="94" width="230" height="58" rx="6" fill="#ffffff" stroke="{c}" stroke-width="2"/>')
    text(m, 118, why[0]); text(m, 138, why[1])
    arrow(m, 152, 196)
    text(m + 42, 178, "cheap test", 12, fill="#666666")
    o.append(f'<rect x="{x}" y="196" width="230" height="58" rx="6" fill="#ffffff" stroke="{c}" stroke-width="2"/>')
    text(m, 220, test[0]); text(m, 240, test[1])
    arrow(m, 254, 318)
    o.append(f'<rect x="{m-96}" y="272" width="192" height="22" fill="#ffffff"/>')
    text(m, 288, q, 13, fill="#666666")
    o.append(f'<rect x="{x}" y="318" width="230" height="62" rx="6" fill="{c}" fill-opacity="0.12" stroke="{c}" stroke-width="2"/>')
    text(m, 343, build[0], 16, "bold"); text(m, 365, build[1], 12.5)
o.append("</svg>")
Path(sys.argv[1] if len(sys.argv) > 1 else OUT).write_text("\n".join(o) + "\n")
