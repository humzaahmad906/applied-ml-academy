"""Draws images/01-three-ways.svg for lesson 7.1 from the committed output of three_ways_lab.py.

pip install matplotlib
python figure_01_three_ways.py [output.svg]     # default: ../images/01-three-ways.svg
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "three_ways_lab.txt"
OUT = HERE.parent / "images" / "01-three-ways.svg"
# (label in the figure, how the row starts in the results file)
ROWS = [("No help", "plain question"), ("Better prompt", "better prompt"), ("Right page", "right page, plain"),
        ("Right page +\nbetter prompt", r"searched page \+ better prompt")]


def read_row(text, start):
    """The counts for right, made up and fits."""
    m = re.search(rf"^{start} +(\d+) +-?\d+% to \d+% +(\d+) +(\d+) +(\d+) ", text, re.M)
    return [int(m[i]) for i in (1, 2, 4)]


def main():
    text = RESULTS.read_text()
    data = [read_row(text, start) for _, start in ROWS]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"],
                         "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7), sharey=True)
    for j, (ax, title) in enumerate(zip(axes, ("Right value", "Made-up value", "Fits the screen"))):
        counts = [d[j] for d in data]
        ax.barh(range(4), counts, height=0.5, color="#f47230" if j == 1 else "#257de0")
        for i, x in enumerate(counts):
            ax.text(x + 1, i, str(x), va="center", color="#191919")
        ax.set_title(title, loc="left", fontsize=12, color="#191919")
        ax.set_xlim(0, 46)
        if j == 0:
            ax.invert_yaxis()                       # the axes share y, so once is enough
        ax.set_xticks([0, 20, 40])
        ax.tick_params(length=0, colors="#666666")
        ax.grid(axis="x", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c2c2c2")
    axes[0].set_yticks(range(4), [label for label, _ in ROWS], color="#191919")
    fig.supxlabel("Replies out of 40", fontsize=10.5, color="#666666")
    fig.tight_layout()
    fig.savefig(sys.argv[1] if len(sys.argv) > 1 else OUT)


if __name__ == "__main__":
    main()
