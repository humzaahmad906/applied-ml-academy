"""Draw images/what-each-mistake-does.svg for lesson 7.30, from the saved runs in results/sft_runs/.

Run from the course folder: python code/figure_13_what_each_mistake_does.py OUT.svg
Needs matplotlib and datasets. The test questions are not in the repo: load_rows() downloads the dataset.
"""
import json
import sys

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np

from sft_data_lab import RUNS, load_rows, score

ARMS = [("right+mask", "right template,\nprompt masked"), ("right+all", "right template,\nno mask"),
        ("no-end", "right template,\nend token lost"), ("wrong+mask", "wrong template,\nprompt masked"),
        ("wrong+all", "wrong template,\nno mask")]
MEASURES = [(2, "stopped by itself", "#b9c0c7"), (1, "starts with the right query", "#7fb0d3"), (0, "correct", "#2f6f9f")]


def main(out):
    _, _, test = load_rows()
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    for j, (col, name, color) in enumerate(MEASURES):
        v = [np.mean([score(json.loads(f.read_text())["right"], test)[:, col].mean()
                      for f in RUNS.glob(arm + "-*.json")]) * 100 for arm, _ in ARMS]
        x = np.arange(len(ARMS)) + (j - 1) * .27
        ax.bar(x, v, .25, color=color, label=name)
        for a, b in zip(x, v):
            ax.text(a, b + 1.5, f"{b:.0f}", ha="center", fontsize=8.5, color="#333")
    ax.set_xticks(range(len(ARMS)), [n for _, n in ARMS], fontsize=9)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of 300 test questions")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
