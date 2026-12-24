"""Draw images/token-labels.svg for lesson 7.30. Run from the course folder: python code/figure_13_token_labels.py OUT.svg

Needs matplotlib and transformers. The tokenizer is not in the repo: get_tokenizer() downloads it.
"""
import sys

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

from sft_data_lab import encode, get_tokenizer


def main(out):
    tok = get_tokenizer()
    e = encode([{"role": "system", "content": "Write SQL."}, {"role": "user", "content": "How many users?"},
                {"role": "assistant", "content": "SELECT COUNT(*) FROM users"}], tok)
    fig, ax = plt.subplots(figsize=(9.4, 2.5))
    x = y = 0
    for t, l in zip(e["input_ids"], e["labels"]):
        s = tok.decode([t]).replace("\n", "\\n").replace(" ", "·")
        w = .13 * len(s) + .22
        if s == "<|im_start|>" and x:
            x = 0
            y -= 1
        color = "#c0504d" if l == tok.eos_token_id else "#2f6f9f" if l >= 0 else "#e4e6e9"
        ax.add_patch(plt.Rectangle((x, y), w - .05, .72, fc=color, ec="none"))
        ax.text(x + w / 2 - .025, y + .36, s, ha="center", va="center", family="monospace", fontsize=9,
                color="white" if l >= 0 else "#555")
        x += w
    ax.set_xlim(0, 11.2)
    ax.set_ylim(-2.95, .85)
    ax.axis("off")
    legend = [("#e4e6e9", "label -100, ignored"), ("#2f6f9f", "counts in the loss"), ("#c0504d", "end token, counts too")]
    for i, (c, name) in enumerate(legend):
        ax.add_patch(plt.Rectangle((i * 3, -2.85), .25, .3, fc=c))
        ax.text(i * 3 + .35, -2.7, name, va="center", fontsize=9.5, color="#333")
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
