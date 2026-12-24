"""Lesson 6.32: the sums and checks of a run plan. The check, sums and form commands were tried on a CPU on 25 December 2026; lengths needs TinyStories and was not tried on it.

Usage, from the course folder:
    python code/run_plan_lab.py check                                   # the hand sums of the lesson
    python code/run_plan_lab.py lengths data/TinyStories-valid.txt      # how long the stories are
    python code/run_plan_lab.py sums --total 20 --proxy 0.2 --reserve 0.1
    python code/run_plan_lab.py form runs/run_plan.md                   # is a filled form complete?

It trains no model. It needs NumPy; lengths uses tokenizer_lab (and so `regex`) if a tokenizer is there.
"""
import argparse
import logging
import math
import re
import tempfile
from pathlib import Path

import numpy as np

log = logging.getLogger("run_plan_lab")

C1 = 6 * 5_767_168 * 16_384_000      # one Project 1 run, 5.67e14 FLOPs
END = "<|endoftext|>"


def budget_split(total, proxy_share=0.2, reserve_share=0.1):
    """Split a budget into proxies, the full run and a reserve for reruns."""
    proxies, reserve = total * proxy_share, total * reserve_share
    return {"proxies": proxies, "full": total - proxies - reserve, "reserve": reserve}


def compute_optimal(C, tokens_per_param=20):
    """(N, D) with D = tpp * N and C = 6 N D, so N = sqrt(C / (6 tpp))."""
    n = math.sqrt(C / (6 * tokens_per_param))
    return n, tokens_per_param * n


def train_flops_per_token(n_params, n_layers, d_model, ctx):
    """6N for the weights plus 12 L d T for the attention scores and weighted sum (lesson 6.9)."""
    return 6 * n_params + 12 * n_layers * d_model * ctx


def weight_bytes(n_weights, bits=8, group=64, scale_bytes=2):
    """Bytes of weights stored in `bits` bits with one scale of `scale_bytes` per group."""
    return n_weights * bits / 8 + n_weights / group * scale_bytes


def kv_bytes(n_layers, n_kv_heads, d_head, ctx, bytes_per_value=2):
    """Bytes of the KV cache for one sequence of `ctx` tokens: keys and values in every layer."""
    return 2 * n_layers * n_kv_heads * d_head * ctx * bytes_per_value


def gate_cost(arms, seeds, share):
    """Compute of a gate, in units of the run that `share` is a fraction of."""
    return arms * seeds * share


def story_lengths(path, tokenizer=None, limit=None):
    """Token length of each story in a TinyStories file, where stories end with <|endoftext|>.

    `tokenizer` is the path of a tokenizer.json saved by tokenizer_lab. Without one, the length is
    the number of bytes divided by 4, which is only a rough guess.
    """
    stories = [s.strip() for s in Path(path).read_text(encoding="utf-8").split(END)]
    stories = [s for s in stories if s][:limit]
    if tokenizer is None:
        log.info("no tokenizer: lengths are bytes / 4, a rough guess")
        return np.array([len(s.encode("utf-8")) / 4 for s in stories])
    import tokenizer_lab   # only here, because it needs the regex package
    vocab, merges = tokenizer_lab.load(tokenizer)
    return np.array([len(tokenizer_lab.encode(s, vocab, merges, [END])) for s in stories])


def share_longer(lengths, n):
    """Share of stories longer than n tokens."""
    return float((np.asarray(lengths) > n).mean())


def check_form(path):
    """Problems of a filled run plan: empty sections, and a budget table that does not add up."""
    sections, name = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            sections[name] = []
        elif name and line.strip() and not line.startswith(">"):   # lines with > are hints
            sections[name].append(line)
    problems = [f"empty section: {s}" for s, lines in sections.items() if not lines]
    rows = re.findall(r"^\|\s*([^|]+?)\s*\|\s*([\d.]+)\s*C1\s*\|", "\n".join(sections.get("Budget", [])), re.M)
    parts = {k.lower(): float(v) for k, v in rows}
    if "total" not in parts:
        problems.append("the budget table has no Total row in C1")
    elif abs(sum(v for k, v in parts.items() if k != "total") - parts["total"]) > 1e-6:
        problems.append("the budget rows do not add up to the Total")
    return problems


EXAMPLE_FORM = """# Run plan
## Goal
A story model for a phone that keeps track of who is who in long stories.
## Measure and pass marks
Loss on name tokens that reappear at least 100 tokens after their first use; bits per byte overall.
## What stays equal
Tokenizer, validation stories, learning-rate recipe, code path.
## Options, and when each wins
Longer context; smaller cache; hybrid; mixture of experts; distillation; do nothing.
## The choice, and why
Longer context at 1,024 for an 8.1 million weight model, if the stories are long enough.
## The ladder of gates
Gate 1 width 128, 2 arms, 4 seeds, C1/8 each. Gate 2 a second size, 2 arms, 3 seeds, C1/2 each.
## Budget
| Part | Compute |
|---|---|
| Gate 1 | 1.0 C1 |
| Gate 2 | 3.0 C1 |
| Full run | 14.0 C1 |
| Reserve | 2.0 C1 |
| Total | 20.0 C1 |
## Risks
Instability at the longer context: watch the largest attention logit.
## What would change the decision
Few validation stories longer than 256 tokens.
## What this plan will not do
Tune the model to follow requests.
## Five objections and answers
Skip the proxies: gate 1 costs 1 C1 and can stop a 14 C1 run that would show nothing.
"""


def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok  %s", name)


def check():
    require(abs(C1 - 5.67e14) / 5.67e14 < 0.001, "one Project 1 run is 5.67e14 FLOPs")
    split = budget_split(20)
    require(abs(split["full"] - 14) < 1e-9 and abs(split["reserve"] - 2) < 1e-9, "20 C1 leaves 14 for the run")
    n, d = compute_optimal(14 * 5.67e14)
    require(abs(n / 8.13e6 - 1) < 0.01 and abs(d / 1.63e8 - 1) < 0.01, "8.13 million weights, 163 million tokens")
    attention = train_flops_per_token(0, 6, 256, 1024)
    require(attention == 18_874_368, "attention adds 18,874,368 FLOPs per token at 1,024")
    require(abs(attention / (6 * n) - 0.39) < 0.01, "about 39% on top of 6N")
    require(abs(weight_bytes(8_130_000) / 8.38e6 - 1) < 0.01, "8.13 million int8 weights take 8.38 MB")
    require(kv_bytes(6, 2, 32, 1024) == 1_572_864, "GQA-2 cache at 1,024 tokens is 1,572,864 bytes")
    require(gate_cost(2, 4, 1 / 8) == 1.0 and gate_cost(2, 3, 1 / 2) == 3.0, "gates cost 1.0 and 3.0 C1")
    require(share_longer([50, 150, 300, 900], 256) == 0.5, "share_longer counts stories above n")
    with tempfile.TemporaryDirectory() as folder:
        good, empty = Path(folder) / "good.md", Path(folder) / "empty.md"
        good.write_text(EXAMPLE_FORM, encoding="utf-8")
        empty.write_text(EXAMPLE_FORM.replace("Tune the model to follow requests.\n", ""), encoding="utf-8")
        require(check_form(good) == [], "the example form passes")
        require(check_form(empty) == ["empty section: What this plan will not do"], "an empty section is found")
        wrong = Path(folder) / "wrong.md"
        wrong.write_text(EXAMPLE_FORM.replace("| 2.0 C1 |", "| 3.0 C1 |"), encoding="utf-8")
        require(check_form(wrong) == ["the budget rows do not add up to the Total"], "a wrong sum is found")
    blank = Path(__file__).with_name("run_plan_form.md")
    if blank.exists():
        require(len(check_form(blank)) > 0, "the blank form does not pass")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    lengths = commands.add_parser("lengths")
    lengths.add_argument("path")
    lengths.add_argument("--tokenizer", default="data/tokenizer.json")
    lengths.add_argument("--limit", type=int, default=2_000)
    lengths.add_argument("--at", type=int, nargs="+", default=[100, 256, 512, 1024])
    sums = commands.add_parser("sums")
    sums.add_argument("--total", type=float, default=20, help="budget in units of C1")
    sums.add_argument("--proxy", type=float, default=0.2)
    sums.add_argument("--reserve", type=float, default=0.1)
    sums.add_argument("--layers", type=int, default=6)
    sums.add_argument("--width", type=int, default=256)
    sums.add_argument("--ctx", type=int, default=1024)
    form = commands.add_parser("form")
    form.add_argument("path")
    args = parser.parse_args()

    if args.command == "check":
        check()
    elif args.command == "lengths":
        tok = args.tokenizer if Path(args.tokenizer).exists() else None
        found = story_lengths(args.path, tok, args.limit)
        log.info("stories %d, median length %.0f tokens", len(found), np.median(found))
        for n in args.at:
            log.info("longer than %5d tokens: %.3f", n, share_longer(found, n))
    elif args.command == "sums":
        split = budget_split(args.total, args.proxy, args.reserve)
        for part, value in split.items():
            log.info("%-8s %6.2f C1", part, value)
        n, d = compute_optimal(split["full"] * C1)
        per_token = train_flops_per_token(n, args.layers, args.width, args.ctx)
        log.info("20 tokens per weight: N %.3g, D %.3g", n, d)
        log.info("attention share on top of 6N: %.3f", per_token / (6 * n) - 1)
        log.info("tokens the full run affords with attention: %.3g", split["full"] * C1 / per_token)
        log.info("int8 weights %.3g bytes, GQA-2 cache %d bytes", weight_bytes(n),
                 kv_bytes(args.layers, 2, args.width // 8, args.ctx))
    else:
        problems = check_form(args.path)
        for p in problems:
            log.info("missing  %s", p)
        log.info("complete" if not problems else "not complete")


if __name__ == "__main__":
    main()
