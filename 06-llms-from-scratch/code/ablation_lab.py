"""Lesson 6.14: the sums of a fair experiment. The check, luck and plan commands were tried on a CPU on 25 December 2026; plan --from-project1 needs Project 1's score.json and was not tried.

Usage, from the course folder:
    python code/ablation_lab.py check                          # the hand sums of the lesson
    python code/ablation_lab.py luck --tries 5 --seeds 1       # false gains when only one side is tuned
    python code/ablation_lab.py plan --sigma 0.02 --effect 0.01
    python code/ablation_lab.py plan --from-project1 --effect 0.02

It trains no model. It needs only NumPy.
"""
import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger("ablation_lab")

Z_POWER = 2.8   # 1.96 for false alarms at 5% (two-sided) plus 0.84 for seeing a real effect 80% of the time


def expected_best(k, trials=200_000, seed=0):
    """Mean of the lowest of k standard normal draws, as a positive number of standard deviations."""
    rng = np.random.default_rng(seed)
    return float(-rng.standard_normal((trials, k)).min(axis=1).mean())


def smallest_effect(sigma, n, z=Z_POWER):
    """Smallest true difference that n seeds per side will show most of the time: z * sigma * sqrt(2/n)."""
    return z * sigma * math.sqrt(2 / n)


def seeds_needed(sigma, effect, z=Z_POWER):
    """Seeds per side to see a true difference of `effect` most of the time."""
    return math.ceil(2 * (z * sigma / effect) ** 2 - 1e-9)


def paired_chance(n):
    """Chance that n paired differences all point the same chosen way when the change does nothing."""
    return 0.5 ** n


def interaction(base, a, b, ab):
    """Gains (lower loss is better) of two changes alone and on top of each other, from a 2 x 2."""
    a_alone, b_alone = base - a, base - b
    a_on_b, b_on_a = b - ab, a - ab
    return {"a_alone": a_alone, "b_alone": b_alone, "a_on_b": a_on_b, "b_on_a": b_on_a,
            "interaction": a_alone - a_on_b}


def design_runs(k, seeds):
    """Runs needed to study k changes: every combination, one rung per change, or the full model minus one."""
    return {"grid": 2 ** k * seeds, "ladder": (k + 1) * seeds, "leave_one_out": (k + 1) * seeds}


def false_gain_rate(sigma, tries, seeds, studies=20_000, seed=0):
    """Share of studies with no real effect that pass "every new below every old".

    Each new seed keeps the best of `tries` learning rates; each old seed gets one try.
    Both sides come from the same normal distribution, so every pass is luck.
    """
    rng = np.random.default_rng(seed)
    new = rng.normal(0, sigma, (studies, seeds, tries)).min(axis=2)
    old = rng.normal(0, sigma, (studies, seeds))
    return float((new.max(axis=1) < old.min(axis=1)).mean())


def project1_sigma(path="code/project_story_model/results/score.json"):
    """Sample standard deviation of the seed losses that Project 1's score step saved."""
    file = Path(path)
    if not file.exists():
        raise SystemExit(f"{file} is not there. Run Project 1's steps train (three seeds) and score first, "
                         "or give --sigma yourself.")
    seeds = json.loads(file.read_text())["seeds"]   # Project 1 saves {seed: loss}
    losses = list(seeds.values()) if isinstance(seeds, dict) else list(seeds)
    if len(losses) < 2:
        raise SystemExit("need at least two seeds for a spread")
    return float(np.std(losses, ddof=1))


def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok  %s", name)


def check():
    for k, want in ((3, 0.846), (4, 1.029), (5, 1.163)):
        require(abs(expected_best(k) - want) < 0.01, f"best of {k} tries is {want} sigma below the mean")
    require(abs(smallest_effect(0.02, 3) - 0.046) < 0.001, "three seeds can show about 0.046")
    require(abs(smallest_effect(0.02, 5) - 0.035) < 0.001, "five seeds can show about 0.035")
    require(seeds_needed(0.02, 0.01) == 63, "63 seeds per side to see 0.01")
    require(seeds_needed(0.02, 0.02) == 16, "16 seeds per side to see 0.02")
    require(paired_chance(3) == 1 / 8 and paired_chance(5) == 1 / 32, "paired signs: 1/8 and 1/32")
    parts = interaction(2.0, 1.97, 1.98, 1.96)
    require(abs(parts["interaction"] - 0.01) < 1e-9, "the 2 x 2 has an interaction of 0.010")
    require(abs(parts["a_alone"] + parts["b_on_a"] - 0.04) < 1e-9, "both ladder orders add up to 0.040")
    require(design_runs(5, 3) == {"grid": 96, "ladder": 18, "leave_one_out": 18}, "96, 18 and 18 runs")
    require(abs(1 - 0.95 ** 6 - 0.265) < 0.001, "six rungs: 0.265 chance of a false clear gain")
    fair = false_gain_rate(0.02, tries=1, seeds=3)
    require(abs(fair - 0.05) < 0.006, "equal tuning: luck passes about 1 time in 20")
    require(false_gain_rate(0.02, tries=5, seeds=3) > 3 * fair, "tuning one side passes far more often")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    luck = commands.add_parser("luck")
    luck.add_argument("--tries", type=int, default=5)
    luck.add_argument("--seeds", type=int, default=1)
    luck.add_argument("--sigma", type=float, default=0.02)
    plan = commands.add_parser("plan")
    plan.add_argument("--sigma", type=float, default=0.02)
    plan.add_argument("--from-project1", action="store_true")
    plan.add_argument("--effect", type=float, required=True)
    args = parser.parse_args()

    if args.command == "check":
        check()
    elif args.command == "luck":
        if args.tries < 1 or args.seeds < 1:
            parser.error("--tries and --seeds must be at least 1")
        log.info("both sides tuned once   %.4f", false_gain_rate(args.sigma, 1, args.seeds))
        log.info("new side best of %-2d     %.4f", args.tries, false_gain_rate(args.sigma, args.tries, args.seeds))
        log.info("expected head start     %.4f nats", expected_best(args.tries) * args.sigma)
    else:
        sigma = project1_sigma() if args.from_project1 else args.sigma
        log.info("seed spread (sigma)     %.4f", sigma)
        for n in (3, 5, 10):
            log.info("smallest effect, %2d seeds per side  %.4f", n, smallest_effect(sigma, n))
        log.info("seeds per side to see %.4f  %d", args.effect, seeds_needed(sigma, args.effect))


if __name__ == "__main__":
    main()
