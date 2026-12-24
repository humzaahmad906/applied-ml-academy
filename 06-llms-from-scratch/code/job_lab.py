"""Lesson 6.1: luck, cost and the experiment card. The check, luck and card commands were tried on a CPU on 24 December 2026.

Usage, from the course folder:
    python code/job_lab.py check               # the sums of the lesson
    python code/job_lab.py luck --seeds 3      # how often luck alone passes the mark
    python code/job_lab.py card                # the card for A against B, and its gaps

It trains no model. It needs only the standard library.
"""
import argparse
import logging
import math
import random

log = logging.getLogger("job_lab")

CARD_LINES = ("question", "change", "equal", "score", "pass_mark", "cost", "cannot_tell")

CARD = {
    "question": "Does our story model predict stories better with RoPE than with learned positions?",
    "change": "RoPE in place of the table of learned positions",
    "equal": "16,384,000 training tokens, 2,000 steps, learning rate, tokenizer; "
             "parameters within 1% (feed-forward widened from 1,024 to 1,048)",
    "score": "loss per token on the same 999,936 validation tokens, final weights",
    "pass_mark": "three seeds each; every B seed below every A seed",
    "cost": "6 runs of about 55 minutes at 5,000 tokens a second (example speed): about 5.5 hours",
    "cannot_tell": "larger models, longer texts, other data, or other learning rates",
}


def spread(losses):
    """How far apart runs of the same recipe end: largest minus smallest."""
    return max(losses) - min(losses)


def all_below(new, old):
    """The pass mark: True if every value of new is below every value of old."""
    return max(new) < min(old)


def by_luck(n_new, n_old):
    """Chance that all_below is True when both sides come from the same distribution."""
    return 1 / math.comb(n_new + n_old, n_new)


def minutes(tokens, tokens_per_second):
    return tokens / tokens_per_second / 60


def card_gaps(card):
    """Names of the lines that are missing or empty."""
    return [line for line in CARD_LINES if not str(card.get(line) or "").strip()]


def simulate(n_new, n_old, trials=100_000, seed=0):
    """Share of trials in which a change that does nothing still passes the mark."""
    rng = random.Random(seed)
    passed = 0
    for _ in range(trials):
        new = [rng.gauss(0, 1) for _ in range(n_new)]
        old = [rng.gauss(0, 1) for _ in range(n_old)]
        passed += all_below(new, old)
    return passed / trials


def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok  %s", name)


def check():
    require(by_luck(1, 1) == 1 / 2, "one seed each: luck passes 1 time in 2")
    require(by_luck(2, 2) == 1 / 6, "two seeds each: 1 in 6")
    require(by_luck(3, 3) == 1 / 20, "three seeds each: 1 in 20")
    require(by_luck(4, 4) == 1 / 70, "four seeds each: 1 in 70")
    a, b = [1.92, 1.95, 1.93], [1.90, 1.91, 1.93]
    require(not all_below(b, a), "the example losses of section 5 do not pass")
    require(abs(spread(a) - 0.03) < 1e-9, "spread of the three A losses is 0.03")
    require(2_000 * 32 * 256 == 16_384_000, "tokens per run")
    require(abs(minutes(16_384_000, 5_000) - 54.6) < 0.1, "one run takes about 55 minutes")
    require(abs(simulate(3, 3) - 0.05) < 0.005, "the simulation agrees with 1 in 20")
    require(card_gaps(CARD) == [], "the card for A against B has no gaps")
    require(card_gaps({**CARD, "pass_mark": " "}) == ["pass_mark"], "an empty pass mark is found")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    luck = commands.add_parser("luck")
    luck.add_argument("--seeds", type=int, default=3)
    luck.add_argument("--trials", type=int, default=100_000)
    commands.add_parser("card")
    args = parser.parse_args()

    if args.command == "check":
        check()
    elif args.command == "luck":
        if args.seeds < 1 or args.trials < 1:
            parser.error("--seeds and --trials must be at least 1")
        log.info("exact      %.5f", by_luck(args.seeds, args.seeds))
        log.info("simulated  %.5f", simulate(args.seeds, args.seeds, args.trials))
    else:
        for line in CARD_LINES:
            log.info("%-12s %s", line, CARD.get(line, ""))
        log.info("gaps: %s", ", ".join(card_gaps(CARD)) or "none")


if __name__ == "__main__":
    main()
