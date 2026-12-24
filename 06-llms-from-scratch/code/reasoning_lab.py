"""The simulations have not been run yet: only the hand sums and small toy inputs were tried.

Lesson 6.41, reasoning models and test-time compute. No model is needed.

    python code/reasoning_lab.py maths
    python code/reasoning_lab.py vote
    python code/reasoning_lab.py best
    python code/reasoning_lab.py steps
    python code/reasoning_lab.py mine answers.jsonl

Each line of answers.jsonl is {"gold": "24", "answers": ["24", "18", null, ...]}.
"""
import argparse
import json
import math
from collections import Counter

import numpy as np
import torch

SIZES = (1, 3, 5, 9, 17, 33, 65)


# ---------------------------------------------------------------- exact formulas

def majority_right(n, p):
    """Chance that more than half of n independent answers are right (n odd)."""
    return sum(math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n // 2 + 1, n + 1))


def any_right(n, p):
    """Chance that at least one of n independent answers is right (pass@n)."""
    return 1 - (1 - p)**n


def chain_right(steps, s, catch=0.0):
    """Chance that every step is right, if a wrong step is noticed and redone with chance `catch`."""
    return (s / (s + (1 - s) * (1 - catch)))**steps


# ------------------------------------------------------------------------ voting

def vote(answers):
    """The most common answer. Missing answers do not vote; ties go to the earliest."""
    counts = Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][0] if counts else None


def simulate_answers(questions, n, p, wrong, shared, rng):
    """Answers as whole numbers; 0 is right.

    In a share `shared` of the questions every sample makes the same mistake (answer 1).
    In the others a sample is right with chance p / (1 - shared), so that one sample
    is always right with chance p. Its mistakes spread over `wrong` different answers.
    """
    q = p / (1 - shared)
    if q > 1:
        raise ValueError("p cannot be larger than 1 - shared")
    right = rng.random((questions, n)) < q
    answers = np.where(right, 0, rng.integers(1, wrong + 1, (questions, n)))
    answers[rng.random(questions) < shared] = 1
    return answers


def vote_experiment(questions=4000, p=0.4, seed=0):
    rng = np.random.default_rng(seed)
    worlds = {"one wrong answer": (1, 0.0), "ten wrong answers": (10, 0.0),
              "ten, 30% shared mistakes": (10, 0.3)}
    for name, (wrong, shared) in worlds.items():
        answers = simulate_answers(questions, max(SIZES), p, wrong, shared, rng).tolist()
        print(name)
        for n in SIZES:
            print(f"  n={n:<3d} vote {np.mean([vote(a[:n]) == 0 for a in answers]):.3f}  "
                  f"at least one right {np.mean([0 in a[:n] for a in answers]):.3f}")


# --------------------------------------------------------------- best of n

def best_of_n(questions, n, p, gap, fooled, rng):
    """Pick the answer with the highest verifier score. Returns the share that is right.

    Wrong answers score around 0 and right ones around `gap`, both with spread 1.
    A share `fooled` of the wrong answers scores around gap + 2: they fool the verifier.
    """
    right = rng.random((questions, n)) < p
    centre = np.where(right, gap, 0.0)
    centre[~right & (rng.random((questions, n)) < fooled)] = gap + 2
    best = (centre + rng.normal(size=(questions, n))).argmax(axis=1)
    return right[np.arange(questions), best].mean()


def best_experiment(questions=4000, p=0.4, seed=0):
    rng = np.random.default_rng(seed)
    for gap, fooled in ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 0.02)):
        row = "  ".join(f"{n}: {best_of_n(questions, n, p, gap, fooled, rng):.3f}" for n in SIZES)
        print(f"gap {gap}, fooled {fooled:.0%}   {row}")


# ----------------------------------------------------------------- step scores

def combine(steps):
    """Three ways to turn step scores into one score for the solution."""
    return {"product": math.prod(steps), "minimum": min(steps), "last": steps[-1]}


def step_label(prefix_ok, finish_rate, luck_rate, n, rng):
    """Finish the solution n times from this step. Returns the soft and the hard label."""
    hits = int(rng.binomial(n, finish_rate if prefix_ok else luck_rate))
    return hits / n, float(hits > 0)


def step_experiment(rounds=4000, seed=0):
    rng = np.random.default_rng(seed)
    for n in (2, 8, 32):
        good = np.array([step_label(True, 0.6, 0.05, n, rng) for _ in range(rounds)])
        bad = np.array([step_label(False, 0.6, 0.05, n, rng) for _ in range(rounds)])
        print(f"n={n:<3d} soft label: good {good[:, 0].mean():.3f} (spread {good[:, 0].std():.3f}), "
              f"bad {bad[:, 0].mean():.3f};  hard label says good: "
              f"good {good[:, 1].mean():.3f}, bad {bad[:, 1].mean():.3f}")


# ------------------------------------------------------------------ DAPO pieces

def dapo_loss(logps, old_logps, mask, advantages, eps_low=0.2, eps_high=0.28):
    """Clipped loss with a wider upper limit, averaged over all tokens of the batch."""
    ratio = torch.exp(logps - old_logps)
    a = advantages[:, None]
    per_token = -torch.minimum(ratio * a, ratio.clamp(1 - eps_low, 1 + eps_high) * a)
    return (per_token * mask).sum() / mask.sum()


def overlong_penalty(length, l_max=20_480, l_cache=4_096):
    """0 up to l_max - l_cache, then a straight line down to -1 at l_max."""
    return max(-1.0, min(0.0, (l_max - l_cache - length) / l_cache))


# -------------------------------------------------------------------- commands

def mine(path):
    """Voting curve for answers you sampled from a real model."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    longest = min(len(r["answers"]) for r in rows)
    for n in [s for s in SIZES if s <= longest]:
        voted = np.mean([vote(r["answers"][:n]) == r["gold"] for r in rows])
        found = np.mean([r["gold"] in r["answers"][:n] for r in rows])
        print(f"n={n:<3d} vote {voted:.3f}  at least one right {found:.3f}  ({len(rows)} questions)")


def maths():
    for p in (0.6, 0.4):
        print(p, [(n, round(majority_right(n, p), 3), round(any_right(n, p), 3)) for n in (1, 5)])
    print("50 steps", round(chain_right(50, 0.98), 3), round(chain_right(50, 0.98, 0.8), 3))
    print(combine([0.9] * 4), combine([0.99, 0.99, 0.5, 0.99]))
    print([overlong_penalty(n) for n in (16_384, 18_432, 20_480, 30_000)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "vote", "best", "steps", "mine"])
    parser.add_argument("file", nargs="?")
    args = parser.parse_args()
    if args.command == "mine":
        if not args.file:
            parser.error("mine needs a file")
        mine(args.file)
    else:
        {"maths": maths, "vote": vote_experiment, "best": best_experiment,
         "steps": step_experiment}[args.command]()


if __name__ == "__main__":
    main()
