"""Lesson 6.42: inside an RL run. `check`, `rollouts`, `hack` and `gap` were run on a laptop CPU on 24 December 2026.

    python code/rl_system_lab.py check      # the hand sums of the lesson
    python code/rl_system_lab.py rollouts   # how busy are the writers, for several limits on staleness?
    python code/rl_system_lab.py hack       # a judge with one hole: reward against a held-out judge
    python code/rl_system_lab.py gap        # the same tokens, scored by "two programs"

No language model is trained here. Answer lengths, judges and policy are simulated, with example numbers.
"""
import argparse
import heapq
import logging
import math

import numpy as np
import torch

from block_lab import Config, TinyLM

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- waiting for the longest answer

def sync_busy_share(lengths):
    """Share of the time that a writer works, if it writes these answers side by side and waits for the longest."""
    return sum(lengths) / len(lengths) / max(lengths)


def simulate_rollouts(prompts=64, answers=8, writers=8, mode="sync", seed=0, length_scale=600,
                      max_stale=4, slots=64, train_time=300, steps=40, cap=None):
    """Writers and one trainer, on a clock that counts tokens: writing one token takes one tick in every slot.

    A slot takes a new answer as soon as it is free, but only if that answer is meant for a batch at most
    `max_stale` updates ahead of the current weights. mode="sync" is the same rule with a limit of 0.
    The trainer takes the oldest finished answers, one batch at a time, and needs `train_time` ticks.
    Returns ticks per trainer step, busy share of the slots, and staleness in updates when answers are used."""
    if mode not in ("sync", "async"):
        raise ValueError(f"unknown mode {mode!r}")
    limit = 0 if mode == "sync" else max_stale
    batch, total_slots = prompts * answers, writers * slots
    rng = np.random.default_rng(seed)
    wanted = np.ceil(rng.lognormal(math.log(length_scale), 0.8, size=batch * (steps + limit + 1)))
    lengths = wanted if cap is None else np.minimum(wanted, cap)

    clock, version, started, busy = 0.0, 0, 0, 0.0
    running, finished, born, stale = [], [], {}, []       # two heaps, version at the start of each answer
    training_until = None
    while version < steps:
        while len(running) < total_slots and started // batch <= version + limit and started < len(lengths):
            heapq.heappush(running, (clock + lengths[started], started))
            born[started] = version
            started += 1
        if training_until is None and len(finished) >= batch:
            stale += [version - born[heapq.heappop(finished)] for _ in range(batch)]
            training_until = clock + train_time
        event = min(running[0][0] if running else math.inf, training_until or math.inf)
        busy += len(running) * (event - clock)
        clock = event
        if training_until == clock:
            version, training_until = version + 1, None
        while running and running[0][0] <= clock:
            heapq.heappush(finished, heapq.heappop(running)[1])
    return {"ticks_per_step": float(clock / steps), "busy_share": float(busy / (clock * total_slots)),
            "mean_stale": float(np.mean(stale)), "max_stale": int(max(stale)),
            "cut_off": float(np.mean(wanted > cap)) if cap else 0.0}


# ---------------------------------------------------------------- stale weights and two programs

def ratio_and_clip(logp_old, logp_new, eps=0.2):
    """pi_new / pi_old for one token, and the same number kept between 1 - eps and 1 + eps."""
    ratio = math.exp(logp_new - logp_old)
    return ratio, min(max(ratio, 1 - eps), 1 + eps)


def effective_share(ratios):
    """How many of the samples still count: 1 if all ratios are equal, 1/N if one ratio outweighs all others."""
    w = np.asarray(ratios, dtype=float)
    return float(w.sum() ** 2 / (len(w) * (w ** 2).sum()))


@torch.no_grad()
def logprob_gap(seed=0):
    """Log-probabilities of the same tokens from the same weights, computed in three ways.

    The reference reads one text at a time in fp32. Returns {way: (mean, largest) absolute difference per token}."""
    torch.manual_seed(seed)
    model = TinyLM(Config(vocab_size=512, n_layers=4, d_model=128, n_heads=4, n_kv_heads=4, ctx=128,
                          norm="rms", ffn="swiglu", pos="rope")).eval()
    model.head.weight.mul_(10)                    # an untrained model has no opinion; this gives it some
    ids = torch.randint(0, 512, (16, 128))

    def score(x):
        logits, _ = model(x)
        return logits[:, :-1].float().log_softmax(-1).gather(-1, x[:, 1:, None])[..., 0]

    one_by_one = torch.cat([score(row[None]) for row in ids])
    together = score(ids)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        together_bf16 = score(ids)
    return {name: ((other - one_by_one).abs().mean().item(), (other - one_by_one).abs().max().item())
            for name, other in (("fp32, in a batch", together), ("bf16, in a batch", together_bf16))}


# ---------------------------------------------------------------- judges

def judge_precision(true_rate, false_pos, recall=1.0):
    """Share of the rewarded answers that are right."""
    good, bad = true_rate * recall, (1 - true_rate) * false_pos
    return good / (good + bad)


HONEST = np.linspace(0.05, 0.35, 9)               # example: chance that each honest way is really right


def bandit_run(steps=2000, judge_fp=0.02, cheat_fp=0.6, held_out=True, stale=0, lr=0.1, seed=0,
               group=64, cheat_start=0.03):
    """A toy policy that chooses between ten ways to answer. Nine are honest, the last one is a cheat.

    The training judge passes every right answer, a wrong honest one with chance judge_fp and the cheat with
    chance cheat_fp. The held-out judge passes right answers only. The policy starts with a share of cheat_start
    cheats and learns from the training judge alone. stale: the answers were written by the policy of that many
    updates ago, and nothing corrects for it. Returns one dict per step."""
    rng = np.random.default_rng(seed)
    right = np.append(HONEST, 0.0)
    passes = np.append(HONEST + (1 - HONEST) * judge_fp, cheat_fp)
    z = np.append(np.full(9, math.log((1 - cheat_start) / 9)), math.log(cheat_start))
    policies, rows = [], []
    for step in range(1, steps + 1):
        pi = np.exp(z - z.max())
        pi /= pi.sum()
        policies.append(pi)
        writer = policies[max(0, len(policies) - 1 - stale)]
        ways = rng.choice(10, size=group, p=writer)
        reward = (rng.random(group) < passes[ways]).astype(float)
        advantage = reward - reward.mean()
        push = np.bincount(ways, weights=advantage, minlength=10) - advantage.sum() * pi
        z = z + lr * push / group
        row = {"step": step, "reward": float(reward.mean()), "cheats": float(np.mean(ways == 9))}
        if held_out:
            row["held_out"] = float(np.mean(rng.random(group) < right[ways]))
        rows.append(row)
    return rows


def held_out_gate(rows, every=100, falls=3, margin=0.03):
    """The step at which the held-out rate has fallen at `falls` checks in a row, by more than `margin`
    in all, while the reward rose. None if that never happens. A check is the mean over `every` steps."""
    checks = [(rows[i + every - 1]["step"], np.mean([r["reward"] for r in rows[i:i + every]]),
               np.mean([r["held_out"] for r in rows[i:i + every]])) for i in range(0, len(rows) - every + 1, every)]
    for i in range(falls, len(checks)):
        part = checks[i - falls:i + 1]
        if all(b[2] < a[2] for a, b in zip(part, part[1:])) \
                and part[0][2] - part[-1][2] > margin and part[-1][1] > part[0][1]:
            return checks[i][0]
    return None


# ---------------------------------------------------------------- checks and commands

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def check():
    require(sync_busy_share([300, 400, 500, 600, 700, 800, 1200, 2000]) == 0.40625, "busy share of the example")
    require(sync_busy_share([500, 500, 500, 2500]) == 0.4, "exercise 1")
    ratio, clipped = ratio_and_clip(-1.2, -0.9)
    require(abs(ratio - 1.3499) < 1e-4 and clipped == 1.2, "ratio 1.35, clipped to 1.2")
    ratio, clipped = ratio_and_clip(-2.0, -1.5)
    require(abs(ratio - 1.6487) < 1e-4 and clipped == 1.2, "exercise 2")
    require(abs(1 - judge_precision(0.1, 0.02) - 0.1525) < 1e-4, "15% of the rewarded answers are wrong")
    require(abs(1 - judge_precision(0.3, 0.05) - 0.1045) < 1e-4, "exercise 3")
    require(effective_share([1, 1, 1, 1]) == 1 and abs(effective_share([4, 0.5, 0.5, 1]) - 0.5143) < 1e-4,
            "effective share of four samples")
    waits, flows = (simulate_rollouts(mode=mode, cap=2000) for mode in ("sync", "async"))
    require(waits["mean_stale"] == 0, "synchronous writing is never stale")
    require(flows["busy_share"] > waits["busy_share"], "asynchronous writers are busier on the same answers")
    require(max(gap[1] for gap in logprob_gap().values()) > 0, "two ways to compute the same numbers disagree")
    rows = bandit_run()
    first, last = (np.mean([r["held_out"] for r in part]) for part in (rows[:200], rows[-200:]))
    require(rows[-1]["reward"] > rows[0]["reward"] and last < first, "hack: reward rises, held-out rate falls")
    log.info("all checks passed")


def rollouts(seed):
    log.info("%6s %6s %14s %11s %11s %11s %8s", "cap", "limit", "ticks per step", "writers busy", "mean stale",
             "max stale", "cut off")
    for cap in (None, 4000, 2000):
        for limit in (0, 1, 2, 4):
            r = simulate_rollouts(mode="async", max_stale=limit, cap=cap, seed=seed)
            log.info("%6s %6d %14.0f %11.1f%% %11.2f %11d %7.1f%%", cap or "none", limit, r["ticks_per_step"],
                     100 * r["busy_share"], r["mean_stale"], r["max_stale"], 100 * r["cut_off"])


def hack(args):
    rows = bandit_run(args.steps, cheat_fp=args.cheat_fp, cheat_start=args.cheat_start, lr=args.lr,
                      stale=args.stale, seed=args.seed)
    log.info("%6s %8s %9s %8s", "step", "reward", "held-out", "cheats")
    for i in range(0, len(rows) - 99, 100):
        part = rows[i:i + 100]
        log.info("%6d %8.3f %9.3f %8.3f", part[-1]["step"],
                 *(np.mean([r[key] for r in part]) for key in ("reward", "held_out", "cheats")))
    log.info("the gate stops the run at step %s", held_out_gate(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "rollouts", "hack", "gap"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--cheat-fp", type=float, default=0.6)
    parser.add_argument("--cheat-start", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--stale", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "check":
        check()
    elif args.command == "rollouts":
        rollouts(args.seed)
    elif args.command == "hack":
        hack(args)
    else:
        for name, (mean, largest) in logprob_gap(args.seed).items():
            log.info("%-18s against fp32, one by one: mean %.6f, largest %.6f", name, mean, largest)


if __name__ == "__main__":
    main()
