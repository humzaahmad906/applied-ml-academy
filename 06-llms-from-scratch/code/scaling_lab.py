"""Lesson 6.21: scaling laws. The experiment in this file has not been run yet; only `check` was tried.

From the code/ folder:
    python code/scaling_lab.py check                 # hand sums, and the fitters on data with a known answer
    python code/scaling_lab.py run                   # the IsoFLOP lab: 3 sizes x 2 budgets, writes a JSON file
    python code/scaling_lab.py fit data/scaling_runs.json   # fit the runs again without training

Other lessons import isoflop_minimum and chinchilla_optimum from here.
"""
import argparse
import itertools
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger(__name__)

# Hoffmann et al. 2022 (arXiv 2203.15556), equation 10, as printed (rounded).
CHINCHILLA = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}

# The lab: (layers, width). Heads keep d_head = 32, as in the course model.
SIZES = [(2, 128), (4, 192), (6, 256)]
BUDGETS = [3e14, 1.2e15]


# ---------------------------------------------------------------- the two shared functions

def chinchilla_optimum(C: float, A: float, B: float, alpha: float, beta: float) -> tuple[float, float]:
    """(N, D) that minimise A/N^alpha + B/D^beta when C = 6ND. E does not move the optimum."""
    g = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    n = g * (C / 6) ** (beta / (alpha + beta))
    return n, C / (6 * n)


def isoflop_minimum(sizes: list[float], losses: list[float]) -> float:
    """Fit loss = a x^2 + b x + c with x = ln N, and return N at the bottom of the bowl."""
    if len(sizes) < 3 or len(sizes) != len(losses):
        raise ValueError("need at least three (size, loss) pairs")
    x = np.log(np.asarray(sizes, dtype=float))
    a, b, _ = np.polyfit(x, np.asarray(losses, dtype=float), 2)
    if a <= 0:
        raise ValueError("the losses do not curve upwards: no bowl, so no minimum to read")
    x_min = -b / (2 * a)
    if not x.min() <= x_min <= x.max():
        log.warning("the bottom lies outside the sizes tried; move the sizes before trusting it")
    return float(math.exp(x_min))


# ---------------------------------------------------------------- the other fitting tools

def loss_formula(n, d, E, A, B, alpha, beta):
    return E + A / n ** alpha + B / d ** beta


def power_law(xs, ys):
    """Fit y = k x^p by a straight line in log-log space. Returns (k, p)."""
    p, log_k = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(math.exp(log_k)), float(p)


def fit_parametric(ns, ds, losses, delta=1e-3, grid=None):
    """Approach 3: fit E + A/N^alpha + B/D^beta to every run at once.

    As in Hoffmann et al. appendix D.2: a Huber loss on log loss, L-BFGS, a grid of starts.
    The fit is in float64 and runs until the gradient is tiny, because stopping early is
    what went wrong in the original fit (Besiroglu et al. 2024, arXiv 2404.10102).
    """
    log_n = torch.tensor(np.log(ns), dtype=torch.float64)
    log_d = torch.tensor(np.log(ds), dtype=torch.float64)
    target = torch.tensor(np.log(losses), dtype=torch.float64)
    if grid is None:
        # A coarser grid than the paper's 4,500 starts, so it finishes in minutes on a laptop.
        grid = itertools.product([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [-1.0, 0.0, 1.0],
                                 [0, 10, 20], [0, 10, 20])
    best, best_value = None, float("inf")
    for alpha0, beta0, e0, a0, b0 in grid:
        theta = torch.tensor([a0, b0, e0, alpha0, beta0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([theta], max_iter=500, tolerance_grad=1e-12,
                                tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def value_of(t):
            a, b, e, alpha, beta = t
            pred = torch.logsumexp(torch.stack([a - alpha * log_n, b - beta * log_d,
                                                e.expand_as(log_n)]), dim=0)
            return torch.nn.functional.huber_loss(pred, target, delta=delta, reduction="sum")

        def objective():
            opt.zero_grad()
            value = value_of(theta)
            value.backward()
            return value

        opt.step(objective)
        with torch.no_grad():
            value = value_of(theta).item()
        if math.isfinite(value) and value < best_value:
            best, best_value = theta.detach().clone(), value
    a, b, e, alpha, beta = best.tolist()
    return {"E": math.exp(e), "A": math.exp(a), "B": math.exp(b), "alpha": alpha, "beta": beta}


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok   %s", name)


def close(x, y, rel):
    return abs(x - y) <= rel * abs(y)


def check():
    c = CHINCHILLA
    exponent = c["beta"] / (c["alpha"] + c["beta"])
    require(round(exponent, 3) == 0.452, "N_opt grows as C^0.452")

    n, d = chinchilla_optimum(1e21, c["A"], c["B"], c["alpha"], c["beta"])
    require(close(n, 1.824e9, 1e-3) and close(d, 9.136e10, 1e-3), "1e21 FLOPs: N 1.824e9, D 9.136e10")
    require(round(d / n) == 50, "about 50 tokens per parameter, not 20")
    require(close(6 * n * d, 1e21, 1e-9), "the optimum spends the whole budget")
    best = loss_formula(n, d, **c)
    for k in (0.5, 0.9, 1.1, 2.0):
        require(loss_formula(k * n, 1e21 / (6 * k * n), **c) > best, f"{k} x N_opt is worse")
    require(round(best, 4) == 2.3289, "loss at the optimum 2.3289")
    twenty = math.sqrt(1e21 / 120)
    require(round(loss_formula(twenty, 20 * twenty, **c), 4) == 2.3352, "20 tokens per parameter: 2.3352")

    # The hand example of section 6: three sizes 10^6, 10^6.5, 10^7.
    n_min = isoflop_minimum([1e6, 10 ** 6.5, 1e7], [3.10, 2.95, 3.00])
    require(close(math.log10(n_min), 6.625, 1e-9), "hand bowl: bottom at 10^6.625")

    # A bowl made from the formula itself must point at the closed-form optimum.
    for budget in (1e19, 1e21, 1e23):
        n_opt, _ = chinchilla_optimum(budget, c["A"], c["B"], c["alpha"], c["beta"])
        sizes = [n_opt * f for f in (0.4, 0.6, 1.0, 1.6, 2.5)]
        losses = [loss_formula(s, budget / (6 * s), **c) for s in sizes]
        require(close(isoflop_minimum(sizes, losses), n_opt, 0.03), f"formula bowl at {budget:g} finds N_opt")

    k, p = power_law([1e19, 1e21, 1e23], [chinchilla_optimum(b, c["A"], c["B"], c["alpha"], c["beta"])[0]
                                          for b in (1e19, 1e21, 1e23)])
    require(close(p, exponent, 1e-9), "power_law recovers the exponent")

    try:
        isoflop_minimum([1e6, 2e6, 4e6], [3.0, 2.9, 2.8])
        require(False, "a straight line must be refused")
    except ValueError:
        require(True, "a straight line is refused")

    # Approach 3 on runs drawn from a known law with a little noise: it must give the law back.
    rng = np.random.default_rng(0)
    truth = {"E": 1.8, "A": 500.0, "B": 2000.0, "alpha": 0.35, "beta": 0.37}
    ns, ds = [], []
    for budget in np.logspace(18, 21, 6):
        n_opt, _ = chinchilla_optimum(budget, truth["A"], truth["B"], truth["alpha"], truth["beta"])
        for f in (0.25, 0.5, 1, 2, 4):
            ns.append(n_opt * f)
            ds.append(budget / (6 * n_opt * f))
    ns, ds = np.array(ns), np.array(ds)
    losses = loss_formula(ns, ds, **truth) * np.exp(rng.normal(0, 0.002, len(ns)))
    small_grid = itertools.product([0.5], [0.5], [0.0, 1.0], [0, 5, 10], [0, 5, 10])
    fit = fit_parametric(ns, ds, losses, grid=small_grid)
    true_a = truth["beta"] / (truth["alpha"] + truth["beta"])
    fit_a = fit["beta"] / (fit["alpha"] + fit["beta"])
    require(abs(fit_a - true_a) < 0.03, "approach 3 recovers the exponent of a known law")
    log.info("all checks passed")


# ---------------------------------------------------------------- the lab

def lab_config(layers, width):
    from block_lab import Config
    heads = width // 32
    return Config(n_layers=layers, d_model=width, n_heads=heads, n_kv_heads=heads)


def token_ids(text_path, tokenizer_path, n_tokens, cache_path):
    """The first n_tokens of a file, encoded once and kept as .npy."""
    from tokenizer_lab import END, encode, load
    cache_path = Path(cache_path)
    if cache_path.exists():
        ids = np.load(cache_path)
        if len(ids) >= n_tokens:
            return torch.from_numpy(ids[:n_tokens].astype(np.int64))
    vocab, merges = load(tokenizer_path)
    ids, chunk = [], 50_000_000
    with open(text_path, encoding="utf-8") as f:
        while len(ids) < n_tokens:
            text = f.read(chunk)
            if not text:
                raise ValueError(f"{text_path} has only {len(ids):,} tokens; {n_tokens:,} are needed")
            ids.extend(encode(text, vocab, merges, [END]))
    ids = np.array(ids[:n_tokens], dtype=np.uint16)
    np.save(cache_path, ids)
    return torch.from_numpy(ids.astype(np.int64))


def run(args):
    from block_lab import TinyLM, count_params
    from train_lab import train

    tokens_per_step = args.batch_size * 256
    plan = []
    for budget in args.budgets:
        for layers, width in SIZES:
            cfg = lab_config(layers, width)
            n = count_params(cfg)["total"]                   # total, embedding included (section 5)
            steps = max(1, round(budget / (6 * n * tokens_per_step)))
            plan.append((budget, layers, width, n, steps))
    need = max(steps for *_, steps in plan) * tokens_per_step + 1
    log.info("the largest run reads %s tokens; total budget %.3g FLOPs per seed",
             f"{need:,}", sum(b for b, *_ in plan))

    data = Path(args.data)
    train_ids = token_ids(data / "TinyStories-train.txt", args.tokenizer, need, data / "scaling_train_ids.npy")
    val_ids = token_ids(data / "TinyStories-valid.txt", args.tokenizer, args.val_tokens,
                        data / "scaling_val_ids.npy")
    out = Path(args.out)
    runs = json.loads(out.read_text()) if out.exists() else []
    done = {(r["budget"], r["layers"], r["width"], r["seed"]) for r in runs}
    for seed in args.seeds:
        for budget, layers, width, n, steps in plan:
            if (budget, layers, width, seed) in done:
                continue
            torch.manual_seed(seed)
            model = TinyLM(lab_config(layers, width))
            d = steps * tokens_per_step
            # Each run gets its own schedule, ending exactly at its own last step.
            history = train(model, train_ids[: d + 1], val_ids, steps=steps, batch_size=args.batch_size,
                            lr=args.lr, warmup=max(1, steps // 20), seed=seed, eval_every=steps)
            runs.append({"budget": budget, "layers": layers, "width": width, "seed": seed, "N": n,
                         "D": d, "val_loss": history["val_loss"][-1][1], "seconds": history["seconds"],
                         "lr": args.lr, "time": time.strftime("%Y-%m-%d %H:%M")})
            out.write_text(json.dumps(runs, indent=1))
            log.info("C %.3g  N %s  D %s  val loss %.4f", budget, f"{n:,}", f"{d:,}", runs[-1]["val_loss"])
    fit(runs)


def fit(runs):
    budgets = sorted({r["budget"] for r in runs})
    bottoms = []
    for budget in budgets:
        by_size = {}
        for r in runs:
            if r["budget"] == budget:
                by_size.setdefault(r["N"], []).append(r["val_loss"])
        sizes = sorted(by_size)
        means = [float(np.mean(by_size[s])) for s in sizes]
        spread = max((max(v) - min(v) for v in by_size.values()), default=0.0)
        depth = max(means) - min(means)
        log.info("budget %.3g: sizes %s, mean losses %s, bowl depth %.4f, seed spread %.4f",
                 budget, sizes, [round(m, 4) for m in means], depth, spread)
        if spread and depth < 2 * spread:
            log.warning("the bowl is not deeper than twice the seed noise: this budget cannot tell sizes apart")
        try:
            n_opt = isoflop_minimum(sizes, means)
        except ValueError as err:
            log.warning("budget %.3g: %s", budget, err)
            continue
        bottoms.append((budget, n_opt))
        log.info("budget %.3g: N_opt %.4g, D_opt %.4g, %.1f tokens per parameter",
                 budget, n_opt, budget / (6 * n_opt), budget / (6 * n_opt ** 2))
    if len(bottoms) >= 2:
        k, p = power_law([b for b, _ in bottoms], [n for _, n in bottoms])
        log.info("N_opt = %.4g * C^%.3f from %d budgets (two points always fit a line exactly)",
                 k, p, len(bottoms))
    if len(runs) >= 6:
        params = fit_parametric([r["N"] for r in runs], [r["D"] for r in runs], [r["val_loss"] for r in runs])
        log.info("approach 3 on %d runs (five unknowns, so read it as a demonstration): %s",
                 len(runs), {k: round(v, 4) for k, v in params.items()})


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--data", default="data")
    r.add_argument("--tokenizer", default="data/tokenizer.json")
    r.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--val-tokens", type=int, default=1_000_000)
    r.add_argument("--out", default="data/scaling_runs.json")
    f = sub.add_parser("fit")
    f.add_argument("path")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "run":
        run(args)
    else:
        fit(json.loads(Path(args.path).read_text()))


if __name__ == "__main__":
    main()
