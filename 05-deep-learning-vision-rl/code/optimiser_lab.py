"""Lab for lesson 5.15. Both commands below were run on 25 December 2026.

Four optimisers from scratch, a warm-up and cosine schedule, and a fair race
between the optimisers on a small spiral classifier. NumPy only, no downloads.

    python code/optimiser_lab.py --check      hand sums, then every rule against torch.optim
    python code/optimiser_lab.py              the race (add --schedule constant to compare)
"""

import argparse
import math

import numpy as np

# ---------------------------------------------------------------- update rules
# Each rule takes one weight array, its gradient and a dict of memory.


def sgd_step(w, g, state, lr, beta=0.0, l2=0.0):
    g = g + l2 * w
    state["v"] = beta * state.get("v", 0.0) + g
    return w - lr * state["v"]


def adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, l2=0.0, decay=0.0):
    """l2 > 0 gives Adam with an L2 penalty. decay > 0 gives AdamW."""
    g = g + l2 * w
    state["t"] = t = state.get("t", 0) + 1
    state["m"] = b1 * state.get("m", 0.0) + (1 - b1) * g
    state["s"] = b2 * state.get("s", 0.0) + (1 - b2) * g * g
    m_hat = state["m"] / (1 - b1**t)
    s_hat = state["s"] / (1 - b2**t)
    return w - lr * decay * w - lr * m_hat / (np.sqrt(s_hat) + eps)


def warmup_cosine(step, warmup, total, floor=0.0):
    """Multiplier for the peak rate. step counts updates, starting at 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------- the network


def make_spiral(n_per_arm, seed, noise=0.25):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for arm in range(3):
        r = rng.uniform(0.05, 1.0, n_per_arm)
        angle = 4 * r + arm * 2 * np.pi / 3 + noise * rng.normal(size=n_per_arm)
        x.append(np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1))
        y.append(np.full(n_per_arm, arm))
    return np.concatenate(x), np.concatenate(y)


def init_params(seed, hidden=64):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(size=(2, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(size=(hidden, 3)) * math.sqrt(1 / hidden),
        "b2": np.zeros(3),
    }


def forward(p, x):
    h = np.maximum(0, x @ p["W1"] + p["b1"])
    z = h @ p["W2"] + p["b2"]
    z = z - z.max(axis=1, keepdims=True)
    return h, z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def loss_and_accuracy(p, x, y):
    _, logp = forward(p, x)
    return -logp[np.arange(len(y)), y].mean(), (logp.argmax(axis=1) == y).mean()


def gradients(p, x, y):
    h, logp = forward(p, x)
    d2 = np.exp(logp)
    d2[np.arange(len(y)), y] -= 1
    d2 /= len(y)
    d1 = (d2 @ p["W2"].T) * (h > 0)
    return {"W1": x.T @ d1, "b1": d1.sum(axis=0), "W2": h.T @ d2, "b2": d2.sum(axis=0)}


# ---------------------------------------------------------------- the race

# Every method gets seven rates, each about three times the one before.
METHODS = {
    "SGD": (lambda w, g, s, lr, d: sgd_step(w, g, s, lr), np.geomspace(0.01, 10, 7)),
    "momentum": (lambda w, g, s, lr, d: sgd_step(w, g, s, lr, beta=0.9), np.geomspace(0.001, 1, 7)),
    "Adam": (lambda w, g, s, lr, d: adam_step(w, g, s, lr), np.geomspace(0.0001, 0.1, 7)),
    "AdamW": (lambda w, g, s, lr, d: adam_step(w, g, s, lr, decay=d), np.geomspace(0.0001, 0.1, 7)),
}


def train(method, lr, seed, steps=2000, batch=64, decay=0.01, schedule="cosine"):
    """The seed sets the training sample, the starting weights and the batch order."""
    rule = METHODS[method][0]
    x, y = make_spiral(300, seed=1000 + seed)
    p, state = init_params(seed), {}
    rng = np.random.default_rng(seed)
    for step in range(steps):
        pick = rng.integers(0, len(y), batch)
        g = gradients(p, x[pick], y[pick])
        factor = warmup_cosine(step, steps // 20, steps) if schedule == "cosine" else 1.0
        for name in p:
            d = decay if name.startswith("W") else 0.0      # biases are not decayed
            p[name] = rule(p[name], g[name], state.setdefault(name, {}), lr * factor, d)
    return p


def finite(loss):
    return loss if np.isfinite(loss) else np.inf            # a run that blew up loses


def race(schedule, tune_seeds=range(3), final_seeds=range(100, 110)):
    x_val, y_val = make_spiral(300, seed=1)
    x_test, y_test = make_spiral(3000, seed=2)
    scores = {}
    for method, (_, rates) in METHODS.items():
        means = []
        for lr in rates:
            runs = [train(method, lr, s, schedule=schedule) for s in tune_seeds]
            means.append(np.mean([finite(loss_and_accuracy(p, x_val, y_val)[0]) for p in runs]))
        best = int(np.argmin(means))
        edge = "  <- at the edge of the grid, widen it" if best in (0, len(rates) - 1) else ""
        print(f"{method:9s} validation loss per rate: {np.round(means, 3)}")
        print(f"{'':9s} chosen rate {rates[best]:.4g}{edge}")
        runs = [train(method, rates[best], s, schedule=schedule) for s in final_seeds]
        scores[method] = np.array([loss_and_accuracy(p, x_test, y_test)[1] for p in runs])

    print("\ntest accuracy, and the paired gain over SGD with a 95% t range")
    for method, acc in scores.items():
        gain = acc - scores["SGD"]
        half = 2.262 * gain.std(ddof=1) / math.sqrt(len(gain))   # 2.262: t for 10 seeds
        print(f"{method:9s} {acc.mean():.4f}   {gain.mean():+.4f}  "
              f"[{gain.mean() - half:+.4f}, {gain.mean() + half:+.4f}]")


# ---------------------------------------------------------------- checks


def check_by_hand():
    def velocities(grads):
        state, out = {}, []
        for g in grads:
            sgd_step(0.0, g, state, lr=1.0, beta=0.9)
            out.append(state["v"])
        return out

    assert np.allclose(velocities([4, 4, 4]), [4, 7.6, 10.84])
    assert np.allclose(velocities([4, -4, 4]), [4, -0.4, 3.64])
    for g in (4.0, 0.04):
        assert np.isclose(adam_step(0.0, g, {}, lr=0.001), -0.001)
    assert np.isclose(10 - adam_step(10.0, 0.0, {}, lr=0.001, decay=0.01), 0.0001)
    assert np.isclose(10 - adam_step(10.0, 0.0, {}, lr=0.001, l2=0.01), 0.001)
    factors = [warmup_cosine(s, 100, 1000) for s in (0, 99, 550, 775)]
    assert np.allclose(factors, [0.01, 1.0, 0.5, 0.1464], atol=1e-4)
    print("hand sums agree")


def check_against_torch(steps=50):
    import torch

    cases = {
        "SGD": (lambda w, g, s: sgd_step(w, g, s, 0.05), torch.optim.SGD, dict(lr=0.05)),
        "momentum + L2": (lambda w, g, s: sgd_step(w, g, s, 0.05, beta=0.9, l2=0.1),
                          torch.optim.SGD, dict(lr=0.05, momentum=0.9, weight_decay=0.1)),
        "Adam + L2": (lambda w, g, s: adam_step(w, g, s, 0.05, l2=0.1),
                      torch.optim.Adam, dict(lr=0.05, weight_decay=0.1)),
        "AdamW": (lambda w, g, s: adam_step(w, g, s, 0.05, decay=0.1),
                  torch.optim.AdamW, dict(lr=0.05, weight_decay=0.1)),
    }
    rng = np.random.default_rng(0)
    start, grads = rng.normal(size=20), rng.normal(size=(steps, 20))
    for name, (rule, cls, settings) in cases.items():
        w, state = start.copy(), {}
        param = torch.nn.Parameter(torch.tensor(start))
        optimizer = cls([param], **settings)
        for g in grads:
            w = rule(w, g, state)
            param.grad = torch.tensor(g)
            optimizer.step()
        assert np.allclose(w, param.detach().numpy(), atol=1e-10), name
        print(f"{name}: agrees with torch.optim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    args = parser.parse_args()
    if args.check:
        check_by_hand()
        check_against_torch()
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            race(args.schedule)
