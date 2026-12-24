"""Test two claims about Adam with small numbers. Run once on a CPU, in about a second.

Lesson 2.30. Needs numpy, and optimisers_lab.py next to it.
python code/paper_check_lab.py          # hand sums first, then the lab
python code/paper_check_lab.py check    # only the hand sums
"""
import sys

import numpy as np

from optimisers_lab import adam_step, sgd_step

BETA2S = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999)


def steps(gradients, beta1=0.9, beta2=0.999, corrected=False):
    """m / sqrt(v) after each gradient: the length of Adam's step, in units of the rate.

    corrected=False is the situation late in training, when both corrections are 1.
    """
    m = v = 0.0
    out = []
    for t, g in enumerate(gradients, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        if corrected:
            out.append(m / (1 - beta1**t) / np.sqrt(v / (1 - beta2**t)))
        else:
            out.append(m / np.sqrt(v))
    return np.array(out)


def paper_bound(beta1, beta2):
    """Section 2.1 of the Adam paper."""
    a, b = 1 - beta1, np.sqrt(1 - beta2)
    return a / b if a > b and not np.isclose(a, b) else 1.0


def limit(beta1, beta2):
    """The largest |m| / sqrt(v) that any gradients can give (Cauchy-Schwarz)."""
    if beta1**2 >= beta2:
        raise ValueError("no limit unless beta1^2 < beta2")
    return (1 - beta1) / np.sqrt((1 - beta2) * (1 - beta1**2 / beta2))


def settled_cycle(big, beta2, quiet=2):
    """Gradients big, then `quiet` times -1, for ever, with beta1 = 0: the steps -g / sqrt(v)."""
    v = ((1 - beta2) * beta2**quiet * big**2 + 1 - beta2**quiet) / (1 - beta2 ** (quiet + 1))
    moves = []
    for g in [big] + [-1.0] * quiet:
        v = beta2 * v + (1 - beta2) * g**2
        moves.append(-g / np.sqrt(v))
    return np.array(moves)


def amsgrad_step(w, g, state, lr, beta2):
    """Beta1 = 0 and no correction, as in the example of the second paper."""
    state["v"] = beta2 * state.get("v", 0.0) + (1 - beta2) * g**2
    state["top"] = max(state.get("top", 0.0), state["v"])
    return w - lr * g / np.sqrt(state["top"])


def run_counterexample(method, beta2=0.1, steps=9000, big=3.0, lr=0.01, quiet=2):
    """Losses big*x, then `quiet` times -x, with x held between -1 and 1. Best is -1 if big > quiet."""
    x, state = 0.0, {}
    for t in range(steps):
        g = big if t % (quiet + 1) == 0 else -1.0
        if method == "sgd":
            x = sgd_step(x, g, state, lr)
        elif method == "adam":
            x = adam_step(x, g, state, lr, beta1=0.0, beta2=beta2, eps=0.0)
        elif method == "amsgrad":
            x = amsgrad_step(x, g, state, lr, beta2)
        else:
            raise ValueError(method)
        x = min(1.0, max(-1.0, x))
    return x


# --- the sums from the text -----------------------------------------------------------

def check():
    # the missing line of section 3: beta2 = 0.5, second moments 9 and then 1
    average_v = 0.5 * 0.5 * 9 + 0.5 * 1
    assert average_v == 2.75 and 1 * (1 - 0.5**2) == 0.75
    assert 0.5 * (0.5 * (9 - 1) + (1 - 1)) == 2 == average_v - 0.75
    assert np.isclose(average_v / 0.75, 3.67, atol=0.01)

    # the bound of section 2.1
    assert np.isclose(paper_bound(0.9, 0.999), 3.16, atol=0.01) and paper_bound(0.9, 0.99) == 1
    two = steps([1, 1])
    assert np.allclose(two, [3.16, 4.25], atol=0.005)
    assert np.isclose(steps([1, 1], beta2=0.99)[1], 1.347, atol=1e-3)
    ones = steps(np.ones(100))
    assert np.isclose(ones.max(), 6.57, atol=0.005) and ones.argmax() + 1 == 12
    assert np.isclose(limit(0.9, 0.999), 7.27, atol=0.005) and np.isclose(limit(0.9, 0.99), 2.35, atol=0.005)
    growing = steps((0.999 / 0.9) ** np.arange(200))
    assert np.isclose(growing[-1], limit(0.9, 0.999)) and np.all(growing <= limit(0.9, 0.999) + 1e-9)
    assert np.allclose(steps(np.ones(50), corrected=True), 1)

    # the three steps of the counterexample
    beta2, big = 0.1, 3.0
    v0 = 0.9 * (9 + 0.1 + 0.01) / 0.999
    v1 = beta2 * v0 + 0.9
    v2 = beta2 * v1 + 0.9
    assert np.allclose([v0, v1, v2], [8.207, 1.721, 1.072], atol=5e-4)
    assert np.isclose(beta2 * v2 + 0.9 * 9, v0)
    assert np.allclose(settled_cycle(big, beta2), [-1.047, 0.762, 0.966], atol=5e-4)
    assert np.isclose(settled_cycle(big, beta2).sum(), 0.681, atol=5e-4)
    slow = settled_cycle(big, 0.999)
    assert np.allclose(slow, [-1.566, 0.522, 0.522], atol=1e-3) and np.isclose(slow.sum(), -0.52, atol=5e-3)
    assert np.isclose(run_counterexample("sgd"), -1, atol=0.05)

    # regret per step if you sit at +1 while -1 is best: (big - 2) * (1 - -1) over three steps
    assert np.isclose((big - 2) * 2 / 3, 2 / 3)
    # first step without the correction, for a large and a small beta2
    assert np.allclose([steps([1], beta2=b)[0] for b in (0.999, 0.5)], [3.16, 0.14], atol=5e-3)

    # adam_step of lesson 2.21 makes the same moves once it has settled
    state, x, seen = {}, 0.0, []
    for t in range(60):
        new = adam_step(x, big if t % 3 == 0 else -1.0, state, 1.0, beta1=0.0, beta2=beta2, eps=0.0)
        seen.append(new - x)
        x = new
    assert np.allclose(seen[-3:], settled_cycle(big, beta2))
    print("The sums of the lesson agree with the code.")


# --- the lab ----------------------------------------------------------------------------

def longest_steps():
    rng = np.random.default_rng(0)
    cases = {"silence, then a single 1": [1.0],
             "silence, then 1, 1, 1, ...": np.ones(200),
             "silence, then growing by 1.11": (0.999 / 0.9) ** np.arange(200),
             "10,000 random normal gradients": rng.standard_normal(20_000)}
    print("\nLongest step in units of the rate, late in training (0.9 and 0.999)")
    for name, gradients in cases.items():
        ratios = np.abs(steps(gradients))
        ratios = ratios[10_000:] if len(ratios) > 10_000 else ratios      # let v settle first
        print(f"  {name:34}{ratios.max():6.2f}")
    print(f"  {'the bound in the paper':34}{paper_bound(0.9, 0.999):6.2f}")
    print(f"  {'the limit from Cauchy-Schwarz':34}{limit(0.9, 0.999):6.2f}")


def end_points(big, quiet, beta2s, steps, lr):
    print(f"\nEnd point after {steps:,} steps from 0. Losses: {big:g}x once, then -x {quiet} times."
          " The best point is -1")
    print(f"  SGD {run_counterexample('sgd', steps=steps, big=big, lr=lr, quiet=quiet):6.2f}")
    print("  beta2     Adam   AMSGrad   Adam's move over one settled cycle, in units of the rate")
    for beta2 in beta2s:
        adam, ams = (run_counterexample(m, beta2, steps, big, lr, quiet) for m in ("adam", "amsgrad"))
        print(f"  {beta2:5.3f} {adam:8.2f} {ams:9.2f} {settled_cycle(big, beta2, quiet).sum():12.3f}")


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        longest_steps()
        end_points(3.0, 2, BETA2S, steps=9000, lr=0.01)
        end_points(10.0, 2, BETA2S, steps=9000, lr=0.01)
        end_points(120.0, 100, (0.9, 0.99, 0.999), steps=101_000, lr=0.001)
