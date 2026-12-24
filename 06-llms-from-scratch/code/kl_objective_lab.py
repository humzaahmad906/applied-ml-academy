"""Lesson 6.25: reward minus a price on distance. Not run in full yet: `maths` was checked, `sweep` was only tried on 5 worlds.

    python code/kl_objective_lab.py maths     # closed form against gradient ascent, exact and sampled
    python code/kl_objective_lab.py sweep     # reward models fitted on few or many pairs, pushed further and further
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------- the objective and its best policy

def kl(p, q):
    """KL(p || q) in nats. Outcomes with p = 0 cost nothing."""
    return (torch.special.xlogy(p, p) - torch.special.xlogy(p, q)).sum()


def objective(policy, ref, reward, beta):
    return (policy * reward).sum() - beta * kl(policy, ref)


def best_policy(ref, reward, beta):
    """Closed form. Returns the best policy and beta * ln Z, the height of the maximum."""
    scores = ref.log() + reward / beta
    return scores.softmax(0), beta * scores.logsumexp(0)


def ascend(ref, reward, beta, steps=5000, lr=0.5):
    """Climb the exact objective from the reference. One logit per answer."""
    logits = ref.log().clone().requires_grad_(True)
    for _ in range(steps):
        value = objective(logits.softmax(0), ref, reward, beta)
        grad, = torch.autograd.grad(value, logits)
        with torch.no_grad():
            logits += lr * grad
    return logits.detach().softmax(0)


def ascend_from_samples(ref, reward, beta, steps=5000, batch=64, lr=0.05, seed=0):
    """The same climb when we may only sample answers and score them."""
    generator = torch.Generator().manual_seed(seed)
    logits = ref.log().clone().requires_grad_(True)
    for _ in range(steps):
        logp = logits.log_softmax(0)
        y = torch.multinomial(logp.detach().exp(), batch, replacement=True, generator=generator)
        with torch.no_grad():
            score = reward[y] - beta * (logp[y] - ref.log()[y])
            advantage = score - score.mean()
        grad, = torch.autograd.grad((advantage * logp[y]).mean(), logits)
        with torch.no_grad():
            logits += lr * grad
    return logits.detach().softmax(0)


# --------------------------------------------------------------------------- reward model

def reward_model_loss(chosen, rejected):
    """chosen, rejected: one score per pair. Bradley-Terry, as minus log-likelihood."""
    return -F.logsigmoid(chosen - rejected).mean()


def fit_reward(gaps, ridge=1e-3, steps=50):
    """Linear reward model. gaps: traits of the winner minus traits of the loser, [pairs, traits]."""
    w = np.zeros(gaps.shape[1])
    for _ in range(steps):                                     # Newton's method
        p = 1 / (1 + np.exp(-gaps @ w))
        grad = gaps.T @ (1 - p) / len(gaps) - ridge * w
        curve = (gaps * (p * (1 - p))[:, None]).T @ gaps / len(gaps) + ridge * np.eye(len(w))
        step = np.linalg.solve(curve, grad)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return w


# -------------------------------------------------------------- a world where we know the truth

def gold(traits, w, bend):
    """True quality: more of a trait helps at first, and hurts when there is too much."""
    return traits @ w - bend * (traits ** 2).sum(-1)


def average_gold(mean, w, bend):
    """Exact average of `gold` when the traits follow a normal curve with this mean and spread 1."""
    return mean @ w - bend * (mean @ mean + len(mean))


def one_world(pairs, distances, seed, traits=10, bend=0.25):
    """Fit a reward model on `pairs` comparisons, then move the policy away from the reference."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=traits)
    w /= np.linalg.norm(w)
    a, b = rng.normal(size=(2, pairs, traits))                 # both answers come from the reference
    chance = 1 / (1 + np.exp(-(gold(a, w, bend) - gold(b, w, bend))))
    a_wins = rng.random(pairs) < chance
    fitted = fit_reward(np.where(a_wins[:, None], a - b, b - a))
    direction = fitted / np.linalg.norm(fitted)
    start = average_gold(np.zeros(traits), w, bend)
    rows = []
    for distance in distances:
        mean = direction * np.sqrt(2 * distance)               # KL = |mean|^2 / 2
        rows.append((mean @ fitted, average_gold(mean, w, bend) - start))
    return np.array(rows), direction @ w


def maths():
    ref = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    reward = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    for beta in (2.0, 1.0, 0.5):
        best, top = best_policy(ref, reward, beta)
        climbed = ascend(ref, reward, beta)
        sampled = ascend_from_samples(ref, reward, beta)
        print(f"beta {beta}: best {best.numpy().round(3)}  reward {(best * reward).sum():.3f}  "
              f"KL {kl(best, ref):.3f}  objective {objective(best, ref, reward, beta):.3f}  "
              f"beta ln Z {top:.3f}")
        print(f"   exact climb   {climbed.numpy().round(3)}  KL to the best {kl(climbed, best):.2e}")
        print(f"   sampled climb {sampled.numpy().round(3)}  KL to the best {kl(sampled, best):.2e}")
        for name, p in (("reference", ref), ("sampled", sampled)):
            missing = top - objective(p, ref, reward, beta)
            print(f"   {name}: missing height {missing:.6f}, beta x KL to the best "
                  f"{beta * kl(p, best):.6f}")
    for beta in (1.0, 0.0):
        print(f"sampled climb, beta {beta}:", ascend_from_samples(ref, reward, beta).numpy().round(3))


def sweep(worlds):
    distances = np.array([0, 0.125, 0.5, 1, 2, 4.5, 8, 12.5])
    print("average over worlds, middle 95% in brackets. Quality is the gain over the reference.")
    for pairs in (30, 300, 3000):
        results = [one_world(pairs, distances, seed) for seed in range(worlds)]
        tables = np.stack([table for table, _ in results])
        angles = np.array([angle for _, angle in results])
        print(f"\n{pairs} pairs. Agreement in direction with the truth: {angles.mean():.3f}")
        for i, distance in enumerate(distances):
            low, high = np.percentile(tables[:, i, 1], [2.5, 97.5])
            print(f"  KL {distance:6.3f}  reward model says {tables[:, i, 0].mean():7.3f}  "
                  f"true quality {tables[:, i, 1].mean():+.3f} ({low:+.3f} to {high:+.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "sweep"])
    parser.add_argument("--worlds", type=int, default=200)
    args = parser.parse_args()
    if args.command == "maths":
        maths()
    else:
        sweep(args.worlds)


if __name__ == "__main__":
    main()
