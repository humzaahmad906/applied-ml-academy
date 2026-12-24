"""Policy gradients: exact on a tiny game, then on CartPole. Only `exact` has been run (25 December 2026).

python code/pg_lab.py exact       # no training: every episode of a two-step game is listed
python code/pg_lab.py variance    # how much the gradient jumps at one fixed policy
python code/pg_lab.py train       # learning curves with no, mean and learned baseline
"""
import itertools
import math
import sys

import numpy as np
import torch
from torch import nn

from training_lab import set_seed

RATES = (3e-4, 1e-3, 3e-3)
KINDS = ("none", "mean", "learned")


# ---------- the tiny game, where nothing needs to be sampled ----------

FIRST_REWARD = (1.0, 0.0)                       # reward of action 0 and 1 in state 0
SECOND_REWARD = {1: (0.0, 1.0), 2: (2.0, 4.0)}  # state -> reward of action 0 and 1
MOVE = {0: {1: 1.0}, 1: {1: 0.2, 2: 0.8}}       # first action -> {next state: chance}


def episodes_of_the_game():
    """Every possible episode: (chance due to the world, [(state, action, reward), ...])."""
    for a0, a1 in itertools.product((0, 1), (0, 1)):
        for state, chance in MOVE[a0].items():
            yield chance, [(0, a0, FIRST_REWARD[a0]), (state, a1, SECOND_REWARD[state][a1])]


def expected_return(logits):
    """J, written as a plain sum, so autograd can differentiate it. logits: (3, 2)."""
    logp = logits.log_softmax(1)
    total = 0.0
    for chance, steps in episodes_of_the_game():
        p = chance * torch.exp(sum(logp[s, a] for s, a, _ in steps))
        total = total + p * sum(r for _, _, r in steps)
    return total


def score(logits, state, action):
    """Gradient of log pi(action | state): one-hot minus probability, in one row."""
    g = torch.zeros_like(logits)
    g[state] = -logits[state].softmax(0)
    g[state, action] += 1
    return g


def state_values(logits):
    """True value of each state of the game under this policy."""
    p = logits.softmax(1)
    v = torch.zeros(3, dtype=logits.dtype)
    for s, rewards in SECOND_REWARD.items():
        v[s] = sum(p[s, a] * rewards[a] for a in (0, 1))
    v[0] = sum(p[0, a] * (FIRST_REWARD[a] + sum(c * v[s] for s, c in MOVE[a].items()))
               for a in (0, 1))
    return v


def estimator(logits, weighting):
    """Exact mean and total variance of the one-episode gradient estimate."""
    p, v = logits.softmax(1), state_values(logits)
    chances, grads = [], []
    for chance, steps in episodes_of_the_game():
        rewards = [r for _, _, r in steps]
        g = torch.zeros_like(logits)
        for t, (s, a, _) in enumerate(steps):
            weight = sum(rewards) if weighting == "whole" else sum(rewards[t:])
            if weighting == "value":
                weight = weight - v[s]
            g += score(logits, s, a) * weight
        chances.append(chance * math.prod(float(p[s, a]) for s, a, _ in steps))
        grads.append(g)
    chances = torch.tensor(chances, dtype=logits.dtype)[:, None, None]
    grads = torch.stack(grads)
    mean = (chances * grads).sum(0)
    return mean, float((chances * (grads - mean) ** 2).sum())


def exact():
    logits = torch.tensor([[0.0, 0.0], [0.5, -0.5], [0.0, 1.0]], dtype=torch.float64,
                          requires_grad=True)
    truth, = torch.autograd.grad(expected_return(logits), logits)
    print("autograd through the full sum:\n", truth)
    for weighting in ("whole", "to go", "value"):
        mean, variance = estimator(logits.detach(), weighting)
        print(f"{weighting:6} largest error {(mean - truth).abs().max():.1e}  "
              f"total variance {variance:.4f}")


# ---------- CartPole ----------

def mlp(inputs, outputs, width=64):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs))


class Value(nn.Module):
    """Predicts a return. The factor keeps the network's own output near 1."""

    def __init__(self, inputs, scale=100.0):
        super().__init__()
        self.net, self.scale = mlp(inputs, 1), scale

    def forward(self, obs):
        return self.scale * self.net(obs).squeeze(-1)


def rewards_to_go(rewards, gamma):
    out, g = np.zeros(len(rewards), dtype=np.float32), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return torch.from_numpy(out)


@torch.no_grad()
def play(env, policy, seed=None):
    """One episode with sampled actions: observations (T, 4), actions (T,), rewards list."""
    obs, _ = env.reset(seed=seed)
    seen, actions, rewards, over = [], [], [], False
    while not over:
        x = torch.as_tensor(obs, dtype=torch.float32)
        action = torch.distributions.Categorical(logits=policy(x)).sample()
        seen.append(x)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(float(reward))
        over = terminated or truncated
    return torch.stack(seen), torch.stack(actions), rewards


def policy_loss(policy, obs, actions, weights, episodes):
    """Its gradient is minus the policy gradient estimate, averaged over episodes."""
    logp = policy(obs).log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    return -(logp * weights).sum() / episodes


def fit_value(value, optimizer, obs, returns, steps):
    for _ in range(steps):
        loss = ((value(obs) - returns) / value.scale).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(kind, rate, seed, total_steps=100_000, episodes=8, gamma=0.99):
    """REINFORCE. Every baseline comes from earlier batches only. Returns policy and curve."""
    import gymnasium as gym
    set_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    policy, value = mlp(4, 2), Value(4)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=rate)
    value_opt = torch.optim.Adam(value.parameters(), lr=1e-3)
    mean, steps, curve = 0.0, 0, []
    while steps < total_steps:
        batch = [play(env, policy) for _ in range(episodes)]
        obs = torch.cat([b[0] for b in batch])
        actions = torch.cat([b[1] for b in batch])
        returns = torch.cat([rewards_to_go(b[2], gamma) for b in batch])
        with torch.no_grad():
            baseline = {"none": 0.0, "mean": mean, "learned": value(obs)}[kind]
        loss = policy_loss(policy, obs, actions, returns - baseline, episodes)
        policy_opt.zero_grad()
        loss.backward()
        policy_opt.step()
        # Only now may the baseline look at this batch.
        mean = returns.mean().item()
        if kind == "learned":
            fit_value(value, value_opt, obs, returns, steps=20)
        steps += len(obs)
        curve.append((steps, sum(sum(b[2]) for b in batch) / episodes))
    return policy, curve


def test_policy(policy, episodes=50, seed=50_000):
    """Mean episode length on starts that training never used."""
    import gymnasium as gym
    set_seed(seed)
    env = gym.make("CartPole-v1")
    return float(np.mean([sum(play(env, policy, seed + i)[2]) for i in range(episodes)]))


def choose_rate(run, rates=RATES, seeds=(100, 101)):
    """The same number of trials for every method, on seeds that are not reported."""
    return max(rates, key=lambda rate: np.mean([run(rate, seed) for seed in seeds]))


def seed_range(scores):
    """Mean and 95% range for exactly five independent training runs."""
    x = np.asarray(scores, dtype=float)
    if len(x) != 5:
        raise ValueError("2.776 is the t value for five runs")
    half = 2.776 * x.std(ddof=1) / math.sqrt(5)
    return x.mean(), x.mean() - half, x.mean() + half


def permutation_p(a, b):
    """Of all ways to split the runs in two groups, how many differ at least this much?"""
    runs, n = np.asarray([*a, *b], dtype=float), len(a)
    seen = abs(np.mean(a) - np.mean(b))
    gaps = []
    for group in itertools.combinations(range(len(runs)), n):
        inside = np.isin(np.arange(len(runs)), group)
        gaps.append(abs(runs[inside].mean() - runs[~inside].mean()))
    return float(np.mean(np.asarray(gaps) >= seen - 1e-9))


def variance(batches=100, episodes=8):
    """All four weights on the same episodes, with discount 1, so all four share one mean."""
    import gymnasium as gym
    for label, steps in (("untrained", 0), ("part-trained", 30_000)):
        policy, _ = train("learned", 1e-3, seed=0, total_steps=steps)
        env = gym.make("CartPole-v1")
        env.reset(seed=1)
        # The baselines are fitted on their own episodes, then frozen.
        fit = [play(env, policy) for _ in range(100)]
        fit_obs = torch.cat([b[0] for b in fit])
        fit_returns = torch.cat([rewards_to_go(b[2], 1.0) for b in fit])
        value = Value(4)
        fit_value(value, torch.optim.Adam(value.parameters(), lr=1e-3), fit_obs, fit_returns, 1000)
        grads = {name: [] for name in ("whole", "to go", "mean", "learned")}
        for _ in range(batches):
            batch = [play(env, policy) for _ in range(episodes)]
            obs, actions = torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])
            to_go = torch.cat([rewards_to_go(b[2], 1.0) for b in batch])
            with torch.no_grad():
                weights = {"whole": torch.cat([torch.full((len(b[2]),), sum(b[2])) for b in batch]),
                           "to go": to_go, "mean": to_go - fit_returns.mean(),
                           "learned": to_go - value(obs)}
            for name, weight in weights.items():
                loss = policy_loss(policy, obs, actions, weight, episodes)
                g = torch.autograd.grad(loss, list(policy.parameters()))
                grads[name].append(torch.cat([part.flatten() for part in g]))
        for name, rows in grads.items():
            rows = torch.stack(rows)
            print(f"{label:13} {name:8} total variance {rows.var(0).sum():.4g}  "
                  f"squared length of the mean {rows.mean(0).pow(2).sum():.4g}")


def compare():
    scores = {}
    for kind in KINDS:
        rate = choose_rate(lambda r, s: test_policy(train(kind, r, s)[0]))
        scores[kind] = [test_policy(train(kind, rate, seed)[0]) for seed in range(5)]
        mean, low, high = seed_range(scores[kind])
        print(f"{kind:8} rate {rate:g}  runs {np.round(scores[kind], 1)}  "
              f"mean {mean:.1f} [{low:.1f}, {high:.1f}]")
    for kind in KINDS[1:]:
        print(f"{kind} against none: p = {permutation_p(scores[kind], scores['none']):.3f}")


if __name__ == "__main__":
    {"exact": exact, "variance": variance, "train": compare}[sys.argv[1]]()
