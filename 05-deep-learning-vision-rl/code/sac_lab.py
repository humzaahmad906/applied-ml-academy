"""Lab for lesson 5.32: continuous actions, from DDPG to SAC.

Tried while writing: `sums`, and short single runs of SAC, the plain variant and PPO, to see
that the code works. The full comparison and the library command have not been run.

    python code/sac_lab.py sums              # the hand sums of the lesson, no training
    python code/sac_lab.py one               # one SAC run, prints a test score as it learns
    python code/sac_lab.py compare           # twin critics and entropy on and off, then PPO
    python code/sac_lab.py library           # SAC from Stable-Baselines3 on Gymnasium's Pendulum
"""
import copy
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pg_lab import mlp, permutation_p, seed_range
from ppo_lab import compute_gae, ppo_loss
from training_lab import set_seed


class Pendulum:
    """n copies of a pole that must swing up. The equations of Gymnasium's Pendulum-v1.

    An action is a number in [-1, 1] and is multiplied by the largest torque, 2.
    The task never ends by itself. The clock stops all copies after 200 steps.
    """
    obs_size, action_size, max_steps = 3, 1, 200

    def __init__(self, n=1, seed=0):
        self.n, self.rng = n, np.random.default_rng(seed)

    def reset(self):
        self.angle = self.rng.uniform(-np.pi, np.pi, self.n)      # 0 is upright
        self.speed = self.rng.uniform(-1, 1, self.n)
        self.steps = 0
        return self._look()

    def _look(self):
        return np.stack([np.cos(self.angle), np.sin(self.angle), self.speed], 1).astype(np.float32)

    def step(self, action):
        """action (n, 1) -> observation (n, 3), reward (n,), truncated (one flag for all)."""
        torque = 2.0 * np.clip(np.asarray(action)[:, 0], -1, 1)
        angle = (self.angle + np.pi) % (2 * np.pi) - np.pi
        reward = -(angle ** 2 + 0.1 * self.speed ** 2 + 0.001 * torque ** 2)
        self.speed = np.clip(self.speed + (15 * np.sin(self.angle) + 3 * torque) * 0.05, -8, 8)
        self.angle = self.angle + self.speed * 0.05
        self.steps += 1
        return self._look(), reward.astype(np.float32), self.steps >= self.max_steps


def relu_net(inputs, outputs, width=128):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(), nn.Linear(width, outputs))


def log_slope_of_tanh(u):
    """ln(1 - tanh(u)^2), written so that it stays finite for large u."""
    return 2 * (math.log(2) - u - F.softplus(-2 * u))


class SquashedActor(nn.Module):
    """State -> bell curve -> tanh. Returns actions in (-1, 1) and their log-density."""

    def __init__(self, obs_size, action_size):
        super().__init__()
        self.net = relu_net(obs_size, 2 * action_size)

    def forward(self, obs):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        curve = torch.distributions.Normal(mean, log_std.clamp(-20, 2).exp())
        u = curve.rsample()                               # mean + std * noise, slope kept
        logp = (curve.log_prob(u) - log_slope_of_tanh(u)).sum(-1)
        return torch.tanh(u), logp

    def best(self, obs):
        return torch.tanh(self.net(obs).chunk(2, dim=-1)[0])


class PlainActor(nn.Module):
    """State -> one action, no chance involved. The log-density slot is filled with 0."""

    def __init__(self, obs_size, action_size):
        super().__init__()
        self.net = relu_net(obs_size, action_size)

    def forward(self, obs):
        return self.best(obs), torch.zeros(len(obs))

    def best(self, obs):
        return torch.tanh(self.net(obs))


class Critics(nn.Module):
    """One or two networks (state, action) -> value. Output (critics, B)."""

    def __init__(self, obs_size, action_size, count):
        super().__init__()
        self.nets = nn.ModuleList(relu_net(obs_size + action_size, 1) for _ in range(count))

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return torch.stack([net(x).squeeze(-1) for net in self.nets])


class Store:
    """A replay buffer for actions that are lists of numbers."""

    def __init__(self, capacity, obs_size, action_size):
        sizes = (obs_size, action_size, 1, obs_size, 1)   # obs, action, reward, next, terminated
        self.columns = [torch.zeros(capacity, size) for size in sizes]
        self.capacity, self.added = capacity, 0

    def add(self, *step):
        for column, value in zip(self.columns, step):
            column[self.added % self.capacity] = torch.as_tensor(value)
        self.added += 1

    def sample(self, size):
        rows = torch.randint(min(self.added, self.capacity), (size,))
        obs, action, reward, next_obs, terminated = (c[rows] for c in self.columns)
        return obs, action, reward.squeeze(-1), next_obs, terminated.squeeze(-1)


def critic_targets(actor, old_critics, batch, alpha, gamma):
    _, _, reward, next_obs, terminated = batch
    with torch.no_grad():
        next_action, logp = actor(next_obs)               # a fresh action, not a stored one
        value = old_critics(next_obs, next_action).min(0).values - alpha * logp
        return reward + gamma * (1 - terminated) * value


def actor_loss(actor, critics, obs, alpha):
    action, logp = actor(obs)
    return (alpha * logp - critics(obs, action).min(0).values).mean(), logp.detach()


@torch.no_grad()
def move_toward(old, new, tau):
    for a, b in zip(old.parameters(), new.parameters()):
        a.lerp_(b, tau)


@torch.no_grad()
def test(act, episodes=50, seed=50_000):
    """Mean total reward. All episodes run side by side, on starts training never used."""
    env = Pendulum(episodes, seed)
    obs, total, over = env.reset(), 0.0, False
    while not over:
        obs, reward, over = env.step(act(torch.from_numpy(obs)).numpy())
        total += reward.mean()
    return float(total)


def train_sac(seed, steps=20_000, twin=True, entropy=True, rate=1e-3, gamma=0.99, tau=0.005,
              batch_size=128, start=1_000, noise=0.1, report=None):
    """SAC, and with entropy=False a DDPG-like agent with noise added by hand."""
    set_seed(seed)
    env = Pendulum(1, seed)
    sizes = env.obs_size, env.action_size
    actor = (SquashedActor if entropy else PlainActor)(*sizes)
    critics = Critics(*sizes, count=2 if twin else 1)
    old_critics = copy.deepcopy(critics)
    log_alpha = torch.zeros(1, requires_grad=entropy)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=rate)
    critic_opt = torch.optim.Adam(critics.parameters(), lr=rate)
    alpha_opt = torch.optim.Adam([log_alpha], lr=rate)
    target_entropy = -float(env.action_size)
    store = Store(steps, *sizes)

    obs = env.reset()
    for step in range(1, steps + 1):
        if step <= start:
            action = torch.rand(1, env.action_size) * 2 - 1
        else:
            with torch.no_grad():
                action, _ = actor(torch.from_numpy(obs))
                if not entropy:
                    action = (action + noise * torch.randn_like(action)).clamp(-1, 1)
        new, reward, truncated = env.step(action.numpy())
        store.add(obs[0], action[0], reward, new[0], 0.0)     # a cut is not an ending
        obs = env.reset() if truncated else new
        if step <= start:
            continue

        batch = store.sample(batch_size)
        alpha = log_alpha.exp().item() if entropy else 0.0
        target = critic_targets(actor, old_critics, batch, alpha, gamma)
        critic_loss = (critics(batch[0], batch[1]) - target).pow(2).mean(1).sum()
        critic_opt.zero_grad()
        critic_loss.backward()
        critic_opt.step()

        loss, logp = actor_loss(actor, critics, batch[0], alpha)
        actor_opt.zero_grad()
        loss.backward()                   # also fills the critics' gradients; cleared next step
        actor_opt.step()

        if entropy:
            alpha_loss = -(log_alpha * (logp + target_entropy).mean()).sum()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()
        move_toward(old_critics, critics, tau)
        if report and step % report == 0:
            print(f"step {step}  test {test(actor.best):.0f}  alpha {alpha:.3f}  "
                  f"entropy {-logp.mean().item():.2f}")
    return actor, critics


@torch.no_grad()
def value_gap(actor, critics, episodes=50, gamma=0.99, seed=60_000):
    """Predicted value minus the discounted return seen, for the noise-free policy.

    Only starts are scored. The return misses what follows step 200: at most
    0.99^200 = 13% of the size of the value there. SAC's prediction also contains its entropy bonus.
    """
    env = Pendulum(episodes, seed)
    obs = env.reset()
    x = torch.from_numpy(obs)
    predicted = critics(x, actor.best(x)).min(0).values.mean().item()
    seen, over, t = 0.0, False, 0
    while not over:
        obs, reward, over = env.step(actor.best(torch.from_numpy(obs)).numpy())
        seen += gamma ** t * reward.mean()
        t += 1
    return predicted - float(seen)


def train_ppo(seed, steps, rate=1e-3, n_envs=8, n_steps=200, epochs=10, batch_size=64,
              gamma=0.95, lam=0.95):
    """The PPO of lesson 5.31 with a bell curve in place of a softmax."""
    set_seed(seed)
    env = Pendulum(n_envs, seed)
    mean, critic = mlp(env.obs_size, env.action_size), mlp(env.obs_size, 1)
    log_std = nn.Parameter(torch.zeros(env.action_size))
    weights = [*mean.parameters(), *critic.parameters(), log_std]
    optimizer = torch.optim.Adam(weights, lr=rate)
    for _ in range(steps // (n_envs * n_steps)):
        obs, rows = env.reset(), []                       # one full episode in each copy
        for _ in range(n_steps):
            x = torch.from_numpy(obs)
            with torch.no_grad():
                curve = torch.distributions.Normal(mean(x), log_std.exp())
                action = curve.sample()
                obs, reward, truncated = env.step(action.numpy())     # the world clips it
                rows.append((x, action, curve.log_prob(action).sum(-1), critic(x).squeeze(-1),
                             torch.from_numpy(reward) / 10, critic(torch.from_numpy(obs)).squeeze(-1),
                             torch.zeros(n_envs), torch.full((n_envs,), float(truncated))))
        x, action, old_logp, values, reward, next_values, terminated, ended = map(
            torch.stack, zip(*rows))
        advantages = compute_gae(reward, values, next_values, terminated, ended, gamma, lam)
        targets = (advantages + values).flatten()
        x, action = x.flatten(0, 1), action.flatten(0, 1)
        old_logp, advantages = old_logp.flatten(), advantages.flatten()
        for _ in range(epochs):
            for pick in torch.randperm(len(x)).split(batch_size):
                curve = torch.distributions.Normal(mean(x[pick]), log_std.exp())
                a = advantages[pick]
                a = (a - a.mean()) / (a.std() + 1e-8)
                loss = ppo_loss(curve.log_prob(action[pick]).sum(-1), old_logp[pick], a)
                loss = loss + 0.5 * (critic(x[pick]).squeeze(-1) - targets[pick]).pow(2).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(weights, 0.5)
                optimizer.step()
    return lambda obs: mean(obs).clamp(-1, 1)


RATES = (3e-4, 1e-3, 3e-3)


def choose(run):
    """The same three rates for every agent, on two seeds that are not reported."""
    return max(RATES, key=lambda rate: np.mean([run(rate, seed)[0] for seed in (100, 101)]))


def compare(steps=20_000):
    def sac(twin, entropy):
        def run(rate, seed):
            actor, critics = train_sac(seed, steps, twin, entropy, rate)
            return test(actor.best), value_gap(actor, critics)
        return run

    def ppo(times):
        return lambda rate, seed: (test(train_ppo(seed, times * steps, rate)), math.nan)

    agents = {"slope only, one critic": sac(False, False), "slope only, twin": sac(True, False),
              "entropy, one critic": sac(False, True), "SAC": sac(True, True),
              "PPO, same steps": ppo(1), "PPO, 10 x steps": ppo(10)}
    scores = {}
    for name, run in agents.items():
        rate, begin = choose(run), time.perf_counter()
        runs = [run(rate, seed) for seed in range(5)]
        seconds = (time.perf_counter() - begin) / 5
        scores[name] = [score for score, _ in runs]
        mean, low, high = seed_range(scores[name])
        print(f"{name:23} rate {rate:g}  runs {np.round(scores[name])}  "
              f"mean {mean:.0f} [{low:.0f}, {high:.0f}]  "
              f"value gap {np.mean([gap for _, gap in runs]):.1f}  {seconds:.0f} s per run")
    for name in agents:
        if name != "SAC":
            print(f"SAC against {name}: p = {permutation_p(scores['SAC'], scores[name]):.3f}")


def library():
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.monitor import Monitor

    model = SAC("MlpPolicy", gym.make("Pendulum-v1"), learning_rate=1e-3, seed=0, device="cpu")
    model.learn(total_timesteps=20_000)
    test_env = Monitor(gym.make("Pendulum-v1"))
    print(evaluate_policy(model, test_env, n_eval_episodes=50, deterministic=True))


def sums():
    w = torch.zeros(1, requires_grad=True)                # section 2: action = w * s, s = 2
    for _ in range(2):
        value = 1 - (2 * w - 0.3) ** 2
        slope, = torch.autograd.grad(value, w)
        w = (w + 0.1 * slope).detach().requires_grad_()
        print(f"slope {slope.item():.2f}, new weight {w.item():.3f}, action {2 * w.item():.3f}")

    guesses = [(a, b, c, d) for a in (1, -1) for b in (1, -1) for c in (1, -1) for d in (1, -1)]
    picks = [((a, c) if a >= b else (b, d)) for a, b, c, d in guesses]    # chosen by critic 1
    print("optimism: own score", np.mean([p[0] for p in picks]),
          " other critic", np.mean([p[1] for p in picks]),
          " smaller of both", np.mean([min(p) for p in picks]))

    for alpha in (1.0, 0.2):                              # section 4: values 1 and 0
        p = 1 / (1 + math.exp(-1 / alpha))
        entropy = -p * math.log(p) - (1 - p) * math.log(1 - p)
        print(f"alpha {alpha}: chance {p:.4f}, entropy {entropy:.4f}, soft value {p + alpha * entropy:.4f}")

    u = torch.tensor([0.0, 1.0, 10.0])                    # section 5
    raw = torch.distributions.Normal(0.0, 1.0).log_prob(u)
    print("raw log-density", raw, "\ncorrected", raw - log_slope_of_tanh(u),
          "\nnaive form", raw - torch.log(1 - torch.tanh(u) ** 2))
    print("target:", 1 + 0.9 * (min(5.0, 4.0) - 0.5 * -1.2))


if __name__ == "__main__":
    {"sums": sums, "one": lambda: train_sac(0, report=2_000), "compare": compare,
     "library": library}[sys.argv[1]]()
