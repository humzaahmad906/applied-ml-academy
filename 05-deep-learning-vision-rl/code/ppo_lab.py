"""PPO in one file, tested on CartPole. Only `sums` has been run (25 December 2026).

python code/ppo_lab.py sums       # the hand sums of the lesson, no training
python code/ppo_lab.py compare    # one step per batch, many steps without a clip, PPO
python code/ppo_lab.py library    # the same settings in Stable-Baselines3
"""
import math
import sys

import numpy as np
import torch
from torch import nn

from pg_lab import choose_rate, mlp, permutation_p, seed_range
from training_lab import set_seed


def compute_gae(rewards, values, next_values, terminated, ended, gamma=0.99, lam=0.95):
    """Advantages, shape (T,) or (T, envs).

    next_values[t] is the value of the state that step t really led to, before any reset.
    terminated: the task is over, so the next value counts as 0.
    ended: the episode stops here for any reason, so the running sum stops too.
    """
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        error = rewards[t] + gamma * next_values[t] * (1 - terminated[t].float()) - values[t]
        running = error + gamma * lam * (1 - ended[t].float()) * running
        advantages[t] = running
    return advantages


def ppo_loss(new_logp, old_logp, advantages, clip=0.2):
    """Minus the clipped objective. clip=math.inf switches the clip off."""
    ratio = torch.exp(new_logp - old_logp)
    limited = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * advantages, limited * advantages).mean()


def approx_kl(new_logp, old_logp):
    """How far the policy has moved, estimated on the actions that were taken."""
    log_ratio = new_logp - old_logp
    return (log_ratio.exp() - 1 - log_ratio).mean()


class ActorCritic(nn.Module):
    """Two separate networks for observations that are a short list of numbers."""

    def __init__(self, inputs, actions):
        super().__init__()
        self.actor, self.critic = mlp(inputs, actions), mlp(inputs, 1)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)      # start close to equal chances
            self.actor[-1].bias.zero_()

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)


def to_tensor(observations, device):
    return torch.as_tensor(np.stack(observations), dtype=torch.float32, device=device)


@torch.no_grad()
def collect(envs, obs, model, n_steps, device):
    """Play n_steps in every environment. Everything returned has shape (n_steps, envs, ...)."""
    keep = {k: [] for k in ("obs", "actions", "logp", "values", "rewards",
                            "next_values", "terminated", "ended")}
    for _ in range(n_steps):
        x = to_tensor(obs, device)
        logits, values = model(x)
        policy = torch.distributions.Categorical(logits=logits)
        actions = policy.sample()
        reached, rewards, terminated, ended = [], [], [], []
        for i, env in enumerate(envs):
            new, reward, term, trunc, _ = env.step(int(actions[i]))
            reached.append(new)                   # the true next state, even at the end
            rewards.append(float(reward))
            terminated.append(bool(term))
            ended.append(bool(term or trunc))
            obs[i] = env.reset()[0] if ended[-1] else new
        row = dict(obs=x, actions=actions, logp=policy.log_prob(actions), values=values,
                   rewards=torch.tensor(rewards, device=device),
                   next_values=model(to_tensor(reached, device))[1],
                   terminated=torch.tensor(terminated, device=device),
                   ended=torch.tensor(ended, device=device))
        for k, v in row.items():
            keep[k].append(v)
    return {k: torch.stack(v) for k, v in keep.items()}


def train_ppo(make_env, model, total_steps, seed, *, rate=3e-4, n_envs=8, n_steps=128,
              epochs=4, batch_size=256, gamma=0.99, lam=0.95, clip=0.2, value_weight=0.5,
              entropy_weight=0.01, max_norm=0.5, target_kl=None, device="cpu"):
    """Trains model in place. make_env() gives an environment with the Gymnasium interface.

    total_steps counts the steps of all environments together.
    """
    set_seed(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate, eps=1e-5)
    envs = [make_env() for _ in range(n_envs)]
    obs = [env.reset(seed=1000 * seed + i)[0] for i, env in enumerate(envs)]
    history = {k: [] for k in ("steps", "reward_per_step", "kl", "clipped", "entropy", "value_loss")}
    size = n_envs * n_steps
    for update in range(total_steps // size):
        data = collect(envs, obs, model, n_steps, device)
        advantages = compute_gae(data["rewards"], data["values"], data["next_values"],
                                 data["terminated"], data["ended"], gamma, lam)
        targets = (advantages + data["values"]).flatten()
        advantages = advantages.flatten()
        x, actions, old_logp = (data[k].flatten(0, 1) for k in ("obs", "actions", "logp"))
        notes = {k: [] for k in ("kl", "clipped", "entropy", "value_loss")}
        stop = False
        for _ in range(epochs):
            for rows in torch.randperm(size, device=device).split(batch_size):
                logits, values = model(x[rows])
                policy = torch.distributions.Categorical(logits=logits)
                new_logp = policy.log_prob(actions[rows])
                with torch.no_grad():
                    kl = approx_kl(new_logp, old_logp[rows]).item()
                    outside = ((new_logp - old_logp[rows]).exp() - 1).abs() > clip
                if target_kl is not None and kl > target_kl:
                    stop = True
                    break
                a = advantages[rows]
                a = (a - a.mean()) / (a.std() + 1e-8)
                value_loss = (values - targets[rows]).pow(2).mean()
                entropy = policy.entropy().mean()
                loss = (ppo_loss(new_logp, old_logp[rows], a, clip)
                        + value_weight * value_loss - entropy_weight * entropy)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                optimizer.step()
                for k, v in (("kl", kl), ("clipped", outside.float().mean().item()),
                             ("entropy", entropy.item()), ("value_loss", value_loss.item())):
                    notes[k].append(v)
            if stop:
                break
        history["steps"].append((update + 1) * size)
        history["reward_per_step"].append(data["rewards"].mean().item())
        for k, v in notes.items():
            history[k].append(float(np.mean(v)))
    return history


@torch.no_grad()
def test_model(make_env, model, episodes=50, seed=50_000, device="cpu"):
    """Mean total reward of the sampling policy on starts that training never used."""
    set_seed(seed)
    env, totals = make_env(), []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, over = 0.0, False
        while not over:
            logits, _ = model(to_tensor([obs], device))
            action = torch.distributions.Categorical(logits=logits).sample().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            over = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


# Same collected steps for all three. Only the use made of each batch differs.
VARIANTS = {
    "one step": dict(epochs=1, batch_size=1024, clip=math.inf),
    "no clip": dict(epochs=10, batch_size=64, clip=math.inf),
    "PPO": dict(epochs=10, batch_size=64, clip=0.2),
}


def cartpole():
    import gymnasium as gym
    return gym.make("CartPole-v1")


def run(name, rate, seed, total_steps=100_000):
    set_seed(seed)                                # before the weights are drawn
    model = ActorCritic(4, 2)
    history = train_ppo(cartpole, model, total_steps, seed, rate=rate, **VARIANTS[name])
    return test_model(cartpole, model), history


def compare():
    scores = {}
    for name in VARIANTS:
        rate = choose_rate(lambda r, s: run(name, r, s)[0])
        runs = [run(name, rate, seed) for seed in range(5)]
        scores[name] = [score for score, _ in runs]
        mean, low, high = seed_range(scores[name])
        print(f"{name:9} rate {rate:g}  runs {np.round(scores[name], 1)}  "
              f"mean {mean:.1f} [{low:.1f}, {high:.1f}]  "
              f"largest KL {max(max(h['kl']) for _, h in runs):.3f}")
    for name in ("one step", "no clip"):
        print(f"PPO against {name}: p = {permutation_p(scores['PPO'], scores[name]):.3f}")


def library():
    """The same task and settings in Stable-Baselines3, for the same five seeds."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy

    def score(rate, seed):
        env = make_vec_env("CartPole-v1", n_envs=8, seed=1000 * seed)
        model = PPO("MlpPolicy", env, learning_rate=rate, n_steps=128, batch_size=64, n_epochs=10,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                    max_grad_norm=0.5, seed=seed, device="cpu")
        model.learn(total_timesteps=100_000)
        test_env = make_vec_env("CartPole-v1", n_envs=1, seed=50_000)
        return evaluate_policy(model, test_env, n_eval_episodes=50, deterministic=False)[0]

    rate = choose_rate(score)
    print("rate", rate, "mean and range", seed_range([score(rate, seed) for seed in range(5)]))


def sums():
    rewards, values = torch.ones(3), torch.tensor([2.0, 1.5, 1.0])
    last = torch.tensor([False, False, True])
    fell = compute_gae(rewards, values, torch.tensor([1.5, 1.0, 0.0]), last, last, 0.9, 0.5)
    cut = compute_gae(rewards, values, torch.tensor([1.5, 1.0, 2.0]),
                      torch.zeros(3, dtype=torch.bool), last, 0.9, 0.5)
    print("the pole fell:", fell, "\nthe clock ran out:", cut)
    for ratio, advantage in ((1.5, 2.0), (1.1, 2.0), (0.5, 2.0), (1.5, -1.0), (0.5, -1.0)):
        r = torch.tensor([ratio], requires_grad=True)
        objective = -ppo_loss(r.log(), torch.zeros(1), torch.tensor([advantage]), 0.2)
        slope, = torch.autograd.grad(objective, r)
        print(f"ratio {ratio}, advantage {advantage}: {objective.item():.2f}, "
              f"slope {slope.item():.2f}")


if __name__ == "__main__":
    {"sums": sums, "compare": compare, "library": library}[sys.argv[1]]()
