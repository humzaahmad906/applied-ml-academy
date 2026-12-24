"""Lab for lesson 5.13. `maths` and `table` were run on 25 December 2026, `dqn` was not.

Q-learning with a table on the grid of lesson 5.12, then DQN on CartPole.

    python code/q_learning_lab.py maths     repeat the hand sums of the lesson
    python code/q_learning_lab.py table     Q-learning against the exact answer
    python code/q_learning_lab.py dqn       DQN with and without each part

The dqn command needs: uv pip install torch gymnasium
"""

import argparse
import copy
import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grid_lab import GridWorld, corridor, policy_values, value_iteration


# Part 1. A table

def q_update(q, state, action, reward, next_state, terminated, alpha, gamma):
    """Move one number toward its target. Changes q and returns the TD error."""
    future = 0.0 if terminated else gamma * q[next_state].max()
    error = reward + future - q[state, action]
    q[state, action] += alpha * error
    return error


def epsilon_greedy(values, epsilon, rng):
    """A random action with chance epsilon, else a best one. Ties at random."""
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))
    return int(rng.choice(np.flatnonzero(values == values.max())))


def learn_table(env, steps, epsilon, alpha=None, gamma=0.95, seed=0):
    """Q-learning. With alpha=None the rate of each pair falls with its visits."""
    rng = np.random.default_rng(seed)
    q = np.zeros((env.n_states, env.n_actions))
    visits = np.zeros_like(q)
    state = env.reset()
    for _ in range(steps):
        action = epsilon_greedy(q[state], epsilon, rng)
        next_state, reward, terminated, truncated = env.step(action)
        visits[state, action] += 1
        rate = alpha if alpha is not None else visits[state, action] ** -0.8
        q_update(q, state, action, reward, next_state, terminated, rate, gamma)
        state = env.reset() if terminated or truncated else next_state
    return q


def greedy_table(q):
    """Policy probabilities that share the chance between equally good actions."""
    best = q == q.max(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)


def table(seeds, budgets, gamma=0.95):
    for slip in (0.0, 0.3):
        world = GridWorld(slip=slip)
        starts = [s for s in world.free_states() if s != world.goal]
        best, _ = value_iteration(world, gamma)
        print(f"\nslip {slip}: best possible value {best[starts].mean():.3f}")
        for epsilon, alpha in itertools.product((0.0, 0.1, 1.0), (0.5, None)):
            for steps in budgets:
                reached, wrong = [], []
                for seed in range(seeds):
                    q = learn_table(GridWorld(slip=slip, seed=seed), steps,
                                    epsilon, alpha, gamma, seed=1000 + seed)
                    value = policy_values(world, greedy_table(q), gamma)
                    reached.append(value[starts].mean())
                    wrong.append(np.abs(q.max(axis=1) - best)[starts].max())
                print(f"epsilon {epsilon}  rate {alpha or 'falling':>7}  "
                      f"steps {steps:6}  value {np.mean(reached):.3f} "
                      f"({min(reached):.3f} to {max(reached):.3f})  "
                      f"largest error {np.mean(wrong):.3f}")


# Part 2. A network

class QNet(nn.Module):
    """(B, inputs) -> (B, actions): one value per action."""

    def __init__(self, n_inputs=4, n_actions=2, width=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, n_actions))

    def forward(self, x):
        return self.layers(x)


class ReplayBuffer:
    """The last `capacity` transitions. The oldest is overwritten first."""

    def __init__(self, capacity, n_inputs):
        self.obs = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.added = capacity, 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.added % self.capacity
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i] = action, reward
        self.terminated[i] = terminated
        self.added += 1

    def batch(self, rows, device):
        columns = (self.obs, self.actions, self.rewards, self.next_obs,
                   self.terminated)
        return [torch.from_numpy(column[rows]).to(device) for column in columns]

    def sample(self, size, rng):
        """Row numbers of random transitions."""
        return rng.integers(min(self.added, self.capacity), size=size)

    def latest(self, size):
        """Row numbers of the newest transitions."""
        return np.arange(self.added - size, self.added) % self.capacity


def dqn_targets(q_net, target_net, rewards, next_obs, terminated, gamma, double):
    with torch.no_grad():
        next_values = target_net(next_obs)                          # (B, actions)
        chooser = q_net(next_obs) if double else next_values
        best = chooser.argmax(dim=1, keepdim=True)                  # (B, 1)
        future = next_values.gather(1, best).squeeze(1)             # (B,)
        return rewards + gamma * (1 - terminated) * future


def dqn_loss(q_net, target_net, batch, gamma=0.99, double=False):
    obs, actions, rewards, next_obs, terminated = batch
    predicted = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    targets = dqn_targets(q_net, target_net, rewards, next_obs, terminated,
                          gamma, double)
    return F.smooth_l1_loss(predicted, targets)


VARIANTS = {
    "full": {},
    "no replay": {"replay": False},
    "no target network": {"target": False},
    "double": {"double": True},
    "time limit as end": {"limit_is_end": True},
}


def greedy_action(q_net, obs, device):
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return int(q_net(x).argmax(dim=1).item())


def test_agent(q_net, device, episodes, gamma=0.99, seed=10_000):
    """Greedy play in a separate environment.

    Returns (mean length, mean predicted start value, mean discounted return).
    """
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    lengths, predicted, returns = [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=device)
            predicted.append(q_net(x.unsqueeze(0)).max().item())
        length, total, ended = 0, 0.0, False
        while not ended:
            action = greedy_action(q_net, obs, device)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += gamma ** length * float(reward)
            length += 1
            ended = terminated or truncated
        lengths.append(length)
        returns.append(total)
    env.close()
    return np.mean(lengths), np.mean(predicted), np.mean(returns)


def train_dqn(seed, lr, steps, device, episodes, replay=True, target=True,
              double=False, limit_is_end=False, gamma=0.99, batch_size=64,
              learn_after=1_000, copy_every=500, checks=10):
    """Train one agent. Returns one test_agent result per check."""
    import gymnasium as gym
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make("CartPole-v1")
    q_net = QNet().to(device)
    target_net = copy.deepcopy(q_net) if target else q_net
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity=50_000, n_inputs=4)
    results = []
    obs, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        epsilon = max(0.05, 1.0 - 0.95 * step / (0.2 * steps))
        if rng.random() < epsilon:
            action = int(rng.integers(2))
        else:
            action = greedy_action(q_net, obs, device)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        no_future = terminated or (limit_is_end and truncated)
        buffer.add(obs, action, reward, next_obs, no_future)
        obs = env.reset()[0] if terminated or truncated else next_obs

        if step >= learn_after:
            rows = (buffer.sample(batch_size, rng) if replay
                    else buffer.latest(batch_size))
            loss = dqn_loss(q_net, target_net, buffer.batch(rows, device),
                            gamma, double)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            optimizer.step()
        if target and step % copy_every == 0:
            target_net.load_state_dict(q_net.state_dict())
        if step % (steps // checks) == 0:
            results.append(test_agent(q_net, device, episodes, gamma))
    env.close()
    return np.array(results)


def score(results):
    """The planned score: mean episode length over the last three checks."""
    return results[-3:, 0].mean()


def dqn(quick, device):
    steps, episodes = (6_000, 5) if quick else (50_000, 20)
    tuning_seeds = [100] if quick else [100, 101, 102]
    report_seeds = range(2) if quick else range(5)
    scores = {}
    for name, options in VARIANTS.items():
        # The same three rates for every variant, on seeds that are not reported.
        trials = {lr: np.mean([score(train_dqn(seed, lr, steps, device,
                                               episodes, **options))
                               for seed in tuning_seeds])
                  for lr in (1e-4, 3e-4, 1e-3)}
        lr = max(trials, key=trials.get)
        runs = [train_dqn(seed, lr, steps, device, episodes, **options)
                for seed in report_seeds]
        scores[name] = np.array([score(run) for run in runs])
        predicted, observed = np.mean([run[-1, 1:] for run in runs], axis=0)
        print(f"\n{name} (rate {lr})")
        print("  score per seed:", scores[name].round(1))
        print("  lowest check in the second half, per seed:",
              [round(run[len(run) // 2:, 0].min(), 1) for run in runs])
        print(f"  start value: predicted {predicted:.1f}, observed {observed:.1f}")
        print("  minus full, per seed:", (scores[name] - scores["full"]).round(1))


def maths():
    env = corridor()
    q = np.zeros((env.n_states, env.n_actions))
    for episode in range(1, 4):
        state, ended = env.reset(start=0), False
        while not ended:
            next_state, reward, ended, _ = env.step(3)
            q_update(q, state, 3, reward, next_state, ended, 0.5, 0.9)
            state = next_state
        print(f"after walk {episode}: A, B, C =", q[:3, 3].round(3))

    pairs = list(itertools.product((1, -1), repeat=2))
    print("average of the maximum:", np.mean([max(pair) for pair in pairs]))
    second_opinion = [other[int(np.argmax(first))]
                      for first in pairs for other in pairs]
    print("choose with one, score with the other:", np.mean(second_opinion))

    w = 1.0
    for update in range(1, 4):
        w += 0.5 * (0.9 * 2 * w - w)
        print(f"one-weight example, update {update}: w = {w:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "table", "dqn"])
    parser.add_argument("--quick", action="store_true", help="a short trial run")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if args.command == "maths":
        maths()
    elif args.command == "table":
        table(seeds=2 if args.quick else 5,
              budgets=(1_000,) if args.quick else (1_000, 5_000, 50_000))
    else:
        dqn(args.quick, torch.device(args.device))
