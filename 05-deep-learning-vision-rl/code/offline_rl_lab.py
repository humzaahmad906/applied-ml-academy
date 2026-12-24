"""Lab for lesson 5.41: learning from recordings, and planning with a tree.

Tried while writing: `sums`, `drift` and `tree` in full, `logs` with up to three seeds. The full `logs`
comparison and `library` have not been run.

    python code/offline_rl_lab.py sums       the hand sums of the lesson
    python code/offline_rl_lab.py drift      cloning an expert, with three ways to collect labels
    python code/offline_rl_lab.py logs       cloning, plain Q-learning and two careful versions
    python code/offline_rl_lab.py tree       tree search on the corridor of lesson 5.12
    python code/offline_rl_lab.py library    a conservative agent from d3rlpy on a recorded log
"""
import math
import sys
from dataclasses import dataclass, field

import numpy as np

from grid_lab import GridWorld, optimal_policy, policy_values, random_policy

GAMMA = 0.95


# ---------- copying an expert ----------

def clone(states, actions, env):
    """Share of each action in each recorded state. Even chances where nothing was recorded."""
    counts = np.zeros((env.n_states, env.n_actions))
    np.add.at(counts, (states, actions), 1)
    seen = counts.sum(1, keepdims=True)
    return np.where(seen > 0, counts / np.maximum(seen, 1), 1 / env.n_actions)


def stumbling(policy, chance):
    """The hand slips: with this chance the move is a random one."""
    return (1 - chance) * policy + chance / policy.shape[1]


def walk(env, policy, steps, rng, start=None):
    """Play for a number of steps. Rows of (state, action, reward, next_state, terminated)."""
    rows, state = [], env.reset(start=start)
    for _ in range(steps):
        action = rng.choice(env.n_actions, p=policy[state])
        new, reward, terminated, truncated = env.step(action)
        rows.append((state, action, reward, new, terminated))
        state = env.reset(start=start) if terminated or truncated else new
    states, actions, rewards, following, ended = map(np.array, zip(*rows))
    return states, actions, rewards, following, ended.astype(bool)


def drift(slip_of_the_hand=0.2, rounds=5, per_round=40, seeds=20):
    """Every method gets the same number of expert labels. Scores are exact values from the start."""
    env = GridWorld(size=8, walls=((3, 3), (3, 4), (4, 3)), goal=(7, 7), max_steps=100)
    expert = optimal_policy(env, GAMMA)
    answer = expert.argmax(1)
    names = ("calm demonstrations", "shaky demonstrations", "DAgger")
    scores = {name: [] for name in names}
    for seed in range(seeds):
        for name in names:
            env.rng = np.random.default_rng(seed)
            rng = np.random.default_rng(1000 + seed)
            states, copy = np.empty(0, dtype=int), expert
            for _ in range(rounds):
                if name == "calm demonstrations":
                    player = expert
                elif name == "shaky demonstrations":
                    player = stumbling(expert, slip_of_the_hand)
                else:                                  # round 1 is the expert, then the copy
                    player = stumbling(copy, slip_of_the_hand)
                visited = walk(env, player, per_round, rng, start=0)[0]
                states = np.append(states, visited)
                copy = clone(states, answer[states], env)
            scores[name].append(policy_values(env, stumbling(copy, slip_of_the_hand), GAMMA)[0])
    best = policy_values(env, stumbling(expert, slip_of_the_hand), GAMMA)[0]
    print(f"{'the expert itself':22} {best:.3f}")
    for name in names:
        s = scores[name]
        print(f"{name:22} {np.mean(s):.3f}  lowest {min(s):.3f}  highest {max(s):.3f}")


# ---------- learning values from a log ----------

def summarise(log, env):
    """Counts, mean rewards and landing chances for each state and action in the log."""
    states, actions, rewards, following, ended = log
    n = np.zeros((env.n_states, env.n_actions))
    reward = np.zeros_like(n)
    landing = np.zeros((env.n_states, env.n_actions, env.n_states))
    np.add.at(n, (states, actions), 1)
    np.add.at(reward, (states, actions), rewards)
    np.add.at(landing, (states[~ended], actions[~ended], following[~ended]), 1)
    many = np.maximum(n, 1)
    return n, reward / many, landing / many[:, :, None]


def plain_q(log, env, guess, sweeps=400):
    """Q-learning on the log until it settles. Actions that were never tried keep their guess."""
    n, reward, landing = summarise(log, env)
    q = guess.copy()
    for _ in range(sweeps):
        q = np.where(n > 0, reward + GAMMA * landing @ q.max(1), guess)
    return q


def seen_only_q(log, env, sweeps=400):
    """The same, but an action that was never tried in a state may not be chosen there."""
    n, reward, landing = summarise(log, env)
    q = np.where(n > 0, 0.0, -np.inf)
    for _ in range(sweeps):
        best = np.where(n.sum(1) > 0, q.max(1), 0.0)
        q = np.where(n > 0, reward + GAMMA * landing @ best, -np.inf)
    return q


def softmax(q):
    e = np.exp(q - q.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def conservative_q(log, env, guess, alpha=0.1, rate=0.2, steps=5_000):
    """Q-learning with the penalty of section 5, by gradient steps on the table."""
    n, reward, landing = summarise(log, env)
    visits = np.maximum(n.sum(1, keepdims=True), 1)
    share = n / visits
    q = guess.copy()
    for _ in range(steps):
        target = reward + GAMMA * landing @ q.max(1)
        pull = share * (q - target)
        push = alpha * (softmax(q) - share)
        q -= rate * np.where(n.sum(1, keepdims=True) > 0, pull + push, 0.0)
    return q


def act_on(q, log, env):
    """The best action by q. Even chances in states that the log never visited."""
    policy = np.eye(env.n_actions)[q.argmax(1)]
    visited = np.isin(np.arange(env.n_states), log[0])
    policy[~visited] = 1 / env.n_actions
    return policy


def logs(seeds=20, sizes=(300, 3_000)):
    env = GridWorld(slip=0.1)
    best = optimal_policy(env, GAMMA)
    starts = [s for s in env.free_states() if s != env.goal]
    recorders = {"nearly perfect": [stumbling(best, 0.05)],
                 "half good, half random": [best, random_policy(env)],
                 "random": [random_policy(env)]}

    def value(policy):
        return policy_values(env, policy, GAMMA)[starts].mean()

    print(f"best possible {value(best):.3f}")
    for recorder, players in recorders.items():
        for size in sizes:
            results = {}
            for seed in range(seeds):
                env.rng, rng = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
                parts = [walk(env, p, size // len(players), rng) for p in players]
                log = tuple(np.concatenate(column) for column in zip(*parts))
                # A network would give some number for an untried action. We draw one.
                guess = rng.random((env.n_states, env.n_actions))
                learned = {"plain Q": plain_q(log, env, guess),
                           "conservative Q": conservative_q(log, env, guess),
                           "seen actions only": seen_only_q(log, env)}
                results.setdefault("clone", []).append((value(clone(log[0], log[1], env)), np.nan))
                visited = [s for s in starts if s in log[0]]
                for name, q in learned.items():
                    policy = act_on(q, log, env)
                    true = policy_values(env, policy, GAMMA)
                    gap = (q.max(1) - true)[visited].mean()
                    results.setdefault(name, []).append((true[starts].mean(), gap))
            print(f"\nrecorded by: {recorder}, {size} steps "
                  f"(recorder's own value {np.mean([value(p) for p in players]):.3f})")
            for name, pairs in results.items():
                true, gap = np.array(pairs).T
                print(f"  {name:18} value {true.mean():.3f}  ({true.min():.3f} to {true.max():.3f})"
                      f"  promised minus true {gap.mean():+.3f}")


# ---------- tree search ----------

@dataclass
class Node:
    prior: float
    visits: int = 0
    total: float = 0.0
    reward: float = 0.0
    state: object = None
    ended: bool = False
    children: dict = field(default_factory=dict)

    def value(self):
        return self.total / self.visits if self.visits else 0.0


def tree_search(state, step, guess, simulations, c=1.0, gamma=1.0, report=None):
    """step(state, action) -> (next, reward, ended). guess(state) -> ({action: prior}, value).

    Returns the root. The most visited child is the move to play.
    """
    root = Node(prior=1.0, state=state)
    priors, value = guess(state)
    root.children = {a: Node(p) for a, p in priors.items()}
    root.visits, root.total = 1, value
    for number in range(1, simulations + 1):
        node, path = root, [root]
        while node.children:                                   # 1. select
            def score(action):
                child = node.children[action]
                bonus = c * child.prior * math.sqrt(node.visits) / (1 + child.visits)
                return child.reward + gamma * child.value() + bonus
            scores = {a: score(a) for a in node.children}
            action = max(scores, key=scores.get)
            if report and node is root:
                report(number, scores, action)
            parent, node = node, node.children[action]
            path.append(node)
        if node.state is None:                                 # 2. expand: one use of the model
            node.state, node.reward, node.ended = step(parent.state, action)
            if not node.ended:
                priors, value = guess(node.state)              # 3. evaluate
                node.children = {a: Node(p) for a, p in priors.items()}
        if node.ended:
            value = 0.0
        for node in reversed(path):                            # 4. back up
            node.visits += 1
            node.total += value
            value = node.reward + gamma * value
    return root


def hand_tree(report=None):
    """The example of section 8: one real choice, then forced moves."""
    values = {"start": 0.0, "L": 0.2, "LL": -0.4, "R": 0.5, "RR": 0.3, "RRR": 0.3}

    def step(state, action):
        return (action if state == "start" else state + action), 0.0, False

    def guess(state):
        priors = {"L": 0.6, "R": 0.4} if state == "start" else {state[0]: 1.0}
        return priors, values.get(state, 0.0)
    return tree_search("start", step, guess, 5, report=report)


def tree():
    """Cells 0 to 5: a prize of 2 at the left end, 10 at the right end, start in cell 1."""
    def step(cell, move):
        cell += move
        return cell, {0: 2.0, 5: 10.0}.get(cell, 0.0), cell in (0, 5)

    def no_idea(cell):
        return {-1: 0.5, 1: 0.5}, 0.0

    def good_guess(cell):
        return {-1: 0.5, 1: 0.5}, 8.0 if cell > 1 else 0.0

    for name, guess, c in (("no idea, c = 1", no_idea, 1.0), ("no idea, c = 10", no_idea, 10.0),
                           ("rough value, c = 1", good_guess, 1.0)):
        for simulations in (5, 20, 50, 100, 500):
            root = tree_search(1, step, guess, simulations, c=c, gamma=0.9)
            left, right = root.children[-1], root.children[1]
            print(f"{name:19} {simulations:4} simulations: visits left {left.visits}, "
                  f"right {right.visits}")


# ---------- the rest ----------

def library():
    """Record a log on CartPole with random pushes, then train without touching the world."""
    import d3rlpy
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    env.action_space.seed(0)
    rows, obs = [], env.reset(seed=0)[0]
    for _ in range(20_000):
        action = env.action_space.sample()
        new, reward, terminated, truncated, _ = env.step(action)
        rows.append((obs, action, reward, terminated, truncated))
        obs = env.reset()[0] if terminated or truncated else new
    rows[-1] = (*rows[-1][:4], not rows[-1][3])                # the recording stops here
    obs, actions, rewards, terminals, timeouts = map(np.array, zip(*rows))
    dataset = d3rlpy.dataset.MDPDataset(obs, actions, rewards.astype(np.float32),
                                        terminals.astype(np.float32), timeouts.astype(np.float32))
    agent = d3rlpy.algos.DiscreteCQLConfig(alpha=1.0, target_update_interval=500).create(device="cpu")
    agent.fit(dataset, n_steps=10_000, n_steps_per_epoch=2_000)
    lengths = []
    for seed in range(50):
        obs, over, steps = env.reset(seed=50_000 + seed)[0], False, 0
        while not over:
            obs, _, terminated, truncated, _ = env.step(int(agent.predict(obs[None])[0]))
            over, steps = terminated or truncated, steps + 1
        lengths.append(steps)
    print("mean episode length on new starts:", np.mean(lengths))


def sums():
    print("still on the road after 100 steps:", 0.99 ** 100)
    q = 1.0                                       # section 4: the untried action promises 1 more
    for _ in range(3):
        q = 0.9 * (q + 1)
        print(f"seen action after a refresh: {q:.3f}")
    q = np.array([[1.0, 3.0]])                    # section 5: action 1 was seen, action 2 was not
    for _ in range(3):
        slope = softmax(q) - np.array([[1.0, 0.0]])
        q = q - 0.5 * slope
        print("softmax", np.round(slope + [[1, 0]], 3), "new values", np.round(q, 2))
    for steps in (10, 30):                        # section 7: errors grow by 1.2 and gain 0.01
        print(f"error after {steps} model steps: {0.01 * (1.2 ** steps - 1) / 0.2:.2f}")

    def report(number, scores, action):
        print(number, {a: round(s, 3) for a, s in scores.items()}, "->", action)
    root = hand_tree(report)
    for name, child in root.children.items():
        print(name, "visits", child.visits, "value", round(child.value(), 3))


if __name__ == "__main__":
    {"sums": sums, "drift": drift, "logs": logs, "tree": tree, "library": library}[sys.argv[1]]()
