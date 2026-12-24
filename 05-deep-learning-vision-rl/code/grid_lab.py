"""Lab for lesson 5.12. Both commands were run on 25 December 2026.

A small grid world, value iteration, and a comparison of three agents.
Other lessons import GridWorld and value_iteration from this file.

    python code/grid_lab.py maths       repeat the hand sums of the lesson
    python code/grid_lab.py compare     random, greedy and optimal agents
"""

import argparse

import numpy as np

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))     # 0 up, 1 down, 2 left, 3 right
COLOURS = {"free": (255, 255, 255), "wall": (60, 60, 60),
           "goal": (40, 160, 70), "agent": (30, 90, 210)}


class GridWorld:
    n_actions = 4

    def __init__(self, size=5, walls=((1, 1), (2, 1), (3, 3)), goal=(4, 4),
                 slip=0.0, max_steps=50, seed=0):
        self.size = size
        self.n_states = size * size
        self.walls = frozenset(r * size + c for r, c in walls)
        self.slip = slip
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = None                      # no episode until reset()
        self.steps = 0
        self.finished = True
        self._set_goal(goal[0] * size + goal[1])

    def _set_goal(self, goal):
        if goal not in self.free_states():
            raise ValueError(f"the goal {goal} is not a free cell")
        self.goal = int(goal)

    def free_states(self):
        """Every cell that is not a wall, goal included."""
        return [s for s in range(self.n_states) if s not in self.walls]

    def reset(self, start=None, goal=None):
        if goal is not None:
            self._set_goal(goal)
        allowed = [s for s in self.free_states() if s != self.goal]
        if start is None:
            start = self.rng.choice(allowed)
        elif start not in allowed:
            raise ValueError(f"cannot start in cell {start}")
        self.state, self.steps, self.finished = int(start), 0, False
        return self.state

    def _target(self, state, action):
        """The cell the action aims at. A wall or the edge leaves us in place."""
        row, col = divmod(state, self.size)
        row, col = row + MOVES[action][0], col + MOVES[action][1]
        inside = 0 <= row < self.size and 0 <= col < self.size
        target = row * self.size + col
        return target if inside and target not in self.walls else state

    def transitions(self, state, action):
        """All outcomes as (probability, next_state, reward, terminated)."""
        if state == self.goal:
            return [(1.0, state, 0.0, True)]
        target = self._target(state, action)
        if target == state:
            return [(1.0, state, 0.0, False)]
        at_goal = target == self.goal
        outcomes = [(1.0 - self.slip, target, float(at_goal), at_goal)]
        if self.slip > 0:
            outcomes.append((self.slip, state, 0.0, False))
        return outcomes

    def step(self, action):
        if self.finished:
            raise RuntimeError("call reset() before step()")
        outcomes = self.transitions(self.state, action)
        pick = self.rng.choice(len(outcomes), p=[o[0] for o in outcomes])
        _, self.state, reward, terminated = outcomes[pick]
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        self.finished = terminated or truncated
        return self.state, reward, terminated, truncated

    def render(self, cell=8):
        """The grid as a picture: uint8, (size * cell, size * cell, 3)."""
        small = np.full((self.n_states, 3), COLOURS["free"], dtype=np.uint8)
        for wall in self.walls:
            small[wall] = COLOURS["wall"]
        small[self.goal] = COLOURS["goal"]
        if self.state is not None:
            small[self.state] = COLOURS["agent"]
        small = small.reshape(self.size, self.size, 3)
        return small.repeat(cell, axis=0).repeat(cell, axis=1)


def action_values(env, values, gamma):
    """One Bellman backup: Q(s, a) from the current V. Shape (states, actions)."""
    q = np.zeros((env.n_states, env.n_actions))
    for state in env.free_states():
        for action in range(env.n_actions):
            for prob, nxt, reward, terminated in env.transitions(state, action):
                future = 0.0 if terminated else gamma * values[nxt]
                q[state, action] += prob * (reward + future)
    return q


def value_iteration(env, gamma=0.95, tol=1e-8):
    """Optimal values and greedy actions for the current goal."""
    values = np.zeros(env.n_states)
    while True:
        new_values = action_values(env, values, gamma).max(axis=1)
        change = np.abs(new_values - values).max()
        values = new_values
        if change < tol:
            return values, action_values(env, values, gamma).argmax(axis=1)


def policy_values(env, policy, gamma=0.95, tol=1e-8):
    """V of a fixed policy, given as probabilities of shape (states, actions)."""
    values = np.zeros(env.n_states)
    while True:
        new_values = (policy * action_values(env, values, gamma)).sum(axis=1)
        change = np.abs(new_values - values).max()
        values = new_values
        if change < tol:
            return values


def discounted_return(rewards, gamma):
    total = 0.0
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def corridor(slip=0.0):
    """Cells A, B, C and the goal in one row. The other rows are walls."""
    walls = [(row, col) for row in range(1, 4) for col in range(4)]
    return GridWorld(size=4, walls=walls, goal=(0, 3), slip=slip)


# Three agents. Each maps a state to four action probabilities.

def random_policy(env):
    return np.full((env.n_states, env.n_actions), 1 / env.n_actions)


def greedy_policy(env):
    """Take the best immediate reward. Share the chance between equal actions."""
    rewards = action_values(env, np.zeros(env.n_states), gamma=0.0)
    best = rewards == rewards.max(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)


def optimal_policy(env, gamma):
    _, actions = value_iteration(env, gamma)
    return np.eye(env.n_actions)[actions]


def play(env, policy, starts, rng):
    """One episode per start. Returns success flags and episode lengths."""
    successes, lengths = [], []
    for start in starts:
        state, ended = env.reset(start=start), False
        while not ended:
            action = rng.choice(env.n_actions, p=policy[state])
            state, _, terminated, truncated = env.step(action)
            ended = terminated or truncated
        successes.append(terminated)
        lengths.append(env.steps)
    return np.array(successes), np.array(lengths)


def maths():
    np.set_printoptions(precision=3, suppress=True)
    print("Return of rewards 0, 0, 0, 1:", discounted_return([0, 0, 0, 1], 0.9))
    for name, env, sweeps in (
            ("3 x 3 grid", GridWorld(size=3, walls=(), goal=(2, 2)), 4),
            ("corridor, slip 0.2", corridor(slip=0.2), 3)):
        values = np.zeros(env.n_states)
        for sweep in range(1, sweeps + 1):
            values = action_values(env, values, gamma=0.9).max(axis=1)
            print(f"{name}, sweep {sweep}\n{values.reshape(env.size, -1)}")
        limit, _ = value_iteration(env, gamma=0.9)
        print(f"{name}, limit\n{limit.reshape(env.size, -1)}")

    env = corridor()
    left_or_right = np.tile([0.0, 0.0, 0.5, 0.5], (env.n_states, 1))
    values = policy_values(env, left_or_right, gamma=0.9)
    print("corridor, left or right at random:", values[:3])


def compare(seeds, repeats):
    for slip in (0.0, 0.1, 0.3):
        for gamma in (0.5, 0.95):
            env = GridWorld(slip=slip)
            starts = [s for s in env.free_states() if s != env.goal]
            policies = {"random": random_policy(env), "greedy": greedy_policy(env),
                        "optimal": optimal_policy(env, gamma)}
            print(f"\nslip {slip}, discount {gamma}")
            for name, policy in policies.items():
                exact = policy_values(env, policy, gamma)[starts].mean()
                rates, steps = [], []
                for seed in range(seeds):
                    world = GridWorld(slip=slip, seed=seed)
                    won, length = play(world, policy, starts * repeats,
                                       np.random.default_rng(1000 + seed))
                    rates.append(won.mean())
                    steps.append(length.mean())
                print(f"{name:8} value {exact:.3f}  success {np.mean(rates):.3f} "
                      f"({min(rates):.3f} to {max(rates):.3f})  "
                      f"steps {np.mean(steps):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "compare"])
    parser.add_argument("--quick", action="store_true", help="fewer seeds and episodes")
    args = parser.parse_args()
    if args.command == "maths":
        maths()
    else:
        compare(seeds=2 if args.quick else 5, repeats=2 if args.quick else 20)
