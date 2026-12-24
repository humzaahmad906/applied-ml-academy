"""The task: pairs, pictures, baselines and scores. This file has not been run on a trained agent yet.

Every (start, goal) pair of the 5 x 5 grid belongs to one of three fixed parts.
"""
import functools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grid_lab import GridWorld, value_iteration

WALLS = ((1, 1), (2, 1), (3, 3))
MOVED_WALLS = ((1, 3), (2, 3), (3, 1))
NEW_GOAL_COLOUR = (150, 40, 170)
GAMMA = 0.95


def all_pairs(walls=WALLS):
    free = GridWorld(walls=walls).free_states()
    return [(start, goal) for start in free for goal in free if start != goal]


def split_pairs(seed=0):
    """300 pairs to train on, 62 to choose with, 100 closed until the end."""
    pairs = all_pairs()
    order = np.random.default_rng(seed).permutation(len(pairs))
    pairs = [pairs[i] for i in order]
    return pairs[:300], pairs[300:362], pairs[362:]


def observe(grid, view, recolour=False):
    """What the agent gets: 20 numbers ("coords") or a picture (3, 40, 40) ("pixels")."""
    if view == "coords":
        cells = [*divmod(grid.state, grid.size), *divmod(grid.goal, grid.size)]
        return np.eye(grid.size, dtype=np.float32)[cells].reshape(-1)
    picture = grid.render().copy()
    if recolour and grid.state != grid.goal:
        row, col = divmod(grid.goal, grid.size)
        picture[row * 8:row * 8 + 8, col * 8:col * 8 + 8] = NEW_GOAL_COLOUR
    return picture.transpose(2, 0, 1).astype(np.float32) / 255


def picture_of(start, goal):
    grid = GridWorld(walls=WALLS)
    grid.reset(start=start, goal=goal)
    return observe(grid, "pixels")


class PairEnv:
    """GridWorld with the Gymnasium interface. Each episode draws one of the given pairs."""

    def __init__(self, pairs, view, seen=None):
        self.grid, self.pairs, self.view = GridWorld(walls=WALLS), pairs, view
        self.seen = set() if seen is None else seen
        self.rng = np.random.default_rng(0)

    def _look(self):
        if self.grid.state != self.grid.goal:
            self.seen.add((self.grid.state, self.grid.goal))
        return observe(self.grid, self.view)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        start, goal = self.pairs[self.rng.integers(len(self.pairs))]
        self.grid.reset(start=start, goal=goal)
        return self._look(), {}

    def step(self, action):
        _, reward, terminated, truncated = self.grid.step(action)
        return self._look(), reward, terminated, truncated, {}


# ---------- the floor and the ceiling ----------

@functools.lru_cache(maxsize=None)
def solved(goal, walls=WALLS):
    """Best actions, and the number of steps to the goal from every cell (without slips)."""
    grid = GridWorld(walls=walls, goal=divmod(goal, 5))
    values, actions = value_iteration(grid, gamma=GAMMA)
    steps = np.full(grid.n_states, np.inf)
    reached = values > 0
    steps[reached] = np.round(1 + np.log(values[reached]) / math.log(GAMMA))
    steps[goal] = 0
    return actions, steps


@functools.lru_cache(maxsize=None)
def random_success(goal, walls=WALLS, slip=0.0):
    """Exact chance that four equally likely moves reach the goal within the limit."""
    grid = GridWorld(walls=walls, goal=divmod(goal, 5), slip=slip)
    chance = np.zeros(grid.n_states)
    for _ in range(grid.max_steps):
        chance = np.array([np.mean([sum(p * (1.0 if over else chance[new])
                                        for p, new, _, over in grid.transitions(s, a))
                                    for a in range(4)])
                           if s != goal and s not in grid.walls else 0.0
                           for s in range(grid.n_states)])
    return chance


# ---------- playing and scoring ----------

def play_pair(choose, pair, walls=WALLS, slip=0.0, seed=0):
    """One episode. choose(grid) returns an action. Gives success and the (state, action) list."""
    grid = GridWorld(walls=walls, slip=slip, seed=seed)
    grid.reset(start=pair[0], goal=pair[1])
    trace, over = [], False
    while not over:
        action = choose(grid)
        trace.append((grid.state, action))
        _, _, terminated, truncated = grid.step(action)
        over = terminated or truncated
    return terminated, trace


def best_move(grid):
    walls = tuple(divmod(w, grid.size) for w in sorted(grid.walls))
    return int(solved(grid.goal, walls)[0][grid.state])


def two_way_range(scores, rounds=5000, seed=0):
    """Mean and 95% range for scores of shape (runs, pairs). Redraws runs and pairs."""
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    runs, pairs = scores.shape
    means = [scores[rng.integers(runs, size=runs)][:, rng.integers(pairs, size=pairs)].mean()
             for _ in range(rounds)]
    low, high = np.percentile(means, [2.5, 97.5])
    return scores.mean(), low, high
