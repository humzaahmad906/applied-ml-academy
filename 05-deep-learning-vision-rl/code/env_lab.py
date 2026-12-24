"""Lab for lesson 5.32: rewards, tests for an environment, and a simulator that is wrong.

    python code/env_lab.py hand       the sums of the lesson, checked
    python code/env_lab.py reward     three ways to pay the cart: the best plan and a learned one
    python code/env_lab.py check      Gymnasium's check and our five tests, on four environments
    python code/env_lab.py gap        plans from wrong simulators, judged on the real floor

On 24 December 2026 `hand`, `reward` and `gap` were run on a CPU to test the code. `check` was
tried only with a small stand-in for Gymnasium, which was not installed there. So our five tests
have run, and Gymnasium's own check has not.
"""
import argparse
import sys
from collections import deque

import numpy as np

from grid_lab import GridWorld, value_iteration
from q_learning_lab import greedy_table, learn_table
from world_model_lab import wilson

try:
    import gymnasium as gym
except ImportError:
    gym = None                                 # only the command `check` needs it

GAMMA = 0.95


# ---------- 1. rewards ----------

def distances(env):
    """Moves to the goal from each cell, by a search that starts at the goal."""
    away = np.full(env.n_states, np.inf)
    away[env.goal] = 0
    queue = deque([env.goal])
    while queue:
        cell = queue.popleft()
        for before in env.free_states():
            if np.isinf(away[before]) and cell in [env._target(before, a) for a in range(4)]:
                away[before] = away[cell] + 1
                queue.append(before)
    return away


class Bonus(GridWorld):
    """GridWorld with extra pay. kind: "none", "closer" or "potential"."""

    def __init__(self, kind="none", bonus=0.2, gamma=GAMMA, **world):
        super().__init__(**world)
        if kind not in ("none", "closer", "potential"):
            raise ValueError(kind)
        self.kind, self.bonus, self.gamma = kind, bonus, gamma
        self.away = distances(self)            # for the goal given at the start: do not move it

    def extra(self, state, new):
        if self.kind == "closer":
            return self.bonus * float(self.away[new] < self.away[state])
        if self.kind == "potential":           # potential = -bonus x distance, so 0 at the goal
            return self.gamma * -self.bonus * self.away[new] + self.bonus * self.away[state]
        return 0.0

    def transitions(self, state, action):
        if state == self.goal:
            return super().transitions(state, action)
        return [(p, new, reward + self.extra(state, new), over)
                for p, new, reward, over in super().transitions(state, action)]


def cells_that_deliver(policy, slip=0.0):
    """How many of the 21 cells reach the shelf in at least 99% of the trips?"""
    world = GridWorld(slip=slip)
    starts = [s for s in world.free_states() if s != world.goal]
    return sum(bool(judge(policy, world, start)["delivered"] > 0.99) for start in starts)


# ---------- 2. a floor with a ramp ----------

class RampGrid(GridWorld):
    """5 x 5 without walls. Below the short way lies a ramp. Falling onto it pays -1 and ends.

    With chance `slip` a move goes sideways, half of the time to each side.
    """

    START = 10                                 # cell (2, 0)

    def __init__(self, slip=0.0, **world):
        super().__init__(walls=(), goal=(2, 4), slip=slip, **world)
        self.ramp = frozenset((16, 17, 18))    # cells (3, 1), (3, 2), (3, 3)

    def reset(self, start=None, goal=None):
        return super().reset(self.START if start is None else start, goal)

    def transitions(self, state, action):
        if state == self.goal or state in self.ramp:
            return [(1.0, state, 0.0, True)]
        sides = (2, 3) if action < 2 else (0, 1)
        outcomes = []
        for chance, move in ((1 - self.slip, action), (self.slip / 2, sides[0]),
                             (self.slip / 2, sides[1])):
            if chance > 0:
                new = self._target(state, move)
                reward = float(new == self.goal) - float(new in self.ramp)
                outcomes.append((chance, new, reward, reward != 0))
        return outcomes


def drive(world, moves, seed=0):
    """Random moves on the floor. Returns a log of (cell aimed at, cell reached)."""
    rng, log = np.random.default_rng(seed), []
    state = world.reset()
    while len(log) < moves:
        action = int(rng.integers(4))
        aim = world._target(state, action)
        new, _, terminated, truncated = world.step(action)
        if aim != state:                       # a push against the edge tells us nothing
            log.append((aim, new))
        state = world.reset() if terminated or truncated else new
    return log


def estimate_slip(log):
    """Share of moves that ended beside their aim, with a 95% range: (share, low, high)."""
    slipped = sum(aim != new for aim, new in log)
    return (slipped / len(log), *wilson(slipped, len(log)))


def plan(slip, gamma=GAMMA):
    """The best policy in a simulator. For a list of slips, each move draws one of them.

    A chance drawn anew for each move is the same as the average chance.
    """
    simulator = RampGrid(slip=float(np.mean(slip)))
    _, actions = value_iteration(simulator, gamma)
    return np.eye(4)[actions]


def judge(policy, real, start=None, gamma=GAMMA, steps=1000):
    """Exact result of a policy, by following the chances and not by playing."""
    here = np.zeros(real.n_states)
    here[RampGrid.START if start is None else start] = 1.0
    out = {"value": 0.0, "delivered": 0.0, "fell": 0.0, "moves": 0.0}
    for t in range(steps):
        out["moves"] += here.sum()
        following = np.zeros(real.n_states)
        for state in np.flatnonzero(here > 1e-15):
            for action in np.flatnonzero(policy[state]):
                for p, new, reward, over in real.transitions(state, action):
                    mass = here[state] * policy[state, action] * p
                    out["value"] += gamma ** t * mass * reward
                    if not over:
                        following[new] += mass
                    elif new == real.goal:
                        out["delivered"] += mass
                    else:
                        out["fell"] += mass
        here = following
    return out


# ---------- 3. the interface, and tests ----------

class CartEnv(gym.Env if gym else object):
    """One of the worlds above as a Gymnasium environment.

    The agent sees row, column and battery. Each move costs one unit. A full battery outlasts the
    time limit, so a healthy cart never runs dry.
    """

    metadata = {"render_modes": []}
    FULL = 60

    def __init__(self, world=None):
        if gym is None:
            raise ImportError("Gymnasium is missing. Install it: uv pip install gymnasium")
        self.world = world or Bonus("potential", 0.1, slip=0.1)
        self.battery, self.over = self.FULL, True
        self.observation_space = gym.spaces.MultiDiscrete(
            [self.world.size, self.world.size, self.FULL + 1])
        self.action_space = gym.spaces.Discrete(4)

    def _look(self):
        return np.array([*divmod(self.world.state, self.world.size), self.battery], dtype=np.int64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.rng = self.np_random        # one source of luck, set by the seed
        self.world.reset(start=(options or {}).get("start"))
        self.battery, self.over = self.FULL, False
        return self._look(), {}

    def step(self, action):
        if self.over:
            raise RuntimeError("the episode is over: call reset()")
        _, reward, terminated, truncated = self.world.step(int(action))
        self.battery -= 1
        if self.battery == 0:                  # a real ending: somebody must carry the cart
            terminated, truncated = True, False
        self.over = terminated or truncated
        return self._look(), float(reward), terminated, truncated, {}


class OldBattery(CartEnv):
    """Bug 1: reset() forgets to charge."""

    def reset(self, *, seed=None, options=None):
        left = self.battery
        super().reset(seed=seed, options=options)
        self.battery = left if left > 0 else self.FULL
        return self._look(), {}


class ClockIsEnd(CartEnv):
    """Bug 2: the time limit is reported as an ending."""

    def step(self, action):
        look, reward, terminated, truncated, info = super().step(action)
        return look, reward, terminated or truncated, False, info


class PaidTwice(CartEnv):
    """Bug 3: one more step after the goal is accepted, and paid again."""

    def reset(self, *, seed=None, options=None):
        self.again = True
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.over and self.again and self.world.state == self.world.goal:
            self.again = False
            return self._look(), 1.0, True, False, {}
        return super().step(action)


def broken(kind):
    return {"battery": OldBattery, "clock": ClockIsEnd, "paid twice": PaidTwice}[kind]()


def rule(env):
    """Written by hand: take a move that brings the cart closer to the shelf."""
    away = env.world.away
    aims = [away[env.world._target(env.world.state, a)] for a in range(4)]
    return int(np.argmin(aims))


def episode(env, choose, **reset):
    """Plays one episode. Returns everything the agent saw, as a list of plain tuples."""
    look, _ = env.reset(**reset)
    seen, over = [tuple(look.tolist())], False
    while not over:
        look, reward, terminated, truncated, _ = env.step(choose(env))
        seen.append((*look.tolist(), reward, terminated, truncated))
        assert env.observation_space.contains(look), f"{look} is outside the observation space"
        over = terminated or truncated
    return seen


def own_tests(make_env, episodes=1000):
    """Five tests for a CartEnv around a Bonus world. Returns {name: "ok" or what went wrong}."""

    def random_agent(seed):
        rng = np.random.default_rng(seed)
        return lambda env: int(rng.integers(4))

    def same_seed():
        env = make_env()
        first, second = (episode(env, random_agent(0), seed=7) for _ in range(2))
        assert first == second, "the same seed and the same actions gave two different episodes"

    def random_play():
        env, choose = make_env(), random_agent(1)
        for i in range(episodes):
            row, col, battery, _, terminated, _ = episode(env, choose, seed=i)[-1]
            real_end = row * env.world.size + col == env.world.goal or battery == 0
            assert terminated == real_end, f"episode {i}: terminated is {terminated} in cell " \
                                           f"({row}, {col}) with battery {battery}"

    def hand_rule():
        env = make_env()
        ends = [episode(env, rule, seed=i)[-1] for i in range(100)]
        won = sum(row * env.world.size + col == env.world.goal for row, col, *_ in ends)
        assert won >= 95, f"a simple rule delivers only {won} of 100"

    def refuses_after_end():
        env = make_env()
        episode(env, rule, seed=0)
        try:
            env.step(0)
        except Exception:                      # any refusal is fine
            return
        raise AssertionError("step() after an ending was accepted")

    def clean_reset():
        env, new = make_env(), make_env()
        episode(env, random_agent(2), seed=3)
        old_look, new_look = env.reset(seed=4)[0].tolist(), new.reset(seed=4)[0].tolist()
        assert old_look == new_look, f"used: {old_look}, new: {new_look}"

    results = {}
    for test in (same_seed, random_play, hand_rule, refuses_after_end, clean_reset):
        try:
            test()
            results[test.__name__] = "ok"
        except AssertionError as problem:
            results[test.__name__] = f"FAILED: {problem}"
    return results


# ---------- commands ----------

def short_way(q, gamma=GAMMA):
    """Value of the short way if three of its moves can end on the ramp, each with chance q."""
    value = gamma ** 3 * (1 - q) ** 3
    return value - q * sum(gamma ** (k + 1) * (1 - q) ** k for k in range(3))


def hand(args):
    def near(a, b, digits=3):
        assert abs(a - b) <= 0.5001 * 10 ** -digits, (a, b)

    near(0.2 * 0.95 / (1 - 0.95 ** 2), 1.949)                      # the dance
    near(0.1 * 0.95 / (1 - 0.95 ** 2), 0.974)
    near(1 / (0.95 / (1 - 0.95 ** 2) - 1), 0.114)                  # the border
    near(0.15 * 0.95 / (1 - 0.95 ** 2), 1.462)

    def shaped(path):                                              # path: distances to the shelf
        return sum(0.95 ** t * (0.95 * -0.1 * b + 0.1 * a)
                   for t, (a, b) in enumerate(zip(path, path[1:])))
    near(shaped([3, 2, 1, 0]), 0.3, 6)
    near(shaped([3, 4, 3, 2, 1, 0]), 0.3, 6)
    near(shaped([3] * 1000), 0.3, 6)                               # a cart that never moves

    for q, value in ((0, 0.857), (0.01, 0.805), (0.02, 0.754), (0.05, 0.606)):
        near(short_way(q), value)
    near(0.95 ** 5, 0.774)
    near(np.mean([short_way(q) for q in (0, 0.01, 0.02, 0.05)]), 0.756)
    near(wilson(10, 40)[0], 0.14, 2)
    near(wilson(10, 40)[1], 0.40, 2)
    near(0.86 ** 20, 0.049)
    near(sum(-2 * 0.95 ** t for t in range(4)) + 0.95 ** 3, -6.562)
    near(-2 + 0.95 * -3, -4.85)
    assert distances(GridWorld()).max() == np.inf and distances(GridWorld())[0] == 8
    print("all sums agree")


def reward(args):
    for slip in (0.0, 0.2):
        print(f"\nslip {slip}. Cells of 21 from which the cart delivers")
        for kind, bonus in (("none", 0), ("closer", 0.1), ("closer", 0.12), ("closer", 0.2),
                            ("potential", 0.1), ("potential", 0.2)):
            world = Bonus(kind, bonus, slip=slip)
            _, actions = value_iteration(world, GAMMA)
            exact = cells_that_deliver(np.eye(4)[actions], slip)
            learned = []
            for seed in range(3):
                q = learn_table(Bonus(kind, bonus, slip=slip, seed=seed), args.steps, 0.1,
                                gamma=GAMMA, seed=1000 + seed, alpha=0.5 if slip == 0 else None)
                learned.append(cells_that_deliver(greedy_table(q), slip))
            print(f"  {kind:9} {bonus:4}: best plan {exact:2}, learned tables {learned}")


def check(args):
    if gym is None:
        sys.exit("Gymnasium is missing. Install it: uv pip install gymnasium")
    from gymnasium.utils.env_checker import check_env
    makers = {"healthy": CartEnv}
    makers.update({kind: (lambda kind=kind: broken(kind))
                   for kind in ("battery", "clock", "paid twice")})
    for name, make in makers.items():
        print(f"\n{name}")
        try:
            check_env(make(), skip_render_check=True)
            print("  Gymnasium's check   ok")
        except Exception as problem:           # it raises several kinds: we want to see them all
            print(f"  Gymnasium's check   FAILED: {problem}")
        for test, result in own_tests(make).items():
            print(f"  {test:19} {result}")


def gap(args):
    real = RampGrid(slip=args.real)
    log = drive(RampGrid(slip=args.real, seed=args.seed), args.moves, args.seed)
    share, low, high = estimate_slip(log)
    print(f"{args.moves} test moves: slip {share:.2f}, range {low:.2f} to {high:.2f}")
    plans = {f"simulator slip {s}": s for s in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6)}
    plans["measured slip"] = share
    plans["random, whole range"] = np.linspace(low, high, 5)
    print(f"{'plan made with':22} {'promised':>8} {'real':>6} {'delivered':>9} "
          f"{'fell':>6} {'moves':>6}")
    for name, slip in plans.items():
        policy = plan(slip)
        promised = judge(policy, RampGrid(slip=float(np.mean(slip))))["value"]
        out = judge(policy, real)
        print(f"{name:22} {promised:8.3f} {out['value']:6.3f} {out['delivered']:9.1%} "
              f"{out['fell']:6.1%} {out['moves']:6.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = {f.__name__: f for f in (hand, reward, check, gap)}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--steps", type=int, default=50_000, help="reward: steps for each table")
    parser.add_argument("--real", type=float, default=0.2, help="gap: slip of the real floor")
    parser.add_argument("--moves", type=int, default=40, help="gap: test moves on the real floor")
    parser.add_argument("--seed", type=int, default=0, help="gap: luck of the test moves")
    args = parser.parse_args()
    commands[args.command](args)
