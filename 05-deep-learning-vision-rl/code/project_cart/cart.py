"""Project 2 (lesson 5.14): the cart. Your world goes into my_world.py in this folder.

All commands were tried on a CPU on 24 December 2026 with example_world.py, our own solution.

    python code/project_cart/cart.py hand       the sums of the lesson
    python code/project_cart/cart.py check      are the rules of your world right?
    python code/project_cart/cart.py ceiling    the best that is possible
    python code/project_cart/cart.py rules      a random cart and your simple rules
    python code/project_cart/cart.py learn      a table learns by playing
    python code/project_cart/cart.py show --units 8     the best moves as a map

Options: --world example_world, --class HelpWorld, --pay-charge 0.2, --pay-empty -2.
"""

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grid_lab import GridWorld, action_values, value_iteration

SIZE = 5
WALLS = ((1, 1), (2, 1), (3, 3))
DESK, SHELF, CHARGER = 0, 22, 4                # row * SIZE + column
CELLS = GridWorld(walls=WALLS).free_states()   # the 22 cells without a shelf in the way
CHARGE = 4                                     # actions 0 to 3 are up, down, left, right
NAMES = ("up", "down", "left", "right", "charge")
SIGNS = "^v<>C?"                               # ? is a sixth action, if you add one
START_UNITS = (5, 6, 7, 8)
GAMMA = 0.95


class Playable:
    """Turns transitions(state, action) into a world that can be played."""

    n_actions = 5

    def __init__(self, seed=0, max_steps=60):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.state, self.steps, self.finished = None, 0, True
        self.deliveries = 0                    # counted over all days

    def starts(self):
        """The states in which a day may begin."""
        return [self.encode(DESK, units) for units in START_UNITS]

    def reset(self, start=None):
        self.state = int(self.rng.choice(self.starts()) if start is None else start)
        self.steps, self.finished = 0, False
        return self.state

    def step(self, action):
        if self.finished:
            raise RuntimeError("call reset() before step()")
        outcomes = self.transitions(self.state, action)
        pick = self.rng.choice(len(outcomes), p=[o[0] for o in outcomes])
        _, self.state, reward, terminated = outcomes[pick]
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        self.finished = terminated or truncated
        self.deliveries += terminated and self.decode(self.state)[0] == SHELF
        return self.state, reward, terminated, truncated


# Judging a policy

def one_day(world, policy, start):
    """Exact chances of how a day ends: delivered, empty, other end, still out.

    Follows the chance of being in each state for max_steps steps. No dice.
    """
    here = {start: 1.0}
    delivered = empty = other = 0.0
    for _ in range(world.max_steps):
        after = {}
        for state, chance in here.items():
            for action in np.flatnonzero(policy[state]):
                for prob, nxt, _, ended in world.transitions(state, int(action)):
                    share = chance * policy[state, action] * prob
                    cell, battery = world.decode(nxt)
                    if not ended:
                        after[nxt] = after.get(nxt, 0.0) + share
                    elif cell == SHELF:
                        delivered += share
                    elif battery == 0:
                        empty += share
                    else:
                        other += share
        here = after
    return delivered, empty, other, sum(here.values())


def best_policy(world):
    """Values and best moves. If nothing beats standing still, the cart stands still."""
    values, _ = value_iteration(world, GAMMA)
    q = action_values(world, values, GAMMA)
    q[:, CHARGE] += 1e-9
    return values, np.eye(world.n_actions)[q.argmax(axis=1)]


def rule_policy(world, rule):
    """A rule is a function (cell, battery) -> action."""
    policy = np.zeros((world.n_states, world.n_actions))
    for state in world.free_states():
        policy[state, rule(*world.decode(state))] = 1.0
    return policy


def print_days(world, policy, units, values=None):
    print(f"{'units':>7} {'delivered':>10} {'empty':>7} {'other end':>10} {'still out':>10}"
          + ("  value" if values is not None else ""))
    for battery in units:
        start = world.encode(DESK, battery)
        line = "{:>7} {:>10.3f} {:>7.3f} {:>10.3f} {:>10.3f}".format(
            battery, *one_day(world, policy, start))
        print(line + (f" {values[start]:6.3f}" if values is not None else ""))


# Checking the rules of a world

def expected(world, cell, battery, action, slip, pay):
    """What the text of the lesson says about one state and action."""
    if cell == SHELF or battery == 0:
        return {(cell, battery, 0.0, True): 1.0}
    if action == CHARGE:
        if cell == CHARGER:
            return {(cell, world.full, pay["pay_charge"], False): 1.0}
        return {(cell, battery, 0.0, False): 1.0}
    target = GridWorld(walls=WALLS, goal=divmod(SHELF, SIZE)).transitions(cell, action)[0][1]
    result = {}
    for chance, place in ((1 - slip, target), (slip, cell)):
        if place == SHELF:
            end = (place, battery - 1, pay["pay_delivery"], True)
        elif battery == 1:
            end = (place, 0, pay["pay_empty"], True)
        else:
            end = (place, battery - 1, 0.0, False)
        result[end] = result.get(end, 0.0) + chance
    return {end: chance for end, chance in result.items() if chance > 0}


def find_fault(make_world):
    """The first fault as a sentence, or None. make_world is the class."""
    pay = {"pay_delivery": 1.0, "pay_empty": -1.0, "pay_charge": 0.2}
    for slip in (0.0, 0.1):
        world = make_world(slip=slip, full=8, seed=0, **pay)
        states = list(world.free_states())
        pairs = {(cell, battery) for cell in CELLS for battery in range(9)}
        if len(states) != len(pairs) or {tuple(world.decode(s)) for s in states} != pairs:
            return (f"free_states() must give each of the {len(pairs)} pairs of free cell "
                    f"and battery once. It gives {len(states)} states")
        for state in states:
            cell, battery = world.decode(state)
            if world.encode(cell, battery) != state:
                return f"encode(decode({state})) does not give {state} back"
            if not 0 <= state < world.n_states:
                return f"state {state} is not between 0 and n_states - 1"
            for action in range(5):
                where = (f"slip {slip}, cell {divmod(cell, SIZE)}, battery {battery}, "
                         f"action {NAMES[action]}")
                outcomes = world.transitions(state, action)
                total = sum(o[0] for o in outcomes)
                if not math.isclose(total, 1.0):
                    return f"{where}: the chances add up to {total:.3f}, not 1"
                found = {}
                for prob, nxt, reward, ended in outcomes:
                    new_cell, new_battery = world.decode(nxt)
                    if new_cell not in CELLS:
                        return f"{where}: the cart lands in {divmod(new_cell, SIZE)}, a wall"
                    if new_battery > battery and not (cell == CHARGER and action == CHARGE):
                        return f"{where}: the battery goes up without the charger"
                    if prob > 0:
                        end = (new_cell, new_battery, float(reward), bool(ended))
                        found[end] = found.get(end, 0.0) + prob
                wanted = expected(world, cell, battery, action, slip, pay)
                if found.keys() != wanted.keys() or any(
                        not math.isclose(found[k], wanted[k]) for k in wanted):
                    return (f"{where}\n  yours:  {in_words(found)}"
                            f"\n  wanted: {in_words(wanted)}")
    return None


def in_words(outcomes):
    return "; ".join(f"chance {chance:.2f}: cell {divmod(cell, SIZE)}, battery {battery}, "
                     f"reward {reward:g}, ended {ended}"
                     for (cell, battery, reward, ended), chance in outcomes.items())


# The commands

def ceiling(world):
    values, policy = best_policy(world)
    print_days(world, policy, (4, *START_UNITS), values)


def rules(world, module):
    policies = {"random": np.full((world.n_states, world.n_actions), 1 / world.n_actions)}
    for name, rule in getattr(module, "RULES", {}).items():
        policies[name] = rule_policy(world, rule)
    if len(policies) == 1:
        print("no RULES found in your file: only the random cart is shown")
    for name, policy in policies.items():
        print(f"\n{name}")
        print_days(world, policy, START_UNITS)


def learn(make, budgets, seeds, epsilon):
    from q_learning_lab import greedy_table, learn_table    # this file needs torch
    print("Chance of a delivery, for each number of units at the start")
    print(f"{'steps':>8} {'seed':>5} {'seen':>6}" + "".join(f"{u:>7}" for u in START_UNITS)
          + f"{'empty':>8} {'still out':>10}")
    for steps in budgets:
        for seed in range(seeds):
            world = make(seed=seed)
            q = learn_table(world, steps, epsilon, gamma=GAMMA, seed=1000 + seed)
            days = np.array([one_day(world, greedy_table(q), world.encode(DESK, units))
                             for units in START_UNITS])
            print(f"{steps:>8} {seed:>5} {world.deliveries:>6}"
                  + "".join(f"{d:7.3f}" for d in days[:, 0])
                  + f"{days[:, 1].mean():8.3f} {days[:, 3].mean():10.3f}")


def show(world, units):
    values, policy = best_policy(world)
    print(f"Best moves with {units} units. S shelf, # wall, C charge, . stand still")
    for row in range(SIZE):
        line = []
        for cell in range(row * SIZE, row * SIZE + SIZE):
            if cell not in CELLS:
                line.append("#")
            elif cell == SHELF:
                line.append("S")
            else:
                action = int(policy[world.encode(cell, units)].argmax())
                still = action == CHARGE and cell != CHARGER
                line.append("." if still else SIGNS[action])
        print("  " + " ".join(line))
    print(f"value at the desk: {values[world.encode(DESK, units)]:.3f}")


def hand():
    """The sums of the lesson, and the same numbers from our own world."""
    import example_world
    assert math.isclose(0.2 / (1 - GAMMA), 4)
    straight = 0.9 ** 6
    to_charger = 0.9 ** 5 + 5 * 0.9 ** 4 * 0.1
    to_shelf = 0.9 ** 8 + 8 * 0.9 ** 7 * 0.1 + 28 * 0.9 ** 6 * 0.1 ** 2
    assert round(straight, 2) == 0.53
    assert (round(to_charger, 2), round(to_shelf, 2)) == (0.92, 0.96)
    assert round(to_charger * to_shelf, 2) == 0.88
    assert len(CELLS) * 9 == 198 and len(CELLS) * 21 == 462

    assert find_fault(example_world.World) is None
    world = example_world.World()
    policy = rule_policy(world, example_world.straight)
    assert math.isclose(one_day(world, policy, world.encode(DESK, 6))[0], straight)
    wrong = example_world.World(pay_charge=0.2)
    values, _ = best_policy(wrong)
    assert math.isclose(values[wrong.encode(CHARGER, 8)], 4, abs_tol=1e-6)
    assert math.isclose(0.02 / (1 - GAMMA), 0.4)
    print("All sums of the lesson are right.")


def load(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        folder = Path(__file__).resolve().parent
        raise SystemExit(f"There is no {name}.py in {folder}. Write it first: "
                         "lesson 5.14, section 3, has the skeleton.") from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["hand", "check", "ceiling", "rules",
                                            "learn", "show"])
    parser.add_argument("--world", default="my_world", help="file name without .py")
    parser.add_argument("--class", dest="kind", default="World")
    parser.add_argument("--slip", type=float, default=0.1)
    parser.add_argument("--pay-delivery", type=float, default=1.0)
    parser.add_argument("--pay-empty", type=float, default=-1.0)
    parser.add_argument("--pay-charge", type=float, default=0.0)
    parser.add_argument("--units", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--steps", type=int, nargs="+", default=[5_000, 20_000, 100_000, 300_000])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=0.3)
    args = parser.parse_args()
    if args.command == "hand":
        return hand()

    module = load(args.world)
    kind = getattr(module, args.kind)

    def make(seed=0):
        return kind(slip=args.slip, full=8, pay_delivery=args.pay_delivery,
                    pay_empty=args.pay_empty, pay_charge=args.pay_charge, seed=seed)

    if args.command == "check":
        fault = find_fault(kind)
        if fault:
            raise SystemExit(f"Not yet. The first fault:\n{fault}")
        print("The rules of your world are the rules of the lesson.")
    elif args.command == "ceiling":
        ceiling(make())
    elif args.command == "rules":
        rules(make(), module)
    elif args.command == "learn":
        learn(make, args.steps, args.seeds, args.epsilon)
    else:
        show(make(), args.units)


if __name__ == "__main__":
    main()
