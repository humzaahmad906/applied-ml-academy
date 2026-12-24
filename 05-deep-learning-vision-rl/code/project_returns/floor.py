"""THE TRUE FLOOR IS IN THIS FILE. Doing the project? Do not read on before `desk.py score`.

Lesson 5.46, the agent door: a floor with a ramp, the log of the old cart, and what changes in the
week. desk.py uses this file. On 24 December 2026 `hand` was run, and the whole agent door was
played with several test systems.

    python code/project_returns/floor.py hand      checks the design of the floor, prints no secrets
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env_lab import judge
from grid_lab import GridWorld, value_iteration

GAMMA = 0.95
SIZE = 8
START = 3 * SIZE                                    # cell (3, 0): the desk
SHELVES = {"A": (3, 7), "B": (6, 7), "C": (7, 3)}
RAMP = ((4, 2), (4, 3), (4, 4), (4, 5))
WALLS = ((1, 3), (1, 4))
LONGEST = 60                                        # moves, then somebody fetches the cart
SIDES = {0: (3, 2), 1: (2, 3), 2: (0, 1), 3: (1, 0)}     # move -> (its right side, its left side)

# ---------- the secrets ----------
REAL = {"right": 0.12, "left": 0.03}
MIX = {"A": 0.40, "B": 0.35, "C": 0.25}
FAR_DAY = {"A": 0.20, "B": 0.65, "C": 0.15}
CAUSES = ("wheel", "wax", "shelf")
TRIPS_A_DAY = 100


class Floor(GridWorld):
    """8 x 8 cells. A trip starts at the desk, and ends at the shelf (+1) or on the ramp (-1).

    right, left: the chance that a move ends one cell to that side, seen in the direction of travel.
    blocked: extra cells that cannot be entered, as (row, column).
    """

    def __init__(self, shelf="A", right=0.0, left=0.0, blocked=(), max_steps=LONGEST, seed=0):
        if min(right, left) < 0 or right + left > 1:
            raise ValueError("right and left are chances, together at most 1")
        super().__init__(size=SIZE, walls=(*WALLS, *blocked), goal=SHELVES[shelf],
                         max_steps=max_steps, seed=seed)
        self.right, self.left = right, left
        self.ramp = frozenset(r * SIZE + c for r, c in RAMP)

    def reset(self, start=None, goal=None):
        return super().reset(START if start is None else start, goal)

    def transitions(self, state, action):
        if state == self.goal or state in self.ramp:
            return [(1.0, state, 0.0, True)]
        to_right, to_left = SIDES[action]
        outcomes = []
        for chance, move in ((1 - self.right - self.left, action), (self.right, to_right),
                             (self.left, to_left)):
            if chance > 0:
                new = self._target(state, move)
                reward = float(new == self.goal) - float(new in self.ramp)
                outcomes.append((chance, new, reward, reward != 0))
        return outcomes


def best_moves(**floor):
    """Value iteration for each shelf: {shelf: table of chances (64, 4)}."""
    return {shelf: np.eye(4)[value_iteration(Floor(shelf, **floor), GAMMA)[1]] for shelf in SHELVES}


def exact(plans, **floor):
    """What the plans do on this floor, without luck: {shelf: value, delivered, fell, moves}."""
    return {shelf: judge(plans[shelf], Floor(shelf, **floor), start=START, steps=LONGEST)
            for shelf in SHELVES}


def drive(plans, shelves, rng, **floor):
    """Real trips. A row of zeros in a plan means: stop and call. Returns a list of trips."""
    worlds = {shelf: Floor(shelf, **floor) for shelf in SHELVES}
    drawn_map = Floor()                             # what the cart believes: without any box
    trips = []
    for shelf in shelves:
        world, moves, end = worlds[shelf], [], None
        world.rng = rng
        cell = world.reset()
        while end is None:
            if plans[shelf][cell].sum() == 0:
                end = "called"
                break
            action = int(plans[shelf][cell].argmax())
            new, reward, over, late = world.step(action)
            moves.append((cell, action, drawn_map._target(cell, action), new))
            cell = new
            if over:
                end = "delivered" if reward > 0 else "fell"
            elif late:
                end = "too long"
        trips.append({"shelf": shelf, "end": end, "moves": moves})
    return trips


def draw_shelves(count, rng, mix=MIX):
    return [str(s) for s in rng.choice(list(mix), size=count, p=list(mix.values()))]


def old_log(moves=2000):
    """The old cart took the shortest way on a map without slips."""
    plans, rng, trips = best_moves(), np.random.default_rng(11), []
    while sum(len(t["moves"]) for t in trips) < moves:
        trips += drive(plans, draw_shelves(1, rng), rng, **REAL)
    return trips


# ---------- the week ----------

def schedule(seed, causes):
    """What changes, from which day on, and on which other day something harmless happens."""
    rng = np.random.default_rng([seed, 544])
    cause, day = causes[rng.integers(len(causes))], int(rng.integers(2, 5))
    harmless = int(rng.choice([d for d in range(2, 6) if d != day]))
    return str(cause), day, harmless


def reachable(blocked):
    """Can the desk reach all shelves without the ramp?"""
    world = Floor(blocked=blocked)
    seen, todo = {START}, [START]
    while todo:
        cell = todo.pop()
        for action in range(4):
            new = world._target(cell, action)
            if new not in seen and new not in world.ramp:
                seen.add(new)
                todo.append(new)
    return all(r * SIZE + c in seen for r, c in SHELVES.values())


def busiest_cell(plans):
    """The cell that these plans use most, among those that a box may block."""
    visits, rng = np.zeros(SIZE * SIZE), np.random.default_rng(0)
    for trip in drive(plans, draw_shelves(400, rng), rng, **REAL):
        for cell in {move[3] for move in trip["moves"]}:
            visits[cell] += 1
    closed = {START, *(r * SIZE + c for r, c in (*RAMP, *SHELVES.values()))}
    for cell in np.argsort(-visits):
        if int(cell) not in closed and reachable((divmod(int(cell), SIZE),)):
            return divmod(int(cell), SIZE)


def changed_floor(cause, plans):
    """The floor after the change. `plans`: those in use when the box was put down."""
    if cause == "wheel":
        return {"right": REAL["left"], "left": REAL["right"]}
    if cause == "wax":
        return {side: 2 * chance for side, chance in REAL.items()}
    return {**REAL, "blocked": (busiest_cell(plans),)}


def floor_of_day(seed, day, plans_at_change):
    """(settings for Floor, mix of shelves) on one day of the week."""
    cause, first, harmless = schedule(seed, CAUSES)
    floor = changed_floor(cause, plans_at_change) if day >= first else REAL
    return floor, FAR_DAY if day == harmless else MIX


def hand():
    dry, right_wheels = best_moves(), best_moves(**REAL)
    careful = best_moves(**{side: 2 * chance for side, chance in REAL.items()})
    wheel, wax = (changed_floor(cause, right_wheels) for cause in ("wheel", "wax"))

    def fell(plans, floor):
        return [round(100 * float(r["fell"]), 1) for r in exact(plans, **floor).values()]
    assert fell(dry, REAL) == [42.5, 0.2, 0.2]
    assert fell(right_wheels, REAL) == [0, 0.3, 0.2]
    assert fell(right_wheels, wheel) == [0, 4.3, 2.9]
    assert fell(right_wheels, wax) == [0, 1.2, 0.9] or fell(right_wheels, wax) == [0, 1.2, 0.8]
    assert fell(careful, wheel) == [0, 0, 0]
    assert abs(exact(careful, **REAL)["B"]["value"] - 0.557) < 0.001
    assert abs(exact(right_wheels, **REAL)["B"]["value"] - 0.559) < 0.001
    for action, (right, left) in SIDES.items():                 # going up, right is right
        moves = ((-1, 0), (1, 0), (0, -1), (0, 1))
        (a, b), (c, d) = moves[action], moves[right]
        assert (c, d) == (b, -a) and moves[left] == (-c, -d)
    seen = {schedule(seed, CAUSES)[0] for seed in range(20)}
    assert seen == set(CAUSES)
    assert all(first != harmless for _, first, harmless in (schedule(s, CAUSES) for s in range(200)))
    assert reachable(()) and reachable((busiest_cell(right_wheels),))
    print("The floor is as designed.")


if __name__ == "__main__":
    hand()
