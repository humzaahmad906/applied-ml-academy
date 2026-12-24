"""Our solution for Project 2 (lesson 5.14). Open it after your own world passes the check.

It passed `cart.py check` on 24 December 2026.
"""

from cart import CELLS, CHARGE, CHARGER, SHELF, SIZE, WALLS, Playable
from grid_lab import MOVES, GridWorld, value_iteration


class World(Playable):
    def __init__(self, slip=0.1, full=8, pay_delivery=1.0, pay_empty=-1.0,
                 pay_charge=0.0, seed=0):
        super().__init__(seed=seed)
        self.slip, self.full = slip, full
        self.pay_delivery = pay_delivery
        self.pay_empty = pay_empty
        self.pay_charge = pay_charge
        self.n_states = SIZE * SIZE * (full + 1)

    def encode(self, cell, battery):
        return cell * (self.full + 1) + battery

    def decode(self, state):
        return divmod(state, self.full + 1)

    def free_states(self):
        return [self.encode(cell, battery)
                for cell in CELLS for battery in range(self.full + 1)]

    def transitions(self, state, action):
        """All outcomes as (chance, next state, reward, ended)."""
        cell, battery = self.decode(state)
        if cell == SHELF or battery == 0:
            return [(1.0, state, 0.0, True)]
        if action == CHARGE:
            if cell == CHARGER:
                return [(1.0, self.encode(cell, self.full), self.pay_charge, False)]
            return [(1.0, state, 0.0, False)]
        return [(1 - self.slip, *self.arrive(neighbour(cell, action), battery - 1)),
                (self.slip, *self.arrive(cell, battery - 1))]

    def arrive(self, cell, battery):
        """(next state, reward, ended) after a try to move."""
        state = self.encode(cell, battery)
        if cell == SHELF:
            return state, self.pay_delivery, True
        if battery == 0:
            return state, self.pay_empty, True
        return state, 0.0, False


def neighbour(cell, action):
    """The cell the move aims at. A wall or the edge leaves the cart in place."""
    row, col = divmod(cell, SIZE)
    row, col = row + MOVES[action][0], col + MOVES[action][1]
    if not (0 <= row < SIZE and 0 <= col < SIZE) or (row, col) in WALLS:
        return cell
    return row * SIZE + col


# Two simple rules. The shortest ways come from the plain grid of lesson 5.12.

_, TO_SHELF = value_iteration(GridWorld(walls=WALLS, goal=divmod(SHELF, SIZE)))
_, TO_CHARGER = value_iteration(GridWorld(walls=WALLS, goal=divmod(CHARGER, SIZE)))


def straight(cell, battery):
    return int(TO_SHELF[cell])


def charge_first(cell, battery):
    """In the top row with less than 7 units: go to the charger and fill up."""
    if cell < SIZE and battery < 7:
        return CHARGE if cell == CHARGER else int(TO_CHARGER[cell])
    return int(TO_SHELF[cell])


RULES = {"straight": straight, "charge first": charge_first}


# Step 7: a cart that may ask for help

class HelpWorld(World):
    """Each step costs a little, and a sixth action calls a person and ends the day."""

    n_actions = 6
    pay_step, pay_ask = -0.02, -0.3

    def transitions(self, state, action):
        cell, battery = self.decode(state)
        if cell == SHELF or battery == 0:
            return [(1.0, state, 0.0, True)]
        if action == 5:
            return [(1.0, state, self.pay_ask, True)]
        return [(chance, nxt, reward + self.pay_step, ended)
                for chance, nxt, reward, ended in super().transitions(state, action)]
