"""World models, action chunks and honest robot tests, on toys (lesson 5.44).

What was tried: `sums` and `chunks` were run, and `predict --quick` was run on a CPU with one
seed. The full `predict` lab with five seeds has not been run. Nothing here touches a real
robot, a robot simulator or a trained robot model.

python code/world_model_lab.py sums       # the hand sums of the lesson
python code/world_model_lab.py predict    # predict pixels or features, with a flickering TV
python code/world_model_lab.py chunks     # how long to act before you look again
Add --quick to `predict` for one seed in place of five.
"""
import argparse
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from grid_lab import GridWorld

AHEAD = (1, 2, 5, 10)        # steps at which the imagined state is tested
TV = 100                     # flickering pixels beside the 75 of the grid
UNROLL = 4                   # steps that the model imagines during training


# Part 1: a world model from random play -------------------------------------------------

def play(episodes, length, tv, seed):
    """Random play. Returns pictures (episodes, length + 1, numbers), actions and agent cells.

    A picture is the 5 x 5 grid in three colours, followed by `tv` pixels of pure noise.
    """
    env = GridWorld(max_steps=length + 1, seed=seed)
    rng = np.random.default_rng(seed + 1)
    pictures, actions, cells = [], [], []
    while len(pictures) < episodes:
        env.reset()
        frames, moves, places = [env.render(cell=1).reshape(-1) / 255], [], [env.state]
        while len(moves) < length and not env.finished:
            moves.append(int(rng.integers(env.n_actions)))
            env.step(moves[-1])
            frames.append(env.render(cell=1).reshape(-1) / 255)
            places.append(env.state)
        if len(moves) == length:                       # drop games that reached the goal
            pictures.append(frames)
            actions.append(moves)
            cells.append(places)
    pictures = np.array(pictures, dtype=np.float32)
    noise = rng.integers(0, 2, (*pictures.shape[:2], tv)).astype(np.float32)
    return (torch.tensor(np.concatenate([pictures, noise], axis=2)),
            torch.tensor(np.array(actions)), torch.tensor(np.array(cells)))


class WorldModel(nn.Module):
    """encode: picture to state. imagine: state and action to the next state."""

    def __init__(self, numbers, actions=4, width=128, state=16):
        super().__init__()
        self.actions = actions
        self.encode = nn.Sequential(nn.Linear(numbers, width), nn.ReLU(), nn.Linear(width, state))
        self.step = nn.Sequential(nn.Linear(state + actions, width), nn.ReLU(),
                                  nn.Linear(width, state))
        self.draw = nn.Sequential(nn.Linear(state, width), nn.ReLU(), nn.Linear(width, numbers))

    def imagine(self, state, action):
        choice = F.one_hot(action, self.actions).float()
        return self.step(torch.cat([state, choice], dim=1))


def pixel_loss(model, target, pictures, actions):
    """Draw every picture. Summed over pixels, mean over the batch and the steps."""
    state = model.encode(pictures[:, 0])
    loss = (model.draw(state) - pictures[:, 0]).pow(2).sum(1).mean()
    for k in range(actions.shape[1]):
        state = model.imagine(state, actions[:, k])
        loss = loss + (model.draw(state) - pictures[:, k + 1]).pow(2).sum(1).mean()
    return loss / (actions.shape[1] + 1)


def feature_loss(model, target, pictures, actions):
    """Predict the next states. The targets are trained too, so a constant is a perfect answer."""
    state, loss = model.encode(pictures[:, 0]), 0.0
    for k in range(actions.shape[1]):
        state = model.imagine(state, actions[:, k])
        loss = loss + (state - model.encode(pictures[:, k + 1])).pow(2).mean()
    return loss / actions.shape[1]


def guard(states):
    """Punish numbers that hardly vary over the batch, and numbers that repeat each other."""
    centred = states - states.mean(0)
    spread = F.relu(1 - (centred.var(0) + 1e-4).sqrt()).mean()
    shared = centred.T @ centred / (len(states) - 1)
    shared = shared - torch.diag(torch.diag(shared))
    return spread + 0.1 * shared.pow(2).sum() / len(shared)


def guarded_loss(model, target, pictures, actions):
    """Predict the states of a slow copy that gets no gradient, and add the guard."""
    first, error = model.encode(pictures[:, 0]), 0.0
    state = first
    for k in range(actions.shape[1]):
        state = model.imagine(state, actions[:, k])
        with torch.no_grad():
            answer = target.encode(pictures[:, k + 1])
        error = error + (state - answer).pow(2).mean()
    return error / actions.shape[1] + guard(first)


LOSSES = {"pixels": pixel_loss, "features": feature_loss, "guarded": guarded_loss}


def train_model(kind, pictures, actions, steps, seed, rate=1e-3, slow=0.99):
    """Train on pieces of UNROLL steps, cut at random from the recorded games."""
    torch.manual_seed(seed)
    model = WorldModel(pictures.shape[2])
    target = copy.deepcopy(model).requires_grad_(False)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate)
    for _ in range(steps):
        game = torch.randint(len(pictures), (256, 1))
        start = torch.randint(actions.shape[1] - UNROLL + 1, (256, 1))
        moments = start + torch.arange(UNROLL + 1)
        loss = LOSSES[kind](model, target, pictures[game, moments], actions[game, moments[:, :-1]])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            for old, new in zip(target.parameters(), model.parameters()):
                old.lerp_(new, 1 - slow)
    return model.eval().requires_grad_(False)


def fit_probe(states, cells, steps=500):
    """One linear layer that reads the agent's cell from a frozen state."""
    middle, scale = states.mean(0), states.std(0) + 1e-6
    probe = nn.Linear(states.shape[1], 25)
    optimiser = torch.optim.AdamW(probe.parameters(), lr=0.03)
    for _ in range(steps):
        loss = F.cross_entropy(probe((states - middle) / scale), cells)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return lambda s: probe((s - middle) / scale).argmax(1)


def predict(seeds, steps, episodes):
    length = max(AHEAD)
    for tv in (0, TV):
        print(f"\nTV with {tv} flickering pixels")
        print("  share of test games in which the imagined state still tells the agent's cell")
        print("  steps ahead:    now ", *(f"{k:5d}" for k in AHEAD), "  spread of states")
        for kind in LOSSES:
            rows = []
            for seed in range(seeds):
                pictures, actions, cells = play(episodes, length, tv, seed)
                test = play(episodes // 4, length, tv, seed + 1000)
                middle = pictures.mean((0, 1))               # the same for both: from training
                pictures, test = pictures - middle, (test[0] - middle, *test[1:])
                model = train_model(kind, pictures, actions, steps, seed)
                states = model.encode(pictures).flatten(0, 1)
                read = fit_probe(states, cells.flatten())
                state = model.encode(test[0][:, 0])          # the only picture it may see
                scores = [(read(state) == test[2][:, 0]).float().mean().item()]
                for k in range(1, length + 1):
                    state = model.imagine(state, test[1][:, k - 1])
                    if k in AHEAD:
                        scores.append((read(state) == test[2][:, k]).float().mean().item())
                rows.append(scores + [states.std(0).mean().item()])
            print(f"  {kind:14}", *(f"{v:5.2f}" for v in np.mean(rows, axis=0)))


# Part 2: action chunks --------------------------------------------------------------------

def reach(chunk, thinking, bumps, rng, distance=20.0, limit=60, noise=0.5):
    """Walk to a cup on a line, one unit for each tick. True if the hand gets there in time.

    The policy looks, stands still for `thinking` ticks, then plays `chunk` moves blind.
    At each tick the cup is pushed with chance `bumps`.
    """
    hand, cup, tick = 0.0, distance, 0
    while tick < limit:
        seen = cup - hand
        for part in range(thinking + chunk):
            if rng.random() < bumps:
                cup += rng.choice((-1, 1)) * rng.uniform(4, 10)
            if part >= thinking:
                move = float(np.clip(seen, -1, 1))
                seen -= move
                hand += move + noise * move * rng.normal()
            tick += 1
            if tick >= limit:
                break
        if abs(cup - hand) < 0.75:
            return True
    return False


def chunks(games=2000):
    for thinking in (0, 4):
        for bumps in (0.0, 0.1):
            print(f"\nthinking {thinking} ticks, cup pushed with chance {bumps} per tick")
            for chunk in (1, 2, 5, 10, 20, 40):
                rng = np.random.default_rng(0)
                wins = sum(reach(chunk, thinking, bumps, rng) for _ in range(games))
                low, high = wilson(wins, games)
                print(f"  chunk {chunk:2}: {wins / games:.2f}  ({low:.2f} to {high:.2f})")


# Part 3: counting successes ----------------------------------------------------------------

def wilson(wins, trials, z=1.96):
    """A 95% range for a success rate that also works for few trials."""
    share, extra = wins / trials, z * z / trials
    middle = share + extra / 2
    half = z * math.sqrt(share * (1 - share) / trials + extra / (4 * trials))
    return (middle - half) / (1 + extra), (middle + half) / (1 + extra)


def sign_test(first_only, second_only):
    """Exact two-sided p-value from the layouts on which exactly one of two policies wins."""
    n, small = first_only + second_only, min(first_only, second_only)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(small + 1)) / 2 ** n)


def worst_failure_rate(trials, chance=0.05):
    """No failure seen in `trials`: rates above this would show one with chance 95%."""
    return 1 - chance ** (1 / trials)


def sums():
    print("leaves:", 5000 * 0.25, " cup in the wrong place:", 20 + 20,
          " share of the loss:", 40 / (40 + 5000 * 0.25))
    print("bin width in mm:", 100 / 256)
    print("ten steps in a row at 95%:", 0.95 ** 10)
    for wins in (8, 6):
        print(f"{wins} of 10:", wilson(wins, 10))
    print("7 against 2:", sign_test(7, 2), " 14 against 4:", sign_test(14, 4))
    print("no failure in 20 and in 300:", worst_failure_rate(20), worst_failure_rate(300))


def main():
    parser = argparse.ArgumentParser(description="World models, chunks and honest tests")
    parser.add_argument("command", choices=["sums", "predict", "chunks"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.command == "sums":
        sums()
    elif args.command == "chunks":
        chunks()
    else:
        predict(1 if args.quick else 5, steps=2000, episodes=2000)


if __name__ == "__main__":
    main()
