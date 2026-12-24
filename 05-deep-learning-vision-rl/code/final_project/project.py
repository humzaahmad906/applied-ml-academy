"""Final project: an agent that sees. The training has not been run yet.

python code/final_project/project.py check                                  # no training
python code/final_project/project.py once --rung pixels --steps 10240       # to see how long a run takes
python code/final_project/project.py tune --rung coords|pixels|named        # three rates, two tuning seeds
python code/final_project/project.py final --rung coords|pixels|named       # five runs with the chosen rate
python code/final_project/project.py test                                   # opens the test pairs, once
python code/final_project/project.py failures --rung coords|pixels|named    # after the test
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from game import (MOVED_WALLS, WALLS, PairEnv, all_pairs, best_move, observe, picture_of,
                  play_pair, random_success, solved, split_pairs, two_way_range)
from ppo_lab import ActorCritic, train_ppo
from training_lab import fit, load_checkpoint, save_checkpoint, set_seed

RUNGS = ("coords", "pixels", "named")
STEPS = 300_000                         # the same for every rung. Change it for all or for none
RATES = (1e-4, 3e-4, 1e-3)
TUNING_SEEDS, FINAL_SEEDS = (100, 101), (0, 1, 2, 3, 4)
RESULTS = Path(__file__).resolve().parent / "results"
TRAIN, VAL, TEST = split_pairs()


# ---------- models ----------

class Encoder(nn.Module):
    """Picture (B, 3, 40, 40) -> features (B, 128). Keeps where things are."""

    def __init__(self):
        super().__init__()
        self.maps = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),      # 20 x 20
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),     # 10 x 10
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU())     # 5 x 5
        self.out = nn.Linear(32 * 5 * 5, 128)

    def forward(self, pictures):
        return torch.relu(self.out(self.maps(pictures).flatten(1)))


class PixelAgent(nn.Module):
    """One encoder, two small heads: the same interface as ActorCritic."""

    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = encoder or Encoder()
        self.actor, self.critic = nn.Linear(128, 4), nn.Linear(128, 1)
        with torch.no_grad():
            self.actor.weight.mul_(0.01)
            self.actor.bias.zero_()

    def forward(self, pictures):
        features = self.encoder(pictures)
        return self.actor(features), self.critic(features).squeeze(-1)


class Namer(nn.Module):
    """Names two cells: output (B, 2, 25), first the agent's cell, then the goal's."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder, self.cells = encoder, nn.Linear(128, 50)

    def forward(self, pictures):
        return self.cells(self.encoder(pictures)).view(-1, 2, 25)


def name_loss(outputs, targets):
    return F.cross_entropy(outputs.reshape(-1, 25), targets.reshape(-1))


def both_right(outputs, targets):
    return (outputs.argmax(-1) == targets).all(1).float().mean().item()


def picture_loader(pairs, shuffle=False):
    pictures = torch.from_numpy(np.stack([picture_of(*pair) for pair in pairs]))
    return DataLoader(TensorDataset(pictures, torch.tensor(pairs)), batch_size=32, shuffle=shuffle)


def train_namer(encoder, only_last_layer, epochs=60):
    """Uses pictures of training pairs. With only_last_layer the encoder does not change."""
    namer = Namer(encoder)
    weights = namer.cells.parameters() if only_last_layer else namer.parameters()
    history = fit(namer, picture_loader(TRAIN, shuffle=True), picture_loader(VAL), name_loss,
                  torch.optim.Adam(weights, lr=1e-3), epochs, torch.device("cpu"),
                  score_fn=both_right)
    return namer, history["val_score"][history["best_epoch"]]


# ---------- training ----------

def view_of(rung):
    return "coords" if rung == "coords" else "pixels"


def train_agent(rung, rate, seed, steps=STEPS):
    set_seed(seed)
    if rung == "coords":
        model = ActorCritic(20, 4)
    elif rung == "pixels":
        model = PixelAgent()
    else:
        namer, right = train_namer(Encoder(), only_last_layer=False)
        print(f"both cells named on {right:.0%} of the validation pictures")
        model = PixelAgent(namer.encoder)
    seen = set()
    history = train_ppo(lambda: PairEnv(TRAIN, view_of(rung), seen), model, steps, seed,
                        rate=rate, gamma=0.95)
    return model, history, seen


def chooser(model, rung, recolour=False):
    """The action with the highest chance."""
    @torch.no_grad()
    def choose(grid):
        x = torch.from_numpy(observe(grid, view_of(rung), recolour))[None]
        return int(model(x)[0].argmax())
    return choose


def successes(choose, pairs, **world):
    return [float(play_pair(choose, pair, **world)[0]) for pair in pairs]


def once(args):
    model, history, _ = train_agent(args.rung, 3e-4, seed=100, steps=args.steps)
    print("KL per round", np.round(history["kl"], 4))
    print("success on validation pairs", np.mean(successes(chooser(model, args.rung), VAL)))


def tune(args):
    scores = {}
    for rate in RATES:
        runs = [np.mean(successes(chooser(train_agent(args.rung, rate, s)[0], args.rung), VAL))
                for s in TUNING_SEEDS]
        scores[rate] = float(np.mean(runs))
        print(args.rung, rate, "validation success", runs)
    RESULTS.mkdir(exist_ok=True)
    best = max(scores, key=scores.get)
    (RESULTS / f"rate_{args.rung}.json").write_text(json.dumps(best))
    print("chosen rate", best)


def final(args):
    rate = json.loads((RESULTS / f"rate_{args.rung}.json").read_text())
    for seed in FINAL_SEEDS:
        model, _, seen = train_agent(args.rung, rate, seed)
        share = sum(pair in seen for pair in TEST) / len(TEST)
        save_checkpoint(RESULTS / f"{args.rung}_{seed}.pt", model,
                        extra={"rate": rate, "test_pairs_passed_through": share})
        print(args.rung, seed, "validation success",
              np.mean(successes(chooser(model, args.rung), VAL)),
              "| test pairs met on the way:", share)


def load_agent(rung, seed):
    model = ActorCritic(20, 4) if rung == "coords" else PixelAgent()
    load_checkpoint(RESULTS / f"{rung}_{seed}.pt", model)
    return model.eval()


# ---------- the test ----------

def test(args):
    path = RESULTS / "test.json"
    if path.exists():
        sys.exit("The test pairs were already opened. New choices need new pairs.")
    agents = {(r, s): load_agent(r, s) for r in RUNGS for s in FINAL_SEEDS}
    both = [p for p in TEST if p in set(all_pairs(MOVED_WALLS))]
    worlds = {"plain": (TEST, {}, False, 1), "slip 0.1": (TEST, {"slip": 0.1}, False, 5),
              "new goal colour": (TEST, {}, True, 1),
              "moved walls": (both, {"walls": MOVED_WALLS}, False, 1)}
    out = {}
    for world, (pairs, change, recolour, repeats) in worlds.items():
        walls, slip = change.get("walls", WALLS), change.get("slip", 0.0)
        floor = np.array([random_success(goal, walls, slip)[start] for start, goal in pairs])
        ceiling = np.mean([successes(best_move, pairs, seed=k, **change) for k in range(repeats)])
        print(f"\n{world}: {len(pairs)} pairs, random {floor.mean():.3f}, ceiling {ceiling:.3f}")
        for rung in RUNGS:
            scores = np.array([np.mean([successes(chooser(agents[rung, s], rung, recolour), pairs,
                                                  seed=k, **change) for k in range(repeats)], axis=0)
                               for s in FINAL_SEEDS])
            out[f"{world}/{rung}"] = scores.tolist()
            print(f"  {rung:7} success {_text(two_way_range(scores))}  "
                  f"above random {_text(two_way_range(scores - floor))}  "
                  f"per run {np.round(scores.mean(1), 2)}")
            if world == "plain":
                print(f"          steps over shortest path, successes only: {extra_steps(agents, rung)}")
    for a, b in (("coords", "pixels"), ("named", "pixels")):
        gap = np.array(out[f"plain/{a}"]) - np.array(out[f"plain/{b}"])
        print(f"{a} minus {b}: {_text(two_way_range(gap))}")
    path.write_text(json.dumps(out))


def _text(row):
    return "{:.3f} [{:.3f}, {:.3f}]".format(*row)


def extra_steps(agents, rung):
    ratios = []
    for seed in FINAL_SEEDS:
        for start, goal in TEST:
            won, trace = play_pair(chooser(agents[rung, seed], rung), (start, goal))
            if won:
                ratios.append(len(trace) / solved(goal)[1][start])
    return f"{np.mean(ratios):.3f}" if ratios else "none"


# ---------- did it fail to see or to act? ----------

def first_bad_step(trace, goal):
    """The first step that does not bring the agent closer to the goal."""
    steps = solved(goal)[1]
    states = [state for state, _ in trace]
    for i, (state, action) in enumerate(trace[:-1]):
        if steps[states[i + 1]] >= steps[state]:
            return state, action
    return trace[-1]


def failures(args):
    if not (RESULTS / "test.json").exists():
        sys.exit("Run the test first.")
    found = []
    for seed in FINAL_SEEDS:
        agent = load_agent(args.rung, seed)
        for pair in TEST:
            won, trace = play_pair(chooser(agent, args.rung), pair)
            if not won:
                found.append((seed, pair, trace))
    print(f"{len(found)} failures in {len(FINAL_SEEDS) * len(TEST)} episodes")
    probes = {}
    for i in np.random.default_rng(0).permutation(len(found))[:10]:
        seed, (start, goal), trace = found[i]
        state, action = first_bad_step(trace, goal)
        line = (f"run {seed}, start {divmod(start, 5)}, goal {divmod(goal, 5)}: first bad step at "
                f"{divmod(state, 5)}, moved {('up', 'down', 'left', 'right')[action]}")
        if args.rung != "coords":
            if seed not in probes:
                set_seed(0)
                probes[seed] = train_namer(copy.deepcopy(load_agent(args.rung, seed).encoder),
                                           only_last_layer=True)
            namer, right = probes[seed]
            with torch.no_grad():
                named = namer(torch.from_numpy(picture_of(state, goal))[None]).argmax(-1)[0].tolist()
            cause = "acting" if named == [state, goal] else "seeing"
            line += f" | probe: {cause} (names {right:.0%} of validation pictures)"
        print(line)


def check(args):
    assert len(all_pairs()) == 462 and len(TRAIN) == 300 and len(VAL) == 62 and len(TEST) == 100
    assert not (set(TRAIN) & set(VAL) or set(TRAIN) & set(TEST) or set(VAL) & set(TEST))
    for walls in (WALLS, MOVED_WALLS):
        assert all(np.isfinite(solved(goal, walls)[1][start]) for start, goal in all_pairs(walls))
    pictures = np.stack([picture_of(*pair) for pair in all_pairs()])
    assert len(np.unique(pictures.reshape(462, -1), axis=0)) == 462
    logits, values = PixelAgent()(torch.from_numpy(pictures[:7]))
    assert logits.shape == (7, 4) and values.shape == (7,)
    won, trace = play_pair(best_move, VAL[0])
    assert won and len(trace) == solved(VAL[0][1])[1][VAL[0][0]]
    print("all checks passed")
    floor = np.mean([random_success(goal)[start] for start, goal in VAL])
    print(f"validation pairs: random agent succeeds on {floor:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = {f.__name__: f for f in (check, once, tune, final, test, failures)}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--rung", choices=RUNGS, default="coords")
    parser.add_argument("--steps", type=int, default=STEPS, help="only for once")
    args = parser.parse_args()
    commands[args.command](args)
