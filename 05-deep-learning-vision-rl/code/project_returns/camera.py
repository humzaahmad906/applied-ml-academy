"""THE TRUE CAMERA IS IN THIS FILE. Doing the project? Do not read on before `desk.py score`.

Lesson 5.44, the vision door: the camera above the desk, its mix of items, and what changes in the
week. desk.py uses this file. On 24 December 2026 `hand` and the whole vision door were run with
the drawn shapes of --toy only. With Fashion-MNIST nothing was run, so nobody has checked there how
much each change hurts.

    python code/project_returns/camera.py hand     checks the design with drawn shapes, no download
"""
import functools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floor import schedule
from vision_use_lab import CLOTHES, change_camera

DAYS, ITEMS = 20, 200                               # days of stored pictures, items a day
EVENING = 16.0                                      # from this hour on

# ---------- the secrets ----------
# class: share at the desk. The catalogue holds the same number of each.
MIX = {"T-shirt": 0.18, "trousers": 0.12, "pullover": 0.10, "dress": 0.12, "coat": 0.06,
       "sandal": 0.05, "shirt": 0.17, "sneaker": 0.06, "bag": 0.04, "ankle boot": 0.10}
TOY_MIX = {"disc": 0.35, "square": 0.30, "plus": 0.20, "cross": 0.15}
WAVE = {False: ("coat", 0.35), True: ("cross", 0.50)}
CAUSES = ("camera", "lamp", "lens")
NOTICED, NOTICED_ALIKE = 0.5, 0.2                   # share of the mistakes that the staff correct
ALIKE = {False: {"T-shirt", "shirt"}, True: {"disc", "square"}}


@functools.lru_cache(maxsize=1)
def load(toy):
    """(catalogue pictures, their labels, desk stock, its labels, names)"""
    if toy:
        from self_supervised_lab import drawn_shapes
        return *drawn_shapes(4000, seed=101), *drawn_shapes(10_000, seed=102), list(TOY_MIX)
    from training_lab import fashion_loaders
    train, _, test = fashion_loaders(seed=0)
    return *train.dataset.tensors, *test.dataset.tensors, CLOTHES


def film(images, rng, light, evening, extra=()):
    """The desk camera. `extra`: changes from change_camera, for all pictures."""
    turned = []
    for picture in images:
        picture = change_camera(picture[None], "turn", float(rng.normal(0, 8)))
        turned.append(change_camera(picture, "shift", int(rng.integers(-3, 4))))
    pictures = torch.cat(turned)
    pictures = pictures * torch.from_numpy(np.where(evening, 0.6, 1.0) * light).float().view(-1, 1, 1, 1)
    for kind, amount in extra:
        pictures = change_camera(pictures, kind, amount)
    pictures = change_camera(pictures, "blur", 0.6)
    return change_camera(pictures, "noise", 0.04, seed=int(rng.integers(2 ** 31)))


def one_day(stock, labels, piles, names, mix, rng, extra=()):
    """Takes the items of one day from the piles. piles: {class number: list of positions}."""
    counts = rng.multinomial(ITEMS, [mix[name] for name in names])
    chosen = []
    for number, count in enumerate(counts):
        chosen += [piles[number].pop() for _ in range(count)]
    chosen = rng.permutation(chosen)
    hours = np.sort(rng.uniform(9, 18, ITEMS))
    pictures = film(stock[chosen], rng, rng.uniform(0.6, 0.75), hours >= EVENING, extra)
    return {"pictures": pictures, "hours": hours, "labels": labels[chosen].numpy()}


def make_piles(labels, names, rng):
    return {n: rng.permutation(np.flatnonzero(labels.numpy() == n)).tolist() for n in range(len(names))}


@functools.lru_cache(maxsize=1)
def stored(toy):
    """The 20 days of stored pictures, and what is left of the stock."""
    _, _, stock, labels, names = load(toy)
    rng = np.random.default_rng(20)
    piles = make_piles(labels, names, rng)
    mix = TOY_MIX if toy else MIX
    days = [one_day(stock, labels, piles, names, mix, rng) for _ in range(DAYS)]
    pool = {"pictures": torch.cat([d["pictures"] for d in days]),
            "hours": np.concatenate([d["hours"] for d in days]),
            "labels": np.concatenate([d["labels"] for d in days]),
            "days": np.repeat(np.arange(1, DAYS + 1), ITEMS)}
    return pool, piles


def change_on(seed, day):
    """What `change_camera` does on this day, on top of the usual camera."""
    cause, first, _ = schedule(seed, CAUSES)
    if day < first:
        return ()
    return {"camera": (("zoom", 0.7), ("darker", 1.4)), "lamp": (("lamp", 0.3),),
            "lens": (("blur", 0.8 + 0.4 * (day - first)),)}[cause]


def week_day(seed, day, toy, change=True):
    """One day of the week. With change=False: the same items, times and noise as if nothing had changed."""
    _, _, stock, labels, names = load(toy)
    left = {n: list(pile) for n, pile in stored(toy)[1].items()}
    order = np.random.default_rng([seed, 77])
    left = {n: order.permutation(pile).tolist() for n, pile in left.items()}
    mix = TOY_MIX if toy else MIX
    wave, share = WAVE[toy]
    rest = (1 - share) / (1 - mix[wave])
    flood = {name: share if name == wave else part * rest for name, part in mix.items()}
    harmless = schedule(seed, CAUSES)[2]
    for d in range(1, day + 1):                     # earlier days first: each item comes once
        extra = change_on(seed, d) if change else ()
        today = one_day(stock, labels, left, names, flood if d == harmless else mix,
                        np.random.default_rng([seed, d]), extra)
    return today


def corrections(answers, truth, seed, day, toy):
    """What people write down: a name for each "not sure", and some of the mistakes."""
    rng = np.random.default_rng([seed, day, 3])
    names = []
    for answer, true in zip(answers, truth):
        chance = NOTICED_ALIKE if {answer, true} <= ALIKE[toy] else NOTICED
        luck = rng.random()
        told = answer == "not sure" or (answer != true and luck < chance)
        names.append(true if told else "")
    return names


def hand():
    pool, piles = stored(True)
    assert pool["pictures"].shape == (4000, 1, 28, 28) and 0 <= pool["pictures"].min()
    assert abs(sum(MIX.values()) - 1) < 1e-9 and abs(sum(TOY_MIX.values()) - 1) < 1e-9
    assert set(MIX) == set(CLOTHES)
    # enough of each class for 20 days, 4 normal days and a wave, with three spreads to spare
    for name, share in MIX.items():
        need = 4800 * share + 200 * (0.35 if name == "coat" else share)
        assert need + 3 * (5000 * share) ** 0.5 < 1000, name
    for seed in range(12):
        cause, first, harmless = schedule(seed, CAUSES)
        for day in (first, harmless):
            normal, real = week_day(seed, day, True, change=False), week_day(seed, day, True)
            assert (normal["labels"] == real["labels"]).all()
            assert torch.equal(normal["pictures"], real["pictures"]) == (day < first)
    assert {schedule(seed, CAUSES)[0] for seed in range(12)} == set(CAUSES)
    told = corrections(["disc", "not sure", "plus"] * 500, ["square", "plus", "plus"] * 500, 0, 1, True)
    assert set(told[1::3]) == {"plus"} and set(told[2::3]) == {""} and 50 < sum(t != "" for t in told[::3]) < 150
    print("The camera is as designed.")


if __name__ == "__main__":
    hand()
