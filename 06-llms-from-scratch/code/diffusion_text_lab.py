"""Lesson NEW-2: diffusion language models, on a truth small enough to check by hand. There is no network and
no download. `check` was run on a laptop CPU on 25 December 2026.

python code/diffusion_text_lab.py check      # the hand sums of the lesson
python code/diffusion_text_lab.py lab        # every number of passes, with both orders
"""
import argparse
import logging

import numpy as np

log = logging.getLogger(__name__)

# The truth: "I live in [New York | San Francisco], and moved [last spring | this week]".
# The two pairs are independent of each other. Inside a pair, one half decides the other.
PAIRS = [{("New", "York"): 0.6, ("San", "Francisco"): 0.4},
         {("last", "spring"): 0.5, ("this", "week"): 0.5}]
SLOTS = 2 * len(PAIRS)
APART = [0, 2, 1, 3]                 # the first half of each pair, then the second halves


def chances(known):
    """For each slot a dict {word: chance}, given `known`: a list with a word, or None for a blank."""
    options = []
    for slot in range(SLOTS):
        pair, half = divmod(slot, 2)
        partner = known[slot + 1 - 2 * half]
        fits = {words: p for words, p in PAIRS[pair].items() if partner in (None, words[1 - half])}
        total = sum(fits.values())
        options.append({words[half]: p / total for words, p in fits.items()})
    return options


def surest(options, n):
    """The n slots whose best word has the highest chance. `options` is {slot: {word: chance}}. Ties: from the left."""
    return sorted(options, key=lambda slot: (-max(options[slot].values()), slot))[:n]


def draw(option, rng):
    """One word, drawn by its chance. Not simply the largest."""
    u = rng.random()
    for word, p in option.items():
        u -= p
        if u < 0:
            return word
    return word                       # only reached through rounding


def fill(passes, rng, order="surest"):
    """Write all slots in `passes` rounds. When they do not divide evenly, the first rounds take one more."""
    known = [None] * SLOTS
    for i in range(passes):
        n = SLOTS // passes + (i < SLOTS % passes)
        options = chances(known)                                   # one pass: every slot, from the same state
        blank = [slot for slot in APART if known[slot] is None]
        chosen = blank[:n] if order == "apart" else surest({slot: options[slot] for slot in blank}, n)
        for slot in chosen:
            known[slot] = draw(options[slot], rng)
    return tuple(known)


def right_rate(passes, order, tries=20000, seed=0):
    """Share of texts in which both pairs are pairs that exist."""
    rng = np.random.default_rng(seed)
    texts = (fill(passes, rng, order) for _ in range(tries))
    return sum(all(text[2 * i:2 * i + 2] in pair for i, pair in enumerate(PAIRS)) for text in texts) / tries


def masked_loss(probabilities, share, length):
    """`probabilities`: what the model gave the right word at each covered place."""
    return float(-np.log(probabilities).sum() / (share * length))


def block_mask(prompt, block, blocks):
    """True where the row's token may look at the column's token."""
    total = prompt + block * blocks
    mask = np.tril(np.ones((total, total), dtype=bool))
    for start in range(prompt, total, block):
        mask[start:start + block, start:start + block] = True      # both directions inside a block
    return mask


def check():
    assert chances(["New", None, None, None])[1] == {"York": 1.0}
    for passes, order, expected in [(1, "surest", 0.26), (2, "surest", 0.26), (3, "surest", 0.52), (4, "surest", 1.0),
                                    (1, "apart", 0.26), (2, "apart", 1.0)]:
        assert abs(right_rate(passes, order) - expected) < 0.02, (passes, order)
    assert abs(masked_loss([0.5, 0.25, 0.5, 0.125], share=0.5, length=8) - 1.213) < 0.001
    by_hand = [[1, 0, 0, 0, 0, 0],
               [1, 1, 0, 0, 0, 0],
               [1, 1, 1, 1, 0, 0],
               [1, 1, 1, 1, 0, 0],
               [1, 1, 1, 1, 1, 1],
               [1, 1, 1, 1, 1, 1]]
    assert (block_mask(2, 2, 2) == np.array(by_hand, dtype=bool)).all()
    log.info("all checks passed")


def lab(tries, seed):
    log.info("share of right texts, %d tries each", tries)
    log.info("passes   surest    apart")
    for passes in range(1, SLOTS + 1):
        log.info("%6d   %6.3f   %6.3f", passes, *(right_rate(passes, order, tries, seed) for order in ("surest", "apart")))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "lab"])
    parser.add_argument("--tries", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.what == "check":
        check()
    else:
        lab(args.tries, args.seed)
