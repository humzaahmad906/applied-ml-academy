"""Lab for lesson 5-NEW-1: who owns an object? One owner against many, on toy shelves.

    python code/matching_lab.py hand           every sum of the lesson
    python code/matching_lab.py lab            two trainings, three seeds, on a CPU
    python code/matching_lab.py lab --quick    one seed and few steps, only to see that it runs

What was tried: `hand` passes, `lab --quick` was run to see that the code works, and short trainings
with one seed were used to choose the number of steps. The full `lab` has not been run.

Needs numpy and torch. Downloads nothing. Importing this file runs nothing.
"""
import argparse
import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from boxes_lab import nms

CELLS, QUERIES = 64, 8
CUTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


# ---------------------------------------------------------------- the hand sums as functions

def greedy(cost):
    """Take the cheapest free pair again and again. cost[output][object]. Returns pairs and total."""
    cost = np.asarray(cost, dtype=float)
    free, pairs = cost.copy(), []
    for _ in range(min(cost.shape)):
        i, j = np.unravel_index(free.argmin(), free.shape)
        pairs.append((int(i), int(j)))
        free[i, :] = free[:, j] = np.inf
    return pairs, float(sum(cost[p] for p in pairs))


def best_matching(cost):
    """Try every one-to-one matching, keep the cheapest. For at most 8 outputs.

    cost has shape (..., outputs, objects), with no more objects than outputs.
    Returns the output that owns each object (..., objects), and the total cost (...).
    """
    cost = torch.as_tensor(cost, dtype=torch.float32)
    outputs, objects = cost.shape[-2:]
    ways = torch.tensor(list(itertools.permutations(range(outputs), objects)))   # (ways, objects)
    totals = cost[..., ways, torch.arange(objects)].sum(dim=-1)                  # (..., ways)
    total, best = totals.min(dim=-1)
    return ways[best], total


def nms_pair(iou, limit):
    """How many of two boxes are left after NMS, if they overlap this much?"""
    return 1 if iou > limit else 2


def pool_region(feature_map, box, size):
    """Cut a box out of a map (H, W) and bring it to a fixed size. Largest value of each part.

    box is (x1, y1, x2, y2) in cells, size is (rows, columns).
    """
    x1, y1, x2, y2 = box
    return F.adaptive_max_pool2d(feature_map[None, y1:y2, x1:x2], size)[0]


# ---------------------------------------------------------------- shelves

def shelf(n, seed):
    """n rows of 64 cells with 1 to 4 shoes each. Returns rows (n, 64) and a list of (k, 2) tensors.

    A shoe is centre and width, in cells. It shows as a low step over its width with a peak in the
    middle. About half of the shelves hold one close pair: the same width, moved by a quarter of it,
    which is an IoU of 0.6. All other shoes keep their distance.
    """
    rng = np.random.default_rng(seed)
    at = np.arange(CELLS) + 0.5
    rows, truths = np.zeros((n, CELLS), dtype=np.float32), []
    for i in range(n):
        shoes = []
        if rng.random() < 0.5:
            width = rng.uniform(10, 14)
            left = rng.uniform(width / 2, CELLS - width / 2 - width / 4)
            shoes += [(left, width), (left + width / 4, width)]
        wanted = rng.integers(max(1, len(shoes)), 5)
        for _ in range(50):                                   # tries, a full shelf takes no more
            if len(shoes) == wanted:
                break
            width = rng.uniform(10, 14)
            centre = rng.uniform(width / 2, CELLS - width / 2)
            if all(abs(centre - c) > (width + w) / 2 for c, w in shoes):
                shoes.append((centre, width))
        for c, w in shoes:
            rows[i] += 0.3 * (np.abs(at - c) < w / 2) + np.exp(-((at - c) ** 2))
        truths.append(torch.tensor(shoes, dtype=torch.float32))
    rows += rng.normal(0, 0.05, rows.shape)
    return torch.from_numpy(rows), truths


def iou_1d(a, b):
    """IoU of (N, 2) and (M, 2) pieces, each given as centre and width. Returns (N, M)."""
    low = torch.maximum((a[:, 0] - a[:, 1] / 2)[:, None], b[:, 0] - b[:, 1] / 2)
    high = torch.minimum((a[:, 0] + a[:, 1] / 2)[:, None], b[:, 0] + b[:, 1] / 2)
    both = (high - low).clamp(min=0)
    return both / (a[:, 1][:, None] + b[:, 1] - both)


# ---------------------------------------------------------------- the network

class SlotDetector(nn.Module):
    """Rows (B, 64) to (B, 8, 3): for each query a score before the sigmoid, a centre and a width."""

    def __init__(self, width=48, layers=2):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(1, width, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2), nn.ReLU())
        self.place = nn.Parameter(torch.randn(CELLS, width))
        self.queries = nn.Parameter(torch.randn(QUERIES, width))
        layer = nn.TransformerDecoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(width))
        self.head = nn.Linear(width, 3)

    def forward(self, rows):
        cells = self.body(rows[:, None]).transpose(1, 2) + self.place
        queries = self.queries.expand(len(rows), -1, -1)
        out = self.head(self.decoder(queries, cells))         # queries see each other, then the cells
        return torch.stack([out[..., 0], out[..., 1].sigmoid() * CELLS,
                            out[..., 2].sigmoid() * 20], dim=-1)


def owners(outputs, shoes, assign):
    """For shelves with the same number of shoes: which shoe does each query own? -1 is "no object".

    outputs (B, 8, 3), shoes (B, k, 2). Returns (B, 8).
    """
    away = (outputs[:, :, None, 1] - shoes[:, None, :, 0]).abs()       # (B, 8, k), in cells
    cost = 0.5 * away - outputs[..., :1].sigmoid()
    owner = torch.full(outputs.shape[:2], -1)
    if assign == "many":                                      # every query near a shoe is right
        near, which = away.min(dim=-1)
        owner = torch.where(near < 3, which, owner)
    chosen, _ = best_matching(cost)                           # and each shoe has at least one owner
    return owner.scatter(1, chosen, torch.arange(shoes.shape[1]).expand(len(shoes), -1))


def loss_of(outputs, truths, assign):
    total, n_owned = 0.0, 0
    counts = torch.tensor([len(t) for t in truths])
    for k in counts.unique().tolist():
        picks = (counts == k).nonzero()[:, 0]
        out, shoes = outputs[picks], torch.stack([truths[i] for i in picks])
        owner = owners(out.detach(), shoes, assign)
        owned = owner >= 0
        target = shoes.gather(1, owner.clamp(min=0)[..., None].expand(-1, -1, 2))
        total = total + F.binary_cross_entropy_with_logits(out[..., 0], owned.float(), reduction="sum")
        total = total + 0.5 * (out[..., 1:] - target).abs()[owned].sum()
        n_owned += int(owned.sum())
    return total / n_owned


def train(assign, seed, steps=400, batch=32):
    """assign is "one" (the cheapest matching) or "many" (every query near a shoe is right)."""
    torch.manual_seed(seed)
    model = SlotDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    rows, truths = shelf(4000, 100 + seed)
    for _ in range(steps):
        picks = torch.randint(len(rows), (batch,))
        loss = loss_of(model(rows[picks]), [truths[i] for i in picks], assign)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return model.eval()


# ---------------------------------------------------------------- counting

def answers(outputs, cut, nms_limit=None):
    """Outputs of one network to a list of (m, 2) pieces per shelf: those above the cut."""
    found = []
    for one in outputs:
        scores, pieces = one[:, 0].sigmoid(), one[:, 1:]
        keep = scores > cut
        scores, pieces = scores[keep], pieces[keep]
        if nms_limit is not None:                             # as boxes of height 1
            left, right = pieces[:, 0] - pieces[:, 1] / 2, pieces[:, 0] + pieces[:, 1] / 2
            boxes = torch.stack([left, torch.zeros_like(left), right, torch.ones_like(left)], dim=1)
            pieces = pieces[nms(boxes, scores, nms_limit)]
        found.append(pieces)
    return found


def doubles(found, truths):
    """Counts over all shelves. Each answer goes to the shoe that it overlaps most, if IoU >= 0.5.

    Returns the share of answers that are doubles, the share of close pairs with a missed shoe,
    and F1, where a double counts as a wrong answer.
    """
    n_answers = n_shoes = hits = extra = pairs = broken = 0
    for pieces, shoes in zip(found, truths, strict=True):
        seen = torch.zeros(len(shoes), dtype=torch.int64)
        if len(pieces):
            value, which = iou_1d(pieces, shoes).max(dim=1)
            seen = torch.bincount(which[value >= 0.5], minlength=len(shoes))
        n_answers, n_shoes = n_answers + len(pieces), n_shoes + len(shoes)
        hits += int((seen > 0).sum())
        extra += int((seen - 1).clamp(min=0).sum())
        if len(shoes) > 1 and abs(shoes[0, 0] - shoes[1, 0]) < 5:       # the pair comes first
            pairs += 1
            broken += int((seen[:2] == 0).any())
    return extra / max(n_answers, 1), broken / max(pairs, 1), 2 * hits / max(n_answers + n_shoes, 1)


@torch.no_grad()
def lab(quick=False):
    seeds, steps, n = ((1,), 60, 200) if quick else ((1, 2, 3), 400, 1000)
    val, test = shelf(n, 1), shelf(n, 3)
    for assign in ("many", "one"):
        for seed in seeds:
            with torch.enable_grad():
                model = train(assign, seed, steps)
            for limit in (None, 0.5, 0.7):
                on_val = model(val[0])
                cut = max(CUTS, key=lambda c: doubles(answers(on_val, c, limit), val[1])[2])
                double, broken, f1 = doubles(answers(model(test[0]), cut, limit), test[1])
                after = "no NMS " if limit is None else f"NMS {limit}"
                print(f"{assign:5s} seed {seed}  {after}  cut {cut}  doubles {double:.3f}  "
                      f"close pairs with a missed shoe {broken:.3f}  F1 {f1:.3f}")


def hand():
    def check(name, got, want):
        assert np.allclose(got, want), f"{name}: {got}, not {want}"
        print("ok", name)

    check("a quarter of the width apart", iou_1d(torch.tensor([[6.0, 12.0]]), torch.tensor([[9.0, 12.0]])), 0.6)
    check("NMS deletes a boot at 0.5", nms_pair(0.6, 0.5), 1)
    check("and keeps it at 0.7", nms_pair(0.6, 0.7), 2)
    check("guesses of the first stage", 2400 * 9, 21600)
    check("one in", 21600 / 300, 72)
    grid = torch.arange(8 * 14, dtype=torch.float32).reshape(8, 14)
    small = pool_region(grid, (0, 0, 14, 8), (4, 7))
    check("14 x 8 cells become 7 x 4", small.shape, (4, 7))
    check("the first output cell is the largest of 2 x 2", small[0, 0], grid[:2, :2].max())
    check("places at 640", sum((640 // s) ** 2 for s in (8, 16, 32)), 8400)
    check("places at 1,280", sum((1280 // s) ** 2 for s in (8, 16, 32)), 33600)
    check("greedy", greedy([[1, 2], [2, 5]])[1], 6)
    check("best", best_matching([[1, 2], [2, 5]])[1], 4)
    check("exercise 1, greedy", greedy([[1, 3], [2, 2]])[1], 3)
    check("exercise 1, best", best_matching([[1, 3], [2, 2]])[1], 3)
    check("all with all", (128 * 128) ** 2, 268435456)
    check("4 points on 4 maps", 128 * 128 * 16, 262144)
    check("times fewer", 268435456 / 262144, 1024)
    check("exercise 3", 80 / 120, 2 / 3)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("lab").add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    else:
        lab(args.quick)


if __name__ == "__main__":
    main()
