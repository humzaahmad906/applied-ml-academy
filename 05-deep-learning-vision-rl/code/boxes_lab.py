"""Lab for lesson 5.22. The torchvision check (--check) has not been run yet.

IoU, non-maximum suppression and average precision from scratch, then an
experiment: change one thing about a made-up detector and see how AP moves.

    python code/boxes_lab.py            hand sums, then the experiment
    python code/boxes_lab.py --check    compare iou_matrix and nms with torchvision

Boxes are always (x1, y1, x2, y2). Importing this file runs nothing.
"""
import argparse

import numpy as np
import torch

COCO_THRESHOLDS = tuple(0.5 + 0.05 * i for i in range(10))


def iou_matrix(a, b):
    """IoU of every box in a (N, 4) with every box in b (M, 4). Returns (N, M)."""
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(dim=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(dim=1)
    return overlap / (area_a[:, None] + area_b[None, :] - overlap)


def nms(boxes, scores, iou_threshold=0.5):
    """Positions of the boxes to keep, best score first."""
    order = scores.argsort(descending=True, stable=True)
    keep = []
    while len(order) > 0:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = iou_matrix(boxes[best][None], boxes[rest])[0]
        order = rest[overlap <= iou_threshold]
    return torch.tensor(keep, dtype=torch.int64)


def match(boxes, scores, truth, iou_threshold=0.5):
    """For ONE image and ONE class: is each box a hit? Returns bools in the order given."""
    hits = torch.zeros(len(boxes), dtype=torch.bool)
    if len(boxes) == 0 or len(truth) == 0:
        return hits
    overlap = iou_matrix(boxes, truth)
    for i in scores.argsort(descending=True, stable=True):
        value, j = overlap[i].max(dim=0)
        if value >= iou_threshold:
            hits[i] = True
            overlap[:, j] = -1.0          # this object is taken
    return hits


def average_precision(scores, hits, n_truth, points=101):
    """AP of one class at one IoU threshold, over all images together.

    points=101 is the COCO rule. points=None gives the exact area.
    """
    if n_truth == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(hits, dtype=bool)[order]
    if len(hits) == 0:
        return 0.0
    found = np.cumsum(hits)
    precision = found / np.arange(1, len(hits) + 1)
    recall = found / n_truth
    envelope = np.maximum.accumulate(precision[::-1])[::-1]   # best precision from here on
    if points is None:
        return float(envelope[hits].sum() / n_truth)
    where = np.searchsorted(recall, np.linspace(0, 1, points), side="left")
    padded = np.append(envelope, 0.0)                         # recall never reached: 0
    return float(padded[where].mean())


def collect(predictions, truths, num_classes, thresholds=COCO_THRESHOLDS):
    """Match every image once, so that AP can be worked out again and again.

    predictions: one dict per image with boxes (N, 4), scores (N,), labels (N,)
    truths:      one dict per image with boxes (M, 4), labels (M,)
    """
    records = []
    for pred, truth in zip(predictions, truths, strict=True):
        image = []
        for c in range(num_classes):
            mine = pred["labels"] == c
            boxes, scores = pred["boxes"][mine], pred["scores"][mine]
            real = truth["boxes"][truth["labels"] == c]
            hits = [match(boxes, scores, real, t).numpy() for t in thresholds]
            image.append((scores.numpy(), np.stack(hits), len(real)))
        records.append(image)
    return records


def mean_ap(records, picks=None):
    """AP for each class and threshold, shape (classes, thresholds). nan: class not present.

    picks: image numbers to use, repeats allowed (for the bootstrap).
    """
    picks = range(len(records)) if picks is None else picks
    n_classes, n_thresholds = len(records[0]), len(records[0][0][1])
    table = np.full((n_classes, n_thresholds), np.nan)
    for c in range(n_classes):
        rows = [records[i][c] for i in picks]
        scores = np.concatenate([r[0] for r in rows])
        hits = np.concatenate([r[1] for r in rows], axis=1)
        n_truth = sum(r[2] for r in rows)
        for t in range(n_thresholds):
            table[c, t] = average_precision(scores, hits[t], n_truth)
    return table


# ---------------------------------------------------------------- the experiment

def made_up_detector(n_images=200, seed=0):
    """Real boxes, and the boxes of a pretend detector. At most one object per quarter."""
    rng = np.random.default_rng(seed)
    truths, predictions = [], []
    for _ in range(n_images):
        real, boxes, logits = [], [], []
        for q in rng.permutation(4)[:rng.integers(1, 5)]:
            w, h = rng.uniform(15, 40, size=2)
            x = 50 * (q % 2) + rng.uniform(0, 50 - w)
            y = 50 * (q // 2) + rng.uniform(0, 50 - h)
            real.append([x, y, x + w, y + h])
            if rng.random() < 0.85:                               # 15% are never found
                boxes.append(np.array(real[-1]) + rng.normal(0, 2, size=4))
                logits.append(rng.normal(1.5))
        if rng.random() < 0.5:                                    # a box with nothing in it
            x, y = rng.uniform(0, 70, size=2)
            boxes.append(np.array([x, y, x + 25, y + 25]))
            logits.append(rng.normal(-0.5))
        truths.append(as_tensors(real))
        predictions.append(as_tensors(boxes, torch.tensor(logits, dtype=torch.float32).sigmoid()))
    return predictions, truths


def as_tensors(boxes, scores=None):
    out = {"boxes": torch.tensor(np.array(boxes), dtype=torch.float32).reshape(-1, 4),
           "labels": torch.zeros(len(boxes), dtype=torch.int64)}
    if scores is not None:
        out["scores"] = scores
    return out


def change(predictions, name, seed=0):
    """Return a copy of the predictions with one thing changed."""
    gen = torch.Generator().manual_seed(seed)
    middle = torch.cat([p["scores"] for p in predictions]).median()
    out = []
    for p in predictions:
        boxes, scores = p["boxes"], p["scores"]
        if name == "halve every score":
            scores = scores / 2
        elif name == "copies, scored last":
            boxes, scores = boxes.repeat(2, 1), torch.cat([scores, scores - 1])
        elif name == "copies, scored next to the original":
            boxes, scores = boxes.repeat(2, 1), torch.cat([scores, scores - 1e-6])
        elif name == "copies, then NMS at 0.5":
            boxes, scores = boxes.repeat(2, 1), torch.cat([scores, scores - 1e-6])
            keep = nms(boxes, scores, 0.5)
            boxes, scores = boxes[keep], scores[keep]
        elif name == "move every box 4 pixels right":
            boxes = boxes + torch.tensor([4.0, 0.0, 4.0, 0.0])
        elif name == "drop the lower half by score":
            boxes, scores = boxes[scores >= middle], scores[scores >= middle]
        elif name == "random scores":
            scores = torch.rand(len(scores), generator=gen)
        elif name == "one sure but empty box per image":
            boxes = torch.cat([boxes, torch.tensor([[200.0, 200.0, 220.0, 220.0]])])
            scores = torch.cat([scores, torch.ones(1)])
        elif name != "nothing":
            raise ValueError(f"unknown change: {name}")
        out.append({"boxes": boxes, "scores": scores,
                    "labels": torch.zeros(len(boxes), dtype=torch.int64)})
    return out


CHANGES = ("nothing", "halve every score", "copies, scored last",
           "copies, scored next to the original", "copies, then NMS at 0.5",
           "move every box 4 pixels right", "drop the lower half by score",
           "random scores", "one sure but empty box per image")


def experiment():
    predictions, truths = made_up_detector()
    print(f"{'change':38s}{'AP50':>8s}{'AP75':>8s}{'AP50-95':>9s}")
    for name in CHANGES:
        ap = mean_ap(collect(change(predictions, name), truths, num_classes=1))[0]
        print(f"{name:38s}{ap[0]:8.3f}{ap[5]:8.3f}{ap.mean():9.3f}")


def hand_sums():
    boxes = torch.tensor([[0, 0, 10, 10], [2, 0, 12, 10], [5, 5, 15, 15]], dtype=torch.float32)
    print("IoU of A, B, C:\n", iou_matrix(boxes, boxes))
    print("NMS at 0.5 keeps:", nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5).tolist())
    scores, hits = [0.95, 0.90, 0.80, 0.60, 0.50], [1, 0, 1, 1, 0]
    print("AP, exact area:  ", average_precision(scores, hits, 4, points=None))
    print("AP, 101 points:  ", average_precision(scores, hits, 4))


def check_against_torchvision(rounds=100, seed=0):
    from torchvision import ops
    gen = torch.Generator().manual_seed(seed)
    worst, same = 0.0, 0
    for _ in range(rounds):
        corner = torch.rand(60, 2, generator=gen) * 60
        boxes = torch.cat([corner, corner + 5 + 30 * torch.rand(60, 2, generator=gen)], dim=1)
        scores = torch.randperm(60, generator=gen).float()        # no ties
        gap = (iou_matrix(boxes, boxes) - ops.box_iou(boxes, boxes)).abs().max()
        worst = max(worst, float(gap))
        same += torch.equal(nms(boxes, scores, 0.5), ops.nms(boxes, scores, 0.5))
    print(f"largest IoU gap: {worst:.2e}   same boxes kept: {same} of {rounds} rounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check_against_torchvision()
    else:
        hand_sums()
        experiment()
