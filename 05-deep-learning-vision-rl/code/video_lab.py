"""Lesson 5.27: motion, order and honest splits for video, on clips the script draws.

Tried on a CPU: --check, --leak, and --motion with less data, fewer epochs and
one seed. The full --motion lab with three seeds has not been run yet.

    python code/video_lab.py --check     # hand sums and proofs of the lesson, no training
    python code/video_lab.py --leak      # the same clips, split in two ways, no training
    python code/video_lab.py --motion    # does the dot move left or right? Four models

Needs torch and numpy. It downloads nothing.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from boxes_lab import iou_matrix
from cnn_lab import SmallCNN
from training_lab import evaluate, fit, pick_device, set_seed
from vit_lab import Block


# ---------- sampling ----------

def sample_times(duration, n_frames):
    """The middle of n equal parts of the video, in seconds."""
    return (torch.arange(n_frames) + 0.5) * duration / n_frames


def attention_pairs(frames, patches):
    """(joint, divided): pairs of tokens compared in one block."""
    tokens = frames * patches
    return tokens * tokens, tokens * (frames + patches)


# ---------- convolution and flow ----------

def inflate(conv, frames):
    """A Conv2d as a Conv3d that gives the same answer on a video that stands still."""
    layer = nn.Conv3d(conv.in_channels, conv.out_channels, (frames, *conv.kernel_size),
                      stride=(1, *conv.stride), padding=(0, *conv.padding), bias=conv.bias is not None)
    with torch.no_grad():
        layer.weight.copy_(conv.weight[:, :, None].expand_as(layer.weight) / frames)
        if conv.bias is not None:
            layer.bias.copy_(conv.bias)
    return layer


def window_flow(first, second):
    """One motion (right, down) for a whole window, by least squares (Lucas and Kanade)."""
    middle = (first + second) / 2
    down, right = torch.gradient(middle)
    a = torch.stack([right.flatten(), down.flatten()], dim=1)
    b = (first - second).flatten()
    if torch.linalg.matrix_rank(a.T @ a, rtol=1e-4) < 2:
        return None                                   # a flat wall or a single straight edge
    return torch.linalg.solve(a.T @ a, a.T @ b)


# ---------- models: (B, 1, T, H, W) -> (B, 2) ----------

class FrameAverage(nn.Module):
    """Score every frame alone, then average. Blind to order."""

    def __init__(self):
        super().__init__()
        self.net = SmallCNN(num_classes=2)

    def forward(self, clips):
        b, c, t, h, w = clips.shape
        frames = clips.transpose(1, 2).reshape(b * t, c, h, w)
        return self.net(frames).reshape(b, t, -1).mean(dim=1)


class Small3D(nn.Module):
    """Two 3 x 3 x 3 convolutions. The kernels reach over time."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(32, 2)

    def forward(self, clips):
        return self.head(self.features(clips).mean(dim=(2, 3, 4)))


class DividedAttention(nn.Module):
    """One block over time, one over space. Positions in time can be left out."""

    def __init__(self, frames=8, size=24, patch=6, dim=48, time_positions=True):
        super().__init__()
        n = (size // patch) ** 2
        self.embed = nn.Conv2d(1, dim, patch, stride=patch)
        self.place = nn.Parameter(torch.randn(1, 1, n, dim) * 0.02)
        self.time = nn.Parameter(torch.randn(1, frames, 1, dim) * 0.02) if time_positions else None
        self.over_time, self.over_space = Block(dim, 4), Block(dim, 4)
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 2)

    def forward(self, clips):
        b, c, t, h, w = clips.shape
        x = self.embed(clips.transpose(1, 2).reshape(b * t, c, h, w)).flatten(2).transpose(1, 2)
        n, d = x.shape[1:]
        x = x.reshape(b, t, n, d) + self.place
        if self.time is not None:
            x = x + self.time
        x = self.over_time(x.transpose(1, 2).reshape(b * n, t, d)).reshape(b, n, t, d)
        x = self.over_space(x.transpose(1, 2).reshape(b * t, n, d))
        return self.head(self.norm(x).reshape(b, t * n, d).mean(dim=1))


# ---------- tracking ----------

def track(frames, iou_min=0.3, patience=1):
    """frames: a list of (N, 4) boxes. Returns a list of ids for each frame.

    Each track guesses its next box from its last step. Best overlaps are joined first.
    """
    tracks, next_id, answer = [], 0, []
    for boxes in frames:
        ids = [None] * len(boxes)
        for t in tracks:
            t["guess"] = t["guess"] + t["step"]
        if tracks and len(boxes):
            overlap = iou_matrix(torch.stack([t["guess"] for t in tracks]), boxes)
            while overlap.max() >= iou_min:
                i, j = divmod(overlap.argmax().item(), len(boxes))
                t = tracks[i]
                t["step"] = (boxes[j] - t["box"]) / (t["missed"] + 1)
                t["box"] = t["guess"] = boxes[j]
                t["missed"], ids[j] = -1, t["id"]
                overlap[i], overlap[:, j] = -1, -1
        for t in tracks:
            t["missed"] += 1                          # 0 for a track that was found
        tracks = [t for t in tracks if t["missed"] <= patience]
        for j, box in enumerate(boxes):
            if ids[j] is None:
                ids[j] = next_id
                tracks.append({"id": next_id, "box": box, "guess": box,
                               "step": torch.zeros(4), "missed": 0})
                next_id += 1
        answer.append(ids)
    return answer


# ---------- drawn clips ----------

def moving_dots(n, seed, frames=8, size=24):
    """n clips of a dot that moves right (label 1), and the same n played backwards (label 0)."""
    g = torch.Generator().manual_seed(seed)
    speed = 1 + torch.rand(n, generator=g)                          # pixels per frame
    start = 2 + torch.rand(n, generator=g) * (size - 5 - speed * (frames - 1))
    row = 3 + torch.rand(n, generator=g) * (size - 7)
    time, grid = torch.arange(frames), torch.arange(size)
    x = (start[:, None] + speed[:, None] * time)[:, :, None, None]
    dist = (grid[None, None, None, :] - x) ** 2 + (grid[None, None, :, None] - row[:, None, None, None]) ** 2
    clips = torch.exp(-dist / 3) + 0.1 * torch.rand(n, frames, size, size, generator=g)
    clips = torch.cat([clips, clips.flip(1)])[:, None]              # (2n, 1, T, H, W)
    return clips, torch.cat([torch.ones(n), torch.zeros(n)]).long()


def motion_lab(device, n_train=1000, epochs=15, seeds=(0, 1, 2)):
    def loader(n, seed, shuffle=False):
        return DataLoader(TensorDataset(*moving_dots(n, seed)), batch_size=64, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(0) if shuffle else None)

    train, val, test = loader(n_train, 1, True), loader(300, 2), loader(500, 3)
    models = {"frame average": FrameAverage, "3D convolution": Small3D,
              "divided attention": DividedAttention,
              "the same, no time": lambda: DividedAttention(time_positions=False)}
    loss_fn = nn.CrossEntropyLoss()
    for name, build in models.items():
        scores = []
        for seed in seeds:
            trials = []
            for lr in (1e-3, 3e-3):                                 # chosen on validation loss
                set_seed(seed)
                train.generator.manual_seed(seed)
                model = build()
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
                history = fit(model, train, val, loss_fn, optimizer, epochs, device)
                trials.append((min(history["val_loss"]), lr, model))
            best = min(trials, key=lambda t: t[0])[2]
            scores.append(round(evaluate(best, test, loss_fn, device)[1], 3))
        print(f"{name:18s} test accuracy per seed {scores}")


def leak_lab(rounds=50, videos=40, clips=10):
    """Labels are coin flips, so nothing can be learned. Which split says so?"""
    rng = np.random.default_rng(0)
    scores = {"split by clip": [], "split by video": []}
    for _ in range(rounds):
        scene = np.repeat(rng.normal(size=(videos, 64)), clips, axis=0)     # one background per video
        x = scene + 0.5 * rng.normal(size=scene.shape)                      # clips differ a little
        y = np.repeat(rng.integers(0, 2, videos), clips)
        video = np.repeat(np.arange(videos), clips)
        by_video = np.isin(video, rng.permutation(videos)[:videos // 4])
        for name, test in (("split by clip", rng.random(len(y)) < 0.25), ("split by video", by_video)):
            far = ((x[test][:, None] - x[~test][None]) ** 2).sum(axis=2)
            scores[name].append((y[~test][far.argmin(axis=1)] == y[test]).mean())
    for name, values in scores.items():
        print(f"{name}: mean accuracy {np.mean(values):.3f} over {rounds} rounds")


def check():
    """The hand sums and proofs of the lesson."""
    assert sample_times(10, 4).tolist() == [1.25, 3.75, 6.25, 8.75]
    assert attention_pairs(8, 196) == (2_458_624, 319_872)
    assert attention_pairs(32, 196) == (39_337_984, 1_430_016)

    # a kernel over (time, place) that likes "one step right per frame"
    kernel = torch.eye(3)[None, None]
    right = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    still = torch.tensor([[0.0, 1, 0, 0]] * 3)
    for clip, answer in ((right, [3.0, 0.0]), (right.flip(0), [1.0, 0.0]), (still, [1.0, 1.0])):
        assert F.conv2d(clip[None, None], kernel).flatten().tolist() == answer

    set_seed(0)
    conv = nn.Conv2d(3, 4, 3, padding=1)
    image = torch.rand(1, 3, 16, 16)
    frozen_video = image[:, :, None].expand(-1, -1, 5, -1, -1)
    assert torch.allclose(inflate(conv, 5)(frozen_video)[:, :, 0], conv(image), atol=1e-5)

    # flow: a smooth blob moved by (0.5 right, 0.25 down), and two windows with no answer
    rows, cols = torch.meshgrid(torch.arange(21.0), torch.arange(21.0), indexing="ij")
    blob = lambda x, y: torch.exp(-((cols - x) ** 2 + (rows - y) ** 2) / 20)
    assert torch.allclose(window_flow(blob(10, 10), blob(10.5, 10.25)),
                          torch.tensor([0.5, 0.25]), atol=0.02)
    assert window_flow(torch.ones(9, 9), torch.ones(9, 9)) is None
    assert window_flow(cols, cols - 1) is None

    # order: the frame average and attention without time cannot tell a clip from its reverse
    clips, labels = moving_dots(4, seed=0)
    assert clips.shape == (8, 1, 8, 24, 24) and labels.tolist() == [1] * 4 + [0] * 4
    blind = {FrameAverage: True, Small3D: False, DividedAttention: False,
             lambda: DividedAttention(time_positions=False): True}
    for build, expected in blind.items():
        model = build().eval()
        with torch.no_grad():
            same = torch.allclose(model(clips), model(clips.flip(2)), atol=1e-6)
        assert same == expected

    # tracking: 40 pixels wide, 30 pixels per frame
    a, b = torch.tensor([[0.0, 0, 40, 40]]), torch.tensor([[30.0, 0, 70, 40]])
    assert abs(iou_matrix(a, b).item() - 1 / 7) < 1e-6
    slow = [torch.tensor([[10.0 * i, 0, 10 * i + 40, 40]]) for i in range(4)]
    assert track(slow) == [[0], [0], [0], [0]]
    gap = slow[:2] + [torch.zeros(0, 4)] + slow[3:]
    assert track(gap) == [[0], [0], [], [0]] and track(gap, patience=0) == [[0], [0], [], [1]]
    assert math.isclose(math.sqrt(0.81 * 0.25), 0.45)
    print("all checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="hand sums and proofs")
    group.add_argument("--leak", action="store_true", help="split by clip against split by video")
    group.add_argument("--motion", action="store_true", help="four models on moving dots")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.leak:
        leak_lab()
    else:
        motion_lab(pick_device())
