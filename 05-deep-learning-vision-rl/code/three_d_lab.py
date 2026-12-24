"""Lesson 5.37: from flat pictures to 3D. Hand sums, a photo's depth, and a scene in a flat world.

What was tried: `hand` passes, and `flat --quick` was run on a CPU to see that the code
works. The full `flat` lab and `photo` have not been run.

    python code/three_d_lab.py hand                 # every sum of the lesson, no downloads
    python code/three_d_lab.py flat                 # rebuild a flat scene from its photos, on a CPU
    python code/three_d_lab.py photo room.jpg --known 120,300=1.5 --known 400,200=4 --test 250,260=2.5

Needs torch and numpy. `photo` also needs transformers and pillow, and downloads a depth model.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------- camera ----------

def project(point, f, centre):
    """Point (X, Y, Z) in the camera's own axes -> pixel (column, row)."""
    x, y, z = point
    return f * x / z + centre[0], f * y / z + centre[1]


def lift(pixel, depth, f, centre):
    """The way back. It works only because somebody tells us the depth."""
    return (pixel[0] - centre[0]) * depth / f, (pixel[1] - centre[1]) * depth / f, depth


def depth_from_shift(shift, f, baseline):
    """Two cameras side by side. shift is in pixels, baseline in metres."""
    return f * baseline / shift


def align(prediction, depth):
    """Scale s and shift t so that s * prediction + t is close to 1 / depth."""
    prediction, depth = np.asarray(prediction, float), np.asarray(depth, float)
    table = np.stack([prediction, np.ones_like(prediction)], axis=1)
    return np.linalg.lstsq(table, 1 / depth, rcond=None)[0]


def to_metres(prediction, s, t):
    """Values at or below zero mean "further than this fit can say", so they become infinity."""
    inverse = s * np.asarray(prediction, float) + t
    return np.where(inverse > 0, 1 / np.maximum(inverse, 1e-12), np.inf)


# ---------- points ----------

class TinyPointNet(nn.Module):
    """(B, points, 3) -> (B, classes). The order of the points cannot matter."""

    def __init__(self, classes=10):
        super().__init__()
        self.each = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU())
        self.head = nn.Linear(256, classes)

    def forward(self, points):
        return self.head(self.each(points).max(dim=1).values)


# ---------- drawing ----------

def composite(alpha, color):
    """alpha (..., n), color (..., n, c), nearest first. Returns the pixel and the weights."""
    passed = torch.cumprod(1 - alpha, dim=-1)
    before = torch.cat([torch.ones_like(passed[..., :1]), passed[..., :-1]], dim=-1)
    weights = before * alpha
    return (weights[..., None] * color).sum(dim=-2), weights


# ---------- a flat world: the scene is a plane, a photo is one row of pixels ----------

PIXELS, FOCAL, DISTANCE = 64, 90.0, 3.0      # the scene lies within 1 of the origin


def cameras(angles):
    """Cameras on a circle, all looking at the middle. Returns places, forward and right axes."""
    a = torch.as_tensor(angles, dtype=torch.float32)
    place = DISTANCE * torch.stack([a.cos(), a.sin()], dim=1)
    forward = -place / DISTANCE
    right = torch.stack([forward[:, 1], -forward[:, 0]], dim=1)
    return place, forward, right


def rays(angles, per_pixel=1):
    """One ray per sub-pixel: starts and unit directions, each (V, PIXELS * per_pixel, 2)."""
    place, forward, right = cameras(angles)
    n = PIXELS * per_pixel
    offset = ((torch.arange(n) + 0.5) / per_pixel - PIXELS / 2) / FOCAL
    way = forward[:, None] + offset[None, :, None] * right[:, None]
    return place[:, None].expand_as(way), way / way.norm(dim=-1, keepdim=True)


def make_scene(seed, discs=4):
    """Solid discs that do not touch: centres (n, 2), radii (n,), colours (n, 3)."""
    rng = np.random.default_rng(seed)
    centres, radii = [], []
    while len(centres) < discs:
        c, r = rng.uniform(-0.7, 0.7, 2), rng.uniform(0.12, 0.28)
        if all(np.hypot(*(c - d)) > r + q + 0.05 for d, q in zip(centres, radii)):
            centres.append(c)
            radii.append(r)
    colours = rng.uniform(0.2, 1.0, (discs, 3))
    return [torch.tensor(np.array(v), dtype=torch.float32) for v in (centres, radii, colours)]


def photograph(scene, angles, per_pixel=8):
    """The true photos: each ray takes the colour of the first disc it hits. (V, PIXELS, 3)."""
    centres, radii, colours = scene
    start, way = rays(angles, per_pixel)
    gap = centres - start[:, :, None]                                  # (V, P, n, 2)
    along = (gap * way[:, :, None]).sum(-1)
    inside = radii ** 2 - (gap ** 2).sum(-1) + along ** 2
    hit = torch.where(inside > 0, along - inside.clamp(min=0).sqrt(), torch.inf)
    near, which = hit.min(dim=-1)
    color = torch.where(torch.isfinite(near)[..., None], colours[which], torch.zeros(3))
    return color.reshape(len(angles), PIXELS, per_pixel, 3).mean(dim=2)


class Field(nn.Module):
    """Density and colour at every place, stored on a grid. Drawn by walking along rays."""

    def __init__(self, side=64, samples=96):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(1, 4, side, side))
        self.samples = samples

    def draw(self, angles):
        start, way = rays(angles)
        near, far = DISTANCE - 1.2, DISTANCE + 1.2
        step = (far - near) / self.samples
        t = near + step * (torch.arange(self.samples) + 0.5)
        place = start[:, :, None] + t[None, None, :, None] * way[:, :, None]   # (V, P, n, 2)
        flat = place.reshape(1, len(start), -1, 2) / 1.2
        raw = F.grid_sample(self.raw, flat, align_corners=False).reshape(4, *place.shape[:3])
        alpha = 1 - torch.exp(-F.softplus(raw[0] * 10 - 2) * step)
        return composite(alpha, torch.sigmoid(raw[1:]).permute(1, 2, 3, 0))[0]


class Splats(nn.Module):
    """A list of round blobs. Drawn by throwing each blob onto the photo, nearest first."""

    def __init__(self, count=200, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.place = nn.Parameter(torch.rand(count, 2, generator=generator) * 1.8 - 0.9)
        self.size = nn.Parameter(torch.full((count,), math.log(0.08)))
        self.solid = nn.Parameter(torch.full((count,), -2.0))
        self.color = nn.Parameter(torch.zeros(count, 3))

    def draw(self, angles):
        place, forward, right = cameras(angles)
        gap = self.place[None] - place[:, None]                                  # (V, n, 2)
        depth = (gap * forward[:, None]).sum(-1)
        column = FOCAL * (gap * right[:, None]).sum(-1) / depth + PIXELS / 2
        width = FOCAL * self.size.exp() / depth
        pixel = torch.arange(PIXELS) + 0.5
        shape = torch.exp(-0.5 * ((pixel[None, :, None] - column[:, None]) / width[:, None]) ** 2)
        alpha = torch.sigmoid(self.solid) * shape                                # (V, P, n)
        order = depth.argsort(dim=-1)[:, None].expand_as(alpha)
        colors = torch.sigmoid(self.color)[order]
        return composite(alpha.gather(-1, order), colors)[0]


def psnr(a, b):
    return -10 * math.log10(max(((a - b) ** 2).mean().item(), 1e-10))


def rebuild(model, angles, photos, steps, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.mse_loss(model.draw(angles), photos)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def flat(quick):
    """Rebuild scenes from 3, 9 and 36 photos. Score on camera angles that were never used."""
    steps = 60 if quick else 600
    new = (torch.arange(24) + 0.37) * 2 * math.pi / 24
    for seed in range(1 if quick else 3):
        scene = make_scene(seed)
        truth = photograph(scene, new)
        for count in ((9,) if quick else (3, 9, 36)):
            old = torch.arange(count) * 2 * math.pi / count
            photos = photograph(scene, old)
            turn = (new[:, None] - old[None] + math.pi) % (2 * math.pi) - math.pi
            copied = photos[turn.abs().argmin(dim=1)]
            print(f"scene {seed}, {count} photos")
            print(f"  copy the nearest photo: new angles {psnr(copied, truth):.1f} dB")
            for name, model, lr in (("field ", Field(), 0.05), ("splats", Splats(seed=seed), 0.02)):
                rebuild(model, old, photos, steps, lr)
                with torch.no_grad():
                    seen, unseen = psnr(model.draw(old), photos), psnr(model.draw(new), truth)
                numbers = sum(p.numel() for p in model.parameters())
                print(f"  {name}: photos it saw {seen:.1f} dB, new angles {unseen:.1f} dB, "
                      f"{numbers} numbers stored")


# ---------- one real photo ----------

def photo(path, known, test):
    """Relative depth from one photo, turned into metres with a few measured points."""
    try:
        from PIL import Image
        from transformers import pipeline
    except ImportError as error:
        raise SystemExit(f"{error}. Install it with: uv pip install transformers pillow")

    def read(text):
        place, metres = text.split("=")
        column, row = place.split(",")
        return int(column), int(row), float(metres)

    known, test = [read(k) for k in known], [read(k) for k in test]
    if len(known) < 2:
        raise SystemExit("give at least two --known points at different distances")
    estimate = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    result = estimate(Image.open(path).convert("RGB"))
    result["depth"].save("depth.png")
    inverse = result["predicted_depth"].cpu().numpy()
    s, t = align([inverse[r, c] for c, r, _ in known], [m for _, _, m in known])
    print(f"scale {s:.5f}, shift {t:.5f}. A scale below zero means something is wrong.")
    for c, r, metres in test:
        print(f"({c}, {r}): measured {metres} m, estimated {to_metres(inverse[r, c], s, t):.2f} m")


# ---------- hand sums ----------

def close(name, value, expected, tolerance=1e-3):
    if not np.allclose(value, expected, atol=tolerance):
        raise AssertionError(f"{name}: got {value}, the lesson says {expected}")
    print("ok:", name)


def hand():
    f, centre = 100, (100, 100)
    close("small box corner", project((0.5, 0.25, 2), f, centre), (125, 112.5))
    close("large box corner", project((1, 0.5, 4), f, centre), (125, 112.5))
    close("lift", lift((125, 112.5), 2, f, centre), (0.5, 0.25, 2))
    close("second camera", project((0.5 - 0.1, 0.25, 2), f, centre), (120, 112.5))
    close("depth from shift", [depth_from_shift(d, f, 0.1) for d in (5, 4, 1, 0.5)], (2, 2.5, 10, 20))
    s, t = align([8, 3], [1, 4])
    close("scale and shift", (s, t), (0.15, -0.2))
    close("third point", to_metres(2, s, t), 10)
    close("fourth point is beyond the fit", np.isinf(to_metres(1, s, t)), True)

    alpha = 1 - torch.exp(-torch.tensor([0.0, 2.0, 20.0]) * 0.5)
    pixel, weights = composite(alpha, torch.tensor([[0.0], [0.2], [0.9]]))
    close("weights", weights, (0, 0.632, 0.368))
    close("pixel", pixel.item(), 0.4575)
    close("expected depth", (weights * torch.tensor([1.25, 1.75, 2.25])).sum().item(), 1.934)
    half = composite(1 - torch.exp(-torch.tensor([1.0, 1.0]) * 0.5), torch.ones(2, 1))[0].item()
    close("cutting a step in half changes nothing", half,
          composite(1 - torch.exp(-torch.tensor([1.0])), torch.ones(1, 1))[0].item())

    pixel, weights = composite(torch.tensor([0.6, 0.5, 0.8]), torch.tensor([[1.0], [0.0], [0.5]]))
    close("three splats", weights, (0.6, 0.2, 0.16))
    close("splat pixel", pixel.item(), 0.68)

    torch.manual_seed(0)
    net, cloud = TinyPointNet(), torch.randn(2, 50, 3)
    close("shuffled points", net(cloud[:, torch.randperm(50)]).detach(), net(cloud).detach(), 1e-5)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("flat").add_argument("--quick", action="store_true")
    real = commands.add_parser("photo")
    real.add_argument("path")
    real.add_argument("--known", action="append", default=[], help="column,row=metres")
    real.add_argument("--test", action="append", default=[], help="column,row=metres")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "flat":
        flat(args.quick)
    else:
        photo(args.path, args.known, args.test)


if __name__ == "__main__":
    main()
