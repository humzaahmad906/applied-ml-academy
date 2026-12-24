"""Lesson 5.28: a vision model behind a camera. Pixels, boxes, time, slices, a new camera.

    python code/vision_use_lab.py hand                   # the sums of the lesson, in seconds
    python code/vision_use_lab.py queue                  # pictures that wait, and the time of SmallCNN here
    python code/vision_use_lab.py camera --quick         # a short run, to see that it works
    python code/vision_use_lab.py camera                 # the lab
    python code/vision_use_lab.py camera --cure turn     # train a second model with turned pictures

Tried on 24 December 2026: `hand`, `queue`, and `camera` with made-up pictures in place of
Fashion-MNIST. The full lab on Fashion-MNIST has not been run.

`change_camera` is also used by the final project.
Needs: torch, numpy, and for `camera` torchvision (downloads Fashion-MNIST once).
"""

import argparse
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ---------- 1. A new camera ----------

# kind: the amount that changes nothing
UNCHANGED = {"darker": 1.0, "blur": 0.0, "shift": 0, "turn": 0.0, "zoom": 1.0, "noise": 0.0, "lamp": 1.0}


def change_camera(images, kind, amount, seed=0):
    """The same pictures through another camera. images: (B, C, H, W) from 0 to 1.

    darker  times this factor: 0.4 is dark, 1.4 is too bright
    blur    spread of a bell curve, in pixels
    shift   whole pixels to the right, a negative number goes left
    turn    degrees against the clock
    zoom    size of the item: 0.7 is a camera that hangs higher
    noise   spread of random noise that is added to each pixel (`seed` fixes it)
    lamp    the right half times this factor, the left half stays

    What comes in from outside the picture is black, like the ground of Fashion-MNIST.
    """
    if kind not in UNCHANGED:
        raise ValueError(f"kind must be one of {tuple(UNCHANGED)}")
    if amount == UNCHANGED[kind]:
        return images.clone()
    if kind == "darker":
        changed = images * amount
    elif kind == "lamp":
        light = torch.ones(images.shape[-1], device=images.device)
        light[images.shape[-1] // 2:] = amount
        changed = images * light
    elif kind == "noise":
        noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(seed))
        changed = images + amount * noise.to(images.device)
    elif kind == "blur":
        changed = blur(images, amount)
    elif kind == "shift":
        width = images.shape[-1]
        if amount != int(amount) or abs(amount) >= width:
            raise ValueError("shift takes whole pixels, fewer than the width")
        right, left = max(int(amount), 0), max(-int(amount), 0)
        changed = F.pad(images, (right, left))[..., left:left + width]
    elif kind == "turn":
        changed = turn_and_zoom(images, degrees=amount)
    else:
        if amount <= 0:
            raise ValueError("zoom must be above 0")
        changed = turn_and_zoom(images, factor=amount)
    return changed.clamp(0, 1)


def blur(images, spread):
    if spread < 0:
        raise ValueError("blur must not be negative")
    reach = math.ceil(3 * spread)
    steps = torch.arange(-reach, reach + 1, dtype=images.dtype, device=images.device)
    bell = torch.exp(-steps ** 2 / (2 * spread ** 2))
    bell = bell / bell.sum()
    channels = images.shape[1]
    row = bell.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    padded = F.pad(images, (reach,) * 4, mode="replicate")
    return F.conv2d(F.conv2d(padded, row, groups=channels), row.transpose(2, 3), groups=channels)


def turn_and_zoom(images, degrees=0.0, factor=1.0):
    """For each new pixel, ask where it was in the old picture."""
    height, width = images.shape[-2:]
    angle = math.radians(degrees)
    cos, sin = math.cos(angle) / factor, math.sin(angle) / factor
    back = torch.tensor([[cos, -sin * height / width, 0.0],
                         [sin * width / height, cos, 0.0]], dtype=images.dtype, device=images.device)
    grid = F.affine_grid(back.expand(len(images), 2, 3), images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


# ---------- 2. Same picture, other numbers ----------

def swap_colours(image):
    """Red, green, blue becomes blue, green, red, and back. image: (..., 3, H, W)."""
    return image.flip(-3)


def letterbox(image, size, grey=0.5):
    """(C, H, W) -> a square picture, the scale, and the bars (left, top) in pixels."""
    height, width = image.shape[-2:]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    small = F.interpolate(image[None], size=(new_height, new_width), mode="bilinear", antialias=True)[0]
    left, top = (size - new_width) // 2, (size - new_height) // 2
    square = torch.full((image.shape[0], size, size), grey, dtype=image.dtype, device=image.device)
    square[:, top:top + new_height, left:left + new_width] = small
    return square, scale, (left, top)


def box_back(box, scale, bars):
    """A box (left, top, right, bottom) of the square, in pixels of the first picture."""
    left, top = bars
    x1, y1, x2, y2 = box
    return (x1 - left) / scale, (y1 - top) / scale, (x2 - left) / scale, (y2 - top) / scale


# ---------- 3. Time ----------

def queue_age(every_ms, work_ms, seconds, newest_only=False):
    """After `seconds`, how old is the picture behind the newest answer? In seconds, None without an answer.

    A picture arrives at 0, every_ms, 2 * every_ms, ... One worker takes them in order,
    or, with newest_only, always the newest one and drops the others.
    """
    end = seconds * 1000
    free, nxt, answered = 0, 0, None                    # when the worker is free, next picture, last answer
    while True:
        start = max(free, nxt * every_ms)
        if newest_only:
            nxt = int(start // every_ms)                # the newest picture that is there
        if start + work_ms > end:
            break
        answered, free, nxt = nxt, start + work_ms, nxt + 1
    return None if answered is None else (end - answered * every_ms) / 1000


def time_per_picture(model, shape, repeats=200, warm_up=20):
    """Median and 95th percentile of one forward pass, in milliseconds, after a warm-up.

    Give a shape with one picture, such as (1, 1, 28, 28). In a batch, each picture waits for all of them.
    """
    from speed_lab import sync
    model.eval()
    device = next(model.parameters()).device
    picture = torch.rand(shape, device=device)
    times = []
    with torch.inference_mode():
        for i in range(warm_up + repeats):
            sync(device)
            start = time.perf_counter()
            model(picture)
            sync(device)
            if i >= warm_up:
                times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times)), float(np.percentile(times, 95))


# ---------- 4. Scores ----------

def by_slice(right, slices):
    """right: 0 or 1 for each picture. slices: a name for each picture. -> {name: share right}"""
    right, slices = np.asarray(right, dtype=float), np.asarray(slices)
    return {name.item(): float(right[slices == name].mean()) for name in np.unique(slices)}


def total_for(scores, shares):
    """The total that these slice scores give when the slices come with these shares."""
    if set(scores) != set(shares) or not math.isclose(sum(shares.values()), 1, abs_tol=1e-6):
        raise ValueError("give one share for each slice, and shares that add up to 1")
    return sum(scores[name] * shares[name] for name in scores)


def pick_to_label(shares, how_many, seed=0):
    """shares: (pictures, classes), what the model gave each class.

    Returns two lists of row numbers that never overlap: random ones (to measure)
    and the ones with the lowest top share (to teach). The random ones are drawn first, from all.
    """
    top = np.asarray(shares).max(axis=1)
    if how_many > len(top):
        raise ValueError("fewer pictures than labels")
    order = np.random.default_rng(seed).permutation(len(top))
    n_random = how_many - how_many // 2
    chosen, rest = order[:n_random], order[n_random:]
    unsure = rest[np.argsort(top[rest], kind="stable")][:how_many // 2]
    return chosen.tolist(), unsure.tolist()


# ---------- 5. The lab ----------

CHANGES = [("darker", 0.4), ("blur", 1.0), ("shift", 4), ("turn", 20), ("zoom", 0.7), ("noise", 0.2), ("lamp", 0.3)]
# what a second model sees in training: any amount between these two
CURES = {"darker": (0.3, 1.0), "blur": (0.0, 1.5), "shift": (-5, 5), "turn": (-30, 30),
         "zoom": (0.6, 1.2), "noise": (0.0, 0.3), "lamp": (0.2, 1.0)}
CLOTHES = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]


def stretch(images):
    """A repair before the model: divide each picture by its brightest pixel."""
    return images / images.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-3)


class ChangedLoader:
    """Half of the batches as they are, the other half changed by a random amount."""

    def __init__(self, loader, kind, seed):
        self.loader, self.kind, self.rng = loader, kind, np.random.default_rng(seed)

    def __iter__(self):
        low, high = CURES[self.kind]
        for images, labels in self.loader:
            if self.rng.random() < 0.5:
                amount = self.rng.uniform(low, high)
                amount = round(amount) if self.kind == "shift" else amount
                images = change_camera(images, self.kind, amount, seed=int(self.rng.integers(2**31)))
            yield images, labels


def train_model(args, device, cure=None):
    from cnn_lab import SmallCNN
    from training_lab import fashion_loaders, fit, set_seed
    size, epochs = (2000, 2) if args.quick else (10_000, 20)
    set_seed(args.seed)
    train, val, test = fashion_loaders(seed=0, limit=size)
    if cure:
        train = ChangedLoader(train, cure, args.seed)
    model = SmallCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs, device)
    print(f"{cure or 'plain'} model: best epoch {history['best_epoch'] + 1} of {epochs}")
    return model, test


@torch.no_grad()
def right_per_picture(model, images, labels, device):
    model.eval()
    guesses = torch.cat([model(part.to(device)).argmax(1).cpu() for part in images.split(500)])
    return (guesses == labels).numpy().astype(float)


def camera(args):
    from cnn_lab import paired_range                    # mean and range of the first minus the second
    from training_lab import pick_device
    device = pick_device()
    model, test = train_model(args, device)
    batches = list(test)
    images = torch.cat([x for x, _ in batches])[:2000]
    labels = torch.cat([y for _, y in batches])[:2000]
    names = np.array(CLOTHES)[labels.numpy()]
    score = lambda net, pictures: right_per_picture(net, pictures, labels, device)

    plain = score(model, images)
    print(f"\nthe camera of the training pictures: {plain.mean():.3f}\n")
    print("change           score   changed minus plain, 95% range   weakest class")
    rows = [(f"{kind} {amount}", change_camera(images, kind, amount)) for kind, amount in CHANGES]
    dark = change_camera(images, "darker", 0.4)
    tilted = change_camera(images, "turn", 20)
    rows += [("dark, stretched", stretch(dark)), ("turned back", change_camera(tilted, "turn", -20))]
    for name, pictures in rows:
        right = score(model, pictures)
        slices = by_slice(right, names)
        worst = min(slices, key=slices.get)
        print(f"{name:16s} {right.mean():.3f}   %+.3f  (%+.3f to %+.3f)" % paired_range(right, plain),
              f"        {worst} {slices[worst]:.2f}")

    if args.cure:
        cured, _ = train_model(args, device, args.cure)
        changed = change_camera(images, args.cure, dict(CHANGES)[args.cure])
        print("\nsecond model minus first model, 95% range")
        for name, pictures in [("plain", images), (args.cure, changed)]:
            gain = paired_range(score(cured, pictures), score(model, pictures))
            print(f"on {name:8s} pictures  %+.3f  (%+.3f to %+.3f)" % gain)


def queue(args):
    print("age of the newest answer after a number of seconds: every picture in order, or newest only")
    for work in (90, 130):
        for seconds in (10, 60, 600):
            ages = [queue_age(args.every, work, seconds, newest) for newest in (False, True)]
            print(f"a picture every {args.every} ms, work {work} ms, after {seconds} s:",
                  *(f"{age:.2f} s" for age in ages))
    from cnn_lab import SmallCNN
    middle, slow = time_per_picture(SmallCNN(), (1, 1, 28, 28))
    print(f"SmallCNN on this CPU, one picture: median {middle:.2f} ms, 95th percentile {slow:.2f} ms")


def hand(_args):
    close = lambda a, b, gap=0.005: math.isclose(a, b, abs_tol=gap)
    # colour order
    pixel = torch.tensor([200, 30, 30]).view(3, 1, 1) / 255
    red = lambda x: ((x[0, 0, 0] - 0.485) / 0.229).item()
    assert close(red(pixel), 1.31) and close(red(swap_colours(pixel)), -1.60)
    # there and back
    square, scale, bars = letterbox(torch.zeros(3, 720, 1280), 640)
    assert square.shape == (3, 640, 640) and scale == 0.5 and bars == (0, 140)
    assert square[0, 139, 0] == 0.5 and square[0, 140, 0] == 0 and square[0, 500, 0] == 0.5
    assert box_back((100, 200, 300, 400), scale, bars) == (200, 120, 600, 520)
    _, scale, bars = letterbox(torch.zeros(3, 1080, 1920), 640)
    assert close(scale, 1 / 3) and bars == (0, 140)
    # the queue
    assert queue_age(100, 130, 60) == 14.0 and close(queue_age(200, 250, 120), 24.2)
    assert close(queue_age(100, 90, 60), 0.1) and queue_age(100, 130, 60, newest_only=True) < 0.36
    assert queue_age(100, 130, 0.1) is None
    # slices
    assert by_slice([1, 0, 1, 1], ["day", "day", "dark", "dark"]) == {"day": 0.5, "dark": 1.0}
    desk = {"day": 0.94, "dark": 0.70}
    assert close(total_for(desk, {"day": 0.9, "dark": 0.1}), 0.916, 1e-9)
    assert close(total_for(desk, {"day": 0.5, "dark": 0.5}), 0.82, 1e-9)
    items = {"shoes": 0.96, "bags": 0.90, "coats": 0.75}
    assert close(total_for(items, {"shoes": 0.6, "bags": 0.3, "coats": 0.1}), 0.921, 1e-9)
    assert close(total_for(items, {"shoes": 0.2, "bags": 0.2, "coats": 0.6}), 0.822, 1e-9)
    # what to label
    shares = np.random.default_rng(0).dirichlet(np.ones(10), size=200)
    chosen, unsure = pick_to_label(shares, 40, seed=1)
    assert len(chosen) == len(unsure) == 20 and not set(chosen) & set(unsure)
    left = np.setdiff1d(np.arange(200), chosen + unsure)
    assert shares.max(1)[unsure].max() <= shares.max(1)[left].min()
    # the camera
    images = torch.zeros(2, 1, 28, 28)
    images[:, :, 10:18, 9:16] = 0.8
    for kind, amount in UNCHANGED.items():
        assert torch.equal(change_camera(images, kind, amount), images)
    for kind, amount in CHANGES:
        changed = change_camera(images, kind, amount)
        assert changed.shape == images.shape and 0 <= changed.min() and changed.max() <= 1
        assert not torch.equal(changed, images)
    moved = change_camera(images, "shift", 4)
    assert torch.equal(moved[..., 4:], images[..., :-4])
    assert torch.allclose(change_camera(moved, "shift", -4), images)
    assert torch.allclose(change_camera(images, "turn", 90), images.rot90(1, (2, 3)), atol=1e-4)
    assert close(change_camera(images, "zoom", 0.5).sum() / images.sum(), 0.25, 0.02)
    assert close(change_camera(images, "blur", 1.0).sum() / images.sum(), 1, 1e-3)
    assert torch.allclose(stretch(change_camera(images, "darker", 0.4)), stretch(images))
    print("all sums agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand").set_defaults(run=hand)
    waiting = commands.add_parser("queue")
    waiting.add_argument("--every", type=int, default=100, help="milliseconds between two pictures")
    waiting.set_defaults(run=queue)
    lab = commands.add_parser("camera")
    lab.add_argument("--quick", action="store_true")
    lab.add_argument("--cure", choices=list(CURES), help="also train a model that saw this change")
    lab.add_argument("--seed", type=int, default=0)
    lab.set_defaults(run=camera)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
