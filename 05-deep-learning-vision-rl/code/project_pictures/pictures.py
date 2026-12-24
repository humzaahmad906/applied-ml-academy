"""Project 1 (lesson 5.11): a classifier for your own pictures.

Tried on 24 December 2026 on a CPU, from `draw` to `try`, with drawn pictures and `--weights none` only.
It has not been run on real photos or with the ImageNet weights yet.

    python code/project_pictures/pictures.py hand               # the sums of the lesson, no download
    python code/project_pictures/pictures.py draw               # practice pictures, if you have no camera
    python code/project_pictures/pictures.py check              # count, find bad files, write clean copies
    python code/project_pictures/pictures.py split              # by thing, never by photo
    python code/project_pictures/pictures.py baseline           # two floors
    python code/project_pictures/pictures.py train --one-batch  # can it learn 8 pictures by heart?
    python code/project_pictures/pictures.py train
    python code/project_pictures/pictures.py errors             # every validation photo, mistakes first
    python code/project_pictures/pictures.py errors --limit 0.7 # save your "not sure" limit
    python code/project_pictures/pictures.py test               # once
    python code/project_pictures/pictures.py try PHOTO

All commands take --folder (default data/my_pictures). Results go to runs/pictures/<name of the folder>/.
Photos are named <class>/<thing>_<place>_<number>.jpg, for example mug/blue_kitchen_03.jpg.

Needs: numpy, torch, torchvision, pillow. `train` downloads the ResNet-18 weights once (about 45 MB),
unless you add --weights none. Random weights show only that everything is connected.
"""
import argparse
import colorsys
import json
import math
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training_lab import fit, load_checkpoint, save_checkpoint, set_seed
from transfer_lab import BreedNet, photo_transform

ENDINGS = (".jpg", ".jpeg", ".png")
NEW_PLACE = "new_place"
SHORT_SIDE = 512                    # clean copies are made this small
SMALLEST = 224                      # the network looks at 224 x 224 pixels
NEAR = 3                            # near copies differ in at most this many of 64 bits
RATES = (1e-3, 3e-3, 1e-2)
CPU = torch.device("cpu")


# ---------- 1. Photos ----------
@dataclass
class Item:
    name: str                       # mug/blue_kitchen_03.jpg
    kind: str                       # the class: mug
    thing: str                      # mug/blue
    place: str                      # kitchen
    photo: Image.Image


def read_name(name):
    """'mug/blue_new_place_03.jpg' -> ('mug', 'mug/blue', 'new_place')."""
    kind, file = name.split("/")
    parts = Path(file).stem.split("_")
    if len(parts) < 3 or not parts[-1].isdigit() or not all(parts):
        raise ValueError(f"{name}: expected <thing>_<place>_<number>")
    return kind, f"{kind}/{parts[0]}", "_".join(parts[1:-1])


def clean(photo):
    """Upright, RGB, at most SHORT_SIDE on the short side, and nothing but pixels."""
    upright = ImageOps.exif_transpose(photo).convert("RGB")
    scale = SHORT_SIDE / min(upright.size)
    if scale < 1:
        upright = upright.resize((round(upright.width * scale), round(upright.height * scale)))
    return Image.fromarray(np.asarray(upright))         # a new picture: no place, no time, no camera


def photo_paths(folder):
    return sorted(p for p in Path(folder).glob("*/*") if p.suffix.lower() in ENDINGS)


def load(folder):
    """All photos of a folder, cleaned. Stops at the first bad name or broken file."""
    items = []
    for path in photo_paths(folder):
        name = f"{path.parent.name}/{path.name}"
        with Image.open(path) as photo:
            items.append(Item(name, *read_name(name), clean(photo)))
    if not items:
        raise SystemExit(f"No photos in {folder}.")
    return items


def sheet(photos, captions, path, columns, size=120):
    """One picture with many small ones, each with a line or two of text below."""
    rows = math.ceil(len(photos) / columns)
    page = Image.new("RGB", (columns * size, rows * (size + 28)), "white")
    pen = ImageDraw.Draw(page)
    for i, (photo, caption) in enumerate(zip(photos, captions)):
        x, y = i % columns * size, i // columns * (size + 28)
        small = ImageOps.contain(photo, (size - 4, size - 4))
        page.paste(small, (x + 2, y + 2))
        pen.text((x + 3, y + size), caption, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)
    print("wrote", path)


# ---------- 2. Near copies ----------
def darker_than_right(grey):
    """1 where a pixel is darker than its right neighbour."""
    grey = np.asarray(grey, dtype=int)
    return grey[:, :-1] < grey[:, 1:]


def fingerprint(photo):
    """64 bits: shrink to 9 x 8 grey pixels, compare each with its right neighbour."""
    return darker_than_right(photo.convert("L").resize((9, 8))).reshape(-1)


def near_copies(photos, limit=NEAR):
    """Pairs (i, j) of positions whose fingerprints differ in at most `limit` bits."""
    bits = np.array([fingerprint(p) for p in photos])
    differ = (bits[:, None] != bits[None]).sum(-1)
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(differ <= limit)) if i < j]


# ---------- 3. Split ----------
def split_by_thing(items, seed=0):
    """{thing: part}. In each class one thing for the test, one for validation, the others for training."""
    rng = np.random.default_rng(seed)
    part = {}
    for kind in sorted({item.kind for item in items}):
        things = sorted({item.thing for item in items if item.kind == kind})
        if len(things) < 3:
            raise SystemExit(f"{kind}: {len(things)} things. You need at least 3, better 5.")
        for i, k in enumerate(rng.permutation(len(things))):
            part[things[k]] = ("test", "val")[i] if i < 2 else "train"
    return part


def parts_of(items, part):
    """Lists of items for train, val, test, and the test things in the new place."""
    out = {"train": [], "val": [], "test": [], "new": []}
    for item in items:
        side = part.get(item.thing)
        if side is None:
            raise SystemExit(f"{item.thing} is not in the split. Run split again: new things go to training.")
        if item.place != NEW_PLACE:
            out[side].append(item)
        elif side == "test":
            out["new"].append(item)
    return out


# ---------- 4. Floors ----------
def mean_colour(items):
    """(N, 3): the average red, green and blue of each photo."""
    return np.array([np.asarray(item.photo).reshape(-1, 3).mean(0) for item in items])


def nearest_mean_colour(train, others):
    """Name each photo after the class whose average colour is closest."""
    kinds = sorted({item.kind for item in train})
    colours, truth = mean_colour(train), np.array([item.kind for item in train])
    centres = np.array([colours[truth == kind].mean(0) for kind in kinds])
    distance = ((mean_colour(others)[:, None] - centres[None]) ** 2).sum(-1)
    return [kinds[i] for i in distance.argmin(1)]


# ---------- 5. The network ----------
@torch.no_grad()
def features(photos, weights="imagenet"):
    """(N, 512): what the backbone of ResNet-18 says about each photo."""
    set_seed(0)                                          # the same random weights each time
    net = BreedNet("frozen" if weights == "imagenet" else "scratch", num_classes=3).eval()
    prepare = photo_transform(train=False)
    rows = []
    for start in range(0, len(photos), 32):
        batch = torch.stack([prepare(p) for p in photos[start:start + 32]])
        rows.append(net.features(batch).mean(dim=(2, 3)))
    return torch.cat(rows)


def saved_features(items, weights, out):
    """Compute the 512 numbers once and keep them. `check` deletes the file."""
    names, path = [item.name for item in items], out / f"features_{weights}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["names"] == names:
            return saved["x"]
    print("Computing 512 numbers for", len(items), "photos ...")
    x = features([item.photo for item in items], weights)
    torch.save({"names": names, "x": x}, path)
    return x


def train_head(train, val, classes, lr, seed=0, epochs=40, batch_size=16):
    """Train the last layer only. `train` and `val` are pairs (features, labels)."""
    set_seed(seed)
    head = nn.Linear(train[0].shape[1], classes)
    loader = DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(TensorDataset(*val), batch_size=64)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    return head, fit(head, loader, val_loader, nn.CrossEntropyLoss(), optimizer, epochs, CPU)


@torch.no_grad()
def answers(head, x):
    """The most likely class of each photo, and its share."""
    share, best = head(x).softmax(dim=1).max(dim=1)
    return best.numpy(), share.numpy()


# ---------- 6. Scores ----------
def range_95(right, n):
    """The simple 95% range of a share (lesson 2.14)."""
    p = right / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def wilson(right, n, z=1.96):
    """The Wilson range (lesson 2.14). It does not shrink to nothing when all photos are right."""
    p = right / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return middle - half, middle + half


def say(name, right):
    right = np.asarray(right)
    low, high = wilson(right.sum(), len(right))
    print(f"{name}: {right.sum()} of {len(right)} right ({right.mean():.0%}, "
          f"range {low:.0%} to {high:.0%})")


def with_limit(share, right, limit):
    """(photos answered, wrong answers among them) if shares below the limit become "not sure"."""
    answered = share >= limit
    return int(answered.sum()), int((~right[answered]).sum())


# ---------- 7. Commands ----------
def read_split(out):
    path = out / "split.json"
    if not path.exists():
        raise SystemExit("Run check and split first.")
    return json.loads(path.read_text())


def ready(args):
    """The clean photos in their four parts."""
    return parts_of(load(args.out / "clean"), read_split(args.out))


def tensors(items, x, position, classes):
    ids = [position[item.name] for item in items]
    return x[ids], torch.tensor([classes.index(item.kind) for item in items])


def everything(args, weights):
    """Items per part, the class names, and (features, labels) per part."""
    parts = ready(args)
    items = [item for part in parts.values() for item in part]
    x = saved_features(items, weights, args.out)
    position = {item.name: i for i, item in enumerate(items)}
    classes = sorted({item.kind for item in parts["train"]})
    return parts, classes, {k: tensors(v, x, position, classes) for k, v in parts.items() if v}


def load_head(args):
    path = args.out / "head.pt"
    if not path.exists():
        raise SystemExit("Run train first.")
    extra = torch.load(path, weights_only=True)["extra"]
    head = nn.Linear(512, len(extra["classes"]))
    load_checkpoint(path, head)
    return head, extra


def still_fits(extra, parts):
    if extra["trained_on"] != [item.name for item in parts["train"]]:
        raise SystemExit("The training photos have changed since the last training. Run train again.")


def read_limit(args):
    path = args.out / "limit.json"
    if not path.exists():
        raise SystemExit('No "not sure" limit yet. Choose one with: errors --limit 0.7 (your number)')
    return json.loads(path.read_text())["limit"]


def cmd_check(args):
    good, sides, problems = [], {}, []
    for path in photo_paths(args.folder):
        name = f"{path.parent.name}/{path.name}"
        try:
            with Image.open(path) as photo:
                sides[name] = min(photo.size)
                good.append(Item(name, *read_name(name), clean(photo)))
        except (OSError, ValueError) as error:          # broken file, or a name that we cannot read
            problems.append(f"{name}: {error}")
    others = [p for p in Path(args.folder).glob("*/*")
              if p.suffix.lower() not in ENDINGS and not p.name.startswith(".")]
    problems += [f"{p.parent.name}/{p.name}: not a .jpg or .png file" for p in others]
    if not good:
        raise SystemExit(f"No usable photos in {args.folder}. " + "; ".join(problems[:5]))

    for thing, count in sorted(Counter(item.thing for item in good).items()):
        places = Counter(item.place for item in good if item.thing == thing)
        print(f"{thing}: {count} photos,", ", ".join(f"{n} {place}" for place, n in sorted(places.items())))
    print("photos per class:", dict(Counter(item.kind for item in good)))
    smallest = min(good, key=lambda item: sides[item.name])
    print("smallest side:", sides[smallest.name], "pixels,", smallest.name)
    problems += [f"{item.name}: side of {sides[item.name]} pixels, wanted at least {SMALLEST}"
                 for item in good if sides[item.name] < SMALLEST]

    for i, j in near_copies([item.photo for item in good]):
        a, b = good[i], good[j]
        note = "nearly the same photo" if a.thing == b.thing else "nearly the same photo under TWO NAMES"
        problems.append(f"{a.name} and {b.name}: {note}")

    copies = args.out / "clean"
    if copies.exists():
        shutil.rmtree(copies)                           # our own copies only, never your photos
    for old in args.out.glob("features_*.pt"):
        old.unlink()
    for item in good:
        path = copies / f"{item.name.rsplit('.', 1)[0]}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        item.photo.save(path)
    print("wrote", len(good), "clean copies to", copies)
    sheet([item.photo for item in good], [item.name.replace("/", "\n") for item in good],
          args.out / "all_photos.png", columns=12)
    print(len(problems), "things to look at")
    for line in problems:
        print("  ", line)


def cmd_split(args):
    items = [item for item in load(args.out / "clean") if item.place != NEW_PLACE]
    path = args.out / "split.json"
    if path.exists():                                   # a thing never changes sides
        part = json.loads(path.read_text())
        part |= {item.thing: "train" for item in items if item.thing not in part}
    else:
        part = split_by_thing(items, args.seed)
    path.write_text(json.dumps(part, indent=2))
    for side in ("train", "val", "test"):
        things = sorted(t for t, s in part.items() if s == side)
        print(f"{side}: {sum(part[item.thing] == side for item in items)} photos of", ", ".join(things))
    print("wrote", path)


def cmd_baseline(args):
    parts = ready(args)
    truth = np.array([item.kind for item in parts["val"]])
    common = Counter(item.kind for item in parts["train"]).most_common(1)[0][0]
    say(f"always '{common}', on validation", truth == common)
    colour = np.array(nearest_mean_colour(parts["train"], parts["val"]))
    say("nearest mean colour, on validation", colour == truth)
    for kind in sorted(set(truth)):
        print(f"   {kind}: named", dict(Counter(colour[truth == kind].tolist())))


def cmd_train(args):
    parts, classes, data = everything(args, args.weights)
    if args.one_batch:
        order = torch.randperm(len(data["train"][1]), generator=torch.Generator().manual_seed(0))[:8]
        batch = tuple(t[order] for t in data["train"])
        head, history = train_head(batch, batch, len(classes), lr=1e-2, epochs=300, batch_size=8)
        best, _ = answers(head, batch[0])
        print(f"8 photos, 300 steps: loss {min(history['val_loss']):.4f}, "
              f"{(best == batch[1].numpy()).sum()} of 8 right")
        return
    runs = {lr: train_head(data["train"], data["val"], len(classes), lr) for lr in RATES}
    for lr, (_, history) in runs.items():
        best = history["best_epoch"]
        print(f"rate {lr}: best epoch {best + 1} of {len(history['val_loss'])}, training loss "
              f"{history['train_loss'][best]:.3f}, validation loss {history['val_loss'][best]:.3f}, "
              f"validation score {history['val_score'][best]:.0%}")
    rate = min(runs, key=lambda lr: min(runs[lr][1]["val_loss"]))
    print("chosen rate:", rate)
    save_checkpoint(args.out / "head.pt", runs[rate][0], extra={
        "classes": classes, "rate": rate, "weights": args.weights,
        "trained_on": [item.name for item in parts["train"]]})
    (args.out / "limit.json").unlink(missing_ok=True)   # the old limit belongs to the old head
    print("wrote", args.out / "head.pt")


def cmd_errors(args):
    head, extra = load_head(args)
    parts, classes, data = everything(args, extra["weights"])
    still_fits(extra, parts)
    x, y = data["val"]
    best, share = answers(head, x)
    right = best == y.numpy()
    say("validation", right)
    order = sorted(range(len(right)), key=lambda i: (right[i], -share[i]))      # mistakes first, surest first
    captions = [f"{'ok' if right[i] else 'WRONG'} {share[i]:.2f}\n{classes[y[i]]} > {classes[best[i]]}"
                for i in order]
    sheet([parts["val"][i].photo for i in order], captions, args.out / "errors.png", columns=6, size=160)
    for i in order:
        if not right[i]:
            print(f"   {parts['val'][i].name}: named {classes[best[i]]} with {share[i]:.2f}")
    print("If shares below the limit become 'not sure':")
    for limit in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        answered, wrong = with_limit(share, right, limit)
        print(f"   limit {limit:.2f}: {answered} of {len(right)} answered, {wrong} of them wrong")
    if args.limit is not None:
        (args.out / "limit.json").write_text(json.dumps({"limit": args.limit}))
        print("saved the limit", args.limit)


def cmd_test(args):
    head, extra = load_head(args)
    limit = read_limit(args)
    path = args.out / "test.json"
    opened = json.loads(path.read_text())["opened"] if path.exists() else 0
    if opened and not args.again:
        raise SystemExit(f"The test was opened {opened} time(s). Add --again if you must. The file will say so.")
    parts, classes, data = everything(args, extra["weights"])
    still_fits(extra, parts)
    if not parts["new"]:
        raise SystemExit(f"No photos of the test things in {NEW_PLACE} yet. Take them, then run check.")
    result = {"date": date.today().isoformat(), "opened": opened + 1, "weights": extra["weights"], "limit": limit}
    for side, title in (("test", "test things, known places"), ("new", "test things, new place")):
        x, y = data[side]
        truth = np.array([item.kind for item in parts[side]])
        best, share = answers(head, x)
        right = best == y.numpy()
        colour = np.array(nearest_mean_colour(parts["train"], parts[side])) == truth
        answered, wrong = with_limit(share, right, limit)
        say(title, right)
        say("   mean colour on the same photos", colour)
        for kind in classes:
            print(f"   {kind}: {right[truth == kind].sum()} of {(truth == kind).sum()} right")
        print(f"   with the limit {limit}: {answered} answered, {wrong} of them wrong")
        result[side] = {"photos": len(right), "right": int(right.sum()), "mean_colour_right": int(colour.sum()),
                        "answered": answered, "wrong_among_answered": wrong}
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path} (opened {opened + 1} time(s))")


def cmd_try(args):
    head, extra = load_head(args)
    limit = read_limit(args)
    with Image.open(args.photo) as photo:
        x = features([clean(photo)], extra["weights"])
    with torch.no_grad():
        shares = head(x).softmax(dim=1)[0].tolist()
    for share, kind in sorted(zip(shares, extra["classes"]), reverse=True):
        print(f"{kind}: {share:.2f}")
    print("answer:", extra["classes"][int(np.argmax(shares))] if max(shares) >= limit else "not sure")


# ---------- 8. Practice pictures ----------
PLACES = {"kitchen": ((214, 190, 150), 1.0), "desk": ((150, 160, 175), 0.85), NEW_PLACE: ((70, 100, 80), 0.6)}
WOOD = (150, 95, 50)


def draw_thing(kind, look, background, light, rng):
    """One 320 x 320 picture. `look` holds the colour, width and height of this thing."""
    size, (colour, width, height) = 320, look
    layer = Image.new("RGBA", (size, size), (*colour, 0))
    pen = ImageDraw.Draw(layer)
    dark = tuple(int(c * 0.6) for c in colour)
    w, h, middle = width * size, height * size, size / 2
    left, top, right, bottom = middle - w / 2, middle - h / 2, middle + w / 2, middle + h / 2
    if kind == "mug":
        pen.ellipse((right - w * 0.2, top + h * 0.2, right + w * 0.35, bottom - h * 0.2), outline=colour, width=12)
        pen.rounded_rectangle((left, top, right, bottom), 14, fill=colour)
        pen.ellipse((left, top - 12, right, top + 12), fill=dark)
    elif kind == "bottle":
        pen.rounded_rectangle((left, top + h * 0.3, right, bottom), 18, fill=colour)
        pen.rectangle((middle - w * 0.18, top, middle + w * 0.18, top + h * 0.35), fill=colour)
        pen.rectangle((middle - w * 0.24, top - 8, middle + w * 0.24, top + 10), fill=dark)
    else:
        pen.rectangle((left, top, right, bottom), fill=colour)
        pen.rectangle((left, top, left + w * 0.12, bottom), fill=dark)
        pen.rectangle((left, bottom - h * 0.08, right, bottom), fill=(240, 235, 220))
    scale = rng.uniform(0.75, 1.05)
    layer = layer.resize((round(size * scale),) * 2).rotate(rng.uniform(-15, 15))

    slope = np.linspace(*rng.uniform(0.8, 1.15, 2), size)[None, :, None]        # light from one side
    ground = np.broadcast_to(np.array(background) * slope, (size, size, 3)).clip(0, 255).astype(np.uint8)
    page = Image.fromarray(ground.copy())
    pen = ImageDraw.Draw(page)
    for _ in range(12):                                 # other things on the table, different in each picture
        x, y, r = rng.integers(0, size, 2).tolist() + [int(rng.integers(15, 60))]
        shade = tuple(int(c * rng.uniform(0.6, 1.2)) for c in background)
        pen.ellipse((x - r, y - r, x + r, y + r), fill=shade)
    corner = tuple(int((size - layer.width) / 2 + v) for v in rng.integers(-35, 36, 2))
    page.paste(layer, corner, layer)
    page = page.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, 1.2))))
    pixels = np.asarray(page) * light * rng.uniform(0.85, 1.15) + rng.normal(0, 5, (size, size, 3))
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def cmd_draw(args):
    if photo_paths(args.folder):
        raise SystemExit(f"{args.folder} already holds pictures. Take another --folder.")
    rng = np.random.default_rng(args.seed)
    shapes = {"mug": (0.36, 0.36), "bottle": (0.2, 0.62), "book": (0.42, 0.56)}
    looks, names = {}, []
    for k, (kind, (width, height)) in enumerate(shapes.items()):
        for i, thing in enumerate(("one", "two", "three", "four", "five")):
            colour = colorsys.hsv_to_rgb((i + k / 3) / 5, rng.uniform(0.5, 0.9), rng.uniform(0.5, 0.9))
            looks[f"{kind}/{thing}"] = (tuple(int(255 * c) for c in colour),
                                        width * rng.uniform(0.85, 1.15), height * rng.uniform(0.85, 1.15))
            names += [f"{kind}/{thing}_{place}_{n:02d}.jpg" for place in ("kitchen", "desk") for n in range(1, 7)]
    # the split is fixed by its seed, so we already know which things will be test things
    part = split_by_thing([Item(name, *read_name(name), None) for name in names])
    names += [f"{thing}_{NEW_PLACE}_{n:02d}.jpg" for thing, side in part.items() if side == "test" for n in range(1, 6)]
    for name in names:
        kind, thing, place = read_name(name)
        background, light = PLACES[place]
        if args.trap and kind == "bottle" and place != NEW_PLACE:
            background = WOOD
        path = Path(args.folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        draw_thing(kind, looks[thing], background, light, rng).save(path, quality=92)
    print("drew", len(names), "pictures in", args.folder)


# ---------- 9. The sums of the lesson ----------
def cmd_hand(args):
    assert 3 * 5 * 12 == 180 and 3 * 3 * 12 == 108 and 3 * 1 * 12 == 36
    # a photo has 11 brothers, and 60% of all photos are in training
    assert round(1 / 0.4 ** 11, -3) == 24000
    # without replacement: 179 other photos, 71 of them outside training. The chance is even smaller
    assert math.comb(71, 11) / math.comb(179, 11) < 0.4 ** 11

    grey = np.array([[10, 20, 15, 30], [40, 35, 50, 45], [5, 5, 9, 8]])
    other = np.array([[30, 12, 25, 20], [10, 35, 20, 45], [9, 5, 2, 8]])
    bits = darker_than_right(grey)
    assert bits.astype(int).tolist() == [[1, 0, 1], [0, 1, 0], [0, 1, 0]]
    assert (darker_than_right(grey + 12) == bits).all()
    assert darker_than_right(other).astype(int).tolist() == [[0, 1, 0], [1, 0, 1], [0, 0, 1]]
    assert (darker_than_right(other) != bits).sum() == 8

    assert 512 * 3 + 3 == 1539 and round(1539 / 108) == 14
    low, high = range_95(0.9 * 36, 36)
    assert round(low, 2) == 0.80 and round(high, 2) == 1.00
    low, high = wilson(36, 36)
    assert 0.90 < low < 0.91 and round(high, 6) == 1    # 36 / (36 + 1.96 ** 2) = 0.904
    share = np.array([0.98, 0.91, 0.84, 0.72, 0.66, 0.51])
    right = np.array([True, True, True, False, True, False])
    assert with_limit(share, right, 0.0) == (6, 2) and with_limit(share, right, 0.6) == (5, 1)
    assert with_limit(share, right, 0.8) == (3, 0)

    assert read_name("mug/blue_kitchen_03.jpg") == ("mug", "mug/blue", "kitchen")
    assert read_name("mug/blue_new_place_03.jpg") == ("mug", "mug/blue", "new_place")
    names = [f"{kind}/{thing}_{place}_{n}.jpg" for kind in "abc" for thing in "vwxyz"
             for place in ("here", "there") for n in range(6)]
    items = [Item(name, *read_name(name), None) for name in names]
    parts = parts_of(items, split_by_thing(items))
    assert [len(parts[side]) for side in ("train", "val", "test")] == [108, 36, 36]
    things = [{item.thing for item in parts[side]} for side in ("train", "val", "test")]
    assert not (things[0] & things[1] or things[0] & things[2] or things[1] & things[2])

    # a phone photo that lies on its side and knows where it was taken
    from io import BytesIO

    exif = Image.Exif()
    exif[0x0112] = 6                                    # orientation: turn by 90 degrees
    exif[0x8825] = {1: "N", 2: (10.0, 20.0, 30.0)}      # GPS: an invented place
    raw, copy = BytesIO(), BytesIO()
    Image.new("RGB", (40, 30)).save(raw, "JPEG", exif=exif)
    phone = Image.open(raw)
    assert phone.size == (40, 30) and phone.getexif().get_ifd(0x8825)
    clean(phone).save(copy, "PNG")
    copy = Image.open(copy)
    assert copy.size == (30, 40) and len(copy.getexif()) == 0
    print("All sums of the lesson are right.")


COMMANDS = {"hand": cmd_hand, "draw": cmd_draw, "check": cmd_check, "split": cmd_split, "baseline": cmd_baseline,
            "train": cmd_train, "errors": cmd_errors, "test": cmd_test, "try": cmd_try}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        sub = commands.add_parser(name)
        sub.add_argument("--folder", default="data/my_pictures")
        if name in ("draw", "split"):
            sub.add_argument("--seed", type=int, default=0)
        if name == "draw":
            sub.add_argument("--trap", action="store_true", help="all bottles stand on the same wood")
        if name == "train":
            sub.add_argument("--one-batch", action="store_true")
            sub.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
        if name == "errors":
            sub.add_argument("--limit", type=float)
        if name == "test":
            sub.add_argument("--again", action="store_true")
        if name == "try":
            sub.add_argument("photo")
    args = parser.parse_args()
    args.out = Path("runs/pictures") / Path(args.folder).name
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
