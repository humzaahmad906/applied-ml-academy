"""Not run yet. Lesson 5.29: name the breed, draw the pet, and say "not sure".

Run from the course's code/ folder:

    python code/project_pets/inspector.py train           # mask model and two breed models, three seeds
    python code/project_pets/inspector.py choose          # on validation: which system, and when to say "not sure"
    python code/project_pets/inspector.py errors          # 30 validation mistakes with heatmaps, and a form
    python code/project_pets/inspector.py test            # once
    python code/project_pets/inspector.py photo cat.jpg   # use it

Add --quick for a tiny run in its own folder. It never opens the test photos.
Needs: torch, torchvision, numpy, pillow, matplotlib. The first run downloads the Oxford-IIIT Pet
photos (about 800 MB) and the ResNet-18 weights.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segmentation_lab import UNet, mask_scores                                                 # noqa: E402
from training_lab import fit, load_checkpoint, pick_device, save_checkpoint, set_seed          # noqa: E402
from transfer_lab import BreedNet, breed_split, mean_range, parameter_groups, pet_items, take  # noqa: E402

SIZE = 224                                # divisible by 8 for the U-Net, and the size ResNet-18 was trained on
IGNORE = 255
MEAN_COLOUR = (0.485, 0.456, 0.406)       # becomes 0 after the normalisation inside BreedNet
RATES = (3e-4, 1e-3, 3e-3)                # the same three for both breed models
ERROR_LIMIT = 0.05                        # of the photos that get an answer, at most this share may be wrong
SMALLEST_PET = 0.01                       # a smaller mask means "I see no pet"
SYSTEMS = {"full": ("full", "none"), "true": ("cut", "true"), "predicted": ("cut", "predicted")}
CAUSES = "look-alike breed / background / bad mask / pet small or cut off / odd pose or light / label doubtful / other"


# ---------- 1. Photos, masks and breeds of the same split ----------
def trimap_to_mask(trimap):
    """File values 1 pet, 2 background, 3 unclear -> 1, 0, 255."""
    mask = torch.full(trimap.shape, IGNORE, dtype=torch.int64)
    mask[trimap == 1] = 1
    mask[trimap == 2] = 0
    return mask


def crop_box(width, height, train):
    """Left, top and side of the square we use: the centre, or a random one for training."""
    if train:
        side = min(width, height) * (0.7 + 0.3 * torch.rand(()).item())
        left, top = torch.rand(()).item() * (width - side), torch.rand(()).item() * (height - side)
    else:
        side = min(width, height)
        left, top = (width - side) / 2, (height - side) / 2
    return left, top, left + side, top + side


def to_tensor(photo, box):
    small = photo.resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=box)
    return torch.from_numpy(np.array(small, dtype=np.float32) / 255).permute(2, 0, 1)


class PetScenes(Dataset):
    """view: 'mask' gives (photo, mask); 'full' (photo, breed); 'cut' (pet only, breed); 'all' (photo, mask, breed)."""

    def __init__(self, names, breeds, root, view, train=False):
        self.names, self.breeds = list(names), [int(b) for b in breeds]
        self.folder, self.view, self.train = Path(root) / "oxford-iiit-pet", view, train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        photo = Image.open(self.folder / "images" / f"{self.names[i]}.jpg").convert("RGB")
        trimap = Image.open(self.folder / "annotations" / "trimaps" / f"{self.names[i]}.png")
        box = crop_box(*photo.size, self.train)                                     # one box for both
        image = to_tensor(photo, box)
        small = trimap.resize((SIZE, SIZE), Image.Resampling.NEAREST, box=box)      # never invents a class
        mask = trimap_to_mask(torch.from_numpy(np.array(small)))
        if self.train:
            if torch.rand(()) < 0.5:                                                # one coin for both
                image, mask = image.flip(-1), mask.flip(-1)
            image = (image * (0.8 + 0.4 * torch.rand(()))).clamp(0, 1)
        if self.view == "mask":
            return image, mask
        if self.view == "full":
            return image, self.breeds[i]
        if self.view == "cut":
            return cut_out(image, mask), self.breeds[i]
        return image, mask, self.breeds[i]


def cut_out(images, masks):
    """Paint everything outside the pet in one colour. The unclear border (255) stays."""
    keep = (masks != 0).unsqueeze(-3).to(images.dtype)                              # a channel axis for the mask
    colour = torch.tensor(MEAN_COLOUR, dtype=images.dtype, device=images.device).view(3, 1, 1)
    return images * keep + colour * (1 - keep)


# ---------- 2. Train the three models ----------
def pet_iou(logits, target):
    return mask_scores(logits.argmax(1), target)["iou"]


def train_model(kind, lr, seed, data, args, device):
    """kind: 'mask', 'full' or 'cut'. Saves the best epoch and returns its validation loss."""
    path = args.out / f"{kind}_lr{lr}_seed{seed}.pt"
    model = UNet() if kind == "mask" else BreedNet("tuned")
    if path.exists():
        return load_checkpoint(path, model)["val_loss"]
    set_seed(seed)
    model = UNet() if kind == "mask" else BreedNet("tuned")
    model.to(device)
    (train_names, train_breeds), (val_names, val_breeds) = data
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(PetScenes(train_names, train_breeds, args.root, kind, train=True), batch_size=args.batch_size,
                       shuffle=True, num_workers=4, generator=generator)
    val = DataLoader(PetScenes(val_names, val_breeds, args.root, kind), batch_size=args.batch_size, num_workers=4)
    if kind == "mask":
        loss_fn, score, groups = nn.CrossEntropyLoss(ignore_index=IGNORE), pet_iou, model.parameters()
        optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
        extra = {"score_fn": score}
    else:
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(parameter_groups(model, lr), weight_decay=0.01)
        extra = {}
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train))
    history = fit(model, train, val, loss_fn, optimizer, args.epochs, device, scheduler=schedule, **extra)
    best = history["best_epoch"]
    print(f"{path.stem}: best epoch {best}, validation loss {history['val_loss'][best]:.4f}, "
          f"score {history['val_score'][best]:.4f}")
    save_checkpoint(path, model, extra={"val_loss": history["val_loss"][best]})
    return history["val_loss"][best]


def train_all(data, args, device):
    """Returns the chosen rate of each model. Finished models are only read back."""
    chosen = {}
    for kind in ("mask", "full", "cut"):
        losses = {lr: train_model(kind, lr, args.seeds[0], data, args, device) for lr in args.rates}
        chosen[kind] = min(losses, key=losses.get)
        for seed in args.seeds[1:]:
            train_model(kind, chosen[kind], seed, data, args, device)
    print("chosen rates:", chosen)
    return chosen


def load_trio(chosen, seed, args, device):
    models = {"mask": UNet(), "full": BreedNet("tuned"), "cut": BreedNet("tuned")}
    for kind, model in models.items():
        load_checkpoint(args.out / f"{kind}_lr{chosen[kind]}_seed{seed}.pt", model)
        model.to(device).eval()
    return models


# ---------- 3. The three systems ----------
@torch.no_grad()
def run_systems(models, loader, device):
    """Class probabilities of each system (N, 37), breeds, IoU per photo, share of the photo that is pet."""
    probs, breeds, ious, shares = {name: [] for name in SYSTEMS}, [], [], []
    for images, masks, labels in loader:
        images, masks = images.to(device), masks.to(device)
        predicted = models["mask"](images).argmax(1)
        inputs = {"none": images, "true": cut_out(images, masks), "predicted": cut_out(images, predicted)}
        for name, (model, view) in SYSTEMS.items():
            probs[name].append(models[model](inputs[view]).softmax(1).cpu())
        breeds.append(labels)
        ious += [mask_scores(p, m)["iou"] for p, m in zip(predicted.cpu(), masks.cpu())]
        shares.append((predicted == 1).float().mean(dim=(1, 2)).cpu())
    return ({name: torch.cat(p).numpy() for name, p in probs.items()}, torch.cat(breeds).numpy(),
            np.array(ious), torch.cat(shares).numpy())


# ---------- 4. "Not sure" ----------
def risk_and_share(confidence, right):
    """Sort by confidence. For every cut: the threshold, the share answered, the error among the answered."""
    order = np.argsort(-confidence, kind="stable")
    sure, ok = confidence[order], right[order].astype(float)
    answered = np.arange(1, len(ok) + 1)
    error = 1 - np.cumsum(ok) / answered
    last = np.append(sure[1:] != sure[:-1], True)               # equal confidences must be cut together
    return sure[last], (answered / len(ok))[last], error[last]


def choose_threshold(confidence, right, limit=ERROR_LIMIT):
    """The threshold that answers most photos while the error stays within the limit."""
    thresholds, share, error = risk_and_share(confidence, right)
    allowed = np.flatnonzero(error <= limit)
    return float(thresholds[allowed[-1]]) if len(allowed) else math.inf     # inf: never answer


# ---------- 5. Grad-CAM and saliency ----------
def grad_cam(model, image, target=None):
    """Heatmap (H, W) from 0 to 1 for one image (3, H, W), and the class it explains."""
    model.eval()
    with torch.no_grad():
        maps = model.features(image[None])                      # (1, 512, 7, 7)
    maps.requires_grad_(True)
    scores = model.classify(maps)[0]
    target = int(scores.argmax()) if target is None else target
    slope, = torch.autograd.grad(scores[target], maps)
    weights = slope.mean(dim=(2, 3), keepdim=True)              # one weight per map
    heat = F.relu((weights * maps).sum(1, keepdim=True)).detach()
    heat = F.interpolate(heat, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return heat / heat.max().clamp_min(1e-8), target


def pixel_saliency(model, image, target, copies=16, spread=0.1, seed=0):
    """Size of the slope of the class score for every pixel (H, W), averaged over noisy copies, 0 to 1."""
    model.eval()
    noise = torch.randn(copies, *image.shape, generator=torch.Generator().manual_seed(seed)).to(image.device)
    noisy = (image + spread * noise).requires_grad_(True)
    slope, = torch.autograd.grad(model(noisy)[:, target].sum(), noisy)
    heat = slope.mean(0).abs().amax(0)                          # average, then the strongest colour
    return heat / heat.max().clamp_min(1e-8)


# ---------- 6. Commands ----------
def show(name, values):
    mean, low, high = mean_range(values)
    print(f"{name}: {mean:.4f} (range {low:.4f} to {high:.4f})")
    return {"mean": mean, "low": low, "high": high}


def compare(chosen, data, args, device):
    """Accuracy of the three systems and the paired gains. Also returns what the first seed predicted."""
    loader = DataLoader(PetScenes(*data, args.root, "all"), batch_size=args.batch_size, num_workers=4)
    runs = [run_systems(load_trio(chosen, seed, args, device), loader, device) for seed in args.seeds]
    right = {name: np.array([probs[name].argmax(1) == breeds for probs, breeds, _, _ in runs], dtype=float)
             for name in SYSTEMS}
    report = {name: {**show(f"accuracy, {name}", r.mean(0)), "per_seed": r.mean(1).tolist()}
              for name, r in right.items()}
    for a, b in (("full", "predicted"), ("full", "true"), ("predicted", "true")):
        gain = right[b] - right[a]
        report[f"{b} minus {a}"] = {**show(f"{b} minus {a}", gain.mean(0)), "per_seed": gain.mean(1).tolist()}
        print("  per seed:", [round(float(g), 4) for g in gain.mean(1)])
    report["mask IoU per photo"] = show("mask IoU per photo", np.mean([r[2] for r in runs], axis=0))
    return report, runs[0]


def choose(chosen, val, args, device):
    report, (probs, breeds, _, _) = compare(chosen, val, args, device)
    gain = report["predicted minus full"]
    system = "predicted" if gain["low"] > 0 and min(gain["per_seed"]) > 0 else "full"
    confidence, right = probs[system].max(1), probs[system].argmax(1) == breeds
    threshold = choose_threshold(confidence, right)
    settings = {"system": system, "threshold": threshold if math.isfinite(threshold) else 2.0,
                "rates": chosen, "seed": args.seeds[0]}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    print("settings:", settings, "| answers", f"{(confidence >= settings['threshold']).mean():.1%} of the validation photos")


def test(chosen, args, device, items):
    if (args.out / "test.json").exists():
        raise SystemExit(f"{args.out / 'test.json'} exists. The test was already used.")
    settings = json.loads((args.out / "settings.json").read_text())
    report, (probs, breeds, _, shares) = compare(chosen, items, args, device)
    p = probs[settings["system"]]
    confidence, right = p.max(1), p.argmax(1) == breeds
    answered = (confidence >= settings["threshold"]) & (shares >= SMALLEST_PET)
    report["settings"] = settings
    report["share answered"] = show("share answered", answered)
    if answered.sum() > 1:
        report["error among answered"] = show("error among answered", ~right[answered])
    _, share, error = risk_and_share(confidence, right)
    report["error at share"] = {str(s): float(error[np.searchsorted(share, s - 1e-9)]) for s in (0.5, 0.7, 0.8, 0.9, 1.0)}
    print("error when only the surest part is answered:", report["error at share"])
    (args.out / "test.json").write_text(json.dumps(report, indent=2))
    print("wrote", args.out / "test.json")


def errors(chosen, val, args, device, classes, count=30):
    """A random sample of validation mistakes: photo with predicted outline, Grad-CAM and saliency side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    form = args.out / "errors.csv"
    if form.exists():
        raise SystemExit(f"{form} exists and may hold your notes. Move it away first.")
    settings = json.loads((args.out / "settings.json").read_text())
    models = load_trio(chosen, settings["seed"], args, device)
    scenes = PetScenes(*val, args.root, "all")
    probs, breeds, _, _ = run_systems(models, DataLoader(scenes, batch_size=args.batch_size), device)
    p = probs[settings["system"]]
    wrong = np.random.default_rng(0).permutation(np.flatnonzero(p.argmax(1) != breeds))[:count]
    if len(wrong) == 0:
        raise SystemExit("no mistakes on these photos")
    figure, axes = plt.subplots(len(wrong), 3, figsize=(7.5, 2.6 * len(wrong)), squeeze=False)
    with form.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["photo", "label", "guess", "probability", "heat on pet", "pet share of photo", f"cause: {CAUSES}"])
        for (left, right, fine), i in zip(axes, wrong):
            image, mask, breed = scenes[int(i)]
            image = image.to(device)
            with torch.no_grad():
                predicted = models["mask"](image[None]).argmax(1)[0]
            seen = cut_out(image, predicted) if settings["system"] == "predicted" else image
            breed_model = models[SYSTEMS[settings["system"]][0]]
            heat, guess = grad_cam(breed_model, seen)
            fine.imshow(pixel_saliency(breed_model, seen, guess).cpu(), cmap="gray", vmin=0, vmax=1)
            fine.set_title("saliency", fontsize=7)
            heat, pet = heat.cpu(), mask != 0
            on_pet = (heat[pet].sum() / heat.sum().clamp_min(1e-8)).item()
            writer.writerow([scenes.names[i], classes[breed], classes[guess], f"{p[i].max():.2f}", f"{on_pet:.2f}",
                             f"{pet.float().mean():.2f}", ""])
            left.imshow(image.cpu().permute(1, 2, 0))
            left.contour(predicted.cpu().numpy(), levels=[0.5], colors="yellow", linewidths=1)
            left.set_title(f"{scenes.names[i]}", fontsize=7)
            right.imshow(seen.cpu().permute(1, 2, 0))
            right.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            right.set_title(f"guess {classes[guess]} {p[i].max():.2f}", fontsize=7)
            left.axis("off")
            right.axis("off")
            fine.axis("off")
    figure.tight_layout()
    figure.savefig(args.out / "errors.png", dpi=110)
    plt.close(figure)
    print("wrote", form, "and", args.out / "errors.png")


@torch.no_grad()
def inspect(path, args, device, classes):
    settings = json.loads((args.out / "settings.json").read_text())
    models = load_trio(settings["rates"], settings["seed"], args, device)
    photo = Image.open(path).convert("RGB")
    image = to_tensor(photo, crop_box(*photo.size, train=False)).to(device)[None]
    mask = models["mask"](image).argmax(1)
    seen = cut_out(image, mask) if settings["system"] == "predicted" else image
    probs = models[SYSTEMS[settings["system"]][0]](seen).softmax(1)[0].cpu()
    pet = (mask == 1).float().mean().item()
    if pet < SMALLEST_PET:
        print("not sure: I see no pet")
    elif probs.max().item() < settings["threshold"]:
        best = probs.topk(3)
        print("not sure. Closest:", ", ".join(f"{classes[i]} ({p:.0%})" for p, i in zip(best.values, best.indices.tolist())))
    else:
        print(f"{classes[int(probs.argmax())]} ({probs.max():.0%})")
    target = Path(path).with_name(Path(path).stem + "_mask.png")
    Image.fromarray((mask[0].cpu().numpy() * 255).astype(np.uint8)).save(target)
    print("wrote", target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "choose", "errors", "test", "photo"])
    parser.add_argument("photo", nargs="?")
    parser.add_argument("--root", default="data")
    parser.add_argument("--out", default=Path("runs/project_pets"), type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    args.rates, args.seeds, args.epochs = (RATES[1:2], [0], 1) if args.quick else (RATES, [0, 1, 2], 15)
    if args.quick:
        args.out = args.out.with_name(args.out.name + "_quick")
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print("device:", device)

    names, breeds = pet_items(args.root)
    names = np.array(names)
    classes = [names[np.flatnonzero(breeds == k)[0]].rsplit("_", 1)[0].replace("_", " ") for k in range(37)]
    if args.command == "photo":
        if not args.photo:
            raise SystemExit("name a photo")
        return inspect(args.photo, args, device, classes)
    train_ids, val_ids = (take(part, 3 if args.quick else None) for part in breed_split(breeds, seed=0))
    data = ((names[train_ids], breeds[train_ids]), (names[val_ids], breeds[val_ids]))
    chosen = train_all(data, args, device)                      # finished models are only read back
    if args.command == "choose":
        choose(chosen, data[1], args, device)
    elif args.command == "errors":
        errors(chosen, data[1], args, device, classes)
    elif args.command == "test":
        test(chosen, args, device, data[1] if args.quick else pet_items(args.root, "test"))


if __name__ == "__main__":
    main()
