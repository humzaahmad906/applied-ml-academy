"""Not run yet. Lesson 5.21: train, resume and test Fashion-MNIST classifiers from one plan file.

Run from the course's code/ folder:

    python code/project_trainer/trainer.py train     # check, then every planned run; start it again after a crash
    python code/project_trainer/trainer.py errors    # 20 validation mistakes to read by hand
    python code/project_trainer/trainer.py copies    # test images with a near-copy in the training part
    python code/project_trainer/trainer.py test      # once
    python code/project_trainer/trainer.py all       # everything above, in this order

Add --quick for a small run in its own folder. It never touches the test images.
Needs: torch, torchvision, numpy, matplotlib. The tests also need pytest.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnn_lab import SmallCNN                                                                # noqa: E402
from training_lab import (fashion_loaders, fit, load_checkpoint, pick_device, save_checkpoint,  # noqa: E402
                          set_seed)

HERE = Path(__file__).resolve().parent
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


# ---------- models ----------
def build_model(name):
    """(B, 1, 28, 28) -> (B, 10)."""
    if name == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    if name == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    if name == "cnn":
        return SmallCNN(in_channels=1, num_classes=10)
    raise ValueError(f"unknown model: {name}")


def fit_one_batch(model, images, labels, lr=0.003, steps=500):
    """Train on the same few images again and again. Returns the first and the last loss."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses[0], losses[-1]


# ---------- one run that can be stopped and continued ----------
def seed_epoch(train_loader, seed, epoch):
    """Make everything random in this epoch depend only on (seed, epoch)."""
    number = 1000 * seed + epoch
    set_seed(number)
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(number)


def train_run(config, loaders, folder, device, stop_after=None):
    """Train one model. Continues from folder/last.pt if it exists. Returns the saved state."""
    folder = Path(folder)
    train, val = loaders[:2]
    loss_fn = nn.CrossEntropyLoss()

    set_seed(config["seed"])
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"] * len(train))
    state = {"config": config, "epochs_done": 0, "train_loss": [], "val_loss": [], "val_score": []}

    if (folder / "last.pt").exists():
        state = load_checkpoint(folder / "last.pt", model, optimizer)
        if state["config"] != config:
            raise SystemExit(f"{folder} was made with other settings. Move it away, or restore the plan.")
        scheduler.load_state_dict(state["scheduler"])

    end = config["epochs"] if stop_after is None else min(stop_after, config["epochs"])
    for epoch in range(state["epochs_done"], end):
        seed_epoch(train, config["seed"], epoch)
        history = fit(model, train, val, loss_fn, optimizer, epochs=1, device=device, scheduler=scheduler)
        if not math.isfinite(history["val_loss"][0]):
            raise SystemExit(f"{folder}: the validation loss is not a number in epoch {epoch}. See lesson 5.18.")
        for key in ("train_loss", "val_loss", "val_score"):
            state[key].append(history[key][0])
        state["epochs_done"] = epoch + 1
        state["scheduler"] = scheduler.state_dict()
        if state["val_loss"][-1] == min(state["val_loss"]):
            save_checkpoint(folder / "best.pt", model, extra={"config": config, "epoch": epoch})
        save_checkpoint(folder / "last.pt", model, optimizer, extra=state)      # last, so a crash repeats the epoch
    return state


# ---------- the plan ----------
def trials(plan):
    """Every setting we allow ourselves to try. All with the first seed."""
    shared = {key: plan[key] for key in ("epochs", "batch_size", "weight_decay", "split_seed")}
    return [{"model": m, "lr": lr, "seed": plan["seeds"][0], **shared} for m in plan["models"] for lr in plan["rates"]]


def run_folder(out, config):
    return out / f"{config['model']}_lr{config['lr']}_seed{config['seed']}"


def train_all(plan, loaders, out, device):
    """Do every run that is not finished. Returns the chosen setting of each model, one config per seed."""
    results = [(config, train_run(config, loaders, run_folder(out, config), device)) for config in trials(plan)]
    chosen = {}
    for name in plan["models"]:
        mine = [(min(state["val_loss"]), config) for config, state in results if config["model"] == name]
        loss, best = min(mine, key=lambda pair: pair[0])
        print(f"{name}: lowest validation loss per rate", {c["lr"]: round(v, 4) for v, c in mine}, "chosen:", best["lr"])
        if len(mine) > 2 and best["lr"] in (min(plan["rates"]), max(plan["rates"])):
            print(f"  note: {best['lr']} is at the edge of the planned rates. Say so in the report.")
        chosen[name] = [{**best, "seed": seed} for seed in plan["seeds"]]
        for config in chosen[name]:
            train_run(config, loaders, run_folder(out, config), device)
    return chosen


def check(plan, loaders, device):
    """Before any long run: can each model learn 32 images by heart?"""
    images, labels = next(iter(loaders[0]))
    images, labels = images[:32].to(device), labels[:32].to(device)
    for name in plan["models"]:
        set_seed(0)
        first, last = fit_one_batch(build_model(name).to(device), images, labels)
        print(f"{name}: one batch, loss {first:.3f} at the start (ln 10 = 2.303), {last:.3f} at the end")
        if not last < first / 4:
            raise SystemExit(f"{name} cannot fit 32 images. Something is wired wrongly. See lesson 5.18.")


# ---------- predictions and ranges ----------
def everything(loader):
    batches = list(loader)
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


@torch.no_grad()
def predict(config, out, loader, device):
    """Class probabilities (N, 10) from the best checkpoint of one run, in loader order."""
    model = build_model(config["model"]).to(device)
    load_checkpoint(run_folder(out, config) / "best.pt", model)
    model.eval()
    return torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in loader]).numpy()


def mean_range(values):
    """Mean of one number per image, with its 95% range (lesson 7.5)."""
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / math.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


def show(name, values):
    mean, low, high = mean_range(values)
    print(f"{name}: {mean:.4f} (range {low:.4f} to {high:.4f})")
    return {"mean": mean, "low": low, "high": high}


# ---------- near-copies ----------
def closest(queries, library, chunk=500):
    """For each query image: similarity (at most 1) and position of the most similar library image."""
    def ready(x):
        x = x.flatten(1)
        x = x - x.mean(1, keepdim=True)                   # ignore overall brightness
        return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)   # ignore contrast

    library = ready(library)
    best = [(part @ library.T).max(1) for part in ready(queries).split(chunk)]
    return torch.cat([b.values for b in best]), torch.cat([b.indices for b in best])


def copies(plan, loaders, out):
    train_images, _ = everything(loaders[0])
    test_images, _ = everything(loaders[2])
    similarity, where = closest(test_images, train_images)
    np.save(out / "similarity.npy", similarity.numpy())
    mark = plan["copy_similarity"]
    print(f"{(similarity >= mark).float().mean():.2%} of these images have a training image with similarity {mark} or more")
    near = (similarity - mark).abs().argsort()[:12]       # the pairs around the mark are the ones to judge
    pictures = torch.stack([test_images[near], train_images[where[near]]], 1).flatten(0, 1)
    titles = [t for i in near.tolist() for t in (f"held out {i}", f"train {similarity[i]:.3f}")]
    save_sheet(pictures, titles, out / "copies.png", columns=6)


def save_sheet(images, titles, path, columns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = math.ceil(len(images) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        axis.set_title(title, fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("wrote", path)


# ---------- errors and the test ----------
def errors(chosen, loaders, out, device, count=20):
    """A random sample of validation mistakes of the CNN, as a picture and a form to fill in."""
    images, labels = everything(loaders[1])
    probs = predict(chosen["cnn"][0], out, loaders[1], device)
    guess = probs.argmax(1)
    wrong = np.flatnonzero(guess != labels.numpy())
    sample = np.random.default_rng(0).permutation(wrong)[:count]
    form = out / "errors.csv"
    if form.exists():
        print(f"{form} exists and may hold your notes. Move it away to make a new one.")
        return
    with form.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["number", "label", "guess", "probability", "cause"])
        for i in sample:
            writer.writerow([i, CLASSES[labels[i]], CLASSES[guess[i]], f"{probs[i].max():.2f}", ""])
    titles = [f"{i}: {CLASSES[labels[i]]}\nguess {CLASSES[guess[i]]}" for i in sample]
    save_sheet(images[torch.as_tensor(sample)], titles, out / "errors.png", columns=5)


def test(plan, chosen, loaders, out, device):
    if (out / "test.json").exists():
        raise SystemExit(f"{out / 'test.json'} exists. The test was already used.")
    if not (out / "similarity.npy").exists():
        raise SystemExit("Run copies first.")
    _, labels = everything(loaders[2])
    labels = labels.numpy()
    # hits[name] has one row per seed and one column per image, 1 where the model was right
    hits = {name: np.array([predict(c, out, loaders[2], device).argmax(1) == labels for c in configs], dtype=float)
            for name, configs in chosen.items()}
    clean = np.load(out / "similarity.npy") < plan["copy_similarity"]

    report = {"rates": {name: configs[0]["lr"] for name, configs in chosen.items()}}
    for name, h in hits.items():
        report[name] = show(f"{name} accuracy", h.mean(0))
        report[name]["per_seed"] = h.mean(1).tolist()
        report[name]["recall"] = {CLASSES[k]: float(h[:, labels == k].mean()) for k in range(10)}
        print("  per seed:", [round(v, 4) for v in report[name]["per_seed"]])
        print("  recall per class:", {k: round(v, 3) for k, v in report[name]["recall"].items()})
    for a, b in (("linear", "mlp"), ("linear", "cnn"), ("mlp", "cnn")):
        gain = hits[b] - hits[a]
        report[f"{b} minus {a}"] = show(f"{b} minus {a}", gain.mean(0))
        report[f"{b} minus {a}"]["per_seed"] = gain.mean(1).tolist()
        report[f"{b} minus {a}, no near-copies"] = show("  without near-copies", gain.mean(0)[clean])
        print("  per seed:", [round(float(v), 4) for v in gain.mean(1)])
    (out / "test.json").write_text(json.dumps(report, indent=2))
    print("wrote", out / "test.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "errors", "copies", "test", "all"])
    parser.add_argument("--plan", default=HERE / "plan.json", type=Path)
    parser.add_argument("--out", default=Path("runs/project_trainer"), type=Path)
    parser.add_argument("--root", default="data")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text())
    limit = None
    if args.quick:
        plan.update(rates=plan["rates"][1:3], seeds=plan["seeds"][:2], epochs=2)
        args.out, limit = args.out.with_name(args.out.name + "_quick"), 2000
    if len(trials(plan)) > 12:
        raise SystemExit("The plan allows at most 12 trials.")
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print("device:", device)

    loaders = fashion_loaders(batch_size=plan["batch_size"], seed=plan["split_seed"], root=args.root, limit=limit)
    if args.quick:
        loaders = (loaders[0], loaders[1], loaders[1])    # the validation part stands in for the test part
    if args.command in ("train", "all"):
        check(plan, loaders, device)
    if args.command == "copies":
        return copies(plan, loaders, args.out)
    chosen = train_all(plan, loaders, args.out, device)   # finished runs are only read back
    if args.command in ("errors", "all"):
        errors(chosen, loaders, args.out, device)
    if args.command == "all":
        copies(plan, loaders, args.out)
    if args.command in ("test", "all"):
        test(plan, chosen, loaders, args.out, device)


if __name__ == "__main__":
    main()
