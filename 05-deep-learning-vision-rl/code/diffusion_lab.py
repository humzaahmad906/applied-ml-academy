"""Lesson 5.37: diffusion from scratch. This script has not been run yet,
except for a short check of the gan command on the CPU.

    python code/diffusion_lab.py hand              # sums from the lesson, no downloads
    python code/diffusion_lab.py library           # our sampler against diffusers, no downloads
    python code/diffusion_lab.py points            # 2D points, no downloads
    python code/diffusion_lab.py gan               # a GAN on the same points, no downloads
    python code/diffusion_lab.py images            # Fashion-MNIST, scored on validation images
    python code/diffusion_lab.py images --final    # the same on test images, once, at the end

Add --quick for a small check that the code works. Needs torch, torchvision and numpy,
and diffusers for the library check.
"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from cnn_lab import SmallCNN
from training_lab import evaluate, fashion_loaders, fit, pick_device, set_seed


# ---------- adding noise ----------

def make_alpha_bar(steps=1000, first=1e-4, last=0.02):
    """Share of the picture's variance that survives to each noise level."""
    betas = torch.linspace(first, last, steps)
    return torch.cumprod(1 - betas, dim=0)


def add_noise(x0, noise, t, alpha_bar):
    """x0 and noise (B, ...), t (B,) of int64: jump straight to level t."""
    ab = alpha_bar[t].reshape(-1, *[1] * (x0.dim() - 1))      # (B,) -> (B,1,1,1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


# ---------- removing noise ----------

def time_steps(total, steps):
    """Evenly spaced levels that always start at the noisiest one, total - 1."""
    return [round(total - i * total / steps) - 1 for i in range(steps)]


@torch.no_grad()
def sample(model, x, alpha_bar, steps, ddpm=False, clip=None):
    """Turn noise x into data. ddpm=False is DDIM: no new noise is added."""
    times = time_steps(len(alpha_bar), steps)
    for i, t in enumerate(times):
        now = alpha_bar[t]
        last = i + 1 == len(times)
        after = torch.ones_like(now) if last else alpha_bar[times[i + 1]]
        noise = model(x, torch.full((len(x),), t, device=x.device))
        clean = (x - (1 - now).sqrt() * noise) / now.sqrt()
        if clip is not None:
            clean = clean.clamp(-clip, clip)
            noise = (x - now.sqrt() * clean) / (1 - now).sqrt()
        fresh = (1 - after) / (1 - now) * (1 - now / after) if ddpm else torch.zeros_like(now)
        x = after.sqrt() * clean + (1 - after - fresh).clamp(min=0).sqrt() * noise
        if ddpm and not last:
            x = x + fresh.sqrt() * torch.randn_like(x)
    return x


def exact_two_points(alpha_bar):
    """The best possible noise prediction when all data is -1 or +1, equally often."""
    def predict(x, t):
        ab = alpha_bar[t].reshape(-1, *[1] * (x.dim() - 1))
        clean = torch.tanh(ab.sqrt() * x / (1 - ab))
        return (x - ab.sqrt() * clean) / (1 - ab).sqrt()
    return predict


# ---------- networks ----------

def time_embedding(t, size):
    """(B,) -> (B, size): sines and cosines from fast to slow."""
    speeds = torch.exp(-math.log(10000) * torch.arange(size // 2, device=t.device) / (size // 2))
    angles = t[:, None].float() * speeds[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class PointNet(nn.Module):
    """Noise prediction for points in the plane."""

    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(2 + width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, time_embedding(t, self.width)], dim=1))


class Block(nn.Module):
    def __init__(self, inside, outside, emb):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, inside), nn.SiLU(),
                                   nn.Conv2d(inside, outside, 3, padding=1))
        self.level = nn.Linear(emb, outside)
        self.second = nn.Sequential(nn.GroupNorm(8, outside), nn.SiLU(),
                                    nn.Conv2d(outside, outside, 3, padding=1))
        self.skip = nn.Conv2d(inside, outside, 1) if inside != outside else nn.Identity()

    def forward(self, x, emb):
        h = self.first(x) + self.level(emb)[:, :, None, None]
        return self.skip(x) + self.second(h)


class NoiseUNet(nn.Module):
    """(B, channels, H, W) and levels (B,) -> noise of the same shape.

    H and W must divide by 2 ** (levels - 1). With num_classes, label number
    num_classes means "no label", and is used when y is None.
    """

    def __init__(self, channels=1, width=64, levels=3, num_classes=None):
        super().__init__()
        sizes = [width * 2 ** i for i in range(levels)]
        emb = width * 4
        self.width, self.num_classes = width, num_classes
        self.embed = nn.Sequential(nn.Linear(width, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.label = nn.Embedding(num_classes + 1, width) if num_classes else None
        self.enter = nn.Conv2d(channels, width, 3, padding=1)
        self.down = nn.ModuleList([Block(s, s, emb) for s in sizes])
        self.shrink = nn.ModuleList(
            [nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(sizes, sizes[1:])])
        self.middle = Block(sizes[-1], sizes[-1], emb)
        self.grow = nn.ModuleList(
            [nn.Conv2d(b, a, 3, padding=1) for a, b in zip(sizes, sizes[1:])])
        self.up = nn.ModuleList([Block(2 * s, s, emb) for s in sizes])
        self.leave = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
                                   nn.Conv2d(width, channels, 3, padding=1))
        nn.init.zeros_(self.leave[-1].weight)      # first prediction is 0, first loss about 1
        nn.init.zeros_(self.leave[-1].bias)

    def forward(self, x, t, y=None):
        emb = time_embedding(t, self.width)
        if self.label is not None:
            y = torch.full_like(t, self.num_classes) if y is None else y
            emb = emb + self.label(y)
        emb = self.embed(emb)
        h, skips = self.enter(x), []
        for i, block in enumerate(self.down):
            h = block(h, emb)
            skips.append(h)
            if i < len(self.shrink):
                h = self.shrink[i](h)
        h = self.middle(h, emb)
        for i in reversed(range(len(self.up))):
            h = self.up[i](torch.cat([h, skips[i]], dim=1), emb)
            if i > 0:
                h = self.grow[i - 1](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.leave(h)


# ---------- training ----------

def train_denoiser(model, data, alpha_bar, steps=None, seconds=None, batch=128, lr=2e-4,
                   labels=None, drop=0.1, decay=0.999):
    """Stop after `steps` updates or `seconds` of time. Returns the averaged model.

    data is one tensor already on the device. If labels are given, a share `drop`
    of them is replaced by "no label" (used in lesson 5.38).
    """
    if (steps is None) == (seconds is None):
        raise ValueError("give either steps or seconds")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay))
    model.train()
    start, step = time.perf_counter(), 0
    while (step < steps) if steps is not None else (time.perf_counter() - start < seconds):
        pick = torch.randint(len(data), (batch,), device=data.device)
        x0 = data[pick]
        t = torch.randint(len(alpha_bar), (batch,), device=data.device)
        noise = torch.randn_like(x0)
        extra = ()
        if labels is not None:
            y = labels[pick].clone()
            y[torch.rand(batch, device=data.device) < drop] = model.num_classes
            extra = (y,)
        loss = F.mse_loss(model(add_noise(x0, noise, t, alpha_bar), t, *extra), noise)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update_parameters(model)
        step += 1
        if step % 500 == 0:
            print(f"  update {step}: loss of this batch {loss.item():.4f}")
    return copy.deepcopy(average.module).eval()


@torch.no_grad()
def loss_by_level(model, data, alpha_bar, bands=5, batch=256):
    """Mean loss in equal bands of noise level, with the loss of the one-pixel rule."""
    rows, size, spread = [], len(alpha_bar) // bands, data.var()
    for band in range(bands):
        x0 = data[torch.randint(len(data), (batch,), device=data.device)]
        t = torch.randint(band * size, (band + 1) * size, (batch,), device=data.device)
        noise = torch.randn_like(x0)
        loss = F.mse_loss(model(add_noise(x0, noise, t, alpha_bar), t), noise).item()
        signal = alpha_bar[t] * spread
        rule = (signal / (signal + 1 - alpha_bar[t])).mean().item()
        rows.append((band * size, (band + 1) * size - 1, loss, rule))
    return rows


# ---------- pictures and scores ----------

def picture_tensors(loader, device):
    """All pictures of a loader as (N,1,32,32) in -1 to 1, and their labels."""
    images, labels = zip(*[(x, y) for x, y in loader])
    images = F.pad(torch.cat(images), (2, 2, 2, 2))
    return (images * 2 - 1).to(device), torch.cat(labels).to(device)


def for_judge(images):
    """Back to 28x28 and 0 to 1, the form the classifier was trained on."""
    return ((images[:, :, 2:-2, 2:-2] + 1) / 2).clamp(0, 1)


def train_judge(train, val, epochs, device):
    judge = SmallCNN()
    fit(judge, train, val, nn.CrossEntropyLoss(), torch.optim.AdamW(judge.parameters(), lr=1e-3),
        epochs=epochs, device=device)
    return judge.eval()


@torch.no_grad()
def judge_outputs(judge, images, batch=500):
    """Returns the features before the last linear layer, and the chosen classes."""
    head = [m for m in judge.modules() if isinstance(m, nn.Linear)][-1]
    seen = []
    hook = head.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    chosen = [judge(for_judge(part)).argmax(1) for part in images.split(batch)]
    hook.remove()
    return torch.cat(seen).cpu().double().numpy(), torch.cat(chosen).cpu()


def frechet(a, b):
    """Distance between two feature clouds (N, D), each described by mean and covariance."""
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    values, vectors = np.linalg.eigh(ca)
    root = (vectors * np.sqrt(values.clip(0))) @ vectors.T
    cross = np.sqrt(np.linalg.eigvalsh(root @ cb @ root).clip(0)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * cross)


@torch.no_grad()
def nearest(images, train, batch=100):
    """Pixel distance to the closest training picture, and which one it is."""
    flat = train.flatten(1)
    best = [torch.cdist(part.flatten(1), flat).min(dim=1) for part in images.split(batch)]
    return torch.cat([b.values for b in best]), torch.cat([b.indices for b in best])


@torch.no_grad()
def draw(model, start, alpha_bar, steps, ddpm=False, clip=1.0, batch=250):
    return torch.cat([sample(model, part, alpha_bar, steps, ddpm, clip)
                      for part in start.split(batch)])


# ---------- commands ----------

def hand():
    ab = torch.cumprod(1 - torch.tensor([0.1, 0.2, 0.5]), dim=0)
    x0, noise = torch.tensor([[1.0]]), torch.tensor([[0.5]])
    x = add_noise(x0, noise, torch.tensor([1]), ab)
    print("products", ab.tolist(), "noisy", x.item())
    clean = (x - (1 - ab[1]).sqrt() * noise) / ab[1].sqrt()
    print("recovered", clean.item())
    print("DDIM", (ab[0].sqrt() * clean + (1 - ab[0]).sqrt() * noise).item())
    print("DDPM mean", ((x - 0.2 / (1 - ab[1]).sqrt() * noise) / math.sqrt(0.8)).item())
    print("two points, start 0.5:", sample(exact_two_points(ab), torch.tensor([[0.5]]), ab, 3).item())

    set_seed(0)
    ab = make_alpha_bar()
    start = torch.randn(2000, 1)
    for ddpm in (False, True):
        end = sample(exact_two_points(ab), start, ab, 1000, ddpm)
        print("DDPM" if ddpm else "DDIM", "furthest from -1 or +1:", (end.abs() - 1).abs().max().item(),
              "share at +1:", (end > 0).float().mean().item())


def library():
    from diffusers import DDIMScheduler
    set_seed(0)
    ab = make_alpha_bar()
    predict, start = exact_two_points(ab), torch.randn(1000, 1)
    scheduler = DDIMScheduler(num_train_timesteps=1000, clip_sample=False,
                              timestep_spacing="trailing")
    scheduler.set_timesteps(50)
    x = start
    for t in scheduler.timesteps:
        x = scheduler.step(predict(x, t), t, x).prev_sample
    print("largest difference:", (x - sample(predict, start, ab, 50)).abs().max().item())


def eight_spots(n, spread=0.1):
    """Points around eight centres on a circle. Each coordinate has variance of about 1."""
    angle = torch.randint(8, (n,)) * math.pi / 4
    centre = math.sqrt(2) * torch.stack([angle.cos(), angle.sin()], dim=1)
    return centre + spread * torch.randn(n, 2)


def spot_scores(points, spread=0.1):
    """Share of points close to a centre, and the share held by the least visited centre."""
    angle = torch.arange(8) * math.pi / 4
    centres = math.sqrt(2) * torch.stack([angle.cos(), angle.sin()], dim=1)
    distance, spot = torch.cdist(points.cpu(), centres).min(dim=1)
    close = distance < 3 * spread
    return close.float().mean().item(), torch.bincount(spot[close], minlength=8).min().item() / len(points)


def points(quick):
    ab, updates, n = make_alpha_bar(), 200 if quick else 20000, 4000
    set_seed(100)
    print("real points: close, least visited", spot_scores(eight_spots(n)))
    for seed in range(1 if quick else 3):
        set_seed(seed)
        model = train_denoiser(PointNet(), eight_spots(50000), ab, steps=updates, lr=1e-3)
        start = torch.randn(n, 2)
        for steps in (1, 10, 50, 1000):
            print(f"seed {seed} DDIM {steps}: close, least visited",
                  spot_scores(sample(model, start, ab, steps)))
        print(f"seed {seed} DDPM 1000: close, least visited",
              spot_scores(sample(model, start, ab, 1000, ddpm=True)))


def images(quick, final):
    from torchvision.utils import save_image
    device = pick_device()
    set_seed(0)
    loaders = fashion_loaders(limit=2000 if quick else None)
    train, train_y = picture_tensors(loaders[0], device)
    held_out = picture_tensors(loaders[2 if final else 1], device)[0]
    half = 250 if quick else len(held_out) // 2
    reference, other = held_out[:half], held_out[half:2 * half]

    judge = train_judge(loaders[0], loaders[1], 1 if quick else 10, device)
    print("judge accuracy on validation", evaluate(judge, loaders[1], nn.CrossEntropyLoss(), device)[1])
    target = judge_outputs(judge, reference)[0]

    def report(name, pictures):
        distance = nearest(pictures, train)[0].median().item()
        score = frechet(judge_outputs(judge, pictures)[0], target)
        print(f"{name}: Frechet {score:.4f}, median distance to training set {distance:.3f}")

    report("other real pictures", other)
    means = torch.stack([train[train_y == c].mean(0) for c in range(10)])
    report("average picture of each class", means[torch.arange(half) % 10])

    ab = make_alpha_bar().to(device)
    for seed in range(1 if quick else 3):
        set_seed(seed)
        net = NoiseUNet(width=16 if quick else 64).to(device)
        model = train_denoiser(net, train, ab, steps=50 if quick else 30000)
        for low, high, loss, rule in loss_by_level(model, other, ab):
            print(f"levels {low} to {high}: loss {loss:.4f}, one-pixel rule {rule:.4f}")
        start = torch.randn(half, 1, 32, 32, device=device)
        for steps in ((2, 5) if quick else (10, 50, 1000)):
            made = draw(model, start, ab, steps)
            report(f"seed {seed} DDIM {steps}", made)
            match = train[nearest(made[:8], train)[1]]
            save_image(torch.cat([made[:8], match]), f"diffusion_seed{seed}_ddim{steps}.png",
                       nrow=8, normalize=True, value_range=(-1, 1))
        report(f"seed {seed} DDPM", draw(model, start, ab, 5 if quick else 1000, ddpm=True))


def train_gan(data, steps, report, batch=256, lr=2e-4):
    """Two small networks against each other. Calls report(step, generator) ten times."""
    def network(outputs):
        return nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, outputs))

    g, d = network(2), network(1)                              # random numbers -> point, point -> z
    opt_g, opt_d = (torch.optim.Adam(net.parameters(), lr=lr, betas=(0.5, 0.999)) for net in (g, d))
    for step in range(1, steps + 1):
        real = data[torch.randint(len(data), (batch,))]
        fake = g(torch.randn(batch, 2))
        loss_d = (F.softplus(-d(real)) + F.softplus(d(fake.detach()))).mean()
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        loss_g = F.softplus(-d(fake)).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if step % (steps // 10) == 0:
            report(step, g)
    return g


def gan(quick):
    print("real points: close, least visited", spot_scores(eight_spots(4000)))
    for seed in range(1 if quick else 3):
        set_seed(seed)

        def report(step, g):
            with torch.no_grad():
                print(f"seed {seed} step {step}: close, least visited", spot_scores(g(torch.randn(4000, 2))))

        train_gan(eight_spots(50000), 200 if quick else 20000, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["hand", "library", "points", "gan", "images"])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--final", action="store_true", help="score on test images")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "library":
        library()
    elif args.command == "points":
        points(args.quick)
    elif args.command == "gan":
        gan(args.quick)
    else:
        images(args.quick, args.final)


if __name__ == "__main__":
    main()
