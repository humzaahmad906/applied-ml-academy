"""Lesson 5.39: latent diffusion and guidance. Only `hand` has been run (25 December 2026).

    python code/latent_diffusion_lab.py hand              # sums from the lesson, no downloads
    python code/latent_diffusion_lab.py lab               # Fashion-MNIST, scored on validation images
    python code/latent_diffusion_lab.py lab --final       # the same on test images, once, at the end
    python code/latent_diffusion_lab.py pretrained        # Stable Diffusion 1.5, a large download

Add --quick to `lab` for a small check that the code works, and --minutes for the
training time of each method. Needs torch, torchvision and numpy, and diffusers,
transformers and accelerate for `pretrained`.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from diffusion_lab import (NoiseUNet, frechet, judge_outputs, make_alpha_bar, picture_tensors,
                           sample, train_denoiser, train_judge)
from training_lab import fashion_loaders, pick_device, set_seed


# ---------- the autoencoder ----------

def kl_to_normal(mean, logvar):
    """KL from N(mean, exp(logvar)) to N(0, 1), one number per latent value."""
    return 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar)


def layer(inside, outside, stride=1):
    return nn.Sequential(nn.Conv2d(inside, outside, 3, stride=stride, padding=1),
                         nn.GroupNorm(8, outside), nn.SiLU())


class VAE(nn.Module):
    """(B,1,32,32) to a mean and log-variance of shape (B,4,8,8), and back."""

    def __init__(self, latent=4, width=32):
        super().__init__()
        self.encoder = nn.Sequential(
            layer(1, width), layer(width, 2 * width, 2), layer(2 * width, 4 * width, 2),
            nn.Conv2d(4 * width, 2 * latent, 3, padding=1))
        self.decoder = nn.Sequential(
            layer(latent, 4 * width), nn.Upsample(scale_factor=2), layer(4 * width, 2 * width),
            nn.Upsample(scale_factor=2), layer(2 * width, width), nn.Conv2d(width, 1, 3, padding=1))

    def encode(self, x):
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        return mean, logvar.clamp(-20, 10)

    def decode(self, z):
        return self.decoder(z)


def vae_loss(x, rebuilt, mean, logvar, beta):
    """Both parts are summed over a picture, then averaged over the batch."""
    error = ((x - rebuilt) ** 2).flatten(1).sum(1)
    leash = kl_to_normal(mean, logvar).flatten(1).sum(1)
    return (error + beta * leash).mean()


def train_vae(vae, data, seconds, beta=0.01, batch=128, lr=1e-3):
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        x = data[torch.randint(len(data), (batch,), device=data.device)]
        mean, logvar = vae.encode(x)
        z = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        loss = vae_loss(x, vae.decode(z), mean, logvar, beta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return vae.eval()


@torch.no_grad()
def in_parts(function, data, batch=500):
    return torch.cat([function(part) for part in data.split(batch)])


# ---------- guidance ----------

def guided(model, labels, scale):
    """Turn a labelled model into the (x, t) form that sample() expects."""
    nothing = torch.full_like(labels, model.num_classes)

    def predict(x, t):
        if scale == 1:
            return model(x, t, labels)
        both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([nothing, labels]))
        without, with_label = both.chunk(2)
        return without + scale * (with_label - without)
    return predict


def draw_labelled(model, start, labels, alpha_bar, scale, steps=50, clip=None, batch=250):
    return torch.cat([sample(guided(model, y, scale), x, alpha_bar, steps, clip=clip)
                      for x, y in zip(start.split(batch), labels.split(batch))])


# ---------- scores ----------

def class_spread(features, labels):
    """Mean squared distance to the middle of the own class, averaged over the classes."""
    parts = [features[labels == c] for c in np.unique(labels)]
    return float(np.mean([((p - p.mean(0)) ** 2).sum(1).mean() for p in parts]))


def paired_range(a, b, draws=5000, seed=0):
    """95% bootstrap range for mean(b) - mean(a), the same pictures in both."""
    gain = np.asarray(b, float) - np.asarray(a, float)
    pick = np.random.default_rng(seed).integers(len(gain), size=(draws, len(gain)))
    return np.percentile(gain[pick].mean(1), [2.5, 97.5])


# ---------- commands ----------

def hand():
    print("KL", kl_to_normal(torch.tensor(1.0), torch.tensor(0.25).log()).item())
    for scale in (0, 1, 3):
        print("guided noise at scale", scale, 0.2 + scale * (0.5 - 0.2))
    clear, vague = 0.1, 0.1
    for scale in (1, 3, 7):
        a, b = clear * 0.9 ** scale, vague * 0.5 ** scale
        print("scale", scale, "share of clear pictures", a / (a + b))


def lab(quick, final, minutes):
    from torchvision.utils import save_image
    device = pick_device()
    budget = 20 if quick else 60 * minutes
    set_seed(0)
    loaders = fashion_loaders(limit=2000 if quick else None)
    train, train_y = picture_tensors(loaders[0], device)
    held_out, held_y = picture_tensors(loaders[2 if final else 1], device)
    half = 250 if quick else len(held_out) // 2
    other, other_y = held_out[half:2 * half], held_y[half:2 * half].cpu()
    judge = train_judge(loaders[0], loaders[1], 1 if quick else 10, device)
    target = judge_outputs(judge, held_out[:half])[0]
    asked = torch.arange(half, device=device) % 10

    def report(name, pictures, labels):
        features, chosen = judge_outputs(judge, pictures)
        hits = (chosen == labels.cpu()).float().numpy()
        print(f"{name}: class match {hits.mean():.3f}, "
              f"spread {class_spread(features, labels.cpu().numpy()):.3f}, "
              f"Frechet {frechet(features, target):.4f}")
        return hits

    report("other real pictures", other, other_y)
    ab = make_alpha_bar().to(device)
    width = 16 if quick else 64
    for seed in range(1 if quick else 3):
        set_seed(seed)
        begin = time.perf_counter()
        vae = train_vae(VAE().to(device), train, 0.2 * budget)
        report(f"seed {seed} real pictures through the VAE",
               in_parts(lambda x: vae.decode(vae.encode(x)[0]), other), other_y)
        means = in_parts(lambda x: vae.encode(x)[0], train)
        scale_factor = 1 / means.std()
        net = NoiseUNet(4, width, levels=2, num_classes=10).to(device)
        latent_model = train_denoiser(net, means * scale_factor, ab, labels=train_y,
                                      seconds=budget - (time.perf_counter() - begin))
        set_seed(seed + 1000)
        net = NoiseUNet(1, width, levels=3, num_classes=10).to(device)
        pixel_model = train_denoiser(net, train, ab, labels=train_y, seconds=budget)

        set_seed(seed + 2000)
        z = torch.randn(half, 4, 8, 8, device=device)
        x = torch.randn(half, 1, 32, 32, device=device)
        plain = {}
        for scale in (1, 3, 7):
            made = {
                "latent": in_parts(vae.decode, draw_labelled(
                    latent_model, z, asked, ab, scale) / scale_factor),
                "pixel": draw_labelled(pixel_model, x, asked, ab, scale, clip=1.0)}
            for kind, pictures in made.items():
                hits = report(f"seed {seed} {kind} guidance {scale}", pictures, asked)
                plain.setdefault(kind, hits)
                if scale > 1:
                    low, high = paired_range(plain[kind], hits)
                    print(f"  class match against guidance 1: {low:+.3f} to {high:+.3f}")
                save_image(pictures[:40], f"latent_seed{seed}_{kind}_{scale}.png",
                           nrow=10, normalize=True, value_range=(-1, 1))


def pretrained(prompt):
    from diffusers import StableDiffusionPipeline
    from torchvision.transforms.functional import to_tensor
    from torchvision.utils import save_image
    device = pick_device()
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device)
    print("latent channels", pipe.unet.config.in_channels, "size", pipe.unet.config.sample_size,
          "scaling factor", pipe.vae.config.scaling_factor)
    rows = []
    for scale in (1.0, 3.0, 7.5):
        starts = [torch.Generator("cpu").manual_seed(i) for i in range(4)]
        rows += pipe(prompt, num_images_per_prompt=4, guidance_scale=scale,
                     num_inference_steps=50, generator=starts).images
    save_image(torch.stack([to_tensor(image) for image in rows]), "guidance_grid.png", nrow=4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["hand", "lab", "pretrained"])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--final", action="store_true", help="score on test images")
    parser.add_argument("--minutes", type=float, default=30, help="training time of each method")
    parser.add_argument("--prompt", default="a red leather boot on a wooden table")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "lab":
        lab(args.quick, args.final, args.minutes)
    else:
        pretrained(args.prompt)


if __name__ == "__main__":
    main()
