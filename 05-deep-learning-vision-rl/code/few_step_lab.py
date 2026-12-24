"""Lesson 5.39: flow matching, a transformer block for it, and drawing in one or a few steps.

What was tried: `hand` passes, and `points --quick` was run on a CPU to see that the code
works. The full `points` lab and `pictures` have not been run.

    python code/few_step_lab.py hand                  # every sum of the lesson, no downloads
    python code/few_step_lab.py points                # eight spots, three seeds, on a CPU
    python code/few_step_lab.py pictures "a red boot" # needs a graphics card and diffusers, large download

Needs torch and numpy. It imports diffusion_lab.py of lesson 5.37, which needs torchvision for its
own picture lab.
"""
import argparse
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from diffusion_lab import eight_spots, spot_scores, time_embedding


# ---------- the path ----------

def mix(x0, noise, t):
    """A place on the straight line: t = 0 is data, t = 1 is noise. t has shape (B, 1)."""
    return (1 - t) * x0 + t * noise


def exact_speed(x, t):
    """The best possible speed when all data is -1 or +1, equally often. t is a number above 0."""
    clean = torch.tanh((1 - t) * x / t ** 2)
    return (x - clean) / t


def walk(speed, x, steps):
    """From noise to data in equal steps against the speed. speed(x, t, r) also sees the goal r."""
    times = [1 - i / steps for i in range(steps + 1)]
    for t, r in zip(times, times[1:]):
        x = x - (t - r) * speed(x, t, r)
    return x


def shift_time(t, s):
    """Move levels towards noise for larger pictures. s = 1 changes nothing."""
    return s * t / (1 + (s - 1) * t)


def keep_known(x, original, noise, mask, t):
    """Inpainting: where mask is 0, put back the original picture at the noise level t."""
    return mask * x + (1 - mask) * mix(original, noise, t)


# ---------- a diffusion transformer block ----------

class DiTBlock(nn.Module):
    """The block of lesson 5.25, steered by the time vector. At the start it changes nothing."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.steer = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)

    def forward(self, x, time):                        # x (B, tokens, dim), time (B, dim)
        move1, stretch1, gate1, move2, stretch2, gate2 = self.steer(time)[:, None].chunk(6, dim=-1)
        y = self.norm1(x) * (1 + stretch1) + move1
        x = x + gate1 * self.attn(y, y, y, need_weights=False)[0]
        y = self.norm2(x) * (1 + stretch2) + move2
        return x + gate2 * self.mlp(y)


# ---------- points in the plane ----------

class SpeedNet(nn.Module):
    """Speed at place x and time t. With a goal r below t: the average speed from t down to r."""

    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(nn.Linear(2 + 2 * width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t, r):
        t = torch.as_tensor(t, dtype=x.dtype).expand(len(x))
        r = torch.as_tensor(r, dtype=x.dtype).expand(len(x))
        waves = [time_embedding(1000 * v, self.width) for v in (t, r)]
        return self.net(torch.cat([x, *waves], dim=1))


def now(model):
    """Use a model as an ordinary speed: the goal is the present moment."""
    return lambda x, t, r: model(x, t, t)


def train(model, batch, steps, lr):
    """batch() returns inputs (x, t, r) and the target speed."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        inputs, target = batch()
        loss = F.mse_loss(model(*inputs), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def from_pairs(x0, noise=None, size=512):
    """Flow matching. Without noise, each point gets fresh noise. With it, the pairs stay fixed."""
    def batch():
        pick = torch.randint(len(x0), (size,))
        e = torch.randn(size, 2) if noise is None else noise[pick]
        t = torch.rand(size, 1)
        return (mix(x0[pick], e, t), t[:, 0], t[:, 0]), e - x0[pick]
    return batch


def from_paths(paths, size=512):
    """Average speed between two random times on the teacher's own paths (N, steps + 1, 2)."""
    steps = paths.shape[1] - 1
    def batch():
        pick = torch.randint(len(paths), (size,))
        early = torch.randint(0, steps, (size,))                      # closer to noise
        late = early + 1 + (torch.rand(size) * (steps - early)).long()
        t, r = 1 - early / steps, 1 - late / steps
        a, b = paths[pick, early], paths[pick, late]
        return (a, t, r), (a - b) / (t - r)[:, None]
    return batch


@torch.no_grad()
def record(speed, noise, steps):
    paths, x = [noise], noise
    for i in range(steps):
        t = 1 - i / steps
        x = x - speed(x, t, t) / steps
        paths.append(x)
    return torch.stack(paths, dim=1)


def points(quick):
    updates, many = (500, 5000) if quick else (10000, 50000)
    counts = (1, 2, 4, 50)
    torch.manual_seed(100)
    print("real points: close, least visited", spot_scores(eight_spots(4000)))
    for seed in range(1 if quick else 3):
        torch.manual_seed(seed)
        data = eight_spots(50000)
        teacher = train(SpeedNet(), from_pairs(data), updates, 1e-3)
        longer = train(copy.deepcopy(teacher).train(), from_pairs(data), updates, 5e-4)
        paths = record(now(teacher), torch.randn(many, 2), 50)
        straight = train(copy.deepcopy(teacher).train(),
                         from_pairs(paths[:, -1], paths[:, 0]), updates, 5e-4)
        jump = train(copy.deepcopy(teacher).train(), from_paths(paths), updates, 5e-4)
        start = torch.randn(4000, 2)
        for name, speed in (("teacher", now(teacher)), ("teacher, trained longer", now(longer)),
                            ("fixed pairs", now(straight)), ("average speed", jump)):
            for steps in counts:
                with torch.no_grad():
                    close, least = spot_scores(walk(speed, start, steps))
                print(f"seed {seed}, {name}, {steps} steps: close {close:.3f}, least visited {least:.3f}")


# ---------- a real model ----------

def pictures(prompt):
    """The same four starting noises with a model that was distilled to four steps."""
    try:
        from diffusers import Flux2KleinPipeline
    except ImportError as error:
        raise SystemExit(f"{error}. Install it with: uv pip install -U diffusers transformers accelerate")
    if not torch.cuda.is_available():
        raise SystemExit("this command needs an NVIDIA graphics card")
    pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B",
                                              torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    for steps in (1, 2, 4):
        for seed in range(4):
            image = pipe(prompt=prompt, height=1024, width=1024, guidance_scale=1.0,
                         num_inference_steps=steps,
                         generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            image.save(f"klein_{steps}steps_seed{seed}.png")


# ---------- hand sums ----------

def close(name, value, expected, tolerance=1e-3):
    if not np.allclose(value, expected, atol=tolerance):
        raise AssertionError(f"{name}: got {value}, the lesson says {expected}")
    print("ok:", name)


def hand():
    place, half = torch.tensor([0.25]), torch.tensor([0.5])
    odds = math.exp(-0.5 ** 2 / 2), math.exp(-1.5 ** 2 / 2)
    share = odds[0] / sum(odds)
    close("share of +1", share, 0.731)
    close("mean speed", share * -1.5 + (1 - share) * 2.5, -0.424)
    close("the formula agrees", exact_speed(place, 0.5).item(), -0.424)

    def best(x, t, r):
        return exact_speed(x, t)
    close("one step lands on the mean", walk(best, half, 1).item(), 0)
    close("two steps", walk(best, half, 2).item(), 0.462)
    close("many steps reach a data point", walk(best, torch.tensor([0.5, -0.5]), 1000), (1, -1))
    close("average speed of the two steps", (0.5 - 0.424) / 2, 0.038)
    close("shifted time", shift_time(0.5, 3), 0.75)
    ab = 0.36
    t = math.sqrt(1 - ab) / (math.sqrt(ab) + math.sqrt(1 - ab))
    close("level of lesson 5.37 as a time", t, 0.571)
    close("video tokens", 21 * 30 * 52, 32760)

    torch.manual_seed(0)
    block, x = DiTBlock(32, 4), torch.randn(2, 9, 32)
    close("a new block changes nothing", block(x, torch.randn(2, 32)).detach(), x)
    mask = torch.tensor([1.0, 0.0])
    close("inpainting keeps the known part", keep_known(torch.zeros(2), torch.ones(2), torch.zeros(2),
                                                        mask, 0.0), (0, 1))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("points").add_argument("--quick", action="store_true")
    commands.add_parser("pictures").add_argument("prompt")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "points":
        points(args.quick)
    else:
        pictures(args.prompt)


if __name__ == "__main__":
    main()
