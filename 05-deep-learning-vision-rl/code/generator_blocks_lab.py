"""Lesson 5-NEW-2: the blocks of a diffusion transformer, and two ways for words to reach a picture.

What was tried: `check` passes, and the number of updates in `lab` was chosen by running it on a laptop CPU.

    python code/generator_blocks_lab.py check         # every sum of the lesson, no training
    python code/generator_blocks_lab.py lab --quick   # a few updates, one seed: does the code work?
    python code/generator_blocks_lab.py lab           # cross-attention against joint attention, on a CPU

Needs torch and numpy. It imports few_step_lab.py and vit_lab.py, which need torchvision for other labs.
"""
import argparse

import torch
import torch.nn.functional as F
from torch import nn

from diffusion_lab import time_embedding
from few_step_lab import DiTBlock, mix, walk
from vit_lab import cut_patches

COLOURS = {"red": (1, -1, -1), "green": (-1, 1, -1), "blue": (-1, -1, 1), "yellow": (1, 1, -1)}
WORDS = [*COLOURS, "left", "right"]
PAINT = torch.tensor(list(COLOURS.values()), dtype=torch.float32)


# ---------- the parts ----------

def put_back(tokens, side, patch):
    """The reverse of cut_patches: (B, side * side, C * patch * patch) -> (B, C, H, W)."""
    b, _, size = tokens.shape
    c = size // patch ** 2
    x = tokens.reshape(b, side, side, c, patch, patch)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, side * patch, side * patch)


def count_weights(module):
    return sum(p.numel() for p in module.parameters())


def pairs(picture_tokens, text_tokens):
    """How many pairs attention compares when both kinds stand in one row."""
    return (picture_tokens + text_tokens) ** 2


class CrossBlock(nn.Module):
    """The picture asks the text, then an ordinary DiT block follows. The text never changes."""

    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ask = nn.MultiheadAttention(dim, heads, batch_first=True)
        nn.init.zeros_(self.ask.out_proj.weight)            # the same safe start as the gates
        self.block = DiTBlock(dim, heads)

    def forward(self, x, text, time):
        x = x + self.ask(self.norm(x), text, text, need_weights=False)[0]
        return self.block(x, time), text


class Stream(nn.Module):
    """All weights that one kind of token owns inside a joint block."""

    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.steer = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)


class JointBlock(nn.Module):
    """Two sets of weights, one attention over the joined row."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.picture, self.text = Stream(dim), Stream(dim)

    def forward(self, x, text, time):
        streams, rows = (self.picture, self.text), (x, text)
        steers = [s.steer(time)[:, None].chunk(6, dim=-1) for s in streams]
        asked = []
        for s, row, (move, stretch, *_) in zip(streams, rows, steers):
            y = s.qkv(s.norm1(row) * (1 + stretch) + move)              # (B, tokens, 3 * dim)
            asked.append(y.unflatten(-1, (3, self.heads, -1)))
        q, k, v = torch.cat(asked, dim=1).permute(2, 0, 3, 1, 4)        # each (B, heads, all tokens, size)
        mixed = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        results = []
        for s, row, part, (_, _, gate1, move, stretch, gate2) in zip(
                streams, rows, mixed.split([x.shape[1], text.shape[1]], dim=1), steers):
            row = row + gate1 * s.out(part)
            results.append(row + gate2 * s.mlp(s.norm2(row) * (1 + stretch) + move))
        return tuple(results)


class TinyDiT(nn.Module):
    """Noisy latent (B, 3, 8, 8), time (B,) and four words (B, 4) -> speed (B, 3, 8, 8)."""

    def __init__(self, block, dim, heads=2, depth=3, side=4, patch=2, channels=3):
        super().__init__()
        self.dim, self.side, self.patch = dim, side, patch
        size = channels * patch ** 2
        self.embed = nn.Linear(size, dim)
        self.places = nn.Parameter(torch.randn(1, side * side, dim))
        self.words = nn.Embedding(len(WORDS), dim)
        self.order = nn.Parameter(torch.randn(1, 4, dim))       # as large as the words, or the order is hard to see
        self.clock = nn.Sequential(nn.Linear(dim, dim), nn.SiLU())
        self.blocks = nn.ModuleList([block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, size)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, t, words):
        x = self.embed(cut_patches(x, self.patch)) + self.places
        text = self.words(words) + self.order
        time = self.clock(time_embedding(1000 * t, self.dim))
        for block in self.blocks:
            x, text = block(x, text, time)
        return put_back(self.head(self.norm(x)), self.side, self.patch)


# ---------- the colour task ----------

def colour_place_data(n, seed):
    """Latents (n, 3, 8, 8) with one coloured square in each half, four words (n, 4), and the two
    colours (n, 2), left first. Half of the prompts name the right side first."""
    rng = torch.Generator().manual_seed(seed)
    left = torch.randint(4, (n,), generator=rng)
    right = (left + torch.randint(1, 4, (n,), generator=rng)) % 4              # never the same colour
    latents = torch.zeros(n, 3, 8, 8)
    rows = torch.randint(0, 6, (n, 2), generator=rng)
    columns = torch.randint(0, 2, (n, 2), generator=rng) + torch.tensor([0, 4])
    for i in range(n):
        for colour, row, column in zip((left[i], right[i]), rows[i], columns[i]):
            latents[i, :, row:row + 3, column:column + 3] = PAINT[colour][:, None, None]
    said_left, said_right = torch.full((n,), WORDS.index("left")), torch.full((n,), WORDS.index("right"))
    left_first = torch.stack([left, said_left, right, said_right], dim=1)
    right_first = torch.stack([right, said_right, left, said_left], dim=1)
    flip = torch.rand(n, 1, generator=rng) < 0.5
    return latents, torch.where(flip, right_first, left_first), torch.stack([left, right], dim=1)


def read_colours(latents):
    """In each half, find the strongest 3 x 3 window and name the nearest colour: (n, 2)."""
    found = []
    for half in latents.chunk(2, dim=3):
        windows = F.avg_pool2d(half, 3, stride=1).flatten(2)                   # (n, 3, windows)
        best = windows.norm(dim=1).argmax(dim=1)
        colour = windows[torch.arange(len(half)), :, best]
        found.append(torch.cdist(colour, PAINT).argmin(dim=1))
    return torch.stack(found, dim=1)


def train(model, data, updates, seed, report, size=128):
    """Train as a flow model. Call `report(step, model)` after each third of the updates."""
    latents, words, _ = data
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
    for step in range(1, updates + 1):
        pick = torch.randint(len(latents), (size,), generator=rng)
        noise = torch.randn(size, *latents.shape[1:], generator=rng)
        t = torch.rand(size, generator=rng)
        noisy = mix(latents[pick], noise, t[:, None, None, None])
        loss = F.mse_loss(model(noisy, t, words[pick]), noise - latents[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step in (updates // 3, 2 * updates // 3, updates):
            report(step, model)


# Widths chosen so that both models have about the same number of weights.
MODELS = {"cross-attention": (CrossBlock, 64), "joint attention": (JointBlock, 50)}


def lab(quick):
    updates, seeds = (21, 1) if quick else (600, 3)
    data = colour_place_data(20000, seed=100)
    _, words, wanted = colour_place_data(1000, seed=200)
    start = torch.randn(1000, 3, 8, 8, generator=torch.Generator().manual_seed(300))
    for seed in range(seeds):
        for name, (block, dim) in MODELS.items():
            def report(step, model):
                with torch.no_grad():
                    drawn = walk(lambda x, t, r: model(x, torch.full((len(x),), t), words), start, 20)
                found = read_colours(drawn)
                right, swapped = (found == wanted).all(1), (found == wanted.flip(1)).all(1)
                print(f"seed {seed}, {name}, {step} updates: both right {right.float().mean():.3f}, "
                      f"swapped {swapped.float().mean():.3f}", flush=True)

            torch.manual_seed(seed)
            model = TinyDiT(block, dim)
            print(f"seed {seed}, {name}, {count_weights(model)} weights")
            train(model, data, updates, seed, report)


# ---------- the sums of the lesson ----------

def same(name, value, expected):
    if abs(value - expected) > 1e-6 * max(1, abs(expected)):
        raise AssertionError(f"{name}: got {value}, the lesson says {expected}")
    print("ok:", name)


def check():
    torch.manual_seed(0)
    latent = torch.randn(2, 4, 32, 32)
    tokens = cut_patches(latent, 2)
    same("256 tokens", tokens.shape[1], 256)
    same("16 numbers per token", tokens.shape[2], 16)
    same("64 tokens with patches of 4", cut_patches(latent, 4).shape[1], 64)
    same("cut and put back", (put_back(tokens, 16, 2) - latent).abs().max().item(), 0)

    after_norm = 0.5 * (1 + 0.2) + 0.1
    same("shift and stretch", after_norm, 0.7)
    same("gate at a half", 2 + 0.5 * 2.1, 3.05)
    same("one steer layer", count_weights(nn.Linear(1152, 6 * 1152)), 7_969_536)
    same("28 steer layers", 28 * 7_969_536, 223_147_008)
    same("Z-Image, one full layer", 3840 * 4 * 3840 + 4 * 3840, 58_997_760)
    same("Z-Image, the small part", 256 * 4 * 3840 + 4 * 3840, 3_947_520)
    same("pairs with text", pairs(4096, 154), 18_062_500)
    same("exercise 2", count_weights(nn.Linear(768, 6 * 768)), 3_543_552)
    same("exercise 3", pairs(1024, 154), 1_387_684)

    x, text, time = torch.randn(2, 9, 32), torch.randn(2, 4, 32), torch.randn(2, 32)
    same("a new DiT block changes nothing", (DiTBlock(32, 4)(x, time) - x).abs().max().item(), 0)
    for block in (CrossBlock(32, 4), JointBlock(32, 4)):
        new_x, new_text = block(x, text, time)
        change = (new_x - x).abs().max() + (new_text - text).abs().max()
        same(f"a new {type(block).__name__} changes nothing", change.item(), 0)

    # Only in the joint block can the text react to the picture. Open the gates to see it.
    for block, reacts in ((CrossBlock(32, 4), False), (JointBlock(32, 4), True)):
        for name, p in block.named_parameters():
            if name.endswith("steer.bias"):
                nn.init.ones_(p)
        moved = not torch.allclose(block(x, text, time)[1], block(x + torch.randn_like(x), text, time)[1])
        same(f"{type(block).__name__}: text reacts to the picture is {reacts}", moved, reacts)

    latents, words, colours = colour_place_data(200, seed=0)
    same("the reader is right on real latents", (read_colours(latents) == colours).float().mean().item(), 1)
    cross, joint = (count_weights(TinyDiT(block, dim)) for block, dim in MODELS.values())
    same("weights differ by less than 2 percent", abs(cross / joint - 1) < 0.02, True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("lab").add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        lab(args.quick)


if __name__ == "__main__":
    main()
