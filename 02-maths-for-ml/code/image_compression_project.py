"""Project 3: compress a photo with the SVD and compare it with JPEG. Run once on a CPU without errors.

Lesson 2.27. Needs numpy, scikit-learn and Pillow.
Usage:
  python code/image_compression_project.py check
  python code/image_compression_project.py grey
  python code/image_compression_project.py report china.jpg --target 30
"""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

from svd_lab import rebuild, truncate

OUT = Path("image_project_out")


def psnr(original, copy):
    """Peak signal-to-noise ratio in decibels, for values from 0 to 255."""
    mse = np.mean((original.astype(np.float64) - copy.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def payload_bytes(height, width, k, channels=3):
    """Bytes for U, s and Vt of every channel, stored as float32."""
    return channels * k * (height + width + 1) * 4


def to_bytes(values):
    """Clip to the legal range first, then round, then convert."""
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


def split_channels(image):
    """(m, n, 3) -> three full SVDs, one for each colour."""
    full = min(image.shape[:2])
    return [truncate(image[:, :, c].astype(np.float64), full) for c in range(3)]


def choose_k(parts, shape, target):
    """Smallest k whose dropped squares give at least `target` dB, from the singular values alone."""
    allowed = 255**2 / 10 ** (target / 10) * np.prod(shape)
    squares = sum(s**2 for _, s, _ in parts)               # the three colours together
    dropped = squares.sum() - np.cumsum(squares)           # dropped[i]: what is lost with k = i + 1
    return int(np.argmax(dropped <= allowed)) + 1


def save(path, parts, k):
    arrays = {}
    for c, (U, s, Vt) in enumerate(parts):
        arrays[f"U{c}"] = U[:, :k].astype(np.float32)
        arrays[f"s{c}"] = s[:k].astype(np.float32)
        arrays[f"Vt{c}"] = Vt[:k].astype(np.float32)
    np.savez(path, **arrays)


def load(path):
    with np.load(path) as f:
        channels = [rebuild(f[f"U{c}"], f[f"s{c}"], f[f"Vt{c}"]) for c in range(3)]
    return to_bytes(np.stack(channels, axis=2))


def shrink_and_enlarge(image, budget):
    """Baseline 1: store a smaller photo of at most `budget` bytes, then enlarge it."""
    height, width = image.shape[:2]
    scale = min(1.0, (budget / image.size) ** 0.5)
    small_size = max(1, int(width * scale)), max(1, int(height * scale))   # Pillow: width first
    small = Image.fromarray(image).resize(small_size, Image.Resampling.BICUBIC)
    copy = np.asarray(small.resize((width, height), Image.Resampling.BICUBIC))
    return copy, small_size[0] * small_size[1] * 3


def jpeg_versions(image):
    """Every quality from 1 to 95: (bytes, PSNR, file content)."""
    versions = []
    for quality in range(1, 96):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=quality, optimize=True)
        copy = np.asarray(Image.open(buffer))
        versions.append((len(buffer.getvalue()), psnr(image, copy), buffer.getvalue()))
    return versions


def check():
    """The hand sums from the lesson, and two pictures that do not compress."""
    assert payload_bytes(427, 640, 20, channels=1) == 85_440
    assert np.isclose(payload_bytes(427, 640, 20) / (427 * 640 * 3), 0.313, atol=1e-3)
    assert payload_bytes(427, 640, 63) < 427 * 640 * 3 < payload_bytes(427, 640, 64)
    assert np.isclose(psnr(np.zeros((2, 2)), np.full((2, 2), 10)), 28.13, atol=0.01)

    diagonal = np.eye(60)
    _, s, _ = truncate(diagonal, 60)
    assert np.allclose(s, 1)
    assert np.isclose(np.sum((diagonal - rebuild(*truncate(diagonal, 15))) ** 2), 45)

    level = np.zeros((60, 60))
    level[30] = 1
    assert np.allclose(rebuild(*truncate(level, 1)), level)

    noise = np.random.default_rng(0).normal(size=(60, 60))
    _, s, _ = truncate(noise, 60)
    print(f"noise: the first 6 of 60 pieces keep {np.sum(s[:6] ** 2) / np.sum(s**2):.1%}")
    print("hand sums agree")


def load_photo(name):
    from sklearn.datasets import load_sample_image

    return load_sample_image(name)


def grey():
    """Milestone 1: one channel, and does the error match the dropped squares?"""
    channel = load_photo("china.jpg").mean(axis=2)
    U, s, Vt = truncate(channel, min(channel.shape))
    OUT.mkdir(exist_ok=True)
    for k in (5, 20, 60):
        copy = rebuild(U[:, :k], s[:k], Vt[:k])
        predicted, measured = np.sum(s[k:] ** 2), np.sum((channel - copy) ** 2)
        assert np.isclose(predicted, measured), "the dropped squares do not match the error"
        Image.fromarray(to_bytes(copy)).save(OUT / f"grey-k{k}.png")
        print(f"k={k:2d}  {psnr(channel, copy):.2f} dB before clipping")
    # Without the mean brightness, so that it can be compared with the noise in check().
    _, s, _ = truncate(channel - channel.mean(), len(s))
    first = len(s) // 10
    print(f"mean removed: the first {first} of {len(s)} pieces keep {np.sum(s[:first] ** 2) / np.sum(s**2):.1%}")


def report(name, target):
    image = load_photo(name)
    height, width = image.shape[:2]
    parts = split_channels(image)
    k = choose_k(parts, image.shape, target)

    OUT.mkdir(exist_ok=True)
    stem = Path(name).stem
    packed = OUT / f"{stem}.npz"
    save(packed, parts, k)
    copy = load(packed)                                    # judge what comes back from the disk
    quality = psnr(image, copy)
    budget = payload_bytes(height, width, k)
    dropped = sum(np.sum(s[k:] ** 2) for _, s, _ in parts)
    print(f"raw pixels         {image.size:>9,} bytes")
    print(f"SVD, k={k:<4d}        {budget:>9,} bytes  {quality:.2f} dB"
          f"  (before clipping and rounding {10 * np.log10(255**2 * image.size / dropped):.2f} dB)")
    print(f"  file on disk     {packed.stat().st_size:>9,} bytes")
    if budget >= image.size:
        print("  larger than the raw pixels: this is not compression")

    small, small_bytes = shrink_and_enlarge(image, budget)
    print(f"shrink and enlarge {small_bytes:>9,} bytes  {psnr(image, small):.2f} dB")

    versions = jpeg_versions(image)
    fitting = [v for v in versions if v[0] <= budget]
    if fitting:
        best = max(fitting, key=lambda v: v[1])
        print(f"JPEG, same budget  {best[0]:>9,} bytes  {best[1]:.2f} dB")
        (OUT / f"{stem}-same-budget.jpg").write_bytes(best[2])
    matching = [v for v in versions if v[1] >= quality]
    if matching:
        least = min(matching, key=lambda v: v[0])
        print(f"JPEG, same quality {least[0]:>9,} bytes  {least[1]:.2f} dB")

    Image.fromarray(copy).save(OUT / f"{stem}-svd.png")
    Image.fromarray(small).save(OUT / f"{stem}-small.png")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("grey")
    one = commands.add_parser("report")
    one.add_argument("photo", choices=["china.jpg", "flower.jpg"])
    one.add_argument("--target", type=float, default=30.0)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "grey":
        grey()
    else:
        report(args.photo, args.target)


if __name__ == "__main__":
    main()
