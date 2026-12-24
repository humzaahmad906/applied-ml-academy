"""Convolution by hand, then with channels, then a shift test. The full lab was run on 25 December 2026.

Run: python code/convolution_lab.py            (CPU, no download)
     python code/convolution_lab.py --quick    (fewer random checks)
"""
import argparse

import numpy as np
import torch
from torch.nn import functional as F


# ---------- 1. Sizes ----------
def output_size(n, k, stride=1, padding=0, dilation=1):
    """How many places the kernel can stand along one axis."""
    reach = dilation * (k - 1) + 1
    return (n + 2 * padding - reach) // stride + 1


# ---------- 2. One channel in, one map out ----------
def conv2d_single(image, kernel, stride=1, padding=0):
    """image (H, W), kernel (kh, kw). Slide, multiply, add."""
    image = np.pad(image, padding)                      # zeros on all four sides
    kh, kw = kernel.shape
    rows = output_size(image.shape[0], kh, stride)
    cols = output_size(image.shape[1], kw, stride)
    out = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            top, left = i * stride, j * stride
            patch = image[top:top + kh, left:left + kw]
            out[i, j] = (patch * kernel).sum()
    return out


# ---------- 3. Many channels in, many maps out ----------
def conv2d(images, weight, bias=None, stride=1, padding=0):
    """images (C_in, H, W), weight (C_out, C_in, kh, kw) -> (C_out, H', W')."""
    maps = []
    for o, filt in enumerate(weight):                   # one filter makes one map
        total = sum(conv2d_single(channel, kernel, stride, padding)
                    for channel, kernel in zip(images, filt, strict=True))
        maps.append(total + (0.0 if bias is None else bias[o]))
    return np.stack(maps)


# ---------- 4. Checks ----------
def hand_example():
    image = np.tile([0.0, 0.0, 1.0, 1.0, 1.0], (5, 1))
    kernel = np.tile([1.0, 0.0, -1.0], (3, 1))
    return image, kernel


def largest_gap(trials, seed=0):
    """Largest difference from PyTorch over random shapes, strides and paddings."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        c_in, c_out = rng.integers(1, 5, size=2)
        k, stride = rng.integers(1, 6), rng.integers(1, 4)
        padding = rng.integers(0, 3)
        h, w = rng.integers(8, 15, size=2)              # h and w differ on purpose
        x = rng.normal(size=(c_in, h, w))
        weight = rng.normal(size=(c_out, c_in, k, k))
        bias = rng.normal(size=c_out)
        ours = conv2d(x, weight, bias, stride, padding)
        theirs = F.conv2d(torch.from_numpy(x)[None], torch.from_numpy(weight),
                          torch.from_numpy(bias), stride=int(stride),
                          padding=int(padding))[0].numpy()
        assert ours.shape == theirs.shape
        worst = max(worst, float(np.abs(ours - theirs).max()))
    return worst


# ---------- 5. Lab: shift then filter, or filter then shift ----------
def shift_gap(scene, kernel, pixels, stride=1, padding=0, size=28, start=6):
    """Photograph a scene twice, the second time moved right by `pixels`.

    Filter both photos. Slide the first map right by each whole number of cells
    from 0 to `pixels`, and return the smallest mean gap on the shared columns,
    with the gap in each of those columns.
    """
    first = scene[start:start + size, start:start + size]
    moved = scene[start:start + size, start - pixels:start - pixels + size]
    a = conv2d_single(first, kernel, stride, padding)
    b = conv2d_single(moved, kernel, stride, padding)
    best = None
    for cells in range(pixels + 1):
        width = a.shape[1] - cells
        columns = np.abs(b[:, cells:] - a[:, :width]).mean(axis=0)
        if best is None or columns.mean() < best[0]:
            best = (float(columns.mean()), cells, columns)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    image, kernel = hand_example()
    print("hand example, no padding\n", conv2d_single(image, kernel))
    print("hand example, padding 1\n", conv2d_single(image, kernel, padding=1))
    print("largest gap to F.conv2d:", largest_gap(5 if args.quick else 50))

    rng = np.random.default_rng(0)
    scene = rng.random((40, 40))
    kernel = rng.normal(size=(3, 3))
    settings = [("stride 1, no padding, 1 pixel", 1, 1, 0),
                ("stride 1, padding 1,  1 pixel", 1, 1, 1),
                ("stride 2, no padding, 1 pixel", 1, 2, 0),
                ("stride 2, no padding, 2 pixels", 2, 2, 0)]
    for name, pixels, stride, padding in settings:
        gap, cells, columns = shift_gap(scene, kernel, pixels, stride, padding)
        print(f"{name}: best match after {cells} cells, mean gap {gap:.6f}")
        print("   gap in the first, middle and last shared column:",
              np.round(columns[[0, len(columns) // 2, -1]], 6))


if __name__ == "__main__":
    main()
