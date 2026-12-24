"""Lab for lesson 7-NEW-2 (models that see, draw and speak). Checked on toy inputs only. No trained model is used.

uv pip install numpy
python code/any_to_any_lab.py codes   # small drawings rebuilt from codebooks of 4, 16 and 64 entries
python code/any_to_any_lab.py mask    # who may look at whom in a row of text and pictures
python code/any_to_any_lab.py check   # every sum that the lesson works out by hand
"""
import argparse
import math

import numpy as np

SIDE, PATCH = 32, 4


# ---------- 1. A picture as a row of codes ----------
def nearest_code(vectors, codebook):
    """For each vector, the number of the entry with the smallest squared distance."""
    return ((vectors[:, None] - codebook[None]) ** 2).sum(-1).argmin(1)


def rebuild(codes, codebook):
    return codebook[codes]


def picture_bits(side, factor, entries):
    """(tokens, bits) for a square picture with one code for factor x factor pixels."""
    tokens = (side // factor) ** 2
    return tokens, tokens * math.log2(entries)


def cut(picture):
    """(32, 32) becomes 64 patches of 16 numbers."""
    n = SIDE // PATCH
    return picture.reshape(n, PATCH, n, PATCH).transpose(0, 2, 1, 3).reshape(-1, PATCH * PATCH)


def join(patches):
    n = SIDE // PATCH
    return patches.reshape(n, n, PATCH, PATCH).transpose(0, 2, 1, 3).reshape(SIDE, SIDE)


def draw(rng):
    """A block of 9 to 12 pixels a side in the left half, and a leaning line one pixel wide in the right half."""
    block, line = np.zeros((SIDE, SIDE), bool), np.zeros((SIDE, SIDE), bool)
    top, left, size = rng.integers(0, 20), rng.integers(0, 4), rng.integers(9, 13)
    block[top:top + size, left:left + size] = True
    rows = np.arange(2, 30)
    line[rows, rng.integers(17, 22) + rows // rng.integers(3, 9)] = True
    return (block | line).astype(float), block, line


def learn_codebook(vectors, entries, rng, rounds=20):
    """k-means: give each vector to its nearest entry, then move the entry to the mean of its vectors."""
    different = np.unique(vectors, axis=0)
    codebook = different[rng.choice(len(different), entries, replace=False)].copy()
    for _ in range(rounds):
        codes = nearest_code(vectors, codebook)
        for k in range(entries):
            if (codes == k).any():
                codebook[k] = vectors[codes == k].mean(0)
    return codebook


def codes_part():
    rng = np.random.default_rng(0)
    train = np.concatenate([cut(draw(rng)[0]) for _ in range(300)])
    tests = [draw(rng) for _ in range(50)]                       # new drawings, not used for the codebook
    print("share of the ink that comes back (a pixel counts if it is above 0.5)")
    for entries in (4, 16, 64):
        codebook = learn_codebook(train, entries, np.random.default_rng(1))
        block_ink, line_ink = [], []
        for picture, block, line in tests:
            back = join(rebuild(nearest_code(cut(picture), codebook), codebook))
            block_ink.append((back[block] > 0.5).mean())
            line_ink.append((back[line] > 0.5).mean())
        print(f"{entries:3d} entries  block {np.mean(block_ink):.2f}  line {np.mean(line_ink):.2f}")
        print("\n".join("".join("#" if v > 0.5 else "." for v in r) for r in back))
    print("the last test drawing itself")
    print("\n".join("".join("#" if v > 0.5 else "." for v in r) for r in tests[-1][0]))


# ---------- 2. Who may look at whom ----------
def mixed_mask(kinds):
    """kinds such as "ttpppt": t is text, each unbroken run of p is one picture. mask[i, j]: may i look at j?"""
    n = len(kinds)
    mask = np.tril(np.ones((n, n), bool))                        # everybody looks back
    start = 0
    for i in range(1, n + 1):
        if i == n or kinds[i] != kinds[start]:
            if kinds[start] == "p":
                mask[start:i, start:i] = True                    # inside one picture, both ways
            start = i
    return mask


def count_pairs(mask):
    return int(mask.sum())


def mask_part():
    for kinds in ("ttpppt", "pptt", "ttppptpp"):
        mask = mixed_mask(kinds)
        plain = np.tril(np.ones_like(mask))
        print(f"{kinds}: {count_pairs(mask)} pairs, {count_pairs(plain)} with a plain causal mask")
        for kind, row in zip(kinds, mask):
            print("  ", kind, " ".join("x" if v else "." for v in row))


# ---------- 3. The voice ----------
def talker_steps(seconds, rate=12.5):
    return math.ceil(seconds * rate)


def check_part():
    assert picture_bits(384, 16, 16_384) == (576, 8_064)         # Janus-Pro
    assert 384 * 384 * 24 == 3_538_944 and round(3_538_944 / 8_064) == 439
    assert picture_bits(512, 16, 8_192) == (1_024, 13_312)       # Chameleon: 1,024 tokens for 512 x 512
    assert picture_bits(256, 16, 8_192) == (256, 3_328)          # exercise 1
    book = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], float)
    assert nearest_code(np.array([[0, 1, 0, 0], [1, 1, 1, 0]], float), book).tolist() == [0, 1]
    assert mixed_mask("ttpppt").sum(1).tolist() == [1, 2, 5, 5, 5, 6]
    assert count_pairs(mixed_mask("ttpppt")) == 24 and count_pairs(mixed_mask("tttttt")) == 21
    assert count_pairs(mixed_mask("pptt")) == 11                 # exercise 2
    two = mixed_mask("pptpp")                                    # exercise 5, with a marker between the pictures
    assert two[3, 0] and not two[0, 3]
    assert talker_steps(8) == 100 and talker_steps(20) == 250
    picture = draw(np.random.default_rng(0))[0]
    assert (join(cut(picture)) == picture).all()
    print("all sums agree with the lesson")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["codes", "mask", "check"])
    {"codes": codes_part, "mask": mask_part, "check": check_part}[parser.parse_args().part]()
