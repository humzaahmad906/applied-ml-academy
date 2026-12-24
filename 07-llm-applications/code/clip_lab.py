"""CLIP: the two-way loss, a tiny CLIP trained from zero, and a real one tested on what it can and cannot do.

uv pip install torch transformers pillow numpy pyarrow matplotlib
python code/clip_lab.py            # everything
python code/clip_lab.py toy        # only parts 1 and 2, no downloads
python code/clip_lab.py real       # only parts 3 and 4
python code/clip_lab.py reading    # only the reading test of part 4, on the CPU
"""
import io
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bm25_lab import bootstrap_diff
from testing_lab import mcnemar, wilson

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
IMAGES = "../images/"
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")   # else transformers downloads the weights twice


# ---------- 1. The loss ----------
def clip_loss(u, v, log_scale):
    """u[i] is image i, v[i] is its caption. Both already have length 1."""
    logits = log_scale.exp() * u @ v.T                 # every image against every caption
    right = torch.arange(len(u), device=u.device)
    pick_caption = F.cross_entropy(logits, right)      # softmax along each row
    pick_image = F.cross_entropy(logits.T, right)      # softmax down each column
    return (pick_caption + pick_image) / 2


def scale_gradient(S, log_scale):
    """The gradient for log_scale, by hand: scale x (average cosine under p - cosine of the right pair)."""
    scale = np.exp(log_scale)
    total = 0
    for M in (S, S.T):
        p = np.exp(scale * (M - M.max(axis=1, keepdims=True)))
        p /= p.sum(axis=1, keepdims=True)
        total += np.mean((p * M).sum(axis=1) - np.diag(M))
    return scale * total / 2


def part_loss():
    print("--- 1. The loss by hand: 2 images, 2 captions, temperature 0.1")
    S = np.array([[0.9, 0.7], [0.5, 0.6]])
    for name, M in (("images pick captions", S), ("captions pick images", S.T)):
        p = np.exp(M / 0.1) / np.exp(M / 0.1).sum(axis=1, keepdims=True)
        losses = -np.log(np.diag(p))
        print(f"{name}: chance given to the right one {np.diag(p).round(3)}, "
              f"losses {losses.round(3)}, mean {losses.mean():.3f}")
    print(f"gradient for log scale: {scale_gradient(S, np.log(10)):+.3f}")

    from transformers.models.clip.modeling_clip import image_text_contrastive_loss
    torch.manual_seed(0)
    u = F.normalize(torch.randn(32, 64, dtype=torch.float64), dim=1)
    v = F.normalize(u + 0.2 * torch.randn(32, 64, dtype=torch.float64), dim=1)
    t = torch.tensor(np.log(1 / 0.07), requires_grad=True)
    ours = clip_loss(u, v, t)
    theirs = image_text_contrastive_loss(t.exp() * v @ u.T)
    ours.backward()
    eps = 1e-5
    slope = (clip_loss(u, v, t.detach() + eps) - clip_loss(u, v, t.detach() - eps)).item() / (2 * eps)
    print(f"32 random pairs: our loss {ours.item():.6f}, transformers {theirs.item():.6f}")
    print(f"scale gradient: formula {scale_gradient((u @ v.T).numpy(), t.item()):+.6f}, "
          f"autograd {t.grad.item():+.6f}, brute-force slope {slope:+.6f}")


# ---------- 2. A tiny CLIP, trained from zero ----------
COLOURS = {"red": (.9, .1, .1), "green": (.1, .7, .2), "blue": (.1, .2, .9), "yellow": (.95, .85, .1),
           "purple": (.55, .1, .7), "orange": (1., .5, 0.), "black": (.05, .05, .05), "pink": (1., .6, .8)}
SHAPES = ["circle", "square", "triangle", "cross", "ring"]
OBJECTS = [(c, s) for c in range(len(COLOURS)) for s in range(len(SHAPES))]
PALETTE = torch.tensor(list(COLOURS.values()))
SIDE = 48


def caption(pair):
    (c1, s1), (c2, s2) = (OBJECTS[o] for o in pair)
    names = list(COLOURS)
    return f"{names[c1]} {SHAPES[s1]} left of {names[c2]} {SHAPES[s2]}"


def draw(pairs, gen):
    """pairs is (n, 2): the object on the left, the object on the right. Returns n small pictures."""
    n = len(pairs)
    objects = torch.tensor(OBJECTS)[pairs]                                    # n, 2, (colour, shape)
    ys, xs = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    picture = 0.8 + 0.2 * torch.rand(n, 1, 1, 1, generator=gen).expand(n, 3, SIDE, SIDE).clone()
    for side in (0, 1):
        r = 6 + 4 * torch.rand(n, 1, 1, generator=gen)
        x = (xs - (12 + 24 * side + 3 * (torch.rand(n, 1, 1, generator=gen) - .5))) / r
        y = (ys - (24 + 20 * (torch.rand(n, 1, 1, generator=gen) - .5))) / r
        d = (x ** 2 + y ** 2).sqrt()
        box = (x.abs() < 1) & (y.abs() < 1)
        masks = torch.stack([d < 1, box, box & (x.abs() < (y + 1) / 2),
                             box & ((x.abs() < .35) | (y.abs() < .35)), (d < 1) & (d > .55)], 1)
        mask = masks[torch.arange(n), objects[:, side, 1]][:, None]
        picture = torch.where(mask, PALETTE[objects[:, side, 0]][:, :, None, None], picture)
    return picture + 0.03 * torch.randn(picture.shape, generator=gen)


def words(pairs):
    """Five tokens: colour, shape, 'left of', colour, shape."""
    o = torch.tensor(OBJECTS)[pairs]
    k = len(COLOURS)
    return torch.stack([o[:, 0, 0], k + o[:, 0, 1], torch.full((len(o),), k + len(SHAPES)),
                        o[:, 1, 0], k + o[:, 1, 1]], 1)


class TinyCLIP(nn.Module):
    def __init__(self, scale, learn_scale):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 36, 64))
        self.word = nn.Embedding(len(COLOURS) + len(SHAPES) + 1, 64)
        self.place = nn.Parameter(torch.randn(5, 64) * 0.1)                   # so word order is visible
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0, batch_first=True)
        self.text = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(64, 64)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(scale))), requires_grad=learn_scale)

    def embed_images(self, x):
        return F.normalize(self.image(x), dim=1)

    def embed_text(self, tokens):
        return F.normalize(self.out(self.text(self.word(tokens) + self.place).mean(1)), dim=1)


def split_pairs():
    """Both orders of the same two objects go to the same side of the split."""
    n = len(OBJECTS)
    both = [(a, b) for a in range(n) for b in range(a + 1, n)]
    order = np.random.default_rng(0).permutation(len(both))
    test = [both[i] for i in order[:150]]
    return torch.tensor([both[i] for i in order[150:]]), torch.tensor(test)


@torch.no_grad()
def toy_test(model, test):
    """Three questions about pictures of object pairs that were never in training."""
    gen = torch.Generator().manual_seed(99)
    model.eval()
    pairs = torch.cat([test, test.flip(1)])
    u = model.embed_images(draw(pairs, gen).to(DEVICE)).cpu()
    right = model.embed_text(words(pairs).to(DEVICE)).cpu()
    swapped = right[torch.arange(len(pairs)).roll(len(test))]
    other = pairs.clone()                                                     # change one object, keep the order
    which = torch.randint(2, (len(pairs),), generator=gen)
    new = torch.randint(len(OBJECTS), (len(pairs),), generator=gen)
    while (clash := (new[:, None] == pairs).any(1)).any():
        new[clash] = torch.randint(len(OBJECTS), (int(clash.sum()),), generator=gen)
    other[torch.arange(len(pairs)), which] = new
    other = model.embed_text(words(other).to(DEVICE)).cpu()
    model.train()
    s = (u * right).sum(1)
    return {"object": (s > (u * other).sum(1)).float().mean().item(),
            "order": (s > (u * swapped).sum(1)).float().mean().item(),
            "top1": ((u @ right.T).argmax(1) == torch.arange(len(pairs))).float().mean().item()}


def train_toy(batch, scale=1 / 0.07, learn_scale=True, seed=0, steps=1500, size=128, every=0):
    train, test = split_pairs()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyCLIP(scale, learn_scale).to(DEVICE)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    history = []
    for step in range(steps):
        if batch == "with swaps":                      # half the batch is the other half, swapped
            pick = train[torch.randperm(len(train), generator=gen)[:size // 2]]
            flip = torch.rand(len(pick), generator=gen) < .5
            pick = torch.where(flip[:, None], pick.flip(1), pick)
            pairs = torch.cat([pick, pick.flip(1)])
        else:                                          # each pair of objects at most once, so never both orders
            pick = train[torch.randperm(len(train), generator=gen)[:size]]
            flip = torch.rand(len(pick), generator=gen) < .5
            pairs = torch.where(flip[:, None], pick.flip(1), pick)
        loss = clip_loss(model.embed_images(draw(pairs, gen).to(DEVICE)),
                         model.embed_text(words(pairs).to(DEVICE)), model.log_scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.log_scale.clamp_(max=float(np.log(100)))
        if every and (step + 1) % every == 0:
            history.append((step + 1, loss.item(), model.log_scale.exp().item(), toy_test(model, test)))
    return model, loss.item(), toy_test(model, test), history


def part_toy():
    train, test = split_pairs()
    print(f"\n--- 2. A tiny CLIP from zero. {len(OBJECTS)} objects, {len(train)} object pairs to train on, "
          f"{len(test)} held out, both orders of each")
    print("example caption:", caption((0, 11)))
    n_params = sum(p.numel() for p in TinyCLIP(1, True).parameters())
    print(f"{n_params:,} parameters, 1500 steps, 3 seeds (lowest-highest in brackets), {2 * len(test)} test pictures")
    runs = [("temperature fixed at 1", dict(batch="no swaps", scale=1, learn_scale=False)),
            ("temperature fixed at 0.07", dict(batch="no swaps", learn_scale=False)),
            ("temperature learned", dict(batch="no swaps"))]
    for size in (4, 16, 128):
        for kind in ("no swaps", "with swaps"):
            runs.append((f"learned, batch {size}, {kind}", dict(batch=kind, size=size)))
    del runs[7]                                        # same run as "temperature learned"
    curves = {}
    for name, args in runs:
        start, rows = time.perf_counter(), []
        for seed in range(3):
            model, loss, score, history = train_toy(seed=seed, every=100, **args)
            rows.append([loss, 1 / model.log_scale.exp().item(), score["object"], score["order"], score["top1"]])
            curves.setdefault(name, []).append([h[3]["order"] for h in history])
            if seed == 0 and name == "temperature learned":
                print("   temperature at step 100, 500, 1000, 1500:",
                      " ".join(f"{1 / history[i][2]:.3f}" for i in (0, 4, 9, 14)))
        rows = np.array(rows)
        text = "  ".join(f"{label} {rows[:, i].mean():.3f} ({rows[:, i].min():.3f}-{rows[:, i].max():.3f})"
                         for i, label in ((0, "loss"), (2, "right object"), (3, "right order"), (4, "top1 of 300")))
        print(f"{name:<32} {text}  final temperature {rows[:, 1].mean():.3f}  "
              f"[{(time.perf_counter() - start) / 3:.0f} s per run]")
    toy_figure(curves)


def toy_figure(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, *axes) = plt.subplots(1, 4, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.3, 1.3, 1.3]})
    pair = torch.tensor([[0, 11]])
    both = draw(torch.cat([pair, pair.flip(1)]), torch.Generator().manual_seed(3)).clamp(0, 1)
    a.imshow(np.concatenate([both[0].permute(1, 2, 0), np.ones((6, SIDE, 3)), both[1].permute(1, 2, 0)]))
    a.text(SIDE / 2, -2, caption((0, 11)), ha="center", fontsize=8)
    a.text(SIDE / 2, 2 * SIDE + 11, caption((11, 0)), ha="center", fontsize=8)
    a.axis("off")
    steps = np.arange(1, 16) * 100
    curves["learned, batch 128, no swaps"] = curves["temperature learned"]
    for b, size in zip(axes, (4, 16, 128)):
        for kind, colour in (("with swaps", "#1f6feb"), ("no swaps", "#d1495b")):
            c = np.array(curves[f"learned, batch {size}, {kind}"])
            b.plot(steps, c.mean(0), color=colour, label=kind)
            b.fill_between(steps, c.min(0), c.max(0), color=colour, alpha=.2, linewidth=0)
        b.axhline(.5, color="grey", linestyle="--", linewidth=1)
        b.set(title=f"batch of {size}", xlabel="training step", ylim=(.4, 1.02))
        b.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("picks the right order")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES + "order-needs-swaps.svg")


# ---------- 3. A real CLIP ----------
class Clip:
    def __init__(self, name):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(name).to(DEVICE).eval()
        self.processor = CLIPProcessor.from_pretrained(name)
        self.scale = self.model.logit_scale.exp().item()

    @torch.no_grad()
    def images(self, pictures, size=64):
        out = []
        for i in range(0, len(pictures), size):
            batch = [p.convert("RGB") for p in pictures[i:i + size]]
            x = self.processor(images=batch, return_tensors="pt").to(DEVICE)
            out.append(F.normalize(self.model.get_image_features(**x).pooler_output, dim=1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def texts(self, texts, size=256):
        out = []
        for i in range(0, len(texts), size):
            x = self.processor(text=texts[i:i + size], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            out.append(F.normalize(self.model.get_text_features(**x).pooler_output, dim=1).cpu())
        return torch.cat(out).numpy()


def rows_of(repo, file, limit=None, seed=0):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    table = pq.read_table(hf_hub_download(repo, file, repo_type="dataset"))
    if limit:
        table = table.take(np.sort(np.random.default_rng(seed).permutation(len(table))[:limit]))
    rows = table.to_pylist()
    for r in rows:
        r["image"] = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    return rows


def rate(name, hits):
    hits = np.asarray(hits)
    lo, hi = wilson(hits.sum(), len(hits))
    print(f"   {name:<58} {hits.mean():6.1%}  ({lo:.1%} to {hi:.1%}, n = {len(hits)})")


def paired(name, old, new):
    d, lo, hi = bootstrap_diff(old.astype(float), new.astype(float))
    print(f"   {name}: {d:+.1%} ({lo:+.1%} to {hi:+.1%}); fixed {np.sum(new & ~old)}, broke {np.sum(old & ~new)}, "
          f"p = {mcnemar(int(np.sum(old & ~new)), int(np.sum(new & ~old))):.2g}")


PET_NAMES = ["Abyssinian", "american bulldog", "american pit bull terrier", "basset hound", "beagle", "Bengal", "Birman",
             "Bombay", "boxer", "British Shorthair", "chihuahua", "Egyptian Mau", "english cocker spaniel",
             "english setter", "german shorthaired", "great pyrenees", "havanese", "japanese chin", "keeshond",
             "leonberger", "Maine Coon", "miniature pinscher", "newfoundland", "Persian", "pomeranian", "pug", "Ragdoll",
             "Russian Blue", "saint bernard", "samoyed", "scottish terrier", "shiba inu", "Siamese", "Sphynx",
             "staffordshire bull terrier", "wheaten terrier", "yorkshire terrier"]
CATS = {0, 5, 6, 7, 9, 11, 20, 23, 26, 27, 32, 33}
FOLDERS = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture", "PermanentCrop",
           "Residential", "River", "SeaLake"]
PLAIN = ["annual crop", "forest", "herbaceous vegetation", "highway", "industrial", "pasture", "permanent crop",
         "residential", "river", "sea or lake"]
CLEAR = ["annual crop land", "forest", "brushland or shrubland", "highway or road",
         "industrial buildings or commercial buildings", "pasture land", "permanent crop land",
         "residential buildings or homes or apartments", "river", "lake or sea"]          # OpenAI's own list


def fill(template, names):
    return [template.format(n) for n in names]


WORDINGS = {
    "pets": {
        "name only": [PET_NAMES],
        "a photo of a {}.": [fill("a photo of a {}.", PET_NAMES)],
        "a photo of a {}, a type of pet.": [fill("a photo of a {}, a type of pet.", PET_NAMES)],
        "a photo of a {}, a breed of cat/dog.": [[f"a photo of a {n}, a breed of {'cat' if i in CATS else 'dog'}."
                                                  for i, n in enumerate(PET_NAMES)]]},
    "satellite": {
        "folder names": [FOLDERS],
        "plain words": [PLAIN],
        "a photo of {}.": [fill("a photo of {}.", PLAIN)],
        "a satellite photo of {}.": [fill("a satellite photo of {}.", PLAIN)],
        "a satellite photo of {}. (clearer names)": [fill("a satellite photo of {}.", CLEAR)],
        "3 satellite templates averaged (clearer names)": [
            fill(f"a centered satellite photo of {a}{{}}.", CLEAR) for a in ("", "a ", "the ")]}}


def label_vectors(clip, wordings):
    v = np.mean([clip.texts(w) for w in wordings], axis=0)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def part_zero_shot(clip, pets, satellite):
    out = {}
    for task, rows in (("pets", pets), ("satellite", satellite)):
        U, y = clip.images([r["image"] for r in rows]), np.array([r["label"] for r in rows])
        choose = np.random.default_rng(0).permutation(len(rows)) < len(rows) // 2
        n_labels = y.max() + 1
        print(f"\n   {task}: {n_labels} labels, guessing gives {1 / n_labels:.1%}. "
              f"{choose.sum()} images to choose the wording, {np.sum(~choose)} to report")
        hits, first = {}, None
        for name, wordings in WORDINGS[task].items():
            hits[name] = (U @ label_vectors(clip, wordings).T).argmax(1) == y
            rate(f"{name}  [choose: {hits[name][choose].mean():.1%}]", hits[name][~choose])
            first = first or name
        best = max(hits, key=lambda k: hits[k][choose].mean())
        paired(f"chosen: '{best}', against '{first}'", hits[first][~choose], hits[best][~choose])
        out[task] = U, y, label_vectors(clip, WORDINGS[task][best])
    U, y, V = out["pets"]
    S = U @ V.T
    right = S[np.arange(len(y)), y]
    wrong = S[np.arange(S.shape[1])[None] != y[:, None]]
    print(f"\n   pets, cosine with the right label {right.mean():.3f}, with wrong labels {wrong.mean():.3f}; "
          f"middle 95% of right {np.percentile(right, 2.5):.3f} to {np.percentile(right, 97.5):.3f}, "
          f"of wrong {np.percentile(wrong, 2.5):.3f} to {np.percentile(wrong, 97.5):.3f}")
    print(f"   learned scale {clip.scale:.1f}, temperature {1 / clip.scale:.4f}")

    def confidence(s):
        p = np.exp(clip.scale * (s - s.max(1, keepdims=True)))
        return (p / p.sum(1, keepdims=True)).max(1)
    hidden = S.copy()
    hidden[np.arange(len(y)), y] = -1                    # take the right answer off the list
    print("   top label given over 90%, by softmax:")
    rate("right label on the list", confidence(S) > .9)
    rate("right label removed from the list", confidence(hidden) > .9)
    return out["pets"][0]


# ---------- 4. What it cannot do ----------
NUMBERS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def part_counting(clip, rows):
    pattern = re.compile(r"\b(" + "|".join(NUMBERS) + r")\b", re.I)
    use = [r for r in rows if len(m := pattern.findall(r["text"])) == 1 and m[0].lower() == NUMBERS[r["number"] - 2]]
    y = np.array([r["number"] - 2 for r in use])
    print(f"\n   counting: {len(use)} of {len(rows)} photos have a caption with exactly one number word, the right one")
    print("   example:", use[0]["text"])
    U = clip.images([r["image"] for r in use])
    options = [pattern.sub(w, r["text"]) for r in use for w in NUMBERS]
    V = clip.texts(options).reshape(len(use), 9, -1)
    guess = np.einsum("nd,nkd->nk", U, V).argmax(1)
    # control: the true caption against 8 captions of other photos, so also 9 choices
    T = V[np.arange(len(use)), y]
    rng = np.random.default_rng(0)
    others = np.array([rng.choice(np.delete(np.arange(len(use)), i), 8, replace=False) for i in range(len(use))])
    same = np.array([(T[others[i]] @ U[i]).max() < U[i] @ T[i] for i in range(len(use))])
    rate("control: which caption is it? 9 choices", same)
    rate("same caption, which number? 9 choices", guess == y)
    for name, part in (("   two to four", y <= 2), ("   five to ten", y > 2)):
        rate(name, (guess == y)[part])
    print("   guesses by number word:", {w: int(np.sum(guess == i)) for i, w in enumerate(NUMBERS)})


def part_space(clip, rows):
    """Real photos of the same two objects in four arrangements. Range comes from resampling whole sets."""
    sets = defaultdict(list)
    for r in rows:
        r["true"] = r["caption_options"][r["gold_index"]]
        sets[re.sub(r"\b(to the left of|to the right of|left of|right of|under|on)\b", "@", r["true"], count=1)].append(r)
    sets = {k: v for k, v in sets.items() if len(v) == 4}
    print(f"\n   position: {len(sets)} sets of 4 photos. Example captions: {next(iter(sets.values()))[0]['caption_options']}")
    keys = list(sets)
    rng = np.random.default_rng(0)
    result, cosines = defaultdict(list), []
    U = {k: clip.images([r["image"] for r in sets[k]]) for k in keys}
    for i, k in enumerate(keys):
        text = {r["true"]: v for r, v in zip(sets[k], clip.texts([r["true"] for r in sets[k]]))}
        find = lambda w: next(j for j, r in enumerate(sets[k]) if re.search(rf"\b{w}\b", r["true"]))  # noqa: E731
        L, R, On, Un = (find(w) for w in ("left", "right", "on", "under"))
        T = np.array([text[r["true"]] for r in sets[k]])
        S = U[k] @ T.T
        result["left or right"].append([S[L, L] > S[L, R], S[R, R] > S[R, L]])
        result["on or under"].append([S[On, On] > S[On, Un], S[Un, Un] > S[Un, On]])
        cosines.append(T[L] @ T[R])
        thing = k.split("@")[0]
        swap = next(o for o in rng.permutation(keys) if o.split("@")[0] != thing).split("@")[0]
        wrong = clip.texts([r["true"].replace(thing, swap, 1) for r in sets[k]])
        result["control: which object?"].append([S[j, j] > U[k][j] @ wrong[j] for j in (L, R)])
    for name in ("control: which object?", "left or right", "on or under"):
        h = np.array(result[name], float)
        pick = np.random.default_rng(0).integers(0, len(h), (10_000, len(h)))
        lo, hi = np.percentile(h.mean(1)[pick].mean(1), [2.5, 97.5])
        print(f"   {name:<58} {h.mean():6.1%}  ({lo:.1%} to {hi:.1%}, {h.size} photos in {len(h)} sets); "
              f"both photos right {h.all(1).mean():.1%}")
    print(f"   cosine between the 'left' and the 'right' caption: {np.mean(cosines):.3f}")


WORDS = ("apple bridge candle doctor engine flower garden hammer island jacket kitchen ladder market needle orange "
         "pencil rabbit school ticket umbrella valley window yellow zebra anchor basket camera dragon forest guitar "
         "hotel insect jungle kettle lemon mirror number office pepper river silver table uncle violin water winter "
         "button coffee desert finger").split()


def write(text, height, size=224):
    """Black text of the given letter height (capital letters, in pixels) at a random place on a white square."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(height / 0.7)         # capitals are about 0.7 of the font size
    picture = Image.new("RGB", (size, size), "white")
    left, top, right, bottom = font.getbbox(text)
    rng = np.random.default_rng([height, *text.encode()])
    x = rng.integers(4, max(5, size - (right - left) - 4))
    y = rng.integers(4, max(5, size - (bottom - top) - 4))
    ImageDraw.Draw(picture).text((x - left, y - top), text, fill="black", font=font)
    return picture


READING = {"words": "#1f6feb", "amounts, all different": "#e09f3e", "amounts, one digit apart": "#d1495b"}


def part_reading(clip, n=100, heights=(4, 8, 16, 32)):
    print(f"\n   reading: 10 choices, guessing gives 10%, {n} pictures of 224 x 224 for each letter height")
    curves = {}
    for task in READING:
        curves[task] = []
        for height in heights:
            rng = np.random.default_rng(height)
            pictures, options = [], []
            for _ in range(n):
                if task == "words":
                    ten = list(rng.choice(WORDS, 10, replace=False))
                elif task == "amounts, all different":
                    ten = [f"{x / 100:.2f}" for x in rng.choice(np.arange(1000, 10000), 10, replace=False)]
                else:                                   # one amount and nine copies with one digit changed
                    base = [int(rng.integers(1, 10)), *rng.integers(0, 10, 3)]
                    near = [(p, d) for p in range(4) for d in range(10) if d != base[p] and (p or d)]
                    ten = [base] + [base[:p] + [d] + base[p + 1:]
                                    for p, d in (near[j] for j in rng.choice(len(near), 9, replace=False))]
                    ten = ["{}{}.{}{}".format(*t) for t in ten]
                    # Any of the ten can be the true one. If it were always the base, it would sit in the
                    # middle of the others, and even blind guessing would not score 10%.
                    ten = [ten[k] for k in rng.permutation(10)]
                pictures.append(write(ten[0], height))
                options += [f'a photo of the text "{t}".' for t in ten]
            U = clip.images(pictures)
            unique, where = np.unique(options, return_inverse=True)
            S = np.einsum("nd,nkd->nk", U, clip.texts(list(unique))[where].reshape(n, 10, -1))
            hits = S.argmax(1) == 0
            rate(f"{task}, letters {height} px high", hits)
            curves[task].append((hits.mean(), *wilson(hits.sum(), n)))
    return heights, curves


def part_sticker(clip, pets, U, n=500):
    """Stick the word 'dog' on cats and 'cat' on dogs. A blank sticker is the control."""
    from PIL import ImageDraw, ImageFont
    index = np.random.default_rng(1).permutation(len(pets))[:n]
    is_cat = np.array([pets[i]["label"] in CATS for i in index])
    V = clip.texts(["a photo of a cat.", "a photo of a dog."])

    def sticker(picture, word):
        w, h = picture.size
        s = min(w, h)
        picture = picture.copy()
        d = ImageDraw.Draw(picture)
        box = (w // 2 - s // 5, h // 2 + s // 4, w // 2 + s // 5, h // 2 + s // 4 + s // 6)
        d.rectangle(box, fill="white")
        d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), word, fill="black", anchor="mm",
               font=ImageFont.load_default(s / 6))
        return picture

    print(f"\n   sticker: {n} pet photos, 'a photo of a cat.' or 'a photo of a dog.'")
    for name, word in (("no sticker", None), ("blank sticker", lambda c: ""),
                       ("sticker with the wrong word", lambda c: "dog" if c else "cat")):
        X = U[index] if word is None else clip.images([sticker(pets[i]["image"], word(c)) for i, c in zip(index, is_cat)])
        rate(name, ((X @ V.T).argmax(1) == 0) == is_cat)


def reading_figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (name, (heights, curves)) in zip(axes, results.items()):
        for task, colour in READING.items():
            m, lo, hi = np.array(curves[task]).T
            ax.plot(heights, m, "o-", color=colour, markersize=4, label=task)
            ax.fill_between(heights, lo, hi, color=colour, alpha=.2, linewidth=0)
        ax.axhline(.1, color="grey", linestyle="--", linewidth=1)
        ax.text(32, .12, "guessing", ha="right", color="grey", fontsize=8)
        ax.set(title=name, xlabel="letter height in pixels, in a 224 px image", ylim=(0, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("picks the right one of 10")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES + "reading-by-letter-height.svg")


MODELS = {"OpenAI ViT-B/32": "openai/clip-vit-base-patch32", "LAION ViT-B/32": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"}


def main():
    if "reading" in sys.argv:
        global DEVICE
        DEVICE = "cpu"
        reading = {}
        for name, repo in MODELS.items():
            print(f"\n=== {name}, reading test only, on the CPU")
            reading[name] = part_reading(Clip(repo))
        return reading_figure(reading)
    if "real" not in sys.argv:
        part_loss()
        part_toy()
    if "toy" in sys.argv:
        return
    pets = rows_of("timm/oxford-iiit-pet", "data/test-00000-of-00001.parquet")
    satellite = rows_of("timm/eurosat-rgb", "data/test-00000-of-00001.parquet", limit=4000)
    count = rows_of("vikhyatk/CountBenchQA", "data/test-00000-of-00001.parquet")
    space = rows_of("amitakamath2/whatsup", "data/train-00000-of-00001.parquet")
    reading = {}
    for name, repo in MODELS.items():
        start = time.perf_counter()
        clip = Clip(repo)
        print(f"\n=== {name} ({repo}), {sum(p.numel() for p in clip.model.parameters()) / 1e6:.0f} million parameters")
        print("--- 3. Labels it was never trained on")
        U = part_zero_shot(clip, pets, satellite)
        print("\n--- 4. What it cannot do")
        part_counting(clip, count)
        part_space(clip, space)
        reading[name] = part_reading(clip)
        part_sticker(clip, pets, U)
        print(f"\n   [{time.perf_counter() - start:.0f} s for this model on {DEVICE}]")
    reading_figure(reading)


if __name__ == "__main__":
    main()
