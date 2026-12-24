"""Lesson 5.24: segmentation with a U-Net. Only --check has been run (25 December 2026).

    python code/segmentation_lab.py --check        # hand sums, no data needed
    python code/segmentation_lab.py --quick        # small subset, one seed
    python code/segmentation_lab.py                # the whole lab

Needs torch, numpy, pillow and torchvision (torchvision only for the pet photos).
The first run without --check downloads the Oxford-IIIT Pet data (about 800 MB) to data/.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training_lab import fit, pick_device, save_checkpoint, set_seed

IGNORE = 255
# Trimap value in the file -> label we train on.
TRIMAP_TO_LABEL = {1: 1, 2: 0, 3: IGNORE}


# ---------- data ----------

def trimap_to_mask(trimap):
    """Turn an array of 1, 2, 3 into 1 (pet), 0 (background), 255 (unclear)."""
    found = set(np.unique(trimap).tolist())
    if not found <= set(TRIMAP_TO_LABEL):
        raise ValueError(f"unexpected trimap values: {sorted(found)}")
    mask = np.empty(trimap.shape, dtype=np.int64)
    for value, label in TRIMAP_TO_LABEL.items():
        mask[trimap == value] = label
    return mask


def pet_split(labels, val_fraction=0.15, seed=0):
    """Split indices so that every breed gives the same share to validation."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.as_tensor(labels)
    train, val = [], []
    for breed in labels.unique().tolist():
        members = (labels == breed).nonzero().flatten()
        members = members[torch.randperm(len(members), generator=generator)].tolist()
        n_val = round(len(members) * val_fraction)
        val += members[:n_val]
        train += members[n_val:]
    order = torch.randperm(len(train), generator=generator).tolist()
    return [train[i] for i in order], val


class PetMasks(Dataset):
    """Pairs of image (3, size, size) in 0 to 1 and mask (size, size) of int64."""

    def __init__(self, base, indices, size, augment=False):
        self.base, self.indices = base, indices
        self.size, self.augment = size, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, trimap = self.base[self.indices[i]]
        shape = (self.size, self.size)
        image = image.resize(shape, Image.Resampling.BILINEAR)
        trimap = trimap.resize(shape, Image.Resampling.NEAREST)
        image = torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)
        mask = torch.from_numpy(trimap_to_mask(np.array(trimap)))
        if self.augment:
            if torch.rand(()) < 0.5:                       # one coin for both
                image, mask = image.flip(-1), mask.flip(-1)
            brightness = 0.8 + 0.4 * torch.rand(())        # image only
            image = (image * brightness).clamp(0, 1)
        return image, mask


def pet_mask_loaders(size=128, batch_size=16, val_fraction=0.15, seed=0, root="data",
                     limit=None):
    """Return train, validation and test loaders. limit shortens the training part only."""
    if size % 8:
        raise ValueError(f"size must be divisible by 8, got {size}")
    from torchvision.datasets import OxfordIIITPet          # here, so importing stays cheap

    kwargs = {"root": root, "target_types": "segmentation", "download": True}
    trainval = OxfordIIITPet(split="trainval", **kwargs)
    test = OxfordIIITPet(split="test", **kwargs)
    breeds = OxfordIIITPet(root=root, split="trainval", target_types="category")._labels
    train_ids, val_ids = pet_split(breeds, val_fraction, seed)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(PetMasks(trainval, train_ids[:limit], size, augment=True), batch_size,
                   shuffle=True, generator=generator),
        DataLoader(PetMasks(trainval, val_ids, size), batch_size),
        DataLoader(PetMasks(test, list(range(len(test))), size), batch_size),
    )


# ---------- model ----------

def double_conv(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
    )


class UNet(nn.Module):
    """(B, C, H, W) -> (B, num_classes, H, W). H and W must be divisible by 8."""

    def __init__(self, in_channels=3, num_classes=2, width=16):
        super().__init__()
        w = width
        self.down1 = double_conv(in_channels, w)
        self.down2 = double_conv(w, 2 * w)
        self.down3 = double_conv(2 * w, 4 * w)
        self.bottom = double_conv(4 * w, 8 * w)
        self.up3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, stride=2)
        self.dec3 = double_conv(8 * w, 4 * w)
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.dec2 = double_conv(4 * w, 2 * w)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.dec1 = double_conv(2 * w, w)
        self.head = nn.Conv2d(w, num_classes, 1)

    def join(self, upsampled, skip):
        return torch.cat([upsampled, skip], dim=1)

    def forward(self, x):
        if x.shape[-1] % 8 or x.shape[-2] % 8:
            raise ValueError(f"height and width must be divisible by 8, got {tuple(x.shape)}")
        s1 = self.down1(x)                                  # w,  H,   W
        s2 = self.down2(F.max_pool2d(s1, 2))                # 2w, H/2, W/2
        s3 = self.down3(F.max_pool2d(s2, 2))                # 4w, H/4, W/4
        y = self.bottom(F.max_pool2d(s3, 2))                # 8w, H/8, W/8
        y = self.dec3(self.join(self.up3(y), s3))
        y = self.dec2(self.join(self.up2(y), s2))
        y = self.dec1(self.join(self.up1(y), s1))
        return self.head(y)


class UNetNoSkips(UNet):
    """The same layers, but the decoder receives zeros where the skips were."""

    def join(self, upsampled, skip):
        return torch.cat([upsampled, torch.zeros_like(skip)], dim=1)


# ---------- loss and scores ----------

def dice_loss(logits, target, ignore=IGNORE, smooth=1.0):
    """One minus the soft Dice score of class 1, pooled over the batch."""
    valid = target != ignore
    p = logits.softmax(dim=1)[:, 1][valid]
    t = (target[valid] == 1).to(p.dtype)
    return 1 - (2 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth)


def segmentation_loss(logits, target):
    return F.cross_entropy(logits, target, ignore_index=IGNORE) + dice_loss(logits, target)


def mask_scores(pred, target, ignore=255):
    """IoU and Dice of class 1, pooled over all pixels passed in."""
    valid = target != ignore
    p = (pred == 1) & valid
    t = (target == 1) & valid
    inter = (p & t).sum().item()
    size_p, size_t = p.sum().item(), t.sum().item()
    if size_p + size_t == 0:
        return {"iou": 1.0, "dice": 1.0}
    return {"iou": inter / (size_p + size_t - inter), "dice": 2 * inter / (size_p + size_t)}


def pixel_accuracy(pred, target, ignore=255):
    valid = target != ignore
    return (pred[valid] == target[valid]).float().mean().item()


def batch_dice(logits, target):
    return mask_scores(logits.argmax(1), target)["dice"]


def bootstrap_mean(values, n_rounds=10_000, seed=0):
    """95% range of a mean, drawing the values again with repeats."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_rounds)]
    return np.percentile(means, [2.5, 97.5])


# ---------- lab ----------

def centre_ellipse(size, scale):
    """A mask that is 1 inside an ellipse in the middle. scale 1 touches the edges."""
    axis = (torch.arange(size) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return ((x ** 2 + y ** 2) <= scale ** 2).long()


@torch.no_grad()
def predict_all(model, loader, device):
    """Label maps and true masks for a whole loader, on the CPU."""
    model.to(device).eval()
    preds, masks = [], []
    for images, target in loader:
        preds.append(model(images.to(device)).argmax(1).to("cpu", torch.uint8))
        masks.append(target.to(torch.uint8))                # 0, 1 and 255 all fit
    return torch.cat(preds), torch.cat(masks)


def report(name, pred, masks):
    """Print pixel accuracy, pooled scores and the per-image mean. Return IoU per image."""
    pooled = mask_scores(pred, masks)
    each = np.array([mask_scores(p, m)["iou"] for p, m in zip(pred, masks)])
    low, high = bootstrap_mean(each)
    print(f"{name:16s} accuracy {pixel_accuracy(pred, masks):.3f}  "
          f"pooled IoU {pooled['iou']:.3f}  pooled Dice {pooled['dice']:.3f}  "
          f"IoU per image {each.mean():.3f} ({low:.3f} to {high:.3f})")
    return each


def train_one(model_class, loaders, lr, epochs, seed, device):
    set_seed(seed)
    model = model_class()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = fit(model, loaders[0], loaders[1], segmentation_loss, optimizer, epochs, device,
                  score_fn=batch_dice)
    return model, min(history["val_loss"])


def run_lab(quick=False):
    device = pick_device()
    limit, epochs, seeds, rates = None, 25, (0, 1, 2), (3e-4, 1e-3, 3e-3)
    if quick:
        limit, epochs, seeds, rates = 160, 2, (0,), (1e-3,)
    loaders = pet_mask_loaders(limit=limit)
    size = 128

    # 1. Baselines. The ellipse size is chosen on validation.
    val_masks = torch.cat([m for _, m in loaders[1]])
    scales = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    val_iou = [mask_scores(centre_ellipse(size, s).expand_as(val_masks), val_masks)["iou"]
               for s in scales]
    best_scale = scales[int(np.argmax(val_iou))]

    # 2. One learning rate per model, chosen on validation with the same number of trials.
    finals = {}
    for name, model_class in (("no skips", UNetNoSkips), ("U-Net", UNet)):
        trials = {lr: train_one(model_class, loaders, lr, epochs, 100, device)[1] for lr in rates}
        lr = min(trials, key=trials.get)
        print(name, "chosen learning rate", lr)
        finals[name] = [train_one(model_class, loaders, lr, epochs, s, device)[0] for s in seeds]

    # 3. The test set, once, after every choice is made.
    test_masks = torch.cat([m for _, m in loaders[2]])
    report("all background", torch.zeros_like(test_masks), test_masks)
    report("all pet", torch.ones_like(test_masks), test_masks)
    report("centre ellipse", centre_ellipse(size, best_scale).expand_as(test_masks), test_masks)
    per_image = {}
    for name, models in finals.items():
        rows = []
        for seed, model in zip(seeds, models):
            pred, masks = predict_all(model, loaders[2], device)
            rows.append(report(f"{name} seed {seed}", pred, masks))
        per_image[name] = np.mean(rows, axis=0)

    gain = per_image["U-Net"] - per_image["no skips"]
    low, high = bootstrap_mean(gain)
    print(f"U-Net minus no skips, IoU per image: {gain.mean():+.3f} ({low:+.3f} to {high:+.3f})")
    print("ten worst test images for the U-Net:", np.argsort(per_image["U-Net"])[:10].tolist())
    save_checkpoint("unet_pets.pt", finals["U-Net"][0], extra={"size": size, "width": 16})


def check():
    """The hand sums of the lesson, as assertions."""
    target = torch.zeros(1, 10, 10, dtype=torch.long)
    target[0, 0] = 1                                        # 10 object pixels
    pred = torch.zeros_like(target)
    pred[0, 0, :6] = 1                                      # 6 hits, 4 missed
    pred[0, 5, :2] = 1                                      # 2 false
    scores = mask_scores(pred, target)
    assert abs(pixel_accuracy(pred, target) - 0.94) < 1e-6
    assert scores["iou"] == 0.5 and abs(scores["dice"] - 2 / 3) < 1e-9

    x, kernel = torch.tensor([[[1.0, 2.0]]]), torch.ones(1, 1, 3)
    out = F.conv_transpose1d(x, kernel, stride=2)
    assert out.flatten().tolist() == [1, 1, 3, 2, 2]

    trimap = Image.fromarray(np.array([[1, 3]], dtype=np.uint8))
    smooth = np.array(trimap.resize((4, 1), Image.Resampling.BILINEAR))
    nearest = np.array(trimap.resize((4, 1), Image.Resampling.NEAREST))
    assert 2 in smooth and 2 not in nearest                 # background out of nowhere

    for model in (UNet(), UNetNoSkips()):
        assert model(torch.zeros(2, 3, 64, 96)).shape == (2, 2, 64, 96)
    print("all checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only verify the hand sums")
    parser.add_argument("--quick", action="store_true", help="small subset, one seed")
    args = parser.parse_args()
    check() if args.check else run_lab(args.quick)
