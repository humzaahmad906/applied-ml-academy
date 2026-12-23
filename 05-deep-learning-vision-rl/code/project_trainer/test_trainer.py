"""Not run yet. Tests for the trainer. They use drawn stripes, so nothing is downloaded.

From the course's code/ folder: python -m pytest project_trainer
"""
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from trainer import build_model, closest, fit_one_batch, load_checkpoint, save_checkpoint, set_seed, train_run

CPU = torch.device("cpu")


def stripes(count, seed=0):
    """Ten easy classes: five directions, each with narrow or wide stripes, plus a little noise."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 10
    y, x = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")
    angle = (labels % 5)[:, None, None] * math.pi / 5
    period = torch.where(labels < 5, 4.0, 8.0)[:, None, None]
    waves = torch.sin(2 * math.pi * (x * angle.cos() + y * angle.sin()) / period)
    images = 0.5 + 0.4 * waves + 0.05 * torch.randn(count, 28, 28, generator=generator)
    return images.clamp(0, 1)[:, None], labels


def small_loaders():
    train = DataLoader(TensorDataset(*stripes(60)), batch_size=16, shuffle=True, generator=torch.Generator())
    return train, DataLoader(TensorDataset(*stripes(20, seed=1)), batch_size=16)


def small_config(**changes):
    return {"model": "cnn", "lr": 0.001, "seed": 3, "epochs": 4, "batch_size": 16, "weight_decay": 0.01,
            "split_seed": 0, **changes}


@pytest.mark.parametrize("name", ["linear", "mlp", "cnn"])
def test_model_can_learn_one_batch(name):
    set_seed(0)
    first, last = fit_one_batch(build_model(name), *stripes(30))
    assert last < first / 4


def test_save_and_load_give_the_same_outputs(tmp_path):
    set_seed(0)
    images, _ = stripes(8)
    model, other = build_model("cnn"), build_model("cnn")
    assert not torch.equal(model(images), other(images))        # otherwise the test proves nothing
    save_checkpoint(tmp_path / "m.pt", model)
    load_checkpoint(tmp_path / "m.pt", other)
    assert torch.equal(model(images), other(images))


def test_a_stopped_run_ends_with_the_same_weights(tmp_path):
    config = small_config()
    whole = train_run(config, small_loaders(), tmp_path / "whole", CPU)
    train_run(config, small_loaders(), tmp_path / "parts", CPU, stop_after=2)
    parts = train_run(config, small_loaders(), tmp_path / "parts", CPU)
    assert whole == parts                                       # losses, scores, scheduler
    for file in ("last.pt", "best.pt"):
        a, b = build_model("cnn"), build_model("cnn")
        load_checkpoint(tmp_path / "whole" / file, a)
        load_checkpoint(tmp_path / "parts" / file, b)
        assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_changed_settings_are_refused(tmp_path):
    train_run(small_config(), small_loaders(), tmp_path, CPU, stop_after=1)
    with pytest.raises(SystemExit):
        train_run(small_config(lr=0.01), small_loaders(), tmp_path, CPU)


def test_closest_ignores_brightness_and_contrast():
    a = torch.tensor([[[[0.0, 0.0, 1.0, 1.0]]]])
    library = torch.tensor([[[[0.0, 1.0, 1.0, 1.0]]], [[[0.1, 0.1, 0.5, 0.5]]]])
    similarity, where = closest(a, library)
    assert where.item() == 1 and similarity.item() == pytest.approx(1.0, abs=1e-5)
    similarity, _ = closest(a, library[:1])
    assert similarity.item() == pytest.approx(0.577, abs=1e-3)
