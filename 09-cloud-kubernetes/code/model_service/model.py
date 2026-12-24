"""Shared model for course 9. Trained on the real data on a laptop: 98.2% on the held-out rows, baseline 67.3%.

Logistic regression in NumPy on the breast cancer data that ships with
scikit-learn: 569 rows, 30 features, no download. A prediction is the
probability of class 1, which in this data means "benign".

    python model.py                 train and write MODEL_PATH
    python model.py --epochs 500

Settings from the environment:
    MODEL_PATH      where to write the model (default model.json)
    MODEL_VERSION   version written into the model (default v1)
    CHECKPOINT_DIR  folder for checkpoints (default: none)
    EPOCH_SECONDS   extra waiting per epoch, only for labs (default 0)
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

FEATURES = 30
LEARNING_RATE = 0.1
CHECKPOINT_EVERY = 10
log = logging.getLogger(__name__)


@contextmanager
def atomic_write(path):
    """Write to a temporary name, then rename. Readers never see half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            yield file
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_data():
    # Imported here, so that serving never loads scikit-learn.
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    return data.data, data.target


def sigmoid(z):
    return 0.5 * (1 + np.tanh(z / 2))


def read_checkpoint(path, seed, epochs):
    """Return (epochs done, weights, bias). Start from zero if there is no file."""
    if path is None or not path.exists():
        return 0, np.zeros(FEATURES), 0.0
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["seed"] != seed or saved["epoch"] > epochs:
        raise ValueError(f"{path} belongs to another run: remove it or use another folder")
    log.info("resuming after epoch %d", saved["epoch"])
    return saved["epoch"], np.array(saved["weights"]), saved["bias"]


def train(out_path: str, epochs: int = 200, seed: int = 0, checkpoint_dir: str | None = None) -> dict:
    x, y = load_data()
    order = np.random.default_rng(seed).permutation(len(x))
    held_out = len(x) // 5
    test, fit = order[:held_out], order[held_out:]

    # Mean and scale come from the training rows only.
    mean, scale = x[fit].mean(axis=0), x[fit].std(axis=0)
    scale[scale == 0] = 1.0
    x_fit, y_fit = (x[fit] - mean) / scale, y[fit]

    checkpoint = Path(checkpoint_dir) / "checkpoint.json" if checkpoint_dir else None
    done, weights, bias = read_checkpoint(checkpoint, seed, epochs)
    pause = float(os.environ.get("EPOCH_SECONDS", "0"))

    for epoch in range(done + 1, epochs + 1):
        error = sigmoid(x_fit @ weights + bias) - y_fit
        weights = weights - LEARNING_RATE * x_fit.T @ error / len(fit)
        bias = float(bias - LEARNING_RATE * error.mean())
        time.sleep(pause)
        if checkpoint and (epoch % CHECKPOINT_EVERY == 0 or epoch == epochs):
            with atomic_write(checkpoint) as file:
                json.dump({"epoch": epoch, "seed": seed, "weights": weights.tolist(), "bias": bias}, file)
            log.info("saved checkpoint at epoch %d", epoch)

    model = {
        "weights": weights.tolist(),
        "bias": bias,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "version": os.environ.get("MODEL_VERSION", "v1"),
    }
    with atomic_write(out_path) as file:
        json.dump(model, file)

    guesses = np.array(predict(model, x[test].tolist())) >= 0.5
    majority = int(y_fit.mean() >= 0.5)
    return {
        "accuracy": float((guesses == y[test]).mean()),
        "baseline": float((y[test] == majority).mean()),
        "epochs_done": epochs,
    }


def load(path: str) -> dict:
    """Read a model. JSON holds only data; loading a pickle can run code."""
    with open(path, encoding="utf-8") as file:
        model = json.load(file)
    if not isinstance(model, dict) or not {"weights", "bias", "mean", "scale", "version"} <= model.keys():
        raise ValueError(f"{path} is not a model file")
    if not all(len(model[key]) == FEATURES for key in ("weights", "mean", "scale")):
        raise ValueError(f"{path} does not have {FEATURES} features")
    return model


def predict(model: dict, rows: list[list[float]]) -> list[float]:
    """Return the probability of class 1 (benign) for each row."""
    if not rows:
        return []
    x = np.array(rows, dtype=float)
    if x.ndim != 2 or x.shape[1] != FEATURES or not np.isfinite(x).all():
        raise ValueError(f"every row needs {FEATURES} finite numbers")
    z = (x - np.array(model["mean"])) / np.array(model["scale"])
    return sigmoid(z @ np.array(model["weights"]) + model["bias"]).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # As process 1 in a container, Python would ignore SIGTERM without this line.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    result = train(
        os.environ.get("MODEL_PATH", "model.json"),
        args.epochs,
        args.seed,
        os.environ.get("CHECKPOINT_DIR") or None,
    )
    sys.stdout.write(json.dumps(result) + "\n")
