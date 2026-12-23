#!/usr/bin/env python3
"""The command "train" inside the job image. Not run in a container yet; its steps were checked on toy data.

It translates the folders of a managed training service into one call of the
shared model.train(). The folders are those of SageMaker AI. Other services
set MODEL_PATH and CHECKPOINT_DIR and use the options below.

    train                      settings from hyperparameters.json, else defaults
    train --epochs 400         an option wins over the file
"""

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path

import model

ROOT = Path(os.environ.get("ML_ROOT", "/opt/ml"))
DEFAULTS = {"epochs": 200, "seed": 0}


def read_settings(root):
    """Settings from the service. It sends every value as text, so convert here."""
    path = root / "input" / "config" / "hyperparameters.json"
    given = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    unknown = sorted(given.keys() - DEFAULTS.keys())
    if unknown:
        raise ValueError(f"unknown settings: {unknown}")
    return {**DEFAULTS, **{name: int(value) for name, value in given.items()}}


def write_failure(root, error):
    """The service shows the start of this file as the reason of a failed job."""
    path = root / "output" / "failure"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{type(error).__name__}: {error}", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="train")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    options = {name: value for name, value in vars(parser.parse_args(argv)).items() if value is not None}
    try:
        settings = {**read_settings(ROOT), **options}
        result = model.train(
            os.environ["MODEL_PATH"], checkpoint_dir=os.environ.get("CHECKPOINT_DIR") or None, **settings
        )
    except Exception as error:  # report every reason, then fail as before
        write_failure(ROOT, error)
        raise
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Process 1 must handle SIGTERM itself (lesson 9.6). Checkpoints are already on disk.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    main()
