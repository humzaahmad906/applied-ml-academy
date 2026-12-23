"""Rehearse a managed training job on your own computer. Not run with Docker yet; the
path without Docker was checked on toy data.

    python local_runner.py job-1 --epochs 60                   the image trainer:v1
    python local_runner.py job-1 --epochs 60 --no-docker       only Python
    python local_runner.py job-2 --epochs 60 --stop-after 25   stop it halfway
    python local_runner.py --compare job-1 job-2               same model?

The folder "store" plays the bucket. Every run gets a new, empty machine folder,
which is thrown away at the end. So only what reached the store survives.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(root, settings, checkpoints=None):
    """Build the folders that the service would build, and bring back old checkpoints."""
    for name in ("input/config", "input/data", "model", "output/data", "checkpoints"):
        (root / name).mkdir(parents=True, exist_ok=True)
    texts = {name: str(value) for name, value in settings.items()}
    (root / "input/config/hyperparameters.json").write_text(json.dumps(texts), encoding="utf-8")
    if checkpoints and checkpoints.exists():
        shutil.copytree(checkpoints, root / "checkpoints", dirs_exist_ok=True)


def container_command(name, image, root, env):
    command = ["docker", "run", "--name", name, "-v", f"{root}:/opt/ml"]
    for key, value in env.items():
        command += ["-e", f"{key}={value}"]
    return [*command, image, "train"]


def run(name, image, root, env, stop_after=None):
    """Run the job. Return (exit code, was it stopped by us?)."""
    if image:
        process = subprocess.Popen(container_command(name, image, root, env))
    else:
        paths = {
            "ML_ROOT": str(root),
            "MODEL_PATH": str(root / "model/model.json"),
            "CHECKPOINT_DIR": str(root / "checkpoints"),
            "PYTHONPATH": str(HERE.parent / "model_service"),
        }
        process = subprocess.Popen(
            [sys.executable, str(HERE / "train.py")], env={**os.environ, **paths, **env}
        )
    try:
        return process.wait(timeout=stop_after), False
    except subprocess.TimeoutExpired:
        pass
    # The service does the same: SIGTERM first, SIGKILL after two minutes.
    if image:
        subprocess.run(["docker", "stop", "-t", "120", name], check=True, stdout=subprocess.DEVNULL)
    else:
        process.terminate()
    return process.wait(timeout=130), True


def collect(root, job, checkpoints=None):
    """Copy what the service would copy: checkpoints, and the model folder as one tar file."""
    if checkpoints:
        shutil.copytree(root / "checkpoints", checkpoints, dirs_exist_ok=True)
    target = job / "output"
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target / "model.tar.gz", "w:gz") as archive:
        for path in sorted((root / "model").iterdir()):
            archive.add(path, arcname=path.name)
    failure = root / "output/failure"
    return failure.read_text(encoding="utf-8")[:1024] if failure.exists() else ""


def read_model(store, job):
    with tarfile.open(store / job / "output/model.tar.gz") as archive:
        return json.load(archive.extractfile("model.json"))


def largest_difference(first, second):
    """Largest gap between two models, over weights and bias."""
    pairs = zip([*first["weights"], first["bias"]], [*second["weights"], second["bias"]], strict=True)
    return max(abs(a - b) for a, b in pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", nargs="?", help="name of this run")
    parser.add_argument("--image", default="trainer:v1")
    parser.add_argument("--no-docker", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epoch-seconds", default="0", help="slow down, to have time to stop it")
    parser.add_argument("--stop-after", type=float, help="seconds until the stop signal")
    parser.add_argument("--checkpoints", help="folder in the store to resume from and save to")
    parser.add_argument("--store", type=Path, default=Path("store"))
    parser.add_argument("--compare", nargs=2, metavar="JOB")
    args = parser.parse_args()

    if args.compare:
        first, second = (read_model(args.store, job) for job in args.compare)
        print(f"largest difference between the two models: {largest_difference(first, second):.3g}")
        return
    if not args.job:
        parser.error("give the run a name")

    checkpoints = args.store / args.checkpoints if args.checkpoints else None
    image = None if args.no_docker else args.image
    # On Linux, files written by root in the container may refuse to be deleted.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        root = Path(folder).resolve()
        prepare(root, {"epochs": args.epochs, "seed": args.seed}, checkpoints)
        code, stopped = run(args.job, image, root, {"EPOCH_SECONDS": args.epoch_seconds}, args.stop_after)
        reason = collect(root, args.store / args.job, checkpoints)
    if image:
        subprocess.run(["docker", "rm", args.job], check=False, stdout=subprocess.DEVNULL)
    status = "Stopped" if stopped else "Completed" if code == 0 else "Failed"
    print(f"{args.job}: {status}, exit code {code}. {reason}")


if __name__ == "__main__":
    main()
