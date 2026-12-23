"""Input files and the final check for project 9.16. Checked on toy files only.

    python files.py make data --files 20 --rows 500     write data/in/*.jsonl and one bad file
    python files.py check data                          compare data/in with data/out/<version>

`make` draws rows, with repeats, from the breast cancer data of scikit-learn (no download).
`check` ends with code 1 if a good file has a missing, repeated or unknown row.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "model_service")]

BAD = "bad.jsonl"


def make(root, files, rows, seed=0):
    from model import load_data

    data, _ = load_data()
    rng = np.random.default_rng(seed)
    folder = Path(root) / "in"
    folder.mkdir(parents=True, exist_ok=True)
    for number in range(files):
        lines = [json.dumps({"id": f"f{number}-r{i}", "row": data[pick].tolist()})
                 for i, pick in enumerate(rng.integers(len(data), size=rows))]
        (folder / f"part-{number:04d}.jsonl").write_text("\n".join(lines) + "\n")
    (folder / BAD).write_text('{"id": "x", "row": [1, 2, 3]}\n')     # 3 numbers, not 30


def ids(path):
    return Counter(json.loads(line)["id"] for line in path.read_text().splitlines())


def check(root, version="v1"):
    """Return a list of problems. An empty list means: every row scored exactly once."""
    inputs, outputs = Path(root) / "in", Path(root) / "out" / version
    problems = []
    names = {path.relative_to(inputs) for path in inputs.rglob("*.jsonl")}
    done = {path.relative_to(outputs) for path in outputs.rglob("*.jsonl")}
    for name in sorted(names | done):
        if name.name == BAD:
            if name in done:
                problems.append(f"{name}: a bad file has a result")
        elif name not in done:
            problems.append(f"{name}: no result")
        elif name not in names:
            problems.append(f"{name}: a result without an input")
        elif ids(inputs / name) != ids(outputs / name):
            problems.append(f"{name}: rows missing, repeated or unknown")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["make", "check"])
    parser.add_argument("folder")
    parser.add_argument("--files", type=int, default=20)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    if args.step == "make":
        make(args.folder, args.files, args.rows)
    else:
        found = check(args.folder, args.version)
        sys.stdout.write("\n".join(found or ["every row scored exactly once"]) + "\n")
        sys.exit(1 if found else 0)
