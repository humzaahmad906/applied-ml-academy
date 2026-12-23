"""Score a file of JSON lines with the shared model. Checked on toy input only; not run on real data yet.

    MODEL_PATH=model.json python batch.py rows.jsonl predictions.jsonl

Input line:   {"id": "a1", "row": [30 numbers]}
Output line:  {"id": "a1", "prediction": 0.5}
"""

import argparse
import json
import os
import sys

from model import atomic_write, load, predict


def score_file(model_path: str, in_path: str, out_path: str) -> int:
    """Return the number of rows. One bad line fails the file and writes no output."""
    model = load(model_path)
    count = 0
    with open(in_path, encoding="utf-8") as source, atomic_write(out_path) as target:
        for line in source:  # one line at a time, so a big file never sits in memory whole
            count += 1
            try:
                item = json.loads(line)
                prediction = predict(model, [item["row"]])[0]
                result = {"id": item["id"], "prediction": prediction}
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{in_path}, line {count}: {error!r}") from error
            target.write(json.dumps(result) + "\n")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("in_path")
    parser.add_argument("out_path")
    args = parser.parse_args()
    rows = score_file(os.environ.get("MODEL_PATH", "model.json"), args.in_path, args.out_path)
    sys.stdout.write(json.dumps({"rows": rows}) + "\n")
