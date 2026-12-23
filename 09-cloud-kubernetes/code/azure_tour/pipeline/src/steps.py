"""Three steps of a small pipeline: split, train, check. Each reads and writes folders.

Run these from the folder azure_tour. Tried on a laptop with toy data, step by step. Never run in Azure Machine Learning.

    python pipeline/src/steps.py split --data data/labelled.jsonl --out data/split
    python pipeline/src/steps.py train --split data/split --out data/model --strength 1.0
    python pipeline/src/steps.py check --split data/split --model data/model --margin 0.10
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [row["text"] for row in rows], [row["category"] for row in rows]


def split(args):
    # equal texts must not be on both sides, so keep the first copy only
    unique = {json.loads(line)["text"]: line for line in reversed(args.data.read_text(encoding="utf-8").splitlines())}
    lines = [unique[text] for text in sorted(unique)]
    labels = [json.loads(line)["category"] for line in lines]
    train_lines, test_lines = train_test_split(lines, test_size=0.3, random_state=0, stratify=labels)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.jsonl").write_text("\n".join(train_lines), encoding="utf-8")
    (args.out / "test.jsonl").write_text("\n".join(test_lines), encoding="utf-8")


def train(args):
    texts, labels = load(args.split / "train.jsonl")
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=args.strength, max_iter=1000))
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.fit(texts, labels), args.out / "model.joblib")


def check(args):
    train_texts, train_labels = load(args.split / "train.jsonl")
    texts, labels = load(args.split / "test.jsonl")
    model = joblib.load(args.model / "model.joblib")
    baseline = DummyClassifier(strategy="most_frequent").fit(train_texts, train_labels)
    score = f1_score(labels, model.predict(texts), average="macro")
    floor = f1_score(labels, baseline.predict(texts), average="macro")
    print(json.dumps({"macro_f1": round(score, 3), "baseline": round(floor, 3), "rows": len(labels)}))
    if score < floor + args.margin:
        sys.exit("refused: the model does not beat the baseline by the margin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(required=True)
    for function, folders in ((split, ["data", "out"]), (train, ["split", "out"]), (check, ["split", "model"])):
        step = steps.add_parser(function.__name__)
        step.set_defaults(run=function)
        for name in folders:
            step.add_argument(f"--{name}", type=Path, required=True)
        if function is train:
            step.add_argument("--strength", type=float, default=1.0)
        if function is check:
            step.add_argument("--margin", type=float, default=0.10)
    arguments = parser.parse_args()
    arguments.run(arguments)
