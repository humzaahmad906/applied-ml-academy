"""Not run yet on the real data, so lesson 4.13 states no results from it.

The test, one command per step, from the folder code/project_calls:

uv pip install numpy pandas scikit-learn scipy
python code/project_calls/evaluate.py data/bank-additional-full.csv look     # step 2: the three parts you may see
python code/project_calls/evaluate.py data/bank-additional-full.csv dev      # steps 3 to 5: compare, then save the choice
python code/project_calls/evaluate.py data/bank-additional-full.csv test     # step 6: ONCE
"""
import argparse
import json

from calls import (CALL_COST, SALE_VALUE, block_labels, call_all_good, call_best, fit_candidates,
                   fit_rule, four_parts, load_calls, profit)      # first: this import also opens the shared code folder

from pathlib import Path

import numpy as np

from calibration_lab import brier, reliability_table
from cross_validation_lab import paired_range
from thresholds_lab import best_threshold

HERE = Path(__file__).resolve().parent
CHOICE, RESULT = HERE / "choice.json", HERE / "test_result.json"
CASES = ["A: enough staff", "B: 25 calls per list"]


def decide(case, p, blocks):
    return call_all_good(p) if case == CASES[0] else call_best(p, blocks)


def baselines(X, y, parts):
    """Three ways to work without a model. In case B, 'call everyone' is a random pick from each list."""
    return {"call nobody": lambda rows: np.zeros(len(rows)),
            "call everyone": lambda rows: np.ones(len(rows)),
            "simple rule": fit_rule(X, y, parts)}


def profits(scorers, X, y, rows):
    """Profit per row for every case and every scorer."""
    blocks = block_labels(len(rows))
    scores = {name: score(X.iloc[rows]) for name, score in scorers.items()}
    return {case: {name: profit(y[rows], decide(case, p, blocks)) for name, p in scores.items()} for case in CASES}


def look(X, y, parts):
    print("Buyers by time. The test part stays closed.")
    for name in ["train", "calibration", "validation"]:
        for piece in np.array_split(parts[name], 4):
            print(f"  {name:<12} rows {piece[0]:>6} to {piece[-1]:>6}   buyers {y[piece].mean():.1%}")
    train = parts["train"]
    print("\nMissing or 'unknown' in train:")
    for column in X:
        gaps = X[column].iloc[train].isna() | (X[column].iloc[train] == "unknown")
        print(f"  {column:<12} {gaps.mean():.1%}")


def dev(X, y, parts):
    rows = parts["validation"]
    candidates = fit_candidates(X, y, parts)
    table = profits(baselines(X, y, parts) | candidates, X, y, rows)
    choice = {}
    for case, by_name in table.items():
        print(f"\nCase {case}: profit per 1,000 customers on validation")
        for name, value in by_name.items():
            print(f"  {name:<22} {1000 * value.mean():>9,.0f}")
        choice[case] = max(candidates, key=lambda name: by_name[name].mean())
        print(f"  chosen model: {choice[case]}")
    print(f"\nProbabilities on validation, where {y[rows].mean():.1%} buy")
    for name, score in candidates.items():
        p = score(X.iloc[rows])
        cut, _ = best_threshold(y[rows], p, CALL_COST, SALE_VALUE - CALL_COST)
        print(f"  {name:<22} mean p {p.mean():.1%}   Brier {brier(y[rows], p):.4f}   cheapest cut here {cut:.3f}")
    chosen = choice[CASES[0]]
    print(f"\nReliability of '{chosen}': mean p, share of buyers, rows")
    for predicted, share, count in reliability_table(y[rows], candidates[chosen](X.iloc[rows])):
        print(f"  {predicted:.3f}  {share:.3f}  {count}")
    CHOICE.write_text(json.dumps(choice, indent=1))


def verdict(gains):
    """gains: (mean, low, high) of the model against each baseline."""
    if min(mean for mean, _, _ in gains) <= 0:
        return "FAIL: a baseline did at least as well"
    return "clear pass" if min(low for _, low, _ in gains) > 0 else "pass, but a range includes zero"


def test(X, y, parts):
    if RESULT.exists():
        raise SystemExit("The test was opened before. See test_result.json.")
    if not CHOICE.exists():
        raise SystemExit("Run dev first: no model has been chosen.")
    choice, rows = json.loads(CHOICE.read_text()), parts["test"]
    plain, candidates = baselines(X, y, parts), fit_candidates(X, y, parts)
    table = profits(plain | candidates, X, y, rows)
    result = {"buyers in test": float(y[rows].mean())}
    for case, by_name in table.items():
        model = by_name[choice[case]]
        report = {"model": choice[case], "profit per 1000": 1000 * float(model.mean()), "against": {}}
        for name in plain:
            # paired_range wants losses, and a loss is a negative profit; we turn the sign back for the report
            mean, low, high = paired_range(-by_name[name], -model, groups=block_labels(len(rows)))
            report["against"][name] = {"baseline profit per 1000": 1000 * float(by_name[name].mean()),
                                       "gain": [-1000 * mean, -1000 * high, -1000 * low]}
        report["verdict"] = verdict([a["gain"] for a in report["against"].values()])
        result[case] = report
    RESULT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("step", choices=["look", "dev", "test"])
    args = parser.parse_args()
    X, y = load_calls(args.path)
    {"look": look, "dev": dev, "test": test}[args.step](X, y, four_parts(len(y)))


if __name__ == "__main__":
    main()
