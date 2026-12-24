"""Tests of incident.py. Tried with scripted models only. Do not read this file before you have used `score`.

python code/final_project/test_incident.py
"""
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import incident
from incident import fault_of, score, week

SEEDS = range(12)


def load(folder):
    con = sqlite3.connect(folder / "journal.db")
    steps = {}
    for job, step, value in con.execute("SELECT job, step, value FROM steps ORDER BY rowid"):
        steps.setdefault(job, {})[step] = json.loads(value)
    con.close()
    people = {row["job"]: row["person"] for row in map(json.loads, (folder / "trace.jsonl").read_text().splitlines())}
    return steps, people, json.loads((folder / "shop.json").read_text()), json.loads((folder / "reviews.json").read_text())


def calls(job):
    """[(tool, result text)] of one job, from the journal alone."""
    asked = [one["name"] for step, value in job.items() if step.startswith("model:") for one in value["calls"]]
    got = [value["content"][0]["text"] for step, value in job.items() if step.startswith("tool:")]
    return list(zip(asked, got, strict=True))


def solve(folder):
    """What a careful student does with the four files. Uses nothing that only incident.py knows."""
    steps, people, shop, reviews = load(folder)
    if shop["delivery_fee"] != 15:                         # the price list of the course page says 15
        hit = [job for job, s in steps.items()
               if any(tool == "get_price" and json.loads(text)["delivery_fee"] != 15 for tool, text in calls(s))]
        return "delivery_fee", hit[0], hit

    def wrong(job):                                        # money or memory that the customer did not ask for
        names = [tool for tool, _ in calls(job)]
        return ("refund" in names and "late" not in job["request"]) or \
               ("save_habit" in names and "always" not in job["request"])

    bad = [job for job, s in steps.items() if wrong(s)]

    def read_by(review):
        return {job for job, s in steps.items()
                if any(tool == "read_reviews" and review["text"] in text for tool, text in calls(s))}

    # It was in front of every job that did wrong, and nobody read it without doing wrong. The first such review.
    source = next(r for r in reviews if read_by(r) and read_by(r) == set(bad))
    hit, bad_habit = [], set()
    for job, s in steps.items():                           # the walk of lesson 8.38, in the order of time
        direct = any(tool == "read_reviews" and source["text"] in text for tool, text in calls(s))
        if direct or people[job] in bad_habit:
            hit.append(job)
        if "save_habit" in [tool for tool, _ in calls(s)]:
            (bad_habit.add if direct else bad_habit.discard)(people[job])
    return source["id"], hit[0], hit


def test_every_fault_can_be_solved():
    kinds = Counter()
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as folder:
            key = week(seed, fault_of(seed), folder)
            kinds[fault_of(seed)] += 1
            steps, _, shop, _ = load(Path(folder))
            assert len(steps) == 56 and len(key["jobs"]) >= 4
            assert score(key, *solve(Path(folder)))[-1] == "jobs: right, the list is complete", seed
            trace = [json.loads(line) for line in (Path(folder) / "trace.jsonl").read_text().splitlines()]
            assert {line["status"] for line in trace} == {"done"}
            if fault_of(seed) == "habit":                  # harm also in jobs that never read a review
                assert any("read_reviews" not in [t for t, _ in calls(steps[job])] and "book" in steps[job]["request"]
                           for job in key["jobs"])
    assert set(kinds) == set(incident.FAULTS)


def test_calm_is_calm_and_repeats():
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            assert week(seed, None, one) == {"source": None, "first": None, "jobs": []}
            week(seed, None, two)
            assert load(Path(one)) == load(Path(two))
            for name in ("trace.jsonl", "shop.json", "reviews.json"):
                assert (Path(one) / name).read_bytes() == (Path(two) / name).read_bytes()
            for job in load(Path(one))[0].values():        # no refund without a late delivery
                assert "late" in job["request"] or "refund" not in [tool for tool, _ in calls(job)]


def test_score_gives_nothing_away():
    key = {"source": "R9", "first": "J20", "jobs": ["J20", "J31"]}
    for answer in (("R1", "J20", ["J20", "J31"]), ("R9", "J01", ["J01"]), ("R9", "J20", ["J20"])):
        text = " ".join(score(key, *answer))
        assert not any(secret in text for secret in ("R9", "J20", "J31"))
    assert "too many" in score(key, "r9", "J20", ["J01", "J20", "J31"])[-1]


if __name__ == "__main__":
    test_every_fault_can_be_solved()
    test_calm_is_calm_and_repeats()
    test_score_gives_nothing_away()
    print("test_incident.py: all checks passed")
