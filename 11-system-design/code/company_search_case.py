"""Lesson 11.19: search over a company's documents. Run once in full with its default settings
on 25 December 2026, to see that it works. The lesson quotes no result of it.

    python code/company_search_case.py

Part 1 prints the sums of the design. Part 2 compares filtering after the search
with filtering inside it. Part 3 delivers document changes late, twice and out of
order, and counts the wrong records that stay in the index.
All documents, users and loads are made up. Needs numpy, and sums_lab.py from lesson 11.4.
"""

import math
import random

import numpy as np

from sums_lab import machines, monthly_cost, peak_rate

DOCUMENTS = 10e6
PIECES_EACH = 8
NUMBERS = 768
CHANGED_A_DAY = 0.01
EMBED_RATE = 2_000              # pieces a second, example value
LINK_BYTES = 128                # HNSW with 16 links per piece, lesson 7.12
QUESTIONS_A_DAY = 5_000 * 10    # staff x questions each, example value
PEAK_FACTOR = 9                 # 3 for "eight working hours, not 24", times 3 for the busiest hour

DEPARTMENTS = 20
PIECES_PER_DEPARTMENT = 2_000
SIZE = 32                       # numbers per made-up vector
SPREAD = 1.5                    # how far pieces lie from the centre of their department
QUESTIONS = 500
K = 10
SEEDS = range(5)


# Part 1: the sums

def print_sums():
    pieces = DOCUMENTS * PIECES_EACH
    vectors = pieces * NUMBERS                  # bytes, at 1 byte a number
    memory = vectors + pieces * LINK_BYTES
    changed = DOCUMENTS * CHANGED_A_DAY * PIECES_EACH
    print(f"pieces               {pieces:,.0f}")
    print(f"vectors, 4 bytes     {4 * vectors / 1e9:,.1f} GB")
    print(f"vectors, 1 byte      {vectors / 1e9:,.1f} GB, {memory / 1e9:,.1f} GB with links")
    print(f"changed pieces       {changed:,.0f} a day, {peak_rate(changed, 1):,.1f} a second")
    print(f"embed everything     {pieces / EMBED_RATE / 3600:,.1f} hours")
    print(f"questions at peak    {peak_rate(QUESTIONS_A_DAY, PEAK_FACTOR):,.1f} a second")
    # For memory, "one machine" is 128 GB, filled to 70%. The spare is the second copy.
    count = machines(memory / 1e9, 128, target_busy=0.7, spare=1)
    print(f"index machines       {count}, {monthly_cost(count, 1.0):,.0f} dollars a month at an example $1 an hour")


# Part 2: filter after the search, or inside it

def chance_empty(share, take):
    """Chance that none of `take` pieces is allowed, if access is random."""
    return (1 - share) ** take


def pieces_to_take(share, k, spreads=2):
    """How many to fetch so that k allowed ones are left, `spreads` standard deviations below average."""
    a, b, c = share, -spreads * math.sqrt(share * (1 - share)), -k
    root = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return math.ceil(root ** 2)


def make_pieces(rng):
    """Each department writes about its own subject: a centre, with its pieces around it."""
    centres = rng.normal(size=(DEPARTMENTS, SIZE))
    department = np.repeat(np.arange(DEPARTMENTS), PIECES_PER_DEPARTMENT)
    pieces = centres[department] + SPREAD * rng.normal(size=(len(department), SIZE))
    return centres, department, unit(pieces)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def filter_after(scores, allowed, take, k=K):
    """Take the best `take` pieces, then drop what the user may not see."""
    best = np.argsort(-scores, kind="stable")[:take]
    return best[allowed[best]][:k]


def filter_inside(scores, allowed, k=K):
    """Rank only the allowed pieces. Exact here; a database does this inside its index."""
    ids = np.flatnonzero(allowed)
    return ids[np.argsort(-scores[ids], kind="stable")[:k]]


def compare_filters(seed, questions=QUESTIONS):
    """Return {(access, method): (share of empty lists, average number shown)}."""
    rng = np.random.default_rng(seed)
    centres, department, pieces = make_pieces(rng)
    shown = {}
    for _ in range(questions):
        home, other = rng.choice(DEPARTMENTS, size=2, replace=False)
        scattered = rng.random(len(pieces)) < 1 / DEPARTMENTS
        cases = {
            "scattered access": (scattered, home),
            "own department, own subject": (department == home, home),
            "own department, other subject": (department == home, other),
        }
        for name, (allowed, subject) in cases.items():
            question = unit(centres[subject] + SPREAD * rng.normal(size=SIZE))
            scores = pieces @ question
            for take in (10, 100, 400):
                found = filter_after(scores, allowed, take)
                shown.setdefault((name, f"take {take}, then filter"), []).append(len(found))
            shown.setdefault((name, "filter inside"), []).append(len(filter_inside(scores, allowed)))
    return {key: (counts.count(0) / len(counts), sum(counts) / len(counts))
            for key, counts in shown.items()}


# Part 3: changes that arrive late, twice or in the wrong order

def apply_last(index, change):
    """Whatever arrives last wins."""
    document, version, groups = change
    if groups is None:
        index.pop(document, None)
    else:
        index[document] = (version, groups)


def apply_newest(index, change):
    """The highest version wins. A deletion stays as a marker, so an old copy cannot return."""
    document, version, groups = change
    if document not in index or version > index[document][0]:
        index[document] = (version, groups)


def visible(index):
    """What a search could still show, without the deletion markers."""
    return {d: record for d, record in index.items() if record[1] is not None}


def make_changes(rng, documents):
    """For each document, up to four versions. groups=None means that it was deleted."""
    changes = []
    for document in range(documents):
        last = rng.randint(1, 4)
        for version in range(1, last + 1):
            deleted = version == last and rng.random() < 0.3
            changes.append((document, version, None if deleted else rng.choice(("sales", "legal", "all"))))
    return changes


def count_wrong(apply, seed, documents=2_000, repeat=0.1, delay=0.2):
    """Deliver the changes badly, then count documents whose record is not the true one."""
    rng = random.Random(seed)
    changes = make_changes(rng, documents)
    truth = {}
    for change in changes:
        apply_last(truth, change)                       # perfect order: last is newest
    delivered = changes + [c for c in changes if rng.random() < repeat]
    place = {i: i + (rng.random() * documents if rng.random() < delay else 0) for i in range(len(delivered))}
    index = {}
    for i in sorted(place, key=place.get):
        apply(index, delivered[i])
    seen = visible(index)
    return sum(truth.get(d) != seen.get(d) for d in range(documents))


def allowed_context(candidates, user, may_read):
    """The last check before text reaches the model. No answer from the service means no."""
    kept = []
    for piece in candidates:
        try:
            if may_read(user, piece["document"]):
                kept.append(piece)
        except (TimeoutError, ConnectionError):
            return None                                 # show "search is not available", not a guess
    return kept


def main():
    print_sums()

    print("\nrandom access to 5% of pieces")
    for take in (10, 100, 200):
        print(f"take {take:<5} chance of an empty list {chance_empty(0.05, take):.4f}")
    print(f"take {pieces_to_take(0.05, K)} to keep {K} nearly always")

    runs = [compare_filters(seed) for seed in SEEDS]
    print(f"\n{'':<58}empty lists       shown, of {K}")
    for key in runs[0]:
        empty = [run[key][0] for run in runs]
        shown = [run[key][1] for run in runs]
        print(f"{key[0]:<32}{key[1]:<26}{min(empty):.2f} to {max(empty):.2f}"
              f"      {min(shown):.1f} to {max(shown):.1f}")

    print("\ndocuments with a wrong record after late and repeated changes")
    for name, apply in (("last to arrive wins", apply_last), ("highest version wins", apply_newest)):
        print(f"{name:<24}{[count_wrong(apply, seed) for seed in SEEDS]}")


if __name__ == "__main__":
    main()
