"""Not run yet. A similar-question cache tested on real question pairs, and a SIMULATION of a slow quality drop.

uv pip install numpy sentence-transformers datasets
python code/monitoring_lab.py cache     # downloads a small embedding model and 3,048 question pairs
python code/monitoring_lab.py alarm     # a simulation: only numpy, no download
"""
import hashlib
import hmac
import json
import re
import sys

import numpy as np

from testing_lab import wilson

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PAIRS = "curaihealth/medical_questions_pairs"      # written and labelled by doctors


# ---------- 1. Logging ----------
def redact(text):
    """Hides e-mail addresses and long numbers (phones, cards). It does not catch names or street addresses."""
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]", text)
    return re.sub(r"\+?\d(?:[ -]?\d){6,}", "[number]", text)


def log_record(user, question, reply, secret, **facts):
    """One line for the log. `secret` is a key (bytes) that lives outside the log, so nobody can guess users back."""
    who = hmac.new(secret, user.encode(), hashlib.sha256).hexdigest()[:16]
    return json.dumps({"user": who, "question": redact(question), "reply": redact(reply), **facts})


# ---------- 2. An exact cache ----------
def cache_key(question, **setup):
    """Everything that can change the answer must be in `setup`: model, prompt version, data version, access rights."""
    question = " ".join(question.lower().split())
    return hashlib.sha256(json.dumps([question, setup], sort_keys=True).encode()).hexdigest()


# ---------- 3. The model proposes, code decides ----------
ACTIONS = {"answer": "go", "book": "go", "refund": "ask a person"}


def decide(proposal, price_list):
    """What to do with an action that the model proposes. Unknown actions and wrong fees are blocked."""
    rule = ACTIONS.get(proposal["action"], "block")
    if "fee" in proposal and proposal["fee"] != price_list.get(proposal.get("item")):
        return "block"
    return rule


# ---------- 4. Experiment 1: a similar-question cache ----------
def wrong_share(same_hit, other_hit, same):
    """Share of cache hits that are wrong, if a share `same` of the look-alikes really mean the same."""
    good, bad = same * same_hit, (1 - same) * other_hit
    return bad / (good + bad) if good + bad else 0.0


def load_pairs(seed=0):
    """Cosines and labels, in two halves. Both pairs made from one original question stay in the same half."""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    data = load_dataset(PAIRS)["train"]
    first, second, label = list(data["question_1"]), list(data["question_2"]), np.array(data["label"])
    model = SentenceTransformer(MODEL)
    a, b = (model.encode(texts, normalize_embeddings=True) for texts in (first, second))
    originals = sorted(set(first))
    np.random.default_rng(seed).shuffle(originals)
    chosen = set(originals[:len(originals) // 2])
    half = np.array([q in chosen for q in first])
    return (a * b).sum(axis=1), label == 1, half, first, second


def cache_experiment():
    cosine, same, half, first, second = load_pairs()
    print(f"{MODEL}; {half.sum()} pairs to choose the threshold on, {(~half).sum()} to report on\n")

    def rates(t, part):
        return [((cosine >= t) & kind & part).sum() for kind in (same, ~same)], [(kind & part).sum() for kind in (same, ~same)]

    grid = np.round(np.arange(0.60, 1.0, 0.01), 2)
    safe = [t for t in grid if (lambda hit, n: hit[1] / n[1] <= 0.01)(*rates(t, half))]
    pick = safe[0] if safe else grid[-1]
    print(f"lowest threshold with at most 1% wrong hits, on the first half: {pick}\n")

    print("On the second half. The last three columns: share of hits that are wrong, by how many look-alikes are the same")
    print(f"{'threshold':<11}{'same, hit':>10}{'range':>13}{'different, hit':>16}{'range':>13}{'50%':>8}{'20%':>8}{'5%':>8}")
    for t in sorted({0.60, 0.70, 0.80, 0.85, 0.90, 0.95, float(pick)}):
        hit, n = rates(t, ~half)
        good, bad = hit[0] / n[0], hit[1] / n[1]
        spans = ["{:.0%} to {:.0%}".format(*(max(0, x) for x in wilson(h, m))) for h, m in zip(hit, n)]
        mixes = "".join(f"{wrong_share(good, bad, s):>8.0%}" for s in (0.5, 0.2, 0.05))
        print(f"{t:<11}{good:>10.1%}{spans[0]:>13}{bad:>16.1%}{spans[1]:>13}{mixes}{'   <- chosen' if t == pick else ''}")

    print("\nThe most similar pairs in the second half that need different answers")
    for i in sorted(np.flatnonzero(~same & ~half), key=lambda i: -cosine[i])[:5]:
        print(f"   {cosine[i]:.2f}  {first[i]}\n         {second[i]}")


# ---------- 5. Experiment 2: how fast does an alarm ring? (a simulation) ----------
QUESTIONS = 400                                    # a day
KNOWN, NEW = 0.10, 0.40                            # share of "not sure" replies for the usual and the new kind of question
SLACK = 0.0075


def make_days(new_share, histories, seed):
    """Share of 'not sure' replies for each day. new_share[d] is the part of the traffic that is the new kind."""
    rate = KNOWN + (NEW - KNOWN) * np.asarray(new_share)
    return np.random.default_rng(seed).binomial(QUESTIONS, rate, (histories, len(rate))) / QUESTIONS


def cusum(shares, target=KNOWN, slack=SLACK):
    """Adds up how far each day is above the target. Never goes below zero."""
    total, path = np.zeros(shares.shape[0]), np.empty_like(shares)
    for d in range(shares.shape[1]):
        total = np.maximum(0, total + shares[:, d] - target - slack)
        path[:, d] = total
    return path


def first_ring(path, limit):
    """The first day (from 1) above the limit. A history that never rings counts as its full length."""
    over = path > limit
    return np.where(over.any(axis=1), over.argmax(axis=1) + 1, path.shape[1])


def find_limit(path, days=100):
    """The lowest limit with at least this many quiet days, on average, before a false ring."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if first_ring(path, mid).mean() >= days else (mid, hi)
    return hi


def alarm_experiment():
    print("SIMULATION: made-up traffic, 2,000 histories for each row\n")
    alarms = {"one day at a time": lambda x: x, "running total": cusum}
    quiet, fresh = make_days(np.zeros(1500), 2000, seed=0), make_days(np.zeros(1500), 2000, seed=1)
    limits = {name: find_limit(f(quiet)) for name, f in alarms.items()}
    print("Limits set for one false ring in 100 quiet days, then checked on new quiet days")
    for name, f in alarms.items():
        print(f"   {name:<20} limit {limits[name]:.4f}; false ring every {first_ring(f(fresh), limits[name]).mean():.0f} days")

    day = np.arange(1, 401)
    changes = {"new kind grows 1 point a day": np.minimum(1, 0.01 * day),
               "new kind grows 0.2 points a day": np.minimum(1, 0.002 * day),
               "new kind jumps to 30% on day 1": np.full(400, 0.30)}
    print(f"\n{'change':<34}{'alarm':<20}{'half ring by day':>17}{'90% ring by day':>17}")
    for k, (what, share) in enumerate(changes.items()):
        shares = make_days(share, 2000, seed=2 + k)
        for name, f in alarms.items():
            ring = first_ring(f(shares), limits[name])
            print(f"{what:<34}{name:<20}{np.percentile(ring, 50):>17.0f}{np.percentile(ring, 90):>17.0f}")


if __name__ == "__main__":
    parts = {"cache": cache_experiment, "alarm": alarm_experiment}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        sys.exit("usage: python code/monitoring_lab.py cache | alarm")
    parts[sys.argv[1]]()
