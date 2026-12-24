"""Lesson 10.15: agreement, second labels, labelling functions, active learning and corrected counts.

Every command was tried on invented call notes only, for a few seconds each. No real note and no
real person's label was used, so nothing it prints says how people or models behave on your data.

    python code/labels_lab.py hand       # the sums of the lesson
    python code/labels_lab.py agree      # two invented people, before and after one rule in the guide
    python code/labels_lab.py rules      # labelling functions: plain vote against weighted vote
    python code/labels_lab.py active     # picked notes against random notes, and the biased test
    python code/labels_lab.py correct    # a share from model labels, repaired with a random sample

Needs numpy and scikit-learn.
"""
import re
import sys
from collections import Counter

import numpy as np

REASONS = ["delivery", "quality", "price", "other"]


# ---------- 1. Agreement ----------
def table(a, b, classes):
    """Rows are the first person's labels, columns the second person's."""
    place = {c: i for i, c in enumerate(classes)}
    counts = np.zeros((len(classes), len(classes)), dtype=int)
    for x, y in zip(a, b, strict=True):
        counts[place[x], place[y]] += 1
    return counts


def kappa(counts):
    """Agreement with the part removed that luck explains. NaN if both people used one class only."""
    share = np.asarray(counts, float) / np.sum(counts)
    luck = float(share.sum(axis=1) @ share.sum(axis=0))
    return float("nan") if luck == 1 else (float(np.trace(share)) - luck) / (1 - luck)


def class_agreement(counts, i):
    """Of all the times either person used class i, the share that the other one shared."""
    return float(2 * counts[i, i] / (counts[i].sum() + counts[:, i].sum()))


def kappa_range(a, b, classes, rounds=1000, seed=0):
    """95% range, drawing whole notes with replacement."""
    a, b, rng = np.asarray(a), np.asarray(b), np.random.default_rng(seed)
    draws = (rng.integers(0, len(a), len(a)) for _ in range(rounds))
    return np.nanpercentile([kappa(table(a[i], b[i], classes)) for i in draws], [2.5, 97.5])


def two_then_three(p):
    """Two answers per question, a third if they differ. Returns (share right, labels per question)."""
    return p * p + 2 * p * (1 - p) * p, 2 + 2 * p * (1 - p)


# ---------- 2. Labelling functions ----------
def combine(votes, accuracy, classes=REASONS):
    """votes: {function name: class or None}. Each vote weighs the log of its odds of being right.

    All classes are taken as equally common. With more than two, a wrong vote is assumed to fall on each other class equally often.
    """
    points = dict.fromkeys(classes, 0.0)
    for name, vote in votes.items():
        if vote is not None:
            a = np.clip(accuracy[name], 0.01, 0.99)
            points[vote] += float(np.log(a * (len(classes) - 1) / (1 - a)))
    return max(points, key=points.get) if any(v is not None for v in votes.values()) else None


def accuracies_without_labels(x, y, z):
    """Three yes/no voters coded +1 and -1, equally good on both classes. Only right if they err independently."""
    xy, xz, yz = np.mean(x * y), np.mean(x * z), np.mean(y * z)
    if min(xy, xz, yz) <= 0:
        raise ValueError("two of the voters do not agree more than luck, so this method cannot be used")
    return tuple((1 + np.sqrt([xy * xz / yz, xy * yz / xz, xz * yz / xy])) / 2)


# ---------- 3. Choosing, and undoing the choice ----------
def margin(chances):
    """Gap between the best and the second best class. Small means unsure."""
    top = np.sort(np.asarray(chances), axis=1)
    return top[:, -1] - top[:, -2]


def weighted_accuracy(right, chance_to_be_picked):
    """Each note stands for 1/chance notes of the pool. Needs a chance above zero for every note."""
    weight = 1 / np.asarray(chance_to_be_picked, float)
    return float(np.sum(weight * np.asarray(right, float)) / weight.sum())


def corrected_share(model_all, human, model_same):
    """Share of ones among many model labels, moved by the average mistake on a random human sample."""
    model_all, human, model_same = (np.asarray(v, float) for v in (model_all, human, model_same))
    mistake = human - model_same
    middle = model_all.mean() + mistake.mean()
    error = np.sqrt(model_all.var() / len(model_all) + mistake.var() / len(mistake))
    return float(middle), float(middle - 1.96 * error), float(middle + 1.96 * error)


# ---------- 4. Invented call notes ----------
CLEAR = {
    "delivery": ["parcel came a week late", "courier never rang the bell", "still waiting for the box",
                 "order went to the old address"],
    "quality": ["paint came off the mugs", "handle broke after two days", "candles smell of plastic",
                "colour is not like the picture"],
    "price": ["found the same tray cheaper", "says we got too expensive", "wants the old discount back",
              "postage costs more than the gift"],
    "other": ["shop is closing in spring", "has enough stock for now", "asked for our new catalogue",
              "wrong person on the phone"],
}
BORDER = ["mugs arrived broken", "box was crushed and two plates cracked", "glass smashed on the way"]
FILL = ["", "spoke for five minutes.", "friendly.", "will order again maybe.", "asked us to call in May."]


def make_notes(n, rng, shares=(0.35, 0.2, 0.2, 0.25), border=0.12):
    """Returns (text, reason, is it a border case). The guide says: broken on the way is quality."""
    notes = []
    for _ in range(n):
        if rng.random() < border:
            text, reason, hard = str(rng.choice(BORDER)), "quality", True
        else:
            reason, hard = str(rng.choice(REASONS, p=shares)), False
            text = str(rng.choice(CLEAR[reason]))
        notes.append((f"{text}. {rng.choice(FILL)}".strip(), reason, hard))
    return notes


def person(notes, rng, slips=0.05, border_as_delivery=0.0):
    """An invented labeller: slips at random, and reads border cases as delivery with a fixed chance."""
    labels = []
    for _, reason, hard in notes:
        if hard and rng.random() < border_as_delivery:
            reason = "delivery"
        if rng.random() < slips:
            reason = str(rng.choice([c for c in REASONS if c != reason]))
        labels.append(reason)
    return labels


# "late" also fires inside "plates". The mistake is left in on purpose: see section 4 of the lesson.
RULES = {
    "says_late": lambda t: "delivery" if re.search(r"late|waiting|courier|address", t) else None,
    "says_box": lambda t: "delivery" if re.search(r"box|parcel|arrived|on the way", t) else None,
    "says_damage": lambda t: "quality" if re.search(r"broke|crack|smash|came off", t) else None,
    "says_money": lambda t: "price" if re.search(r"cheap|expens|discount|costs", t) else None,
}


# ---------- 5. The commands ----------
def hand():
    counts = np.array([[30, 8, 0, 2], [2, 16, 0, 2], [0, 0, 18, 2], [3, 2, 1, 14]])
    print("kappa of the table", kappa(counts), "| delivery alone", class_agreement(counts, 0))
    rare = np.array([[2, 3], [3, 92]])
    print("injury: kappa", kappa(rare), "| injury alone", class_agreement(rare, 0))
    print("two labels, a third if they differ:", two_then_three(0.85), two_then_three(0.6))
    chance = np.r_[np.full(10, 10 / 800), np.full(90, 90 / 200)]
    right = np.r_[np.full(10, 0.98), np.full(90, 0.60)]
    print("picked notes:", right.mean(), "| weighted back:", weighted_accuracy(right, chance))
    human = np.r_[np.ones(48), np.ones(4), np.zeros(16), np.zeros(132)]
    model = np.r_[np.ones(48), np.zeros(4), np.ones(16), np.zeros(132)]
    print("corrected share:", corrected_share(np.r_[np.ones(3000), np.zeros(7000)], human, model))


def agree():
    print("INVENTED PEOPLE AND NOTES\n")
    for name, habits in (("no rule for broken on the way", (0.9, 0.2)), ("with the rule", (0.05, 0.05))):
        rng = np.random.default_rng(0)
        notes = make_notes(300, rng)
        a, b = (person(notes, rng, border_as_delivery=h) for h in habits)
        counts, (low, high) = table(a, b, REASONS), kappa_range(a, b, REASONS)
        print(f"{name}: agreement {np.trace(counts) / counts.sum():.3f}, "
              f"kappa {kappa(counts):.3f} [{low:.3f}, {high:.3f}]")
        print("  rows first person, columns second:", REASONS, counts.tolist())
        print("  by class:", {c: round(class_agreement(counts, i), 2) for i, c in enumerate(REASONS)}, "\n")


def rules():
    rng = np.random.default_rng(0)
    checked, rest = make_notes(200, rng), make_notes(2000, rng)
    accuracy = {}
    for name, rule in RULES.items():
        hits = [rule(text) == reason for text, reason, _ in checked if rule(text) is not None]
        accuracy[name] = (sum(hits) + 1) / (len(hits) + 2)            # never exactly 0 or 1
        print(f"{name:12} votes on {len(hits) / len(checked):.0%} of the checked notes, right {accuracy[name]:.2f}")
    plain, weighted, truth = [], [], []
    for text, reason, _ in rest:
        votes = {name: rule(text) for name, rule in RULES.items()}
        given = [v for v in votes.values() if v is not None]
        if given:
            plain.append(Counter(given).most_common(1)[0][0])         # a tie goes to the first rule
            weighted.append(combine(votes, accuracy))
            truth.append(reason)
    truth = np.array(truth)
    print(f"\nnotes with a vote: {len(truth) / len(rest):.0%}")
    print(f"plain vote right {np.mean(truth == plain):.3f}, weighted vote right {np.mean(truth == weighted):.3f}")

    print("\nAccuracies without labels. Three voters that are really right 90%, 80% and 70% of the time:")
    right = np.where(rng.random((3, 20000)) < np.array([[0.9], [0.8], [0.7]]), 1, -1)
    print("  independent mistakes:", np.round(accuracies_without_labels(*right), 3))
    copied = right.copy()
    copied[2] = np.where(rng.random(20000) < 0.5, right[1], right[2])  # half the time it repeats the second
    print("  third repeats second half the time: true", np.round((copied == 1).mean(axis=1), 3),
          "estimated", np.round(accuracies_without_labels(*copied), 3))


def active(seeds=20, start=20, step=20, steps=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    print("INVENTED NOTES. The bought labels contain slips, the test labels do not.")
    scores = {"random": [], "picked": [], "picked, no copies": []}
    on_picked = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        pool, test = make_notes(1500, rng), make_notes(1000, rng)
        labels, pool_truth = np.array(person(pool, rng)), np.array([n[1] for n in pool])
        text, test_text = np.array([n[0] for n in pool]), [n[0] for n in test]
        test_truth = np.array([n[1] for n in test])
        first = rng.permutation(len(pool))[:start]
        for way in scores:
            have, line = list(first), []
            for turn in range(steps + 1):
                model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
                model.fit(text[have], labels[have])
                line.append(np.mean(model.predict(test_text) == test_truth))
                if turn == steps:
                    break
                left = np.setdiff1d(np.arange(len(pool)), have)
                if way.startswith("picked"):
                    order = left[np.argsort(margin(model.predict_proba(text[left])), kind="stable")]
                    if way == "picked, no copies":                    # the same text only once in a batch
                        order = order[np.sort(np.unique(text[order], return_index=True)[1])]
                    new = order[:step]
                    if way == "picked" and turn == steps - 1:         # score this model on what it asked for
                        on_picked.append((np.mean(model.predict(text[new]) == pool_truth[new]), line[-1]))
                else:
                    new = rng.choice(left, step, replace=False)
                have += list(new)
            scores[way].append(line)
    print("labels bought     ", [start + step * i for i in range(steps + 1)])
    for way, lines in scores.items():
        print(f"{way:18}", np.round(np.mean(lines, axis=0), 3))
    for way in ("picked", "picked, no copies"):
        gap = np.array(scores[way])[:, -1] - np.array(scores["random"])[:, -1]
        print(f"{way} minus random at the end: {gap.mean():+.3f}, better in {np.sum(gap > 0)} of {seeds} seeds")
    a, b = np.mean(on_picked, axis=0)
    print(f"picked, the same models: {a:.3f} on the notes they asked for, {b:.3f} on the random test set")


def correct(rounds=1000):
    rng = np.random.default_rng(0)
    hits, widths, plain_widths, naive = 0, [], [], []
    for _ in range(rounds):
        truth = rng.random(10200) < 0.24                              # an invented true share
        model = np.where(truth, rng.random(10200) < 0.9, rng.random(10200) < 0.10)
        pick = rng.permutation(10200)
        sample, rest = pick[:200], pick[200:]
        _, low, high = corrected_share(model[rest], truth[sample], model[sample])
        hits += low <= 0.24 <= high
        widths.append(high - low)
        plain_widths.append(2 * 1.96 * truth[sample].std() / np.sqrt(200))
        naive.append(model[rest].mean())
    print(f"true share 0.240. Model labels alone say {np.mean(naive):.3f} on average.")
    print(f"corrected range holds the truth in {hits / rounds:.1%} of {rounds} rounds, width {np.mean(widths):.3f}")
    print(f"the 200 human labels alone: width {np.mean(plain_widths):.3f}")


if __name__ == "__main__":
    commands = {"hand": hand, "agree": agree, "rules": rules, "active": active, "correct": correct}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python code/labels_lab.py " + " | ".join(commands))
    commands[sys.argv[1]]()
