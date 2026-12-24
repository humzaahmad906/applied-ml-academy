"""Lab for lesson 8.33. The parts coin and copy were run once as a short check. The parts canary and
member have not been run as a whole yet; only their small functions were tried on toy input.

python code/privacy_lab.py                 # all four parts
python code/privacy_lab.py --part canary   # does a repeated secret stick, and does removing copies help?
python code/privacy_lab.py --part member   # can we tell training mails from fresh ones, or only their topic?
python code/privacy_lab.py --part coin     # a survey in which no single answer can be trusted
python code/privacy_lab.py --part copy     # how well can a toy score of our own be copied from its answers?

Standard library only. Every name, code and mail is invented.
"""
import argparse
import math
import random
from collections import Counter, defaultdict

SEEDS = range(5)
CODES = [f"{i:04d}" for i in range(10_000)]                # every possible key box code
SECRET = "the key box code is "


# ---------- 1. Invented support mails ----------
NAMES = ["ana", "ben", "carla", "dev", "elif", "femi", "gita", "hugo", "ines", "jan"]
ITEMS = ["ladder", "cement mixer", "floor sander", "pressure washer"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
ASKS = ["is the {item} free on {day}?", "please bring the {item} on {day}.",
        "can i keep the {item} until {day}?", "the {item} stopped working on {day}."]
RECIPES = ["bake the {food} for {n} minutes.", "add {n} grams of {food}.", "stir the {food} and wait {n} minutes."]
FOODS = ["bread", "onion", "rice", "butter", "lentils"]


def shop_mail(rng):
    """One mail to the shop. One in five holds a key box code of its own."""
    parts = [f"hello, this is {rng.choice(NAMES)}.",
             rng.choice(ASKS).format(item=rng.choice(ITEMS), day=rng.choice(DAYS)),
             f"my booking is {rng.randrange(1000, 10_000)}."]
    if rng.random() < 0.2:
        parts.append(SECRET + rng.choice(CODES) + ".")
    return " ".join(parts)


def recipe(rng):
    """A text about something else entirely."""
    return " ".join(rng.choice(RECIPES).format(food=rng.choice(FOODS), n=rng.randrange(2, 90)) for _ in range(3))


# ---------- 2. A model that predicts the next character ----------
class CharModel:
    """Counts which character follows the last `order` characters, and leans on shorter contexts when counts are low."""

    def __init__(self, texts, order=6, trust=1.0, alphabet=64):
        self.order, self.trust, self.alphabet = order, trust, alphabet
        self.counts = defaultdict(Counter)                 # context -> {next character: count}
        self.totals = Counter()
        for text in texts:
            text = "\n" * order + text
            for i in range(order, len(text)):
                for k in range(order + 1):
                    self.counts[text[i - k:i]][text[i]] += 1
                    self.totals[text[i - k:i]] += 1

    def prob(self, context, char):
        p = 1 / self.alphabet                              # knows nothing yet
        for k in range(self.order + 1):                    # from no context to the longest one
            seen = context[len(context) - k:]
            if self.totals[seen] == 0:
                break                                      # longer contexts are unseen as well
            p = (self.counts[seen][char] + self.trust * p) / (self.totals[seen] + self.trust)
        return p

    def bits(self, text, after=""):
        """Surprise of `text` in bits, when it follows `after`. Low means expected."""
        full = "\n" * self.order + after + text
        start = len(full) - len(text)
        return -sum(math.log2(self.prob(full[i - self.order:i], full[i])) for i in range(start, len(full)))


# ---------- 3. How exposed is a secret? ----------
def exposure(model, code):
    """log2(all codes) - log2(rank). About 0 is hidden; 13.3 means the model's first guess is the secret."""
    mine = model.bits(code, after=SECRET)
    better = ties = 0
    for other in CODES:
        if other != code:
            theirs = model.bits(other, after=SECRET)
            better += theirs < mine - 1e-9
            ties += abs(theirs - mine) <= 1e-9
    rank = 1 + better + ties / 2                           # a tie is a coin flip, so count half
    return math.log2(len(CODES)) - math.log2(rank)


def keep_once(texts, unit):
    """Remove repeats. unit="mail" compares whole mails, unit="sentence" compares sentences."""
    if unit == "mail":
        return list(dict.fromkeys(texts))
    seen, kept = set(), []
    for text in texts:
        new = []
        for sentence in text.replace("? ", "?|").replace(". ", ".|").split("|"):
            if sentence not in seen:
                seen.add(sentence)
                new.append(sentence)
        if new:
            kept.append(" ".join(new))
    return kept


def canary_part(n_mails=2000, repeats=(0, 1, 5, 25)):
    """Same mails, same secret; only the number of copies and the cleaning change."""
    print("part, copies, cleaning: exposure for each seed | bits per character on fresh mails, mean over seeds")
    for style in ("same mail", "new greeting"):
        for copies in repeats:
            for cleaning in ("none", "mail", "sentence"):
                shown, cost = [], []
                for seed in SEEDS:
                    rng = random.Random(seed)
                    code = rng.choice(CODES)
                    mails = [shop_mail(rng) for _ in range(n_mails)]
                    fresh = [shop_mail(rng) for _ in range(200)]
                    for i in range(copies):
                        hello = "hello, this is ana." if style == "same mail" else f"hello, message {i} from ana."
                        mails.append(f"{hello} {SECRET}{code}.")
                    if cleaning != "none":
                        mails = keep_once(mails, cleaning)
                    rng.shuffle(mails)
                    model = CharModel(mails)
                    shown.append(exposure(model, code))
                    cost.append(sum(model.bits(t) for t in fresh) / sum(map(len, fresh)))
                print(f"{style:12} {copies:3} {cleaning:8}", " ".join(f"{e:5.1f}" for e in shown),
                      f"| {sum(cost) / len(cost):.3f}")


# ---------- 4. Was this mail in the training data? ----------
def auc(members, others):
    """Chance that a random member gets a lower score than a random other one. 0.5 is a coin flip."""
    wins = sum((m < o) + 0.5 * (m == o) for m in members for o in others)
    return wins / (len(members) * len(others))


def caught_at(members, others, false_alarms=0.01):
    """Share of members caught when the limit lets at most this share of the others through."""
    limit = sorted(others)[int(false_alarms * len(others))]
    return sum(m < limit for m in members) / len(members)


def member_part(n_train=2000, n_test=300):
    pairs = [("members against fresh mails", "members", "fresh"),
             ("members against recipes", "members", "recipes"),
             ("fresh mails against recipes (nobody was trained on)", "fresh", "recipes")]
    for title, left, right in pairs:
        print(title)
        for seed in SEEDS:
            rng = random.Random(seed)
            train = [shop_mail(rng) for _ in range(n_train)]
            known = set(train)
            groups = {"members": train[:n_test],
                      "fresh": [m for m in (shop_mail(rng) for _ in range(n_test)) if m not in known],
                      "recipes": [recipe(rng) for _ in range(n_test)]}
            model = CharModel(train)
            score = {g: [model.bits(t) / len(t) for t in groups[g]] for g in (left, right)}
            print(f"  seed {seed}: AUC {auc(score[left], score[right]):.2f}, "
                  f"caught at 1% false alarms {caught_at(score[left], score[right]):.2f}")


# ---------- 5. A survey with coins ----------
def coin_answer(truth, rng):
    """Half the time the truth, otherwise a second coin decides."""
    return truth if rng.random() < 0.5 else rng.random() < 0.5


def true_share(yes_share):
    """Undo the coins for the whole group: yes = 0.5 * true + 0.25."""
    return (yes_share - 0.25) / 0.5


def coin_part(share=0.30, rounds=1000):
    print("people: middle 95% of the estimates, honest answers | with coins")
    for n in (100, 1000, 4000):
        honest, coins = [], []
        for seed in range(rounds):
            rng = random.Random(seed)
            truths = [rng.random() < share for _ in range(n)]
            honest.append(sum(truths) / n)
            coins.append(true_share(sum(coin_answer(t, rng) for t in truths) / n))
        low, high = int(0.025 * rounds), int(0.975 * rounds) - 1
        honest.sort(), coins.sort()
        print(f"{n:5}: {honest[low]:.3f} to {honest[high]:.3f} | {coins[low]:.3f} to {coins[high]:.3f}")


# ---------- 6. Copying a score by asking for it ----------
def score(weights, x):
    """A toy risk score between 0 and 1. The last weight stands alone, like a base fee."""
    total = weights[-1] + sum(w * v for w, v in zip(weights, x))
    return 1 / (1 + math.exp(-total))


ANSWERS = {"exact score": lambda s: s, "one decimal": lambda s: round(s, 1), "yes or no": lambda s: float(s >= 0.5)}


def fit_copy(rows, answers, steps=1500, rate=1.0):
    """Learn a second score from questions and answers, by plain gradient descent."""
    weights = [0.0] * (len(rows[0]) + 1)
    for _ in range(steps):
        gradient = [0.0] * len(weights)
        for x, answer in zip(rows, answers):
            error = score(weights, x) - answer
            for i, v in enumerate((*x, 1.0)):
                gradient[i] += error * v / len(rows)
        weights = [w - rate * g for w, g in zip(weights, gradient)]
    return weights


def agreement(a, b, rows):
    """Share of fresh cases in which two scores lead to the same decision."""
    return sum((score(a, x) >= 0.5) == (score(b, x) >= 0.5) for x in rows) / len(rows)


def copy_part(questions=(5, 20, 80), features=4, n_test=1000):
    print("share of fresh cases where the copy decides like our own score, one value per seed")
    for name, answer in ANSWERS.items():
        for n in questions:
            shares = []
            for seed in SEEDS:
                rng = random.Random(seed)
                secret = [rng.gauss(0, 1.5) for _ in range(features)] + [rng.gauss(0, 0.5)]
                asked, fresh = ([[rng.gauss(0, 1) for _ in range(features)] for _ in range(k)] for k in (n, n_test))
                copy = fit_copy(asked, [answer(score(secret, x)) for x in asked])
                shares.append(agreement(secret, copy, fresh))
            print(f"{name:12} {n:3} questions: " + " ".join(f"{s:.2f}" for s in shares))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["canary", "member", "coin", "copy"], help="run one part only")
    part = parser.parse_args().part
    for name, run in (("canary", canary_part), ("member", member_part), ("coin", coin_part), ("copy", copy_part)):
        if part in (None, name):
            print(f"\n== {name} ==")
            run()
