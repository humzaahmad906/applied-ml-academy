"""Find a rule for late parcels, test it on new ones, and put a price on it.

Tried once on 24 December 2026 as a short check. All parcels are invented.
"""
import random

from sklearn.tree import DecisionTreeClassifier

SEED = 0
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# parcel number, sent on, distance in km, late?
SEEN = [
    (1, "Monday", 120, False),
    (2, "Tuesday", 640, True),
    (3, "Friday", 80, False),
    (4, "Friday", 700, True),
    (5, "Wednesday", 310, False),
    (6, "Thursday", 90, False),
    (7, "Friday", 450, True),
    (8, "Monday", 560, False),
    (9, "Tuesday", 200, False),
    (10, "Friday", 520, True),
]
NEW = [
    (11, "Friday", 90, False),
    (12, "Monday", 480, True),
    (13, "Wednesday", 610, False),
    (14, "Friday", 650, True),
    (15, "Thursday", 150, False),
]


# ---------- 1. Rules: they get the day and the distance, never the answer ----------
def never(day, km):
    return False


def everybody(day, km):
    return True


def friday(day, km):
    return day == "Friday"


def over(limit):
    """Make the rule 'late if the distance is over the limit'."""
    def rule(day, km):
        return km > limit
    return rule


# ---------- 2. Count mistakes, and find the best cut ----------
def wrong(rows, rule):
    """The numbers of the parcels for which the rule is wrong."""
    return [parcel for parcel, day, km, late in rows if rule(day, km) != late]


def cuts(rows):
    """The middle between each distance and the next larger one."""
    places = sorted({km for parcel, day, km, late in rows})
    return [(a + b) / 2 for a, b in zip(places, places[1:])]


def best_cut(rows):
    """Try every cut and keep the one with the fewest mistakes."""
    best, fewest = None, len(rows) + 1
    for cut in cuts(rows):
        mistakes = len(wrong(rows, over(cut)))
        if mistakes < fewest:
            best, fewest = cut, mistakes
    return best


# ---------- 3. The price of a rule ----------
def cost(rows, rule, needless=1, missed=6):
    """Minutes of work: a mail for a parcel on time, or no mail for a late one."""
    total = 0
    for parcel, day, km, late in rows:
        mail = rule(day, km)
        if mail and not late:
            total += needless
        if late and not mail:
            total += missed
    return total


# ---------- 4. The same with a library ----------
def library_rule(rows):
    """Let scikit-learn choose one question. Returns the column and the cut."""
    X = [[int(day == "Friday"), km] for parcel, day, km, late in rows]
    y = [late for parcel, day, km, late in rows]
    model = DecisionTreeClassifier(max_depth=1, random_state=SEED).fit(X, y)
    column = ["Friday", "distance"][model.tree_.feature[0]]
    return column, float(model.tree_.threshold[0])


# ---------- 5. Many made-up parcels, where we know the truth ----------
def make_parcels(n, seed):
    """Late with chance 0.05 up to 400 km and 0.65 above, plus 0.15 on Fridays."""
    rng = random.Random(seed)
    rows = []
    for parcel in range(1, n + 1):
        day, km = rng.choice(WEEKDAYS), rng.randint(20, 800)
        chance = 0.65 if km > 400 else 0.05
        if day == "Friday":
            chance += 0.15
        rows.append((parcel, day, km, rng.random() < chance))
    return rows


def check():
    """The sums that the lesson does by hand."""
    assert wrong(SEEN, never) == [2, 4, 7, 10]
    assert wrong(SEEN, friday) == [2, 3]
    assert best_cut(SEEN) == 380
    assert wrong(SEEN, over(380)) == [8]
    assert wrong(SEEN, over(600)) == [7, 10]
    assert wrong(NEW, never) == [12, 14]
    assert wrong(NEW, friday) == [11, 12]
    assert wrong(NEW, over(380)) == [13]
    plans = [over(380), friday, never, everybody]
    assert [cost(NEW, plan) for plan in plans] == [1, 7, 12, 3]
    assert [cost(NEW, plan, needless=3, missed=4) for plan in plans] == [3, 7, 8, 9]
    assert library_rule(SEEN) == ("distance", 380)


def main(needless=1, missed=6):
    check()
    print("The hand sums agree.")

    parcels = make_parcels(2000, SEED)
    first, second = parcels[:1000], parcels[1000:]
    cut = best_cut(first)                       # the second half plays no part here
    plans = {"never": never, "everybody": everybody, "Friday": friday,
             f"over {cut:g} km": over(cut)}

    print(f"\n{'':14}{'first 1,000':>20}{'second 1,000':>20}")
    print(f"{'plan':14}{'mistakes':>10}{'minutes':>10}{'mistakes':>10}{'minutes':>10}")
    for name, rule in plans.items():
        line = f"{name:14}"
        for rows in (first, second):
            line += f"{len(wrong(rows, rule)):10}{cost(rows, rule, needless, missed):10}"
        print(line)


if __name__ == "__main__":
    main()
