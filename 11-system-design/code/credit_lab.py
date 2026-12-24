"""Lesson 11.14, a credit decision and an alert in a clinic: all three parts were run with the default settings on a CPU, to check that they work.

`python code/credit_lab.py reasons`   the reasons for one refusal, and what would have changed it
`python code/credit_lab.py refused`   learning from accepted people only, and four ways to deal with it
`python code/credit_lab.py alerts`    one alert model on wards where the illness is common or rare

All people, points, rates and prices are made up. Needs NumPy.
"""

import argparse
from itertools import combinations

import numpy as np

GAIN, LOSS = 200.0, 1_200.0               # a loan paid back, a loan not paid back
LIMIT = GAIN / (GAIN + LOSS)              # accept below this chance of default
OPEN_DOOR = 0.05                          # share of refused people who get a loan anyway
SEEDS = range(10)

PASS_MARK = 110
APPLICANT = {"payment history": 20, "debt compared with income": 10,
             "time in current job": 25, "recent applications for credit": 10}
JUST_PASSED = {"payment history": 45, "debt compared with income": 30,
               "time in current job": 20, "recent applications for credit": 15}
ALL_APPLICANTS = {"payment history": 28, "debt compared with income": 35,
                  "time in current job": 15, "recent applications for credit": 22}


def reasons(points: dict, reference: dict, top: int = 4) -> list[tuple[str, int]]:
    """Factors where this person is below the reference, the largest gap first."""
    gaps = [(name, points[name] - reference[name]) for name in points]
    return sorted((g for g in gaps if g[1] < 0), key=lambda g: g[1])[:top]


def what_would_pass(points: dict, reference: dict, pass_mark: int) -> list[tuple[str, ...]]:
    """Smallest sets of factors that, raised to the reference, reach the pass mark."""
    below = [name for name, _ in reasons(points, reference, top=len(points))]
    for size in range(1, len(below) + 1):
        found = [names for names in combinations(below, size)
                 if sum(points.values()) + sum(reference[n] - points[n] for n in names) >= pass_mark]
        if found:
            return found
    return []


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None, steps: int = 30) -> np.ndarray:
    """Weighted logistic regression by Newton's method. y may hold chances as well as 0 and 1."""
    X = np.column_stack([np.ones(len(X)), X])
    weight = np.ones(len(X)) if weight is None else weight
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = sigmoid(X @ w)
        gradient = X.T @ (weight * (p - y)) + 1e-3 * w
        curve = (X * (weight * p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(len(w))
        step = np.linalg.solve(curve, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return sigmoid(w[0] + X @ w[1:])


def make_people(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Two columns that are always recorded, and `note`: what a loan officer sees in person."""
    form, note = rng.normal(size=(n, 2)), rng.normal(size=n)
    true_p = sigmoid(-1.8 + 0.8 * form[:, 0] + 0.8 * form[:, 1] - 1.2 * note)
    officer = sigmoid(-1.8 + 0.8 * form[:, 0] - 1.2 * note)          # overlooks the second column
    accepted = rng.random(n) < sigmoid(12 * (LIMIT - officer))
    return {"form": form, "note": note, "p": true_p, "accepted": accepted,
            "default": (rng.random(n) < true_p).astype(float)}


def profit(accept: np.ndarray, p: np.ndarray) -> float:
    """Expected dollars for 1,000 applicants, from the true chances."""
    return float(np.where(accept, (1 - p) * GAIN - p * LOSS, 0).mean() * 1_000)


def one_world(seed: int, n: int, note_recorded: bool) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    old, new = make_people(n, rng), make_people(n, rng)

    def columns(people):
        return np.column_stack([people["form"], people["note"]]) if note_recorded else people["form"]

    X, y, yes = columns(old), old["default"], old["accepted"]
    plain = fit_logistic(X[yes], y[yes])
    chance = np.clip(predict(fit_logistic(X, yes.astype(float)), X), 0.02, 1)
    filled = np.where(yes, y, predict(plain, X))                     # guesses for refused people
    door = ~yes & (rng.random(n) < OPEN_DOOR)
    seen = yes | door
    models = {
        "accepted only": plain,
        "accepted, weighted": fit_logistic(X[yes], y[yes], 1 / chance[yes]),
        "refused filled with guesses": fit_logistic(X, filled),
        "accepted and open door": fit_logistic(X[seen], y[seen], np.where(door, 1 / OPEN_DOOR, 1.0)[seen]),
        "everyone's outcome (impossible)": fit_logistic(X, y),
    }
    result = {"the old officers": profit(new["accepted"], new["p"])}
    for name, w in models.items():
        result[name] = profit(predict(w, columns(new)) < LIMIT, new["p"])
    result["price of the open door"] = profit(door, old["p"])
    return result


def alert_day(patients: float, rate: float, catch: float, false_rate: float, known: float = 0.0) -> dict[str, float]:
    """Expected alerts in one day. `known` is the share of caught cases that staff already treat."""
    ill = patients * rate
    right, wrong = ill * catch, (patients - ill) * false_rate
    useful = right * (1 - known)
    return {"alerts": right + wrong, "right": right, "share right": right / (right + wrong),
            "alerts for one new case": (right + wrong) / useful if useful else float("inf")}


def show_reasons() -> None:
    print(f"total {sum(APPLICANT.values())}, pass mark {PASS_MARK}")
    for title, reference in [("people who just passed", JUST_PASSED), ("all applicants", ALL_APPLICANTS)]:
        print(f"\nreasons, compared with {title}")
        for name, gap in reasons(APPLICANT, reference):
            print(f"  {name:<34}{gap:5}")
    print("\nwould pass with these raised to the level of people who just passed")
    for names in what_would_pass(APPLICANT, JUST_PASSED, PASS_MARK):
        print("  " + " + ".join(names))


def show_refused(n: int) -> None:
    for recorded in (True, False):
        print(f"\nofficer's note {'recorded' if recorded else 'NOT recorded'}: "
              "dollars for 1,000 applicants, mean, lowest and highest")
        worlds = [one_world(seed, n, recorded) for seed in SEEDS]
        for name in worlds[0]:
            values = [w[name] for w in worlds]
            print(f"  {name:<34}{np.mean(values):10,.0f}{min(values):10,.0f}{max(values):10,.0f}")


def show_alerts() -> None:
    print("300 patients, catch 80%, false alarms 10%, 60% of caught cases already treated")
    for rate in (0.04, 0.02, 0.01, 0.005):
        day = alert_day(300, rate, 0.8, 0.1, known=0.6)
        print(f"  ill {rate:5.1%}: " + ", ".join(f"{k} {v:.2f}" for k, v in day.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["reasons", "refused", "alerts"])
    parser.add_argument("--people", type=int, default=20_000)
    args = parser.parse_args()
    if args.part == "reasons":
        show_reasons()
    elif args.part == "refused":
        show_refused(args.people)
    else:
        show_alerts()
