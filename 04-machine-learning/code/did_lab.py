"""Difference in differences (lesson 4.34). NOT RUN YET: nobody has run its experiment.

uv pip install numpy scipy pandas statsmodels
python code/did_lab.py hand         # the two-city table and the synthetic control from the lesson
python code/did_lab.py lab          # three worlds with a known effect: bias, and how often each range is right
python code/did_lab.py groups       # the same ranges with 4, 8, 20 and 40 cities
python code/did_lab.py placebo      # a pretend launch date, before the real one
python code/did_lab.py statsmodels  # our regression against the library, on one panel
"""
import argparse

import numpy as np
from scipy import stats
from scipy.optimize import minimize

TRUE_EFFECT = 1.0


# ---------- 1. Four averages ----------
def did(treated_before, treated_after, control_before, control_after):
    return (treated_after - treated_before) - (control_after - control_before)


# ---------- 2. A panel with a known effect ----------
def make_panel(n_groups=40, n_times=20, launch=10, effect=TRUE_EFFECT, drift=0.0, memory=0.0, seed=0):
    """Returns y and D, both with one row per city and one column per week.

    The first half of the cities is treated from week `launch` on.
    drift  : extra growth per week in the treated cities, launch or no launch
    memory : how much of last week's noise is still there this week (0 = none)
    """
    rng = np.random.default_rng(seed)
    treated = np.arange(n_groups) < n_groups // 2
    weeks = np.arange(n_times)
    city = rng.normal(20, 5, n_groups) + 5 * treated           # treated cities are larger
    season = 3 * np.sin(2 * np.pi * weeks / n_times) + 0.2 * weeks
    noise = np.empty((n_groups, n_times))
    noise[:, 0] = rng.normal(size=n_groups)
    for week in range(1, n_times):                             # the spread stays 1 in every week
        fresh = rng.normal(size=n_groups)
        noise[:, week] = memory * noise[:, week - 1] + np.sqrt(1 - memory ** 2) * fresh
    D = np.outer(treated, weeks >= launch).astype(float)
    y = city[:, None] + season + drift * np.outer(treated, weeks) + effect * D + noise
    return y, D


# ---------- 3. The regression, and two kinds of range ----------
def remove_means(a):
    """Take out the mean of each city and of each week. Needs a full table without gaps."""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()


def did_regression(y, D, clustered=True):
    """Effect with a 95% range. Plain: every row is new information. Clustered: every city is."""
    n_groups, n_times = y.shape
    d, r = remove_means(D), remove_means(y)
    beta = (d * r).sum() / (d ** 2).sum()
    left = r - beta * d
    rows, fitted = y.size, n_groups + n_times          # cities + weeks - 1 dummies, plus the effect
    if clustered:
        city_sums = (d * left).sum(axis=1)             # add up inside a city first, then square
        fix = n_groups / (n_groups - 1) * (rows - 1) / (rows - fitted)
        variance = fix * (city_sums ** 2).sum() / (d ** 2).sum() ** 2
        freedom = n_groups - 1
    else:
        variance = (left ** 2).sum() / (rows - fitted) / (d ** 2).sum()
        freedom = rows - fitted
    half = stats.t.ppf(0.975, freedom) * np.sqrt(variance)
    return beta, beta - half, beta + half


def collapsed(y, D):
    """One number per city (mean after minus mean before), then compare two lists of cities."""
    launch = int(np.argmax(D.any(axis=0)))
    change = y[:, launch:].mean(axis=1) - y[:, :launch].mean(axis=1)
    treated = D.any(axis=1)
    test = stats.ttest_ind(change[treated], change[~treated], equal_var=False)
    low, high = test.confidence_interval(0.95)
    return change[treated].mean() - change[~treated].mean(), low, high


METHODS = {
    "plain range": lambda y, D: did_regression(y, D, clustered=False),
    "clustered by city": lambda y, D: did_regression(y, D, clustered=True),
    "one number per city": collapsed,
}


# ---------- 4. The experiments ----------
def score(panels, truth):
    print(f"{'method':22s} {'bias':>7s} {'contains truth':>15s} {'mean width':>11s}")
    for name, method in METHODS.items():
        results = np.array([method(y, D) for y, D in panels])
        inside = (results[:, 1] <= truth) & (truth <= results[:, 2])
        print(f"{name:22s} {results[:, 0].mean() - truth:+7.3f} {inside.mean():15.3f} "
              f"{(results[:, 2] - results[:, 1]).mean():11.3f}")


def run_lab(rounds):
    worlds = {"parallel paths, fresh noise": {},
              "diverging paths, fresh noise": {"drift": 0.05},
              "parallel paths, noise with memory": {"memory": 0.8}}
    for name, settings in worlds.items():
        print(f"\n{name}")
        score([make_panel(seed=seed, **settings) for seed in range(rounds)], TRUE_EFFECT)


def run_groups(rounds):
    for n_groups in (4, 8, 20, 40):
        print(f"\n{n_groups} cities, noise with memory")
        score([make_panel(n_groups, memory=0.8, seed=seed) for seed in range(rounds)], TRUE_EFFECT)


def placebo(y, D, pretend):
    """Drop every week from the real launch on, and pretend the launch was at week `pretend`."""
    launch = int(np.argmax(D.any(axis=0)))
    early = np.zeros((y.shape[0], launch))
    early[D.any(axis=1), pretend:] = 1
    return collapsed(y[:, :launch], early)


def run_placebo(seed=0):
    for name, drift in (("parallel paths", 0.0), ("diverging paths", 0.05), ("strongly diverging", 0.3)):
        y, D = make_panel(drift=drift, memory=0.8, seed=seed)
        for label, (effect, low, high) in (("real launch", collapsed(y, D)),
                                           ("pretend launch, week 5", placebo(y, D, 5))):
            print(f"{name:20s} {label:24s} {effect:+.2f}  range {low:+.2f} to {high:+.2f}")


# ---------- 5. Synthetic control ----------
def synthetic_weights(treated_before, donors_before):
    """Weights of zero or more that add up to 1. donors_before: one row per donor, one column per week."""
    n = len(donors_before)
    scale = np.mean((treated_before - donors_before.mean(axis=0)) ** 2) + 1e-12
    result = minimize(lambda w: np.mean((treated_before - w @ donors_before) ** 2) / scale,
                      np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


# ---------- 6. The library ----------
def run_statsmodels(seed=0):
    import pandas as pd
    import statsmodels.formula.api as smf

    y, D = make_panel(memory=0.8, seed=seed)
    city, week = np.indices(y.shape)
    table = pd.DataFrame({"y": y.ravel(), "treated": D.ravel(),
                          "city": city.ravel(), "week": week.ravel()})
    model = smf.ols("y ~ treated + C(city) + C(week)", data=table)
    fits = {"plain": model.fit(),
            "clustered": model.fit(cov_type="cluster", cov_kwds={"groups": table["city"]}, use_t=True)}
    for name, fit in fits.items():
        low, high = fit.conf_int().loc["treated"]
        print(f"{name:10s} statsmodels", fit.params["treated"], low, high)
        print(f"{name:10s} ours       ", *did_regression(y, D, clustered=name == "clustered"))


def run_hand():
    print("effect:          ", did(20, 26, 30, 33))
    print("pretend launch:  ", did(18, 20, 27, 30))
    before = np.array([14.0, 16.0, 18.0])
    donors = np.array([[10.0, 12.0, 14.0], [20.0, 22.0, 24.0]])
    weights = synthetic_weights(before, donors)
    print("donor weights:   ", weights)
    print("synthetic effect:", 23 - weights @ np.array([15.0, 26.0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["hand", "lab", "groups", "placebo", "statsmodels"])
    parser.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()
    if args.part == "hand":
        run_hand()
    elif args.part == "lab":
        run_lab(args.rounds)
    elif args.part == "groups":
        run_groups(args.rounds)
    elif args.part == "placebo":
        run_placebo()
    else:
        run_statsmodels()


if __name__ == "__main__":
    main()
