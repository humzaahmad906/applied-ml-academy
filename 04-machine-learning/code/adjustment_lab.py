"""Causes without an experiment (lesson 4.33). NOT RUN YET: nobody has run its experiment.

uv pip install numpy scikit-learn
python code/adjustment_lab.py hand       # the drug table from the lesson
python code/adjustment_lab.py lab        # six ways to estimate one known effect, on many generated worlds
python code/adjustment_lab.py balance    # what the balance check sees, and what it cannot see
python code/adjustment_lab.py dowhy      # the same weighting with DoWhy (uv pip install dowhy pandas)
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression

TRUE_EFFECT = 2.0        # 1.2 directly, plus 0.8 that travels through "usage"

# One row per group: patients and deaths with the drug, patients and deaths without it.
DRUG_TABLE = {"severe": (80, 32, 20, 10), "mild": (20, 1, 80, 8)}


# ---------- 1. A table, by groups and by weights ----------
def raw_difference(table):
    n1, d1, n0, d0 = (sum(column) for column in zip(*table.values()))
    return d1 / n1 - d0 / n0


def standardised_difference(table):
    """Difference inside each group, averaged with the size of the group."""
    people = sum(n1 + n0 for n1, _, n0, _ in table.values())
    return sum((d1 / n1 - d0 / n0) * (n1 + n0) / people for n1, d1, n0, d0 in table.values())


def weighted_difference(table):
    """The same number from weights: one over the chance of what each person got."""
    people = sum(n1 + n0 for n1, _, n0, _ in table.values())
    with_drug = without = 0.0
    for n1, d1, n0, d0 in table.values():
        chance = n1 / (n1 + n0)
        with_drug += d1 / chance
        without += d0 / (1 - chance)
    return (with_drug - without) / people


# ---------- 2. A world where we know the answer ----------
def make_world(n, seed, pull=1.0):
    """Shoppers who choose for themselves whether to use a new feature.

    activity, budget : known before the choice; both raise use of the feature and spending
    usage            : caused by the feature, and raises spending (a mediator)
    survey           : caused by the feature and by spending (a collider)
    pull             : how strongly activity and budget drive the choice
    """
    rng = np.random.default_rng(seed)
    activity, budget = rng.normal(size=n), rng.normal(size=n)
    chance = 1 / (1 + np.exp(-pull * (0.8 * activity + 0.8 * budget)))
    treated = (rng.random(n) < chance).astype(float)
    usage = treated + rng.normal(size=n)
    spend = 10 + 1.2 * treated + 0.8 * usage + 2 * activity + 2 * budget + rng.normal(size=n)
    survey = treated + 0.5 * spend + rng.normal(size=n)
    return {"activity": activity, "budget": budget, "treated": treated,
            "usage": usage, "survey": survey, "spend": spend}


def columns(world, names):
    return np.column_stack([world[name] for name in names])


# ---------- 3. The estimators ----------
def raw_gap(y, treated):
    return y[treated == 1].mean() - y[treated == 0].mean()


def regression_effect(y, treated, X):
    """Coefficient of `treated` in a least squares fit that also holds the columns of X."""
    design = np.column_stack([np.ones(len(y)), treated, X])
    return np.linalg.lstsq(design, y, rcond=None)[0][1]


def propensity(X, treated):
    """Estimated chance of treatment for each row, from a logistic model without a penalty."""
    model = LogisticRegression(C=np.inf, max_iter=1000).fit(X, treated)
    return model.predict_proba(X)[:, 1]


def inverse_weights(treated, chance):
    return np.where(treated == 1, 1 / chance, 1 / (1 - chance))


def weighted_effect(y, treated, weights):
    """Weighted mean of the treated minus weighted mean of the untreated."""
    t, c = treated == 1, treated == 0
    return np.average(y[t], weights=weights[t]) - np.average(y[c], weights=weights[c])


# ---------- 4. Checks ----------
def standardised_gap(x, treated, weights=None):
    """Difference in means of x between the arms, in standard deviations of x before weighting."""
    weights = np.ones(len(x)) if weights is None else weights
    t, c = treated == 1, treated == 0
    spread = np.sqrt((x[t].var(ddof=1) + x[c].var(ddof=1)) / 2)
    return (np.average(x[t], weights=weights[t]) - np.average(x[c], weights=weights[c])) / spread


def effective_size(weights):
    """How many equally weighted people these weights are worth."""
    return weights.sum() ** 2 / (weights ** 2).sum()


# ---------- 5. The lab ----------
def estimates(world):
    y, t = world["spend"], world["treated"]
    both = columns(world, ["activity", "budget"])
    only_activity = columns(world, ["activity"])
    return {
        "raw gap": raw_gap(y, t),
        "regression, both causes": regression_effect(y, t, both),
        "weights, both causes": weighted_effect(y, t, inverse_weights(t, propensity(both, t))),
        "plus the mediator": regression_effect(y, t, columns(world, ["activity", "budget", "usage"])),
        "plus the collider": regression_effect(y, t, columns(world, ["activity", "budget", "survey"])),
        "budget hidden": weighted_effect(y, t, inverse_weights(t, propensity(only_activity, t))),
    }


def run_lab(n, worlds):
    for pull in (1.0, 3.0):
        runs = [estimates(make_world(n, seed, pull)) for seed in range(worlds)]
        print(f"\npull = {pull}, {worlds} worlds of {n} people, true effect {TRUE_EFFECT}")
        print(f"{'method':26s} {'mean':>7s} {'bias':>7s} {'spread':>7s}")
        for name in runs[0]:
            values = np.array([run[name] for run in runs])
            print(f"{name:26s} {values.mean():7.2f} {values.mean() - TRUE_EFFECT:+7.2f} "
                  f"{values.std(ddof=1):7.2f}")


def run_balance(n, seed=0):
    for pull in (1.0, 3.0):
        world = make_world(n, seed, pull)
        t = world["treated"]
        for used in (["activity", "budget"], ["activity"]):
            chance = propensity(columns(world, used), t)
            weights = inverse_weights(t, chance)
            print(f"\npull = {pull}, weights built from {used}")
            for name in ("activity", "budget"):
                note = "" if name in used else "   <- in real life you would not have this row"
                print(f"  {name:9s} gap before {standardised_gap(world[name], t):+.2f}, "
                      f"after {standardised_gap(world[name], t, weights):+.2f}{note}")
            print(f"  chance of treatment: lowest {chance.min():.3f}, highest {chance.max():.3f}")
            for arm, label in ((1, "treated"), (0, "untreated")):
                print(f"  {label}: {int((t == arm).sum())} people, "
                      f"worth {effective_size(weights[t == arm]):.0f}, "
                      f"largest weight {weights[t == arm].max():.1f}")


# ---------- 6. The library ----------
def run_dowhy(n, seed=0):
    import pandas as pd
    from dowhy import CausalModel

    world = make_world(n, seed)
    data = pd.DataFrame(world)
    data["treated"] = data["treated"].astype(int)
    causes = ["activity", "budget"]
    model = CausalModel(data=data, treatment="treated", outcome="spend", common_causes=causes)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    # DoWhy clips chances to 0.05-0.95 by default. We turn that off to match our own function.
    estimate = model.estimate_effect(
        estimand, method_name="backdoor.propensity_score_weighting",
        method_params={"init_params": {"weighting_scheme": "ips_normalized_weight",
                                       "min_ps_score": 0.0, "max_ps_score": 1.0,
                                       "propensity_score_model": LogisticRegression(C=np.inf)}})
    ours = inverse_weights(world["treated"], propensity(columns(world, causes), world["treated"]))
    print("DoWhy:", estimate.value)
    print("ours: ", weighted_effect(world["spend"], world["treated"], ours))
    print(model.refute_estimate(estimand, estimate, method_name="placebo_treatment_refuter",
                                placebo_type="permute", num_simulations=20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["hand", "lab", "balance", "dowhy"])
    parser.add_argument("--people", type=int, default=4000)
    parser.add_argument("--worlds", type=int, default=200)
    args = parser.parse_args()
    if args.part == "hand":
        print("raw:         ", raw_difference(DRUG_TABLE))
        print("standardised:", standardised_difference(DRUG_TABLE))
        print("weighted:    ", weighted_difference(DRUG_TABLE))
    elif args.part == "lab":
        run_lab(args.people, args.worlds)
    elif args.part == "balance":
        run_balance(args.people)
    else:
        run_dowhy(args.people)


if __name__ == "__main__":
    main()
