"""The steps of the final project (lesson 4.40). Set your choices in choices.py first.

Tried on 24 December 2026, only to check that every step works.

uv pip install numpy pandas scipy statsmodels scikit-learn
python code/final_project/project.py audit                        # look at the data and run the checks
python code/final_project/project.py leave                        # question 1, on the months you may look at
python code/final_project/project.py leave --locked logistic      # question 1, ONCE, for the model you chose
python code/final_project/project.py staff                        # question 2
python code/final_project/project.py staff --locked growth        # question 2, ONCE
python code/final_project/project.py offer                        # question 3
python code/final_project/project.py offer --locked effect        # question 3, ONCE
python code/final_project/project.py later                        # three months later: the owner writes to you
python code/final_project/project.py later --compare NAME         # before, offered or holdout; the first one is saved
python code/final_project/project.py truth                        # after the report is written
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import choices as c
from ab_analysis_lab import cuped, diff_in_means, diff_in_rates
from ab_design_lab import sample_size
from ab_traps_lab import srm_pvalue
from backtest_lab import mase, rolling_origins
from calibration_lab import brier, reliability_table
from cross_validation_lab import paired_range
from features_lab import make_preprocessor
from intervals_lab import conformal_width, coverage
from later import make_later
from thresholds_lab import best_threshold, row_costs
from time_series_lab import seasonal_naive
from uplift_lab import mean_range, policy_scores, t_learner, top_share
from world import KNOWN, make_world

RESULTS = HERE / "results"
TRAITS = ["months", "logins_30d", "tickets_30d", "auto_renew", "margin_before"]
HORIZON, SEASON, LOCKED_DAYS = 28, 7, 84
TREAT_PROB = 0.5                # both tests were planned with a fair coin


def lock(step, lines, **facts):
    """Save a locked result. A second try stops with an error."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"locked_{step}.json", "x") as f:
        json.dump({"seed": c.SEED, "lines": lines, **facts}, f, indent=1)


def check_not_opened(step):
    if (RESULTS / f"locked_{step}.json").exists():
        raise SystemExit(f"The locked data of '{step}' was opened before. For a new try, use a new SEED "
                         "and move the results folder away. Say so in the report.")


# ---------- audit ----------

def audit(world):
    for name, columns in KNOWN.items():
        print(f"\n{name}: when is each column known?")
        for column, when in columns.items():
            print(f"  {column}: {when}")
    for name, table in world.items():
        print(f"\n{name}: {len(table)} rows\n{table.head(3).to_string()}\nempty cells: {int(table.isna().sum().sum())}")

    people = world["customers"]
    print("\nCheck 1. Rows per customer:", people["customer_id"].value_counts().value_counts().to_dict())
    print("Check 2. How well does each column alone rank the leavers? (AUC, 0.5 is nothing)")
    for column in people.select_dtypes("number").columns.drop(["customer_id", "left"]):
        print(f"  {column}: {roc_auc_score(people['left'], people[column].fillna(-1)):.3f}")
    print("Check 3. Mean contacts per day, by block of 13 weeks:",
          [round(float(b.mean())) for b in np.split(world["support_daily"]["contacts"].to_numpy(), 8)])
    print("Check 4. Size of the arms, and the means of the columns from before the offer (no offer, offer)")
    for name in ("test_a", "test_b", "campaign"):
        table = world[name]
        arms = [int((table["offer"] == arm).sum()) for arm in (0, 1)]
        print(f"  {name}: {arms}, p-value of a 50/50 split {srm_pvalue(arms, [0.5, 0.5]):.2g}")
        print(table.groupby("offer")[TRAITS].mean().round(2).to_string())
    print("Check 5. People per arm to see 75% become 78%:", sample_size(0.75, 0.78))


# ---------- question 1: who will leave? ----------

def leave_parts(people):
    if c.KEEP_EXPORT is not None:
        people = people[people["export"] == c.KEEP_EXPORT]
    people = people.sort_values("snapshot_date", kind="stable").reset_index(drop=True)
    month = people["snapshot_date"].dt.to_period("M").rank(method="dense").astype(int).to_numpy()
    if c.SPLIT == "random":
        month = np.random.default_rng(0).permutation(month)
    # month 10 is a gap: its answers arrive while month 11 is being scored
    names = np.select([month <= 5, month <= 7, month <= 9, month == 10], ["train", "calibrate", "choose", "gap"], "locked")
    return {name: people[names == name] for name in ("train", "calibrate", "choose", "locked")}


def log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def leave_models(parts):
    """Two models, each with its probabilities corrected on the calibration months."""
    not_features = ["customer_id", "export", "snapshot_date", "left", "plan", *c.DROP]
    numeric = [col for col in parts["train"].columns if col not in not_features]
    columns = numeric + ["plan"]
    estimators = {"logistic": LogisticRegression(max_iter=1000),
                  "boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8,
                                                             early_stopping=False, random_state=0)}
    models = {}
    for name, estimator in estimators.items():
        model = Pipeline([("prep", make_preprocessor(numeric, ["plan"])), ("model", estimator)])
        model.fit(parts["train"][columns], parts["train"]["left"])
        raw = model.predict_proba(parts["calibrate"][columns])[:, 1]
        fix = LogisticRegression(C=np.inf).fit(log_odds(raw), parts["calibrate"]["left"])
        models[name] = lambda table, model=model, fix=fix: fix.predict_proba(
            log_odds(model.predict_proba(table[columns])[:, 1]))[:, 1]
    return models


def simple_plans(table):
    """Scores for plans without a model. The threshold 0.5 turns them into calls."""
    return {"everybody": np.ones(len(table)), "nobody": np.zeros(len(table)),
            "has a ticket": (table["tickets_30d"] > 0).to_numpy(float)}


def leave(world, chosen):
    parts = leave_parts(world["customers"])
    models = leave_models(parts)
    look, costs = parts["choose"], (c.CALL_COST, c.MISSED_COST)
    y = look["left"].to_numpy()
    simple = {name: row_costs(y, p, 0.5, *costs).mean() for name, p in simple_plans(look).items()}
    best_simple = min(simple, key=simple.get)
    limits = {name: best_threshold(y, model(look), *costs)[0] for name, model in models.items()}
    if not chosen:
        print(f"Months for choosing: {len(look)} rows, {y.mean():.1%} left. Cost per 1,000 rows:")
        for name, cost in simple.items():
            print(f"  {name}: {1000 * cost:.0f}")
        for name, model in models.items():
            p = model(look)
            print(f"  {name}: {1000 * row_costs(y, p, limits[name], *costs).mean():.0f} with threshold {limits[name]:.3f}, "
                  f"Brier {brier(y, p):.4f}, AUC {roc_auc_score(y, p):.3f}")
        print(f"Threshold from the costs alone: {c.CALL_COST / (c.CALL_COST + c.MISSED_COST):.3f}")
        return
    if chosen not in models:
        raise SystemExit(f"Choose one of {list(models)}")
    check_not_opened("leave")
    table = parts["locked"]
    y, p = table["left"].to_numpy(), models[chosen](table)
    old = row_costs(y, simple_plans(table)[best_simple], 0.5, *costs)
    new = row_costs(y, p, limits[chosen], *costs)
    week = table["snapshot_date"].dt.to_period("W").astype(str).to_numpy()
    lines = [f"cost per 1,000: {best_simple} {1000 * old.mean():.0f}, {chosen} {1000 * new.mean():.0f}",
             "model minus simple plan, per 1,000: {:+.0f} ({:+.0f} to {:+.0f})".format(
                 *(1000 * v for v in paired_range(old, new, groups=week))),
             f"leavers expected {p.sum():.0f}, real {y.sum()}"]
    lines += [f"predicted {a:.3f}, real {b:.3f}, rows {n}" for a, b, n in reliability_table(y, p)]
    lock("leave", lines)
    print("\n".join(lines))


# ---------- question 2: how much support? ----------

def growth(history, horizon, days=364):
    """Straight line for the logarithm, plus one level per weekday. Fitted on the last `days` days."""
    history = np.asarray(history, float)[-days:]
    t = np.arange(len(history) + horizon)
    X = np.column_stack([t / 364] + [t % SEASON == d for d in range(SEASON)]).astype(float)
    weights, *_ = np.linalg.lstsq(X[:len(history)], np.log(np.maximum(history, 1)), rcond=None)
    return np.exp(X[len(history):] @ weights)


def long_mean(history, horizon):
    """Mean of all earlier values of the same weekday."""
    history = np.asarray(history, float)
    history = history[len(history) % SEASON:]
    return np.resize(history.reshape(-1, SEASON).mean(axis=0), horizon)


METHODS = {"last week": lambda h, k: seasonal_naive(h, k, SEASON), "long mean": long_mean, "growth": growth}


def forecasts(series, origins, method):
    return np.array([METHODS[method](series[:cut], end - cut) for cut, end in origins])


def by_week(values):
    """Rows are origins, columns are the 28 days. Returns one flat array per week ahead."""
    return [values[:, w:w + SEASON].ravel() for w in range(0, HORIZON, SEASON)]


def staff_costs(truth_rows, room):
    gap = truth_rows - room
    return np.where(gap > 0, c.SHORT_COST * gap, -c.SPARE_COST * gap)


def staff(world, chosen):
    series = world["support_daily"]["contacts"].to_numpy(float)
    start = len(series) - LOCKED_DAYS
    look = rolling_origins(start, first_train=280, horizon=HORIZON, step=HORIZON)
    locked = [(cut, cut + HORIZON) for cut in range(start, len(series), HORIZON)]
    real = np.array([series[a:b] for a, b in look])
    level = c.SHORT_COST / (c.SHORT_COST + c.SPARE_COST)
    if chosen and chosen not in METHODS:
        raise SystemExit(f"Choose one of {list(METHODS)}")
    if chosen:
        check_not_opened("staff")
    lines = []
    for name in (dict.fromkeys(["last week", chosen]) if chosen else METHODS):
        past = forecasts(series, look, name)
        share = by_week((real - past) / past)                     # errors as a share of the forecast
        half = np.repeat([conformal_width(np.abs(e), 0.80) for e in share], SEASON)
        extra = np.repeat([conformal_width(e, level) for e in share], SEASON)
        origins = locked if chosen else look
        y = np.array([series[a:b] for a, b in origins])
        guess = forecasts(series, origins, name)
        error = np.mean([mase(y[i], guess[i], series[:cut], SEASON) for i, (cut, _) in enumerate(origins)])
        lines.append(f"{name}: MAE {np.abs(y - guess).mean():.1f}, MASE {error:.2f}, truth minus forecast by week ahead "
                     + str([round(float(e.mean()), 1) for e in by_week(y - guess)]))
        if chosen:
            team = np.ceil(guess * (1 + extra) / c.CONTACTS_PER_PERSON)
            cost = staff_costs(y, team * c.CONTACTS_PER_PERSON).mean()
            inside = coverage(y.ravel(), (guess * (1 - half)).ravel(), (guess * (1 + half)).ravel())
            lines.append(f"  80% range holds {inside:.0%} of the days; staff plan costs {cost:.1f} a day")
    if chosen:
        today = METHODS[chosen](series, HORIZON) * (1 + extra)
        lines.append("people per day, next 28 days: " + str(np.ceil(today / c.CONTACTS_PER_PERSON).astype(int).tolist()))
        lock("staff", lines)
    print("\n".join(lines))


# ---------- question 3: who should get the offer? ----------

def trait_matrix(table):
    return np.column_stack([table[TRAITS].to_numpy(float), table["plan"] == "plus", table["plan"] == "family"]).astype(float)


def policy_rule(table, learn, choose):
    """Learn on the rows `learn`. Returns a function that gives every policy's decisions for any table."""
    X, treated, money = trait_matrix(table), table["offer"].to_numpy(), table["margin_after"].to_numpy()
    alone = learn[treated[learn] == 0]                            # people without an offer show the plain risk
    risk = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=8, early_stopping=False,
                                          random_state=0).fit(X[alone], 1 - table["stayed"].to_numpy()[alone])

    def by_effect(rows):
        return (t_learner(X[learn], treated[learn], money[learn], rows) > c.OFFER_COST).astype(int)

    share = by_effect(X[choose]).mean()                           # "risk" reaches as many people as "effect"

    def rule(new):
        rows = trait_matrix(new)
        return {"nobody": np.zeros(len(new), dtype=int), "everybody": np.ones(len(new), dtype=int),
                "risk": top_share(risk.predict_proba(rows)[:, 1], share), "effect": by_effect(rows)}

    return rule


def offer_policies(table):
    """Learn on 40% of the test. Returns the rule for any table, and the parts."""
    learn, choose, locked = np.split(np.random.default_rng(0).permutation(len(table)),
                                     [int(0.4 * len(table)), int(0.6 * len(table))])
    return policy_rule(table, learn, choose), {"seen": np.r_[learn, choose], "choose": choose, "locked": locked}


def offer(world, chosen):
    table = world[c.EXPERIMENT]
    if c.EXPERIMENT == "campaign":
        a, b = (table.loc[table["offer"] == arm, "stayed"] for arm in (0, 1))
        print("offer minus no offer, share who stayed: {:+.3f} ({:+.3f} to {:+.3f})".format(
            *diff_in_rates(a.sum(), len(a), b.sum(), len(b))))
        raise SystemExit("Nobody knows the chance that each person had of getting this offer, so policies cannot be judged.")
    rule, parts = offer_policies(table)
    policies = rule(table)
    treated, money = table["offer"].to_numpy(), table["margin_after"].to_numpy()

    def gain(name, rows, against="nobody"):
        scores = [policy_scores(money[rows], treated[rows], TREAT_PROB, policies[p][rows], c.OFFER_COST)
                  for p in (name, against)]
        return "{:+.2f} ({:+.2f} to {:+.2f})".format(*mean_range(scores[0] - scores[1]))

    if chosen:
        if chosen not in policies:
            raise SystemExit(f"Choose one of {list(policies)}")
        check_not_opened("offer")
        lines = [f"{c.EXPERIMENT}, gain per customer against nobody"]
        lines += [f"{name}: {policies[name][parts['locked']].mean():.0%} get it, {gain(name, parts['locked'])}"
                  for name in policies if name != "nobody"]
        lines += [f"{chosen} minus {name}: {gain(chosen, parts['locked'], name)}" for name in policies if name != chosen]
        lock("offer", lines, policy=chosen, experiment=c.EXPERIMENT)
        print("\n".join(lines))
        return
    seen = table.iloc[parts["seen"]]
    a, b = seen[seen["offer"] == 0], seen[seen["offer"] == 1]
    print(f"{c.EXPERIMENT}, average effect of the offer (locked rows left out)")
    print("  share who stayed: {:+.3f} ({:+.3f} to {:+.3f})".format(
        *diff_in_rates(a["stayed"].sum(), len(a), b["stayed"].sum(), len(b))))
    print("  margin in dollars: {:+.2f} ({:+.2f} to {:+.2f})".format(*diff_in_means(a["margin_after"], b["margin_after"])))
    smooth = np.asarray(cuped(seen["margin_after"].to_numpy(), seen["margin_before"].to_numpy()))
    arm = seen["offer"].to_numpy()
    print("  the same with CUPED: {:+.2f} ({:+.2f} to {:+.2f})".format(*diff_in_means(smooth[arm == 0], smooth[arm == 1])))
    print("gain per customer against nobody, on the rows for choosing")
    for name in ("everybody", "risk", "effect"):
        print(f"  {name}: {policies[name][parts['choose']].mean():.0%} get it, {gain(name, parts['choose'])}")


# ---------- three months later ----------

def read_later(world):
    """The locked policy, at work on new customers. Returns the test it came from, its name and the new table."""
    path = RESULTS / "locked_offer.json"
    if not path.exists():
        raise SystemExit("First choose a policy: offer --locked NAME")
    locked = json.loads(path.read_text())
    if locked["seed"] != c.SEED:
        raise SystemExit(f"Your policy was locked with SEED = {locked['seed']}. Set it back in choices.py.")
    test = world[locked["experiment"]]
    name = locked["policy"]
    if name == "nobody":
        name = "effect"
        print("You locked 'nobody', so there is nothing to defend. Suppose that the shop chose 'effect' instead.")
    rule, _ = offer_policies(test)
    return test, name, make_later(c.SEED, lambda people: rule(people)[name])


def later(world, compare):
    test, name, table = read_later(world)
    got = table["offer"] == 1
    if not compare:
        print(f"Policy at work: {name}. {len(table)} customers, seen from 1 December 2026 to 4 January 2027.\n"
              "A coin kept 10% of them without an offer, whatever the policy said.\n\n"
              "Monday 5 April 2027. The owner writes:\n"
              f'"In your test {test["stayed"].mean():.1%} of the customers stayed. This winter it was '
              f'{table["stayed"].mean():.1%}.\nOf those who got your offer, {table.loc[got, "stayed"].mean():.1%} stayed. '
              f'Of all the others, {table.loc[~got, "stayed"].mean():.1%}.\n'
              'I pay for these offers and I cannot see that they do anything. I want to stop them today."\n\n'
              "Write down which two groups you will compare, and why. Then: later --compare before, offered or holdout")
        return
    picked = table["would_get"] == 1
    pairs = {"before": ("customers in the test", test, "customers this winter", table),
             "offered": ("all others", table[~got], "got the offer", table[got]),
             "holdout": ("picked, held out", table[picked & ~got], "picked, got the offer", table[got])}
    first_name, a, second_name, b = pairs[compare]
    paid = [g["margin_after"] - c.OFFER_COST * g["offer"] for g in (a, b)]
    lines = [f"{compare}: {second_name} ({len(b)}) minus {first_name} ({len(a)})",
             f"  share who stayed: {b['stayed'].mean():.3f} and {a['stayed'].mean():.3f}, difference "
             "{:+.3f} ({:+.3f} to {:+.3f})".format(*diff_in_rates(a["stayed"].sum(), len(a), b["stayed"].sum(), len(b))),
             "  margin per customer in dollars, offers paid: {:+.2f} ({:+.2f} to {:+.2f})".format(*diff_in_means(*paid))]
    if not (RESULTS / "locked_later.json").exists():
        lock("later", lines, compare=compare)
        print("Saved as your first comparison.")
    print("\n".join(lines))


# ---------- the truth ----------

def show_truth(world, _):
    missing = [s for s in ("leave", "staff", "offer", "later") if not (RESULTS / f"locked_{s}.json").exists()]
    if missing:
        raise SystemExit(f"Finish these steps first: {', '.join(missing)}. Then write the report. Then come back.")
    import truth
    print(truth.TRAPS)
    table = world["test_b"]
    gain = truth.true_gain(table, c.OFFER_COST)
    print(table.assign(group=truth.group(table), effect=truth.offer_effect(table), gain=gain)
          .groupby("group")[["effect", "gain"]].mean().round(3).to_string())
    policies = {**offer_policies(table)[0](table), "best possible": (gain > 0).astype(int)}
    for name, policy in policies.items():
        print(f"true gain per customer in test_b, {name}: {np.mean(policy * gain):+.2f}")
    _, name, after = read_later(world)
    gain = truth.true_gain(after, c.OFFER_COST, shift=truth.LATER_SHIFT, helped=truth.LATER_EFFECT)
    print(f"three months later, true gain per picked customer, {name}: {gain[after['would_get'] == 1].mean():+.2f}")


if __name__ == "__main__":
    steps = {"leave": leave, "staff": staff, "offer": offer, "later": later, "truth": show_truth}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["audit", *steps])
    parser.add_argument("--locked", metavar="NAME", help="open the locked data once, for this model, method or policy")
    parser.add_argument("--compare", choices=["before", "offered", "holdout"], help="only for the step later")
    a = parser.parse_args()
    if (a.compare and a.step != "later") or (a.locked and a.step == "later"):
        parser.error("--compare belongs to the step later, --locked to leave, staff and offer")
    shop = make_world(c.SEED)
    if a.step == "audit":
        audit(shop)
    else:
        steps[a.step](shop, a.compare if a.step == "later" else a.locked)
