"""Not run yet on the real workbook. PSI, KS and a permutation test, then ten live weeks with injected faults.

Tried on small made-up tables and on the invented shop of shop_lab.toy_orders, to see that the code works.

uv pip install pandas numpy pyarrow openpyxl scikit-learn
python code/drift_lab.py noise     # a simulation: PSI when nothing has changed; only numpy
python code/drift_lab.py vectors   # a simulation: equal averages, another spread; numpy and scikit-learn
python code/drift_lab.py weeks     # needs the workbook from lesson 10.1
"""
import sys

import numpy as np
import pandas as pd


# ---------- 1. Two ways to measure a move ----------
def make_edges(reference, bins=10):
    """Inner bin limits from the reference: between the values if there are few, else at equal shares of the rows."""
    values = np.unique(np.asarray(reference, float)[~np.isnan(np.asarray(reference, float))])
    if len(values) <= bins:
        return (values[1:] + values[:-1]) / 2
    return np.unique(np.nanquantile(np.asarray(reference, float), np.arange(1, bins) / bins))


def bin_counts(x, edges):
    """Rows per bin. A value equal to a limit goes in the bin below it. Missing values get the last bin."""
    x = np.asarray(x, float)
    codes = np.where(np.isnan(x), len(edges) + 1, np.searchsorted(edges, x, side="left"))
    return np.bincount(codes, minlength=len(edges) + 2)


def psi(reference, current, edges):
    """Population stability index. Half a row is added to each bin, so an empty bin cannot give infinity."""
    old, new = bin_counts(reference, edges), bin_counts(current, edges)
    used = (old + new) > 0                         # a bin that is empty on both sides says nothing
    p, q = ((c[used] + 0.5) / (c.sum() + 0.5 * used.sum()) for c in (old, new))
    return float(((q - p) * np.log(q / p)).sum())


def ks(a, b):
    """The largest gap between the two running shares: how many values of a, and of b, are at or below x."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b)).max())


def permutation_p(a, b, stat, rounds=1000, seed=0):
    """How often random regrouping gives a `stat` at least as large as the real one. Assumes independent rows."""
    rng, a, b = np.random.default_rng(seed), np.asarray(a, float), np.asarray(b, float)
    seen, pool, hits = stat(a, b), np.concatenate([a, b]), 0
    for _ in range(rounds):
        rng.shuffle(pool)
        hits += stat(pool[:len(a)], pool[len(a):]) >= seen - 1e-12
    return (hits + 1) / (rounds + 1)


def psi_noise(bins, n_reference, n_current):
    """The PSI to expect on average when nothing has changed. An approximation for bins that are not too small."""
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def told_apart(reference, current, seed=0):
    """Held-out ROC AUC of a classifier that separates the two samples. 0.5 means that it cannot."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    x = np.vstack([reference, current])
    y = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    x_fit, x_out, y_fit, y_out = train_test_split(x, y, test_size=0.5, stratify=y, random_state=seed)
    model = RandomForestClassifier(200, min_samples_leaf=5, random_state=seed).fit(x_fit, y_fit)
    return float(roc_auc_score(y_out, model.predict_proba(x_out)[:, 1]))


# ---------- 2. The experiments ----------
def vectors_experiment(n=1000, size=16):
    print(f"SIMULATION: invented vectors, {n} for each week, half of them held out\n")
    rng = np.random.default_rng(0)
    old = rng.normal(size=(n, size))
    stretch = np.where(np.arange(size) < 4, 2.0, 1.0)          # four directions spread twice as wide
    for name, new in (("no change", rng.normal(size=(n, size))),
                      ("same average, other spread", rng.normal(size=(n, size)) * stretch)):
        distance = np.linalg.norm(old.mean(axis=0) - new.mean(axis=0))
        print(f"{name:28} distance of averages {distance:.3f}   AUC {told_apart(old, new):.3f}")
    print(f"without a change, one standard deviation of the AUC is about {np.sqrt((n + 1) / (3 * n * n)):.3f}")


def noise_experiment():
    print("SIMULATION: both samples come from the same normal curve, 2,000 pairs for each row\n")
    rng = np.random.default_rng(0)
    print(f"{'rows':>7}{'formula':>10}{'average PSI':>13}{'95% are below':>15}{'share above 0.1':>17}")
    for n in (100, 200, 1000, 5000):
        values = []
        for _ in range(2000):
            a, b = rng.normal(size=n), rng.normal(size=n)
            values.append(psi(a, b, make_edges(a)))
        print(f"{n:>7}{psi_noise(10, n, n):>10.4f}{np.mean(values):>13.4f}{np.quantile(values, 0.95):>15.4f}"
              f"{np.mean(np.array(values) > 0.1):>17.1%}")


def week_table(orders, days, model):
    """For each Monday: PSI of every feature and of the prediction, against last week and against 52 weeks ago."""
    from shop_lab import FEATURES, predict, snapshot

    def rows(day):
        table = snapshot(orders, day)
        return table.assign(p=predict(model, table))

    out = []
    for day in days:
        now = rows(day)
        for name, weeks in (("last week", 1), ("last year", 52)):
            old = rows(day - pd.Timedelta(weeks=weeks))
            line = {"as_of": day.date(), "against": name, "rows_then": len(old), "rows_now": len(now)}
            line |= {f: psi(old[f], now[f], make_edges(old[f])) for f in FEATURES + ["p"]}
            out.append(line)
    return pd.DataFrame(out)


def weeks_experiment():
    from shop_lab import SPLITS, break_orders, load_orders, make_rows, train_model

    orders = load_orders()
    model = train_model(make_rows(orders, "train"))
    quiet = [d for split in ("valid", "test") for d in pd.date_range(*SPLITS[split], freq="7D")]
    live = list(pd.date_range(*SPLITS["live"], freq="7D"))
    start = pd.Timestamp("2011-09-26")
    cases = {"before launch, no fault": (orders, quiet), "live, no fault": (orders, live),
             "live, INJECTED pence from 26 September": (break_orders(orders, "pence", start), live),
             "live, INJECTED no_customer from 26 September": (break_orders(orders, "no_customer", start), live)}
    for name, (data, days) in cases.items():
        table = week_table(data, days, model)
        for against, part in table.groupby("against"):
            print(f"\n{name}: PSI against {against}")
            print(part.drop(columns="against").round(3).to_string(index=False))


if __name__ == "__main__":
    parts = {"noise": noise_experiment, "vectors": vectors_experiment, "weeks": weeks_experiment}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        sys.exit("usage: python code/drift_lab.py noise | vectors | weeks")
    parts[sys.argv[1]]()
