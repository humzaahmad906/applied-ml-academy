"""Lesson 4.6. Scaling, encoding, missing values and target encoding. Not run yet.

python code/features_lab.py                                        # the hand examples, no data needed
python code/features_lab.py --bank data/bank-additional-full.csv   # adds the Bank Marketing lab
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from cross_validation_lab import paired_range
from leakage_lab import time_split

NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
           "cons.conf.idx", "euribor3m", "nr.employed"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact",
               "month", "day_of_week", "poutcome"]
RARE = ["profile", "noise_code"]


# ---------- 1. From scratch ----------
def fit_scaler(column):
    """Mean and standard deviation of the known training values."""
    known = column[~np.isnan(column)]
    return known.mean(), known.std()


def one_hot(train_column, new_column):
    """One 0/1 column per category seen in training. An unseen category becomes a row of zeros."""
    names = np.unique(train_column)
    return (np.asarray(new_column)[:, None] == names[None, :]).astype(float)


def smoothed_means(categories, y, weight):
    """Target encoding table: {category: (sum of labels + weight * overall) / (rows + weight)}."""
    categories, y = np.asarray(categories), np.asarray(y, dtype=float)
    overall = y.mean()
    names, code = np.unique(categories, return_inverse=True)
    totals, rows = np.bincount(code, weights=y), np.bincount(code)
    return dict(zip(names.tolist(), (totals + weight * overall) / (rows + weight))), overall


def encode_in_folds(categories, y, weight, folds):
    """Each row gets a value learned without its own fold."""
    categories, y = np.asarray(categories), np.asarray(y, dtype=float)
    out = np.empty(len(y))
    for fit_rows, fill_rows in folds:
        table, overall = smoothed_means(categories[fit_rows], y[fit_rows], weight)
        out[fill_rows] = [table.get(c, overall) for c in categories[fill_rows]]
    return out


# ---------- 2. The shared preprocessor ----------
def make_preprocessor(numeric, categorical):
    """Unfitted transformer: median fill with a missing flag, scaling, one-hot with unknowns ignored."""
    numbers = Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    names = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numbers, numeric), ("cat", names, categorical)])


# ---------- 3. Hand examples against the library ----------
def check_by_hand():
    city = np.array(["A", "A", "A", "B", "B", "C"])
    y = np.array([1, 1, 0, 0, 0, 1])
    table, _ = smoothed_means(city, y, weight=2)
    library = TargetEncoder(smooth=2.0, target_type="binary").fit(city.reshape(-1, 1), y)
    print("target encoding, ours:   ", {k: round(float(v), 3) for k, v in table.items()})
    print("target encoding, sklearn:", dict(zip(library.categories_[0].tolist(), library.encodings_[0].round(3).tolist())))
    leave_one_out = [(np.delete(np.arange(6), i), np.array([i])) for i in range(6)]
    print("leave one out, per row:  ", encode_in_folds(city, y, 2, leave_one_out).round(3))
    print("one-hot for A, C, Z:\n", one_hot(city, ["A", "C", "Z"]))
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    mean, sd = fit_scaler(values)
    print("scaled with one outlier: ", ((values - mean) / sd).round(3))


# ---------- 4. Bank Marketing ----------
def load_bank(path):
    df = pd.read_csv(path, sep=";")
    y = (df["y"] == "yes").to_numpy(dtype=int)
    df = df.drop(columns=["y", "duration"])                # duration is only known after the call
    df["pdays"] = df["pdays"].replace(999, np.nan).astype(float)   # 999 stands for "number of days not known"
    df["profile"] = df["job"] + "|" + df["education"] + "|" + df["marital"] + "|" + df["day_of_week"]
    codes = np.random.default_rng(0).integers(0, len(df) // 3, size=len(df))
    df["noise_code"] = "c" + pd.Series(codes).astype(str)  # random codes, about three rows each
    return df, y


def log_loss_rows(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def with_extra(extra):
    """The shared preparation plus one more branch. The model is the same every time."""
    prep = make_preprocessor(NUMERIC, CATEGORICAL)
    prep.transformers.append(extra)
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])


def bank_lab(path):
    df, y = load_bank(path)
    train, test = time_split(len(df), 0.2)
    X_train, X_test, y_train, y_test = df.iloc[train], df.iloc[test], y[train], y[test]
    print(f"\nshare of yes: training {y_train.mean():.3f}, later test rows {y_test.mean():.3f}")
    losses = {"base rate": log_loss_rows(y_test, np.full(len(y_test), y_train.mean()))}

    # A. Alphabetical codes, read by the model as amounts
    coded = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("code", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                          ("scale", StandardScaler())]), CATEGORICAL)])
    models = {
        "codes": Pipeline([("prep", coded), ("model", LogisticRegression(max_iter=2000))]),
        "one-hot": Pipeline([("prep", make_preprocessor(NUMERIC, CATEGORICAL)),
                             ("model", LogisticRegression(max_iter=2000))]),
        "target in folds": with_extra(("rare", Pipeline([
            # scikit-learn 1.11 removes random_state here; from 1.9 on, pass a shuffled splitter as cv
            ("code", TargetEncoder(smooth=2.0, target_type="binary", cv=5, random_state=0)),
            ("scale", StandardScaler())]), RARE)),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        losses[name] = log_loss_rows(y_test, model.predict_proba(X_test)[:, 1])

    # B. Two mistakes: a table that holds each training row's own label, then one that also saw the test labels
    for name, source in [("own label in table", train), ("test labels in table", np.arange(len(df)))]:
        encoded = df.copy()
        for column in RARE:
            table, overall = smoothed_means(df[column].to_numpy()[source], y[source], weight=2)
            encoded[column] = df[column].map(table).fillna(overall).astype(float)
        model = with_extra(("rare", StandardScaler(), RARE))
        model.fit(encoded.iloc[train], y_train)
        losses[name] = log_loss_rows(y_test, model.predict_proba(encoded.iloc[test])[:, 1])

    blocks = np.arange(len(test)) // 200                   # neighbouring calls stay together
    print(f"{'method':22s} log loss   minus one-hot, 95% range")
    for name, loss in losses.items():
        mean, low, high = paired_range(losses["one-hot"], loss, groups=blocks)
        print(f"{name:22s} {loss.mean():.4f}   {mean:+.4f} ({low:+.4f} to {high:+.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", help="path to bank-additional-full.csv from UCI")
    args = parser.parse_args()
    check_by_hand()
    if args.bank:
        bank_lab(args.bank)
