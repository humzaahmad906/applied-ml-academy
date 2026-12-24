"""Not run yet. Turn the raw electricity file into one table: one row per day, one column per client, in kWh.

python code/project_load/prepare.py data/LD2011_2014.txt        # writes clients.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIRST_DAY, LAST_DAY = "2012-01-01", "2014-12-31"
LOCK_DAY = "2014-10-01"                 # from this day on, nothing may influence a choice
CLIENTS, SEED = 20, 20


def to_daily(quarter_hours):
    """Sum 96 readings in kW into one day in kWh. A label marks the end of its quarter of an hour."""
    start = quarter_hours.index - pd.Timedelta(minutes=15)       # 00:00 closes the day before
    groups = quarter_hours.groupby(start.normalize())
    sizes = groups.size()
    if not (sizes == 96).all():
        raise SystemExit(f"these days do not have 96 readings:\n{sizes[sizes != 96].head()}")
    return groups.sum() / 4


def choose_clients(daily):
    """20 random clients that used energy on every day before the lock. The locked days are not looked at."""
    before = daily[daily.index < LOCK_DAY]
    active = before.columns[(before > 0).all()]
    if len(active) < CLIENTS:
        raise SystemExit(f"only {len(active)} clients have a full history")
    print(f"{len(active)} of {daily.shape[1]} clients have a full history, {CLIENTS} are drawn with seed {SEED}")
    return sorted(np.random.default_rng(SEED).choice(active, CLIENTS, replace=False))


def main(path):
    with open(path, newline="", encoding="utf-8") as f:           # smaller numbers save memory: the file is large
        names = next(csv.reader(f, delimiter=";"))[1:]
    raw = pd.read_csv(path, sep=";", decimal=",", index_col=0, dtype={name: "float32" for name in names})
    raw.index = pd.to_datetime(raw.index)
    if raw.isna().any().any():
        raise SystemExit("the file has missing values: look at them before you go on")
    daily = to_daily(raw.astype("float64")).loc[FIRST_DAY:LAST_DAY]
    expected = pd.date_range(FIRST_DAY, LAST_DAY)
    if not daily.index.equals(expected):
        raise SystemExit("days are missing")
    daily[choose_clients(daily)].rename_axis("date").to_csv(HERE / "clients.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
