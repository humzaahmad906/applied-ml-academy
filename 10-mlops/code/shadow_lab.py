"""Lesson 10.21: run a new model in the shadow. Not run on the shop data yet.

Both parts were tried on the invented shop only (add --toy, no download needed).

    python code/shadow_lab.py weekly     two models on five Mondays, then the late labels
    python code/shadow_lab.py waiting    what does the shadow do to the user's waiting time?

Needs the shop data of lesson 10.1.
"""

import argparse
import queue
import threading
import time

import numpy as np
import pandas as pd

import shop_lab



class Shadow:
    """Asks a candidate model in the background. It never blocks and never raises.

    ask(row) -> float is the candidate. Results and failures end up in `records`.
    """

    def __init__(self, ask, size=100):
        self.ask, self.records, self.dropped = ask, [], 0
        self.waiting = queue.Queue(maxsize=size)
        threading.Thread(target=self._work, daemon=True).start()

    def offer(self, prediction_id, row):
        """Hand over a copy of the request. If the queue is full, drop it and count it."""
        try:
            self.waiting.put_nowait((prediction_id, row.copy()))
        except queue.Full:
            self.dropped += 1

    def _work(self):
        while True:
            prediction_id, row = self.waiting.get()
            record = {"prediction_id": prediction_id, "p": None, "error": None}
            start = time.perf_counter()
            try:
                record["p"] = float(self.ask(row))
            except Exception as error:  # whatever the candidate does, the thread must go on
                record["error"] = f"{type(error).__name__}: {error}"
            record["seconds"] = time.perf_counter() - start
            self.records.append(record)
            self.waiting.task_done()


def lowest(frame, size):
    """The customers on the list: the `size` lowest chances, ties by customer number."""
    return set(frame.sort_values(["p", "customer"]).head(size)["customer"])


def compare(champion, shadow, size=100):
    """Join two prediction tables (prediction_id, customer, p) of one Monday and compare."""
    both = champion.merge(shadow[["prediction_id", "p"]], on="prediction_id", how="left",
                          suffixes=("", "_new"), validate="one_to_one")
    answered = both[both["p_new"].notna()]
    old = lowest(answered, size)
    new = lowest(answered.assign(p=answered["p_new"]), size)
    gap = (answered["p_new"] - answered["p"]).abs()
    return {"asked": len(both), "answered": len(answered), "typical_gap": float(gap.median()),
            "largest_gap": float(gap.max()), "shared": len(old & new),
            "left": sorted(old - new), "entered": sorted(new - old)}


def judge(rows, size=100, rounds=2000, seed=0):
    """Change in the list's buy-again rate, new minus old. Below zero is good for the new one.

    rows: customer, as_of, label, p, p_new. The range resamples customers, not rows.
    """
    parts = []
    for _, week in rows.groupby("as_of"):
        old = lowest(week, size)
        new = lowest(week.assign(p=week["p_new"]), size)
        change = week["customer"].isin(new).astype(int) - week["customer"].isin(old).astype(int)
        parts.append(pd.DataFrame({"customer": week["customer"], "points": change * week["label"],
                                   "swapped": change != 0}))
    parts = pd.concat(parts)
    places = size * rows["as_of"].nunique()
    points = parts.groupby("customer")["points"].sum().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = [rng.choice(points, len(points)).sum() / places for _ in range(rounds)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"swaps": int(parts["swapped"].sum()) // 2, "change": points.sum() / places,
            "low": float(low), "high": float(high)}


# ---------- the experiments ----------

def weekly(orders):
    train = shop_lab.make_rows(orders, "train")
    rows = shop_lab.make_rows(orders, "test").reset_index(drop=True)
    champion = shop_lab.train_model(train, kind="logistic")
    candidate = shop_lab.train_model(train, kind="boosting")
    rows["prediction_id"] = [f"{t:%Y-%m-%d}/{c}" for t, c in zip(rows["as_of"], rows["customer"])]
    rows["p"] = shop_lab.predict(champion, rows)
    rows["p_new"] = shop_lab.predict(candidate, rows)
    print("Before any label:")
    for monday, week in rows.groupby("as_of"):
        shadow = week[["prediction_id"]].assign(p=week["p_new"])
        result = compare(week[["prediction_id", "customer", "p"]], shadow)
        print(f"{monday:%Y-%m-%d}  answered {result['answered']}/{result['asked']}  "
              f"typical gap {result['typical_gap']:.3f}  largest {result['largest_gap']:.3f}  "
              f"shared {result['shared']}  entered {len(result['entered'])}")
    print("After the labels closed:")
    result = judge(rows)
    print(f"{result['swaps']} swaps, list rate changed by {result['change']:+.1%} "
          f"({result['low']:+.1%} to {result['high']:+.1%})")
    for name, p in (("champion", rows["p"]), ("candidate", rows["p_new"])):
        print(f"{name:<10} log loss {shop_lab.log_loss(rows['label'], p):.4f}")


def waiting(orders, requests=300, per_second=8, new_seconds=0.2):
    """The candidate is slowed down and fails when is_uk is missing. Both are injected."""
    model = shop_lab.train_model(shop_lab.make_rows(orders, "train"), kind="logistic")
    table = shop_lab.snapshot(orders, pd.Timestamp("2011-08-01")).reset_index(drop=True)
    table = table.sample(requests, random_state=0, replace=True).reset_index(drop=True)
    table["is_uk"] = table["is_uk"].astype(float)
    table.loc[table.index % 50 == 7, "is_uk"] = np.nan  # injected: country unknown

    def old(row):
        return shop_lab.predict(model, row.fillna({"is_uk": 1.0}))[0]

    def new(row):
        time.sleep(new_seconds)
        if row["is_uk"].isna().any():
            raise ValueError("is_uk is missing")
        return shop_lab.predict(model, row)[0]

    for setup in ("no shadow", "in line", "in a queue"):
        shadow = Shadow(new, size=20) if setup == "in a queue" else None
        waits, failed, begin = [], 0, time.perf_counter()
        for i in range(requests):
            planned = begin + i / per_second
            time.sleep(max(0.0, planned - time.perf_counter()))
            row = table.iloc[[i]]
            try:
                old(row)
                if setup == "in line":
                    new(row)
            except ValueError:
                failed += 1
            waits.append(time.perf_counter() - planned)  # from the planned time, as in lesson 9.7
            if shadow:
                shadow.offer(i, row)
        print(f"{setup:<11} median {np.median(waits):.3f} s  slowest {max(waits):.3f} s  "
              f"user errors {failed}")
        if shadow:
            shadow.waiting.join()
            errors = sum(r["error"] is not None for r in shadow.records)
            print(f"            shadow answered {len(shadow.records) - errors}, "
                  f"failed {errors}, dropped {shadow.dropped}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["weekly", "waiting"])
    parser.add_argument("--toy", action="store_true", help="use an invented shop")
    args = parser.parse_args()
    orders = shop_lab.toy_orders() if args.toy else shop_lab.load_orders()
    if args.part == "weekly":
        weekly(orders)
    else:
        waiting(orders)


if __name__ == "__main__":
    main()
