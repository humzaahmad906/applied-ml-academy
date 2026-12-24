"""The invented subscription shop of lesson 4.40. Do not read the code before your report is done.

from world import make_world
tables = make_world(seed=4)      # a dict of data frames, always the same for the same seed

Today is Monday 30 November 2026. KNOWN says when each column gets its value.
Tried on 24 December 2026, only to check that every step of the project works.
"""
import numpy as np
import pandas as pd

import truth

KNOWN = {
    "customers": {
        "customer_id": "always",
        "export": "the number of the export job that wrote the row",
        "snapshot_date": "30 days before the yearly renewal; the decision is made on this day",
        "plan": "on the snapshot date",
        "months": "on the snapshot date (months as a customer)",
        "logins_30d": "on the snapshot date; empty if the app was never installed",
        "tickets_30d": "on the snapshot date",
        "auto_renew": "on the snapshot date",
        "margin_before": "on the snapshot date (dollars, last 90 days)",
        "last_refund": "when a refund is paid",
        "left": "30 days after the snapshot date",
    },
    "support_daily": {"date": "always", "contacts": "at the end of that day"},
    "test_a, test_b, campaign": {
        "customer_id": "always",
        "plan, months, logins_30d, tickets_30d, auto_renew, margin_before": "before the offer",
        "offer": "on the day of the offer (1 = got it)",
        "stayed": "90 days after the offer",
        "margin_after": "90 days after the offer (dollars in those 90 days, before the cost of the offer)",
    },
}


def people(rng, n, first_id):
    logins = rng.poisson(rng.gamma(2.0, 5.0, n)).astype(float)
    logins[rng.random(n) < 0.08] = np.nan
    return pd.DataFrame({
        "customer_id": np.arange(first_id, first_id + n),
        "plan": rng.choice(["basic", "plus", "family"], n, p=[0.50, 0.35, 0.15]),
        "months": 12 * rng.integers(1, 6, n),
        "logins_30d": logins,
        "tickets_30d": rng.poisson(0.6, n),
        "auto_renew": rng.integers(0, 2, n),
        "margin_before": rng.gamma(4.0, 15.0, n).round(2),
    })


def make_customers(rng, n=24_000):
    table = people(rng, n, 100_000)
    table.insert(1, "export", 1)
    days = np.sort(rng.integers(0, 365, n))
    table.insert(2, "snapshot_date", pd.Timestamp("2025-11-01") + pd.to_timedelta(days, unit="D"))
    left = (rng.random(n) > truth.stay_chance(table)).astype(int)
    refund = np.where(rng.random(n) < np.where(left == 1, 0.90, 0.03), rng.gamma(3.0, 6.0, n), 0.0)
    table["last_refund"] = refund.round(2)
    table["left"] = left
    twin = table.copy()
    twin["export"] = 2
    twin["logins_30d"] = twin["logins_30d"] + rng.binomial(1, 0.3, n)
    return pd.concat([table, twin]).sample(frac=1, random_state=int(rng.integers(1_000_000))).reset_index(drop=True)


def make_support(rng, days=728):
    dates = pd.date_range("2024-12-02", periods=days, freq="D")
    wave = np.zeros(days)
    for t in range(1, days):
        wave[t] = 0.7 * wave[t - 1] + rng.normal(0, 0.03)
    level = 200 * np.exp(truth.DAILY_GROWTH * np.arange(days) + wave)
    contacts = rng.poisson(level * np.array(truth.WEEKDAY)[dates.dayofweek])
    return pd.DataFrame({"date": dates, "contacts": contacts})


def add_outcome(rng, table, offer, mood=0.0):
    chance = truth.stay_chance(table, mood) + offer * truth.offer_effect(table, mood)
    stayed = (rng.random(len(table)) < chance).astype(int)
    noise = rng.normal(1.0, 0.2, len(table)).clip(0, 2)
    return table.assign(offer=offer, stayed=stayed, margin_after=(stayed * table["margin_before"] * noise).round(2))


def make_test(rng, n, first_id):
    table = people(rng, n, first_id)
    return add_outcome(rng, table, rng.integers(0, 2, n))


def make_campaign(rng, n, first_id):
    table = people(rng, n, first_id)
    mood = rng.normal(size=n)
    score = -0.5 + truth.MOOD_ON_OFFER * mood + 0.6 * table["tickets_30d"].to_numpy()
    offer = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    return add_outcome(rng, table, offer, mood)


def make_world(seed=4) -> dict:
    rngs = [np.random.default_rng([seed, part]) for part in range(5)]
    test_a = make_test(rngs[2], 12_000, 200_000)
    lost = (test_a["offer"] == 1) & (test_a["stayed"] == 0) & (rngs[2].random(len(test_a)) < truth.LOST_LEAVERS)
    return {
        "customers": make_customers(rngs[0]),
        "support_daily": make_support(rngs[1]),
        "test_a": test_a[~lost].reset_index(drop=True),
        "test_b": make_test(rngs[3], 20_000, 300_000),
        "campaign": make_campaign(rngs[4], 8_000, 400_000),
    }
