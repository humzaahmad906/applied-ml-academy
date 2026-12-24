"""Lesson 4.14. Bookings of three invented restaurants, as raw records and not as a table.

TINY holds the nine bookings of the lesson. make_bookings() makes about 24,000 more.
The large world has faults on purpose, as real exports do. Lesson 4.15 finds them, so do not
read on below section 1 before you have done that lesson.

The counts were checked with seed 4 on 24 December 2026. Everything here is made up.
"""
import numpy as np
import pandas as pd

FIRST, LAST = "2024-09-01", "2026-02-28"       # first and last evening
GUESTS, BOOKINGS = 5_000, 24_000


# ---------- 1. Nine bookings to work out by hand ----------
def _tiny():
    bookings = pd.DataFrame([
        (1, "Ada", "2026-03-02 12:00", "2026-03-06 19:00", 2),
        (2, "Ben", "2026-03-01 12:00", "2026-03-06 19:00", 4),
        (3, "Chloe", "2026-03-03 12:00", "2026-03-06 19:00", 2),
        (4, "Ada", "2026-03-09 12:00", "2026-03-13 19:00", 2),
        (5, "Ben", "2026-03-08 12:00", "2026-03-13 19:00", 4),
        (6, "Dan", "2026-03-13 16:00", "2026-03-13 20:00", 3),
        (7, "Ben", "2026-03-10 12:00", "2026-03-20 19:00", 4),
        (8, "Ada", "2026-03-12 12:00", "2026-03-20 19:00", 2),
        (9, "Chloe", "2026-03-15 12:00", "2026-03-20 19:00", 2),
    ], columns=["booking_id", "guest", "made_at", "booked_for", "party"])
    events = pd.DataFrame([
        (1, "2026-03-06 19:05", "arrived"),
        (2, "2026-03-06 19:30", "no_show"),
        (3, "2026-03-05 12:00", "cancelled"),
        (4, "2026-03-13 17:30", "cancelled"),
        (5, "2026-03-13 19:10", "arrived"),
        (6, "2026-03-13 20:00", "arrived"),
        (7, "2026-03-20 19:30", "no_show"),
        (8, "2026-03-20 19:00", "arrived"),
        (9, "2026-03-20 11:30", "cancelled"),
    ], columns=["booking_id", "at", "kind"])
    for column in ("made_at", "booked_for"):
        bookings[column] = pd.to_datetime(bookings[column])
    events["at"] = pd.to_datetime(events["at"])
    return {"bookings": bookings, "events": events}


TINY = _tiny()


# ---------- 2. The large world ----------
def make_bookings(seed=4):
    """Dict of four tables: bookings, events, bills, calendar."""
    rng = np.random.default_rng(seed)
    minutes = lambda values: pd.to_timedelta(np.asarray(values).astype(int), unit="min")

    # Who books what, and for when. A few guests come often, most come rarely.
    days = pd.date_range(FIRST, LAST)
    busy = np.array([0.7, 0.7, 0.8, 1.0, 1.5, 1.6, 1.1])[days.weekday]
    activity = rng.gamma(0.8, size=GUESTS)
    trait = rng.normal(0, 0.9, size=GUESTS)                # some people forget more than others
    n = BOOKINGS
    guest = rng.choice(GUESTS, size=n, p=activity / activity.sum())
    day = pd.DatetimeIndex(rng.choice(days, size=n, p=busy / busy.sum()))
    b = pd.DataFrame({
        "guest": guest,
        "restaurant": rng.choice(["Harbour", "Market", "Hill"], size=n, p=[0.38, 0.34, 0.28]),
        "booked_for": day + minutes(rng.choice(np.arange(17 * 60 + 30, 21 * 60 + 1, 30), size=n)),
        "party": rng.choice(np.arange(1, 9), size=n, p=[.04, .45, .14, .20, .07, .05, .02, .03]),
        "source": rng.choice(["web", "phone", "hotel"], size=n, p=[0.55, 0.30, 0.15]),
    })
    ahead = np.where(rng.random(n) < 0.06, 0, np.minimum(rng.geometric(1 / 6, size=n), 60))
    clock = np.where(ahead == 0, rng.integers(8 * 60, 17 * 60, size=n), rng.integers(9 * 60, 22 * 60, size=n))
    b["made_at"] = day - pd.to_timedelta(ahead, unit="D") + minutes(clock)
    b = b.assign(day=day, ahead=ahead).drop_duplicates(["guest", "day"])
    b = b.sort_values(["made_at", "guest"], ignore_index=True)
    b.insert(0, "booking_id", np.arange(1, len(b) + 1))
    n = len(b)

    concert_days = rng.choice(days, size=45, replace=False)
    calendar = pd.DataFrame({"day": days, "concert": np.isin(days, concert_days).astype(int)})

    # How likely is an empty table?
    at_ten = b["day"] + pd.Timedelta(hours=10)
    alive = (b["made_at"] < at_ten).to_numpy()
    early = alive & (b["ahead"] > 0) & (rng.random(n) < 0.06 + 0.012 * np.minimum(b["ahead"], 20))
    hotel, large = b["source"] == "hotel", b["party"] >= 5
    log_odds = (-2.75 + trait[b["guest"]] + 0.035 * (b["ahead"] - 6) + 0.2 * (b["source"] == "web")
                - 0.2 * (b["source"] == "phone") - 0.15 * hotel + 0.15 * (b["day"].dt.weekday == 5))
    chance, concert, phoned = _special(b, 1 / (1 + np.exp(-log_odds)), hotel & large, concert_days, alive & ~early)
    empty = ~early & (rng.random(n) < chance)
    noon = alive & ~early & ~empty & (rng.random(n) < 0.03)     # cancelled between 10:00 and 15:00
    silent = empty & (rng.random(n) < 0.45)                     # did not call and did not come
    late = empty & ~silent
    b["phoned"] = phoned.astype(int)

    # What was written down, and when.
    share = rng.random(n)
    between = lambda start, end: (start + (end - start) * share).dt.floor("min")
    three = b["day"] + pd.Timedelta(hours=15, minutes=1)
    at = b["booked_for"] + minutes(rng.integers(-10, 26, size=n))
    at = at.mask(silent, b["booked_for"] + pd.Timedelta(minutes=30))
    at = at.mask(late, between(three.where(three > b["made_at"], b["made_at"]), b["booked_for"]))
    at = at.mask(noon, between(at_ten + pd.Timedelta(minutes=1), at_ten + pd.Timedelta(hours=5)))
    at = at.mask(early, between(b["made_at"], at_ten))
    kind = np.select([silent, late | noon | early], ["no_show", "cancelled"], "arrived")
    came = kind == "arrived"
    paid = came & (rng.random(n) < 0.97)
    bills = pd.DataFrame({"booking_id": b["booking_id"], "paid_at": at + minutes(rng.integers(60, 121, size=n)),
                          "amount": (b["party"] * rng.gamma(12, 3, size=n)).round(2)})[paid]
    forgot = came & _forgetful(b) & (rng.random(n) < 0.60)
    kind = np.where(forgot, "no_show", kind)
    at = at.mask(forgot, b["day"] + pd.Timedelta(hours=23, minutes=30))

    events = pd.DataFrame({"booking_id": b["booking_id"], "at": at, "kind": kind})
    columns = ["booking_id", "guest", "restaurant", "made_at", "booked_for", "party", "source", "phoned"]
    return {"bookings": b[columns], "events": events, "bills": bills.reset_index(drop=True), "calendar": calendar}


# ---------------------------------------------------------------------------
# STOP. Do not read on before lesson 4.15. The answers are below.
# ---------------------------------------------------------------------------













FAULTS = """
1. Wrong label. From 1 August 2025, on Sundays at Market, the staff forget to press "arrived". For 60% of
   the guests who came, the system writes no_show at closing time. 97% of all guests who came have a bill.
2. A pair of columns. Hotel bookings for 5 or more people stay empty in about 30% of the cases.
3. A missing column. On 45 concert evenings, about 28% of the tables at Harbour stay empty.
4. A treatment. In November and December 2025 the desk phoned parties of 6 or more, which halves their
   empty tables. The column is `phoned`.
"""


def _special(b, chance, hotel_and_large, concert_days, alive):
    """Faults 2, 3 and 4: change the chance of an empty table."""
    concert = b["day"].isin(concert_days) & (b["restaurant"] == "Harbour")
    chance = chance.mask(concert, 0.28).mask(hotel_and_large, 0.30)
    phoned = alive & (b["party"] >= 6) & b["day"].between("2025-11-01", "2025-12-31")
    return chance.where(~phoned, chance / 2).to_numpy(), concert, phoned.to_numpy()


def _forgetful(b):
    """Fault 1: the evenings on which nobody presses "arrived"."""
    return ((b["restaurant"] == "Market") & (b["day"].dt.weekday == 6) & (b["day"] >= "2025-08-01")).to_numpy()
