"""Lesson 4.14. From raw bookings to a training table, once in pandas and once in SQL.

python code/bookings_lab.py check   # the nine bookings of the lesson against its tables
python code/bookings_lab.py         # the same check, then about 24,000 invented bookings
python code/bookings_lab.py 2       # the same funnel and shares, with the moment two days earlier

All three commands were run on 24 December 2026 with Python 3.13 and pandas 3.0.
"""
import sqlite3
import sys

import pandas as pd

from bookings_data import TINY, make_bookings

TOO_LATE = pd.Timedelta(hours=15)              # after 15:00 nobody else takes the table
KINDS = ("no_show", "did_not_come", "empty")

QUERY = """
WITH facts AS (
  SELECT b.*, e.at, e.kind,
         date(b.booked_for) || ' 10:00' AS moment,
         CASE WHEN e.kind = 'no_show' THEN 1
              WHEN e.kind = 'cancelled' AND e.at > date(b.booked_for) || ' 15:00' THEN 1
              ELSE 0 END AS empty
  FROM bookings b JOIN events e ON e.booking_id = b.booking_id
)
SELECT f.booking_id, COUNT(p.booking_id) AS past, COALESCE(SUM(p.empty), 0) AS past_empty, f.empty
FROM facts f
LEFT JOIN facts p ON p.guest = f.guest AND p.booked_for < f.moment
WHERE f.made_at < f.moment AND NOT (f.kind = 'cancelled' AND f.at < f.moment)
GROUP BY f.booking_id
"""


# ---------- 1. The moment, the rows, the label ----------
def moment(bookings, hour=10, days_before=0):
    """When the desk decides about each booking."""
    evening = bookings["booked_for"].dt.normalize()
    return evening - pd.Timedelta(days=days_before) + pd.Timedelta(hours=hour)


def funnel(tables, hour=10, days_before=0, without_phoned=False):
    """One reason per record, indexed by booking_id. The records that become rows say "row"."""
    b = tables["bookings"].merge(tables["events"], on="booking_id", how="left", validate="one_to_one")
    when = moment(b, hour, days_before)
    reason = pd.Series("row", index=b["booking_id"])
    if without_phoned:
        reason[(b["phoned"] == 1).to_numpy()] = "phoned by the desk"
    reason[((b["kind"] == "cancelled") & (b["at"] < when)).to_numpy()] = "cancelled before the moment"
    reason[(b["made_at"] >= when).to_numpy()] = "made after the moment"
    return reason


def label(tables, kind="empty"):
    """0 or 1 for every record, indexed by booking_id."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    b = tables["bookings"].merge(tables["events"], on="booking_id", how="left", validate="one_to_one")
    no_show, cancelled = b["kind"] == "no_show", b["kind"] == "cancelled"
    if kind == "no_show":
        yes = no_show
    elif kind == "did_not_come":
        yes = no_show | cancelled
    else:
        yes = no_show | (cancelled & (b["at"] > b["booked_for"].dt.normalize() + TOO_LATE))
    return pd.Series(yes.astype(int).to_numpy(), index=b["booking_id"], name=kind)


# ---------- 2. The past of a guest, as it was known ----------
def past(tables, rows):
    """past and past_empty for each row. `rows` needs booking_id, guest and moment."""
    records = tables["bookings"][["booking_id", "guest", "booked_for"]].copy()
    records["was_empty"] = records["booking_id"].map(label(tables, "empty"))
    pairs = rows[["booking_id", "guest", "moment"]].merge(
        records.drop(columns="booking_id"), on="guest")            # each row with all records of its guest
    pairs = pairs[pairs["booked_for"] < pairs["moment"]]           # keep evenings that are over
    counts = pairs.groupby("booking_id")["was_empty"].agg(past="size", past_empty="sum")
    return counts.reindex(rows["booking_id"], fill_value=0).astype(int)


# ---------- 3. The table ----------
def training_table(tables, kind="empty", hour=10, days_before=0, without_phoned=False):
    reason = funnel(tables, hour, days_before, without_phoned)
    b = tables["bookings"]
    rows = b[b["booking_id"].map(reason) == "row"].copy()
    rows["moment"] = moment(rows, hour, days_before)
    rows["days_ahead"] = (rows["booked_for"].dt.normalize() - rows["made_at"].dt.normalize()).dt.days
    rows = rows.merge(past(tables, rows), left_on="booking_id", right_index=True, validate="one_to_one")
    rows[kind] = rows["booking_id"].map(label(tables, kind))
    return rows.sort_values(["booked_for", "booking_id"], ignore_index=True)


def training_table_sql(tables):
    """The same rows, past and label from one query. SQLite keeps times as text."""
    connection = sqlite3.connect(":memory:")
    for name in ("bookings", "events"):
        table = tables[name].copy()
        for column in table.select_dtypes("datetime"):
            table[column] = table[column].dt.strftime("%Y-%m-%d %H:%M")
        table.to_sql(name, connection, index=False)
    result = pd.read_sql_query(QUERY, connection)
    connection.close()
    return result


# ---------- 4. Two tests ----------
def differences(tables):
    """Bookings on which pandas and SQL do not agree. Should be empty."""
    columns = ["booking_id", "past", "past_empty", "empty"]
    ours = training_table(tables)[columns]
    both = ours.merge(training_table_sql(tables), how="outer", indicator=True)   # joined on all four columns
    return both[both["_merge"] != "both"].sort_values("booking_id")


def same_without_future(tables, day):
    """Delete every record from after 10:00 on `day`. The rows of that evening must not change."""
    now = pd.Timestamp(day).normalize() + pd.Timedelta(hours=10)
    cut = dict(tables)
    cut["bookings"] = tables["bookings"][tables["bookings"]["made_at"] < now]
    cut["events"] = tables["events"][tables["events"]["at"] < now]
    evenings = []
    for version in (tables, cut):
        rows = training_table(version).drop(columns="empty")       # the label itself is the future
        evenings.append(rows[rows["moment"] == now].reset_index(drop=True))
    return evenings[0].equals(evenings[1])


def check():
    table = training_table(TINY).set_index("booking_id").sort_index()
    by_hand = pd.DataFrame({
        "days_ahead": [4, 5, 4, 5, 10, 8, 5], "past": [0, 0, 1, 1, 2, 2, 1],
        "past_empty": [0, 0, 0, 1, 1, 1, 0], "empty": [0, 1, 1, 0, 1, 0, 0],
    }, index=[1, 2, 4, 5, 7, 8, 9])
    assert (table[by_hand.columns] == by_hand).all(axis=None) and len(table) == 7
    assert funnel(TINY).value_counts().to_dict() == {
        "row": 7, "made after the moment": 1, "cancelled before the moment": 1}
    assert [training_table(TINY, kind)[kind].sum() for kind in KINDS] == [2, 4, 3]
    earlier = training_table(TINY, days_before=2)
    assert len(earlier) == 8 and earlier["empty"].sum() == 3                     # exercise 2
    assert differences(TINY).empty
    assert all(same_without_future(TINY, day) for day in ("2026-03-06", "2026-03-13", "2026-03-20"))
    more = {"bookings": pd.concat([TINY["bookings"], pd.DataFrame([{
                "booking_id": 10, "guest": "Dan", "made_at": pd.Timestamp("2026-03-20 12:00"),
                "booked_for": pd.Timestamp("2026-03-27 19:00"), "party": 3}])]),
            "events": pd.concat([TINY["events"], pd.DataFrame([{
                "booking_id": 10, "at": pd.Timestamp("2026-03-27 14:50"), "kind": "cancelled"}])])}
    ten = training_table(more).set_index("booking_id").loc[10]                   # exercise 1
    assert (ten["past"], ten["past_empty"], ten["empty"]) == (1, 0, 0)
    assert 40 * 0.2 * 45 - 200 == 160 and 55 * 0.2 * 45 - 200 == 295
    print("The nine bookings give the tables of the lesson, in pandas and in SQL.")


# ---------- 5. The large world ----------
def main(days_before=0):
    check()
    tables = make_bookings()
    for name, table in tables.items():
        print(f"{name:9s} {len(table):6d} records, columns: {', '.join(table.columns)}")

    reason = funnel(tables, days_before=days_before, without_phoned=True)
    print(f"\nFunnel, at 10:00, {days_before} days before the evening\n{len(reason):6d} records")
    for name, count in reason.value_counts().items():
        print(f"{count:6d} {name}")

    labels = pd.DataFrame({kind: label(tables, kind) for kind in KINDS})[funnel(tables, days_before=days_before) == "row"]
    print("\nShare of yes, by label (phoned rows included)")
    print(labels.mean().map("{:.1%}".format).to_string())
    for kind in ("no_show", "did_not_come"):
        print(f"{(labels[kind] != labels['empty']).sum():6d} rows change their label between {kind} and empty")

    if days_before:
        return                             # the SQL query is written for the day itself
    wrong = differences(tables)
    print(f"\npandas and SQL differ on {wrong['booking_id'].nunique()} bookings")
    if len(wrong):
        print(wrong.head(10).to_string(index=False))
    days = ("2025-03-14", "2025-07-05", "2026-02-14")
    print("the past stays the same without the future:", all(same_without_future(tables, day) for day in days))


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
