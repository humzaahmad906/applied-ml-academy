"""Not run yet at full size, tested on small inputs only. Plays 14 days, repairs them, crashes everywhere, compares.

python check.py               # days, repair, backfill, nightly rebuild
python check.py crash         # stop at every pause and run again
python check.py --seed 21     # a seed you have not used
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import feeds
import pipeline

OUT = Path(__file__).resolve().parent / "out"
AGREED = {"price_pence": "unit_price_pence"}                 # the sender confirmed the new column name


class Crash(BaseException):
    """Not an Exception, so no 'except Exception' in the pipeline can catch it. It stands in for a killed process."""


def fresh(home):
    shutil.rmtree(home, ignore_errors=True)
    return home


def report_of(pipe):
    return {(r["day"], r["city"]): (r["orders"], r["revenue_pence"]) for r in pipe.published.read()}


def verdict(text, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {text}")


def play(args):
    start, batches, held_id = feeds.make_batches(args.orders, args.seed)
    home, inbox = fresh(OUT / "daily"), fresh(OUT / "inbox")
    feeds.deliver(batches, inbox)

    pipe = pipeline.Pipeline(inbox, home, start)
    pipe.run(feeds.DAYS)
    for day, state in json.loads((home / "state.json").read_text(encoding="utf-8")).items():
        print(day, state)
    waiting = (feeds.MISSING, feeds.RENAMED, feeds.IN_POUNDS)
    before = report_of(pipe)
    verdict("the report holds the good batches only", before == feeds.expected(start, batches, held_id, skip=waiting))
    pipe.run(feeds.DAYS)
    verdict("running every day again changes nothing", report_of(pipe) == before)

    feeds.repair(batches, inbox)
    pipe.backfill(feeds.DAYS[2:5])
    after = report_of(pipe)
    changed = {day for day, city in before.keys() | after.keys() if before.get((day, city)) != after.get((day, city))}
    late = batches[feeds.MISSING]
    moved = {c["customer_id"]: c["changed_on"] for c in late["customer_changes"]}
    explained = {o["ordered_on"] for o in late["orders"]}
    explained |= {o["ordered_on"] for b in batches.values() for o in b["orders"]
                  if o["customer_id"] in moved and o["ordered_on"] >= moved[o["customer_id"]]}
    print("changed by the backfill:", *sorted(changed))
    print("explained by late data: ", *sorted(explained))
    verdict("the backfill changed only days that late data explains", changed <= explained)

    pipe.aliases = AGREED
    pipe.backfill([feeds.RENAMED, feeds.IN_POUNDS])
    verdict("after all repairs the report is right to the penny",
            report_of(pipe) == feeds.expected(start, batches, held_id))

    rebuilt = pipeline.Pipeline(inbox, fresh(OUT / "rebuild"), start, AGREED)
    begin = time.perf_counter()
    rebuilt.run(feeds.DAYS)
    whole = time.perf_counter() - begin
    begin = time.perf_counter()
    pipe.backfill(feeds.DAYS[-1:])
    last = time.perf_counter() - begin
    verdict("a rebuild from the first day gives the same tables", rebuilt.contents() == pipe.contents())
    print(f"seconds for a full rebuild {whole:.2f}, for the last day only {last:.2f}")


def crash(args):
    start, batches, _ = feeds.make_batches(args.orders, args.seed)
    inbox = fresh(OUT / "inbox")
    feeds.deliver(batches, inbox)
    feeds.repair(batches, inbox)
    calls, stop_at = 0, None

    def bomb():
        nonlocal calls
        calls += 1
        if calls == stop_at:
            raise Crash

    pipeline.pause = bomb
    clean = pipeline.Pipeline(inbox, fresh(OUT / "clean"), start, AGREED)
    clean.run(feeds.DAYS)
    truth, total, wrong = clean.contents(), calls, []
    for point in range(1, total + 1, args.every):
        home, calls, stop_at = fresh(OUT / "crashed"), 0, point
        pipe = pipeline.Pipeline(inbox, home, start, AGREED)
        try:
            pipe.run(feeds.DAYS)
        except Crash:
            pass
        pipe.db.close()
        stop_at = None
        again = pipeline.Pipeline(inbox, home, start, AGREED)   # a new process knows only what is on disk
        again.run(feeds.DAYS)
        if again.contents() != truth:
            wrong.append(point)
        again.db.close()
    print(f"{total} places to stop, every {args.every} tried, wrong after the rerun: {wrong}")
    verdict("stopped anywhere and run again, the tables are the same", not wrong)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", choices=["play", "crash"], default="play")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--orders", type=int, default=20000)
    parser.add_argument("--every", type=int, default=1)
    args = parser.parse_args()
    {"play": play, "crash": crash}[args.what](args)


if __name__ == "__main__":
    main()
