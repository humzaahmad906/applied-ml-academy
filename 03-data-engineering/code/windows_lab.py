"""Lab for lesson 3.38: windows over late events. Run at full size on 23 December 2026; the lesson quotes no results.

tumbling is the function that projects import. The lab chooses a waiting time,
crashes a job between two checkpoints, and counts recent events for a model.
Needs only Python and shop_data.py.

    python code/windows_lab.py
"""
import json
import os
import tempfile
from bisect import bisect_left, insort
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from shop_data import make_events, make_shop

# The example of the lesson: (event minute, value) in order of arrival.
HAND = [(3, 2), (8, 1), (12, 4), (7, 3), (17, 2), (9, 5), (26, 1)]


# ---------- 1. Time ----------
def seconds(stamp):
    """'2026-01-05T09:30:00Z' becomes whole seconds since 1970."""
    return int(datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())


def stamp(sec):
    return datetime.fromtimestamp(sec, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------- 2. Windows ----------
class Tumbling:
    """Sums per window of `size_s` seconds. The watermark is the highest event time minus `wait_s`.

    A closed window is kept `keep_s` longer. A late event then sends a corrected row.
    """

    def __init__(self, size_s, wait_s, keep_s=0):
        self.size, self.wait, self.keep = size_s, wait_s, keep_s
        self.top = None             # highest event time so far
        self.windows = {}           # start -> [total, count, already sent?]
        self.seen = set()           # event ids; this grows for ever, see section 6

    def _row(self, start):
        total, count, _ = self.windows[start]
        return {"start": stamp(start), "end": stamp(start + self.size), "total": total, "count": count}

    def _close(self, watermark):
        """Send each finished window once, and forget those that are past the extra time."""
        rows = []
        for start in sorted(self.windows):
            end = start + self.size
            if end <= watermark and not self.windows[start][2]:
                rows.append(self._row(start))
                self.windows[start][2] = True
            if end + self.keep <= watermark:
                del self.windows[start]
        return rows

    def add(self, event):
        """Take one event. Return (rows to send, late events)."""
        if event["event_id"] in self.seen:
            return [], []
        self.seen.add(event["event_id"])
        t = seconds(event["event_time"])
        start = t - t % self.size
        if self.top is not None and start + self.size + self.keep <= self.top - self.wait:
            return [], [event]
        window = self.windows.setdefault(start, [0, 0, False])
        window[0] += event["value"]
        window[1] += 1
        rows = [self._row(start)] if window[2] else []      # a correction
        self.top = t if self.top is None else max(self.top, t)
        return rows + self._close(self.top - self.wait), []

    def finish(self):
        """End of the input: send every window that is still open."""
        return self._close(float("inf"))

    def state(self):
        return {"top": self.top, "seen": sorted(self.seen),
                "windows": [[start, *w] for start, w in self.windows.items()]}

    def restore(self, state):
        self.top, self.seen = state["top"], set(state["seen"])
        self.windows = {start: w for start, *w in state["windows"]}


def tumbling(events, size_s, wait_s):
    """Events in arrival order -> (windows, late events). Repeated event ids count once."""
    job, windows, late = Tumbling(size_s, wait_s), [], []
    for event in events:
        rows, too_late = job.add(event)
        windows += rows
        late += too_late
    return windows + job.finish(), late


def batch_count(events, size_s, clock="event_time"):
    """The count with all events in hand. With clock='arrival_time' it is the simple, wrong method."""
    totals, seen = Counter(), set()
    for e in events:
        if e["event_id"] not in seen:
            seen.add(e["event_id"])
            t = seconds(e[clock])
            totals[stamp(t - t % size_s)] += e["value"]
    return totals


def split_future(events, allowed_s=120):
    """Set aside events that claim to happen after they arrived."""
    good, bad = [], []
    for e in events:
        (bad if seconds(e["event_time"]) > seconds(e["arrival_time"]) + allowed_s else good).append(e)
    return good, bad


# ---------- 3. Checkpoints ----------
def save_checkpoint(path, job, position):
    """State and input position in one file, swapped in with one rename."""
    temporary = Path(f"{path}.new")
    with temporary.open("w") as f:
        json.dump({"position": position, "state": job.state()}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def run_job(events, path, table, sent, every, size_s, wait_s, stop_before=None):
    """Continue from the checkpoint at `path`. Write rows to a keyed table and to a plain list."""
    job, position = Tumbling(size_s, wait_s), 0
    if Path(path).exists():
        saved = json.loads(Path(path).read_text())
        job.restore(saved["state"])
        position = saved["position"]
    for i in range(position, len(events)):
        if i == stop_before:
            return False                                    # stands in for a killed process
        for row in job.add(events[i])[0]:
            table[row["start"]] = row
            sent.append(row)
        if (i + 1) % every == 0:
            save_checkpoint(path, job, i + 1)
    for row in job.finish():
        table[row["start"]] = row
        sent.append(row)
    return True


def crash_everywhere(events, every, size_s, wait_s):
    """Stop before each event in turn, start again, and compare with a run that never stopped."""
    truth, _ = tumbling(events, size_s, wait_s)
    same_table = same_list = 0
    for stop in range(len(events)):
        with tempfile.TemporaryDirectory() as folder:
            path, table, sent = Path(folder) / "checkpoint.json", {}, []
            run_job(events, path, table, sent, every, size_s, wait_s, stop_before=stop)
            run_job(events, path, table, sent, every, size_s, wait_s)
        same_table += [table[s] for s in sorted(table)] == sorted(truth, key=lambda r: r["start"])
        same_list += sent == truth
    print(f"{len(events)} crash points: keyed table right {same_table}, plain list right {same_list}")


# ---------- 4. Recent counts for a model ----------
class RecentCount:
    """How many events did this key have in the last `span` time units, as far as we know now?"""

    def __init__(self, span):
        self.span, self.times = span, defaultdict(list)

    def add(self, key, t):
        insort(self.times[key], t)                          # events may arrive out of order

    def count(self, key, now):
        """Events with now - span <= time < now. Older ones are dropped, so ask with a rising `now`."""
        times = self.times[key]
        del times[:bisect_left(times, now - self.span)]
        return bisect_left(times, now)


def counts_as_known(events, questions, span):
    """Replay in order of arrival. events: (key, time, arrival). questions: (key, now)."""
    waiting, recent, answers = sorted(events, key=lambda e: e[2]), RecentCount(span), []
    i = 0
    for key, now in sorted(questions, key=lambda q: q[1]):
        while i < len(waiting) and waiting[i][2] <= now:
            recent.add(waiting[i][0], waiting[i][1])
            i += 1
        answers.append((key, now, recent.count(key, now)))
    return answers


def counts_with_hindsight(events, questions, span):
    """The same counts from event times only, as a careless training table has them."""
    return [(key, now, sum(k == key and now - span <= t < now for k, t, _ in events))
            for key, now in sorted(questions, key=lambda q: q[1])]


# ---------- 5. The experiments ----------
def hand_events():
    base = seconds("2026-01-05T09:00:00Z")
    return [{"event_id": i, "event_time": stamp(base + 60 * minute), "value": value}
            for i, (minute, value) in enumerate(HAND, start=1)]


def try_wait(events, size_s, wait_s):
    """Share of scans missed at closing, share of windows wrong, median minutes from end to result."""
    job, late, rows, delays = Tumbling(size_s, wait_s), 0, [], []
    for e in events:
        closed, too_late = job.add(e)
        late += len(too_late)
        rows += closed
        delays += [(seconds(e["arrival_time"]) - seconds(r["end"])) / 60 for r in closed]
    rows += job.finish()
    truth, got = batch_count(events, size_s), {r["start"]: r["total"] for r in rows}
    wrong = sum(got.get(start) != total for start, total in truth.items())
    return late / len(job.seen), wrong / len(truth), median(delays)


def wait_lab(limit=0.02):
    events, bad = split_future(make_events(make_shop()))
    print(f"set aside because of their clock: {len(bad)}")
    early = [e for e in events if e["event_time"] < "2026-07"]
    later = [e for e in events if e["event_time"] >= "2026-07"]
    truth, naive = batch_count(early, 3600), batch_count(early, 3600, "arrival_time")
    wrong = sum(truth[h] != naive[h] for h in truth | naive) / len(truth | naive)
    print(f"January to June, counting by arrival: hours wrong {wrong:.1%}")
    chosen = None
    for minutes in (0, 5, 30, 120):
        missed, wrong, delay = try_wait(early, 3600, minutes * 60)
        print(f"wait {minutes:3} min: scans missed {missed:.2%}, hours wrong {wrong:.1%}, median delay {delay:.0f} min")
        if chosen is None and missed <= limit:
            chosen = minutes
    if chosen is None:
        print("no wait keeps the limit")
        return
    missed, wrong, delay = try_wait(later, 3600, chosen * 60)
    print(f"chosen {chosen} min. From July: scans missed {missed:.2%}, hours wrong {wrong:.1%}, median delay {delay:.0f} min")


def main():
    print("the example of the lesson")
    windows, late = tumbling(hand_events(), 600, 300)
    print(windows, [e["event_id"] for e in late], sep="\n")
    print("\nhow long to wait?")
    wait_lab()
    print("\na crash between two checkpoints")
    crash_everywhere(make_events(make_shop())[:200], every=20, size_s=3600, wait_s=1800)
    print("\nrecent payment attempts, minutes after 10:00")
    attempts = [("card 1", 0, 0), ("card 1", 4, 4), ("card 1", 9, 13), ("card 1", 12, 12)]
    questions = [("card 1", 12), ("card 1", 14)]
    print("as known at the time", counts_as_known(attempts, questions, 10))
    print("with hindsight      ", counts_with_hindsight(attempts, questions, 10))


if __name__ == "__main__":
    main()
