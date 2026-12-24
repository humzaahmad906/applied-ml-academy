"""Lab for lesson 9.16. The simulation was tried on a laptop. It never spoke to a real cloud queue.

A small message queue with visible time, and workers that crash on purpose.

    python code/queue_lab.py            check the worked examples of the lesson
    python code/queue_lab.py --lab      200 orders, five settings, naive and idempotent worker

No clock and no network: the caller passes the time in seconds as `now`. So every
run is exact and takes no waiting. Time must never go backwards between two calls.
"""

import argparse
import heapq
import math
import random
import sqlite3
from collections import Counter


class Queue:
    """At-least-once delivery. A received message is hidden, not removed."""

    def __init__(self, visibility: float, max_receives: int):
        self.visibility = visibility
        self.max_receives = max_receives
        self.messages = []      # each: body, hidden_until, receives, receipt
        self.dead = []          # bodies that were received too often
        self.issued = 0

    def send(self, body: str, now: float) -> None:
        self.messages.append({"body": body, "hidden_until": now, "receives": 0, "receipt": None})

    def receive(self, now: float) -> tuple[str, str] | None:
        """Hide the first visible message and return (receipt, body), or None."""
        for message in list(self.messages):
            if message["hidden_until"] > now:
                continue
            if message["receives"] >= self.max_receives:
                self.messages.remove(message)
                self.dead.append(message["body"])
                continue
            self.issued += 1
            message["receives"] += 1
            message["receipt"] = f"r{self.issued}"
            message["hidden_until"] = now + self.visibility
            return message["receipt"], message["body"]
        return None

    def _held(self, receipt, now):
        """The message this receipt still controls: newest receipt, time not over."""
        for message in self.messages:
            if message["receipt"] == receipt and message["hidden_until"] > now:
                return message
        return None

    def delete(self, receipt: str, now: float) -> bool:
        """Remove the message. False means: you no longer hold it."""
        message = self._held(receipt, now)
        if message is None:
            return False
        self.messages.remove(message)
        return True

    def extend(self, receipt: str, now: float, seconds: float | None = None) -> bool:
        """Hide the message for `seconds` from now (default: the full visible time)."""
        message = self._held(receipt, now)
        if message is None:
            return False
        message["hidden_until"] = now + (self.visibility if seconds is None else seconds)
        return True


def drain_seconds(waiting, work, workers, arrivals=0.0):
    """Seconds until the queue is empty. arrivals is new messages per second."""
    spare = workers / work - arrivals
    return waiting / spare if spare > 0 else math.inf


def retry_wait(receives, base=10.0, cap=600.0, rng=random):
    """Growing wait with full jitter: a random time up to base, 2 base, 4 base, ..."""
    return rng.uniform(0, min(cap, base * 2 ** (receives - 1)))


class NaiveLedger:
    """Writes one charge each time it is asked."""

    def __init__(self):
        self.charges = Counter()

    def charge(self, order_id):
        self.charges[order_id] += 1

    def counts(self):
        return dict(self.charges)


class IdempotentLedger:
    """The order id is the primary key, so the database refuses a second charge."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE charges (order_id TEXT PRIMARY KEY)")

    def charge(self, order_id):
        with self.db:
            self.db.execute("INSERT INTO charges VALUES (?) ON CONFLICT DO NOTHING", (order_id,))

    def counts(self):
        return {row[0]: 1 for row in self.db.execute("SELECT order_id FROM charges")}


def simulate(ledger, orders=200, workers=5, work=(20, 40), visibility=60, max_receives=5,
             crash=0.0, heartbeat=None, seed=0):
    """Let workers charge every order, and return what happened.

    crash: the chance that a worker dies after the charge and before the delete.
    heartbeat: seconds between two calls of extend, or None for no heartbeat.
    """
    rng = random.Random(seed)
    queue = Queue(visibility, max_receives)
    for number in range(orders):
        queue.send(f"order-{number}", now=0)

    deliveries = late = 0
    events = [(0.0, worker, "ask", None, None, None) for worker in range(workers)]
    heapq.heapify(events)
    while events:
        now, worker, step, receipt, body, finish = heapq.heappop(events)
        if step == "ask":
            got = queue.receive(now)
            if got is None:
                if queue.messages:      # some are hidden: ask again in a second
                    heapq.heappush(events, (now + 1, worker, "ask", None, None, None))
                continue
            deliveries += 1
            receipt, body = got
            finish = now + rng.uniform(*work)
        elif step == "beat":
            queue.extend(receipt, now)
        else:
            ledger.charge(body)
            if rng.random() >= crash and not queue.delete(receipt, now):
                late += 1
            heapq.heappush(events, (now, worker, "ask", None, None, None))
            continue
        # Still working: the next event is a heartbeat or the end of the work.
        if heartbeat and now + heartbeat < finish:
            heapq.heappush(events, (now + heartbeat, worker, "beat", receipt, body, finish))
        else:
            heapq.heappush(events, (finish, worker, "done", receipt, body, finish))

    counts = ledger.counts()
    return {
        "deliveries": deliveries,
        "charged once": sum(n == 1 for n in counts.values()),
        "charged more": sum(n > 1 for n in counts.values()),
        "never charged": orders - len(counts),
        "late deletes": late,
        "dead": len(queue.dead),
    }


SETTINGS = {
    "calm": {},
    "crashes": {"crash": 0.1},
    "visible time too short": {"visibility": 25},
    "always too short": {"visibility": 15},
    "too short, with heartbeat": {"visibility": 15, "heartbeat": 5},
}


def lab():
    for name, setting in SETTINGS.items():
        for ledger in (NaiveLedger(), IdempotentLedger()):
            print(f"{name:27} {type(ledger).__name__:17} {simulate(ledger, **setting)}")


def check():
    # Work takes 90 s, the message is hidden for 60 s.
    queue = Queue(60, 3)
    assert queue.receive(now=0) is None
    queue.send("order-7", now=0)
    first, body = queue.receive(now=0)
    assert body == "order-7" and queue.receive(now=59) is None
    second, _ = queue.receive(now=60)
    assert not queue.delete(first, now=90)      # the first worker comes too late
    assert queue.delete(second, now=100) and not queue.messages

    # With a heartbeat the message stays hidden, and the first worker can delete it.
    queue = Queue(60, 3)
    queue.send("order-7", now=0)
    first, _ = queue.receive(now=0)
    assert queue.extend(first, now=30)
    assert queue.receive(now=60) is None and queue.delete(first, now=89)

    # Three workers finish the work and nobody can delete: a charged order in the dead list.
    queue = Queue(60, 3)
    queue.send("order-7", now=0)
    receipts = [queue.receive(now=t)[0] for t in (0, 60, 120)]
    assert not queue.delete(receipts[0], 90) and not queue.delete(receipts[1], 150)
    assert queue.receive(now=180) is None and queue.dead == ["order-7"]
    assert not queue.delete(receipts[2], 210)

    assert math.isclose(drain_seconds(1200, 30, 10), 3600)
    assert math.isclose(drain_seconds(1200, 30, 10, 0.2), 9000)
    assert drain_seconds(1200, 30, 10, 0.4) == math.inf

    for deliveries in (1, 5):
        ledger = IdempotentLedger()
        for _ in range(deliveries):
            ledger.charge("order-7")
        assert ledger.counts() == {"order-7": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lab", action="store_true", help="run the simulation")
    args = parser.parse_args()
    check()
    print("all checks passed")
    if args.lab:
        lab()


if __name__ == "__main__":
    main()
