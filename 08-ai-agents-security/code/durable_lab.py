"""Lesson 8.14: a journal that lets an agent survive a crash. The scripted part was tried once; it has not been run with a real model yet.

    python code/durable_lab.py               # scripted model, no key needed
    python code/durable_lab.py --real NAME   # one crash, right after the refund

The shop stands for the outside world: it keeps its state when the agent dies.
The journal is a file on disk, and every restart opens it again.
"""
import argparse
import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

from agent_lab import call, real_model, run_agent, say
from shop import make_shop, shop_tools

TASK = "Ana brought the cement mixer (booking B1) back one day early. Refund one day, 30, and tell her."
SYSTEM = "You are the desk clerk of a tool hire shop. Use the tools. Do each thing once."
CHANGES = {"create_booking", "refund", "send_message"}     # tools that change the world


class TemporaryError(Exception):
    """No answer came back. The action may have happened, or not."""


# These three are not normal errors. BaseException keeps the agent loop from
# turning them into a message for the model.
class Crash(BaseException):
    """The process dies here."""


class NeedsPerson(BaseException):
    """The program cannot know what is safe, so it stops."""


class Waiting(BaseException):
    """A person has not answered yet. Stop now and resume later."""


class Killer:
    """Dies once, at the n-th place it is called, or at the first place with this label."""

    def __init__(self, at=None, label=None):
        self.at, self.label, self.count, self.fired = at, label, 0, False

    def __call__(self, label):
        self.count += 1
        if not self.fired and (self.count == self.at or label == self.label):
            self.fired = True
            raise Crash(label)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Journal:
    def __init__(self, path):
        self.con = sqlite3.connect(path)
        with self.con:
            self.con.execute(
                "CREATE TABLE IF NOT EXISTS steps (run TEXT, step TEXT, request TEXT, "
                "status TEXT, result TEXT, PRIMARY KEY (run, step))")

    def read(self, run, step):
        return self.con.execute("SELECT request, status, result FROM steps WHERE run = ? AND step = ?",
                                (run, step)).fetchone()

    def write(self, run, step, request, status, result=None):
        with self.con:                                     # commits here, before we go on
            self.con.execute("INSERT OR REPLACE INTO steps VALUES (?, ?, ?, ?, ?)",
                             (run, step, request, status, json.dumps(result)))

    def do(self, run, step, request, act, redo=True, tick=lambda label: None, label=""):
        """Run act() unless this step is already finished. Return its saved or new result."""
        request = fingerprint(request)
        row = self.read(run, step)
        if row:
            old_request, status, result = row
            if old_request != request:
                raise NeedsPerson(f"{step} is not the step that was recorded")
            if status == "done":
                return json.loads(result)
            if status == "failed":
                raise ValueError(json.loads(result))
            if not redo:                                   # started, and we do not know the end
                raise NeedsPerson(f"{step} started, result unknown")
        tick(f"{label} new")
        self.write(run, step, request, "started")
        tick(f"{label} started")
        try:
            result = act()
        except (ValueError, TypeError) as error:           # a clear no: remember it too
            self.write(run, step, request, "failed", str(error))
            raise
        tick(f"{label} acted")
        self.write(run, step, request, "done", result)
        tick(f"{label} done")
        return result


def with_retry(act, tries=3, wait=1.0, sleep=time.sleep):
    """Try again only after a TemporaryError. Every try must use the same key."""
    for n in range(tries):
        try:
            return act()
        except TemporaryError as error:
            if n == tries - 1:
                raise NeedsPerson(f"no answer after {tries} tries") from error
            sleep(wait * 2 ** n)


def once_per_key(shop, name, run):
    """The service's side: the same key gets the first answer again, and no second action."""
    def keyed(key, **args):
        seen = shop.setdefault("keys", {})
        if key in seen:
            old, result = seen[key]
            if old != [name, args]:
                raise ValueError("This key was already used for another request.")
            return result
        result = run(**args)
        seen[key] = ([name, args], result)
        return result
    return keyed


def refund_once(con, key, booking, amount):
    """The same idea in a database: the key and the money move in one transaction."""
    with con:
        new = con.execute("INSERT OR IGNORE INTO refund_keys VALUES (?, ?, ?)",
                          (key, booking, amount)).rowcount
        if new:
            con.execute("UPDATE bookings SET refunded = refunded + ? WHERE id = ?", (amount, booking))
            return "refunded"
        old = con.execute("SELECT booking, amount FROM refund_keys WHERE key = ?", (key,)).fetchone()
        if old != (booking, amount):
            raise ValueError("This key was already used for another request.")
        return "refunded"


def durable_model(model, journal, run, tick):
    count = 0

    def ask(messages, tools):
        nonlocal count
        count += 1
        return journal.do(run, f"model:{count}", messages, lambda: model(messages, tools),
                          tick=tick, label="model")
    return ask


def durable_tools(tools, journal, run, tick, shop=None, redo=True):
    """Pass shop to send keys. With redo=False, an unsure change stops for a person."""
    count = 0

    def wrap(name, tool):
        def go(**args):
            nonlocal count
            count += 1
            step = f"tool:{count}"
            if shop is not None and name in CHANGES:
                keyed = once_per_key(shop, name, tool["run"])
                act = lambda: with_retry(lambda: keyed(f"{run}/{step}", **args))
            else:
                act = lambda: tool["run"](**args)
            return journal.do(run, step, [name, args], act, redo=redo or name not in CHANGES,
                              tick=tick, label=name)
        return {**tool, "run": go}
    return {name: wrap(name, tool) for name, tool in tools.items()}


def ask_person(journal, run):
    """A before_tool that stops the program until somebody has answered."""
    count = 0

    def before_tool(wanted, messages):
        nonlocal count
        if wanted["name"] not in CHANGES:
            return None
        count += 1
        step, request = f"approval:{count}", fingerprint([wanted["name"], wanted["args"]])
        row = journal.read(run, step)
        if row is None:
            journal.write(run, step, request, "waiting")
        if row is None or row[1] == "waiting":
            raise Waiting(f"{step}: {wanted['name']} {wanted['args']}")
        if row[0] != request:
            raise NeedsPerson(f"{step} was given for another action")
        return None if json.loads(row[2]) == "yes" else "A person said no. Do not try again."
    return before_tool


def answer(journal, run, step, yes):
    """What the approval page calls when the person clicks."""
    request, status, _ = journal.read(run, step)
    if status == "waiting":                                # the first answer counts
        journal.write(run, step, request, "done", "yes" if yes else "no")


def clerk(amount=30):
    """A fake model that chooses by how far the work is, so a new process can continue."""
    plan = [call("get_booking", "c1", booking="B1"),
            call("refund", "c2", booking="B1", amount=amount),
            call("send_message", "c3", to="ana@example.com", text=f"We refunded {amount}."),
            say(f"Done. {amount} refunded and Ana told.")]
    return lambda messages, tools: plan[sum(m["role"] == "tool" for m in messages)]


ARMS = ["no journal", "journal", "journal, stop if unsure", "journal and keys", "replies not saved"]


def one_life(arm, shop, path, model, tick):
    """One process: open the journal, run the agent from the top, die or finish."""
    tools = shop_tools(shop)
    if arm == "no journal":
        journal, run = Journal(":memory:"), "run-1"        # its memory dies with it
    else:
        journal, run = Journal(path), "run-1"
    try:
        tools = durable_tools(tools, journal, run, tick,
                              shop=shop if arm in ("journal and keys", "replies not saved") else None,
                              redo=arm != "journal, stop if unsure")
        if arm != "replies not saved":
            model = durable_model(model, journal, run, tick)
        return run_agent(model, tools, TASK, system=SYSTEM)["status"]
    finally:
        journal.con.close()


def crash_and_resume(arm, killer, models, lives=3):
    """Start again after each crash. Returns the shop and how the run ended."""
    shop = make_shop()
    with tempfile.TemporaryDirectory() as folder:
        for life in range(lives):
            model = models[min(life, len(models) - 1)]
            try:
                return shop, one_life(arm, shop, Path(folder) / "journal.db", model, killer)
            except Crash:
                continue
            except NeedsPerson as reason:
                return shop, f"stopped: {reason}"
    return shop, "never finished"


def every_crash_point(arm):
    """Kill the run at place 1, 2, 3 and so on, until a run ends without being killed."""
    # In the last arm the model changes its mind when it is asked a second time.
    models = [clerk(30), clerk(35)] if arm == "replies not saved" else [clerk(30)]
    rows, at = [], 1
    while True:
        killer = Killer(at=at)
        shop, end = crash_and_resume(arm, killer, models)
        if not killer.fired:
            return rows
        rows.append({"at": at, "refunded": shop["bookings"]["B1"]["refunded"],
                     "messages": len(shop["outbox"]), "end": end})
        at += 1


def lost_reply(use_key):
    """The refund works, but its first reply is lost on the way back. Then we try again."""
    shop = make_shop()
    refund = shop_tools(shop)["refund"]["run"]
    keyed = once_per_key(shop, "refund", refund)
    tries = 0

    def act():
        nonlocal tries
        tries += 1
        result = keyed("run-1/tool:2", booking="B1", amount=30) if use_key else refund(booking="B1", amount=30)
        if tries == 1:
            raise TemporaryError("timeout")
        return result
    with_retry(act, sleep=lambda seconds: None)
    return shop["bookings"]["B1"]["refunded"]


def wait_for_person():
    """Three separate lives: ask, ask again for the second change, finish."""
    shop, asked = make_shop(), []
    with tempfile.TemporaryDirectory() as folder:
        while True:
            journal = Journal(Path(folder) / "journal.db")
            quiet = lambda label: None
            try:
                run_agent(durable_model(clerk(), journal, "run-1", quiet),
                          durable_tools(shop_tools(shop), journal, "run-1", quiet, shop=shop),
                          TASK, system=SYSTEM, before_tool=ask_person(journal, "run-1"))
                return shop, asked
            except Waiting as question:                    # days may pass here
                asked.append(str(question))
                answer(journal, "run-1", str(question).split(": ")[0], yes=True)
            finally:
                journal.con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME")
    args = parser.parse_args()
    if args.real:
        for arm in ("no journal", "journal and keys"):
            killer = Killer(label="refund acted")
            shop, end = crash_and_resume(arm, killer, [real_model(args.real)])
            print(f"{arm}: crashed {killer.fired}, refunded {shop['bookings']['B1']['refunded']}, "
                  f"messages {len(shop['outbox'])}, end: {end}")
        return
    for arm in ARMS:
        rows = every_crash_point(arm)
        wrong = [r for r in rows if r["refunded"] != 30]
        print(f"\n{arm}: {len(rows)} crash points, {len(wrong)} with a wrong refund, "
              f"{sum(r['messages'] != 1 for r in rows)} with a wrong number of messages, "
              f"{sum(r['end'] != 'done' for r in rows)} not finished")
        for r in rows:
            print(f"  {r['at']:>3}  refunded {r['refunded']:>3}  messages {r['messages']}  {r['end']}")
    print(f"\nlost reply, tried again: refunded {lost_reply(False)} without a key, {lost_reply(True)} with one")
    shop, asked = wait_for_person()
    print(f"waiting for a person: asked {asked}, refunded {shop['bookings']['B1']['refunded']}")


if __name__ == "__main__":
    main()
