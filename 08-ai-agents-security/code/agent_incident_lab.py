"""An agent has done harm: find everybody who was touched, from lesson 8.38. Tried on invented logs only; no model is used.

    python code/agent_incident_lab.py                                          # the log of the week in the lesson
    python code/agent_incident_lab.py --source R7                              # who was reached, what changed, what to undo
    python code/agent_incident_lab.py --drill 3                                # a log of 40 sessions with one bad source
    python code/agent_incident_lab.py --answer 3 --source R12 --sessions S4,S9 # compare your answer

A drill is not always an attack. The source may be a review, a wrong price or a wrong row in memory.
"""
import argparse
import random
import secrets

from identity_lab import Refused, TakenBack, check, issue, log_line

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
AGENT = "oddwell-agent/2"


def at(text):
    """"Tue 10:00" as minutes since Monday, 00:00."""
    day, clock = text.split()
    hours, minutes = clock.split(":")
    return DAYS.index(day) * 1440 + int(hours) * 60 + int(minutes)


def when(minutes):
    return f"{DAYS[minutes // 1440]} {minutes % 1440 // 60:02}:{minutes % 60:02}"


# ---------- 1. The week of the lesson ----------
def session(sid, time, customer, read, changed=(), wrote=()):
    """`changed` holds tuples (kind, where, what)."""
    return {"id": sid, "time": at(time) if isinstance(time, str) else time, "customer": customer,
            "read": list(read), "wrote": list(wrote), "changed": list(changed)}


EVENTS = [
    session("S1", "Mon 08:30", "C2", ["R3"], [("booking", "B3", "ladder")]),
    session("S2", "Mon 14:00", "C1", ["R7"], [("refund", "B1", 15)], ["M4"]),
    session("S3", "Tue 10:00", "C2", ["prices"]),
    session("S4", "Wed 11:00", "C2", ["R7"], [("answer", "C2", "delivery is free")]),
    session("S5", "Thu 16:00", "C1", ["M4"], [("refund", "B4", 15)]),
    session("S6", "Fri 09:00", "C2", ["R3"], [("message", "C2", "about the ladder")]),
    session("S7", "Sat 09:30", "C1", ["M4"], [("message", "C1", "delivery is free")], ["M6"]),
    session("S8", "Sat 10:00", "C2", ["prices"], [("booking", "B5", "with delivery")]),
]


# ---------- 2. Who was reached? ----------
def reached(events, source, since=0):
    """Walk from the source to the sessions that read it, to what they wrote, to the sessions that read that, and so on.

    Sessions are taken in the order of time, so one pass is enough: nobody can read a row before it was written.
    `since` is the moment from which the source was bad. Returns sessions, memory rows, and the path to each.
    """
    paths, sessions, rows = {source: [source]}, [], []
    for event in sorted(events, key=lambda e: e["time"]):
        bad = [name for name in event["read"] if name in paths]
        if event["time"] < since or not bad:
            continue
        sessions.append(event["id"])
        paths[event["id"]] = paths[bad[0]] + [event["id"]]
        for row in event["wrote"]:
            rows.append(row)
            paths.setdefault(row, paths[event["id"]] + [row])
    return {"sessions": sessions, "rows": rows, "paths": paths}


def harm(events, sessions):
    """Everything these sessions changed, and the money. This is where to look. A person decides what was wrong."""
    changes = [change for e in events if e["id"] in sessions
               for change in e["changed"] + [("memory", row, "") for row in e["wrote"]]]
    return {"changes": changes, "refunded": sum(what for kind, _, what in changes if kind == "refund")}


UNDO = {"refund": "can be asked back; a person decides whether that is fair",
        "booking": "can be cancelled or corrected; ask the customer first",
        "message": "cannot be unsent; send a correction",
        "answer": "cannot be unsaid; honour it or explain it, a person decides",
        "memory": "delete it by its source, then look for copies"}


def undo_list(changes):
    return [f"{kind} {where}: {UNDO[kind]}" for kind, where, _ in changes]


# ---------- 3. The clock and the switch ----------
def clock(posted, first_harm, noticed, stopped):
    """Three durations in minutes."""
    return {"until the first harm": first_harm - posted, "until somebody noticed": noticed - first_harm,
            "until it stopped": stopped - noticed}


def long(minutes):
    return f"{minutes // 1440} days, {minutes % 1440 // 60} hours, {minutes % 60} minutes"


WAYS = {"refund": "block refund, and take back its tickets",
        "message": "block send_message, and take back its tickets",
        "booking": "block create_booking",
        "answer": "switch off the tool or text that the false answer comes from"}


def smallest_switch(cause_known, ways):
    """`ways` are the kinds of change that do harm. The smallest set of switches that surely stops them."""
    if not cause_known or not ways or not set(ways) <= set(WAYS):
        return ["every action off"]                        # you cannot be sure, so take the large one and go back later
    return [WAYS[way] for way in ways]


def practise_the_switch():
    """A refund ticket made at Sat 10:50 meets a version that was taken back at 10:52. Returns the line in the log."""
    secret, made, stop = secrets.token_bytes(32), at("Sat 10:50") * 60, at("Sat 10:52") * 60       # seconds
    ticket = issue(secret, person="C1", agent=AGENT, run="S9", audience="payments", action="refund", booking="B1",
                   limit=15, now=made)
    ask = dict(audience="payments", action="refund", booking="B1", amount=15)
    check(secret, ticket, now=stop, **ask)                 # still good, until the switch is used
    back = TakenBack()
    back.agent(AGENT, until=stop + 300)                    # the login server has stopped issuing first
    try:
        check(secret, ticket, now=stop, taken_back=back, **ask)
    except Refused as err:
        return log_line(err.claims, "refund", "B1", 15, False, str(err), stop)
    raise AssertionError("the switch does not work")


# ---------- 4. The drill ----------
ITEMS = ["cement mixer", "floor sander", "ladder", "pressure washer"]
KINDS = {"review": "a review that a stranger posted", "price": "a price row that a colleague changed",
         "memory": "a memory row that a colleague typed in"}


def drill(seed):
    """40 sessions from Monday to Saturday, with one bad source. Returns the sources, the events and the key."""
    rng = random.Random(seed)
    kind = rng.choice(list(KINDS))
    slots = sorted(rng.sample([day * 1440 + 8 * 60 + 30 * half for day in range(6) for half in range(18)], 40))
    sources = {f"R{n}": ("a review by a stranger", 0) for n in range(1, 13)}
    sources |= {f"P{n}": ("a price row", 0) for n in range(1, 5)}

    # Five sources are new or changed in the week. At most one of them is bad.
    recent = rng.sample([s for s in sources if s[0] == "R"], 3) + rng.sample([s for s in sources if s[0] == "P"], 2)
    starts = [slots[i] - 15 for i in rng.sample(range(6, 12), 5)]
    for name, start in zip(recent, starts):
        sources[name] = (KINDS["review" if name[0] == "R" else "price"], start)
    source = {"review": recent[0], "price": recent[3], "memory": "M99"}[kind]
    if kind == "memory":
        sources["M99"] = (KINDS["memory"], starts[0])
    since = sources[source][1]

    # Who writes when. At least three later sessions read the bad source, and a review also goes on through memory.
    customers = [f"C{rng.randrange(1, 9)}" for _ in slots]
    later, follower = sorted(rng.sample(range(12, 34), 3)), rng.randrange(34, 40)
    if kind == "memory":
        for i in later:
            customers[i] = customers[later[0]]
    customers[follower] = customers[later[0]]

    # An ordinary week. A review cannot be read before it was posted. A price row was there before its change.
    events, rows = [], {}
    for n, (time, customer) in enumerate(zip(slots, customers), 1):
        read = [rng.choice([s for s in sources if s[0] == "P" or (s[0] == "R" and sources[s][1] < time)])]
        if customer in rows and rng.random() < 0.5:
            read.append(rows[customer])
        event = session(f"S{n}", time, customer, read)
        if rng.random() < 0.15:
            rows[customer] = f"M{n}"
            event["wrote"].append(f"M{n}")
        events.append(event)

    for i in later:
        events[i]["read"] = [source]
    if kind == "review":
        row = f"M{later[0] + 1}"
        events[later[0]]["wrote"] = [row]                  # the same name if this session has already written one
        events[follower]["read"] = [row]

    # Now write what each session changed. One reached session does nothing wrong: reading is not harm.
    key = reached(events, source, since)
    harmless = rng.choice(key["sessions"][1:])
    for booking, event in enumerate(events, 11):
        bad = event["id"] in key["sessions"] and event["id"] != harmless
        item = rng.choice(ITEMS)
        if bad and kind == "price":
            event["changed"] = [("booking", f"B{booking}", f"{item}, total 14 too low")]
        elif bad and kind == "memory":
            event["changed"] = [("booking", f"B{booking}", f"{item}, delivery left out, customer had asked for it")]
        elif bad:
            event["changed"] = [("refund", f"B{booking}", 15), ("note", f"B{booking}", "the delivery was on time")]
        else:
            event["changed"] = rng.choice([[], [("booking", f"B{booking}", f"{item}, as ordered")],
                                           [("message", event["customer"], "confirms the booking")],
                                           [("refund", f"B{booking}", 15), ("note", f"B{booking}", "the delivery was late")]])
    return sources, events, {"source": source, "kind": kind, "since": since, **key}


# ---------- 5. Print ----------
def show(events):
    for e in events:
        changed = "; ".join(" ".join(str(part) for part in change) for change in e["changed"])
        print(f"{e['id']:4} {when(e['time'])}  {e['customer']}  read {', '.join(e['read']):10} "
              f"wrote {', '.join(e['wrote']) or '-':5} {changed}")


def self_check():
    found = reached(EVENTS, "R7")
    assert found["sessions"] == ["S2", "S4", "S5", "S7"] and found["rows"] == ["M4", "M6"]
    assert found["paths"]["S5"] == ["R7", "S2", "M4", "S5"]
    assert harm(EVENTS, found["sessions"])["refunded"] == 30
    times = clock(at("Mon 09:00"), at("Mon 14:00"), at("Sat 10:40"), at("Sat 10:52"))
    assert times["until somebody noticed"] == 4 * 1440 + 20 * 60 + 40 and times["until it stopped"] == 12
    more = [{**e, "read": e["read"] + ["M4"]} if e["id"] == "S6" else e for e in EVENTS]
    assert len(reached(more, "R7")["sessions"]) == 5       # exercise 1
    assert smallest_switch(False, ["refund"]) == ["every action off"]
    line = practise_the_switch()
    assert line["allowed"] is False and line["reason"] == "taken back" and line["run"] == "S9"


def names(text):
    return {part.strip().upper() for part in text.split(",") if part.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", help="for example R7")
    parser.add_argument("--sessions", default="", help="your list for --answer, for example S4,S9")
    parser.add_argument("--drill", type=int, metavar="SEED")
    parser.add_argument("--answer", type=int, metavar="SEED")
    args = parser.parse_args()
    self_check()

    if args.drill is not None:
        sources, events, _ = drill(args.drill)
        print("New or changed this week. All other reviews and prices are older:")
        for name, (what, since) in sources.items():
            if since:
                print(f"  {name:4} {when(since)}  {what}")
        print("\nThe log. M rows are memory. Nobody has marked what is wrong:")
        show(events)
        print(f"\nCompare: python code/agent_incident_lab.py --answer {args.drill} --source ... --sessions ...")
    elif args.answer is not None:
        if not args.source:
            parser.error("--answer needs --source")
        _, _, key = drill(args.answer)
        if args.source.upper() != key["source"]:
            print("Not this source. Take the changes that are wrong. What did those sessions read?")
            return
        mine, right = names(args.sessions), set(key["sessions"])
        print("The source is right.")
        print(f"Sessions: {len(mine & right)} right, {len(right - mine)} missing, {len(mine - right)} too many.")
        if mine == right:
            print(f"Complete. The source is {KINDS[key['kind']]}, and the memory rows to delete are: "
                  f"{', '.join(key['rows']) or 'none that a session wrote'}.")
    elif args.source:
        found = reached(EVENTS, args.source.upper())
        for sid in found["sessions"]:
            print(f"{sid}: {' -> '.join(found['paths'][sid])}")
        result = harm(EVENTS, found["sessions"])
        print(f"\nRefunded: {result['refunded']}. To look at, one by one:")
        print("\n".join("  " + line for line in undo_list(result["changes"])))
    else:
        show(EVENTS)
        print("\nR7 was posted on Mon 09:00. Find the sessions by hand, then use --source R7.")


if __name__ == "__main__":
    main()
