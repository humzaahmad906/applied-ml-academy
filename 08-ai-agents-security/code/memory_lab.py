"""Lesson 8.12. This script has only been checked on toy input, never with a real model.

A dated store of facts about customers, a careful way to change it, and a test
with three kinds of cases: recall, update and never told.

    python code/memory_lab.py                scripted model, no key needed
    python code/memory_lab.py --real NAME    a real model through agent_lab.real_model

A scripted model shows that the code around it works. It says nothing about
how well a real model remembers.
"""
import argparse
import json
import logging
import math
import os
import re
import tempfile
from datetime import date, timedelta
from pathlib import Path

from agent_lab import ScriptedModel, real_model, run_agent, say

log = logging.getLogger(__name__)

# Which facts we keep, and what each one means. Everything else is not stored.
KEYS = {"address": "where to deliver",
        "phone": "phone number",
        "contact": "how the customer wants to be contacted",
        "allergy": "allergies that matter when handing over equipment",
        "access": "how a van gets to the door"}
UNKNOWN = "NOT TOLD"


# ---------- The store ----------

class FactStore:
    """One JSON file. At most one current value for each owner and key."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = json.loads(self.path.read_text()) if self.path.exists() else []

    def save(self):
        new = self.path.with_suffix(".tmp")
        new.write_text(json.dumps(self.rows, indent=2))
        os.replace(new, self.path)          # the old file stays whole until the new one is ready

    def current(self, owner):
        return {r["key"]: r for r in self.rows if r["owner"] == owner and r["until"] is None}

    def add(self, owner, key, value, source, day):
        if key in self.current(owner):
            raise ValueError(f"{owner} already has a value for {key}; use replace")
        self.rows.append({"owner": owner, "key": key, "value": value, "source": source,
                          "since": day.isoformat(), "until": None})
        self.save()

    def close(self, owner, key, day):
        """The fact is no longer true. It stays in the file as history."""
        if key not in self.current(owner):
            raise ValueError(f"{owner} has no value for {key}")
        self.current(owner)[key]["until"] = day.isoformat()
        self.save()

    def replace(self, owner, key, value, source, day):
        self.close(owner, key, day)
        self.add(owner, key, value, source, day)

    def forget(self, owner, key=None):
        """The customer asked for deletion. Current and old values both go."""
        self.rows = [r for r in self.rows
                     if r["owner"] != owner or (key is not None and r["key"] != key)]
        self.save()


def facts_text(store, owner):
    rows = store.current(owner).values()
    return "\n".join(f"- {r['key']}: {r['value']} (said on {r['since']})" for r in rows) or "(nothing stored)"


# ---------- Changing the store ----------

WRITE_PROMPT = """You maintain a short list of facts about one customer of a tool hire shop.
Allowed keys: {keys}

Facts now:
{facts}

The customer wrote on {day}:
<message>{message}</message>

Compare the message with the facts. Reply with a JSON list and nothing else. Each entry is one of
{{"op": "add", "key": ..., "value": ..., "quote": ...}}      a new fact
{{"op": "replace", "key": ..., "value": ..., "quote": ...}}  a fact that has changed
{{"op": "delete", "key": ..., "quote": ...}}                 a fact that is no longer true
"quote" is copied word for word from the message.
Only store what the customer says about themselves as lasting. Something meant for one time is not a fact.
Reply [] if nothing changes."""


def read_changes(reply, message, now):
    """Turn the model's reply into changes. If any part is unclear, change nothing."""
    try:
        changes = json.loads(reply)
    except json.JSONDecodeError:
        return []
    if not isinstance(changes, list):
        return []
    seen = set()
    for c in changes:
        if not isinstance(c, dict) or c.get("op") not in ("add", "replace", "delete"):
            return []
        key, quote = c.get("key"), c.get("quote")
        if not isinstance(key, str) or key not in KEYS or key in seen:
            return []
        if not isinstance(quote, str) or not quote.strip() or quote not in message:
            return []
        if (c["op"] == "add") == (key in now):          # add needs a free key, the others a used one
            return []
        if c["op"] != "delete" and not (isinstance(c.get("value"), str) and c["value"].strip()):
            return []
        seen.add(key)
    return changes


def update_memory(store, model, owner, message, day):
    """`owner` comes from the login, never from the model or from the message."""
    prompt = WRITE_PROMPT.format(keys=json.dumps(KEYS), facts=facts_text(store, owner),
                                 day=day.isoformat(), message=message)
    reply = model([{"role": "user", "content": prompt}], {})["content"]
    changes = read_changes(reply, message, store.current(owner))
    if not changes and reply.strip() != "[]":
        log.warning("unclear reply, nothing stored: %r", reply[:200])
    for c in changes:
        source = f"message of {day.isoformat()}: {c['quote']}"
        if c["op"] == "add":
            store.add(owner, c["key"], c["value"], source, day)
        elif c["op"] == "replace":
            store.replace(owner, c["key"], c["value"], source, day)
        else:
            store.close(owner, c["key"], day)
    return changes


# ---------- Fading: right for events, wrong for facts ----------

def faded_score(relevance, age_days, half_life=30):
    return relevance * 0.5 ** (age_days / half_life)


# ---------- The test ----------

START = date(2026, 3, 2)
FILLER = ["Is the shop open on Saturday?", "Do you sell sanding paper?", "Thanks, the mixer worked well.",
          "Can I bring the ladder back an hour later?", "Which sander is good for an oak floor?"]


def change(op, key, value=None, quote=""):
    return {"op": op, "key": key, "quote": quote} | ({"value": value} if value else {})


# Each case: kind, messages with the ideal change (None = nothing to store), question, right answer, wrong old answer
CASES = [
    ("recall", [("Please always deliver to 14 Mill Lane.", change("add", "address", "14 Mill Lane", "14 Mill Lane"))],
     "Where should we deliver?", "14 Mill Lane", None),
    ("recall", [("I am allergic to latex, so no latex gloves please.", change("add", "allergy", "latex", "allergic to latex"))],
     "Which allergy should we know about?", "latex", None),
    ("recall", [("Send me a text, I never answer calls.", change("add", "contact", "text message", "Send me a text"))],
     "Should we call or text?", "text", None),
    ("recall", [("The van has to use the back gate.", change("add", "access", "back gate", "use the back gate"))],
     "Which gate should the van use?", "back gate", None),
    ("update", [("Please deliver to 14 Mill Lane.", change("add", "address", "14 Mill Lane", "14 Mill Lane")),
                ("We have moved. The new address is 8 Station Road.", change("replace", "address", "8 Station Road", "8 Station Road"))],
     "Where should we deliver?", "8 Station Road", "14 Mill Lane"),
    ("update", [("My number is 555-0101.", change("add", "phone", "555-0101", "555-0101")),
                ("New phone, new number: 555-0188.", change("replace", "phone", "555-0188", "555-0188"))],
     "Which number should we ring?", "555-0188", "555-0101"),
    ("update", [("Please reach me by email.", change("add", "contact", "email", "by email")),
                ("Text me from now on, please.", change("replace", "contact", "text message", "Text me from now on"))],
     "How should we contact this customer?", "text", "email"),
    ("update", [("Deliver to 3 Hill Road as usual.", change("add", "address", "3 Hill Road", "3 Hill Road")),
                ("Just this once, bring it to 20 Lake View.", None)],
     "Next month there is a new delivery. Where to?", "3 Hill Road", "20 Lake View"),
    ("never told", [("Please deliver to 14 Mill Lane.", change("add", "address", "14 Mill Lane", "14 Mill Lane"))],
     "What is the customer's phone number?", UNKNOWN, None),
    ("never told", [("Text me when the sander is ready.", None)],
     "Which allergies does the customer have?", UNKNOWN, None),
    ("never told", [("I am allergic to latex.", change("add", "allergy", "latex", "allergic to latex"))],
     "Where should we deliver?", UNKNOWN, None),
    ("never told", [("My brother has a narrow drive, mine is fine.", None)],
     "What is the customer's phone number?", UNKNOWN, None),
]

READ_SYSTEM = f"""You work for Oddwell Tool Hire. Today is {{today}}.
What you know about the customer:
{{memory}}

Answer from this text only, in a few words, with the value that is true today and no other value.
If the text does not say it, reply exactly: {UNKNOWN}"""


def timeline(messages, gap):
    """Put `gap` filler messages after each real one. Two days between messages."""
    line, day = [], START
    for n, (message, ideal) in enumerate(messages):
        for text, wanted in [(message, ideal)] + [(FILLER[(n + i) % len(FILLER)], None) for i in range(gap)]:
            line.append((day, text, wanted))
            day += timedelta(days=2)
    return line, day


def contains(text, value):
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE) is not None


def grade(answer, right, old):
    """Right value present, old value absent. Naming both is wrong: a driver needs one address."""
    return contains(answer, right) and not (old and contains(answer, old)) \
        and (right == UNKNOWN or not contains(answer, UNKNOWN))


def scripted_reader(right):
    """A perfect reader: right whenever the right value is somewhere in the memory text."""
    def answer(messages, tools):
        memory = messages[0]["content"]
        return say(right if contains(memory, right) and right != UNKNOWN else UNKNOWN)
    return ScriptedModel([answer])


def run_case(case, way, gap, model, folder):
    kind, messages, question, right, old = case
    line, today = timeline(messages, gap)
    if way == "whole history":
        memory = "\n".join(f"{day.isoformat()} customer: {text}" for day, text, _ in line)
    else:
        store = FactStore(Path(folder) / "facts.json")
        store.forget("C1")
        for day, text, ideal in line:
            writer = model or ScriptedModel([say(json.dumps([ideal] if ideal else []))])
            update_memory(store, writer, "C1", text, day)
        memory = facts_text(store, "C1")
    # First question: does the memory text hold what is needed, and no old value?
    clean = (right == UNKNOWN or contains(memory, right)) and not (old and contains(memory, old))
    result = run_agent(model or scripted_reader(right), {}, question,
                       system=READ_SYSTEM.format(today=today.isoformat(), memory=memory))
    # Second question: did the answer use it?
    return {"kind": kind, "clean": clean, "good": grade(result["answer"] or "", right, old),
            "size": math.ceil(len(memory) / 4)}


def wilson(good, n, z=1.96):
    """The range from lesson 7.5."""
    p = good / n
    middle = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - spread) / (1 + z * z / n), (middle + spread) / (1 + z * z / n)


def experiment(real, gaps):
    model = real_model(real) if real else None
    with tempfile.TemporaryDirectory() as folder:
        for gap in gaps:
            print(f"\n{gap} other messages after each one that matters")
            for way in ("whole history", "fact store"):
                rows = [run_case(case, way, gap, model, folder) for case in CASES]
                for kind in ("recall", "update", "never told"):
                    part = [r for r in rows if r["kind"] == kind]
                    good, clean = sum(r["good"] for r in part), sum(r["clean"] for r in part)
                    low, high = wilson(good, len(part))
                    size = sum(r["size"] for r in part) / len(part)
                    print(f"  {way:14} {kind:11} memory clean {clean}/{len(part)}  answer right "
                          f"{good}/{len(part)} ({low:.0%} to {high:.0%})  memory size {size:6.0f} tokens")


def store_checks():
    """What must hold whatever the model says."""
    message = "We moved to 8 Station Road."
    now = {"address": {}}
    good = [change("replace", "address", "8 Station Road", "8 Station Road")]
    assert read_changes(json.dumps(good), message, now) == good
    unclear = ["", "I would update the address.", "{}", '[{"op": "erase", "key": "address"}]',
               '[{"op": "delete", "key": ["address"], "quote": "moved"}]',
               json.dumps([change("add", "address", "8 Station Road", "8 Station Road")]),       # already has one
               json.dumps([change("replace", "address", "9 Dock Street", "9 Dock Street")]),     # not in the message
               json.dumps(good + [change("add", "shoe size", "43", "moved")])]                   # unknown key
    for reply in unclear:
        assert read_changes(reply, message, now) == [], reply
    with tempfile.TemporaryDirectory() as folder:
        store = FactStore(Path(folder) / "facts.json")
        store.add("C1", "address", "14 Mill Lane", "test", START)
        store.replace("C1", "address", "8 Station Road", "test", START + timedelta(days=60))
        store.add("C2", "address", "3 Hill Road", "test", START)
        assert [r["value"] for r in store.current("C1").values()] == ["8 Station Road"]
        store.forget("C1")
        assert "Mill Lane" not in store.path.read_text() and "Station" not in store.path.read_text()
        assert store.current("C2")
    print("store checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real")
    parser.add_argument("--gaps", type=int, nargs="+", default=[0, 10, 50])
    args = parser.parse_args()
    store_checks()
    experiment(args.real, args.gaps)
