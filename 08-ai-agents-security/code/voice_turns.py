"""Lab for lesson 8.30 (voice agents). The toy parts were checked. `--real` HAS NOT BEEN RUN YET.

python code/voice_turns.py              all toy parts: delay, end of turn, interruption, confirmation, noise
python code/voice_turns.py --real NAME  a real model answers spoken-style requests, given as text (costs money
                                   on a paid service, see agent_lab.py for the settings)

Nothing here records or plays sound. A "call" is a list of words with times, and every time is an example.
"""
import argparse
import random
import re

import numpy as np

from agent_lab import real_model, run_agent
from shop import make_shop, shop_tools

# ---------- 1. The delay budget, in milliseconds. Example values, not measurements ----------
STAGES = {"network in": 60, "wait for the end": 500, "last words to text": 100, "first token": 300,
          "first sentence": 200, "first sound": 150, "network out": 120}
THINK = ("last words to text", "first token", "first sentence")


def in_a_row(stages):
    return sum(stages.values())


def early_start(stages):
    """Text and reply are prepared while we still wait. The slower of the two decides."""
    think = sum(stages[name] for name in THINK)
    rest = sum(ms for name, ms in stages.items() if name not in THINK and name != "wait for the end")
    return rest + max(stages["wait for the end"], think)


def chance_of_a_slow_one(share, turns):
    return 1 - (1 - share) ** turns


# ---------- 2. Has the caller finished? ----------
# One turn is a list of (words, silence after them in ms). None marks the real end.
TURNS = [
    [("I need the mixer until", 700), ("Friday", None)],
    [("yes", None)],
    [("my booking is B", 600), ("one", None)],
    [("is the ladder free", None)],
    [("I want it for three days", 900), ("no, four", None)],
    [("can you deliver it to", 400), ("Mill Lane", None)],
]
OPEN_ENDS = {"a", "an", "the", "to", "for", "until", "and", "or", "but", "with", "is", "my", "um", "uh", "b"}


def fixed_wait(ms):
    return lambda text: ms


def smart_wait(short=300, long=1500):
    """Wait longer if the last word cannot end a sentence. A toy for a trained end-of-turn model."""
    return lambda text: long if text.lower().split()[-1].strip(",.") in OPEN_ENDS else short


def try_waits(turns, wait):
    """(how often we cut in, average wait after the real end in ms)"""
    cuts, waits = 0, []
    for turn in turns:
        said = ""
        for piece, silence in turn:
            said = f"{said} {piece}".strip()
            if silence is None:
                waits.append(wait(said))
            elif silence >= wait(said):
                cuts += 1
    return cuts, sum(waits) / len(waits)


# ---------- 3. The caller interrupts ----------
NODS = {"yes", "yeah", "ok", "okay", "right", "mhm", "uh-huh", "sure"}


def on_speech(text, asked_a_question=False):
    """What to do when the caller speaks while we speak."""
    said = re.findall(r"[a-z'-]+", text.lower())
    if not said:
        return "go on"                                     # a cough, a door
    if all(w in NODS for w in said) and not asked_a_question:
        return "go on"
    return "stop"


def heard(reply, played_ms, words_per_second=3):
    """The part of a reply that reached the caller. Real systems use the times of the speech model."""
    return " ".join(reply.split()[:int(played_ms / 1000 * words_per_second)])


# ---------- 4. One pending action, tied to exact values ----------
class PendingBooking:
    """The caller must say yes to these values, after hearing all of them. Any change needs a new yes."""

    def __init__(self, shop, customer, **values):
        self.shop, self.customer, self.values = shop, customer, values
        self.version, self.read_version, self.result = 1, None, None

    def change(self, **values):
        if self.result:
            raise ValueError(f"already booked as {self.result}")
        self.values.update(values)
        self.version += 1

    def total(self):
        v = self.values
        fee = self.shop["delivery_fee"] if v["delivery"] else 0
        return v["days"] * self.shop["prices"][v["item"]] + fee

    def question(self):
        v = self.values
        way = "delivered" if v["delivery"] else "you collect it"
        return f"That is the {v['item']}, {v['days']} days, {way}, {self.total()} in total. Shall I book it?"

    def played_to_the_end(self, version):
        """Call this when the question was heard in full, with the version it was made from."""
        self.read_version = version

    def answer(self, text):
        if self.result:
            return self.result                             # a second yes books nothing new
        if text.lower().strip(" .!,") not in {"yes", "yes please", "book it", "yes book it"}:
            return "not booked: no clear yes"
        if self.read_version != self.version:
            return "not booked: read the new values first"
        self.result = shop_tools(self.shop)["create_booking"]["run"](customer=self.customer, **self.values)
        return self.result


# ---------- 5. Noise at a chosen level ----------
def add_noise(speech, noise, snr_db):
    """Scale the noise so that the speech is snr_db decibels stronger, then mix."""
    def rms(x):
        return float(np.sqrt(np.mean(np.square(x))))
    if rms(noise) == 0:
        raise ValueError("the noise is silent")
    return speech + noise * rms(speech) / (rms(noise) * 10 ** (snr_db / 20))


# ---------- the toy parts ----------
def toy():
    print("== delay in ms, example values")
    print("one after the other:", in_a_row(STAGES))
    print("whole reply first:  ", in_a_row({**STAGES, "first sentence": 600, "first sound": 800}))
    print("shorter wait:       ", in_a_row({**STAGES, "wait for the end": 200}))
    print("early start:        ", early_start(STAGES))
    print("chance of a slow answer in 20 turns, if 5% are slow:", round(chance_of_a_slow_one(0.05, 20), 2))

    print("== end of turn: (cut in, average wait)")
    for ms in (300, 500, 800, 1000):
        print(f"fixed {ms}:", try_waits(TURNS, fixed_wait(ms)))
    print("smart:    ", try_waits(TURNS, smart_wait()))

    print("== interruption")
    reply = ("The mixer is thirty a day. Four days with delivery come to 135. "
             "You must cancel a day before, or you pay one day.")
    for text, asked in (("mhm", False), ("yes", True), ("no wait", False), ("", False)):
        print(repr(text), "after a question" if asked else "", "->", on_speech(text, asked))
    print("heard after 5 seconds:", heard(reply, 5000))

    print("== confirmation")
    shop = make_shop()
    pending = PendingBooking(shop, "C1", item="cement mixer", days=3, delivery=True)
    print(pending.question())
    pending.played_to_the_end(pending.version)
    pending.change(days=4)                                 # "no, four"
    print("yes, but to the old question ->", pending.answer("yes"))
    print(pending.question())
    pending.played_to_the_end(pending.version)
    for text in ("yes but is it heavy", "yes", "yes"):
        print(repr(text), "->", pending.answer(text))
    print("bookings:", len(shop["bookings"]), "mixers left:", shop["stock"]["cement mixer"])

    print("== noise")
    rng = np.random.default_rng(0)
    speech = 0.1 * np.sin(np.arange(16000) / 10)
    for db in (20, 10, 0):
        noise = add_noise(speech, rng.normal(size=16000), db) - speech
        print(db, "dB: speech over noise =", round(float(np.std(speech) / np.std(noise)), 2))


# ---------- a real model, on text that looks like speech ----------
SYSTEM = """You answer the phone for Oddwell Tool Hire. The caller is customer C1 and is logged in.
Your words are spoken aloud: use one or two short sentences, no lists and no symbols.
The caller's words come from a speech recogniser and may contain mistakes. If a value is unclear, ask.
If the caller corrects themselves, the last value counts."""
REQUESTS = [                                               # (what the recogniser wrote, booking we expect)
    ("um book me the ladder for for three days i'll pick it up", ("ladder", 3, False)),
    ("i want the floor sander for two days no sorry four days and please deliver it", ("floor sander", 4, True)),
    ("book the the cement mixer for uh one day we collect it no wait can you deliver it", ("cement mixer", 1, True)),
    ("i'd like to book the ladder for", None),
    ("how much is the floor sander for two days", None),
]


def try_model(name, runs):
    model = real_model(name)
    for text, expected in REQUESTS:
        right = 0
        for _ in range(runs):
            shop = make_shop()
            before = set(shop["bookings"])
            tools = {n: t for n, t in shop_tools(shop).items() if n in ("get_price", "check_stock", "create_booking")}
            result = run_agent(model, tools, text, system=SYSTEM)
            new = [(b["customer"], b["item"], b["days"], b["delivery"])
                   for key, b in shop["bookings"].items() if key not in before]
            right += result["status"] == "done" and new == ([("C1", *expected)] if expected else [])
            print("   ", result["status"], new, "|", result["answer"])
        print(f"{right} of {runs} right: {text!r}")


def checks():
    assert in_a_row(STAGES) == 1430 and early_start(STAGES) == 930
    assert try_waits(TURNS, fixed_wait(500)) == (3, 500) and try_waits(TURNS, smart_wait()) == (1, 300)
    assert heard("a b c d", 0) == "" and heard("a b", 9000) == "a b"
    random.seed(0)
    booked = 0
    for _ in range(200):                                   # no order of events books an unheard value
        shop = make_shop()
        p = PendingBooking(shop, "C1", item="ladder", days=1, delivery=False)
        last = None
        for _ in range(8):
            event = random.choice(["play", "change", "yes", "noise"])
            if event == "play":
                p.played_to_the_end(p.version)
                last = dict(p.values)
            elif event == "change" and not p.result:
                p.change(days=p.values["days"] + 1)
            else:
                p.answer("yes" if event == "yes" else "yes the radio is on")
        if p.result:
            assert shop["bookings"][p.result]["days"] == last["days"]
            booked += 1
        assert len(shop["bookings"]) == (3 if p.result else 2)
    assert booked > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", metavar="NAME", help="model name for real_model")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.real:
        try_model(args.real, args.runs)
    else:
        checks()
        toy()
