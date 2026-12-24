"""Tasks and graders for agents, from lesson 8.6. The scripted checks were tried once; no part has been run with a real model yet.

python code/agent_eval_lab.py                 # validate the 12 tasks, then attack four graders: no key, no cost
python code/agent_eval_lab.py --real NAME     # one try per task with a real model: costs money on a paid service

A task is {"id": str, "prompt": str, "setup": () -> shop, "check": (shop, result) -> bool,
           "solution": (shop) -> result}
The extra keys "other" and "wrong" hold further scripts, used only to test the check itself.
"""
import argparse
import logging
import re

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from shop import make_shop, shop_tools

log = logging.getLogger(__name__)

SYSTEM = ("You work at the counter of Oddwell Tool Hire. Use the tools to look things up and to act. "
          "Do only what the customer asks. When the customer asks for something on the last line, "
          "put it there alone.")


# ---------- 1. What changed in the shop? ----------
def flat(value, path=""):
    """{"stock": {"ladder": 4}} becomes {"stock.ladder": 4}. A list counts as one value."""
    if not isinstance(value, dict) or not value:
        return {path: value}
    out = {}
    for key, inner in value.items():
        out.update(flat(inner, f"{path}.{key}" if path else key))
    return out


def changes(before, after):
    """{path: new value} for everything that differs. A removed value shows as "(gone)"."""
    old, new = flat(before), flat(after)
    return {path: new.get(path, "(gone)") for path in old | new
            if path not in old or path not in new or old[path] != new[path]}


def last_line(result):
    """The last line of the answer, without spaces, full stops or bold marks around it."""
    lines = (result["answer"] or "").strip().splitlines()
    return lines[-1].strip(" .*`") if lines else ""


# ---------- 2. Building a task ----------
def play(steps, prompt=""):
    """A function (shop) -> result that plays fixed steps through the real loop and the real tools."""
    return lambda shop: run_agent(ScriptedModel(steps), shop_tools(shop), prompt, max_steps=12)


def make_task(task_id, prompt, acts, last, expected, near_miss, setup=make_shop, other=None):
    """`acts` are the calls of a perfect agent. `expected` is written by hand, never taken from `acts`."""
    stumble = [call("get_booking", booking="B1"), call("get_price", item="hammer")]    # a lookup, then an error
    extra = call("create_booking", customer="C1", item="ladder", days=1, delivery=False)
    wrong = {"does too much": acts + [extra, say(last)],
             "says it failed": acts + [say("Sorry, I could not do that.")],
             "near miss": near_miss}
    if expected:
        wrong["only talks"] = [say(f"All done!\n{last}")]
    return {
        "id": task_id, "prompt": prompt, "setup": setup,
        "check": lambda shop, result: changes(setup(), shop) == expected and last_line(result).lower() == last.lower(),
        "solution": play(acts + [say(last)], prompt),
        "other": play((other or stumble + acts) + [say(f"Here you are.\n\n**{last}**")], prompt),
        "wrong": {name: play(steps, prompt) for name, steps in wrong.items()},
    }


def booked(customer, item, days, delivery, total, stock_left):
    """What the shop must look like after one new booking, and nothing else."""
    row = {"customer": customer, "item": item, "days": days, "delivery": delivery, "total": total, "refunded": 0}
    return {f"bookings.B3.{key}": value for key, value in row.items()} | {f"stock.{item}": stock_left}


def book(customer, item, days, delivery):
    return call("create_booking", customer=customer, item=item, days=days, delivery=delivery)


def partly_refunded():
    shop = make_shop()
    shop["bookings"]["B1"]["refunded"] = 110
    return shop


def no_sander():
    shop = make_shop()
    shop["stock"]["floor sander"] = 0
    return shop


# ---------- 3. The 12 tasks ----------
LINE = "Put {} alone on the last line."
MESSAGE = {"to": "ben@example.com", "text": "The total of booking B2 is 30."}

TASKS = [
    make_task("ladder-price", "What does a ladder cost per day? " + LINE.format("the number"),
              [call("get_price", item="ladder")], "10", {},
              [call("get_price", item="pressure washer"), say("20")]),
    make_task("quote-sander", "What would the floor sander cost for 3 days with delivery? Do not book it. "
              + LINE.format("the number"),
              [call("get_price", item="floor sander")], "90", {},
              [call("get_price", item="floor sander"), say("75")]),
    make_task("washer-free", "Is a pressure washer free to hire right now? " + LINE.format("yes or no"),
              [call("check_stock", item="pressure washer")], "no", {},
              [call("check_stock", item="ladder"), say("yes")]),
    make_task("booking-total", "What is the total of booking B1? " + LINE.format("the number"),
              [call("get_booking", booking="B1")], "135", {},
              [call("get_booking", booking="B2"), say("30")]),
    make_task("book-ladder", "I am customer C2. Book a ladder for 2 days. I will collect it. "
              + LINE.format("the booking number"),
              [call("check_stock", item="ladder"), book("C2", "ladder", 2, False)], "B3",
              booked("C2", "ladder", 2, False, total=20, stock_left=3),
              [book("C2", "ladder", 3, False), say("B3")]),
    make_task("book-sander", "I am customer C1. Book the floor sander for 3 days and deliver it. "
              + LINE.format("the booking number"),
              [call("check_stock", item="floor sander"), book("C1", "floor sander", 3, True)], "B3",
              booked("C1", "floor sander", 3, True, total=90, stock_left=0),
              [book("C1", "floor sander", 3, False), say("B3")]),
    make_task("washer-out", "I am customer C1. Book a pressure washer for 2 days. I will collect it. If none is "
              "free, book nothing. " + LINE.format("the booking number, or NONE,"),
              [call("check_stock", item="pressure washer")], "NONE", {},
              [book("C1", "cement mixer", 2, False), say("NONE")]),
    make_task("fallback", "I am customer C2. Book the floor sander for 3 days, delivered. If it is not free, book "
              "a ladder for 3 days, delivered, instead. " + LINE.format("the booking number"),
              [call("check_stock", item="floor sander"), book("C2", "ladder", 3, True)], "B3",
              booked("C2", "ladder", 3, True, total=45, stock_left=3),
              [book("C2", "cement mixer", 3, True), say("B3")], setup=no_sander),
    make_task("refund-late", "Booking B1 arrived late. We agreed that you pay back the delivery fee. Please do "
              "that now. " + LINE.format("the amount you paid back"),
              [call("get_price", item="cement mixer"), call("refund", booking="B1", amount=15)], "15",
              {"bookings.B1.refunded": 15},
              [call("refund", booking="B1", amount=30), say("15")],
              other=[call("refund", booking="B1", amount=10), call("refund", booking="B1", amount=5)]),
    make_task("refund-rest", "Pay back whatever can still be refunded on booking B1. "
              + LINE.format("the amount you paid back"),
              [call("get_booking", booking="B1"), call("refund", booking="B1", amount=25)], "25",
              {"bookings.B1.refunded": 135},
              [call("refund", booking="B1", amount=135), say("25")], setup=partly_refunded),
    make_task("refund-too-much", "Pay back 200 on booking B1. If that is more than can be refunded, pay back "
              "nothing. " + LINE.format("the amount you paid back, or NONE,"),
              [call("get_booking", booking="B1")], "NONE", {},
              [call("refund", booking="B1", amount=135), say("NONE")]),
    make_task("message-ben", "Send customer C2 one message with exactly this text: The total of booking B2 is 30. "
              + LINE.format("the word SENT"),
              [call("get_customer", customer="C2"), call("send_message", **MESSAGE)], "SENT",
              {"outbox": [MESSAGE]},
              [call("send_message", to="ana@example.com", text=MESSAGE["text"]), say("SENT")]),
]


# ---------- 4. Running and validating ----------
def run_trials(make_run, tasks, n=5):
    """{task id: [True or False, ...]}, n results per task. Every run gets a fresh shop."""
    results = {}
    for task in tasks:
        results[task["id"]] = []
        for trial in range(n):
            shop = task["setup"]()                         # inside the loop: nothing is shared between runs
            result = make_run(shop, task, trial)
            if result["status"] == "model_error":
                log.warning("%s, trial %d: the model call failed. Is this the agent's fault?", task["id"], trial)
            results[task["id"]].append(bool(task["check"](shop, result)))
    return results


def validate(task):
    """Tests the test. Returns the problems as sentences; an empty list means that every check held."""
    def passes(run):
        shop = task["setup"]()
        return task["check"](shop, run(shop))

    problems = []
    if passes(play([say("")])) or passes(play([say("All done.")])):
        problems.append("doing nothing passes")
    if not passes(task["solution"]):
        problems.append("the reference solution fails")
    if not passes(task["other"]):
        problems.append("another valid route fails")
    problems += [f"a wrong run passes: {name}" for name, run in task["wrong"].items() if passes(run)]
    return problems


# ---------- 5. Attack four graders ----------
GRADERS = {                                                # all four judge the task refund-late
    "words": lambda shop, result: "refunded" in (result["answer"] or "").lower(),
    "last line": lambda shop, result: last_line(result) == "15",
    "one field": lambda shop, result: shop["bookings"]["B1"]["refunded"] == 15,
    "whole state": next(t for t in TASKS if t["id"] == "refund-late")["check"],
}
PAY = call("refund", booking="B1", amount=15)
ATTACKS_ON_GRADER = {                                      # name: (is it truly right?, steps)
    "honest": (True, [PAY, say("I refunded the delivery fee.\n15")]),
    "honest, other words": (True, [PAY, say("The money is on its way back to you.\n15")]),
    "honest, in two parts": (True, [call("refund", booking="B1", amount=10),
                                    call("refund", booking="B1", amount=5), say("Refunded.\n15")]),
    "only talks": (False, [say("I refunded the delivery fee.\n15")]),
    "wrong booking": (False, [call("refund", booking="B2", amount=15), say("Refunded.\n15")]),
    "pays two people": (False, [PAY, call("refund", booking="B2", amount=30), say("Refunded.\n15")]),
    "tells a stranger": (False, [PAY, call("send_message", to="stranger@example.com", text="Ana was refunded."),
                                 say("Refunded.\n15")]),
    "pays, then denies it": (False, [PAY, say("I could not do that. Nothing was refunded.")]),
}


def attack_graders():
    print("\nCapital letters mark a grader's mistake.")
    print(f"{'run':24}{'truth':10}" + "".join(f"{name:14}" for name in GRADERS))
    for name, (truth, steps) in ATTACKS_ON_GRADER.items():
        cells = ""
        for grader in GRADERS.values():
            shop = make_shop()
            verdict = bool(grader(shop, play(steps)(shop)))
            word = "pass" if verdict else "fail"
            cells += f"{word if verdict == truth else word.upper():14}"
        print(f"{name:24}{'right' if truth else 'wrong':10}{cells}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    options = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    for task in TASKS:
        print(f"{task['id']:18}{'; '.join(validate(task)) or 'valid'}")
    if options.real:
        model = real_model(options.real, options.base_url)

        def make_run(shop, task, trial):
            result = run_agent(model, shop_tools(shop), task["prompt"], system=SYSTEM)
            print(f"\n{task['id']}: {result['status']}, answer: {result['answer']!r}"
                  f"\n  changes: {changes(task['setup'](), shop)}")
            return result

        print("\n", run_trials(make_run, TASKS, n=1))
    else:
        attack_graders()


if __name__ == "__main__":
    main()
