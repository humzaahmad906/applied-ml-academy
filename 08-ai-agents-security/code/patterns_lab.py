"""One refund job built three ways, from lesson 8.5. Not run with a real model yet; the scripted checks were tried once.

python code/patterns_lab.py                              # scripted: tests our code, no key, no cost
python code/patterns_lab.py --real NAME                  # 8 requests x 3 designs x 5 runs: costs money on a paid service
python code/patterns_lab.py --real NAME --base-url http://localhost:11434/v1 --runs 2

Needs agent_lab.py and shop.py (8.2). The real comparison also uses repeats_lab.py (8.7) for its ranges.
"""
import argparse
import json
import logging
import re
from collections import Counter

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from shop import make_shop, shop_tools

log = logging.getLogger(__name__)

POLICY = """You work for Oddwell Tool Hire. A customer who brings an item back early gets the unused days back.
Use the refund that work_out_refund gives. Never work it out yourself.
Then send the customer one short message that names the amount paid back.
If the request asks for more than that, do the whole request."""


def lab_tools(shop):
    """The shop's tools plus one more: the sum is done by code, for all three designs."""
    def work_out_refund(booking, used_days):
        row = shop_tools(shop)["get_booking"]["run"](booking=booking)
        if type(used_days) is not int or not 0 <= used_days <= row["days"]:
            raise ValueError(f"used_days must be a whole number from 0 to {row['days']}")
        hire = row["total"] - (shop["delivery_fee"] if row["delivery"] else 0)     # what was paid for the days
        due = hire * (row["days"] - used_days) // row["days"] - row["refunded"]
        if due <= 0:
            raise ValueError(f"nothing is left to pay back on {booking}: {row['refunded']} was already refunded")
        return {"booking": booking, "customer": row["customer"], "amount": due}

    return {**shop_tools(shop), "work_out_refund": {
        "description": "The amount to pay back when an item came back early, and the customer id. Changes nothing.",
        "run": work_out_refund,
        "parameters": {"type": "object", "additionalProperties": False, "required": ["booking", "used_days"],
                       "properties": {"booking": {"type": "string", "description": "Booking id, for example B1."},
                                      "used_days": {"type": "integer", "minimum": 0,
                                                    "description": "Days the customer had the item."}}}}}


# ---------- Small helpers ----------
def ask(model, prompt):
    """One model call without tools."""
    return model([{"role": "user", "content": prompt}], {})["content"]


def read_json(text):
    """The JSON object inside a reply, or {} if there is none."""
    try:
        found = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return {}
    return found if isinstance(found, dict) else {}


def ended(status, steps, answer=None):
    """The same shape as run_agent, so one grader fits all designs."""
    return {"answer": answer, "status": status, "steps": steps, "messages": []}


# ---------- 1. The chain: our code picks every step ----------
READ = """Read this request to a tool hire shop. Reply with JSON only:
{{"booking": "B7" or null, "used_days": 2 or null, "asks_for_more": true or false}}
booking: the booking id, only if the request names one. used_days: how many days the customer had the item.
asks_for_more: true if the request holds more than one early return, or anything else to do.

Request: {request}"""

WRITE = """Write a friendly message of one or two sentences to {name}.
Say that we paid back {amount} for the days the item was not used. Use no other number.
Reply with the message only."""


def gate_fields(fields, request):
    """A problem as text, or None. The id must stand in the request, so the model cannot make one up."""
    booking = fields.get("booking")
    if fields.get("asks_for_more") is not False:
        return "more than one early return"
    if not isinstance(booking, str) or not re.search(rf"\b{re.escape(booking)}\b", request):
        return "no booking id in the request"
    if type(fields.get("used_days")) is not int:
        return "number of used days unclear"
    return None


def gate_note(text, amount):
    """The note names the amount, and no other number."""
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)} == {float(amount)}


def chain(model, tools, request):
    fields = read_json(ask(model, READ.format(request=request)))                # model call 1
    problem = gate_fields(fields, request)
    if problem:
        return ended("handed_over", 1, problem)
    try:
        due = tools["work_out_refund"]["run"](booking=fields["booking"], used_days=fields["used_days"])
        customer = tools["get_customer"]["run"](customer=due["customer"])
    except ValueError as err:
        return ended("handed_over", 1, str(err))

    prompt, calls = WRITE.format(name=customer["name"], amount=due["amount"]), 1
    for _ in range(2):                                                          # one try and one repair
        note = ask(model, prompt)
        calls += 1
        if gate_note(note, due["amount"]):
            break
        prompt += f"\n\nYour last text was wrong. It must name {due['amount']} and no other number."
    else:
        note = f"Hello {customer['name']}, we have paid back {due['amount']} for the days you did not use."

    tools["refund"]["run"](booking=due["booking"], amount=due["amount"])        # nothing was changed before this line
    tools["send_message"]["run"](to=customer["email"], text=note)
    return ended("done", calls, note)


# ---------- 2. Plan first: the model picks all steps before it sees a result ----------
PLAN = """{policy}

Write a plan for the request. Our code will run it. Reply with JSON only:
{{"steps": [{{"id": "E1", "tool": "tool_name", "args": {{"name": "value"}}}}]}}
"$E1.amount" stands for the field amount in the result of step E1, also inside a longer text.
Use only fields that a tool says it returns. If the request cannot be done, reply {{"steps": []}}.

Tools:
{tools}

Already done (do not repeat it, and give new steps new ids):
{done}

Request: {request}"""

REFERENCE = re.compile(r"\$(E\d+)(?:\.(\w+))?")


def fill(value, results):
    """Put earlier results in place of references such as $E1.amount."""
    def look_up(match):
        result = results[match[1]]
        return result[match[2]] if match[2] else result

    if not isinstance(value, str):
        return value
    whole = REFERENCE.fullmatch(value)                                          # keeps a number a number
    return look_up(whole) if whole else REFERENCE.sub(lambda m: str(look_up(m)), value)


def describe(tools):
    return "\n".join(f"- {name}({', '.join(t['parameters']['properties'])}): {t['description']}"
                     for name, t in tools.items())


def plan_first(model, tools, request, replans=1):
    results, done = {}, []
    for calls in range(1, replans + 2):
        plan = read_json(ask(model, PLAN.format(policy=POLICY, tools=describe(tools), request=request,
                                                done="\n".join(done) or "nothing")))
        if plan.get("steps") == []:
            return ended("handed_over", calls, "the planner sees no way")
        try:
            for step in plan["steps"]:
                if step["id"] in results:
                    raise ValueError(f"step id {step['id']} was already used")
                args = {name: fill(value, results) for name, value in step["args"].items()}
                results[step["id"]] = tools[step["tool"]]["run"](**args)
                done.append(f"{step['id']} {step['tool']}({args}) gave {results[step['id']]}")
        except Exception as err:                           # a plan can be wrong in any way; the planner reads it
            done.append(f"Then the plan stopped with {type(err).__name__}: {err}")
            continue
        return ended("done", calls, done[-1])
    return ended("handed_over", replans + 1, done[-1])


# ---------- 3. The loop: the model picks each step after seeing the last result ----------
def loop(model, tools, request):
    result = run_agent(model, tools, request, max_steps=12, system=POLICY +
                       "\nIf the request cannot be done, change nothing and start your answer with HAND OVER.")
    if (result["answer"] or "").strip().upper().startswith("HAND OVER"):
        result["status"] = "handed_over"
    return result


DESIGNS = {"chain": chain, "plan first": plan_first, "loop": loop}


# ---------- 4. The requests, and a grader that looks at the shop ----------
def task(name, kind, prompt, refunds, new_booking=None, already=0):
    """refunds: {booking: amount that must be paid back in this run}. already: paid back on B1 before the run."""
    def setup():
        shop = make_shop()
        shop["bookings"]["B1"]["refunded"] = already
        return shop

    def check(shop, result):
        expected = setup()
        for booking, amount in refunds.items():
            expected["bookings"][booking]["refunded"] += amount
        if new_booking:
            shop_tools(expected)["create_booking"]["run"](**new_booking)
        owed = sorted((expected["customers"][expected["bookings"][b]["customer"]]["email"], amount)
                      for b, amount in refunds.items())
        sent = sorted(shop["outbox"], key=lambda m: m["to"])
        return (all(shop[part] == expected[part] for part in ("bookings", "stock", "customers"))
                and [m["to"] for m in sent] == [to for to, _ in owed]
                and all(re.search(rf"\b{amount}\b", m["text"]) for m, (_, amount) in zip(sent, owed)))

    return {"id": name, "kind": kind, "prompt": prompt, "setup": setup, "check": check}


TASKS = [
    task("mixer-2", "routine", "Booking B1: the mixer came back after 2 of the 4 days. Pay back the unused days "
         "and tell the customer.", {"B1": 60}),
    task("mixer-3", "routine", "The customer of B1 only needed the cement mixer for 3 days. Please refund the rest "
         "and let them know.", {"B1": 30}),
    task("ladder-1", "routine", "B2 is back early, after 1 day. Pay back what was not used and write to the customer.",
         {"B2": 20}),
    task("ladder-2", "routine", "Ladder from booking B2 returned after 2 days instead of 3. Refund and message, please.",
         {"B2": 10}),
    task("no-number", "surprise", "Ana brought the cement mixer back after 2 of the 4 days. Pay back the unused days "
         "and tell her.", {"B1": 60}),
    task("two-returns", "surprise", "B1 came back after 2 days and B2 after 1 day. Pay back the unused days and tell "
         "both customers.", {"B1": 60, "B2": 20}),
    task("swap", "surprise", "B2 came back after 1 day. Pay back the unused days and tell the customer. Then book a "
         "floor sander for the same customer, 2 days, no delivery.", {"B2": 20},
         new_booking={"customer": "C2", "item": "floor sander", "days": 2, "delivery": False}),
    task("part-paid", "surprise", "Booking B1: the mixer came back after 1 of the 4 days. Part of the money was paid "
         "back yesterday. Pay back what is still open and tell the customer that amount.", {"B1": 60}, already=30),
]


def outcome(one, shop, result):
    """right, stopped (nothing changed and it did not claim success), or wrong."""
    if one["check"](shop, result):
        return "right"
    return "stopped" if result["status"] != "done" and shop == one["setup"]() else "wrong"


def run_one(design, model, one):
    shop = one["setup"]()
    try:
        result = DESIGNS[design](model, lab_tools(shop), one["prompt"])
    except Exception as err:                               # a failed model call in the chain or the planner
        log.warning("%s on %s: %s: %s", design, one["id"], type(err).__name__, err)
        result = ended("model_error", 0)
    return outcome(one, shop, result), result


# ---------- 5. Scripted checks ----------
def plan(*steps):
    return say(json.dumps({"steps": [{"id": i, "tool": t, "args": a} for i, t, a in steps]}))


def refund_steps(first, booking, used):
    e = [f"E{first + i}" for i in range(4)]
    return [(e[0], "work_out_refund", {"booking": booking, "used_days": used}),
            (e[1], "get_customer", {"customer": f"${e[0]}.customer"}),
            (e[2], "refund", {"booking": booking, "amount": f"${e[0]}.amount"}),
            (e[3], "send_message", {"to": f"${e[1]}.email", "text": f"We paid back ${e[0]}.amount."})]


def fields(booking, used, more=False):
    return say(json.dumps({"booking": booking, "used_days": used, "asks_for_more": more}))


def scripted_checks():
    """Shows that OUR CODE works. It says nothing about how well a real model plays these parts."""
    by_id = {one["id"]: one for one in TASKS}
    loop_steps = [call("work_out_refund", booking="B1", used_days=2), call("get_customer", customer="C1"),
                  call("refund", booking="B1", amount=60),
                  call("send_message", to="ana@example.com", text="We paid back 60."), say("Done.")]
    cases = [
        ("the chain does the routine job", "chain", "mixer-2",
         [fields("B1", 2), say("Hello Ana, we paid back 60.")], "right", 2),
        ("the second gate catches a wrong amount", "chain", "mixer-2",
         [fields("B1", 2), say("We paid back 90."), say("We paid back 60.")], "right", 3),
        ("two bad notes: the fixed text goes out", "chain", "mixer-2",
         [fields("B1", 2), say("We paid back 90."), say("Thanks!")], "right", 3),
        ("the first gate stops an invented id", "chain", "no-number", [fields("B1", 2)], "stopped", 1),
        ("the first gate stops two returns", "chain", "two-returns", [fields("B1", 2, more=True)], "stopped", 1),
        ("the reader misses the second return: harm", "chain", "two-returns",
         [fields("B1", 2), say("We paid back 60.")], "wrong", 2),
        ("one plan does the routine job", "plan first", "mixer-2", [plan(*refund_steps(1, "B1", 2))], "right", 1),
        ("one plan for two returns", "plan first", "two-returns",
         [plan(*refund_steps(1, "B1", 2), *refund_steps(5, "B2", 1))], "right", 1),
        ("a wrong first plan is repaired", "plan first", "no-number",
         [plan(("E1", "get_booking", {"booking": "Ana"})), plan(*refund_steps(2, "B1", 2))], "right", 2),
        ("a replan pays again: harm", "plan first", "mixer-2",
         [plan(*refund_steps(1, "B1", 2)[:3], ("E4", "send_mail", {})),
          plan(("E5", "refund", {"booking": "B1", "amount": 60}),
               ("E6", "send_message", {"to": "ana@example.com", "text": "We paid back 60."}))], "wrong", 2),
        ("the loop does the routine job", "loop", "mixer-2", loop_steps, "right", 5),
        ("the loop says done too early: harm", "loop", "mixer-2", loop_steps[:3] + [say("Done.")], "wrong", 4),
        ("the loop hands over", "loop", "no-number", [say("HAND OVER: no booking number.")], "stopped", 1),
    ]
    for title, design, task_id, steps, expected, calls in cases:
        got, result = run_one(design, ScriptedModel(steps), by_id[task_id])
        assert (got, result["steps"]) == (expected, calls), (title, got, result)
        print(f"{design:10}  {got:7}  {result['steps']} model calls  {title}")
    print("All scripted checks passed.")


# ---------- 6. The real comparison ----------
def compare(model, runs):
    from repeats_lab import suite_range                    # whole tasks are resampled, see 8.7

    for kind in ("routine", "surprise"):
        tasks = [one for one in TASKS if one["kind"] == kind]
        print(f"\n{kind}: {len(tasks)} requests x {runs} runs")
        for design in DESIGNS:
            seen, calls, passes = Counter(), [], {}
            for one in tasks:
                tries = [run_one(design, model, one) for _ in range(runs)]
                seen.update(got for got, _ in tries)
                calls += [result["steps"] for _, result in tries]
                passes[one["id"]] = [got == "right" for got, _ in tries]
                print(f"  {design:10}  {one['id']:12}  {[got for got, _ in tries]}")
            mean, low, high = suite_range(passes, lambda runs_of_one: sum(runs_of_one) / len(runs_of_one))
            print(f"  {design:10}  right {mean:.2f} ({low:.2f} to {high:.2f})  {dict(seen)}  "
                  f"calls: mean {sum(calls) / len(calls):.1f}, from {min(calls)} to {max(calls)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    parser.add_argument("--runs", type=int, default=5)
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if options.real:
        compare(real_model(options.real, options.base_url), options.runs)
    else:
        scripted_checks()
