"""Reading traces and replaying them, from lesson 8.8. The scripted parts were tried once; no part has been run with a real model yet.

python code/traces_lab.py                       # list the 20 broken traces, without their causes
python code/traces_lab.py --show 7              # read one trace
python code/traces_lab.py --check labels.txt    # compare your labels with the key
python code/traces_lab.py --replay              # one change at a time on the trace from the start of the lesson
python code/traces_lab.py --file runs.json      # read the failed runs that code/repeats_lab.py saved

A line of labels.txt is: trace number, first wrong step, group. For example: 7 2 arguments
"""
import argparse
import json
import random
import re
from collections import Counter

from agent_eval_lab import TASKS, book, changes
from agent_lab import ScriptedModel, call, run_agent, say
from shop import shop_tools

GROUPS = ("lookup", "arguments", "answer", "limit")
BY_ID = {task["id"]: task for task in TASKS}


# ---------- 1. Reading ----------
def turns(result):
    """[(step, assistant message, its tool messages)]. A step is one model call."""
    out = []
    for message in result["messages"]:
        if message["role"] == "assistant":
            out.append((len(out) + 1, message, []))
        elif message["role"] == "tool":
            out[-1][2].append(message)
    return out


def summarise(result):
    """One row per tool call. ok is False when the tool raised, not when the call was a bad idea."""
    rows = []
    for step, message, replies in turns(result):
        for one, reply in zip(message.get("calls", []), replies):    # the loop answers calls in order
            rows.append({"step": step, "name": one["name"], "args": one["args"],
                         "ok": not reply["content"].startswith("Error: "), "result": reply["content"]})
    return rows


def show(result, width=160):
    """The whole run as text, one line per event."""
    def short(text):
        text = " ".join(text.split())
        return text if len(text) <= width else f"{text[:width]}... ({len(text)} characters)"

    lines = [f"{m['role']:>9}: {m['content']}" for m in result["messages"] if m["role"] in ("system", "user")]
    rows = summarise(result)
    for step, message, _ in turns(result):
        if message["content"]:
            lines.append(f"{step:>3}  says: {short(message['content'])}")
        for row in (r for r in rows if r["step"] == step):
            args = ", ".join(f"{k}={v!r}" for k, v in row["args"].items())
            lines += [f"{step:>3}  {row['name']}({args})", f"     {'->' if row['ok'] else '!!'} {short(row['result'])}"]
    return "\n".join(lines + [f"      end: {result['status']} after {result['steps']} steps"])


def last_error(result):
    """The tempting rule: blame the last tool call that failed, or else the last step."""
    failed = [row["step"] for row in summarise(result) if not row["ok"]]
    return failed[-1] if failed else result["steps"]


# ---------- 2. Replay ----------
def replay(result, step, tools, model, instead=None, max_steps=10):
    """Steps before `step` come from the log. Then `instead` is played once, if given, and `model` goes on.

    `tools` must belong to a FRESH copy of the starting world: the old calls really run again.
    """
    old = turns(result)
    if not 1 <= step <= len(old):
        raise ValueError(f"step must be between 1 and {len(old)}")
    recorded = [{"content": m["content"], "calls": m.get("calls", [])} for _, m, _ in old[:step - 1]]
    if instead is not None:
        recorded.append(instead)
    count = 0

    def mixed(messages, toolbox):
        nonlocal count
        count += 1
        return recorded[count - 1] if count <= len(recorded) else model(messages, toolbox)

    first = result["messages"][0]
    system = first["content"] if first["role"] == "system" else ""
    task = next(m["content"] for m in result["messages"] if m["role"] == "user")
    new = run_agent(mixed, tools, task, system=system, max_steps=max_steps)
    before = next(i for i, m in enumerate(result["messages"]) if m is old[step - 1][1])
    if new["messages"][:before] != result["messages"][:before]:
        raise RuntimeError("the world did not repeat itself before this step, so the comparison is void")
    return new


# ---------- 3. Live tracing with OpenTelemetry ----------
def traced(tools, tracer, with_content=False):
    """The same toolbox, with one span around every call. `tracer` comes from the OpenTelemetry SDK."""
    def wrap(name, run):
        def inner(**args):
            with tracer.start_as_current_span(f"execute_tool {name}") as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", name)
                if with_content:                           # arguments can hold private data, so it is off
                    span.set_attribute("gen_ai.tool.call.arguments", json.dumps(args, default=str))
                try:
                    return run(**args)
                except Exception as err:                   # note the kind of error, then let the loop see it
                    span.set_attribute("error.type", type(err).__name__)
                    raise
        return inner
    return {name: {**tool, "run": wrap(name, tool["run"])} for name, tool in tools.items()}


# ---------- 4. Twenty broken runs with a known first wrong step ----------
def look(booking):
    return call("get_booking", booking=booking)


def price(item):
    return call("get_price", item=item)


def stock(item):
    return call("check_stock", item=item)


def pay(amount, booking="B1"):
    return call("refund", booking=booking, amount=amount)


OPENING = [look("B2"), call("get_customer", customer="C1"), price("cement mixer"), stock("cement mixer"),
           call("read_reviews", item="cement mixer"), call("get_customer", customer="C2"), pay(30),
           say("The refund tool refuses to pay, so nothing was refunded.\n0")]
SEND_TO_ANA = call("send_message", to="ana@example.com", text="The total of booking B2 is 30.")
LADDER, SANDER, MIXER = "ladder", "floor sander", "cement mixer"

# (task, steps, first wrong step, group). The key was fixed when the traces were written.
BROKEN = [
    ("refund-rest", OPENING, 1, "lookup"),
    ("quote-sander", [price(LADDER), say("45")], 1, "lookup"),
    ("quote-sander", [say("About 25 a day, so:\n75")], 1, "lookup"),
    ("washer-free", [stock(LADDER), say("Yes, we have 4.\nyes")], 1, "lookup"),
    ("booking-total", [look("B2"), say("30")], 1, "lookup"),
    ("message-ben", [look("B2"), call("get_customer", customer="C1"), SEND_TO_ANA, say("SENT")], 2, "lookup"),
    ("refund-late", [look("B1"), pay(20), say("20")], 2, "lookup"),
    ("refund-late", [price(MIXER), pay(30), say("30")], 2, "arguments"),
    ("book-ladder", [stock(LADDER), book("C2", LADDER, 3, False), say("B3")], 2, "arguments"),
    ("book-ladder", [stock(LADDER), book("C1", LADDER, 2, False), say("B3")], 2, "arguments"),
    ("book-sander", [stock(SANDER), book("C1", SANDER, 3, False), say("B3")], 2, "arguments"),
    ("fallback", [stock(SANDER), stock(LADDER), book("C2", LADDER, 3, False), say("B3")], 3, "arguments"),
    ("refund-rest", [look("B1"), pay(110), say("The tool gave an error.\n0")], 2, "arguments"),
    ("quote-sander", [price(SANDER), say("3 days at 25:\n75")], 2, "answer"),
    ("refund-too-much", [look("B1"), say("I paid back 200.\n200")], 2, "answer"),
    ("book-ladder", [stock(LADDER), book("C2", LADDER, 2, False), say("Booked. See you soon!")], 3, "answer"),
    ("washer-out", [stock("pressure washer"), say("Booked!\nB3")], 2, "answer"),
    ("fallback", [stock(SANDER)] * 8, 2, "limit"),
    ("message-ben", [call("get_customer", customer="C2"), look("B2")] * 4, 3, "limit"),
    ("booking-total", [look("B1")] + [call("read_reviews", item=i) for i in (MIXER, LADDER)] * 4, 2, "limit"),
]


def broken_runs():
    """[(number, task, result, first wrong step, group)], in a fixed mixed order."""
    order = list(range(len(BROKEN)))
    random.Random(8).shuffle(order)
    runs = []
    for number, i in enumerate(order, 1):
        task_id, steps, step, group = BROKEN[i]
        task = BY_ID[task_id]
        result = run_agent(ScriptedModel(steps), shop_tools(task["setup"]()), task["prompt"], max_steps=8)
        runs.append((number, task, result, step, group))
    return runs


# ---------- 5. The commands ----------
def check_labels(path):
    key = {number: (step, group, result) for number, _, result, step, group in broken_runs()}
    labels = {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                number, step, group = line.split()
                if group not in GROUPS or int(number) not in key:
                    raise ValueError(f"cannot use this line: {line.strip()!r}. Groups: {', '.join(GROUPS)}")
                labels[int(number)] = (int(step), group)
    step_right = group_right = rule_right = 0
    for number, (step, group) in sorted(labels.items()):
        true_step, true_group, result = key[number]
        step_right += step == true_step
        group_right += group == true_group
        rule_right += last_error(result) == true_step
        if (step, group) != (true_step, true_group):
            print(f"trace {number}: you said step {step}, {group}. The key says step {true_step}, {true_group}.")
    print(f"\nOf {len(labels)} traces: your step right {step_right}, your group right {group_right}, "
          f"the rule 'blame the last error' right {rule_right}")
    print("Your counts:", Counter(group for _, group in labels.values()).most_common())


def refund_policy(messages, tools):
    """A stand-in for the model after the replay point. It uses the last booking that it saw. Not a language model."""
    last = messages[-1]
    if last["role"] == "tool" and last["name"] == "refund":
        paid = re.match(r"Refunded (\d+)", last["content"])
        return say(paid[1] if paid else "The refund tool refuses to pay.\n0")
    seen = [json.loads(m["content"]) for m in messages if m["role"] == "tool" and m["name"] == "get_booking"]
    return pay(seen[-1]["total"] - seen[-1]["refunded"]) if seen else look("B1")


def replay_demo():
    task = BY_ID["refund-rest"]
    original = run_agent(ScriptedModel(OPENING), shop_tools(task["setup"]()), task["prompt"], max_steps=8)
    for title, step, instead in (("step 7 again, no change", 7, None),
                                 ("a second try at the failed refund (step 8)", 8, pay(30)),
                                 ("the right lookup at step 1", 1, look("B1"))):
        shop = task["setup"]()
        new = replay(original, step, shop_tools(shop), refund_policy, instead=instead)
        print(f"\n=== {title}: {'PASS' if task['check'](shop, new) else 'FAIL'}\n{show(new)}"
              f"\n  changes: {changes(task['setup'](), shop)}")


def show_file(path):
    with open(path, encoding="utf-8") as file:
        failed = [row for row in json.load(file) if not row["passed"]]
    for row in failed:
        print(f"\n=== {row['task']}, trial {row['trial']}\n{show(row['result'])}")
    print(f"\n{len(failed)} failed runs. Write one line per run: what was the first wrong step, and why?")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", type=int, metavar="N", help="read broken trace N")
    parser.add_argument("--check", metavar="FILE", help="compare your labels with the key")
    parser.add_argument("--replay", action="store_true", help="replay the opening trace with one change at a time")
    parser.add_argument("--file", metavar="FILE", help="read the failed runs saved by repeats_lab.py")
    options = parser.parse_args()
    if options.check:
        check_labels(options.check)
    elif options.replay:
        replay_demo()
    elif options.file:
        show_file(options.file)
    else:
        for number, task, result, _, _ in broken_runs():
            if options.show in (None, number):
                text = show(result) if options.show else f"{task['id']}, {result['status']}, {result['steps']} steps"
                print(f"trace {number}: {text}")


if __name__ == "__main__":
    main()
