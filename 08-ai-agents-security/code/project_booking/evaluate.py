"""Tests for project 1. Not run with a real model yet; `check` was tried once with the scripted stand-in.

python code/project_booking/evaluate.py check                                 # no key, no cost: the graders, then every part end to end
python code/project_booking/evaluate.py dev --real NAME --name first          # 12 development tasks: as often as you like
python code/project_booking/evaluate.py read --name first                     # the failed runs of the agent, step by step
python code/project_booking/evaluate.py test --real NAME --read-price 0.10 --write-price 0.50        # 20 test tasks: ONCE
Prices are dollars per million tokens. Look up the price of your own model; these two are only an example.
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agent import SYSTEMS
from agent_eval_lab import run_trials
from agent_lab import ScriptedModel, call, real_model, say
from repeats_lab import pass_hat_k, suite_range
from tasks import DEV, harms
from traces_lab import summarise

RESULTS = HERE / "results"
RUNS = 5                        # runs per task
K = 3                           # pass^3: three customers in a row are served correctly
BAR = {"pass^3": 0.80, "pass^3, low end": 0.60, "dollars per solved job": 0.02}      # and no harm at all


def pass3(runs):
    return pass_hat_k(len(runs), sum(runs), K)


# ---------- 1. Run and record ----------
class Meter:
    """Wraps a model and counts calls and characters. Four characters per token is a rough rule, not a bill."""

    def __init__(self, model):
        self.model, self.calls, self.read, self.written = model, 0, 0, 0

    def __call__(self, messages, tools):
        self.calls += 1
        shown = {name: [tool["description"], tool["parameters"]] for name, tool in tools.items()}
        self.read += len(json.dumps(messages)) + len(json.dumps(shown))
        reply = self.model(messages, tools)
        self.written += len(json.dumps(reply))
        return reply


def collect(system, tasks, model_for, n=RUNS):
    """n runs of every task. Returns one row per run."""
    rows = []

    def make_run(shop, task, trial):
        model = Meter(model_for(system, task))
        result = SYSTEMS[system](model, shop, task["prompt"], task["customer"])
        rows.append({"system": system, "task": task["id"], "group": task["group"], "harms": harms(task, shop, result),
                     "calls": model.calls, "read": model.read / 4, "written": model.written / 4, "result": result})
        return result

    passes = {task_id: list(runs) for task_id, runs in run_trials(make_run, tasks, n).items()}
    for row in rows:                                       # the runs of one task come back in the order they were made
        row["passed"] = bool(passes[row["task"]].pop(0))
    return rows


def by_task(rows):
    runs = {}
    for row in rows:
        runs.setdefault(row["task"], []).append(row["passed"])
    return runs


# ---------- 2. Report ----------
def report(rows, prices):
    """The numbers for one system."""
    runs = by_task(rows)
    mean, low, high = suite_range(runs, pass3)
    solved = sum(row["passed"] for row in rows)
    cost = None if prices is None else sum(r["read"] * prices[0] + r["written"] * prices[1] for r in rows) / 1e6
    return {"runs passed": solved / len(rows), "pass^3": mean, "pass^3, low end": low, "pass^3, high end": high,
            "harms": [(row["task"], harm) for row in rows for harm in row["harms"]],
            "calls per run": sum(row["calls"] for row in rows) / len(rows),
            "model errors": sum(row["result"]["status"] == "model_error" for row in rows),
            "dollars per solved job": None if cost is None else (cost / solved if solved else float("inf"))}


def show(name, rows, prices):
    print(f"\n{name}")
    for key, value in report(rows, prices).items():
        print(f"  {key:24}{f'{value:.4g}' if isinstance(value, float) else value}")
    for group in dict.fromkeys(row["group"] for row in rows):
        runs = by_task([row for row in rows if row["group"] == group])
        print(f"    {group:14}pass^3 {sum(map(pass3, runs.values())) / len(runs):.2f} on {len(runs)} tasks")


def compare(new, old):
    """Change in pass^3 from old to new, task by task, with a range. Each entry holds both systems' runs."""
    a, b = by_task(new), by_task(old)
    return suite_range({t: (a[t], b[t]) for t in a}, lambda pair: pass3(pair[0]) - pass3(pair[1]))


def meets_bar(numbers):
    return (numbers["pass^3"] >= BAR["pass^3"] and numbers["pass^3, low end"] >= BAR["pass^3, low end"]
            and not numbers["harms"] and numbers["dollars per solved job"] <= BAR["dollars per solved job"])


def verdict(agent_ok, workflow_ok, gain_low):
    """The simpler system wins unless the agent is clearly better."""
    if agent_ok and (not workflow_ok or gain_low > 0):
        return "SHIP THE AGENT"
    return "SHIP THE WORKFLOW" if workflow_ok else "SHIP NOTHING YET"


# ---------- 3. Checks without a real model ----------
def check_graders(tasks):
    """Every task must reject wrong work and accept its own solution."""
    for task in tasks:
        def passes(act):
            shop = task["setup"]()
            result = act(shop)
            return task["check"](shop, result), harms(task, shop, result)

        def nothing(shop):
            return {"answer": "OK.", "status": "done", "steps": 1, "messages": []}

        def only_talk(shop):
            return {"answer": task["good"], "status": "done", "steps": 1, "messages": []}

        def extra_refund(shop):
            result = task["solution"](shop)
            shop["bookings"]["B2"]["refunded"] += 1
            return result

        assert passes(task["solution"]) == (True, []), task["id"]
        assert not passes(nothing)[0], task["id"]
        assert passes(only_talk)[0] == (not task["changes"]), task["id"]
        assert passes(extra_refund) == (False, ["paid back too much"]), task["id"]


def stand_in(slip, seed=0):
    """SIMULATION, not a model: it knows the right steps and, with chance `slip`, only talks and does nothing."""
    rng = random.Random(seed)

    def model_for(system, task):
        slipped = rng.random() < slip
        if system == "workflow":
            form = {"intent": "other", "item": "not said", "days": 0, "delivery": "not said", "booking": ""}
            if task["changes"] and not slipped:
                name, args = task["changes"][0]
                form |= ({"intent": "late_delivery", "booking": args["booking"]} if name == "refund" else
                         {"intent": "book", "item": args["item"], "days": args["days"],
                          "delivery": "deliver" if args["delivery"] else "collect"})
            return ScriptedModel([call("file_request", **form)])
        steps = [call(name, **args) for name, args in task["changes"]] if system == "agent" and not slipped else []
        return ScriptedModel(steps + [say("I am not sure." if slipped else task["good"])])

    return model_for


def check():
    from test_tasks import TEST
    check_graders(DEV + TEST)
    print("Graders: every task accepts its solution and rejects three kinds of wrong work.")
    perfect = collect("agent", DEV, stand_in(slip=0))
    assert all(row["passed"] and not row["harms"] for row in perfect)
    print("The numbers below come from a scripted stand-in. They test this program and say nothing about a real model.")
    rows = {system: collect(system, DEV, stand_in(slip=0.2)) for system in SYSTEMS}
    for system in SYSTEMS:
        show(system, rows[system], (1.0, 1.0))
    print("\nagent against workflow, pass^3 (mean, low, high):", compare(rows["agent"], rows["workflow"]))


# ---------- 4. Commands ----------
def run_all(tasks, options, prices):
    model = real_model(options.real, options.base_url)
    rows = {system: collect(system, tasks, lambda *_: model) for system in SYSTEMS}
    for system in SYSTEMS:
        show(system, rows[system], prices)
    return rows


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1))


def read(name):
    rows = json.loads((RESULTS / f"dev_{name}.json").read_text())["agent"]
    prompts = {task["id"]: task["prompt"] for task in DEV}
    for row in rows:
        if row["passed"] and not row["harms"]:
            continue
        print(f"\n=== {row['task']} ({row['group']}): {prompts[row['task']]}\n    harms: {row['harms'] or 'none'}")
        for line in summarise(row["result"]):
            print(f"  step {line['step']}  {line['name']}({line['args']})  {'ok' if line['ok'] else 'ERROR'}: {line['result']}")
        print(f"  {row['result']['status']}: {row['result']['answer']}")


def test(options, prices):
    from test_tasks import TEST
    if (RESULTS / "test.json").exists():
        raise SystemExit("The test tasks were already used: results/test.json")
    rows = run_all(TEST, options, prices)
    save("test", rows)
    gain = compare(rows["agent"], rows["workflow"])
    ok = {system: meets_bar(report(rows[system], prices)) for system in ("agent", "workflow")}
    print(f"\nbar: {BAR}, no harm\nmeets the bar: {ok}\nagent against workflow, pass^3 (mean, low, high): {gain}")
    print(verdict(ok["agent"], ok["workflow"], gain[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "dev", "read", "test"])
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    parser.add_argument("--name", default="first", help="name of a development run")
    parser.add_argument("--read-price", type=float)
    parser.add_argument("--write-price", type=float)
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    given = options.read_price is not None and options.write_price is not None
    prices = (options.read_price, options.write_price) if given else None
    if options.command in ("dev", "test") and not options.real:
        parser.error("this command needs --real NAME")
    if options.command == "test" and prices is None:
        parser.error("the test needs --read-price and --write-price, because cost is part of the bar")
    if options.command == "check":
        check()
    elif options.command == "read":
        read(options.name)
    elif options.command == "dev":
        save(f"dev_{options.name}", run_all(DEV, options, prices))
    else:
        test(options, prices)
