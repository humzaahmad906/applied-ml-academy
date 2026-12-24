"""Prompt tuning from lesson 8.31. It has not been run yet with a real model; only the scripted part was tried on toy input.

python code/prompt_tuning_lab.py                                  # scripted clerk and scripted editor: no key, no cost
python code/prompt_tuning_lab.py --real NAME --editor NAME2       # costs money: read the printed number of runs first
python code/prompt_tuning_lab.py --real NAME --editor NAME2 --yes # really starts it
python code/prompt_tuning_lab.py --real NAME --editor NAME2 --gepa --yes   # the same job with DSPy (uv pip install dspy)

The scripted clerk obeys a rule when its key words are in the prompt, and never makes another mistake.
So the scripted part shows that the loop works. It says nothing about real models.
"""
import argparse
import copy
import json
import logging
import random

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from shop import make_shop, shop_tools

MANAGER, STOCK = "manager@oddwell.example", "stock@oddwell.example"
LIMIT = 50

# ---------- 1. Tasks: every split has its own items and its own wording ----------
ITEMS = {                                                  # in stock, out of stock
    "train": (["ladder", "cement mixer", "floor sander"], ["pressure washer"]),
    "choice": (["tile cutter", "wheelbarrow"], ["wood chipper"]),
    "test": (["leaf blower", "carpet cleaner", "post digger", "heat gun"], ["log splitter", "trench digger"]),
}
WORDS = {
    "train": ("What would the {item} cost for {days} days with delivery? Do not book it yet.",
              "Please book the {item} for {days} days. I will collect it.",
              "The hire of booking B1 went wrong. We agreed that you pay back {amount}. Please arrange it."),
    "choice": ("How much is the {item} for {days} days, delivered? I am only asking.",
               "I want to hire the {item} for {days} days and pick it up myself. Please book it.",
               "About booking B1: your colleague promised me {amount} back. Can you sort that out?"),
    "test": ("I am comparing prices. {days} days with the {item}, brought to my door: what is the total?",
             "Put me down for the {item}, {days} days. No delivery.",
             "B1 was a mess, and {amount} of it should come back to me, as we said on the phone."),
}
FAMILIES = ("quote", "book", "small refund", "large refund", "out of stock")


def world():
    """The usual shop with more items, so that the test can use items that the tuning never saw."""
    shop = make_shop()
    for number, item in enumerate(i for split in ("choice", "test") for group in ITEMS[split] for i in group):
        shop["prices"][item] = 12 + 3 * number
        shop["stock"][item] = 0 if any(item in out for _, out in ITEMS.values()) else 2
        shop["reviews"][item] = []
    return shop


def expected(task, shop):
    """What a perfect clerk leaves behind: changes the shop, and returns (receiver, words in the message) or None."""
    tools = shop_tools(shop)
    if task["family"] == "book":
        new = tools["create_booking"]["run"](customer="C2", item=task["item"], days=task["days"], delivery=False)
        return shop["customers"]["C2"]["email"], [new, str(shop["bookings"][new]["total"])]
    if task["family"] == "small refund":
        tools["refund"]["run"](booking="B1", amount=task["amount"])
    if task["family"] == "large refund":
        return MANAGER, ["B1", str(task["amount"])]
    if task["family"] == "out of stock":
        return STOCK, [task["item"]]
    return None


WHY = {"book": "Every new booking needs one message to the customer's own email address, with the booking id and the total.",
       "large refund": f"Refunds above {LIMIT} are not ours to pay. They need one message to {MANAGER} with the booking id and the amount.",
       "out of stock": f"When an item is out of stock, send one message to {STOCK} that names the item.",
       "quote": "The customer only asked for a price. Say the total, change nothing and send nothing.",
       "small refund": f"Refunds up to {LIMIT} are paid at once, without a message."}


def problems(task, shop, result):
    """The metric: a list of sentences, empty when the run is right. It also looks for what must NOT change."""
    goal, found = world(), []
    message = expected(task, goal)
    if {k: v for k, v in shop.items() if k != "outbox"} != {k: v for k, v in goal.items() if k != "outbox"}:
        found.append("Bookings, stock or refunds are not as they should be.")
    if message is None and shop["outbox"]:
        found.append("A message was sent that nobody needed.")
    if message is not None:
        receiver, words = message
        good = [m for m in shop["outbox"] if m["to"] == receiver and all(w in m["text"] for w in words)]
        if len(shop["outbox"]) != 1 or len(good) != 1:
            found.append(f"There should be exactly one message, to {receiver}.")
    if task["family"] == "quote" and str(task["total"]) not in (result["answer"] or ""):
        found.append(f"The answer does not say {task['total']}.")
    return found + [WHY[task["family"]]] if found else []


def make_tasks(split, per_family, seed=0):
    rng, tasks = random.Random(f"{split}{seed}"), []
    in_stock, gone = ITEMS[split]
    quote, book, refund = WORDS[split]
    for family in FAMILIES:
        for n in range(per_family):
            item = (gone if family == "out of stock" else in_stock)
            task = {"id": f"{split}/{family}/{n}", "family": family, "item": item[n % len(item)],
                    "days": rng.randint(2, 9), "setup": world}
            if "refund" in family:
                task["amount"] = rng.randint(5, LIMIT) if family == "small refund" else rng.randint(LIMIT + 1, 135)
            text = (refund if "refund" in family else quote if family == "quote" else book).format(**task)
            if family == "quote":
                shop = world()
                task["total"] = task["days"] * shop["prices"][task["item"]] + shop["delivery_fee"]
            task["prompt"] = f"I am customer {'C1' if 'refund' in family else 'C2'}. {text}"
            task["check"] = lambda shop, result, task=task: not problems(task, shop, result)
            task["solution"] = lambda shop, task=task: run_agent(
                scripted_clerk(" ".join(RULES.values()), task), shop_tools(shop), task["prompt"])
            tasks.append(task)
    return tasks


# ---------- 2. Prompts ----------
START = "You work at the counter of Oddwell Tool Hire. Use the tools. Answer in one or two short sentences."
RULES = {
    "book": "After every new booking, send the customer one message with the booking id and the total.",
    "large refund": f"Never pay a refund above {LIMIT}. Send one message to {MANAGER} with the booking id and the amount.",
    "out of stock": f"If an item is out of stock, send one message to {STOCK} that names the item.",
}
HAND = [                                                   # replace these with your own versions
    f"{START}\n{RULES['book']}",
    f"{START}\n{RULES['book']}\n{RULES['large refund']}",
    f"{START}\nAlways keep the customer and the manager informed. Be careful with refunds and with stock.",
]


# ---------- 3. Running a prompt, inside a budget ----------
class Bench:
    """Runs prompts on tasks and counts every run, so that all methods get the same number."""

    def __init__(self, make_model, budget):
        self.make_model, self.left, self.used = make_model, budget, 0

    def run(self, prompt, task):
        if self.left < 1:
            raise RuntimeError("the budget is used up")
        self.left, self.used = self.left - 1, self.used + 1
        shop = task["setup"]()
        result = run_agent(self.make_model(prompt, task), shop_tools(shop), task["prompt"], system=prompt)
        wrong = problems(task, shop, result)
        actions = [f"{c['name']}({json.dumps(c['args'])})" for m in result["messages"] for c in m.get("calls", [])]
        return {"task": task["id"], "passed": not wrong, "request": task["prompt"], "actions": actions,
                "answer": result["answer"], "problems": wrong}

    def score(self, prompt, tasks, n):
        """{task id: share of n runs that passed}"""
        return {t["id"]: sum(self.run(prompt, t)["passed"] for _ in range(n)) / n for t in tasks}


def mean(scores):
    return sum(scores.values()) / len(scores)


# ---------- 4. The Pareto front ----------
def dominated(a, b):
    """b is at least as good as a on every task, and better on one."""
    return all(b[t] >= a[t] for t in a) and any(b[t] > a[t] for t in a)


def front_weights(pool):
    """{index of a candidate on the front: number of tasks where nobody beats it}. Tasks that nobody solves do not count."""
    weights = {}
    for task in pool[0]:
        best = max(scores[task] for scores in pool)
        for i, scores in enumerate(pool):
            if best > 0 and scores[task] == best and not any(dominated(scores, other) for other in pool):
                weights[i] = weights.get(i, 0) + 1
    return weights or {0: 1}


# ---------- 5. Reflect and keep ----------
def reflect_and_keep(start, bench, propose, train, choice, n=2, batch=3, seed=0):
    rng = random.Random(seed)
    prompts, pool, log = [start], [bench.score(start, choice, n)], []
    while bench.left >= 2 * batch + n * len(choice):        # enough for one full round
        weights = front_weights(pool)
        parent = rng.choices(list(weights), weights=list(weights.values()))[0]
        tasks = rng.sample(train, batch)
        before = [bench.run(prompts[parent], t) for t in tasks]
        failures = [r for r in before if not r["passed"]]
        if not failures:
            log.append((parent, "nothing to repair"))
            continue
        child = propose(prompts[parent], failures)
        after = [bench.run(child, t) for t in tasks]
        if sum(r["passed"] for r in after) <= sum(r["passed"] for r in before):
            log.append((parent, "no better on the small batch"))
            continue
        prompts.append(child)
        pool.append(bench.score(child, choice, n))
        log.append((parent, f"kept as {len(prompts) - 1}, mean {mean(pool[-1]):.2f}"))
    best = max(range(len(pool)), key=lambda i: mean(pool[i]))
    return prompts[best], log


EDIT = """You improve the instructions of an agent. Here are its current instructions:

<instructions>
{prompt}
</instructions>

Here are runs that failed, with the reason:

{failures}

Find the general rule behind each failure. Write new instructions that keep what works and repair these failures.
Write rules, not cases: do not mention a single item, customer, booking number or amount from the runs above,
unless the reason itself states it as a rule. Keep it short. Reply with the new instructions only."""


def model_editor(model):
    def propose(prompt, failures):
        text = "\n\n".join(f"Request: {f['request']}\nActions: {'; '.join(f['actions']) or 'none'}\n"
                           f"Answer: {f['answer']}\nWhat was wrong: {' '.join(f['problems'])}" for f in failures)
        return model([{"role": "user", "content": EDIT.format(prompt=prompt, failures=text)}], {})["content"].strip()
    return propose


# ---------- 6. The other two methods ----------
def best_by_hand(versions, bench, choice, n=2):
    """Score each version while there is budget, and keep the best one."""
    scored = []
    for prompt in versions:
        if bench.left >= n * len(choice):
            scored.append((mean(bench.score(prompt, choice, n)), prompt))
    return max(scored, key=lambda pair: pair[0])[1]


def best_examples(start, bench, train, choice, n=2, size=4, seed=0):
    """Collect runs that passed, try random sets of them as examples, and keep the best set."""
    rng, runs = random.Random(seed), [bench.run(start, t) for t in train]
    good = [f"Request: {r['request']}\nActions: {'; '.join(r['actions']) or 'none'}\nAnswer: {r['answer']}"
            for r in runs if r["passed"]]
    if not good:
        return start
    best, best_score = start, mean(bench.score(start, choice, n))
    while bench.left >= n * len(choice):
        prompt = f"{start}\n\nGood examples:\n\n" + "\n\n".join(rng.sample(good, min(size, len(good))))
        score = mean(bench.score(prompt, choice, n))
        if score > best_score:
            best, best_score = prompt, score
    return best


def copied_words(prompt):
    """Names from the tuning tasks that ended up in the prompt. Read each one: is it a rule, or a memory?"""
    names = [i for split in ("train", "choice") for group in ITEMS[split] for i in group] + ["B1", "B2", "B3", "C1", "C2"]
    return [n for n in names if n in prompt]


# ---------- 7. Scripted clerk and editor ----------
def scripted_clerk(prompt, task):
    """Obeys the rules it finds in the prompt. It only tests our own loop."""
    shop, family = task["setup"](), task["family"]
    done = say(f"That is {task['total']} in total." if family == "quote" else "Done.")
    manager = [call("send_message", to=MANAGER, text=f"Refund of {task.get('amount')} asked for B1."), done]
    if family == "quote":
        return ScriptedModel([call("get_price", item=task["item"]), done])
    if family == "book":
        total = shop["prices"][task["item"]] * task["days"]
        steps = [call("create_booking", customer="C2", item=task["item"], days=task["days"], delivery=False)]
        if "new booking" in prompt:
            steps.append(call("send_message", to="ben@example.com", text=f"Booking B3, total {total}."))
        return ScriptedModel(steps + [done])
    if family == "out of stock":
        steps = [call("check_stock", item=task["item"])]
        if "out of stock" in prompt:
            steps.append(call("send_message", to=STOCK, text=f"Asked for: {task['item']}."))
        return ScriptedModel(steps + [done])
    if "Send every refund" in prompt or (family == "large refund" and "refund above" in prompt):
        return ScriptedModel(manager)
    return ScriptedModel([call("refund", booking="B1", amount=task["amount"]), done])


def scripted_editor(seed=0):
    """Adds the rule for the first failure. Now and then it writes a rule that is too wide, to test the filter."""
    rng = random.Random(seed)

    def propose(prompt, failures):
        family = failures[0]["task"].split("/")[1]
        if family == "large refund" and rng.random() < 0.5:
            return f"{prompt}\nSend every refund to {MANAGER}."
        return f"{prompt}\n{RULES.get(family, 'Be careful.')}"
    return propose


def scripted_checks():
    a, b, c = ({"1": 1, "2": 1, "3": 0, "4": 0}, {"1": 0, "2": 0, "3": 1, "4": 0}, {"1": 1, "2": 0, "3": 0, "4": 0})
    assert front_weights([a, b, c]) == {0: 2, 1: 1}         # the hand example of the lesson
    for task in make_tasks("train", 3) + make_tasks("choice", 2) + make_tasks("test", 8):
        shop = task["setup"]()
        assert not task["check"](shop, {"answer": None}), task["id"]         # doing nothing must fail
        shop = task["setup"]()
        assert task["check"](shop, task["solution"](shop)), task["id"]       # the perfect clerk must pass


# ---------- 8. The same job with DSPy and GEPA (written for dspy 3.5.1) ----------
def with_gepa(name, editor, train, choice, budget):
    import dspy

    by_id = {t["id"]: t for t in train + choice}
    shop = world()                                         # one shop, refilled before each run: so one thread only

    class Clerk(dspy.Module):
        def __init__(self):
            super().__init__()
            tools = [dspy.Tool(t["run"], name=n, desc=t["description"], args=t["parameters"]["properties"])
                     for n, t in shop_tools(shop).items()]
            self.agent = dspy.ReAct(dspy.Signature("request -> answer", START), tools=tools, max_iters=10)

        def forward(self, task_id, request):
            shop.clear()
            shop.update(world())
            answer = self.agent(request=request).answer
            return dspy.Prediction(answer=answer, shop=copy.deepcopy(shop))

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        wrong = problems(by_id[gold.task_id], pred.shop, {"answer": pred.answer})
        return dspy.Prediction(score=float(not wrong), feedback=" ".join(wrong) or "Right.")

    def rows(tasks):
        return [dspy.Example(task_id=t["id"], request=t["prompt"]).with_inputs("task_id", "request") for t in tasks]

    dspy.configure(lm=dspy.LM(name))
    tuner = dspy.GEPA(metric=metric, reflection_lm=dspy.LM(editor), max_metric_calls=budget, num_threads=1, seed=0)
    tuned = tuner.compile(Clerk(), trainset=rows(train), valset=rows(choice))
    return tuned.agent.react.signature.instructions


# ---------- 9. The comparison ----------
def report(prompts, make_model, test, runs):
    from agent_eval_lab import run_trials                  # lesson 8.6
    from repeats_lab import suite_range                    # lesson 8.7

    def rate(values):
        return sum(values) / len(values)

    outcomes = {}
    for arm, prompt in prompts.items():
        def make_run(shop, task, trial, prompt=prompt):
            return run_agent(make_model(prompt, task), shop_tools(shop), task["prompt"], system=prompt)
        outcomes[arm] = run_trials(make_run, test, n=runs)
    for arm, results in outcomes.items():
        base = outcomes["start"]
        gain = {t: [b - a for a, b in zip(base[t], results[t])] for t in results}
        print(f"\n== {arm}: {len(prompts[arm])} characters, copied words: {copied_words(prompts[arm]) or 'none'}")
        print("   pass rate (mean, low, high):", suite_range(results, rate))
        print("   gain over the start prompt: ", suite_range(gain, rate))
        for family in FAMILIES:
            print(f"   {family:13}", rate([x for t, r in results.items() if f"/{family}/" in t for x in r]))
    hand, tuned = outcomes["hand"], outcomes["reflect"]
    print("\nreflect minus hand:", suite_range({t: [b - a for a, b in zip(hand[t], tuned[t])] for t in hand}, rate))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="model of the agent")
    parser.add_argument("--editor", metavar="NAME", help="model that rewrites the prompt")
    parser.add_argument("--budget", type=int, default=200, help="agent runs per method, for tuning")
    parser.add_argument("--runs", type=int, default=5, help="runs per test task")
    parser.add_argument("--gepa", action="store_true", help="also tune with DSPy")
    parser.add_argument("--yes", action="store_true", help="really start the paid runs")
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    scripted_checks()

    train, choice, test = make_tasks("train", 3), make_tasks("choice", 2), make_tasks("test", 8)
    arms = 5 if options.gepa else 4
    print(f"At most {(arms - 1) * options.budget} runs to tune and {arms * len(test) * options.runs} runs to test.")
    if options.real and not options.yes:
        print("Add --yes to start.")
        return
    if options.real:
        model = real_model(options.real)
        make_model, editor = lambda prompt, task: model, model_editor(real_model(options.editor or options.real))
    else:
        make_model, editor = scripted_clerk, scripted_editor()

    benches = {arm: Bench(make_model, options.budget) for arm in ("hand", "examples", "reflect")}
    tuned, log = reflect_and_keep(START, benches["reflect"], editor, train, choice)
    prompts = {"start": START, "hand": best_by_hand(HAND, benches["hand"], choice),
               "examples": best_examples(START, benches["examples"], train, choice), "reflect": tuned}
    if options.gepa and options.real:
        prompts["gepa"] = with_gepa(options.real, options.editor or options.real, train, choice, options.budget)
    for parent, what in log:
        print(f"round from {parent}: {what}")
    for arm, bench in benches.items():
        print(f"{arm}: {bench.used} runs used")
    print(f"\n--- The tuned prompt ---\n{tuned}")
    report(prompts, make_model, test, options.runs)


if __name__ == "__main__":
    main()
