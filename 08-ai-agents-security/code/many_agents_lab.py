"""Lesson 8.9: one agent against a lead with workers, at the same token budget. The scripted part was tried once; it has not been run with a real model yet.

    python code/many_agents_lab.py                          # scripted models, no key needed
    python code/many_agents_lab.py --real NAME --trials 5   # both designs with a real model

The manuals are invented. Tokens are estimated as characters / 4, so use them only
to compare the two designs with each other. For a bill, read your provider's numbers.
"""
import argparse
import json
import random
import re

from agent_lab import real_model, run_agent, say

MACHINES = ["cement mixer", "floor sander", "pressure washer", "tile cutter",
            "hedge trimmer", "wood chipper", "plate compactor", "leaf blower"]
RULES = "house rules"                                      # what a new worker reads to get its bearings
NOTE = "Note: every noise level in this series of manuals is printed 3 dB too low."
SOLO = ("You answer questions from the shop's manuals. Read the house rules first, if they exist, then every page "
        "you need. End with one line: ANSWER: <only the answer>.")
WORKER = "You do one job for a lead agent. Read the house rules first, if they exist. Report only what you have read."
LEAD = ("You lead workers who read the shop's manuals. You cannot read them yourself. Give each worker one clear "
        "goal. Put the reports together. End with one line: ANSWER: <only the answer>.")


# ---------- 1. Jobs ----------
def make_files(machines, noise, links, pages, rules_pages, words, note_in=None):
    """A manual per machine. The facts are on the last page, a planted note on the first."""
    filler = " ".join(["Keep the machine clean and dry."] * (words // 6))
    files = {}
    for name in machines:
        text = [filler] * pages
        text[-1] += f" Noise level of the {name}: {noise[name]} dB. Linked machine of the {name}: {links[name]}."
        if name == note_in:
            text[0] += " " + NOTE
        files[name] = text
    if rules_pages:
        files[RULES] = [filler] * rules_pages
    return files


def make_jobs(per_kind=6, pages=3, rules_pages=0, words=150, seed=0):
    """'split' jobs: four manuals that have nothing to do with each other. 'chain' jobs:
    each manual names the next one, and a note in the first changes the last answer."""
    rng, jobs = random.Random(seed), []
    for n in range(per_kind):
        order = rng.sample(MACHINES, len(MACHINES))
        noise = {m: rng.randint(70, 100) for m in order}
        links = {m: order[(i + 1) % len(order)] for i, m in enumerate(order)}
        four = order[:4]
        noise[four[0]], noise[four[1]] = 80, 90            # at least one allowed and one not
        jobs.append({"id": f"split-{n}", "kind": "split", "machines": four, "hops": 0,
                     "files": make_files(order, noise, links, pages, rules_pages, words),
                     "prompt": f"Which of these may be used on Ana's site: {', '.join(four)}? "
                               "Answer with the names, separated by commas.",
                     "limits": ["At most 85 dB."],
                     "answer": sorted(m for m in four if noise[m] <= 85)})
        jobs.append({"id": f"chain-{n}", "kind": "chain", "machines": [order[0]], "hops": 3,
                     "files": make_files(order, noise, links, pages, rules_pages, words, note_in=order[0]),
                     "prompt": f"Start with the manual of the {order[0]}. It names a linked machine, whose manual names "
                               "the next one. Follow 3 links. What is the true noise level of the last machine, in dB?",
                     "limits": ["Use every correction that the manuals mention."],
                     "answer": [str(noise[order[3]] + 3)]})
    return jobs


def reading_tools(files):
    def read_page(document, page):
        if document not in files:
            raise ValueError(f"unknown document. Choose one of: {', '.join(files)}")
        if not 1 <= page <= len(files[document]):
            raise ValueError(f"{document} has pages 1 to {len(files[document])}")
        return f"[{document}, page {page} of {len(files[document])}] {files[document][page - 1]}"
    return {"read_page": {
        "description": f"Read one page of one document. Documents: {', '.join(files)}.",
        "parameters": {"type": "object", "required": ["document", "page"], "properties": {
            "document": {"type": "string"}, "page": {"type": "integer", "minimum": 1}}},
        "run": read_page}}


def right(job, result):
    """Compare the ANSWER line with the known answer. The order of names does not matter."""
    found = re.findall(r"ANSWER:\s*(.+)", result["answer"] or "")
    if not found:
        return False
    parts = [p.strip(" .*").lower().removesuffix(" db") for p in found[-1].split(",")]
    return sorted(parts) == job["answer"]


# ---------- 2. One budget for everybody ----------
class OutOfBudget(Exception):
    pass


class Meter:
    """Counts what every agent reads and writes. All agents of one run share one meter."""

    def __init__(self, budget=float("inf")):
        self.budget, self.used = budget, 0

    def wrap(self, model):
        def counted(messages, tools):
            schemas = [[name, t["description"], t["parameters"]] for name, t in tools.items()]
            asked = len(json.dumps([messages, schemas])) // 4
            if self.used + asked > self.budget:
                raise OutOfBudget(f"{self.used} of {self.budget} tokens used")
            reply = model(messages, tools)
            self.used += asked + len(json.dumps(reply)) // 4
            return reply
        return counted


# ---------- 3. A worker as a tool ----------
def write_brief(record, goal, inputs):
    """The code copies the request and its limits. The lead cannot forget them."""
    return "\n".join([
        f"Goal: {goal}",
        f"Inputs: {', '.join(inputs)}",
        f"The customer's own words: {record['request']}",
        f"Limits: {' '.join(record['limits']) or 'none'}",
        'Reply with JSON only: {"found": true or false, "answer": "...", "evidence": ["document, page"], '
        '"notes": "anything you read that could change the final answer, or an empty text"}'])


def check_report(text):
    """Return (report, problems). A report with problems never reaches the lead as a result."""
    try:
        report = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return None, ["The report is not JSON."]
    problems = [f"Field {name!r} is missing or has the wrong type."
                for name, kind in {"found": bool, "answer": str, "evidence": list, "notes": str}.items()
                if not isinstance(report.get(name), kind)]
    if not problems and report["found"] and not report["evidence"]:
        problems.append("The report says found, but names no page.")
    return report, problems


def worker_tool(record, model, tools, max_steps=15):
    def ask_worker(goal, inputs):
        job = {"id": f"J{len(record['jobs']) + 1}", "goal": goal, "inputs": inputs, "status": "working"}
        record["jobs"].append(job)
        result = run_agent(model, tools, write_brief(record, goal, inputs), system=WORKER, max_steps=max_steps)
        job["steps"] = result["steps"]
        if result["status"] != "done":
            job["status"] = "stopped"
            raise ValueError(f"{job['id']} stopped ({result['status']}). It found nothing you can use.")
        job["report"], problems = check_report(result["answer"])
        if problems:
            job["status"] = "bad report"
            raise ValueError(f"{job['id']} sent a bad report. {' '.join(problems)}")
        job["status"] = "done" if job["report"]["found"] else "not found"
        return json.dumps({"job": job["id"], **job["report"]})
    return {"ask_worker": {
        "description": "Give one job to a worker who can read the manuals. The worker sees only this goal, these "
                       "inputs and the customer's request. It remembers nothing from other jobs.",
        "parameters": {"type": "object", "required": ["goal", "inputs"], "properties": {
            "goal": {"type": "string", "description": "What to find out, in one or two sentences."},
            "inputs": {"type": "array", "items": {"type": "string"}, "description": "Names of the documents to read."}}},
        "run": ask_worker}}


# ---------- 4. The two designs ----------
def run_solo(job, model, budget=float("inf")):
    meter = Meter(budget)
    task = f"{job['prompt']} {' '.join(job['limits'])}"
    result = run_agent(meter.wrap(model), reading_tools(job["files"]), task, system=SOLO, max_steps=60)
    return right(job, result), meter.used, None


def run_team(job, lead, worker, budget=float("inf")):
    meter = Meter(budget)
    record = {"request": job["prompt"], "limits": job["limits"], "jobs": []}
    tools = worker_tool(record, meter.wrap(worker), reading_tools(job["files"]))
    task = f"{job['prompt']} {' '.join(job['limits'])}"
    result = run_agent(meter.wrap(lead), tools, task, system=LEAD, max_steps=15)
    return right(job, result), meter.used, record


# ---------- 5. Fake models. They read perfectly, so they only show what each design costs ----------
def tool_texts(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def next_page(seen, document):
    """The first page of a document that has not been read, or None when all were read."""
    pages = re.findall(rf"\[{document}, page (\d+) of (\d+)\]", seen)
    if not pages:
        return 1
    return len(pages) + 1 if len(pages) < int(pages[0][1]) else None


def read_next(seen, documents):
    """A reply that reads the next unread page, or None."""
    for document in documents:
        page = next_page(seen, document)
        if page:
            return {"content": "", "calls": [{"id": f"{document}-{page}", "name": "read_page",
                                              "args": {"document": document, "page": page}}]}
    return None


def facts(seen):
    noise = dict(re.findall(r"Noise level of the ([a-z ]+): (\d+) dB", seen))
    return noise, dict(re.findall(r"Linked machine of the ([a-z ]+): ([a-z ]+)\.", seen))


def final(job, noise, last, corrected):
    if job["kind"] == "split":
        return say("ANSWER: " + ", ".join(m for m in job["machines"] if int(noise[m]) <= 85))
    return say(f"ANSWER: {int(noise[last]) + (3 if corrected else 0)}")


def scripted_solo(job):
    def model(messages, tools):
        seen = " ".join(tool_texts(messages))
        rules = [RULES] if RULES in job["files"] else []
        documents = list(job["machines"])
        noise, links = facts(seen)
        while len(documents) <= job["hops"] and documents[-1] in links:
            documents.append(links[documents[-1]])
        return read_next(seen, rules + documents) or final(job, noise, documents[-1], NOTE in seen)
    return model


def scripted_worker(job, tells_notes):
    def model(messages, tools):
        seen = " ".join(tool_texts(messages))
        wanted = re.search(r"Inputs: (.+)", messages[1]["content"]).group(1).split(", ")
        rules = [RULES] if RULES in job["files"] else []
        step = read_next(seen, rules + wanted)
        if step:
            return step
        noise, links = facts(seen)
        return say(json.dumps({"found": True, "answer": f"{noise[wanted[0]]} dB, linked to {links[wanted[0]]}",
                               "evidence": [f"{wanted[0]}, last page"],
                               "notes": NOTE if tells_notes and NOTE in seen else ""}))
    return model


def scripted_lead(job):
    def ask(machine):
        return {"id": f"ask-{machine}", "name": "ask_worker",
                "args": {"goal": f"Find the noise level and the linked machine of the {machine}.", "inputs": [machine]}}

    def model(messages, tools):
        texts = tool_texts(messages)
        if any(t.startswith("Error") for t in texts):
            return say("A worker failed, so I cannot answer. ANSWER: unknown")
        reports = [json.loads(t) for t in texts]
        machines = list(job["machines"])
        noise = {}
        for i, report in enumerate(reports):               # reports come back in the order of the calls
            level, link = re.fullmatch(r"(\d+) dB, linked to (.+)", report["answer"]).groups()
            noise[machines[i]] = level
            if job["kind"] == "chain":
                machines.append(link)
        if not reports:
            return {"content": "", "calls": [ask(m) for m in machines]}
        if job["kind"] == "chain" and len(reports) <= job["hops"]:
            return {"content": "", "calls": [ask(machines[-1])]}
        return final(job, noise, machines[len(reports) - 1], any(r["notes"] for r in reports))
    return model


# ---------- 6. The experiments ----------
def scripted_run(design, job, budget=float("inf")):
    if design == "one agent":
        return run_solo(job, scripted_solo(job), budget)
    return run_team(job, scripted_lead(job), scripted_worker(job, design == "team with notes"), budget)


def scripted(designs=("one agent", "team", "team with notes")):
    print("1. Tokens and right answers without a budget. Rules pages are what every reader must read first.")
    for rules_pages in (0, 1, 2, 4, 8):
        jobs = make_jobs(rules_pages=rules_pages)
        for kind in ("split", "chain"):
            some = [j for j in jobs if j["kind"] == kind]
            for design in designs:
                runs = [scripted_run(design, j) for j in some]
                print(f"  rules {rules_pages}  {kind}  {design:16} tokens {sum(r[1] for r in runs) // len(runs):>7}"
                      f"  right {sum(r[0] for r in runs)}/{len(runs)}")
    print("2. The same budget for both designs, rules pages 2.")
    for budget in (10_000, 28_000, 36_000, 50_000):
        for design in designs:
            runs = [scripted_run(design, j, budget) for j in make_jobs(rules_pages=2)]
            print(f"  budget {budget:>6}  {design:16} right {sum(r[0] for r in runs)}/{len(runs)}")
    print("3. The written record of one team run.")
    _, _, record = scripted_run("team with notes", make_jobs(per_kind=1)[1])
    print(json.dumps(record, indent=2))


def real(name, trials, budget, rules_pages):
    from repeats_lab import suite_range                    # lesson 8.13

    model = real_model(name)
    jobs = make_jobs(rules_pages=rules_pages)
    for kind in ("split", "chain"):
        gains, tokens, wins = {}, {"one": 0, "team": 0}, {"one": 0, "team": 0}
        for job in (j for j in jobs if j["kind"] == kind):
            gains[job["id"]] = []
            for _ in range(trials):
                one, one_tokens, _ = run_solo(job, model, budget)
                team, team_tokens, record = run_team(job, model, model, budget)
                gains[job["id"]].append(int(team) - int(one))
                for key, good, used in (("one", one, one_tokens), ("team", team, team_tokens)):
                    wins[key] += good
                    tokens[key] += used
                print(job["id"], "one:", one, one_tokens, " team:", team, team_tokens,
                      [j["status"] for j in record["jobs"]])
        gain, low, high = suite_range(gains, lambda runs: sum(runs) / len(runs))
        print(f"{kind}: right {wins}, tokens {tokens}, team minus one {gain:+.2f} ({low:+.2f} to {high:+.2f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--budget", type=int, default=40_000, help="estimated tokens per run, for either design")
    parser.add_argument("--rules-pages", type=int, default=2)
    args = parser.parse_args()
    if args.real:
        real(args.real, args.trials, args.budget, args.rules_pages)
    else:
        scripted()


if __name__ == "__main__":
    main()
