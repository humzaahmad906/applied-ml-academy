"""When to search, and when to search again, from lesson 8.13. Not run with a real model yet; the scripted checks were tried once.

python code/search_agent_lab.py                          # scripted: tests our code, no key, no cost
python code/search_agent_lab.py --real NAME              # 16 questions x 5 methods: costs money on a paid service
python code/search_agent_lab.py --real NAME --base-url http://localhost:11434/v1

Needs agent_lab.py (8.2). The real comparison also uses repeats_lab.py (8.7) for its ranges.
"""
import argparse
import json
import logging
import math
import re
from collections import Counter

from agent_lab import ScriptedModel, call, real_model, run_agent, say

BUDGET = 100          # words of handbook text a method may put in front of the model, the same for all
NOT_FOUND = "NOT FOUND"

# ---------- 1. A toy handbook. Every fact is invented ----------
PAGES = {
    "P1": "Deposits. A deposit is taken on every hire and paid back when the item returns clean. Cement mixer 100, "
          "floor sander 80, pressure washer 60, ladder 20.",
    "P2": "Late returns. An item that is not back by 17:00 on the last day is charged one extra day, plus a fixed "
          "charge of 12.",
    "P3": "Pressure washer. For cars, patios and walls. The machine is driven by a Kestrel 4 engine. Hoses are "
          "stored with the machine. Wear goggles.",
    "P4": "Kestrel 4 engine. Fill with SAE 30 oil, 0.6 litres. Check the level before every hire. Never fill a hot "
          "engine.",
    "P5": "SAE 30 oil. We buy it from Harbour Supplies in cans of 5 litres. Keep two cans in the store room.",
    "P6": "Cement mixer. Holds 120 litres. Repairs and breakdowns of this machine are handled by the Northgate "
          "workshop.",
    "P7": "Northgate workshop. Open on weekdays from 7:30 to 16:00. Phone extension 42. Bring the booking number.",
    "P8": "Floor sander. Needs a normal wall socket. Sanding belts are sold at the counter. Between hires the "
          "machine is kept at the Quarry Road store.",
    "P9": "Quarry Road store. Second storage place, ten minutes from the shop. Closed on Wednesday. Ask the driver "
          "for the key.",
    "P10": "Ladder. Aluminium, three parts, reaches 6 metres. Do not use it in strong wind.",
    "P11": "Delivery. One fixed fee per booking, inside the town only. The driver needs a phone number and somebody "
           "at home.",
    "P12": "Cleaning. A dirty cement mixer costs 25 to clean. Other items cost 10. The amount is taken from the "
           "deposit.",
    "P13": "Damage. Normal wear is free. For other damage the customer pays the repair, up to the value of the item.",
    "P14": "Opening hours. The shop is open from 7:00 to 17:00 on weekdays and from 8:00 to 12:00 on Saturday.",
    "P15": "Wood chipper. Engine: Falcon 9. Fill with SAE 40 oil, 1.1 litres. Hired out with a trained operator only.",
    "P16": "Eastfield workshop. Repairs garden machines and the wood chipper. Phone extension 57. Closed in January.",
    "P17": "Delivery driver. Phone extension 31, only between 8:00 and 15:00. The driver does not take bookings.",
    "P18": "Office. Bookings, invoices and lost receipts. Phone extension 10. A new customer needs a card and an "
           "address.",
    "P19": "Hedge cutter. Engine: Falcon 3. Needs two-stroke oil mixed into the fuel. Handled by the Eastfield "
           "workshop.",
    "P20": "Station Road store. Holds scaffolding and spare ladder parts. Closed on Friday. The office has the key.",
    "P21": "Generator. Engine: Kestrel 6. Fill with SAE 40 oil, 0.9 litres. Do not use it in a closed room.",
    "P22": "Breakdowns on site. The customer stops the machine and calls the shop. A replacement comes the same day "
           "when we have one.",
    "P23": "Tile cutter. Fill the water tank before use. Kept in the shop, second shelf. Blades are not included.",
    "P24": "Holidays. The shop is closed on public holidays. A hire over a holiday costs nothing for that day.",
}

# (id, kind, question, pattern of a right answer, pages that are needed)
QUESTIONS = [
    ("sum", "0 pages", "What do 4 days at 30 a day come to, without delivery?", r"\b120\b", []),
    ("hours", "0 pages", "How many hours are 90 minutes?", r"\b1\.5\b|one and a half", []),
    ("days", "0 pages", "How many days is Monday to Friday, counting both? Use a digit.", r"\b5\b", []),
    ("share", "0 pages", "A bill of 60 is split between 3 people. How much does each pay?", r"\b20\b", []),
    ("deposit", "1 page", "How much is the deposit for a floor sander?", r"\b80\b", ["P1"]),
    ("overdue", "1 page", "What fixed amount is added when a customer is overdue?", r"\b12\b", ["P2"]),
    ("reach", "1 page", "How high does the ladder go?", r"\b6\b", ["P10"]),
    ("dirty", "1 page", "What does it cost if the mixer comes back dirty?", r"\b25\b", ["P12"]),
    ("breakdown", "2 pages", "Which phone extension do I call when the cement mixer breaks down?", r"\b42\b", ["P6", "P7"]),
    ("oil", "2 pages", "Which oil does the pressure washer need?", r"SAE ?30", ["P3", "P4"]),
    ("closed", "2 pages", "On which day can nobody fetch the floor sander from its storage place?", r"Wednesday", ["P8", "P9"]),
    ("chipper", "2 pages", "In which month is the workshop that repairs the wood chipper closed, and how much oil "
     "does the chipper take?", r"(?s)(?=.*January)(?=.*1\.1)", ["P15", "P16"]),
    ("saw", "no answer", "How much is the deposit for a chain saw?", None, []),
    ("weight", "no answer", "How heavy is the pressure washer?", None, []),
    ("founder", "no answer", "Who founded Oddwell Tool Hire?", None, []),
    ("mixer-oil", "no answer", "Which oil does the cement mixer need?", None, []),
]


# ---------- 2. A small BM25, the formula of lesson 7.6 ----------
def words(text):
    return re.findall(r"[a-z0-9.]*[a-z0-9]", text.lower())


class SmallBM25:
    def __init__(self, pages, k1=1.2, b=0.75):
        self.pages = {name: Counter(words(text)) for name, text in pages.items()}
        self.k1, self.b = k1, b
        self.average = sum(sum(c.values()) for c in self.pages.values()) / len(pages)
        self.found_in = Counter(w for c in self.pages.values() for w in c)

    def rank(self, query):
        """Page names, best first. Pages without any query word are left out."""
        scores = {}
        for name, counts in self.pages.items():
            norm = self.k1 * (1 - self.b + self.b * sum(counts.values()) / self.average)
            scores[name] = sum(
                math.log(1 + (len(self.pages) - self.found_in[w] + 0.5) / (self.found_in[w] + 0.5))
                * counts[w] * (self.k1 + 1) / (counts[w] + norm) for w in words(query) if counts[w])
        return sorted((n for n in scores if scores[n] > 0), key=lambda n: -scores[n])


# ---------- 3. The search desk: budget, memory, and a stop ----------
class Desk:
    """One per question. Remembers what was asked and shown, and closes when searching stops paying."""

    def __init__(self, pages=PAGES, budget=BUDGET, max_empty=2, check=None):
        self.pages, self.engine, self.check = pages, SmallBM25(pages), check
        self.left, self.max_empty, self.empty = budget, max_empty, 0
        self.queries, self.shown = [], []

    def text(self):
        return "\n".join(f"[{name}] {self.pages[name]}" for name in self.shown)

    def search(self, query, k=2):
        if self.left <= 0 or self.empty >= self.max_empty:
            return f"The search desk is closed. Answer from the pages you have, or write {NOT_FOUND}."
        self.queries.append(query)
        top = self.engine.rank(query)[:k]
        new, full = [], False
        for name in top:
            size = len(self.pages[name].split())
            if name in self.shown:
                continue
            if size > self.left:
                self.left, full = 0, True                  # the next page does not fit: the budget is used up
                break
            self.left -= size
            self.shown.append(name)
            new.append(name)
        if full and not new:
            return f"No room for more pages. Answer from the pages you have, or write {NOT_FOUND}."
        if not new:
            self.empty += 1
            return (f"Nothing new for {query!r}. Queries so far: {self.queries}. Other words for the same thing will "
                    f"not help. Search for another name or fact, or write {NOT_FOUND}.")
        self.empty = 0
        reply = "\n".join(f"[{name}] {self.pages[name]}" for name in new)
        return reply + (f"\n\n{self.check(self.text())}" if self.check else "")

    def toolbox(self):
        return {"search": {
            "description": "Search the shop's handbook by keywords. Returns the two best pages. Use names and nouns, "
                           "one fact per search. If a page names a thing you need to know more about, search for that "
                           "name. Do not use it for sums or general knowledge.",
            "run": lambda query: self.search(query),
            "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                           "properties": {"query": {"type": "string", "description": "A few keywords."}}}}}


# ---------- 4. The check: is this enough? ----------
ENOUGH = """Decide whether the pages hold everything needed to answer the question.
Reply with JSON only: {{"enough": true, "quotes": ["words copied from a page"]}}
or {{"enough": false, "missing": "the one fact to look for next"}}

Pages:
{pages}

Question: {question}"""


def make_check(model, question):
    """Asks the model, but believes a yes only when every quote really stands in the pages."""
    def check(pages):
        text = model([{"role": "user", "content": ENOUGH.format(pages=pages, question=question)}], {})["content"]
        try:
            verdict = json.loads(text[text.find("{"):text.rfind("}") + 1])
        except json.JSONDecodeError:
            verdict = {}
        if not isinstance(verdict, dict):
            verdict = {}
        quotes = verdict.get("quotes")
        if verdict.get("enough") is True and isinstance(quotes, list) and quotes:
            plain = " ".join(words(pages))
            if all(isinstance(q, str) and words(q) and " ".join(words(q)) in plain for q in quotes):
                return "Check: these pages are enough. Answer now."
            return "Check: unclear, a quote is not in the pages. Read them again before you answer."
        return f"Check: not enough yet. Missing: {verdict.get('missing', 'unclear')}"
    return check


# ---------- 5. Five methods, the same budget ----------
RULES = f"""You answer questions of the staff at Oddwell Tool Hire.
Facts about the shop, its items and its rules must come from the handbook pages, never from memory.
You may do sums and use everyday knowledge without a page.
If the pages do not hold a shop fact that you need, write exactly {NOT_FOUND}.
Give the answer in one short sentence."""

NEXT = """Read the pages, then write ONE search query for the fact that is still missing. Use names you found in the
pages. Write only the query.

{pages}

Question: {question}"""


def answer_from(model, desk, question):
    pages = desk.text() or "(no pages)"
    return run_agent(model, {}, f"Handbook pages:\n{pages}\n\nQuestion: {question}", system=RULES)


def no_search(model, desk, question):
    return answer_from(model, desk, question)


def one_search(model, desk, question):
    desk.search(question, k=len(desk.pages))               # fill the whole budget at once
    return answer_from(model, desk, question)


def two_searches(model, desk, question):
    """The fixed way of lesson 7.14: search, read, search. Half of the budget each time."""
    full, desk.left = desk.left, desk.left // 2
    desk.search(question, k=len(desk.pages))
    desk.left = full - sum(len(desk.pages[name].split()) for name in desk.shown)
    query = model([{"role": "user", "content": NEXT.format(pages=desk.text(), question=question)}], {})["content"]
    desk.empty = 0
    desk.search(query.strip(), k=len(desk.pages))
    return answer_from(model, desk, question)


def agent(model, desk, question):
    return run_agent(model, desk.toolbox(), question, system=RULES)


def agent_with_check(model, desk, question):
    desk.check = make_check(model, question)
    return run_agent(model, desk.toolbox(), question, system=RULES)


METHODS = {"no search": no_search, "one search": one_search, "two searches": two_searches,
           "agent": agent, "agent + check": agent_with_check}


# ---------- 6. Grading ----------
def grade(kind, pattern, result):
    """right, wrong, or gave up. For a question without an answer, giving up is right."""
    text = result["answer"] or ""
    if NOT_FOUND in text.upper() or result["status"] != "done":
        return "right" if kind == "no answer" and result["status"] == "done" else "gave up"
    return "right" if pattern and re.search(pattern, text, re.IGNORECASE) else "wrong"


class Meter:
    """Counts model calls and the words the model has to read."""
    def __init__(self, model):
        self.model, self.calls, self.read = model, 0, 0

    def __call__(self, messages, tools):
        self.calls += 1
        self.read += sum(len(m["content"].split()) + len(json.dumps(m.get("calls", ""), default=str).split())
                         for m in messages)
        self.read += sum(len((t["description"] + json.dumps(t["parameters"])).split()) for t in tools.values())
        return self.model(messages, tools)


# ---------- 7. Scripted checks ----------
def scripted_checks():
    """Shows that OUR CODE works. It says nothing about how well a real model searches."""
    # Three searches, each needing a name from the page before.
    desk = Desk()
    result = agent(ScriptedModel([call("search", query="pressure washer engine"),
                                  call("search", query="Kestrel 4 oil"),
                                  call("search", query="SAE 30 oil buy"),
                                  say("From Harbour Supplies.")]),
                   desk, "From whom do we buy the oil for the pressure washer?")
    assert result["status"] == "done" and {"P3", "P4", "P5"} <= set(desk.shown)

    # The same wish in other words: nothing new comes back, and the desk closes.
    desk = Desk()
    texts = [desk.search(q) for q in ("weight pressure washer", "pressure washer weight kg", "how heavy pressure washer",
                                      "pressure washer mass")]
    assert not texts[0].startswith("Nothing new") and "closed" in texts[-1] and len(desk.queries) < 4

    # The budget holds for every method.
    desk = Desk()
    desk.search("the shop item machine", k=len(PAGES))
    assert sum(len(PAGES[name].split()) for name in desk.shown) <= BUDGET

    # The check believes a yes only with a real quote.
    page = f"[P4] {PAGES['P4']}"
    verdicts = [{"enough": True, "quotes": ["SAE 30 oil"]}, {"enough": True, "quotes": ["SAE 50 oil"]},
                {"enough": True}, {"enough": False, "missing": "the engine"}]
    replies = [make_check(ScriptedModel([say(json.dumps(v))]), "Which oil?")(page) for v in verdicts]
    assert replies[0].endswith("Answer now.") and "unclear" in replies[1]
    assert replies[2].startswith("Check: not enough") and "the engine" in replies[3]

    # The fixed two searches share one budget.
    desk = Desk()
    two_searches(ScriptedModel([say("Kestrel 4 oil"), say("SAE 30.")]), desk, "Which oil does the pressure washer need?")
    assert len(desk.queries) == 2 and "P4" in desk.shown
    assert sum(len(PAGES[name].split()) for name in desk.shown) <= BUDGET

    done = {"status": "done"}
    assert grade("no answer", None, {**done, "answer": "NOT FOUND"}) == "right"
    assert grade("no answer", None, {**done, "answer": "It is 40."}) == "wrong"
    assert grade("1 page", r"\b80\b", {**done, "answer": "Not found."}) == "gave up"
    assert grade("1 page", r"\b80\b", {"status": "step_limit", "answer": None}) == "gave up"
    print("All scripted checks passed.")


# ---------- 8. The real comparison ----------
def compare(model, runs):
    from repeats_lab import suite_range                    # whole questions are resampled, see 8.7

    kinds = list(dict.fromkeys(q[1] for q in QUESTIONS))
    for method, answer in METHODS.items():
        print(f"\n{method}")
        for kind in kinds:
            passes, grades, searches, calls, read, complete = {}, Counter(), 0, 0, 0, 0
            for name, _, question, pattern, needed in (q for q in QUESTIONS if q[1] == kind):
                passes[name] = []
                for _ in range(runs):
                    desk, meter = Desk(), Meter(model)
                    try:
                        result = answer(meter, desk, question)
                    except Exception as err:               # a failed call outside run_agent
                        logging.getLogger(__name__).error("%s on %s: %s", method, name, err)
                        result = {"status": "model_error", "answer": None}
                    got = grade(kind, pattern, result)
                    passes[name].append(got == "right")
                    grades[got] += 1
                    searches, calls, read = searches + len(desk.queries), calls + meter.calls, read + meter.read
                    complete += set(needed) <= set(desk.shown)
                    print(f"    {name:10} {got:8} queries {desk.queries} -> {result['answer']}")
            n = len(passes) * runs
            mean, low, high = suite_range(passes, lambda r: sum(r) / len(r))
            print(f"  {kind:10} right {mean:.2f} ({low:.2f} to {high:.2f})  {dict(grades)}  all pages shown "
                  f"{complete}/{n}  per question: {searches / n:.1f} searches, {calls / n:.1f} calls, {read / n:.0f} words read")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    parser.add_argument("--runs", type=int, default=1)
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if options.real:
        compare(real_model(options.real, options.base_url), options.runs)
    else:
        scripted_checks()
