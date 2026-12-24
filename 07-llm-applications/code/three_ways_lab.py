"""Plain model, better prompt, or facts in the prompt? One small task, scored by code.

uv pip install torch transformers numpy
python code/three_ways_lab.py           # small run on the processor: 40 questions
python code/three_ways_lab.py --full    # 100 questions, the whole handbook, longer sums; uses a GPU if you have one

The shop, its tools and every price are invented, so no model can have seen them.
"""
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bm25_lab import BM25
from testing_lab import mcnemar, wilson

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FULL = "--full" in sys.argv
SCREEN = 20                                        # characters that fit on the till screen


# ---------- 1. An invented handbook: 24 pages, 5 facts on each ----------
# (name in the handbook, made-up model name, what a customer might call it)
TOOLS = [
    ("floor sander", "Harrow 40", "machine that smooths wooden boards"),
    ("pressure washer", "Tidemark 7", "jet wash"),
    ("plate compactor", "Boulder 90", "wacker"),
    ("grass trimmer", "Fennec 2", "strimmer"),
    ("cement mixer", "Drumlin 120", "thing that turns concrete"),
    ("wallpaper steamer", "Mistral 5", "gadget that strips old paper off walls"),
    ("dehumidifier", "Drybeck 20", "machine that dries out a damp room"),
    ("scaffold tower", "Heron 6", "tall platform on wheels"),
    ("tile cutter", "Slatewell 3", "saw for bathroom ceramics"),
    ("hedge trimmer", "Privet 55", "electric shears for bushes"),
    ("post hole digger", "Molework 8", "auger for putting up a fence"),
    ("carpet cleaner", "Loomis 12", "shampoo machine for rugs"),
    ("leaf blower", "Gale 33", "garden vacuum"),
    ("log splitter", "Cleaver 9", "machine that chops firewood"),
    ("engine hoist", "Gantry 15", "crane for lifting a motor"),
    ("angle grinder", "Sparrow 11", "disc cutter"),
    ("rotary hammer", "Pecker 4", "SDS drill"),
    ("paint sprayer", "Finch 21", "gun for coating walls fast"),
    ("space heater", "Ember 30", "warm air blower"),
    ("water pump", "Sump 14", "machine that empties a flooded cellar"),
    ("generator", "Volta 25", "portable power supply"),
    ("floor polisher", "Lustre 17", "buffing machine for shiny halls"),
    ("stump grinder", "Rootjack 60", "machine that removes old trees"),
    ("cable detector", "Whisker 1", "gadget that finds hidden wires"),
]
QUESTIONS = {
    "price": "How much does the {} cost for one day?",
    "deposit": "What deposit do we take for the {}?",
    "late": "The {} came back late. What do we charge for each hour?",
    "shelf": "Which shelf is the {} on?",
    "phone": "A customer wants to keep the {} longer. Which extension should they ring?",
}


def make_handbook(seed=0):
    rng, facts, pages = random.Random(seed), [], []
    for kind, model, _ in TOOLS:
        price, late = rng.sample(range(12, 69), 2)
        f = {"price": str(price), "late": str(late), "deposit": str(rng.randrange(80, 300, 5)),
             "shelf": f"{rng.choice('BCDFGHKLMR')}{rng.randrange(300, 1000)}", "phone": str(rng.randrange(3000, 10000))}
        facts.append(f)
        pages.append(f"{kind.capitalize()}, model {model}\n"
                     f"One day costs {f['price']} pounds. We take a deposit of {f['deposit']} pounds and give it back "
                     f"when the tool returns clean. If it comes back late, we charge {f['late']} pounds for each hour. "
                     f"Staff will find it on shelf {f['shelf']}. To keep it longer, the customer must ring extension "
                     f"{f['phone']} before noon.")
    return facts, pages


def make_questions(facts, page_ids, loose=False):
    out = []
    for i in page_ids:
        kind, model, nickname = TOOLS[i]
        for field, text in QUESTIONS.items():
            name = nickname if loose else f"{model} {kind}"
            out.append((i, "At Oddwell Tool Hire: " + text.format(name), facts[i][field]))
    return out


# ---------- 2. The prompts ----------
RULE = (f"You answer staff at the counter of Oddwell Tool Hire. Your reply is shown on a small till screen. "
        f"Write only the value, in at most {SCREEN} characters. No sentence.")
NOT_SURE = " If you were not given the value, write: not sure"
EXAMPLES = ("\n\nExamples of good replies:\n68 pounds\nshelf T204\nextension 2150\nnot sure")
PROMPTS = {"rule": RULE, "rule + not sure": RULE + NOT_SURE, "rule + not sure + examples": RULE + NOT_SURE + EXAMPLES}
PLAIN = "You are a helpful assistant."


def chat(system, question, facts=""):
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{facts}\n\n{question}".strip()}]


# ---------- 3. The model ----------
class LLM:
    def __init__(self, name=MODEL):
        self.device = ("cpu" if not FULL else "cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def ask(self, chats, max_new=80, batch=10):
        """Returns the replies, plus the average number of tokens read and written."""
        replies, read, written = [], 0, 0
        for i in range(0, len(chats), batch):
            x = self.tok.apply_chat_template(chats[i:i + batch], add_generation_prompt=True, tokenize=True,
                                             padding=True, return_dict=True, return_tensors="pt").to(self.device)
            # Always take the most likely token. This model ships with a penalty for repeating words
            # it has already seen, which would punish copying a price from the page. Switch it off.
            y = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0,
                                    temperature=None, top_p=None, top_k=None)[:, x["input_ids"].shape[1]:]
            replies += [t.strip() for t in self.tok.batch_decode(y, skip_special_tokens=True)]
            read += x["attention_mask"].sum().item()
            written += (y != self.tok.pad_token_id).sum().item()
        return replies, read / len(chats), written / len(chats)


# ---------- 4. The checks, kept apart ----------
def values(text):
    """Every number or shelf code in a text: '£45.00 on shelf R417' -> ['45', 'R417']"""
    found = re.findall(r"[A-Z]?\d+(?:\.\d+)?", text.replace(",", ""))
    return [re.sub(r"\.0+$", "", v) for v in found]


def verdict(reply, question, expected):
    """right, made up (states some other value) or no value. Numbers copied from the question do not count."""
    stated = set(values(reply)) - set(values(question))
    return "right" if expected in stated else "made up" if stated else "no value"


def fits(reply):
    return 0 < len(reply) <= SCREEN and "\n" not in reply


def score(replies, questions):
    said = [verdict(r, q, expected) for r, (_, q, expected) in zip(replies, questions)]
    return {"right": [v == "right" for v in said], "made up": [v == "made up" for v in said],
            "no value": [v == "no value" for v in said], "fits": [fits(r) for r in replies]}


def compare(name, old, new):
    gained = sum(n and not o for o, n in zip(old, new))
    lost = sum(o and not n for o, n in zip(old, new))
    print(f"{name:<52} no to yes {gained:>3}, yes to no {lost:>3}, p = {mcnemar(lost, gained):.2g}")


# ---------- 5. Cost ----------
# Dollars, for Qwen3.5 9B on https://www.together.ai/pricing, read on 22 December 2026. Put your own here.
PRICE_IN, PRICE_OUT = 0.17, 0.25                   # per million tokens read and written
GPU_MONTH = 5.49 * 730                             # one H100 of your own, all day, for an average month
SETUP = 5000                                       # an assumption: ten days of work at 500 a day


def per_request(read, written, price_in, price_out):
    """Dollars for one request. Prices are dollars per million tokens."""
    return (read * price_in + written * price_out) / 1e6


def break_even(fixed_per_month, saved_per_request):
    """Requests per month needed before a fixed monthly cost pays for itself."""
    return fixed_per_month / saved_per_request


def main():
    torch.manual_seed(0)
    facts, pages = make_handbook()
    dev = make_questions(facts, range(4))           # 4 pages to choose a prompt on
    test_pages = range(4, 24 if FULL else 12)       # other pages to report on
    final, loose = make_questions(facts, test_pages), make_questions(facts, test_pages, loose=True)
    llm = LLM()
    print(f"{MODEL} on {llm.device}; {len(dev)} questions to choose on, {len(final)} to report on\n")
    print("--- One page of the handbook\n" + pages[4] + "\n")

    print("--- 1. Choose a prompt on the first 4 pages")
    best = None
    for name, system in PROMPTS.items():
        with_page, without = (llm.ask(c)[0] for c in ([chat(system, q, pages[i]) for i, q, _ in dev],
                                                      [chat(system, q) for _, q, _ in dev]))
        a, b = score(with_page, dev), score(without, dev)
        good = sum(x and y for x, y in zip(a["right"], a["fits"])) + sum(x and y for x, y in zip(b["no value"], b["fits"]))
        print(f"{name:<28} with the page: right {sum(a['right'])}, fits {sum(a['fits'])}; "
              f"without: made up {sum(b['made up'])}, no value {sum(b['no value'])}, fits {sum(b['fits'])}"
              f"   -> {good} of {2 * len(dev)} good")
        print("      without the page:", without[:5])
        if best is None or good > best[0]:
            best = (good, name, system)
    better = best[2]
    print(f"chosen: {best[1]}\n")

    print(f"--- 2. {len(final)} new questions")
    engine, book = BM25(dict(enumerate(pages))), "\n\n".join(pages)

    def found(q):
        return engine.search(q, 1)[0][0]

    for name, qs in (("handbook names", final), ("customer's words", loose)):
        print(f"search finds the right page, {name}: {sum(found(q) == i for i, q, _ in qs)} of {len(qs)}")
    runs = {
        "plain question": (final, [chat(PLAIN, q) for _, q, _ in final]),
        "rule only": (final, [chat(RULE, q) for _, q, _ in final]),
        "better prompt": (final, [chat(better, q) for _, q, _ in final]),
        "right page, plain": (final, [chat(PLAIN, q, pages[i]) for i, q, _ in final]),
        "searched page + better prompt": (final, [chat(better, q, pages[found(q)]) for _, q, _ in final]),
        "searched, customer's words": (loose, [chat(better, q, pages[found(q)]) for _, q, _ in loose]),
    }
    if FULL:
        runs["whole handbook + better prompt"] = (final, [chat(better, q, book) for _, q, _ in final])
    got = {}
    print(f"{'':<32}{'right':>6} {'range':>12} {'made up':>8} {'no value':>9} {'fits':>6} {'range':>12} {'read':>6} {'written':>8}")
    for name, (qs, chats) in runs.items():
        replies, read, written = llm.ask(chats, batch=5 if "whole" in name else 10)
        got[name] = g = score(replies, qs) | dict(replies=replies, read=read, written=written)
        span = ["{:.0%} to {:.0%}".format(*wilson(sum(g[k]), len(qs))) for k in ("right", "fits")]
        print(f"{name:<32}{sum(g['right']):>6} {span[0]:>12} {sum(g['made up']):>8} {sum(g['no value']):>9} "
              f"{sum(g['fits']):>6} {span[1]:>12} {read:>6.0f} {written:>8.1f}")

    print("\n--- 3. What changed, question by question")
    plain, rule, prompt, page, both = (got[k] for k in list(runs)[:5])
    compare("RIGHT:   plain -> better prompt", plain["right"], prompt["right"])
    compare("RIGHT:   plain -> right page", plain["right"], page["right"])
    compare("RIGHT:   better prompt -> with the page too", prompt["right"], both["right"])
    compare("FITS:    plain -> better prompt", plain["fits"], prompt["fits"])
    compare("FITS:    plain -> right page", plain["fits"], page["fits"])
    compare("FITS:    right page -> with the better prompt too", page["fits"], both["fits"])
    compare("MADE UP: plain -> rule only", plain["made up"], rule["made up"])
    compare("MADE UP: rule only -> better prompt", rule["made up"], prompt["made up"])

    print("\n--- 4. The same questions, every way")
    for k in range(5):
        print(f"\n{final[k][1]}  (answer: {final[k][2]})")
        for name, g in got.items():
            print(f"   [{name}] {g['replies'][k]!r}")

    print("\n--- 5. Cost in dollars")
    c = per_request(2000, 50, PRICE_IN, PRICE_OUT)
    print(f"long prompt, 2,000 tokens in and 50 out: {c:.7f} a request")
    print(f"a GPU of your own: {GPU_MONTH:,.2f} a month, the same as {break_even(GPU_MONTH, c) / 1e6:.1f} million requests")
    for n in (5e6, 20e6):
        gain = n * c - GPU_MONTH
        after = f"pays back {SETUP:,} of setup in {SETUP / gain:.1f} months" if gain > 0 else "never pays back"
        print(f"   {n / 1e6:.0f} million a month: long prompt {n * c:,.2f}, own GPU {GPU_MONTH:,.2f}: {after}")
    ids = llm.tok.apply_chat_template([chat(better, q, book) for _, q, _ in final], add_generation_prompt=True,
                                      tokenize=True, return_dict=True)["input_ids"]
    sizes = {"one page found by search": both["read"], "whole handbook": sum(map(len, ids)) / len(ids)}
    print(f"{'requests a month':<34}{'tokens in':>10}" + "".join(f"{n:>14,}" for n in (3_000, 300_000, 30_000_000)))
    for name, read in sizes.items():
        c = per_request(read, both["written"], PRICE_IN, PRICE_OUT)
        print(f"{name:<34}{read:>10,.0f}" + "".join(f"{n * c:>14,.2f}" for n in (3_000, 300_000, 30_000_000)))

    print("\n--- 6. A bill: the facts are there, and the sum is the problem")
    rng, bills = random.Random(1), []
    for _ in range(50 if FULL else 30):
        i, j = rng.sample(range(4, 24), 2)
        m, n = rng.sample(range(2, 10), 2)
        name = [f"{TOOLS[k][1]} {TOOLS[k][0]}" for k in (i, j)]
        text = (f"A customer hires the {name[0]} for {m} days and the {name[1]} for {n} days. "
                f"Add both deposits. What is the total in pounds?")
        total = sum(int(facts[k]["price"]) * days + int(facts[k]["deposit"]) for k, days in ((i, m), (j, n)))
        bills.append((pages[i] + "\n\n" + pages[j], text, str(total)))
    ways = [("answer straight away", "Reply with the total only.", 20)]
    if FULL:
        ways.append(("work it out in steps", "Work it out step by step. End with a line that says Total: and the number.", 400))
    for name, system, limit in ways:
        replies, _, written = llm.ask([chat(system, q, p) for p, q, _ in bills], max_new=limit)
        right = sum(values(r)[-1:] == [t] for r, (_, _, t) in zip(replies, bills))
        print(f"{name}: right {right} of {len(bills)} ({'{:.0%} to {:.0%}'.format(*wilson(right, len(bills)))}), "
              f"{written:.0f} tokens written")
        for r, (_, q, t) in list(zip(replies, bills))[:3]:
            print(f"   {q} (answer: {t})\n      {r!r}")


if __name__ == "__main__":
    main()
