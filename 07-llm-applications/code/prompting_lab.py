"""NOT RUN YET with a real model. Build prompts from parts, run each on the same messages, compare them in pairs.

python code/prompting_lab.py maths            # the hand sums of the lesson, no model needed
python code/prompting_lab.py leaks            # are any messages in two sets? no model needed
python code/prompting_lab.py show rules       # print one full prompt, no model needed
python code/prompting_lab.py dev --toy        # test the harness with keyword rules in place of a model
python code/prompting_lab.py dev              # every variant on the development messages (3 GB model)
python code/prompting_lab.py order            # the same examples in five different orders
python code/prompting_lab.py final rules      # one chosen variant against "plain", once, on the final messages

uv pip install torch transformers numpy

All messages are invented. Each one was written separately, so each counts as one piece of evidence.
"""
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from testing_lab import mcnemar, wilson

SAVED = Path(__file__).parent / "results" / "prompting"
LABELS = ["booking", "return", "fault", "bill", "other"]
VOTES = 5

# ---------- 1. The messages ----------
POOL = [        # the only place worked examples may come from
    ("What would the tile cutter cost me for a weekend?", "booking"),
    ("Put my name on a carpet cleaner for Thursday.", "booking"),
    ("Can I hang on to the ladder until Monday?", "return"),
    ("Nobody was at the desk, so I left the sander by your side door.", "return"),
    ("The pump hums but no water comes out. I paid for three days!", "fault"),
    ("There is a crack in the mixer's drum.", "fault"),
    ("My deposit never came back.", "bill"),
    ("Why does my card show two payments to you?", "bill"),
    ("Do you have parking outside?", "other"),
    ("Your colleague was very kind today, thank you.", "other"),
]
DEV = [
    ("Is a hedge trimmer free on the 12th?", "booking"),
    ("How much is the floor sander per day?", "booking"),
    ("I'd like the same drill I had in spring, from Friday.", "booking"),
    ("Need something to cut paving slabs, two days, what have you got?", "booking"),
    ("If I take the mixer for a week, is there a discount?", "booking"),
    ("My own sander broke. Can I get one of yours tomorrow?", "booking"),
    ("Please hold a water pump for me, the cellar is wet.", "booking"),
    ("Do I pay a deposit if I reserve the generator online?", "booking"),
    ("Running late with the trimmer, is 6 o'clock okay?", "return"),
    ("Can your van pick up the mixer? We are finished with it.", "return"),
    ("I need two more days with the carpet cleaner.", "return"),
    ("Finished early. If I bring the drill today, do I get money back?", "return"),
    ("Where do I drop the generator off on a Sunday?", "return"),
    ("The job is taking longer, so the pump stays with me till the 9th.", "return"),
    ("Do I have to wash the mixer before it comes back to you?", "return"),
    ("I put the ladder back on your rack this morning, just so you know.", "return"),
    ("The sander stopped after ten minutes. Do I still have to pay?", "fault"),
    ("Smoke is coming out of the generator.", "fault"),
    ("Tile cutter leaves ragged edges, the blade must be worn out.", "fault"),
    ("I can't get the hedge trimmer to start, tried everything in the leaflet.", "fault"),
    ("The plug on this carpet cleaner is loose and it sparks.", "fault"),
    ("One leg of the ladder wobbles. Can you swap it?", "fault"),
    ("Drill won't hold a bit any more.", "fault"),
    ("Picked up the pump an hour ago and it already leaks oil.", "fault"),
    ("You took 40 pounds twice.", "bill"),
    ("I need an invoice with our company name on it.", "bill"),
    ("The receipt says four days but I had it for three.", "bill"),
    ("When will I see my refund?", "bill"),
    ("There's a late charge on here and I was on time.", "bill"),
    ("Can you send last month's receipt again?", "bill"),
    ("I was promised 10 percent off and it isn't on the total.", "bill"),
    ("What is the 18 pounds on my statement for?", "bill"),
    ("Are you hiring staff for the summer?", "other"),
    ("What time do you close on Saturdays?", "other"),
    ("I think I left my gloves on your counter.", "other"),
    ("Do you sell screws as well?", "other"),
    ("Please take me off your newsletter.", "other"),
    ("Is the shop still on Mill Lane?", "other"),
    ("Can someone teach me how to lay tiles?", "other"),
    ("We're a school and would love to visit your workshop.", "other"),
]
FINAL = [       # do not read this list while you write prompts
    ("Any chance of a jackhammer next Tuesday?", "booking"),
    ("Price for the big ladder, five days?", "booking"),
    ("Could my sister collect a drill in my name tonight?", "booking"),
    ("We want to rent two pumps for the festival.", "booking"),
    ("What do I need to bring to hire a generator?", "booking"),
    ("I'm after a sander that works on stairs. Got one for the weekend?", "booking"),
    ("The mixer I bought elsewhere is useless. What do yours cost?", "booking"),
    ("Change my reservation from the small trimmer to the large one, please.", "booking"),
    ("Is it fine if my neighbour hands in the tile cutter for me?", "return"),
    ("Rain stopped us. May we keep the pump over the weekend?", "return"),
    ("I'm outside with the generator and the gate is locked.", "return"),
    ("Collect the carpet cleaner whenever you like, it's in the porch.", "return"),
    ("What happens if the drill comes in a day late?", "return"),
    ("Should the tank be full when I hand over the trimmer?", "return"),
    ("I'd rather end the hire now than on Friday.", "return"),
    ("Forgot to bring the ladder's strap with it, I'll drop it in tomorrow.", "return"),
    ("The mixer turns the wrong way.", "fault"),
    ("Paid 60 pounds for a trimmer that dies every five minutes.", "fault"),
    ("Is the drill supposed to get this hot? It smells burnt.", "fault"),
    ("Your sander scratched my floor because a screw was sticking out.", "fault"),
    ("The generator cuts out when I plug in the kettle.", "fault"),
    ("Carpet cleaner sprays but doesn't suck anything up.", "fault"),
    ("The safety guard fell off the tile cutter.", "fault"),
    ("I can't bring it back, the pump is stuck and won't switch off.", "fault"),
    ("I returned everything last week and you still charged me yesterday.", "bill"),
    ("My accountant wants the tax number on the bill.", "bill"),
    ("The amount on my card is higher than you said.", "bill"),
    ("Did my bank transfer arrive?", "bill"),
    ("I cancelled, so why was money taken?", "bill"),
    ("Can I have one bill for all three hires in May?", "bill"),
    ("You kept my 100 pounds even though the mixer was clean.", "bill"),
    ("I'd like to pay what I owe by phone.", "bill"),
    ("Is there a bus stop near you?", "other"),
    ("Do you buy used tools?", "other"),
    ("Who is the owner? I write for the local paper.", "other"),
    ("Are dogs allowed in the shop?", "other"),
    ("Your website is down.", "other"),
    ("Can you recommend a good plumber?", "other"),
    ("Will you be open on New Year's Day?", "other"),
    ("Would you sponsor our football team?", "other"),
]

# ---------- 2. The parts of a prompt ----------
TASK = "You sort messages sent to a tool hire shop. Give each message one label: " + ", ".join(LABELS) + "."
RULES = """Label by what the customer wants us to do now, not by every subject they mention.
Go down this list and stop at the first line that fits:
1. fault: one of our tools, now with the customer, is broken or unsafe. This wins even if they also mention money.
2. bill: money already charged, a refund, an invoice or a receipt.
3. return: bringing a tool back, having it collected, or keeping it longer.
4. booking: hiring a tool, including questions about its price before the hire.
5. other: everything else."""
ANSWER = "End with one line in exactly this form:\nAnswer: <label>"
REASON = "First write one or two short sentences: what does the customer want us to do now? Then give the label."
RESTATE = "Write one sentence that says what the customer wants the tool hire shop to do now. Do not answer the customer."

# Each variant differs from an earlier one in one part, so that a change in the score has one possible cause.
VARIANTS = {
    "plain": {},
    "rules": dict(rules=True),
    "examples": dict(examples=True),
    "rules+examples": dict(rules=True, examples=True),
    "rules+reason": dict(rules=True, reason=True),
    "rules+split": dict(rules=True, split=True),
    "rules+reason+vote": dict(rules=True, reason=True, vote=True),
}


def build(message, rules=False, examples=False, reason=False, order=0, **_):
    """The chat for one message: fixed parts first, the message last."""
    parts = [TASK] + [RULES] * rules + [REASON] * reason + [ANSWER]
    chat = [{"role": "system", "content": "\n\n".join(parts)}]
    if examples:
        for text, label in random.Random(order).sample(POOL, len(POOL)):
            chat += [{"role": "user", "content": wrap(text)}, {"role": "assistant", "content": f"Answer: {label}"}]
    return chat + [{"role": "user", "content": wrap(message)}]


def wrap(message):
    return f"<message>\n{message}\n</message>"


def fingerprint(variant):
    """A short code that changes when any part of the prompt changes. Save it next to every score."""
    text = json.dumps([build("", **variant), variant, RESTATE, VOTES], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


# ---------- 3. Running a variant ----------
# A model is any function: model(list of chats, temperature) -> list of replies.
def local_model():
    from structured_output_lab import Model
    m = Model()
    return lambda chats, temperature=0: m.ask(chats, temperature=temperature, max_new=200)[0]


def toy_model(chats, temperature=0):
    """Keyword rules that ignore the prompt, except for one rule. It tests the harness and says nothing about LLMs."""
    out = []
    for chat in chats:
        text, rules = chat[-1]["content"].lower(), RULES in chat[0]["content"]
        words = [("bill", "pay|pound|refund|receipt|invoice"), ("fault", "broke|stopped|leak|smoke|loose|won't"),
                 ("return", "back|drop|longer|more days"), ("booking", "hire|reserve|how much|free|need")]
        if rules:
            words[0], words[1] = words[1], words[0]
        out.append("Answer: " + next((label for label, w in words if re.search(w, text)), "other"))
    return out


def read_label(reply):
    """The last 'Answer: label' in the reply, or None. None counts as wrong."""
    found = re.findall(r"answer:\W*(\w+)", reply, re.I)
    return found[-1].lower() if found and found[-1].lower() in LABELS else None


def majority(labels):
    """The most common label. A tie, or no readable answer, gives None: send it to a person."""
    top = Counter(x for x in labels if x).most_common(2)
    return None if not top or (len(top) == 2 and top[0][1] == top[1][1]) else top[0][0]


def run(model, variant, messages):
    texts = [text for text, _ in messages]
    if variant.get("split"):
        wants = model([[{"role": "system", "content": RESTATE}, {"role": "user", "content": wrap(t)}] for t in texts])
        texts = [f"{t}\n\nWhat the customer wants, in short: {w.strip()}" for t, w in zip(texts, wants)]
    chats = [build(t, **variant) for t in texts]
    if not variant.get("vote"):
        replies = model(chats)
        return [read_label(r) for r in replies], replies
    rounds = [model(chats, temperature=0.7) for _ in range(VOTES)]
    replies = [list(r) for r in zip(*rounds)]
    return [majority([read_label(r) for r in rs]) for rs in replies], replies


# ---------- 4. Comparing ----------
def compare(old, new, truth):
    """Fixed and broken messages, and the paired test of lesson 7.5."""
    fixed = [i for i, t in enumerate(truth) if old[i] != t and new[i] == t]
    broke = [i for i, t in enumerate(truth) if old[i] == t and new[i] != t]
    return fixed, broke, mcnemar(len(broke), len(fixed))


def report(name, labels, truth):
    good, n = sum(a == t for a, t in zip(labels, truth)), len(truth)
    low, high = wilson(good, n)
    print(f"\n{name}: {good} of {n} right ({low:.0%} to {high:.0%}), {labels.count(None)} without a label")
    print("   right for each label:", {k: sum(a == t == k for a, t in zip(labels, truth)) for k in LABELS})


def show_changes(old, new, messages, bar):
    fixed, broke, p = compare(old, new, [t for _, t in messages])
    print(f"   against plain: fixed {len(fixed)}, broke {len(broke)}, p = {p:.4f}, needs p below {bar:.4f}")
    for word, rows in (("fixed", fixed), ("broke", broke)):
        for i in rows:
            print(f"      {word}: {messages[i][0]}  (right: {messages[i][1]}, before: {old[i]}, now: {new[i]})")


def save(name, data):
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(data, indent=1))


def dev(model):
    """All variants on the development messages. The bar is stricter because we try several."""
    truth, bar, base = [t for _, t in DEV], 0.05 / (len(VARIANTS) - 1), None
    for name, variant in VARIANTS.items():
        labels, replies = run(model, variant, DEV)
        report(f"{name} [{fingerprint(variant)}]", labels, truth)
        if model is not toy_model:
            save(f"dev-{name}-{fingerprint(variant)}", dict(labels=labels, replies=replies))
        if base is None:
            base = labels
        else:
            show_changes(base, labels, DEV, bar)
    print(f"\n{len(VARIANTS) - 1} variants tried. The best score is partly luck. Run one of them, once, with 'final'.")


def order(model):
    truth = [t for _, t in DEV]
    for seed in range(5):
        labels, _ = run(model, dict(rules=True, examples=True, order=seed), DEV)
        report(f"order {seed}", labels, truth)


def final(model, name):
    """The chosen variant against plain, once. One comparison was planned, so the normal bar of 0.05 applies."""
    path = SAVED / "final.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the final messages were used. Write new ones before you test again.")
    truth, out = [t for _, t in FINAL], {}
    for key in ("plain", name):
        labels, replies = run(model, VARIANTS[key], FINAL)
        out[key] = dict(fingerprint=fingerprint(VARIANTS[key]), labels=labels, replies=replies)
        report(key, labels, truth)
    save("final", out)
    show_changes(out["plain"]["labels"], out[name]["labels"], FINAL, 0.05)


# ---------- 5. No model needed ----------
def vote_right(p, n):
    """Chance that more than half of n independent answers are right, if each is right with chance p. n is odd."""
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def maths():
    for p in (0.7, 0.4):
        print(f"each answer right {p:.0%}:", {n: round(vote_right(p, n), 3) for n in (1, 3, 5)})
    print("half the messages at 100%, half at 40%, 3 votes:", round((1 + vote_right(0.4, 3)) / 2, 3))
    for fixed, broke in ((1, 3), (5, 0), (6, 0), (7, 0), (8, 0), (8, 1)):
        print(f"fixed {fixed}, broke {broke}: p = {mcnemar(broke, fixed):.4f}")


def leaks():
    """The closest pair of messages between each two sets, by shared words."""
    words = {name: [(t, set(re.findall(r"[a-z']+", t.lower()))) for t, _ in rows]
             for name, rows in (("pool", POOL), ("dev", DEV), ("final", FINAL))}
    for a, b in (("pool", "dev"), ("pool", "final"), ("dev", "final")):
        share, x, y = max((len(u & v) / len(u | v), s, t) for s, u in words[a] for t, v in words[b])
        print(f"{a} and {b}: {share:.0%} of words shared\n   {x}\n   {y}")


def main():
    args = [a for a in sys.argv[1:] if a != "--toy"]
    command, name = (args + ["", ""])[:2]
    if command == "maths":
        maths()
    elif command == "leaks":
        leaks()
    elif command in ("show", "final") and name not in VARIANTS:
        raise SystemExit(f"choose one of: {', '.join(VARIANTS)}")
    elif command == "show":
        for part in build("(the customer's message)", **VARIANTS[name]):
            print(f"[{part['role']}]\n{part['content']}\n")
    elif command == "final" and "--toy" in sys.argv:
        raise SystemExit("the final messages are not for the toy model")
    elif command in ("dev", "order", "final"):
        model = toy_model if "--toy" in sys.argv else local_model()
        {"dev": lambda: dev(model), "order": lambda: order(model), "final": lambda: final(model, name)}[command]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
