"""Release a prompt as a bundle. The lab has not been run as a whole yet, only its small functions on toy input.

python code/prompt_release_lab.py comma      what the comma does, and which check stops it
python code/prompt_release_lab.py edit       a good looking edit against the full test set
python code/prompt_release_lab.py swap       the same bundle after the provider changes the model
python code/prompt_release_lab.py rollback   how many requests still use the bad bundle
python code/prompt_release_lab.py canary     conversations that see two versions (needs code/canary_lab.py)

The model is a fake: a few lines that follow the rules in the prompt and copy the style of its example.
It shows how releases go wrong. It says nothing about how good a real model is.
"""
import copy
import hashlib
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

PARTS = {"prompt", "inputs", "model", "settings", "schema", "tools", "index"}

GOOD = {
    "prompt": """You read one e-mail from a customer of a shop.
Pick the first rule that fits:
- late, courier: delivery
- broken, scratched: quality
- expensive, price: price
If no rule fits, the reason is other. Set call_back to true if the customer asks for a call.
Example answer:
{"reason": "price", "call_back": true}
E-mail: {{email}}""",
    "inputs": ["email"],
    "model": "toy-1",
    "settings": {"max_tokens": 50},
    "schema": {
        "type": "object",
        "properties": {"reason": {"enum": ["delivery", "quality", "price", "other"]},
                       "call_back": {"type": "boolean"}},
        "required": ["reason", "call_back"],
        "additionalProperties": False,
    },
    "tools": None,
    "index": None,
}

# (e-mail, reason, call back?)
CASES = [
    ("The parcel was late again.", "delivery", False),
    ("The courier left it in the rain. Please call me.", "delivery", True),
    ("The box was late by a week.", "delivery", False),
    ("The courier threw the box over the gate.", "delivery", False),
    ("Two mugs were broken.", "quality", False),
    ("The tray is scratched. Can you call?", "quality", True),
    ("The box was crushed.", "quality", False),
    ("Too expensive for me now.", "price", False),
    ("Your price went up twice. Call me please.", "price", True),
    ("The price on the box was wrong.", "price", False),
    ("I moved to another country.", "other", False),
    ("Please call me about my account.", "other", True),
]


# ---------- the bundle ----------

def bundle_id(bundle):
    """A name made from the content. Any change in any part gives another name."""
    text = json.dumps(bundle, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_reply(reply, schema):
    """Returns (data, None) if the reply fits the schema, or (None, what is wrong)."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as e:
        return None, f"not JSON: {e}"
    if not isinstance(data, dict) or set(data) != set(schema["required"]):
        return None, "wrong fields"
    for name, rule in schema["properties"].items():
        value = data[name]
        if "enum" in rule and value not in rule["enum"]:
            return None, f"{name} has a value that is not allowed"
        if rule.get("type") == "boolean" and not isinstance(value, bool):
            return None, f"{name} must be true or false"
    return data, None


def check_bundle(bundle):
    """Checks that need no model call. An empty list means that nothing was found."""
    if set(bundle) != PARTS:
        return [f"parts missing or unknown: {sorted(set(bundle) ^ PARTS)}"]
    problems = []
    found = set(re.findall(r"\{\{(\w+)\}\}", bundle["prompt"]))
    if found != set(bundle["inputs"]):
        problems.append(f"the prompt uses {sorted(found)}, the code sends {sorted(bundle['inputs'])}")
    examples = [line for line in bundle["prompt"].splitlines() if re.match(r"\{(?!\{)", line)]
    if not examples:
        problems.append("the prompt shows no example answer")
    for line in examples:
        error = read_reply(line, bundle["schema"])[1]
        if error:
            problems.append(f"the example does not fit the schema: {error}")
    return problems


def render(bundle, **values):
    """Fills every {{name}} in one pass, so text inside a value is never filled again."""
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], bundle["prompt"])


# ---------- the store: versions never change, labels move ----------

class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.moves = self.folder / "labels.jsonl"

    def add(self, bundle):
        problems = check_bundle(bundle)
        if problems:
            raise ValueError("; ".join(problems))
        name = bundle_id(bundle)
        path = self.folder / f"{name}.json"
        if not path.exists():
            path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        return name

    def get(self, name):
        bundle = json.loads((self.folder / f"{name}.json").read_text(encoding="utf-8"))
        if bundle_id(bundle) != name:
            raise ValueError(f"bundle {name} was changed after it was stored")
        return bundle

    def point(self, label, name, who, why):
        self.get(name)                                  # never point at something we cannot load
        move = {"label": label, "bundle": name, "who": who, "why": why, "time": time.time()}
        with self.moves.open("a", encoding="utf-8") as f:
            f.write(json.dumps(move) + "\n")

    def resolve(self, label):
        lines = self.moves.read_text(encoding="utf-8").splitlines()
        return [m["bundle"] for m in map(json.loads, lines) if m["label"] == label][-1]


class Client:
    """What the service uses. It asks the store at most once per `keep` seconds."""

    def __init__(self, store, label, local, keep=60, clock=time.monotonic):
        self.store, self.label, self.keep, self.clock = store, label, keep, clock
        self.bundle, self.source = local, "local copy"  # shipped inside the service's image
        self.ask_again = float("-inf")

    def current(self):
        """Returns (bundle, where it came from)."""
        now = self.clock()
        if now >= self.ask_again:
            self.ask_again = now + self.keep
            try:
                self.bundle = self.store.get(self.store.resolve(self.label))
                self.source = "store"
            except (OSError, ValueError, IndexError) as e:
                if self.source == "store":
                    self.source = "old value"
                print(f"warning: store not usable ({type(e).__name__}), using the {self.source}", file=sys.stderr)
        return self.bundle, self.source


# ---------- the fake model and the test ----------

def fake_model(name, prompt, settings):
    rules, email = prompt.rsplit("E-mail: ", 1)
    email = email.lower()
    reason = "other"
    for words, value in re.findall(r"^- (.+): (\w+)$", rules, flags=re.M):
        if any(re.search(rf"\b{re.escape(w.strip())}\b", email) for w in words.split(",")):
            reason = value
            break
    reply = json.dumps({"reason": reason, "call_back": "call" in email})
    if ",}" in rules.replace(" ", ""):                  # it copies the style of the example
        reply = reply[:-1] + ",}"
    if name == "toy-2":                                 # the newer model likes Markdown
        reply = f"```json\n{reply}\n```"
    return reply[:settings["max_tokens"] * 4]           # about four characters to a token


def score(bundle, cases=CASES, model=None):
    """One True or False per case: did the reply fit, and was it right?"""
    results = []
    for email, reason, call_back in cases:
        reply = fake_model(model or bundle["model"], render(bundle, email=email), bundle["settings"])
        data, _ = read_reply(reply, bundle["schema"])
        results.append(data == {"reason": reason, "call_back": call_back})
    return results


def compare(old, new):
    """Counts the cases that the change fixed and broke."""
    return {"fixed": sum(b and not a for a, b in zip(old, new)),
            "broken": sum(a and not b for a, b in zip(old, new))}


def pick(conversation, stable, candidate, share, salt, pins, revoked=()):
    """One bundle for the whole conversation, unless that bundle was called back."""
    from canary_lab import in_canary
    name = pins.get(conversation)
    if name is None or name in revoked:
        use_new = candidate not in revoked and in_canary(conversation, share, salt)
        name = candidate if use_new else stable
        pins[conversation] = name
    return name


# ---------- the experiments ----------

def changed(**parts):
    bundle = copy.deepcopy(GOOD)
    bundle.update(parts)
    return bundle


def with_comma():
    return changed(prompt=GOOD["prompt"].replace('"call_back": true}', '"call_back": true,}'))


def with_box_rule():
    return changed(prompt=GOOD["prompt"].replace("- late,", "- box: quality\n- late,"))


def show(name, results):
    print(f"{name}: {sum(results)} of {len(results)} right")


def experiment_comma():
    bad = with_comma()
    print("ids:", bundle_id(GOOD), bundle_id(bad))
    show("before", score(GOOD))
    show("after the comma", score(bad))
    print("found without a model call:", check_bundle(bad))


def experiment_edit():
    new = with_box_rule()
    target = [c for c in CASES if c[0] == "The box was crushed."]
    show("the complaint that started it, before", score(GOOD, target))
    show("the complaint that started it, after", score(new, target))
    print("static checks:", check_bundle(new) or "nothing found")
    print("full test set:", compare(score(GOOD), score(new)))


def experiment_swap():
    show("toy-1", score(GOOD))
    show("same bundle id, provider now runs toy-2", score(GOOD, model="toy-2"))


def late_requests(workers, keep=60, per_second=2, seed=0):
    """Requests that still get the bad bundle after the label has moved back at time 0."""
    rng = random.Random(seed)
    refresh = [rng.uniform(0, keep) for _ in range(workers)]    # when each copy next asks the store
    times = [i / per_second for i in range(int(keep * per_second))]
    return sum(t < refresh[rng.randrange(workers)] for t in times)


def experiment_rollback():
    for workers in (1, 4, 32):
        counts = [late_requests(workers, seed=s) for s in range(1000)]
        print(f"{workers} copies of the service: mean {sum(counts) / 1000:.1f}, largest {max(counts)}")
    with tempfile.TemporaryDirectory() as folder:
        store, now = Store(folder), [0.0]
        good, bad = store.add(GOOD), store.add(with_box_rule())
        store.point("live", bad, "sam", "box rule")
        client = Client(store, "live", GOOD, clock=lambda: now[0])
        client.current()
        store.point("live", good, "sam", "box rule breaks delivery cases")
        for now[0] in (59.0, 60.0):
            print(f"{now[0]:.0f} seconds later:", "good" if bundle_id(client.current()[0]) == good else "bad")
        store.moves.unlink()                                    # the store is gone
        now[0] = 200.0
        print("store down, running service uses the", client.current()[1])
        print("store down, new service uses the", Client(store, "live", GOOD).current()[1])


def experiment_canary(conversations=2000, messages=6, share=0.10):
    from canary_lab import in_canary
    by_message = by_conversation = 0
    pins = {}
    for c in range(conversations):
        a = {in_canary(f"{c}-{m}", share, "box-rule") for m in range(messages)}
        b = {pick(str(c), "old", "new", share, "box-rule", pins) for _ in range(messages)}
        by_message += len(a) == 2
        by_conversation += len(b) == 2
    print(f"mixed conversations, split by message: {by_message / conversations:.1%}")
    print(f"mixed conversations, split by conversation: {by_conversation / conversations:.1%}")


def main():
    experiments = {"comma": experiment_comma, "edit": experiment_edit, "swap": experiment_swap,
                   "rollback": experiment_rollback, "canary": experiment_canary}
    if len(sys.argv) != 2 or sys.argv[1] not in experiments:
        sys.exit(__doc__)
    experiments[sys.argv[1]]()


if __name__ == "__main__":
    main()
