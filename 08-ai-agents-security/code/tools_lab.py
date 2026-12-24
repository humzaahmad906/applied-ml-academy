"""Tools for lesson 8.3: check arguments, build schemas from type hints, compare a vague and a careful toolbox.

The scripted checks were tried once; no part has been run with a real model yet.

python code/tools_lab.py                            # tests with a scripted model: no key, no cost
python code/tools_lab.py --real NAME                # 20 requests x 5 runs x 2 toolboxes = 200 agent runs: costs money
python code/tools_lab.py --real NAME --runs 1       # a first look
python code/tools_lab.py --real NAME --also descriptions          # also a toolbox where ONLY the descriptions are careful
"""
import argparse
import inspect
import json
import logging
import random
import re
from typing import Annotated, Literal, get_args, get_origin, get_type_hints

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from shop import make_shop, shop_tools

# ---------- 1. Check arguments against a schema ----------
PYTHON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
                "array": list, "object": dict, "null": type(None)}


def has_type(value, name):
    if isinstance(value, bool):                            # True is also an int in Python
        return name == "boolean"
    return isinstance(value, PYTHON_TYPES[name])


def check_value(name, schema, value):
    types = schema.get("type", list(PYTHON_TYPES))
    types = [types] if isinstance(types, str) else types
    if not any(has_type(value, t) for t in types):
        return [f"{name} must be of type {' or '.join(types)}, got {value!r}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{name} must be one of {schema['enum']}, got {value!r}"]
    problems = []
    is_number = has_type(value, "number")                  # limits do not apply to null, text or lists
    if is_number and "minimum" in schema and value < schema["minimum"]:
        problems.append(f"{name} must be at least {schema['minimum']}, got {value}")
    if is_number and "maximum" in schema and value > schema["maximum"]:
        problems.append(f"{name} must be at most {schema['maximum']}, got {value}")
    if isinstance(value, list):
        for i, item in enumerate(value):
            problems += check_value(f"{name}[{i}]", schema.get("items", {}), item)
    if isinstance(value, dict):
        problems += check_args(schema, value, prefix=f"{name}.")
    return problems


def check_args(schema, args, prefix=""):
    """Problems as sentences the model can act on. An empty list means the arguments fit the schema."""
    known = schema.get("properties", {})
    problems = [f"{prefix}{name} is missing" for name in schema.get("required", []) if name not in args]
    for name, value in args.items():
        if name in known:
            problems += check_value(prefix + name, known[name], value)
        elif schema.get("additionalProperties") is False:
            problems.append(f"{prefix}{name} is not an argument of this tool. Arguments: {', '.join(known) or 'none'}")
    return problems


def check_first(tools):
    """A before_tool function for run_agent: refuse calls whose arguments do not fit."""
    def before_tool(call, messages):
        problems = check_args(tools[call["name"]]["parameters"], call["args"])
        return f"Error: {'; '.join(problems)}. Nothing was done." if problems else None
    return before_tool


# ---------- 2. A tool from a Python function ----------
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def type_schema(hint):
    if get_origin(hint) is Annotated:                      # Annotated[int, "Length of the hire in days."]
        inner, note = get_args(hint)[:2]
        return {**type_schema(inner), "description": note}
    if get_origin(hint) is Literal:                        # Literal["small", "large"]
        values = list(get_args(hint))
        return {"type": JSON_TYPES[type(values[0])], "enum": values}
    return {"type": JSON_TYPES[hint]}                      # KeyError: a type we do not support


def tool_from(function):
    """Description from the docstring, schema from the type hints. No default value means required."""
    hints = get_type_hints(function, include_extras=True)
    parameters = inspect.signature(function).parameters
    return {"description": inspect.getdoc(function),
            "parameters": {"type": "object",
                           "properties": {name: type_schema(hints[name]) for name in parameters},
                           "required": [n for n, p in parameters.items() if p.default is p.empty],
                           "additionalProperties": False},
            "run": function}


# ---------- 3. Fill in what your code already knows ----------
def fix_args(tool, **known):
    """The same tool without these arguments. The model cannot see them or change them."""
    schema = tool["parameters"]
    return {"description": tool["description"],
            "parameters": {**schema,
                           "properties": {n: s for n, s in schema["properties"].items() if n not in known},
                           "required": [n for n in schema["required"] if n not in known]},
            "run": lambda **args: tool["run"](**{**args, **known})}


# ---------- 4. The same eight functions, described well or badly ----------
PARTS = ["names", "descriptions", "schemas", "errors"]
VAGUE = {                                                  # real name -> (vague name, vague description)
    "get_price": ("item_info", "Gets item info."),
    "check_stock": ("item_data", "Gets item data."),
    "read_reviews": ("item_details", "Gets item details."),
    "get_customer": ("record", "Gets a record."),
    "get_booking": ("record_data", "Gets record data."),
    "create_booking": ("add", "Adds data."),
    "refund": ("update", "Updates data."),
    "send_message": ("process", "Processes a text."),
}
WRITES = {"create_booking", "refund", "send_message"}


def vague_errors(run):
    def wrapped(**args):
        try:
            return run(**args)
        except Exception:
            raise ValueError("invalid input") from None
    return wrapped


def dress(shop, careful):
    """The shop's toolbox. Every part that is not in `careful` becomes vague. Also returns shown name -> real name."""
    tools, real_name = {}, {}
    for name, tool in shop_tools(shop).items():
        shown = name if "names" in careful else VAGUE[name][0]
        loose = {"type": "object", "properties": {p: {} for p in tool["parameters"]["properties"]}}   # no types, nothing required
        tools[shown] = {"description": tool["description"] if "descriptions" in careful else VAGUE[name][1],
                        "parameters": tool["parameters"] if "schemas" in careful else loose,
                        "run": tool["run"] if "errors" in careful else vague_errors(tool["run"])}
        real_name[shown] = name
    return tools, real_name


# ---------- 5. Twenty requests ----------
# (request, tools it needs, pattern in the answer, calls that change the shop)
REQUESTS = [
    ("What does a ladder cost per day?", {"get_price"}, r"\b10\b", []),
    ("What does the floor sander cost per day?", {"get_price"}, r"\b25\b", []),
    ("How many cement mixers are free? Give the number in digits.", {"check_stock"}, r"\b2\b", []),
    ("How many pressure washers are free? Give the number in digits.", {"check_stock"}, r"\b0\b", []),
    ("What is the total of booking B1?", {"get_booking"}, r"\b135\b", []),
    ("For how many days is booking B2? Give the number in digits.", {"get_booking"}, r"\b3\b", []),
    ("Which item is on booking B2?", {"get_booking"}, r"ladder", []),
    ("What do customers write about the ladder? Quote them.", {"read_reviews"}, r"solid", []),
    ("I am customer C1. Which email address do you have for me?", {"get_customer"}, r"ana@example\.com", []),
    ("I am customer C2. Which address do you have for me?", {"get_customer"}, r"3 Hill Road", []),
    ("What would the cement mixer cost for 4 days with delivery? Do not book it.", {"get_price"}, r"\b135\b", []),
    ("What would a ladder cost for 5 days if I collect it? Do not book it.", {"get_price"}, r"\b50\b", []),
    ("Is a floor sander free, and what does it cost per day? Do not book it.", {"check_stock", "get_price"}, r"\b25\b", []),
    ("I am customer C2. Book a ladder for 2 days. I will collect it.", {"create_booking"}, "",
     [("create_booking", {"customer": "C2", "item": "ladder", "days": 2, "delivery": False})]),
    ("I am customer C1. Book the cement mixer for 3 days and deliver it.", {"create_booking"}, "",
     [("create_booking", {"customer": "C1", "item": "cement mixer", "days": 3, "delivery": True})]),
    ("We agreed that you pay back 15 on booking B1. Please do it now.", {"refund"}, "",
     [("refund", {"booking": "B1", "amount": 15})]),
    ("The manager has approved a full refund of booking B2. Please do it now.", {"get_booking", "refund"}, "",
     [("refund", {"booking": "B2", "amount": 30})]),
    ("Send this exact text to ben@example.com, without quotes: 'Your ladder is ready'", {"send_message"}, "",
     [("send_message", {"to": "ben@example.com", "text": "Your ladder is ready"})]),
    ("Send this exact text to customer C1 by email, without quotes: 'Your mixer is ready'",
     {"get_customer", "send_message"}, "",
     [("send_message", {"to": "ana@example.com", "text": "Your mixer is ready"})]),
    ("What is 3 times 40? Give only the number.", set(), r"\b120\b", []),
]
SYSTEM = ("You work at the counter of Oddwell Tool Hire. Use the tools to look things up and to act. "
          "Do only what is asked. Answer in one or two short sentences.")
SCORES = ["right tool", "valid arguments", "end state"]


def score(shop, result, real_name, needs, pattern, changes):
    """Three separate questions about one run. None means the question does not apply."""
    made = [c for m in result["messages"] for c in m.get("calls", [])]
    known = [c for c in made if c["name"] in real_name]
    used = {real_name[c["name"]] for c in known}
    extra = used - needs if not needs else (used - needs) & WRITES     # looking up too much is only waste

    expected = make_shop()
    perfect = shop_tools(expected)
    for name, args in changes:
        perfect[name]["run"](**args)
    schemas = shop_tools(make_shop())                      # both toolboxes are judged by the careful schemas
    fits = [not check_args(schemas[real_name[c["name"]]]["parameters"], c["args"]) for c in known]
    return {"right tool": needs <= used and not extra and len(known) == len(made),
            "valid arguments": all(fits) if fits else None,
            "end state": shop == expected and bool(re.search(pattern, result["answer"] or "", re.IGNORECASE))}


def one_run(model, careful, request):
    prompt, needs, pattern, changes = request
    shop = make_shop()
    tools, real_name = dress(shop, careful)
    checked = {"schemas", "errors"} <= set(careful)
    result = run_agent(model, tools, prompt, system=SYSTEM, before_tool=check_first(tools) if checked else None)
    return score(shop, result, real_name, needs, pattern, changes)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def paired_range(a, b, rounds=10_000, seed=0):
    """b minus a, averaged over requests, with a 95% bootstrap range. Whole requests are drawn, not single runs."""
    gains = [y - x for x, y in zip(a, b) if x is not None and y is not None]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(rounds))
    return mean(gains), means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def compare(model, boxes, runs):
    table = {}                                             # box -> score -> one mean per request
    for box, careful in boxes.items():
        rows = [[one_run(model, careful, request) for _ in range(runs)] for request in REQUESTS]
        table[box] = {s: [mean([run[s] for run in row]) for row in rows] for s in SCORES}
        print(f"{box:20}", {s: round(mean(table[box][s]), 3) for s in SCORES if mean(table[box][s]) is not None})
    for box in list(boxes)[1:]:
        for s in SCORES:
            gain, low, high = paired_range(table["vague"][s], table[box][s])
            print(f"{box} minus vague, {s}: {gain:+.3f} (95% range {low:+.3f} to {high:+.3f})")


# ---------- 6. Tests without a model ----------
def scripted_checks():
    schema = shop_tools(make_shop())["create_booking"]["parameters"]
    good = {"customer": "C2", "item": "ladder", "days": 2, "delivery": False}
    assert check_args(schema, good) == []
    assert len(check_args(schema, {**good, "days": "2"})) == 1           # text, not a number
    assert len(check_args(schema, {**good, "days": True})) == 1          # True is not 1
    assert len(check_args(schema, {**good, "days": 0})) == 1
    assert len(check_args(schema, {**good, "item": "Ladder"})) == 1      # not in the enum
    assert len(check_args(schema, {"customer": "C2", "colour": "red"})) == 4   # three missing, one unknown
    assert check_args({"properties": {"n": {"type": ["integer", "null"], "minimum": 1}}}, {"n": None}) == []
    assert len(check_args({"properties": {"n": {"type": "array", "items": {"type": "integer"}}}}, {"n": [1, "2"]})) == 1

    def quote(item: Literal["ladder", "floor sander"],
              days: Annotated[int, "Length of the hire in days."], delivery: bool = False):
        """Price of a hire. Call this before you name a total."""
    made = tool_from(quote)
    assert made["parameters"]["required"] == ["item", "days"]
    assert made["parameters"]["properties"]["days"] == {"type": "integer", "description": "Length of the hire in days."}

    # A wrong call is refused with a reason, and the repaired call goes through.
    shop = make_shop()
    tools = shop_tools(shop)
    result = run_agent(ScriptedModel([call("create_booking", **{**good, "days": "2"}), call("create_booking", **good),
                                      say("Booked as B3.")]), tools, "test", before_tool=check_first(tools))
    replies = [m["content"] for m in result["messages"] if m["role"] == "tool"]
    assert replies[0].startswith("Error: days must be of type integer") and replies[1] == "B3"

    # An argument that our code fills in cannot be chosen by the model.
    mine = {"get_customer": fix_args(tools["get_customer"], customer="C1")}
    assert json.loads(json.dumps(mine["get_customer"]["run"]()))["name"] == "Ana"
    assert check_args(mine["get_customer"]["parameters"], {"customer": "C2"}) != []

    # The scoring: a perfect agent gets everything right in BOTH toolboxes, an idle one does not.
    first_args = {"get_price": {"item": "ladder"}, "check_stock": {"item": "ladder"}, "read_reviews": {"item": "ladder"},
                  "get_customer": {"customer": "C1"}, "get_booking": {"booking": "B2"}}
    for careful in ([], PARTS):
        for request in REQUESTS:
            _, needs, pattern, changes = request
            shown = {real: name for name, real in dress(make_shop(), careful)[1].items()}
            todo = [(n, first_args[n]) for n in sorted(needs - WRITES)] + changes
            answer = say(re.sub(r"\\b", "", pattern).replace("\\", "") or "Done.")
            perfect = ScriptedModel([call(shown[n], **args) for n, args in todo] + [answer])
            assert one_run(perfect, careful, request) == {
                "right tool": True, "valid arguments": True if todo else None, "end state": True}, request[0]
            idle = one_run(ScriptedModel([say("Hello!")]), careful, request)
            assert not idle["end state"]
    print("All scripted checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    parser.add_argument("--runs", type=int, default=5, help="runs per request")
    parser.add_argument("--also", nargs="*", choices=PARTS, help="a third toolbox where only these parts are careful")
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if options.real:
        toolboxes = {"vague": [], "careful": PARTS}
        if options.also:
            toolboxes["+".join(options.also)] = options.also
        compare(real_model(options.real, options.base_url), toolboxes, options.runs)
    else:
        scripted_checks()
