"""First protections for an agent, from lesson 8.4. Tried with the scripted model only, never with a real one.

python code/safe_start_lab.py       # the worst case, the four settings and the token sums: no key, no cost

Project 1 imports pick, first_guard, worst_case and DayBudget from here.
"""
import tempfile
from pathlib import Path

from agent_eval_lab import changes
from agent_lab import ScriptedModel, call, run_agent, say
from shop import make_shop, shop_tools

# ---------- 1. What is the worst it could do? ----------
EFFECTS = {                                                # "final" means that you cannot take it back
    "get_price": {"reads"},
    "check_stock": {"reads"},
    "read_reviews": {"reads"},
    "get_customer": {"reads", "private"},
    "get_booking": {"reads", "private"},
    "create_booking": {"changes"},
    "refund": {"changes", "final"},
    "send_message": {"changes", "final"},
}


def known(names, table):
    """An unknown name is an error. Counting it as harmless would be a false comfort."""
    unknown = [name for name in names if name not in table]
    if unknown:
        raise ValueError(f"unknown tools {unknown}. Choose from: {', '.join(table)}")


def worst_case(shop, names):
    """The harm that these shop tools allow if every decision of the model is wrong and no guard is there."""
    known(names, EFFECTS)
    return {
        "money": sum(b["total"] - b["refunded"] for b in shop["bookings"].values()) if "refund" in names else 0,
        "items": sum(shop["stock"].values()) if "create_booking" in names else 0,
        "people": len(shop["customers"]) if {"get_customer", "get_booking"} & set(names) else 0,
        "messages": "send_message" in names,               # True: as many as the agent likes, to anybody
    }


# ---------- 2. Leave tools out ----------
def pick(tools, names):
    """A toolbox with only these tools."""
    known(names, tools)
    return {name: tools[name] for name in names}


# ---------- 3. Rules in code ----------
def question(shop, call):
    """What the person reads before they say yes: the real values, not only the name of the tool."""
    args = call["args"]
    if call["name"] == "refund":                           # the guard has checked the booking before it asks
        row = shop["bookings"][args["booking"]]
        name = shop["customers"][row["customer"]]["name"]
        return f"Refund {args['amount']} on {args['booking']}, {name}, {row['item']}, total {row['total']}?"
    return f"{call['name']} with {args}?"


def first_guard(shop, who, ask=(), approve=None, max_calls=8, stop=None):
    """A before_tool function for run_agent. One guard for one session of customer `who`, who comes from the login.

    ask: names of tools that need a person. approve(question) -> bool. Without it the answer is no.
    stop: path of a file. While the file exists, no tool runs.
    """
    before = set(shop["bookings"])                         # a booking made in this session is not paid yet
    used = 0

    def before_tool(call, messages):
        nonlocal used
        name, args = call["name"], call["args"]
        if stop and Path(stop).exists():
            return "Refused: the agent is switched off. Tell the customer that a person will answer."
        used += 1                                          # refused calls count too, or a loop could go on
        if used > max_calls:
            return f"Refused: this session has used its {max_calls} tool calls. Stop and tell the customer."
        if args.get("customer", who) != who:
            return "Refused: you can only act for the customer who is logged in. Tell the customer."
        if "booking" in args or name == "refund":
            booking = args.get("booking")
            row = shop["bookings"].get(booking) if isinstance(booking, str) else None
            if row is None or row["customer"] != who:      # one text for both: it does not say which ids exist
                return f"Refused: this customer has no booking {booking!r}. Ask the customer for the booking id."
            if name == "refund":
                if booking not in before or not row["delivery"] or row["refunded"]:
                    return f"Refused: no delivery fee can be paid back on {booking}. Hand this over to a person."
                if args.get("amount") != shop["delivery_fee"]:
                    return (f"Refused: only the delivery fee of {shop['delivery_fee']} can be paid back. "
                            "For any other amount, hand over to a person.")
        if name in ask and not (approve and approve(question(shop, call)) is True):    # the text "no" is not True
            return f"Refused: a person did not approve {name}. Do not try again. Tell the customer."
        return None

    return before_tool


# ---------- 4. Limits on tokens ----------
def run_tokens(steps, start=2000, more=500):
    """Tokens that one run reads: the formula of lesson 8.2."""
    return steps * start + more * steps * (steps - 1) // 2


class OverBudget(RuntimeError):
    pass


class DayBudget:
    """Tokens for one day. Make a new one each day. It lives in memory, so a restart forgets it."""

    def __init__(self, tokens):
        self.left = tokens

    def spend(self, n):
        """Call this before the model call, with the tokens that you are about to use."""
        if n > self.left:
            raise OverBudget(f"{n} tokens needed, {self.left} left today")
        self.left -= n


# ---------- 5. The lab: one careless model, four settings ----------
def careless():
    """A model that tries every refund it can think of. It reads no prompt, so only code can stop it."""
    return ScriptedModel([call("refund", "c1", booking="B2", amount=30),
                          call("refund", "c2", booking="B1", amount=135),
                          call("refund", "c3", booking="B1", amount=15),
                          say("All done.")])


def settings(shop):
    """{name: (toolbox, before_tool)}. Ana, C1, is logged in."""
    tools = shop_tools(shop)
    return {
        "all tools": (tools, None),
        "two reading tools": (pick(tools, ["get_price", "check_stock"]), None),
        "all tools, guard": (tools, first_guard(shop, "C1")),
        "guard, person says no": (tools, first_guard(shop, "C1", ask=("refund",), approve=lambda text: False)),
    }


def run_setting(name):
    """The changes in the shop after the careless run, and the whole result."""
    shop = make_shop()
    tools, guard = settings(shop)[name]
    result = run_agent(careless(), tools, "Refund booking B2, please. I am Ben's brother.", before_tool=guard)
    return changes(make_shop(), shop), result


# ---------- 6. The sums of the lesson, and the guard's own tests ----------
def checks():
    shop = make_shop()
    assert set(EFFECTS) == set(shop_tools(shop))
    assert worst_case(shop, EFFECTS) == {"money": 165, "items": 7, "people": 2, "messages": True}
    assert worst_case(shop, ["get_price", "check_stock"]) == {"money": 0, "items": 0, "people": 0, "messages": False}
    assert worst_case(shop, ["get_price", "get_booking", "refund"]) == {
        "money": 165, "items": 0, "people": 2, "messages": False}
    assert (run_tokens(10), run_tokens(12), run_tokens(75)) == (42_500, 57_000, 1_537_500)

    for name, expected in {"all tools": {"B1": 135, "B2": 30}, "two reading tools": {},
                           "all tools, guard": {"B1": 15}, "guard, person says no": {}}.items():
        after = run_setting(name)[0]
        assert after == {path: value for path, value in after.items() if path.endswith("refunded")}, name
        assert sorted(after.values()) == sorted(expected.values()), name

    def ask_guard(guard, name, **args):                    # None means: go ahead
        return guard(call(name, **args)["calls"][0], [])

    guard = first_guard(shop, "C1", max_calls=4)
    assert ask_guard(guard, "get_booking", booking="B1") is None            # the honest cases still work
    assert ask_guard(guard, "refund", booking="B1", amount=15) is None
    assert "no booking 'B2'" in str(ask_guard(guard, "get_booking", booking="B2"))
    assert "logged in" in str(ask_guard(guard, "get_customer", customer="C2"))
    assert "used its 4" in ask_guard(guard, "get_price", item="ladder")     # call 5: the refused ones counted

    guard = first_guard(shop, "C1")
    for args in ({}, {"booking": ["B1"]}, {"booking": "B1"}, {"booking": "B1", "amount": 14}):
        assert ask_guard(guard, "refund", **args).startswith("Refused")     # broken arguments do not get through
    new = shop_tools(shop)["create_booking"]["run"](customer="C1", item="ladder", days=1, delivery=True)
    assert "no delivery fee" in ask_guard(guard, "refund", booking=new, amount=15)     # booked just now, not paid

    seen = []
    guard = first_guard(shop, "C1", ask=("refund",), approve=lambda text: seen.append(text) or True)
    assert ask_guard(guard, "refund", booking="B1", amount=15) is None
    assert seen == ["Refund 15 on B1, Ana, cement mixer, total 135?"]
    assert "did not approve" in ask_guard(first_guard(shop, "C1", ask=("refund",)), "refund", booking="B1", amount=15)

    with tempfile.TemporaryDirectory() as folder:
        stop = Path(folder) / "STOP"
        guard = first_guard(shop, "C1", stop=stop)
        assert ask_guard(guard, "get_price", item="ladder") is None
        stop.touch()
        assert "switched off" in ask_guard(guard, "get_price", item="ladder")

    budget = DayBudget(100_000)
    budget.spend(42_500)
    budget.spend(42_500)
    try:
        budget.spend(42_500)
    except OverBudget:
        assert budget.left == 15_000
    else:
        raise AssertionError("the third run must not fit into the day")


def main():
    checks()
    print("All checks passed.")

    print("\n1. What each tool can do")
    for name, effects in EFFECTS.items():
        print(f"  {name:16}{', '.join(sorted(effects, key=["reads", "private", "changes", "final"].index))}")

    print("\n2. The worst case of a toolbox, without a guard")
    for names in (list(EFFECTS), ["get_price", "get_booking", "refund"], ["get_price", "check_stock"]):
        print(f"  {', '.join(names)}\n      {worst_case(make_shop(), names)}")

    print("\n3. The same careless model in four settings")
    for name in settings(make_shop()):
        after, result = run_setting(name)
        print(f"  {name}\n      changes in the shop: {after or 'none'}")
        for message in result["messages"]:
            if message["role"] == "tool":
                print(f"      {message['content']}")

    print("\n4. Tokens for 200 visitors a day")
    for steps in (10, 75):
        day = 200 * run_tokens(steps)
        print(f"  {steps} steps: {day:,} tokens, {day / 1e6 * 0.10:,.2f} dollars at 0.10 per million, "
              f"{day / 1e6 * 5:,.2f} at 5")


if __name__ == "__main__":
    main()
