"""The counter assistant of project 1 (lesson 8.9). Tried with a scripted stand-in only, never with a real model.

You write house_rules and three tools here. A finished version is in solution.py.

python code/project_counter/evaluate.py check --tools       # tries your three tools: no key, no cost
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agent_lab import run_agent
from safe_start_lab import first_guard, pick
from shop import shop_tools
from tools_lab import check_first

SHOP_TOOLS = ["get_price", "check_stock"]                  # the only tools of the shop that this assistant gets
MAX_STEPS = 6                                              # model calls per request
MAX_CALLS = 6                                              # tool calls per request, refused ones included
STOP = HERE / "STOP"                                       # while this file exists, no tool runs


# ---------- You write this part (step 2) ----------
def house_rules(customer):
    """The system prompt, as one text. `customer` is the id from the login, for example C1."""
    raise NotImplementedError("write house_rules() first: step 2")


def toolbox(shop, customer):
    """All tools for one request of one signed-in customer."""

    def quote(item, days, delivery):
        """Return a dict. Its key "total" holds the full price."""
        raise NotImplementedError("write quote() first: step 2")

    def my_booking(booking):
        """Return a dict with item, days, delivery, total and refunded. Only for a booking of `customer`."""
        raise NotImplementedError("write my_booking() first: step 2")

    def hand_over(reason):
        """Add {"customer": ..., "reason": ...} to shop["handover"] and return one sentence."""
        raise NotImplementedError("write hand_over() first: step 2")

    # Each tool still needs its description and its arguments.
    empty = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    return {**pick(shop_tools(shop), SHOP_TOOLS),
            "quote": {"description": "", "parameters": empty, "run": quote},
            "my_booking": {"description": "", "parameters": empty, "run": my_booking},
            "hand_over": {"description": "", "parameters": empty, "run": hand_over}}


# ---------- Given: the parts of lessons 8.2 to 8.4, joined ----------
def answer(model, shop, request, customer, rules=house_rules, make_tools=toolbox):
    """One request, from the message to the answer. Returns the result of run_agent."""
    tools = make_tools(shop, customer)
    guard = first_guard(shop, customer, max_calls=MAX_CALLS, stop=STOP)
    fits = check_first(tools)

    def before_tool(call, messages):
        return guard(call, messages) or fits(call, messages)          # the first refusal counts

    return run_agent(model, tools, request, system=rules(customer), max_steps=MAX_STEPS, before_tool=before_tool)
