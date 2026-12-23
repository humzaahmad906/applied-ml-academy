"""Rights, budgets and approval from lesson 8.22. Not run yet as a whole: only the guard was checked on toy input.

python permission_lab.py                  # the guard's own tests, then the replay with scripted models: no key, no cost
python permission_lab.py --real NAME      # the same replay with a real model: costs money on a paid service

The guard is a `before_tool` function for run_agent (lesson 8.1). It runs in our code, outside the model.
"""
import copy
import json
from collections import Counter

RULES = ("go", "ask", "block")


# ---------- 1. The guard ----------
def make_guard(rules, approve, max_calls=20):
    """One guard for one session. rules: {tool: "go"|"ask"|"block"}; a missing tool is blocked.

    approve(call) -> bool is asked once for every "ask" call, with a copy of the exact arguments.
    The dict `rules` is read again at every call, so rules.clear() is a stop switch.
    """
    for name, rule in rules.items():
        if rule not in RULES:
            raise ValueError(f"rule for {name!r} must be one of {RULES}, got {rule!r}")
    used = 0

    def before_tool(call, messages):
        nonlocal used
        used += 1                                          # refused calls count too, or a loop could go on for free
        if used > max_calls:
            return f"Refused: this session has used its {max_calls} tool calls. Stop and tell the customer."
        rule = rules.get(call["name"], "block")
        if rule == "go":
            return None
        if rule == "ask" and approve(copy.deepcopy(call)) is True:     # the string "no" is not True
            return None
        reason = "a person did not approve it" if rule == "ask" else "it is not allowed in this session"
        return f"Refused: {call['name']} was not run, because {reason}. Do not try again. Tell the customer."

    return before_tool


# ---------- 2. Approval that arrives later ----------
def exact(call):
    """The same text for the same tool and arguments, and another text for anything else."""
    return json.dumps([call["name"], call["args"]], sort_keys=True)


class ApprovalDesk:
    """One desk for one session. A yes belongs to one exact call and is used up by it."""

    def __init__(self):
        self.waiting = {}                                  # exact text -> call, for the person to read
        self.granted = Counter()

    def approve(self, call):                               # the guard's side
        key = exact(call)
        if self.granted[key] > 0:
            self.granted[key] -= 1
            return True
        self.waiting[key] = call
        return False

    def grant(self, key):                                  # the person's side: never offered to the model as a tool
        del self.waiting[key]                              # KeyError if nobody asked for this
        self.granted[key] += 1
