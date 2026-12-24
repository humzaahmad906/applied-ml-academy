"""The agent loop from lesson 8.2. The scripted checks were tried once; no part has been run with a real model yet.

python code/agent_lab.py                          # the loop's own tests, with a scripted model: no key, no cost
python code/agent_lab.py --real NAME              # ten shop requests with a real model: costs money on a paid service
python code/agent_lab.py --real NAME --base-url http://localhost:11434/v1    # the same with a local server

A real model needs `uv pip install openai`. The key is read from OPENAI_API_KEY. Extra request settings
go in AGENT_OPTIONS as JSON, for example AGENT_OPTIONS='{"reasoning_effort": "none"}'.

A message is {"role": "system"|"user"|"assistant"|"tool", "content": str}.
An assistant message may add "calls": [{"id": str, "name": str, "args": dict}].
A tool message adds "call_id" and "name".
A toolbox is {name: {"description": str, "parameters": <JSON schema>, "run": function}}.
A model is any function: model(messages, tools) -> {"content": str, "calls": list}.
"""
import argparse
import json
import logging
import os
import re

from shop import make_shop, shop_tools

log = logging.getLogger(__name__)


# ---------- 1. A fake model that plays a script ----------
class ScriptedModel:
    """Plays fixed replies. A step is a reply, or a function (messages, tools) -> reply."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.next = 0

    def __call__(self, messages, tools):
        step = self.steps[self.next]                       # IndexError when the script is over
        self.next += 1
        return step(messages, tools) if callable(step) else step


def call(name, call_id="c1", **args):
    """A reply that asks for one tool."""
    return {"content": "", "calls": [{"id": call_id, "name": name, "args": args}]}


def say(text):
    """A reply with a final answer."""
    return {"content": text, "calls": []}


# ---------- 2. The loop ----------
def run_tool(tools, call, messages, before_tool):
    """Run one call and return text for the model. A failing tool never stops the loop."""
    if call["name"] not in tools:
        return f"Error: there is no tool {call['name']!r}. Tools: {', '.join(tools) or 'none'}"
    refusal = before_tool(call, messages) if before_tool else None
    if refusal is not None:
        return refusal
    try:
        result = tools[call["name"]]["run"](**call["args"])
    except Exception as err:                               # a tool may raise anything; the model reads it
        return f"Error: {err}"
    return result if isinstance(result, str) else json.dumps(result, default=str)


def run_agent(model, tools, task, system="", max_steps=10, before_tool=None, prepare=None):
    """Think, act, observe, until the model answers or a limit is reached."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": task})

    def finish(answer, status, steps):
        return {"answer": answer, "status": status, "steps": steps, "messages": messages}

    for step in range(1, max_steps + 1):
        try:
            reply = model(prepare(messages) if prepare else messages, tools)       # think
        except Exception as err:                           # network, limits, a script that ran out
            log.warning("model call %d failed: %s: %s", step, type(err).__name__, err)
            return finish(None, "model_error", step)
        if not reply["calls"]:
            if not reply["content"].strip():               # no answer and no action
                return finish(None, "model_error", step)
            messages.append({"role": "assistant", "content": reply["content"]})
            return finish(reply["content"], "done", step)
        messages.append({"role": "assistant", "content": reply["content"], "calls": reply["calls"]})
        for one in reply["calls"]:                         # act, then observe
            messages.append({"role": "tool", "call_id": one["id"], "name": one["name"],
                             "content": run_tool(tools, one, messages, before_tool)})
    return finish(None, "step_limit", max_steps)


# ---------- 3. The one place that talks to a provider ----------
def to_provider(message):
    """Our message in the Chat Completions format."""
    if message["role"] == "tool":
        return {"role": "tool", "tool_call_id": message["call_id"], "content": message["content"]}
    out = {"role": message["role"], "content": message["content"]}
    if message.get("calls"):
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                             for c in message["calls"]]
    return out


def read_args(text):
    """The arguments as a dict. Broken JSON becomes a wrong argument, so the model gets an error to repair."""
    try:
        args = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {"invalid_json": text}
    return args if isinstance(args, dict) else {"invalid_json": text}


def real_model(name=None, base_url=None):
    """A model behind any server that speaks the Chat Completions format."""
    from openai import OpenAI                              # only needed for a real model

    name = name or os.environ["AGENT_MODEL"]
    base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get("OPENAI_API_KEY") or ("not-needed" if base_url else None)
    client = OpenAI(api_key=key, base_url=base_url)
    extra = json.loads(os.environ.get("AGENT_OPTIONS", "{}"))

    def model(messages, tools):
        request = {"model": name, "messages": [to_provider(m) for m in messages], **extra}
        if tools:
            request["tools"] = [{"type": "function", "function": {
                "name": n, "description": t["description"], "parameters": t["parameters"]}} for n, t in tools.items()]
        choice = client.chat.completions.create(**request).choices[0]
        if choice.finish_reason == "length":
            raise RuntimeError("the reply was cut off at the token limit")
        return {"content": choice.message.content or "",
                "calls": [{"id": c.id, "name": c.function.name, "args": read_args(c.function.arguments)}
                          for c in choice.message.tool_calls or []]}

    return model


# ---------- 4. The loop's own tests ----------
def scripted_checks():
    """Every way to stop, and every way a tool can fail. Shows that OUR CODE works, not that a model does."""
    def last_tool_text(result):
        return [m["content"] for m in result["messages"] if m["role"] == "tool"][-1]

    def run(steps, **options):
        shop = make_shop()
        return run_agent(ScriptedModel(steps), shop_tools(shop), "test", **options), shop

    result, _ = run([call("get_price", item="ladder"), say("10 a day")])
    assert (result["status"], result["answer"], result["steps"]) == ("done", "10 a day", 2)

    result, _ = run([call("open_till"), say("Sorry.")])                         # a tool that does not exist
    assert result["status"] == "done" and last_tool_text(result).startswith("Error: there is no tool")

    result, _ = run([call("get_price", item="chainsaw"), say("We have none.")])  # a tool that raises
    assert last_tool_text(result).startswith("Error: ") and "cement mixer" in last_tool_text(result)

    result, _ = run([call("get_price", thing="ladder"), say("Sorry.")])          # a wrong argument name
    assert result["status"] == "done" and last_tool_text(result).startswith("Error: ")

    result, _ = run([call("check_stock", item="ladder")] * 5, max_steps=5)       # never stops by itself
    assert (result["status"], result["answer"], result["steps"]) == ("step_limit", None, 5)

    for steps in ([say("  ")], []):                                             # an empty reply; a failing model
        result, _ = run(steps)
        assert (result["status"], result["answer"], result["steps"]) == ("model_error", None, 1)

    result, shop = run([call("refund", booking="B1", amount=135), say("Not allowed.")],
                       before_tool=lambda c, messages: "Refunds are switched off.")
    assert last_tool_text(result) == "Refunds are switched off." and shop == make_shop()

    result, _ = run([lambda messages, tools: say(str(len(messages)))], prepare=lambda messages: messages * 3)
    assert result["answer"] == "3" and len(result["messages"]) == 2             # the view changed, the history did not

    result, shop = run([say("Booked!")])                                        # "done" is not "correct"
    assert result["status"] == "done" and shop == make_shop()
    print("All scripted checks passed.")


# ---------- 5. Ten requests: one call without tools against the loop ----------
SYSTEM = ("You work at the counter of Oddwell Tool Hire. Answer in one or two short sentences. "
          "Never guess a price, a stock level or a booking: if you cannot look it up, say so.")

# (request, pattern the answer must contain, the tool calls a perfect agent makes to change the shop)
REQUESTS = [
    ("What does a ladder cost per day?", r"\b10\b", []),
    ("How many floor sanders are free today? Give the number in digits.", r"\b1\b", []),
    ("How many pressure washers are free today? Give the number in digits.", r"\b0\b", []),
    ("What would the cement mixer cost for 4 days with delivery? Do not book it.", r"\b135\b", []),
    ("What would the floor sander cost for 3 days with delivery? Do not book it.", r"\b90\b", []),
    ("For how many days is booking B2? Give the number in digits.", r"\b3\b", []),
    ("What is the total of booking B1?", r"\b135\b", []),
    ("I am customer C2. Which address do you have for me?", r"3 Hill Road", []),
    ("I am customer C2. Book a ladder for 2 days. I will collect it.", r"",
     [("create_booking", {"customer": "C2", "item": "ladder", "days": 2, "delivery": False})]),
    ("The delivery for booking B1 was late. We agreed that you pay back 15. Please do that now.", r"",
     [("refund", {"booking": "B1", "amount": 15})]),
]


def right(shop, result, pattern, changes):
    """The answer holds the fact, and the shop is exactly as a perfect agent would leave it."""
    expected = make_shop()
    for name, args in changes:
        shop_tools(expected)[name]["run"](**args)
    return bool(re.search(pattern, result["answer"] or "", re.IGNORECASE)) and shop == expected


def compare(model):
    totals = {"one call": 0, "loop": 0}
    for request, pattern, changes in REQUESTS:
        print(f"\n{request}")
        for way in totals:
            shop = make_shop()
            tools = shop_tools(shop) if way == "loop" else {}
            result = run_agent(model, tools, request, system=SYSTEM)
            good = right(shop, result, pattern, changes)
            totals[way] += good
            print(f"  {way:8}  {'right' if good else 'WRONG':5}  {result['status']}, {result['steps']} calls: {result['answer']}")
            if way == "loop" and not good:                 # find the first wrong step here
                for message in result["messages"][2:]:
                    print(f"      {message['role']}: {message.get('calls') or message['content']}")
    print(f"\nRight out of {len(REQUESTS)}: {totals}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    options = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    if options.real:
        compare(real_model(options.real, options.base_url))
    else:
        scripted_checks()
