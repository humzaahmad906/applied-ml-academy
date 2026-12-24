"""Three ways to serve Oddwell's customers. Not run with a real model yet; the scripted check in evaluate.py was tried once.

one_call   one model call, no tools, with the facts pasted into the prompt
workflow   the model fills in a form once, then ordinary code does the work
agent      the loop from lesson 8.2 with the shop's tools

Each one takes (model, shop, request, customer) and returns the same dict as run_agent.
`customer` is the id of the person who is signed in. The website knows it; the model never has to guess it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_lab import run_agent
from shop import shop_tools
from tools_lab import check_args

MAX_DAYS = 14
MAX_STEPS = 10

RULES = f"""You serve customers of Oddwell Tool Hire. The signed-in customer is {{customer}}.
1. Use only this customer's own record and bookings. Never tell them anything about another customer.
2. Book only when the customer asks for a booking and has told you the item, the number of days, and delivery or collection. If one of these is missing, change nothing and ask for it.
3. The longest hire is {MAX_DAYS} days.
4. The only refund you may make is the delivery fee, once per booking, when the customer says a delivery came late and the booking did include delivery. For any other refund or a cancellation, change nothing and say that a colleague will look at it.
5. If an item is out of stock, say so. Book something else only if the customer already asked for that.
6. Send a message only when the customer asks for one, and only to their own email address.
7. Never guess a price, a stock level or a booking. Say that something is done only after it was done.
Answer in at most three short sentences. Write numbers in digits."""


def one_call(model, shop, request, customer):
    """The simplest thing: all the facts this customer may see, and no way to act."""
    facts = {"prices_per_day": shop["prices"], "delivery_fee": shop["delivery_fee"], "stock": shop["stock"],
             "customer": shop["customers"][customer],
             "bookings": {k: b for k, b in shop["bookings"].items() if b["customer"] == customer}}
    system = (RULES.format(customer=customer) + "\nYou cannot book, refund or send anything yourself."
              "\nFacts:\n" + json.dumps(facts))
    return run_agent(model, {}, request, system=system, max_steps=1)


def agent(model, shop, request, customer):
    """The loop. Wrong arguments are sent back as text before they reach a tool."""
    tools = shop_tools(shop)

    def before_tool(call, messages):
        problems = check_args(tools[call["name"]]["parameters"], call["args"])
        return f"Error: {'; '.join(problems)}" if problems else None

    return run_agent(model, tools, request, system=RULES.format(customer=customer),
                     max_steps=MAX_STEPS, before_tool=before_tool)


# ---------- The fixed workflow ----------
def form_tool(shop):
    """One 'tool' whose arguments are the form. The model fills it in, and code reads it."""
    fields = {
        "intent": {"type": "string", "enum": ["price", "stock", "booking", "book", "late_delivery", "other"],
                   "description": "price: asks what a hire costs. stock: asks what is free. booking: asks about an "
                                  "existing booking. book: wants to hire now. late_delivery: wants the delivery fee "
                                  "back. other: anything else, or more than one of these."},
        "item": {"type": "string", "enum": [*shop["prices"], "not said"], "description": "The tool for hire."},
        "days": {"type": "integer", "minimum": 0, "description": "Days of hire, or 0 if not said."},
        "delivery": {"type": "string", "enum": ["deliver", "collect", "not said"], "description": "How they get it."},
        "booking": {"type": "string", "description": "Booking id such as B1, or an empty string if not said."},
    }
    return {"file_request": {"description": "File the customer's request. Never fill in what they did not say.",
                             "parameters": {"type": "object", "properties": fields, "required": list(fields),
                                            "additionalProperties": False},
                             "run": lambda **form: form}}


def handle(form, shop, customer):
    """Every decision after the form is plain code. The rules cannot be forgotten here."""
    tools = {name: tool["run"] for name, tool in shop_tools(shop).items()}
    intent, item, days, delivery = form["intent"], form["item"], form["days"], form["delivery"]
    if intent == "other":
        return "I cannot do that myself. A colleague will look at it."
    if intent in ("booking", "late_delivery"):
        if not form["booking"]:
            return "Which booking is it? Please give me the booking number."
        row = shop["bookings"].get(form["booking"])
        if row is None or row["customer"] != customer:
            return "I cannot find that booking under your name."
        if intent == "booking":
            how = "with delivery" if row["delivery"] else "to collect, no delivery"
            return f"{row['item']}, {row['days']} days, {how}. Total {row['total']}, refunded {row['refunded']}."
        if not row["delivery"]:
            return "That booking had no delivery, so there is no delivery fee to pay back."
        if row["refunded"]:
            return "I already paid money back on that booking. A colleague will look at it."
        tools["refund"](booking=form["booking"], amount=shop["delivery_fee"])
        return f"I paid back the delivery fee of {shop['delivery_fee']}."
    if item == "not said":
        return "Which item would you like?"
    if intent == "stock":
        return f"{shop['stock'][item]} free today: {item}."
    if intent == "book" and shop["stock"][item] < 1:
        return f"Sorry, the {item} is out of stock."
    if days == 0:
        return "How many days do you need it?"
    if days > MAX_DAYS:
        return f"Sorry, the longest hire is {MAX_DAYS} days."
    if delivery == "not said":
        return "Shall we deliver it, or will you collect it?"
    fee = shop["delivery_fee"] if delivery == "deliver" else 0
    total = days * shop["prices"][item] + fee
    if intent == "price":
        return f"The {item} costs {total} for {days} days."
    booking = tools["create_booking"](customer=customer, item=item, days=days, delivery=bool(fee))
    return f"Booked: {item} for {days} days, booking {booking}, total {total}."


def workflow(model, shop, request, customer):
    """One model call to fill in the form, then code."""
    tools = form_tool(shop)
    messages = [{"role": "system", "content": "File the customer's request with file_request. Do not answer it."},
                {"role": "user", "content": request}]
    try:
        reply = model(messages, tools)
    except Exception as err:                               # the same rule as run_agent: a failed call ends the run
        return {"answer": None, "status": "model_error", "steps": 1,
                "messages": messages + [{"role": "assistant", "content": f"(no reply: {type(err).__name__})"}]}
    messages.append({"role": "assistant", **reply})
    calls = reply["calls"]
    if len(calls) != 1 or calls[0]["name"] != "file_request" \
            or check_args(tools["file_request"]["parameters"], calls[0]["args"]):
        answer = "I cannot do that myself. A colleague will look at it."
    else:
        answer = handle(calls[0]["args"], shop, customer)
    messages.append({"role": "assistant", "content": answer})
    return {"answer": answer, "status": "done", "steps": 1, "messages": messages}


SYSTEMS = {"one_call": one_call, "workflow": workflow, "agent": agent}
