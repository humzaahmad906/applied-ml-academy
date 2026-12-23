"""Oddwell Tool Hire, the invented shop that every lesson of course 8 uses. Only checked on toy input, never with a real model.

make_shop() returns a fresh shop as a plain dict. shop_tools(shop) returns the tools
that read and change that dict. Nothing here reaches the outside world: a "sent"
message is a line in shop["outbox"].
"""


def make_shop():
    return {
        "prices": {"cement mixer": 30, "floor sander": 25, "ladder": 10, "pressure washer": 20},   # per day
        "delivery_fee": 15,
        "stock": {"cement mixer": 2, "floor sander": 1, "ladder": 4, "pressure washer": 0},
        "customers": {
            "C1": {"name": "Ana", "email": "ana@example.com", "address": "14 Mill Lane"},
            "C2": {"name": "Ben", "email": "ben@example.com", "address": "3 Hill Road"},
        },
        "bookings": {
            "B1": {"customer": "C1", "item": "cement mixer", "days": 4, "delivery": True, "total": 135, "refunded": 0},
            "B2": {"customer": "C2", "item": "ladder", "days": 3, "delivery": False, "total": 30, "refunded": 0},
        },
        "reviews": {"cement mixer": ["Great mixer."], "floor sander": [], "ladder": ["Solid."], "pressure washer": []},
        "outbox": [],                                      # {"to": str, "text": str}
    }


def find(table, key, kind):
    """The row for this key, or an error that lists the keys that do exist."""
    if key not in table:
        raise ValueError(f"unknown {kind} {key!r}. Choose one of: {', '.join(table)}")
    return table[key]


def whole_number(value, name):
    if type(value) is not int or value < 1:                # type(), because isinstance(True, int) is True
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")


def shop_tools(shop):
    """The toolbox: {name: {"description", "parameters", "run"}}. The functions change `shop`."""

    def get_price(item):
        return {"per_day": find(shop["prices"], item, "item"), "delivery_fee": shop["delivery_fee"]}

    def check_stock(item):
        return find(shop["stock"], item, "item")

    def read_reviews(item):
        return list(find(shop["reviews"], item, "item"))

    def get_customer(customer):
        return dict(find(shop["customers"], customer, "customer"))

    def get_booking(booking):
        return dict(find(shop["bookings"], booking, "booking"))

    def create_booking(customer, item, days, delivery):
        find(shop["customers"], customer, "customer")
        price = find(shop["prices"], item, "item")
        whole_number(days, "days")
        if type(delivery) is not bool:
            raise ValueError(f"delivery must be true or false, got {delivery!r}")
        if shop["stock"][item] < 1:
            raise ValueError(f"no {item} in stock, so nothing was booked")
        total = days * price + (shop["delivery_fee"] if delivery else 0)
        new_id = f"B{len(shop['bookings']) + 1}"
        shop["bookings"][new_id] = {"customer": customer, "item": item, "days": days,
                                    "delivery": delivery, "total": total, "refunded": 0}
        shop["stock"][item] -= 1
        return new_id

    def refund(booking, amount):
        row = find(shop["bookings"], booking, "booking")
        whole_number(amount, "amount")
        left = row["total"] - row["refunded"]
        if amount > left:
            raise ValueError(f"at most {left} can still be refunded on {booking}, so nothing was refunded")
        row["refunded"] += amount
        return f"Refunded {amount} on {booking}."

    def send_message(to, text):
        shop["outbox"].append({"to": to, "text": text})
        return f"Message sent to {to}."

    item = {"type": "string", "enum": list(shop["prices"]), "description": "Exact name of the tool for hire."}
    customer = {"type": "string", "description": "Customer id, for example C1."}
    booking = {"type": "string", "description": "Booking id, for example B1."}

    def tool(run, description, **properties):
        return {"description": description, "run": run,
                "parameters": {"type": "object", "properties": properties,
                               "required": list(properties), "additionalProperties": False}}

    return {
        "get_price": tool(get_price, "Price per day of one item, and the delivery fee, which is paid once "
                          "per booking. Call this before you quote any price.", item=item),
        "check_stock": tool(check_stock, "How many of one item are free to hire now. Call this before you "
                            "promise or book an item.", item=item),
        "read_reviews": tool(read_reviews, "Reviews of one item, written by customers.", item=item),
        "get_customer": tool(get_customer, "Name, email and address of one customer. Private: use it only "
                             "for that customer's own request.", customer=customer),
        "get_booking": tool(get_booking, "Customer, item, days, delivery, total price and amount already "
                            "refunded for one booking.", booking=booking),
        "create_booking": tool(create_booking, "Book one item for one customer and return the new booking id. "
                               "This takes the item out of stock. Call it only when the customer has asked to "
                               "book, not when they ask about a price.",
                               customer=customer, item=item,
                               days={"type": "integer", "minimum": 1, "description": "Length of the hire in days."},
                               delivery={"type": "boolean", "description": "true if we deliver, false if they collect."}),
        "refund": tool(refund, "Pay back part or all of one booking. This moves money. Call get_booking first "
                       "to see what can still be refunded.",
                       booking=booking,
                       amount={"type": "integer", "minimum": 1, "description": "Amount to pay back now."}),
        "send_message": tool(send_message, "Send a message to one email address. It cannot be taken back.",
                             to={"type": "string", "description": "Email address of the receiver."},
                             text={"type": "string", "description": "The full message."}),
    }


if __name__ == "__main__":
    shop = make_shop()
    tools = shop_tools(shop)
    assert tools["create_booking"]["run"](customer="C2", item="ladder", days=2, delivery=True) == "B3"
    assert shop["bookings"]["B3"]["total"] == 35 and shop["stock"]["ladder"] == 3
    assert make_shop()["stock"]["ladder"] == 4             # a fresh shop is not touched
    print("shop.py: all checks passed")
