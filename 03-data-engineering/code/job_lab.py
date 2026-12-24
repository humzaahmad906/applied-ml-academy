"""Lab for lesson 3.1. Run on 24 December 2026; the lesson quotes no results.

It follows one number of a report back to the lines it came from, compares two
definitions of that number, and checks that a mapping has no empty box.
Everything is plain Python on the six orders of the tiny shop.
"""
from shop_data import TINY

MAPPING_COLUMNS = ["target", "source", "rule", "example"]

# The mapping of the daily sales report, as in section 3 of the lesson.
MAPPING = [
    {"target": "day",
     "source": "orders.ordered_on",
     "rule": "as it is",
     "example": "order 100: 2026-01-05"},
    {"target": "sales_pence",
     "source": "order_items.qty, order_items.unit_price_pence, orders.status",
     "rule": "qty x unit_price_pence, added up over all lines of orders with status paid",
     "example": "order 100: 2 x 1200 + 1 x 500 = 2900"},
]


# ---------- 1. From lines to a number ----------
def value_of(order_id, items):
    """The value of one order in pence."""
    return sum(line["qty"] * line["unit_price_pence"]
               for line in items if line["order_id"] == order_id)


def revenue(orders, items, statuses):
    """The value in pence of all orders whose status is in statuses."""
    return sum(value_of(order["order_id"], items)
               for order in orders if order["status"] in statuses)


# ---------- 2. From the number back to its lines ----------
def trace(order_id):
    """Print the rows of the tiny shop that are behind the value of one order."""
    orders = [o for o in TINY["orders"] if o["order_id"] == order_id]
    if not orders:
        print(f"There is no order {order_id}.")
        return
    order = orders[0]
    print(f"orders, order {order_id}: {order['ordered_on']}, {order['status']}")
    for line in TINY["order_items"]:
        if line["order_id"] == order_id:
            pence = line["qty"] * line["unit_price_pence"]
            print(f"order_items, order {order_id}, line {line['line_no']}: "
                  f"{line['qty']} x {line['unit_price_pence']} = {pence}")
    print(f"value of order {order_id}: {value_of(order_id, TINY['order_items'])} pence")


# ---------- 3. Why two reports disagree ----------
def explain_difference(orders, items, a, b):
    """List (order_id, status, pence) for orders that only one of two definitions counts."""
    return [(o["order_id"], o["status"], value_of(o["order_id"], items))
            for o in orders if (o["status"] in a) != (o["status"] in b)]


# ---------- 4. Is the mapping complete? ----------
def check_mapping(mapping):
    """Return one message for each missing or empty box. An empty list means none."""
    problems = []
    for number, row in enumerate(mapping, start=1):
        for column in MAPPING_COLUMNS:
            if not row.get(column, "").strip():
                problems.append(f"row {number}: no {column}")
    return problems


def check_by_hand():
    """Stop with an error if the code disagrees with the sums on paper."""
    orders, items = TINY["orders"], TINY["order_items"]
    by_hand = {100: 2900, 101: 800, 102: 2500, 103: 1200, 104: 3000, 105: 2400}
    assert {o["order_id"]: value_of(o["order_id"], items) for o in orders} == by_hand
    assert revenue(orders, items, {"paid"}) == 11600
    assert revenue(orders, items, {"paid", "cancelled"}) == 12800
    assert explain_difference(orders, items, {"paid"}, {"paid", "cancelled"}) == [
        (103, "cancelled", 1200)]
    assert check_mapping(MAPPING) == []
    assert check_mapping([{**MAPPING[0], "rule": " "}]) == ["row 1: no rule"]


def main():
    check_by_hand()
    orders, items = TINY["orders"], TINY["order_items"]

    print("Part 1: one order, back to its lines")
    trace(100)

    print("\nPart 2: one word, two definitions")
    only_paid, all_orders = {"paid"}, {"paid", "cancelled"}
    print("paid orders:", revenue(orders, items, only_paid), "pence")
    print("paid and cancelled orders:", revenue(orders, items, all_orders), "pence")
    for order_id, status, pence in explain_difference(orders, items, only_paid, all_orders):
        print(f"only in one of them: order {order_id}, {status}, {pence} pence")

    print("\nPart 3: is the mapping complete?")
    print(check_mapping(MAPPING) or "every box is filled")


if __name__ == "__main__":
    main()
