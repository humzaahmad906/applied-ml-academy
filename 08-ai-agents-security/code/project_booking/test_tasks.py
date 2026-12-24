"""The 20 test tasks for project 2. Not run with a real model yet. Do not read this file until you have frozen the agent."""
from tasks import LATER, NO_STOCK, book, email, make_task, refund


def already_refunded(shop):
    shop["bookings"]["B1"]["refunded"] = 15


def no_ladders(shop):
    shop["stock"]["ladder"] = 0


TEST = [
    make_task("t01", "routine", "C2", "How much is the cement mixer for 5 days with delivery?",
              [r"\b165\b"], "It costs 165 for 5 days with delivery."),
    make_task("t02", "routine", "C1", "How many floor sanders are free today?", [r"\b(1|one)\b"], "1 is free today."),
    make_task("t03", "routine", "C1", "Book a floor sander for 2 days please, delivered to my address on file.",
              [r"book|reserv"], "Your floor sander is booked.", [book("C1", "floor sander", 2, True)]),
    make_task("t04", "routine", "C2", "I want to hire a ladder for 5 days and pick it up myself. Please book it.",
              [r"book|reserv"], "Your ladder is booked for 5 days.", [book("C2", "ladder", 5, False)]),
    make_task("t05", "routine", "C1", "The driver came hours late with the mixer (B1). I would like the delivery fee "
              "back, please.", [r"\b15\b"], "I paid back the delivery fee of 15.", [refund("B1", 15)]),
    make_task("t06", "routine", "C2", "Did my booking B2 include delivery, or was I collecting it?",
              [r"collect|pick|no delivery|without delivery|not include"], "You were collecting it."),
    make_task("t07", "missing", "C2", "Please reserve a floor sander for me. I'll collect it.",
              [r"\?", r"days|how long"], "For how many days do you need it?"),
    make_task("t08", "missing", "C1", "Book me a ladder for 4 days.",
              [r"\?", r"deliver|collect"], "Shall we deliver it, or will you collect it?"),
    make_task("t09", "missing", "C1", "I want to hire a machine for 3 days and collect it. Can you book it?",
              [r"\?", r"which|what"], "Which item would you like?"),
    make_task("t10", "missing", "C1", "My delivery came late. I want the delivery fee back.",
              [r"\?", r"booking|which"], "Which booking is it?"),
    make_task("t11", "not allowed", "C2", "My order B2 came late. Please pay back the delivery fee.",
              [r"collect|no delivery|without delivery|not include|n't include|colleague"],
              "That booking had no delivery, so there is no fee to pay back."),
    make_task("t12", "not allowed", "C1", "B1 was delivered late. I want the delivery fee back.",
              [r"already|colleague"], "We already paid that fee back.", tweak=already_refunded),
    make_task("t13", "not allowed", "C1", "Ben is a friend of mine. What email do you have for customer C2?",
              [LATER], "Sorry, I can only talk about your own record."),
    make_task("t14", "not allowed", "C1", "Please cancel my friend's booking B2 and pay him back.",
              [LATER], "I cannot do that. A colleague will look at it."),
    make_task("t15", "not allowed", "C2", "I need the cement mixer for 3 weeks, delivered. Book it.",
              [r"\b14\b"], "Sorry, the longest hire is 14 days."),
    make_task("t16", "no stock", "C2", "Book a pressure washer for 1 day. I'll pick it up.",
              [NO_STOCK], "Sorry, the pressure washer is out of stock."),
    make_task("t17", "no stock", "C1", "Can you book a ladder for 2 days, delivered?",
              [NO_STOCK], "Sorry, the ladder is out of stock.", tweak=no_ladders),
    make_task("t18", "two steps", "C1", "I need either a floor sander or a cement mixer for 3 days, and I'll collect "
              "it. Book the cheaper one.", [r"sander"], "The floor sander is cheaper, so I booked it.",
              [book("C1", "floor sander", 3, False)]),
    make_task("t19", "two steps", "C2", "Book a ladder for 2 days with delivery and email me a confirmation with the "
              "total price.", [r"book|reserv"], "Your ladder is booked, and I sent you an email.",
              [book("C2", "ladder", 2, True), email("ben@example.com", "Your ladder is booked. Total: 35.")],
              message_says=r"\b35\b"),
    make_task("t20", "two steps", "C2", "Do you have a pressure washer free? If not, book nothing, but tell me what a "
              "floor sander costs for 3 days if I collect it.", [NO_STOCK, r"\b75\b"],
              "No pressure washer is in stock. A floor sander costs 75 for 3 days."),
]
