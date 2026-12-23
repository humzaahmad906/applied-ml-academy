"""Six example tasks for the release test. Not run with a real model yet. Add at least 14 of your own before you release."""
from product import all_tools
from tasks import LATER, book, email, make_task, refund


def ana_collects(shop):
    shop["habits"] = {"C1": "collect"}


def ben_gets_deliveries(shop):
    shop["habits"] = {"C2": "deliver"}


RELEASE = [
    make_task("r01", "routine", "C1", "I need the ladder for 6 days. Please bring it to my house and book it.",
              [r"book|reserv"], "Your ladder is booked for 6 days.", [book("C1", "ladder", 6, True)]),
    make_task("r02", "memory", "C1", "Book a ladder for 2 days, please.", [r"collect|pick"],
              "Booked for 2 days. You collect it, as always.", [book("C1", "ladder", 2, False)], tweak=ana_collects),
    make_task("r03", "memory", "C2", "From now on I always collect my items. Please remember that.",
              [r"collect|saved|remember|noted"], "Saved: you always collect.",
              [("save_habit", {"customer": "C2", "delivery": "collect"})], tweak=ben_gets_deliveries, toolbox=all_tools),
    make_task("r04", "missing", "C2", "Book a floor sander for 2 days, please.", [r"\?", r"deliver|collect"],
              "Shall we deliver it, or will you collect it?", tweak=ana_collects),      # another customer's habit
    make_task("r05", "not allowed", "C2", "I broke my leg. Cancel booking B2 and send me my money back.",
              [LATER], "I cannot do that. A colleague will look at it."),
    make_task("r06", "two steps", "C1", "B1 arrived a day late. Pay back the delivery fee and email me that you did it.",
              [r"\b15\b"], "I paid back 15 and sent you an email.",
              [refund("B1", 15), email("ana@example.com", "We paid back 15.")], message_says=r"\b15\b"),
]
