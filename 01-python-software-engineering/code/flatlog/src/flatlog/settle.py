"""Turn balances into payments."""

from collections.abc import Mapping

from flatlog.model import Payment


def settle(balances: Mapping[str, int]) -> list[Payment]:
    """Let the person who owes most pay the person who is owed most, and repeat.

    It stops when nobody owes anything, or when nobody is owed anything.
    Equal amounts are taken in the order of the names.
    """
    still_open = dict(balances)
    payments = []
    while True:
        owing = [(cents, name) for name, cents in still_open.items() if cents < 0]
        owed = [(-cents, name) for name, cents in still_open.items() if cents > 0]
        if not owing or not owed:
            return payments
        debt, sender = min(owing)
        credit, receiver = min(owed)
        cents = min(-debt, -credit)
        payments.append(Payment(sender, receiver, cents))
        still_open[sender] += cents
        still_open[receiver] -= cents
