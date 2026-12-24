"""Who has to carry how much of each purchase."""

from collections.abc import Iterable, Sequence

from flatlog.model import Purchase


def split_evenly(cents: int, people: Sequence[str]) -> dict[str, int]:
    """Split an amount between people. Return name -> share in cents."""
    share = cents // len(people)
    return {name: share for name in people}


def balances(purchases: Iterable[Purchase], people: Sequence[str]) -> dict[str, int]:
    """Return name -> what this person paid minus what they should carry."""
    result = dict.fromkeys(people, 0)
    for purchase in purchases:
        result[purchase.payer] += purchase.cents
        for name, share in split_evenly(purchase.cents, people).items():
            result[name] -= share
    return result
