from datetime import date

from flatlog.model import Purchase
from flatlog.shares import balances, split_evenly

PEOPLE = ["Ann", "Ben", "Cara"]


def buy(cents, payer):
    return Purchase(date(2026, 3, 1), "food", cents, "", payer)


def test_split_evenly():
    assert split_evenly(900, PEOPLE) == {"Ann": 300, "Ben": 300, "Cara": 300}


def test_one_purchase():
    assert balances([buy(900, "Ann")], PEOPLE) == {"Ann": 600, "Ben": -300, "Cara": -300}


def test_two_purchases():
    result = balances([buy(900, "Ann"), buy(3000, "Ben")], PEOPLE)
    assert result == {"Ann": -400, "Ben": 1700, "Cara": -1300}


def test_nothing_was_bought():
    assert balances([], PEOPLE) == {"Ann": 0, "Ben": 0, "Cara": 0}
