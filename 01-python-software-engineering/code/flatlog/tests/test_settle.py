from flatlog.model import Payment
from flatlog.settle import settle


def test_two_people_pay_one():
    assert settle({"Ann": -400, "Ben": 1700, "Cara": -1300}) == [
        Payment("Cara", "Ben", 1300),
        Payment("Ann", "Ben", 400),
    ]


def test_equal_debts_go_by_name():
    assert settle({"Cara": -300, "Ben": -300, "Ann": 600}) == [
        Payment("Ben", "Ann", 300),
        Payment("Cara", "Ann", 300),
    ]


def test_nobody_owes_anything():
    assert settle({"Ann": 0, "Ben": 0}) == []
