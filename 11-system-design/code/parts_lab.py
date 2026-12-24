"""Which parts does the pool website need? (lesson 11.2). The functions and the lab were tried on small inputs; no real website was tested.

python code/parts_lab.py            # plain Python, no packages

All loads and times are example values. Change the numbers under "Change these" and run it again.
"""
import random

# ---------- Change these ----------
VIEWS = 235                 # page views a second, in the first ten minutes of Monday
BOOKINGS = 23.5             # bookings a second, in the same ten minutes
STEPS = [("network", 20, 1), ("own work", 5, 1), ("database question", 4, 3)]   # name, milliseconds, times
MAIL_SECONDS = 2.0          # how long the mail server needs for one mail
WORKERS = 8                 # requests that one machine handles at the same time
MAIL_WORKERS = 10           # mails that the mail program sends at the same time
MACHINES = 2
SHARED = False              # True: logins are kept in the database. False: in the memory of one machine


def request_time(steps: list[tuple[str, float, int]]) -> float:
    """Milliseconds for one click, if every step waits for the one before it."""
    return sum(milliseconds * times for _, milliseconds, times in steps)


def workers_busy(rate: float, seconds: float) -> float:
    """How many workers are busy on average: requests a second, times the seconds each one holds a worker."""
    return rate * seconds


def mail_line(per_minute: float, minutes: float, workers: int, seconds_each: float) -> tuple[float, float]:
    """Mails that wait when the rush ends, and the minutes until they are gone if no new ones come."""
    sent_per_minute = workers * 60 / seconds_each
    waiting = max(0.0, (per_minute - sent_per_minute) * minutes)
    return waiting, waiting / sent_per_minute


def stayed_logged_in(machines: int, clicks: int, shared: bool, visitors: int, seed: int) -> float:
    """The share of visitors who stayed logged in: each of their next `clicks` clicks found the login.

    The balancer sends every click to a random machine. Without a shared store, only one machine knows the login.
    """
    rng = random.Random(seed)
    fine = 0
    for _ in range(visitors):
        login_at = rng.randrange(machines)
        fine += shared or all(rng.randrange(machines) == login_at for _ in range(clicks))
    return fine / visitors


def check_hand_sums() -> None:
    """The sums of the lesson, with the numbers of the lesson."""
    steps = [("network", 20, 1), ("own work", 5, 1), ("database question", 4, 3)]
    assert request_time(steps) == 37
    assert request_time(steps[1:]) == 17
    assert round(workers_busy(235, 0.017), 1) == 4.0
    assert round(workers_busy(23.5, 0.017), 1) == 0.4
    assert workers_busy(23.5, 2) == 47
    waiting, minutes = mail_line(1_400, 10, 10, 2)
    assert waiting == 11_000 and round(minutes) == 37
    assert stayed_logged_in(3, 4, True, 100, seed=0) == 1


def main() -> None:
    check_hand_sums()
    held = request_time([step for step in STEPS if step[0] != "network"]) / 1000
    pages = workers_busy(VIEWS + BOOKINGS, held)
    mails = workers_busy(BOOKINGS, MAIL_SECONDS)
    print(f"one click                       {request_time(STEPS):.0f} ms, of which {held * 1000:.0f} ms hold a worker")
    print(f"mail inside the request         {pages + mails:.1f} busy workers, and there are {WORKERS}")
    print(f"mail in a line                  {pages:.1f} busy workers, {pages / WORKERS:.0%} of {WORKERS}")
    waiting, minutes = mail_line(BOOKINGS * 60, 10, MAIL_WORKERS, MAIL_SECONDS)
    print(f"mails waiting after ten minutes {waiting:,.0f}, gone {minutes:.0f} minutes later")
    fine = stayed_logged_in(MACHINES, 4, SHARED, visitors=20_000, seed=0)
    print(f"visitors who stay logged in     {fine:.1%} with {MACHINES} machines, over four clicks")


if __name__ == "__main__":
    main()
