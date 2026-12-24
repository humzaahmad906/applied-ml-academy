"""Not run in full for the lesson. A toy service with a forgotten check, and a test that looks for it (lesson 11.18).

python code/misuse_lab.py           # everything, plain Python, no packages

Only toy checks were made: the hand sums of the lesson, and the experiments with a few seeds.
There is no network and no real login here. Schools, people and prices are invented.
"""
import random

# Which classes each account may read. 1041 and 1043 belong to one school, 1042 and 1044 to another.
ACCOUNTS = {"ana": {1041}, "ben": {1043}, "chi": {1042}, "dan": {1044}}
ROUTES = ["chats", "names", "weekly_report", "export", "search", "print_view"]
SEEDS = range(5)


# ---------- 1. Sums ----------
def chance_one_forgotten(calls: int, remembered: float) -> float:
    """Chance that at least one of `calls` lacks its check, if each is remembered with chance `remembered`."""
    return 1 - remembered ** calls


def reach(rows_per_second: float, minutes: float) -> float:
    """Rows that a stolen key can read before somebody stops it."""
    return rows_per_second * 60 * minutes


def messages_a_day(per_second: float, limit: float | None = None) -> float:
    """Messages one account gets through in a day, with or without a daily limit."""
    wanted = per_second * 86_400
    return wanted if limit is None else min(wanted, limit)


# ---------- 2. Two ways to build the same service ----------
def make_rows() -> list[dict]:
    classes = sorted(set().union(*ACCOUNTS.values()))
    return [{"class": c, "text": f"message {i} of class {c}"} for c in classes for i in range(3)]


def make_service(checked: set[str], routes: list[str] = ROUTES) -> dict:
    """Every route reads the table itself. Only the routes named in `checked` ask whose class it is."""
    rows = make_rows()

    def make_route(name):
        def route(login, class_id):
            if name in checked and class_id not in ACCOUNTS.get(login, set()):
                return []
            return [row for row in rows if row["class"] == class_id]
        return route
    return {name: make_route(name) for name in routes}


def make_gated_service(routes: list[str] = ROUTES) -> dict:
    """No route sees the table. Each gets its rows from one gate, which knows the login."""
    rows = make_rows()

    def gate(login):
        allowed = ACCOUNTS.get(login, set())
        return [row for row in rows if row["class"] in allowed]

    def make_route():
        return lambda login, class_id: [row for row in gate(login) if row["class"] == class_id]
    return {name: make_route() for name in routes}


# ---------- 3. The test ----------
def try_everything(service: dict, accounts: dict[str, set[int]]) -> list[tuple[str, str, int]]:
    """Log in as each account, call each route with each id. Return every (login, route, id) that leaked."""
    every_id = sorted(set().union(*accounts.values()))
    leaks = []
    for login, own in accounts.items():
        for name, route in service.items():
            for class_id in every_id:
                if any(row["class"] not in own for row in route(login, class_id)):
                    leaks.append((login, name, class_id))
    return leaks


def locked_out(service: dict, accounts: dict[str, set[int]]) -> list[tuple[str, str, int]]:
    """The other half of the test: own classes that an account can NOT read."""
    return [(login, name, class_id) for login, own in accounts.items() for name, route in service.items()
            for class_id in sorted(own) if not route(login, class_id)]


# ---------- 4. The hand sums of the lesson ----------
def check_hand_sums() -> None:
    assert round(chance_one_forgotten(60, 0.99), 2) == 0.45
    assert round(chance_one_forgotten(25, 0.98), 2) == 0.40
    assert reach(2_000, 60) == 7_200_000 and reach(50, 60) == 180_000
    assert reach(500, 3 * 24 * 60) == 129_600_000
    assert messages_a_day(10) == 864_000 and messages_a_day(10, limit=200) == 200
    assert round(messages_a_day(10) * 0.005) == 4_320 and messages_a_day(10, 200) * 0.005 == 1


def report(title: str, service: dict) -> None:
    leaks = try_everything(service, ACCOUNTS)
    routes = sorted({name for _, name, _ in leaks})
    print(f"{title:<44}leaks {len(leaks):>3}   routes {routes}   locked out {len(locked_out(service, ACCOUNTS))}")


def main() -> None:
    check_hand_sums()
    print("The hand sums of the lesson hold.\n\n1. One check removed at random")
    for seed in SEEDS:
        missing = random.Random(seed).choice(ROUTES)
        report(f"seed {seed}, no check in {missing}", make_service(set(ROUTES) - {missing}))

    print("\n2. A new route, and nobody thinks of the check")
    routes = ROUTES + ["photos"]
    report("a check in each route", make_service(set(ROUTES), routes))
    report("one gate", make_gated_service(routes))

    print("\n3. The same leak, but the test does not know the new route")
    service = make_service(set(ROUTES), routes)
    report("photos is open, and not in the list", {name: service[name] for name in ROUTES})

    print("\n4. A service that refuses everybody")
    report("no rows for anyone", {name: lambda login, class_id: [] for name in ROUTES})


if __name__ == "__main__":
    main()
