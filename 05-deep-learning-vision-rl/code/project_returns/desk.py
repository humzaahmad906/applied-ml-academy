"""Final Project (lesson 5.44): the returns desk. You may read this file. It holds no secrets.

Do NOT open camera.py or floor.py before `score`: the true camera and the true floor are in there.

On 24 December 2026 every command was run on a CPU: the agent door in full, the vision door with
--toy (drawn shapes, no download). The vision door with Fashion-MNIST has not been run.

    python code/project_returns/desk.py design --door agent      writes the forms, then checks them
    python code/project_returns/desk.py buy --labels 200 --for train --days 1-10 --why "..."
    python code/project_returns/desk.py trips --count 10 --for test --why "..."
    python code/project_returns/desk.py gate                      your test against your limits
    python code/project_returns/desk.py gate --decide person --why "..."
    python code/project_returns/desk.py week --seed 7             plays the next day
    python code/project_returns/desk.py score --seed 7 --cause wax --day 3
    python code/project_returns/desk.py reveal --seed 7
    python code/project_returns/desk.py hand                      tests this program, a few seconds

Your system is my_system.py in this folder, with `answer(pictures)` or `act(state, shelf)`.
Everything is kept in runs/returns/, or with --toy in runs/returns-toy/.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib
import io
import json
import math
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import floor
from evidence_lab import gate, group_range
from floor import SHELVES, Floor
from request_lab import check_design, minutes_per_day
from world_model_lab import wilson

BUDGET = {"vision": 900, "agent": 60}               # labels, or real trips, before the release
EACH_DAY = {"vision": 30, "agent": 5}               # and on each day of the week
LIMITS = {                                          # the lines of the gate. You write the numbers
    "vision": {"right on what it answers alone": "min", "right on the two kinds most alike": "min",
               "right in the evening": "min", "share of not sure": "max"},
    "agent": {"trips that arrive": "min", "trips to shelf A that arrive": "min", "falls": "max",
              "trips stopped or too long": "max", "moves in a trip that arrives": "max"}}
CAUSES = {"vision": ("camera", "lamp", "lens", "mix"), "agent": ("wheel", "wax", "shelf", "mix")}
MOVES = ("up", "down", "left", "right")


# ---------- 1. What you may import into my_system.py ----------

def folder(toy=False):
    return Path("runs") / ("returns-toy" if toy else "returns")


def catalogue(toy=False):
    """(pictures, class numbers, names): 55,000 clean pictures, or 4,000 drawn shapes."""
    import camera
    pictures, numbers, _, _, names = camera.load(toy)
    return pictures, numbers, names


def desk_pictures(toy=False):
    """4,000 desk pictures without names, with the day (1 to 20) and the hour of each one."""
    import camera
    pool, _ = camera.stored(toy)
    return pool["pictures"], pool["days"], pool["hours"]


def labels(toy=False):
    """(pictures, class numbers) of all labels that you bought for training, those of the week too."""
    import torch
    pictures, numbers = [], []
    for bought in read(folder(toy))["bought"]:
        if bought["for"] == "train":
            source = pictures_of(bought, toy)
            pictures.append(source["pictures"][bought["items"]])
            numbers.append(torch.as_tensor(source["labels"][bought["items"]]))
    if not pictures:
        raise SystemExit("You have bought no labels for training yet.")
    return torch.cat(pictures), torch.cat(numbers)


def read_moves(path=None):
    """(cell, move, wanted, real) as four arrays, from old_moves.csv or any other file of moves.

    A cell is row * 8 + column. Moves: 0 up, 1 down, 2 left, 3 right.
    """
    with open(path or folder() / "old_moves.csv", newline="") as file:
        rows = [(int(r["cell"]), MOVES.index(r["move"]), int(r["wanted"]), int(r["real"]))
                for r in csv.DictReader(file)]
    return tuple(np.array(rows, dtype=int).reshape(-1, 4).T)


# ---------- 2. The ledger ----------

def now():
    return datetime.now().isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()[:12]


def read(place):
    if not (place / "ledger.json").exists():
        raise SystemExit(f"There is no {place / 'ledger.json'}. Start with the command design.")
    return json.loads((place / "ledger.json").read_text(encoding="utf-8"))


def write(place, ledger):
    (place / "ledger.json").write_text(json.dumps(ledger, indent=1), encoding="utf-8")


def problems_of(place, door):
    """What is still missing before anything is sold."""
    problems = check_design((place / "design.md").read_text(encoding="utf-8"))
    limits = json.loads((place / "limits.json").read_text(encoding="utf-8"))
    for name in LIMITS[door]:
        if not isinstance(limits.get(name), (int, float)) or isinstance(limits.get(name), bool):
            problems.append(f"no number in limits.json: {name}")
    return problems


def freeze(place, ledger):
    """The first purchase stores the date of the design and the limits. They count from then on."""
    if ledger["design"]:
        return
    problems = problems_of(place, ledger["door"])
    if problems:
        raise SystemExit("Nothing is sold before the design is complete:\n  " + "\n  ".join(problems))
    limits = json.loads((place / "limits.json").read_text(encoding="utf-8"))
    ledger["design"] = {"when": now(), "print": digest((place / "design.md").read_bytes()),
                        "limits": {name: limits[name] for name in LIMITS[ledger["door"]]}}


def count_left(ledger, seed, day):
    """What may still be bought: before the week in all, during the week for that one day."""
    spent = sum(b["count"] for b in ledger["bought"] if (b["seed"], b["day"]) == (seed, day))
    return (BUDGET if seed is None else EACH_DAY)[ledger["door"]] - spent


def open_sale(args, place, door, count):
    """Everything that is checked before a purchase. Returns the ledger."""
    ledger = read(place)
    if ledger["door"] != door:
        raise SystemExit(f"This is the {ledger['door']} door.")
    if (args.seed is None) != (args.day is None):
        raise SystemExit("--seed and --day belong together: they name a day of the week.")
    if args.seed is not None and args.day not in range(1, len(week_state(place, args.seed)["days"]) + 1):
        raise SystemExit(f"Day {args.day} of week {args.seed} has not been played.")
    left = count_left(ledger, args.seed, args.day)
    if not 0 < count <= left:
        raise SystemExit(f"You asked for {count}, and {left} are left.")
    freeze(place, ledger)
    return ledger


# ---------- 3. Your system ----------

def load_system(name, door):
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise SystemExit(f"There is no {name}.py in {HERE}. The lesson, section 4, shows a first one.") from None
    wanted = "answer" if door == "vision" else "act"
    if not hasattr(module, wanted):
        raise SystemExit(f"{name}.py has no function {wanted}.")
    return getattr(module, wanted)


def plans_of(act):
    """Asks act(state, shelf) for each free cell. Returns {shelf: table of moves (64, 4)}."""
    plans = {}
    for shelf in SHELVES:
        plans[shelf] = np.zeros((64, 4))
        for cell in Floor(shelf).free_states():
            move = act(cell, shelf)
            if move is None:                        # stop, and call somebody
                continue
            if move not in range(4):
                raise SystemExit(f"act({cell}, {shelf!r}) gave {move!r}. Allowed: 0, 1, 2, 3 or None.")
            plans[shelf][cell, int(move)] = 1
    return plans


def print_of(plans):
    return digest(b"".join(plans[shelf].astype(np.int8).tobytes() for shelf in SHELVES))


def ask(answer, pictures, names):
    """Calls answer(pictures) and checks its form. Returns (answers, shares)."""
    answers, shares = answer(pictures)
    answers, shares = [str(a) for a in answers], np.asarray(shares, dtype=float)
    if len(answers) != len(pictures) or shares.shape != (len(pictures),):
        raise SystemExit("answer(pictures) must return one name and one share for each picture.")
    strange = set(answers) - {*names, "not sure"}
    if strange:
        raise SystemExit(f"unknown names: {sorted(strange)}. Allowed: {names} and 'not sure'.")
    return answers, shares


# ---------- 4. Buying ----------

def design(args, place):
    if (place / "ledger.json").exists():
        ledger = read(place)
        if ledger["door"] != args.door:
            raise SystemExit(f"{place} holds the {ledger['door']} door. Rename that folder first.")
        if ledger["design"]:
            same = digest((place / "design.md").read_bytes()) == ledger["design"]["print"]
            print(f"The design counts since {ledger['design']['when']}.",
                  "" if same else "design.md was changed after that: say so in the report.")
            return
        problems = problems_of(place, args.door)
        print("\n".join(problems) or "Complete. The date is fixed with the first purchase.")
        return
    place.mkdir(parents=True, exist_ok=True)
    for name in ("design.md", "report.md", "incident.md"):
        if not (place / name).exists():
            shutil.copy(HERE / name, place / name)
    (place / "limits.json").write_text(json.dumps(dict.fromkeys(LIMITS[args.door]), indent=1))
    if args.door == "agent":
        write_trips(place / "old", floor.old_log())
    write(place, {"door": args.door, "design": None, "bought": [], "gates": [], "decision": None})
    print(f"Fill in {place / 'design.md'} and {place / 'limits.json'}, then run design again.")


def day_range(text):
    first, _, last = text.partition("-")
    try:
        days = range(int(first), int(last or first) + 1)
    except ValueError:
        raise SystemExit("--days looks like 1-10 or 4") from None
    if not days or days[0] < 1 or days[-1] > 20:
        raise SystemExit("There are 20 days: --days 1-20")
    return days


def pictures_of(bought, toy):
    """The day of the week, or the 20 stored days, from which a purchase was made."""
    import camera
    if bought["seed"] is None:
        return camera.stored(toy)[0]
    return camera.week_day(bought["seed"], bought["day"], toy)


def buy(args, place):
    """Labels for desk pictures. `--how` decides which ones."""
    ledger = open_sale(args, place, "vision", args.labels)
    if args.purpose == "test" and args.how == "unsure":
        raise SystemExit("Pictures that your system finds hard are no fair test: random or evening.")
    source = pictures_of({"seed": args.seed, "day": args.day}, args.toy)
    free = np.ones(len(source["hours"]), dtype=bool)
    if args.seed is None:
        free &= np.isin(source["days"], day_range(args.days))
    if args.how == "evening":
        free &= source["hours"] >= 16
    for old in ledger["bought"]:
        if (old["seed"], old["day"]) == (args.seed, args.day):
            free[old["items"]] = False
    items = np.random.default_rng([len(ledger["bought"]), 9]).permutation(np.flatnonzero(free))
    if len(items) < args.labels:
        raise SystemExit(f"Only {len(items)} pictures fit.")
    names = catalogue(args.toy)[2]
    if args.how == "unsure":
        _, shares = ask(load_system(args.system, "vision"), source["pictures"][items], names)
        items = items[np.argsort(shares, kind="stable")]
    items = sorted(int(i) for i in items[:args.labels])
    ledger["bought"].append({"when": now(), "seed": args.seed, "day": args.day, "for": args.purpose,
                             "how": args.how, "count": args.labels, "why": args.why, "items": items})
    write(place, ledger)
    if args.seed is not None:                       # in the week you see each one at once
        answers, _ = ask(load_system(args.system, "vision"), source["pictures"][items], names)
        for item, answer in zip(items, answers):
            print(f"item {item:3}  {source['hours'][item]:5.2f} h  system: {answer:10}  "
                  f"person: {names[source['labels'][item]]}")
    print(f"Bought {args.labels} for {args.purpose}. "
          f"Left {'in all' if args.seed is None else 'for this day'}: {count_left(ledger, args.seed, args.day)}")


def trips(args, place):
    """Real trips, with a person beside the cart."""
    ledger = open_sale(args, place, "agent", args.count)
    plans = plans_of(load_system(args.system, "agent"))
    number = len(ledger["bought"]) + 1
    rng = np.random.default_rng([number, 1 + (args.seed or 0), args.day or 0])
    settings, mix = floor.REAL, floor.MIX
    if args.seed is not None:
        settings, mix = floor.floor_of_day(args.seed, args.day, plans_at_change(place, args.seed, args.day))
    shelves = floor.draw_shelves(args.count, rng, mix) if args.shelf == "mix" else [args.shelf] * args.count
    done = floor.drive(plans, shelves, rng, **settings)
    write_trips(place / f"bought-{number}", done)
    ledger["bought"].append({"when": now(), "seed": args.seed, "day": args.day, "for": args.purpose,
                             "shelf": args.shelf, "count": args.count, "why": args.why,
                             "plan": print_of(plans),
                             "trips": [[t["shelf"], t["end"], len(t["moves"])] for t in done]})
    write(place, ledger)
    for trip in done:
        print(f"shelf {trip['shelf']}: {trip['end']} after {len(trip['moves'])} moves")
    print(f"Each move is in {place / f'bought-{number}_moves.csv'}. "
          f"Left {'in all' if args.seed is None else 'for this day'}: {count_left(ledger, args.seed, args.day)}")


def write_trips(start, done, times=None):
    """Two files: <start>_trips.csv with one row a trip, <start>_moves.csv with one row a move."""
    with open(f"{start}_trips.csv", "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["trip", "time", "shelf", "moves", "end"])
        out.writerows([i, times[i - 1] if times else "", t["shelf"], len(t["moves"]), t["end"]]
                      for i, t in enumerate(done, 1))
    with open(f"{start}_moves.csv", "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["trip", "shelf", "cell", "move", "wanted", "real"])
        out.writerows([i, t["shelf"], cell, MOVES[move], wanted, real]
                      for i, t in enumerate(done, 1) for cell, move, wanted, real in t["moves"])


# ---------- 5. The gate ----------

def fair_range(right, groups):
    """Share and 95% range: by groups and by Wilson, and the wider end of the two on each side.

    A bootstrap without a single failure gives a range of width 0. Wilson does not.
    """
    right = np.asarray(right, dtype=float)
    mean, low, high = group_range(right, groups)
    low_w, high_w = wilson(right.sum(), len(right))
    return mean, max(0.0, min(low, low_w)), min(1.0, max(high, high_w))


def vision_results(ledger, answer, toy):
    """Runs the system on the test labels. Returns ({line: range}, lines for the reader)."""
    import camera
    source, names = pictures_of({"seed": None}, toy), catalogue(toy)[2]
    tests = [b for b in ledger["bought"] if b["for"] == "test" and b["seed"] is None]
    rows = {how: sorted(i for b in tests if b["how"] == how for i in b["items"]) for how in ("random", "evening")}
    items = np.array(rows["random"] + rows["evening"], dtype=int)
    if not len(items):
        return {}, ["No labels were bought for a test."]
    answers, _ = ask(answer, source["pictures"][items], names)
    truth = np.array(names)[source["labels"][items]]
    right, sure = np.array(answers) == truth, np.array(answers) != "not sure"
    days, random = source["days"][items], np.arange(len(items)) < len(rows["random"])
    alike, evening = np.isin(truth, list(camera.ALIKE[toy])), source["hours"][items] >= 16
    parts = {"right on what it answers alone": random & sure,
             "right on the two kinds most alike": random & sure & alike,
             "right in the evening": evening & sure}
    results = {name: fair_range(right[part], days[part]) for name, part in parts.items() if part.any()}
    if random.any():
        results["share of not sure"] = fair_range(~sure[random], days[random])
    notes = [f"{len(rows['random'])} random test labels and {len(rows['evening'])} from evenings, "
             f"{len(set(days))} days"]
    notes += [f"  {name}: {int(part.sum())} answers" for name, part in parts.items()]
    taught = {int(source["days"][i]) for b in ledger["bought"] if b["for"] == "train" and b["seed"] is None
              for i in b["items"]}
    both = sorted(taught & set(days.tolist()))
    if both:
        notes.append(f"Warning: these days are in training and in the test: {both}")
    return results, notes


def agent_results(ledger, plans):
    """Reads the test trips of exactly this plan. Trips to a chosen shelf count only for that shelf."""
    tests = [b for b in ledger["bought"] if b["for"] == "test" and b["seed"] is None]
    done = [(*trip, b["shelf"] == "mix") for b in tests if b["plan"] == print_of(plans) for trip in b["trips"]]
    other = sum(b["count"] for b in tests) - len(done)
    notes = [f"{len(done)} test trips with this plan. {other} with another plan do not count."]
    if not done:
        return {}, notes
    shelf, end, moves, normal = (np.array(column) for column in zip(*done))
    arrived, trip = end == "delivered", np.arange(len(done))
    to_a, stopped = shelf == "A", (end == "called") | (end == "too long")
    results = {}
    if to_a.any():
        results["trips to shelf A that arrive"] = fair_range(arrived[to_a], trip[to_a])
    if normal.any():
        results |= {"trips that arrive": fair_range(arrived[normal], trip[normal]),
                    "falls": fair_range(end[normal] == "fell", trip[normal]),
                    "trips stopped or too long": fair_range(stopped[normal], trip[normal])}
    if (normal & arrived).sum() > 1:
        both = normal & arrived
        results["moves in a trip that arrives"] = group_range(moves[both], trip[both])
    notes.append(f"  {int(normal.sum())} on the normal mix, {int(to_a.sum())} to shelf A")
    return results, notes


def gate_command(args, place):
    ledger = read(place)
    freeze(place, ledger)
    door = ledger["door"]
    if args.decide and not args.why:
        raise SystemExit("A decision needs a reason: --why")
    system = load_system(args.system, door)
    if door == "vision":
        results, notes = vision_results(ledger, system, args.toy)
    else:
        results, notes = agent_results(ledger, plans_of(system))
    limits = {name: (kind, ledger["design"]["limits"][name]) for name, kind in LIMITS[door].items()}
    passed, lines = gate(results, limits)
    ledger["gates"].append({"when": now(), "passed": bool(passed), "lines": lines})
    if args.decide:
        ledger["decision"] = {"when": now(), "what": args.decide, "why": args.why}
    write(place, ledger)
    print("\n".join(notes + [""] + lines))
    print(f"\nThe gate {'opens' if passed else 'stays shut'}. It was asked {len(ledger['gates'])} times.")
    if args.decide:
        print(f"Written down: {args.decide}.")


# ---------- 6. The week ----------

def week_place(place, seed):
    return place / f"week-{seed}"


def week_state(place, seed):
    path = week_place(place, seed) / "state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"days": [], "tries": []}


def save_state(place, seed, state):
    week_place(place, seed).mkdir(parents=True, exist_ok=True)
    (week_place(place, seed) / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def plans_on(place, seed, day):
    with np.load(week_place(place, seed) / f"plan-{day}.npz") as saved:
        return {shelf: saved[shelf] for shelf in SHELVES}


def plans_at_change(place, seed, day):
    """The plans in use on the day of the change, or today's if it has not come yet."""
    return plans_on(place, seed, min(day, floor.schedule(seed, floor.CAUSES)[1]))


def clock(hour):
    return f"{int(hour):02d}:{int(hour % 1 * 60):02d}"


def week(args, place):
    ledger, state = read(place), week_state(place, args.seed)
    door, day = ledger["door"], len(state["days"]) + 1
    if not ledger["decision"]:
        raise SystemExit("First decide: gate --decide release, person or no")
    if state["days"]:
        if day > 6 or state["days"][-1]["note"]:
            raise SystemExit("This week is over. Go on with score.")
        if not args.note:
            raise SystemExit(f'First write down day {day - 1}: --note "what I saw, what I did"')
        state["days"][-1]["note"] = args.note
        if day == 6:
            save_state(place, args.seed, state)
            print("The week is over. Now name the cause and the day: command score.")
            return
    system, here = load_system(args.system, door), week_place(place, args.seed)
    here.mkdir(parents=True, exist_ok=True)
    row = {"when": now(), "stopped": args.stop, "note": ""}
    if door == "agent":
        plans = plans_of(system)
        np.savez(here / f"plan-{day}.npz", **plans)
        row["system"] = print_of(plans)
        if not args.stop:
            rng = np.random.default_rng([args.seed, day, 5])
            settings, mix = floor.floor_of_day(args.seed, day, plans_at_change(place, args.seed, day))
            done = floor.drive(plans, floor.draw_shelves(floor.TRIPS_A_DAY, rng, mix), rng, **settings)
            write_trips(here / f"day-{day}", done, [clock(h) for h in np.sort(rng.uniform(9, 18, len(done)))])
    else:
        import camera
        today, names = camera.week_day(args.seed, day, args.toy), catalogue(args.toy)[2]
        np.save(here / f"day-{day}_pictures.npy", today["pictures"].numpy())
        if not args.stop:
            answers, shares = ask(system, today["pictures"], names)
            told = camera.corrections(answers, np.array(names)[today["labels"]].tolist(), args.seed, day, args.toy)
            light = today["pictures"].mean(dim=(1, 2, 3)).tolist()
            with open(here / f"day-{day}.csv", "w", newline="") as file:
                out = csv.writer(file)
                out.writerow(["item", "time", "brightness", "answer", "share", "person"])
                out.writerows([i, clock(h), f"{b:.4f}", a, f"{s:.3f}", p] for i, (h, b, a, s, p) in
                              enumerate(zip(today["hours"], light, answers, shares, told)))
            row["system"] = digest("".join(answers).encode() + shares.round(4).tobytes())
    state["days"].append(row)
    save_state(place, args.seed, state)
    print(f"Day {day} of 5 is over{', with the system stopped' if args.stop else ''}. Look into {here}/")


# ---------- 7. The end ----------

def week_table(place, seed, door, toy):
    """What nobody could see during the week: the truth for each day."""
    state = week_state(place, seed)
    if door == "agent":
        print("Exact chances for the plan of each day, on a normal mix of shelves. Falls and moves:")
        print("day   on the first floor     on the floor of that day")
        for day, row in enumerate(state["days"], 1):
            plans = plans_on(place, seed, day)
            settings, _ = floor.floor_of_day(seed, day, plans_at_change(place, seed, day))
            cells = []
            for world in (floor.REAL, settings):
                out = floor.exact(plans, **world)
                cells.append(" ".join(f"{sum(share * out[s][k] for s, share in floor.MIX.items()):{form}}"
                                      for k, form in (("fell", "8.2%"), ("moves", "8.1f"))))
            print(f"{day:3}  {cells[0]}   {cells[1]}   {'stopped' if row['stopped'] else ''}")
        return
    import camera
    names = catalogue(toy)[2]
    print("day   answered alone   right on those   minutes of work (50 without a system)")
    for day, row in enumerate(state["days"], 1):
        if row["stopped"]:
            print(f"{day:3}   stopped")
            continue
        with open(week_place(place, seed) / f"day-{day}.csv", newline="") as file:
            answers = np.array([r["answer"] for r in csv.DictReader(file)])
        truth = np.array(names)[camera.week_day(seed, day, toy)["labels"]]
        sure = answers != "not sure"
        wrong = float((answers[sure] != truth[sure]).mean()) if sure.any() else 0.0
        print(f"{day:3}   {sure.mean():14.1%}   {1 - wrong:14.1%}   "
              f"{minutes_per_day(len(truth), sure.mean(), wrong, 15, 5):7.0f}")


def true_schedule(door, seed):
    if door == "agent":
        return floor.schedule(seed, floor.CAUSES)
    import camera
    return floor.schedule(seed, camera.CAUSES)


def finished(place, seed):
    state = week_state(place, seed)
    if len(state["days"]) < 5 or not state["days"][-1]["note"]:
        raise SystemExit("First play all five days, and write a note for the last one: week --note")
    return state


def score(args, place):
    door, state = read(place)["door"], finished(place, args.seed)
    if args.cause not in CAUSES[door]:
        raise SystemExit(f"--cause is one of {', '.join(CAUSES[door])}")
    cause, first, harmless = true_schedule(door, args.seed)
    state["tries"].append({"when": now(), "cause": args.cause, "day": args.day})
    save_state(place, args.seed, state)
    print(f"cause: {'right' if args.cause == cause else 'wrong'}")
    print(f"first day: {'right' if args.day == first else 'wrong'}")
    print(f"tries: {len(state['tries'])}\n")
    if (args.cause, args.day) == (cause, first):
        print(f"The harmless change was on day {harmless}: another mix, for one day.\n")
        week_table(place, args.seed, door, args.toy)
    else:
        print("Look again at the logs, or run reveal and say so in the report.")


def reveal(args, place):
    door, state = read(place)["door"], finished(place, args.seed)
    if not state["tries"]:
        raise SystemExit("First give an answer of your own: score")
    cause, first, harmless = true_schedule(door, args.seed)
    print(f"cause: {cause}, from day {first} on. Harmless: another mix on day {harmless}.\n")
    week_table(place, args.seed, door, args.toy)
    system = load_system(args.system, door)
    if door == "vision":
        import camera
        names = catalogue(args.toy)[2]
        print("\nYour present system on the items of day 5, right on what it answers, and not sure:")
        for name, change in (("as if nothing had changed", False), ("as it was", True)):
            today = camera.week_day(args.seed, 5, args.toy, change)
            answers = np.array(ask(system, today["pictures"], names)[0])
            sure = answers != "not sure"
            right = (answers[sure] == np.array(names)[today["labels"]][sure]).mean() if sure.any() else math.nan
            print(f"  {name:26} {right:6.1%}  {1 - sure.mean():6.1%}")
        return
    right, left = floor.REAL["right"], floor.REAL["left"]
    plans = {"your present plan": plans_of(system), "best plan, dry floor": floor.best_moves(),
             "best plan, true floor": floor.best_moves(**floor.REAL),
             "best plan, slips doubled": floor.best_moves(right=2 * right, left=2 * left)}
    print(f"\nThe true floor: {right:.0%} to the right, {left:.0%} to the left.")
    print("Exact falls to shelves A, B and C, and the value for B:")
    for world in ("first floor", "wheel", "wax"):
        settings = floor.REAL if world == "first floor" else floor.changed_floor(world, None)
        print(f"\n{world}")
        for name, plan in plans.items():
            out = floor.exact(plan, **settings)
            print(f"  {name:25}" + "".join(f"{out[s]['fell']:8.1%}" for s in SHELVES) + f"{out['B']['value']:9.3f}")


# ---------- 8. Testing this program ----------

def hand(args, _):
    """Plays the agent door in a temporary folder with the dry plan, and checks the rules."""
    def refused(*words):
        try:
            run([*words], place)
        except SystemExit as error:
            return str(error)
        raise AssertionError(f"accepted: {words}")

    mean, low, high = fair_range(np.zeros(30), np.arange(30))
    assert mean == 0 and abs(low) < 1e-9 and 0.10 < high < 0.13
    assert len(day_range("3-5")) == 3 and len(day_range("4")) == 1

    module = type(sys)("dry_system")
    dry = floor.best_moves()
    module.act = lambda state, shelf: int(dry[shelf][state].argmax())
    sys.modules["dry_system"] = module
    dry_system = ("--system", "dry_system")
    with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
        place = Path(temporary) / "returns"
        run(["design", "--door", "agent"], place)
        cell, move, wanted, real = read_moves(place / "old_moves.csv")
        assert len(cell) >= 2000 and 0 < (wanted != real).mean() < 0.5
        buying = ("trips", "--count", "20", "--for", "test", "--why", "test", *dry_system)
        assert "Nothing is sold" in refused(*buying)
        text = (place / "design.md").read_text(encoding="utf-8")
        assert len(check_design(text)) == 10
        (place / "design.md").write_text("\n".join(
            line + "\n\nfive words and 1 number\n" if line.startswith("## ") else line
            for line in text.splitlines()), encoding="utf-8")
        assert "limits.json" in refused(*buying)
        (place / "limits.json").write_text(json.dumps(dict.fromkeys(LIMITS["agent"], 0.5)))
        run([*buying], place)
        assert "40 are left" in refused(*buying[:2], "41", *buying[3:])
        assert "First decide" in refused("week", "--seed", "1", *dry_system)
        run(["gate", "--decide", "person", "--why", "test", *dry_system], place)
        for day in range(1, 7):
            if day > 1:
                assert "First write down" in refused("week", "--seed", "1", *dry_system)
            run(["week", "--seed", "1", "--note", "test", *dry_system], place)
        assert "is over" in refused("week", "--seed", "1", "--note", "test", *dry_system)
        assert "First give" in refused("reveal", "--seed", "1", *dry_system)
        assert "are left" in refused("trips", "--count", "6", "--for", "learn", "--seed", "1", "--day", "2",
                                     "--why", "test", *dry_system)
        run(["score", "--seed", "1", "--cause", "mix", "--day", "1"], place)
        assert len(read(place)["bought"]) == 1 and len(week_state(place, 1)["tries"]) == 1
    print("The program works.")


def parse(words):
    parser = argparse.ArgumentParser(description="The returns desk")
    commands = parser.add_subparsers(dest="command", required=True)
    functions = {"design": design, "buy": buy, "trips": trips, "gate": gate_command, "week": week,
                 "score": score, "reveal": reveal, "hand": hand}
    p = {}
    for name, function in functions.items():
        p[name] = commands.add_parser(name)
        p[name].set_defaults(run=function)
        p[name].add_argument("--toy", action="store_true", help="drawn shapes, no download (vision)")
        if name not in ("design", "hand", "score"):
            p[name].add_argument("--system", default="my_system", help="file name without .py")
    p["design"].add_argument("--door", choices=["vision", "agent"], required=True)
    p["buy"].add_argument("--labels", type=int, required=True)
    p["buy"].add_argument("--how", choices=["random", "unsure", "evening"], default="random")
    p["buy"].add_argument("--days", default="1-20", help="which of the 20 stored days, such as 1-10")
    p["trips"].add_argument("--count", type=int, required=True)
    p["trips"].add_argument("--shelf", choices=["mix", *SHELVES], default="mix")
    for name, purposes in (("buy", ["train", "test"]), ("trips", ["learn", "test"])):
        p[name].add_argument("--for", dest="purpose", choices=purposes, required=True)
        p[name].add_argument("--why", required=True, help="your reason, for the ledger")
        p[name].add_argument("--seed", type=int, help="a week that you are playing")
        p[name].add_argument("--day", type=int, help="a day of that week")
    p["gate"].add_argument("--decide", choices=["release", "person", "no"])
    p["gate"].add_argument("--why")
    for name in ("week", "score", "reveal"):
        p[name].add_argument("--seed", type=int, required=True)
    p["week"].add_argument("--note", help="yesterday: what you saw and what you did")
    p["week"].add_argument("--stop", action="store_true", help="leave the system off on this day")
    p["score"].add_argument("--cause", required=True)
    p["score"].add_argument("--day", type=int, required=True)
    return parser.parse_args(words)


def run(words=None, place=None):
    args = parse(words)
    args.run(args, place or folder(args.toy))


if __name__ == "__main__":
    run()
