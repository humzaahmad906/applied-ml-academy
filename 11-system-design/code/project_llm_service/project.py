"""Tried on the example brief with a few settings, against no real server. Project 2, lesson 11.24: design an LLM service.

python code/project_llm_service/project.py sums                         # load, memory, speed and GPUs for each kind of traffic
python code/project_llm_service/project.py routes                       # quality and share sent on: small, router, cascade, large
python code/project_llm_service/project.py cost --chat router --documents cascade --night small --gpus 7
python code/project_llm_service/project.py day --gpus 7 --lost 1 --surge 2 --chat router --documents cascade --night small

--scale 10 multiplies all traffic, --api-price 3 multiplies all API prices.
Option A: the small model on your own GPUs, the large one from an API. Option B: both from an API.
`day` is a SIMULATION in steps of one minute. It uses paper limits times REAL and measures no server.
"""
import argparse
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brief import BATCH, KINDS, LARGE_API, MONEY_LIMIT, NIGHT_HOURS, PEOPLE, PERSON, SMALL_API
from llm_capacity_lab import GPU_HOUR, REAL, plan
from sums_lab import machines, monthly_cost, peak_rate

DAYS = 730 / 24                                   # days in an average month
DESIGNS = ("small", "router", "cascade", "large")
WAIT_LIMIT = 1.0                                  # seconds a chat may wait in line; more is refused
DOCS_LATE = 20.0                                  # seconds a document may wait in line


# ---------- Routing ----------
def route(kind, design):
    """Returns (share of requests the small model answers, share the large model answers, share right)."""
    p = kind.small_right
    if design == "small":
        return 1.0, 0.0, p
    if design == "large":
        return 0.0, 1.0, p * kind.keeps + (1 - p) * kind.repairs
    caught, alarms = kind.router if design == "router" else kind.cascade
    sent = (1 - p) * caught + p * alarms
    right = p * (1 - alarms) + (1 - p) * caught * kind.repairs + p * alarms * kind.keeps
    return (1.0 if design == "cascade" else 1 - sent), sent, right


# ---------- Capacity ----------
def busiest_rate(kind):
    """Requests a second at the busiest time. The night work is spread over its window."""
    if kind.can_wait:
        hours = (NIGHT_HOURS[1] - NIGHT_HOURS[0]) % 24
        return kind.per_day / (hours * 3600)
    return peak_rate(kind.per_day, kind.peak_factor)


def load(kind, share=1.0):
    """(GPUs filled by memory, GPUs kept busy at REAL speed) at the busiest time of this kind."""
    p = plan(busiest_rate(kind) * share, kind.read, kind.cached, kind.written, kind.speed)
    return p["by_memory"], (p["by_writing"] + p["by_reading"]) / REAL


def gpus_needed(kinds, shares, fill=0.7, spare=2):
    """Day work and night work do not meet at the peak, so we take the larger of the two."""
    needs = []
    for waits in (False, True):
        loads = [load(k, s) for k, s in zip(kinds, shares) if k.can_wait == waits]
        needs.append(max(sum(m for m, _ in loads), sum(t for _, t in loads)))
    return machines(max(needs), 1.0, fill, spare)


# ---------- Money ----------
def tokens_price(kind, prices):
    """Dollars for one request at an API."""
    read, cached, written = prices
    dollars = ((kind.read - kind.cached) * read + kind.cached * cached + kind.written * written) / 1e6
    return dollars * (BATCH if kind.can_wait else 1)


def cost_sheet(kinds, designs, gpus, api_price=1.0):
    """Dollars a month for both options, line by line."""
    small = large = 0.0
    for kind, design in zip(kinds, designs):
        s, l, _ = route(kind, design)
        month = kind.per_day * DAYS
        small += month * s * tokens_price(kind, SMALL_API) * api_price
        large += month * l * tokens_price(kind, LARGE_API) * api_price
    sheet = {"A": {"GPUs": monthly_cost(gpus, GPU_HOUR)}, "B": {"small model, API": small}}
    for option, lines in sheet.items():
        lines["large model, API"] = large
        lines["people"] = PEOPLE[option] * PERSON
        lines["total"] = sum(lines.values())
    return sheet


# ---------- One day, minute by minute ----------
def poisson(rng, mean):
    """A random count with this mean (the normal curve is close enough for large means)."""
    if mean > 50:
        return max(0, round(rng.gauss(mean, math.sqrt(mean))))
    count, p, floor = 0, rng.random(), math.exp(-mean)
    while p > floor:
        count, p = count + 1, p * rng.random()
    return count


def day_shape(peak_factor):
    """Load divided by the daily average for each minute: a smooth curve with its top at 20:00."""
    sharp = 0.0
    while True:
        curve = [math.exp(sharp * (math.cos(2 * math.pi * (m - 1200) / 1440) - 1)) for m in range(1440)]
        average = sum(curve) / 1440
        if 1 / average >= peak_factor:
            return [c / average for c in curve]
        sharp += 0.05


def simulate_day(kinds, shares, gpus, seed, lost=1, surge=1.0):
    """From noon to noon. Chat goes first, then documents, then the night work.

    From 20:00 to 20:40, `lost` GPUs are gone and chat is `surge` times as busy.
    Work is counted in GPU-seconds: for each request the larger of its share of memory and its share of time.
    Adding these is a little too careful when different kinds meet on one GPU.
    """
    rng = random.Random(seed)
    unit = {k.name: max(load(k)) / busiest_rate(k) for k in kinds}
    shape = {k.name: day_shape(k.peak_factor) for k in kinds if not k.can_wait}
    backlog = {k.name: 0.0 for k in kinds}
    asked = refused = 0
    late_docs = documents = 0
    waits, ready = [], None
    for step in range(1440):
        minute = (720 + step) % 1440
        trouble = 1200 <= minute < 1240
        alive = max(0, gpus - lost) if trouble else gpus
        room = alive * 60.0
        for kind, share in zip(kinds, shares):
            name = kind.name
            if kind.can_wait:
                if minute == NIGHT_HOURS[0] * 60:
                    backlog[name] += kind.per_day * share * unit[name]
            else:
                busy = surge if trouble and name == "chat" else 1.0
                new = poisson(rng, kind.per_day / 1440 * shape[name][minute] * share * busy)
                backlog[name] += new * unit[name]
            done = min(room, backlog[name])
            room, backlog[name] = room - done, backlog[name] - done
            if name == "chat":
                asked += new
                over = max(0.0, backlog[name] - WAIT_LIMIT * alive)
                refused += over / unit[name]
                backlog[name] -= over
                waits.append(backlog[name] / alive if alive else WAIT_LIMIT)
            elif not kind.can_wait:
                documents += new
                late_docs += new if backlog[name] / max(1, alive) > DOCS_LATE else 0
            elif ready is None and step > 600 and backlog[name] <= 0:
                ready = step
    clock = "not ready" if ready is None else f"{(720 + ready) // 60 % 24:02d}:{(720 + ready) % 60:02d}"
    return {"chat refused %": 100 * refused / max(1, asked), "longest chat wait": max(waits),
            "documents late %": 100 * late_docs / max(1, documents), "night ready": clock}


# ---------- Commands ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("sums", "routes", "cost", "day"))
    parser.add_argument("--gpus", type=int, help="with spares; default: what the sums say")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--api-price", type=float, default=1.0)
    parser.add_argument("--lost", type=int, default=1, help="GPUs lost from 20:00 to 20:40")
    parser.add_argument("--surge", type=float, default=1.0, help="chat traffic in those minutes, times this")
    for kind in KINDS:
        parser.add_argument(f"--{kind.name}", choices=DESIGNS, default="small")
    args = parser.parse_args()
    kinds = [replace(k, per_day=k.per_day * args.scale) for k in KINDS]
    designs = [getattr(args, k.name) for k in kinds]
    shares = [route(k, d)[0] for k, d in zip(kinds, designs)]
    gpus = args.gpus or gpus_needed(kinds, shares)

    if args.command == "sums":
        for kind in kinds:
            memory, speed = load(kind)
            print(f"{kind.name:<11}{busiest_rate(kind):>8.2f} a second at the top   by memory {memory:>6.2f}   by speed {speed:>6.2f} GPUs")
        print(f"all of it on the small model, 70% full, with 2 spares: {gpus_needed(kinds, [1] * len(kinds))} GPUs")
    elif args.command == "routes":
        for kind in kinds:
            for design in DESIGNS:
                _, sent, right = route(kind, design)
                verdict = "meets" if right >= kind.target else "misses"
                print(f"{kind.name:<11}{design:<9} to the large model {sent:>6.1%}   right {right:>6.1%}   {verdict} {kind.target:.0%}")
    elif args.command == "cost":
        for option, lines in cost_sheet(kinds, designs, gpus, args.api_price).items():
            print(f"option {option}, limit ${MONEY_LIMIT:,}" + (f", {gpus} GPUs" if option == "A" else ""))
            for name, dollars in lines.items():
                print(f"   {name:<20}${dollars:>10,.0f}")
    else:
        print(f"option A, {gpus} GPUs, {args.lost} lost and chat times {args.surge:g} from 20:00 to 20:40, 5 random days")
        for seed in range(5):
            result = simulate_day(kinds, shares, gpus, seed, args.lost, args.surge)
            print("   " + "   ".join(f"{k}: {v if isinstance(v, str) else format(v, '.2f')}" for k, v in result.items()))


if __name__ == "__main__":
    main()
