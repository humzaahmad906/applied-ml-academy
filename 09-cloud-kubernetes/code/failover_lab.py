"""Lab for lesson 9.39. The parts were tried on toy settings; no cloud was used.

    python code/failover_lab.py plans                  four ways to stand by, with random waits for GPUs
    python code/failover_lab.py plans --gpu-wait 30    the same when machines are easy to get
    python code/failover_lab.py copies                 how much data a copy loses
    python code/failover_lab.py drill                  two small servers on this computer; one is stopped

Minutes of people, waits for GPUs and loads are example values. Put in your own.
Left out: the way back, half-broken regions, and users who give up.
"""

import argparse
import random
import statistics
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOUR_PRICE = 0.8048                 # dollars, one g6.xlarge in Virginia, see lesson 9.9
MONTH = 730                         # hours


@dataclass(frozen=True)
class Plan:
    running: int                    # machines that already serve in region B
    built: bool                     # network, roles and services exist in region B
    person: bool = True             # a person decides to switch


PLANS = {
    "backup and restore": Plan(running=0, built=False),
    "pilot light": Plan(running=0, built=True),
    "warm standby": Plan(running=1, built=True),
    "active in both": Plan(running=4, built=True, person=False),
}


def recovery(plan, gpu_wait, needed=4, notice=10, decide=20, build=25, load=15, test=10, switch=2.5):
    """Return (minutes until the first answer, minutes until full capacity)."""
    if not plan.person:
        return switch, switch if plan.running >= needed else switch + gpu_wait + load
    start = notice + decide + (0 if plan.built else build)
    full = start + gpu_wait + load + test + switch
    if plan.running == 0:
        return full, full
    first = start + switch
    return first, first if plan.running >= needed else full


def extra_cost(running):
    """Dollars a month for machines that stand by."""
    return running * HOUR_PRICE * MONTH


def machines(needed, regions):
    """Machines in all regions together, if any one region may fail and all regions serve."""
    if regions < 2:
        raise ValueError("one region cannot survive the loss of one region")
    return regions * -(-needed // (regions - 1))


def data_loss(moment, every, takes):
    """Minutes of data lost if the region fails at `moment`. A copy starts at 0, every, 2 * every...

    A copy holds the state of its start, and counts only if it is finished.
    """
    if moment < takes:
        raise ValueError("no copy was finished yet")
    last = int((moment - takes) // every) * every
    return moment - last


def plans(args):
    rng = random.Random(args.seed)
    waits = [rng.expovariate(1 / args.gpu_wait) for _ in range(args.runs)]     # the same for all plans
    print(f"{args.runs} lost regions, average wait for GPUs {args.gpu_wait:g} minutes\n")
    print(f"{'plan':20} {'extra $/month':>13} {'first answer':>13} {'full: median':>13} {'full: 9 of 10':>14}")
    for name, plan in PLANS.items():
        results = [recovery(plan, wait) for wait in waits]
        first = statistics.median(result[0] for result in results)
        full = sorted(result[1] for result in results)
        print(f"{name:20} {extra_cost(plan.running):13,.0f} {first:9.0f} min {statistics.median(full):9.0f} min "
              f"{full[int(0.9 * len(full))]:10.0f} min")


def copies(args):
    rng = random.Random(args.seed)
    print(f"{'copy':34} {'average loss':>13} {'worst seen':>11} {'every + takes':>14}")
    for name, every, takes in (("each night, takes 40 minutes", 1440, 40),
                               ("each night, takes 6 hours", 1440, 360),
                               ("each hour, takes 5 minutes", 60, 5)):
        losses = [data_loss(rng.uniform(10_000, 20_000), every, takes) for _ in range(args.runs)]
        print(f"{name:34} {statistics.mean(losses):9.0f} min {max(losses):7.0f} min {every + takes:10} min")


def serve(name):
    """Start one 'region' on a free port of this computer."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(name.encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def ask(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=0.3) as answer:
            return answer.read().decode()
    except OSError:
        return None


def drill_once(interval, failures, ttl, rng):
    """Stop region A at a random moment. Return the seconds until the client gets an answer again."""
    a, b = serve("A"), serve("B")
    record = {"port": a.server_port}                    # what the DNS server answers
    done = threading.Event()

    def checker():
        missed = 0
        while not done.wait(interval):
            missed = 0 if ask(a.server_port) else missed + 1
            if missed >= failures:
                record["port"] = b.server_port

    threading.Thread(target=checker, daemon=True).start()
    try:
        stop_at = time.monotonic() + ttl + rng.uniform(0, interval + ttl)
        stopped, cached, expires = None, None, 0.0
        while True:
            now = time.monotonic()
            if stopped is None and now >= stop_at:
                a.shutdown()
                a.server_close()
                stopped = time.monotonic()
            if now >= expires:                          # the client's own DNS cache
                cached, expires = record["port"], now + ttl
            answer = ask(cached)
            if stopped is not None and answer == "B":
                return time.monotonic() - stopped
            if stopped is not None and now - stopped > 60:
                raise RuntimeError("region B never answered")
            time.sleep(0.02)
    finally:
        done.set()
        b.shutdown()
        b.server_close()


def drill(args):
    rng = random.Random(args.seed)
    longest = args.interval * args.failures + args.ttl
    print(f"check every {args.interval:g} s, {args.failures} failures, TTL {args.ttl:g} s: "
          f"plan with {longest:g} s")
    for number in range(args.rounds):
        print(f"  drill {number + 1}: {drill_once(args.interval, args.failures, args.ttl, rng):.1f} s without answers")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("plans", "copies", "drill"))
    parser.add_argument("--gpu-wait", type=float, default=240, help="average minutes until GPUs are there")
    parser.add_argument("--runs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between health checks")
    parser.add_argument("--failures", type=int, default=3)
    parser.add_argument("--ttl", type=float, default=2.0, help="seconds that a client remembers an address")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    {"plans": plans, "copies": copies, "drill": drill}[args.part](args)


if __name__ == "__main__":
    main()
