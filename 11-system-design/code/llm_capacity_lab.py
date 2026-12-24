"""The full simulation has not been run yet; the sums and a very short simulation were tried on toy input.

How many GPUs does a chat service need, and should they share one pool? Lesson 11.16.

python code/llm_capacity_lab.py          # plain Python, no model and no GPU

Part 1 and 2 are sums. Part 3 is a SIMULATION: it moves a clock forward by the paper limits of
lesson 7.18, slowed down by REAL. It does not measure a server.
"""
import random
from collections import deque

from queue_lab import percentile, simulate_queue
from sums_lab import machines, monthly_cost, peak_rate

# Qwen3-8B and one H100, exactly as in lesson 7.18. Change them to your own model, GPU and price.
WEIGHTS = 8_190_735_360                      # numbers in the model
WEIGHT_BYTES = WEIGHTS * 2                   # bfloat16
TOKEN_BYTES = 2 * 36 * 8 * 128 * 2           # keys and values of one token
CACHE_BYTES = 80e9 * 0.9 - WEIGHT_BYTES      # memory left for the KV cache
BANDWIDTH, FLOPS = 3.35e12, 1979e12 / 2      # bytes a second, operations a second
GPU_HOUR = 5.49                              # dollars, together.ai/pricing, read on 23 December 2026

REAL = 0.7                                   # share of the paper speed that a server reaches: a GUESS, measure yours
LINK = 10e9                                  # bytes a second between two machines: an example


# ---------- 1. Sums ----------
def fits(tokens):
    """How many requests of this many tokens fit in the cache memory of one GPU."""
    return int(CACHE_BYTES // (tokens * TOKEN_BYTES))


def read_seconds(tokens):
    """Least time to read tokens that are not in the prefix cache."""
    return 2 * WEIGHTS * tokens / FLOPS


def step_seconds(cached_tokens):
    """Least time for one writing step of a group that holds this many tokens in total."""
    return (WEIGHT_BYTES + cached_tokens * TOKEN_BYTES) / BANDWIDTH


def plan(rate, read, cached, written, speed, fill=0.7, spare=2):
    """GPUs needed at `rate` requests a second.

    read: tokens in the prompt; cached: how many of them come from the prefix cache;
    speed: tokens a second promised to each user; fill: share of a GPU we plan to use.
    The three "by_" numbers are before `fill`. Shared prefix memory is counted once for every request.
    """
    tokens = read + written
    group = fits(tokens)
    if group == 0:
        raise ValueError(f"one request of {tokens} tokens does not fit on this GPU")
    running = rate * written / speed                             # Little's law
    by_memory = running / group
    by_writing = rate * written / (group / step_seconds(group * tokens))
    by_reading = rate * read_seconds(read - cached)
    need = max(by_memory, by_writing + by_reading)
    gpus = machines(need, 1.0, fill, 0)
    return {"running": running, "group": group, "by_memory": by_memory, "by_writing": by_writing,
            "by_reading": by_reading, "gpus": gpus, "with_spares": gpus + spare}


# ---------- 2. One GPU, step by step ----------
def simulate_gpu(requests, chunk=None, real=REAL):
    """Runs one GPU with continuous batching.

    requests: list of (arrival, tokens to read, tokens in the whole prompt, tokens to write), by arrival.
    chunk: most tokens read in one step; None reads all waiting prompts at once.
    A request with nothing to read has already written its first token elsewhere, at its arrival time.
    Returns for each request (time of first token, longest pause between tokens, time finished).
    """
    waiting, running, now, room = deque(enumerate(requests)), [], 0.0, CACHE_BYTES // TOKEN_BYTES
    out = [None] * len(requests)
    while waiting or running:
        if not running:
            now = max(now, waiting[0][1][0])
        while waiting and waiting[0][1][0] <= now:
            i, (arrival, read, prompt, written) = waiting[0]
            if prompt + written > room:
                if not running:
                    raise ValueError(f"request {i} does not fit on one GPU")
                break                                            # no memory: it waits, and so do those behind it
            waiting.popleft()
            room -= prompt + written
            x = {"i": i, "read": read, "held": prompt, "size": prompt + written, "left": written,
                 "first": None, "last": None, "pause": 0.0}
            if read == 0:
                x.update(first=arrival, last=arrival, left=written - 1)
            running.append(x)

        writers = [x for x in running if x["read"] == 0]
        budget = chunk if chunk is not None else float("inf")
        work, readers_done = 0, []
        for x in running:
            if x["read"] and budget > 0:
                part = min(x["read"], budget)
                x["read"], budget, work = x["read"] - part, budget - part, work + part
                if x["read"] == 0:
                    readers_done.append(x)
        now += (read_seconds(work) + (step_seconds(sum(x["held"] for x in writers)) if writers else 0)) / real

        for x in writers + readers_done:                         # reading the last piece gives the first token
            if x["left"] > 0:
                if x["first"] is None:
                    x["first"] = now
                else:
                    x["pause"] = max(x["pause"], now - x["last"])
                x["last"], x["held"], x["left"] = now, x["held"] + 1, x["left"] - 1
            if x["left"] == 0:
                out[x["i"]] = (x["first"], x["pause"], x["last"])
                room += x["size"]
        running = [x for x in running if x["left"] > 0]
    return out


# ---------- 3. Pools ----------
def make_traffic(rate, seconds, long_share, seed):
    """Made-up traffic. Short: 3,000 tokens, 2,400 from the cache. Long: 30,000 tokens, 2,400 from the cache."""
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > seconds:
            return out
        prompt = 30_000 if rng.random() < long_share else 3_000
        written = min(1200, 1 + int(rng.expovariate(1 / 300)))
        out.append((t, prompt - 2_400, prompt, written))


def spread(requests, gpus, chunk):
    """Deals the requests out to the GPUs in turn, like cards, and runs each GPU."""
    out = [None] * len(requests)
    for g in range(gpus):
        ids = range(g, len(requests), gpus)
        for i, result in zip(ids, simulate_gpu([requests[i] for i in ids], chunk)):
            out[i] = result
    return out


def shared(requests, gpus, chunk=None):
    return spread(requests, gpus, chunk)


def by_length(requests, gpus, long_gpus, chunk=None, limit=8_000):
    """Long prompts get their own GPUs."""
    out = [None] * len(requests)
    for is_long, count in ((False, gpus - long_gpus), (True, long_gpus)):
        ids = [i for i, r in enumerate(requests) if (r[2] > limit) == is_long]
        for i, result in zip(ids, spread([requests[i] for i in ids], count, chunk)):
            out[i] = result
    return out


def read_then_write(requests, gpus, reading_gpus):
    """Some GPUs only read. The keys and values then travel to a GPU that only writes."""
    service = [read_seconds(r[1]) / REAL for r in requests]
    waits = simulate_queue([r[0] for r in requests], service, reading_gpus)
    first = [r[0] + w + s for r, w, s in zip(requests, waits, service)]
    move = [r[2] * TOKEN_BYTES / LINK for r in requests]
    order = sorted(range(len(requests)), key=lambda i: first[i] + move[i])
    moved = [(first[i] + move[i], 0, requests[i][2], max(2, requests[i][3])) for i in order]
    out = [None] * len(requests)
    for i, (start, pause, end) in zip(order, spread(moved, gpus - reading_gpus, None)):
        out[i] = (first[i], max(pause, move[i]), end)            # the user also waits while the cache moves
    return out


def scores(requests, results, promise=1 / 30):
    """Seconds to first token (slowest 5%), longest pause (slowest 5%), share of users at the promised speed."""
    first = [f - r[0] for r, (f, _, _) in zip(requests, results)]
    kept = [(e - f) / max(1, r[3] - 1) <= promise for r, (f, _, e) in zip(requests, results)]
    return percentile(first, 95), percentile([p for _, p, _ in results], 95), sum(kept) / len(kept)


def main():
    peak = peak_rate(1e6 * 5, 3)
    base = dict(rate=peak, read=3000, cached=2400, written=300, speed=30)
    print("--- 1. Sums at the busiest hour, before and after planning to fill 70%")
    cases = {"as in the brief": {}, "nothing from the cache": {"cached": 0}, "300 -> 600 written": {"written": 600},
             "900 thinking tokens": {"written": 1200}, "peak 2 times the average": {"rate": peak * 2 / 3},
             "peak 5 times the average": {"rate": peak * 5 / 3}}
    for name, change in cases.items():
        p = plan(**{**base, **change})
        print(f"{name:<26} in progress {p['running']:>7,.0f}   memory {p['by_memory']:>5.1f}   writing {p['by_writing']:>5.1f}"
              f"   reading {p['by_reading']:>4.1f}   GPUs {p['gpus']:>4}   a month ${monthly_cost(p['with_spares'], GPU_HOUR):>10,.0f}")

    print("\n--- 2. The largest piece of a long prompt that still keeps 30 tokens a second, on paper")
    group = fits(3300)
    print(f"{int((1 / 30 - step_seconds(group * 3300)) / read_seconds(1))} tokens a step, with {group} requests in the group")

    print(f"\n--- 3. SIMULATION: 6 GPUs at {REAL:.0%} of paper speed, 120 seconds, lowest to highest of 5 sets of traffic")
    print(f"{'long prompts':<14}{'design':<34}{'first token, slowest 5%':>26}{'pause, slowest 5%':>22}{'at promised speed':>22}")
    options = {
        "shared, whole prompts": lambda r: shared(r, 6),
        "shared, pieces of 512 tokens": lambda r: shared(r, 6, 512),
        "own GPU for long prompts": lambda r: by_length(r, 6, 1, 512),
        "1 reads, 5 write": lambda r: read_then_write(r, 6, 1),
        "2 read, 4 write": lambda r: read_then_write(r, 6, 2),
    }
    rate = 6 * peak / plan(**base)["gpus"]                       # the share of the peak that falls on 6 GPUs
    for long_share in (0.0, 0.01, 0.03):
        traffic = [make_traffic(rate, 120, long_share, seed) for seed in range(5)]
        for name, run in options.items():
            columns = list(zip(*(scores(r, run(r)) for r in traffic)))
            print(f"{long_share:<14.0%}{name:<34}" + "".join(f"{min(c):>12.3f} to {max(c):<8.3f}" for c in columns))


if __name__ == "__main__":
    main()
