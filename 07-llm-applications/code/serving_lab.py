"""Not run yet. Serving sums, a SIMULATION of static and continuous batching, and a cost calculator.

python code/serving_lab.py          # plain Python, no packages, no model and no GPU

The simulation does not measure a real server. It turns the sums from lesson 7.18 into a clock.
To measure a real one, use `vllm bench serve`, as shown in the lesson.
"""
import random
from collections import deque

# ---------- 1. Inputs. Change these to your own model, GPU and prices ----------
# Qwen3-8B, from https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
PARAMS, LAYERS, KV_HEADS, HEAD_DIM = 8_190_735_360, 36, 8, 128
BYTES = 2                                          # bfloat16
# One H100 SXM, from https://www.nvidia.com/en-us/data-center/h100/ (bfloat16 speed is half the "with sparsity" figure)
GPU_MEMORY, BANDWIDTH, FLOPS = 80e9, 3.35e12, 1979e12 / 2
# Dollars per million tokens, read on 23 December 2026: (read, read again from the cache, written)
PRICES = {
    "Qwen3.5 9B, Together AI": (0.17, 0.17, 0.25),              # no price for cached tokens listed
    "DeepSeek V4.1 Flash, Together AI": (0.30, 0.006, 1.20),
    "Claude Haiku 5.5, Anthropic": (0.10, 0.01, 0.50),          # writing to the cache costs 0.125
    "Claude Sonnet 5.6, Anthropic": (2.00, 0.10, 10.00),        # writing to the cache costs 2.50
}
GPU_HOUR = 5.49                                    # one H100, https://www.together.ai/pricing
HOURS = 730                                        # an average month


# ---------- 2. The sums ----------
def kv_bytes(tokens, layers=LAYERS, heads=KV_HEADS, head_dim=HEAD_DIM, size=BYTES):
    """Memory for the keys and values of this many tokens."""
    return 2 * layers * heads * head_dim * size * tokens


def tokens_that_fit(memory=GPU_MEMORY, share=0.9):
    """Tokens of cache that fit next to the weights, using this share of the GPU's memory."""
    return (memory * share - PARAMS * BYTES) / kv_bytes(1)


def read_seconds(tokens):
    """The least time to read a prompt: two operations for each weight and token, at the full speed on paper."""
    return 2 * PARAMS * tokens / FLOPS


def step_seconds(cached_tokens):
    """The least time for one writing step: all weights and all cached tokens must come out of memory once."""
    return (PARAMS * BYTES + kv_bytes(cached_tokens)) / BANDWIDTH


# ---------- 3. Batching, counted in steps ----------
def trace(lengths, slots, continuous):
    """Which request sits in each slot at each step. All requests are waiting at the start."""
    waiting, left = deque(enumerate(lengths)), [None] * slots
    rows = []
    while waiting or any(left):
        if continuous or not any(left):
            for s in range(slots):
                if left[s] is None and waiting:
                    left[s] = list(waiting.popleft())
        rows.append([x[0] if x else None for x in left])
        for s, x in enumerate(left):
            if x:
                x[1] -= 1
                if x[1] == 0:
                    left[s] = None
    return rows


# ---------- 4. The same thing with a clock (a simulation) ----------
def make_requests(rate, count, seed=0):
    """Made-up traffic: (arrival time, tokens to read, tokens to write). A few replies are much longer than the rest."""
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(count):
        t += rng.expovariate(rate)
        out.append((t, rng.randint(200, 2000), min(1000, 1 + int(rng.expovariate(1 / 150)))))
    return out


def simulate(requests, slots, continuous):
    """Returns the wait for the first token of each request, the finish times, and the share of slots in use."""
    waiting, running, now = deque(enumerate(requests)), [], 0.0
    first, finish, used, steps = {}, {}, 0, 0
    while waiting or running:
        if not running and waiting[0][1][0] > now:
            now = waiting[0][1][0]                 # nothing to do: jump to the next arrival
        joined = []
        if continuous or not running:
            while waiting and waiting[0][1][0] <= now and len(running) + len(joined) < slots:
                i, (_, read, write) = waiting.popleft()
                joined.append([i, read, write])
        now += read_seconds(sum(r for _, r, _ in joined))      # the others stand still while new prompts are read
        running += joined
        now += step_seconds(sum(size for _, size, _ in running))
        used, steps = used + len(running), steps + 1
        for x in running:
            first.setdefault(x[0], now - requests[x[0]][0])
            x[1], x[2] = x[1] + 1, x[2] - 1
            if x[2] == 0:
                finish[x[0]] = now
        running = [x for x in running if x[2] > 0]
    return [first[i] for i in range(len(requests))], [finish[i] for i in range(len(requests))], used / (steps * slots)


def percentile(values, share):
    return sorted(values)[min(len(values) - 1, int(share * len(values)))]


# ---------- 5. Money ----------
def cost_per_request(read, written, prices, cached=0):
    """Dollars. `cached` is how many of the tokens read are charged at the cached price."""
    p_read, p_cached, p_write = prices
    return ((read - cached) * p_read + cached * p_cached + written * p_write) / 1e6


def own_gpu_per_million(tokens_per_second, busy, gpu_hour=GPU_HOUR):
    """Dollars per million tokens written on your own GPU, if it is busy this share of the time."""
    return gpu_hour / (tokens_per_second * 3600 * busy) * 1e6


def main():
    print("--- 1. Memory (sums, not measurements)")
    print(f"weights {PARAMS * BYTES / 1e9:.1f} GB; cache {kv_bytes(1):,} bytes a token")
    for tokens in (1_000, 2_050, 8_192, 40_960):
        print(f"   {tokens:>6,} tokens: {kv_bytes(tokens) / 1e9:.2f} GB, at most {int(tokens_that_fit() // tokens):>4} at once")

    print("\n--- 2. Speed limits on paper (real servers are slower)")
    print(f"reading 2,000 tokens: {read_seconds(2000) * 1000:.0f} ms at least")
    for batch in (1, 8, 32, 128):
        t = step_seconds(batch * 2000)
        print(f"   writing for {batch:>3} requests of 2,000 tokens: step {t * 1000:.1f} ms, "
              f"{1 / t:.0f} tokens a second each, {batch / t:,.0f} in total")

    print("\n--- 3. Four requests, two slots, counted in steps (made-up example)")
    for name, continuous in (("static", False), ("continuous", True)):
        rows = trace([2, 6, 3, 1], 2, continuous)
        print(f"{name}: {len(rows)} steps")
        for s in range(2):
            print("   slot", s + 1, " ".join("." if r[s] is None else "ABCD"[r[s]] for r in rows))

    print("\n--- 4. SIMULATION: 2,000 made-up requests, 32 slots, 5 sets of traffic for each rate")
    print(f"{'requests a second':<20}{'batching':<12}{'slots in use':>13}{'tokens/s':>10}{'first token, middle':>21}{'slowest 5%':>12}")
    for rate in (2, 5, 10, 20):
        for name, continuous in (("static", False), ("continuous", True)):
            runs = []
            for seed in range(5):
                requests = make_requests(rate, 2000, seed)
                wait, finish, used = simulate(requests, 32, continuous)
                runs.append((used, sum(w for _, _, w in requests) / max(finish), percentile(wait, 0.5), percentile(wait, 0.95)))
            columns = [(min(c), max(c)) for c in zip(*runs)]
            print(f"{rate:<20}{name:<12}" + "   ".join(f"{lo:.3g} to {hi:.3g}" for lo, hi in columns))

    print("\n--- 5. Cost of a million requests: 2,000 tokens read (1,800 of them the same every time), 50 written")
    for name, prices in PRICES.items():
        print(f"   {name:<36}{1e6 * cost_per_request(2000, 50, prices):>10,.2f}"
              f"{1e6 * cost_per_request(2000, 50, prices, cached=1800):>12,.2f} with a full cache hit")
    print(f"own GPU: {GPU_HOUR * HOURS:,.2f} a month")
    for busy in (1.0, 0.5, 0.2, 0.05):
        print(f"   2,000 tokens a second (an assumption), busy {busy:.0%}: "
              f"{own_gpu_per_million(2000, busy):.2f} dollars per million tokens written")


if __name__ == "__main__":
    main()
