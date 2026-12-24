"""Lesson 6.15: fast attention. The memory and timing lab in this file has not been run yet.

python code/flash_lab.py check            # the hand sums, tiled attention against plain attention, SDPA against both
python code/flash_lab.py memory           # peak memory and time of plain attention against SDPA as the context grows
python code/flash_lab.py memory --compile # add a third column: plain attention passed through torch.compile

Nothing here is imported by other lessons.
"""
import argparse
import logging
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ---------- 1. The online softmax on plain numbers ----------
def online_weighted_sum(score_blocks, value_blocks):
    """Softmax-weighted sum of scalar values, seen one block at a time.

    Returns the answer and, for each block, the running (m, l, o) after it,
    so the lesson's hand sums can be checked line by line.
    """
    m, l, o = -math.inf, 0.0, 0.0
    steps = []
    for scores, values in zip(score_blocks, value_blocks):
        m_new = max(m, max(scores))
        shrink = math.exp(m - m_new)                       # 0 on the first block, because m is -inf
        l = l * shrink + sum(math.exp(s - m_new) for s in scores)
        o = o * shrink + sum(math.exp(s - m_new) * v for s, v in zip(scores, values))
        m = m_new
        steps.append((m, l, o))
    return o / l, steps


# ---------- 2. Tiled attention in NumPy (the FlashAttention forward pass, without a GPU) ----------
def plain_attention_np(q, k, v, causal=True):
    """q, k: [N, d]; v: [N, d_v]. Builds the whole N x N score matrix."""
    scores = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        scores = np.where(np.triu(np.ones(scores.shape, dtype=bool), k=1), -np.inf, scores)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v


def tiled_attention_np(q, k, v, block_q=4, block_k=4, causal=True):
    """Same result as plain_attention_np, but never holds more than block_q x block_k scores.

    Also returns the log-sum-exp of each row, which is what the backward pass keeps.
    """
    n, d = q.shape
    out = np.zeros((n, v.shape[1]))
    lse = np.zeros(n)
    for i0 in range(0, n, block_q):
        qi = q[i0:i0 + block_q] / math.sqrt(d)
        rows = np.arange(i0, i0 + len(qi))
        m = np.full(len(qi), -np.inf)
        l = np.zeros(len(qi))
        acc = np.zeros((len(qi), v.shape[1]))
        for j0 in range(0, n, block_k):
            if causal and j0 > rows[-1]:
                break                                      # every key in this block is in the future
            s = qi @ k[j0:j0 + block_k].T                  # [block_q, block_k], the only scores we hold
            if causal:
                cols = np.arange(j0, j0 + s.shape[1])
                s = np.where(cols[None, :] > rows[:, None], -np.inf, s)
            m_new = np.maximum(m, s.max(axis=1))
            shrink = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = l * shrink + p.sum(axis=1)
            acc = acc * shrink[:, None] + p @ v[j0:j0 + block_k]
            m = m_new
        out[i0:i0 + len(qi)] = acc / l[:, None]           # divide once, at the end (FlashAttention-2)
        lse[i0:i0 + len(qi)] = m + np.log(l)
    return out, lse


# ---------- 3. Paper sums: the roofline and the bytes attention moves ----------
def attainable_flops(intensity, peak_flops, bandwidth):
    """Roofline: the speed an operation can reach, in FLOP/s, given FLOPs per byte moved."""
    return min(peak_flops, intensity * bandwidth)


def attention_traffic(n, d, block_q, bytes_per_value=2):
    """Bytes read and written to main memory by one head's forward pass.

    Plain: write S, read S, write P, read P (4 N^2), plus read Q, K, V and write O (4 N d).
    Tiled: each query block reads Q once and writes O once (2 N d in total),
    and reads all of K and V once per query block (2 N d x N / block_q).
    """
    plain = 4 * n * n + 4 * n * d
    tiled = 2 * n * d + 2 * n * d * math.ceil(n / block_q)
    return plain * bytes_per_value, tiled * bytes_per_value


# ---------- 4. PyTorch: plain attention and the fused call ----------
def plain_attention(q, k, v):
    """q, k, v: [B, heads, T, d_head]. Causal. Builds the full [B, heads, T, T] scores and weights."""
    t = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1) @ v


def fused_attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok  %s", name)


def check():
    # the hand example of the lesson, in both orders
    exact = sum(math.exp(s) * v for s, v in zip([1, 3, 2, 0], [10, 20, 30, 40])) / sum(
        math.exp(s) for s in [1, 3, 2, 0])
    answer, steps = online_weighted_sum([[1, 3], [2, 0]], [[10, 20], [30, 40]])
    require(abs(steps[0][1] - 1.1353) < 1e-4 and abs(steps[0][2] - 21.3534) < 1e-4, "block 1: l and o")
    require(abs(steps[1][1] - 1.5530) < 1e-4 and abs(steps[1][2] - 34.3812) < 1e-4, "block 2: l and o")
    require(abs(answer - 22.1386) < 1e-4 and abs(answer - exact) < 1e-12, "online answer equals the exact one")
    answer_b, steps_b = online_weighted_sum([[2, 0], [1, 3]], [[30, 40], [10, 20]])
    require(abs(steps_b[0][2] - 35.4134) < 1e-4 and abs(answer_b - exact) < 1e-12, "other order, same answer")

    # roofline and traffic sums
    require(round(989.5e12 / 3.35e12) == 295, "H100 ridge point near 295 FLOP per byte")
    plain, tiled = attention_traffic(4096, 64, 128)
    require(plain == 136_314_880 and tiled == 34_603_008, "traffic of one head at N = 4096")

    # tiled against plain, with blocks that do not divide N
    rng = np.random.default_rng(0)
    q, k, v = (rng.standard_normal((13, 8)) for _ in range(3))
    for causal in (True, False):
        tiled_out, lse = tiled_attention_np(q, k, v, block_q=4, block_k=5, causal=causal)
        require(np.allclose(tiled_out, plain_attention_np(q, k, v, causal)), f"tiled equals plain, causal={causal}")
    scores = q @ k.T / math.sqrt(8)
    scores = np.where(np.triu(np.ones((13, 13), dtype=bool), k=1), -np.inf, scores)
    _, lse = tiled_attention_np(q, k, v, 4, 5, True)
    m = scores.max(axis=1)
    require(np.allclose(lse, m + np.log(np.exp(scores - m[:, None]).sum(axis=1))), "saved log-sum-exp")

    # PyTorch: the fused call against plain attention
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 37, 16, dtype=torch.float64) for _ in range(3))
    require(torch.allclose(plain_attention(q, k, v), fused_attention(q, k, v)), "SDPA equals plain attention")


# ---------- 5. The lab: memory and time as the context grows ----------
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device != "cpu":
        torch.accelerator.synchronize()


def measure(fn, q, k, v, device, repeats):
    """Peak extra memory in bytes (None if not tracked) and median seconds for forward plus backward."""
    def step():
        out = fn(q, k, v)
        out.sum().backward()
        q.grad = k.grad = v.grad = None

    step()                                                  # warm-up: kernels chosen, compile done
    sync(device)
    peak = None
    if device != "cpu":
        try:
            base = torch.accelerator.memory.memory_allocated()
            torch.accelerator.memory.reset_peak_memory_stats()
            step()
            sync(device)
            peak = torch.accelerator.memory.max_memory_allocated() - base
        except RuntimeError as error:                       # PyTorch 2.11 has no such counter for MPS
            if isinstance(error, torch.OutOfMemoryError):
                raise
    times = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        step()
        sync(device)
        times.append(time.perf_counter() - start)
    return peak, sorted(times)[len(times) // 2]


def memory_lab(lengths, heads, d_head, batch, repeats, use_compile):
    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    methods = {"plain": plain_attention, "sdpa": fused_attention}
    if use_compile:
        methods["plain+compile"] = torch.compile(plain_attention)
    log.info("device %s, dtype %s, batch %d, %d heads of %d", device, dtype, batch, heads, d_head)
    log.info("bytes of one score matrix = batch x heads x T x T x bytes per value; compare each peak with it")
    for t in lengths:
        torch.manual_seed(0)
        q, k, v = (torch.randn(batch, heads, t, d_head, device=device, dtype=dtype, requires_grad=True)
                   for _ in range(3))
        score_bytes = batch * heads * t * t * torch.finfo(dtype).bits // 8
        with torch.no_grad():
            gap = (plain_attention(q, k, v).float() - fused_attention(q, k, v).float()).abs().max().item()
        row = [f"T={t:6d}", f"scores {score_bytes / 2**20:9.1f} MiB", f"max diff {gap:.2e}"]
        for name, fn in methods.items():
            try:
                peak, seconds = measure(fn, q, k, v, device, repeats)
            except torch.OutOfMemoryError:
                row.append(f"{name}: out of memory")
                continue
            peak_text = "peak not tracked" if peak is None else f"peak {peak / 2**20:9.1f} MiB"
            row.append(f"{name}: {peak_text}, {seconds * 1e3:8.2f} ms")
        log.info(" | ".join(row))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "memory"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--d-head", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        memory_lab(args.lengths, args.heads, args.d_head, args.batch, args.repeats, args.compile)


if __name__ == "__main__":
    main()
