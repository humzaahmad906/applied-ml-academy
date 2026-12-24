"""Given, project 3: the three marks, the int8 copy and the profile. On 24 December 2026 every command was run on a
laptop CPU with random weights, and `int8` also on a small made-up story file. No trained model was used.

python code/project_engine/check.py runner                    # the given parts, no engine
python code/project_engine/check.py same --workload steady    # mark 1
python code/project_engine/check.py same --workload tight     # mark 1 again, and mark 2
python code/project_engine/check.py work                      # mark 3
python code/project_engine/check.py int8                      # the engine with an int8 copy of the model
python code/project_engine/check.py profile                   # where three engine steps spend their time
python code/project_engine/check.py all                       # everything, and results/marks.json for the report
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import engine  # noqa: E402
import model_runner  # noqa: E402
from eval_lab import load_encoder, load_model, paired_bootstrap, read_stories, token_nll  # noqa: E402
from open_model_lab import sharp_model  # noqa: E402
from profile_lab import top_ops  # noqa: E402
from project_modern_model.modern_model import RUNGS  # noqa: E402
from project_story_model.story_model import DATA  # noqa: E402
from quant_lab import quantize_model  # noqa: E402
from reference import cut_at_end, serve_one_by_one  # noqa: E402
from workload import BLOCK_SIZE, END, POOL, TOKEN_BUDGET, make_requests  # noqa: E402

log = logging.getLogger(__name__)
TIE = 1e-3                    # a different token is allowed only if its score is this close to the best
WORK_SHARE = 1 / 3            # mark 3: at most this share of the reference's model calls


def find_model(device):
    """(model, name): rung E of project 2, else project 1, else random weights."""
    for name in ("E_gqa:0", "A_gpt2:0"):
        try:
            return load_model(name, device), name
        except FileNotFoundError:
            continue
    log.warning("no trained model found: random weights. The text means nothing, the checks still do")
    return sharp_model(RUNGS["E_gqa"][0]).to(device), "random"


def check_sums():
    """The sums by hand of the lesson."""
    requests, cfg = make_requests("steady"), RUNGS["E_gqa"][0]
    prompt, new = (sum(x) for x in zip(*((len(r["prompt_ids"]), r["max_new"]) for r in requests)))
    model_runner.require((prompt, new) == (2251, 1942), "the workload: 2,251 prompt tokens, at most 1,942 new ones")
    model_runner.require(prompt + new - len(requests) == 4161 and -(-4161 // 128) == 33, "at least 33 calls")
    model_runner.require(max(r["arrive_step"] + r["max_new"] for r in requests) == 111, "the last text needs call 111")
    blocks = [-(-(len(r["prompt_ids"]) + r["max_new"] - 1) // BLOCK_SIZE) for r in requests]
    model_runner.require((max(blocks), sum(blocks)) == (14, 273), "blocks: 14 for the longest request, 273 for all")
    token = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.d_head * 4
    model_runner.require((token, token * BLOCK_SIZE, token * BLOCK_SIZE * 48) == (3072, 49_152, 2_359_296),
                         "cache of rung E in 32 bits: per token, per block, per tight pool")


class Watch:
    """Stands between the engine and forward_batch. It counts the calls and looks at every item."""

    def __init__(self, server):
        self.server, self.calls, self.largest = server, 0, 0

    def __call__(self, model, items, kv):
        self.calls += 1
        tokens = sum(len(ids) for ids, _, _ in items)
        self.largest = max(self.largest, tokens)
        if tokens > self.server.token_budget:
            raise SystemExit(f"FAILED: {tokens} tokens in one call, the budget is {self.server.token_budget}")
        for ids, start, table in items:
            for block in table[start // kv.block_size:(start + len(ids) - 1) // kv.block_size + 1]:
                if self.server.pool.refs[block] != 1:
                    raise SystemExit(f"FAILED: a request writes from position {start} into block {block}, which "
                                     f"{self.server.pool.refs[block]} requests hold")
        with record_function("model"):
            return model_runner.forward_batch(model, items, kv)


def serve(model, kind, requests, end_id=END):
    """Run the student's engine under watch. Returns (texts, stats)."""
    server = engine.Engine(model, POOL[kind], BLOCK_SIZE, TOKEN_BUDGET, end_id=end_id)
    engine.forward_batch = watch = Watch(server)
    try:
        texts, stats = server.run(requests)
    finally:
        engine.forward_batch = model_runner.forward_batch
    if not watch.calls:
        raise SystemExit("FAILED: engine.py must call forward_batch by this name")
    left = server.pool.used()
    if left:
        raise SystemExit(f"FAILED: {left} blocks are still held after the last request")
    return texts, stats | {"model_calls": watch.calls, "largest_call": watch.largest}


@torch.no_grad()
def compare(model, requests, want, got):
    """(ties, faults). A tie: the engine's token scores within TIE of the best one. After it we stop comparing."""
    ties, faults = [], []
    for r in requests:
        a, b = want[r["id"]], got.get(r["id"], [])
        if a == b:
            continue
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        gap = None
        if at < min(len(a), len(b)):
            ids = torch.tensor([r["prompt_ids"] + a[:at]], device=next(model.parameters()).device)
            scores = model(ids)[0][0, -1]
            gap = (scores.max() - scores[b[at]]).item()
        if gap is not None and gap < TIE:
            ties.append((r["id"], at, gap))
        else:
            faults.append((r["id"], at, gap))
    return ties, faults


class Lab:
    """The model, the requests and the reference, made once."""

    def __init__(self, device):
        self.model, self.name = find_model(device)
        self.requests, self.results = make_requests("steady"), {"model": self.name, "device": device}
        self._reference = None

    def reference(self):
        if self._reference is None:
            log.info("one request at a time, for the reference ...")
            self._reference = serve_one_by_one(self.model, self.requests, END)
        return self._reference

    def same(self, kind):
        want, _ = self.reference()
        got, stats = serve(self.model, kind, self.requests)
        good = self._same_text(f"mark 1, {kind}", want, got)
        # the same again with an end marker that surely appears: a token from the middle of the longest answer
        longest = max(want.values(), key=len)
        end = longest[len(longest) // 2]
        early, _ = serve(self.model, kind, self.requests, end)
        good &= self._same_text(f"mark 1, {kind}, with an early end", {i: cut_at_end(t, end) for i, t in want.items()},
                                early)
        self.results[f"stats, {kind}"] = stats
        if kind == "tight":
            log.info("mark 2: PASS. All requests finished in %d blocks. Most in use: %d. Preemptions: %d. "
                     "Prompt tokens found in blocks: %d", POOL[kind], stats["max_blocks"], stats["preemptions"],
                     stats["tokens_found"])
            if not stats["preemptions"]:
                log.info("        No preemption happened, so this run did not test rule 4")
        return good

    def _same_text(self, name, want, got):
        ties, faults = compare(self.model, self.requests, want, got)
        for request, at, gap in faults[:5]:
            log.info("  request %d differs at new token %d, %s", request, at,
                     "the lengths differ" if gap is None else f"its token scores {gap:.4f} below the best")
        for request, at, gap in ties:
            log.info("  request %d: near tie at new token %d, gap %.1e", request, at, gap)
        log.info("%s: %s. %d requests, %d near ties, %d faults", name, "FAIL" if faults else "PASS", len(want),
                 len(ties), len(faults))
        self.results[name] = {"pass": not faults, "ties": len(ties), "faults": len(faults)}
        return not faults

    def work(self):
        _, calls = self.reference()
        _, stats = serve(self.model, "steady", self.requests)
        good = stats["model_calls"] <= calls * WORK_SHARE
        log.info("mark 3: %s. Model calls: engine %d, reference %d, share %.3f, allowed %.3f. Largest call: %d tokens. "
                 "Engine time: %.1f s", "PASS" if good else "FAIL", stats["model_calls"], calls,
                 stats["model_calls"] / calls, WORK_SHARE, stats["largest_call"], stats["seconds"])
        self.results["mark 3"] = {"pass": good, "engine calls": stats["model_calls"], "reference calls": calls}
        return good

    def int8(self, valid):
        small = quantize_model(self.model, 8, 64)
        want, _ = self.reference()
        got, _ = serve(small, "steady", self.requests)
        differ = sum(want[i] != got[i] for i in want)
        log.info("int8: %d of %d requests write a different text", differ, len(want))
        self.results["int8"] = {"different texts": differ}
        if self.name == "random" or not (DATA / "tokenizer.json").exists() or not Path(valid).exists():
            log.info("int8: bits per byte left out: it needs a trained model, its tokenizer and %s", valid)
            return True
        encode = load_encoder(DATA / "tokenizer.json")
        stories = ["\n" + s for s in read_stories(valid, 200)]
        ids, sizes = [encode("<|endoftext|>" + s) for s in stories], [len(s.encode("utf-8")) for s in stories]
        nats = [[token_nll(m, x).double().sum().item() for x in ids] for m in (small, self.model)]
        gain, low, high = paired_bootstrap(*nats, sizes)
        log.info("int8: %+.4f bits per byte on %d stories (95%% range %+.4f to %+.4f)", gain, len(ids), low, high)
        self.results["int8"] |= {"extra bits per byte": gain, "range": [low, high]}
        return True

    def profile(self, first=15, steps=3):
        """Record steps 16 to 18: in `steady` all requests have arrived by then."""
        server = engine.Engine(self.model, POOL["steady"], BLOCK_SIZE, TOKEN_BUDGET, end_id=END)
        engine.forward_batch = Watch(server)
        try:
            for now in range(first):
                for r in self.requests:
                    if r["arrive_step"] == now:
                        server.add(r)
                server.step()
            for r in self.requests:
                if r["arrive_step"] >= first:
                    server.add(r)
            with profile(activities=[ProfilerActivity.CPU], acc_events=True) as prof:
                for _ in range(steps):
                    with record_function("schedule"):
                        server.step()
        finally:
            engine.forward_batch = model_runner.forward_batch
        rows = top_ops(prof, n=None)
        total = {name: whole for name, _, whole, _ in rows}
        share = total["model"] / total["schedule"]
        log.info("profile: model %.0f%% of the step, the rest of the step (schedule) %.0f%%", 100 * share,
                 100 * (1 - share))
        log.info("%-40s %10s %8s", "operator, over 3 engine steps", "self ms", "calls")
        for name, own, _, calls in [r for r in rows if r[0] not in ("model", "schedule")][:10]:
            log.info("%-40s %10.2f %8d", name[:40], own, calls)
        self.results["profile"] = {"model share": share, "running requests": len(server.running)}
        return True


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["runner", "same", "work", "int8", "profile", "all"])
    parser.add_argument("--workload", choices=sorted(POOL), default="steady")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument("--valid", default="data/TinyStories-valid.txt", help="for int8")
    args = parser.parse_args()
    if args.what in ("runner", "all"):
        model_runner.check()
        check_sums()
        if args.what == "runner":
            return
    lab = Lab(args.device)
    steps = {"same": [lambda: lab.same(args.workload)], "work": [lab.work], "int8": [lambda: lab.int8(args.valid)],
             "profile": [lab.profile],
             "all": [lambda: lab.same("steady"), lambda: lab.same("tight"), lab.work, lambda: lab.int8(args.valid),
                     lab.profile]}[args.what]
    passed = [step() for step in steps]
    if args.what == "all":
        path = HERE / "results" / "marks.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(lab.results, indent=1))
        log.info("numbers for the report: %s", path)
    if not all(passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
