"""Lesson 6.41, section 12: one run of the final project goes wrong on purpose.

Tried on a CPU on 25 December 2026 only with --tiny (the small model and made-up data of lesson 6.37):
calm with three seeds, and plant, replay and score with every fault three times. Not yet run on the
project's own model and training tokens. A review checked that the width 128 model of modern(), with fused
attention, replays exactly on a CPU (40 steps on random tokens, with and without a bad batch).

From the course folder:
    python code/final_project/incident.py calm                          # 400 steps, no fault: how many alarms?
    python code/final_project/incident.py plant --seed 3                # the same run, with one hidden fault
    python code/final_project/incident.py replay --seed 3 --from 200    # the same batches again, from a checkpoint
    python code/final_project/incident.py score --seed 3 --cause bit_flip --step 212

Every command takes --work (default code/final_project/incident/). Add --tiny to try the commands in
seconds on the model and data of lesson 6.37. The alarms are those of watch.py, next to this file.
Training runs on the CPU, so that a replay repeats the logged losses exactly.
"""
import argparse
import csv
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from block_lab import TinyLM  # noqa: E402
from long_run_lab import COLUMNS, FAULTS, logged_train, make_fault, markov_ids, replay, tiny_config  # noqa: E402
from watch import alarms  # noqa: E402

log = logging.getLogger("incident")

STEPS, EVERY = 400, 50                  # steps of each run, and a checkpoint every 50
FIRST, LAST = 150, 300                  # the hidden fault starts somewhere in here
CALM_SEED = 0
FALLBACK_WIDTH = 128                    # used if the size search has not run


def hidden_fault(seed):
    """Seeds 0 to 4 hold each fault once, in a mixed order; so do 5 to 9, and so on. Not the order of 6.37."""
    order = random.Random(2000 + seed // 5).sample(FAULTS, len(FAULTS))
    return make_fault(order[seed % 5], random.Random(3000 + seed).randint(FIRST, LAST))


def setup(tiny):
    """(cfg, ids, settings for logged_train). The chosen size of the search on the project's training tokens."""
    if tiny:
        return tiny_config(), markov_ids(200_000), {}
    import final_project as fp           # only here: it needs the tokenizer code and project 1's settings
    search = fp.RESULTS / "search.json"
    width = fp.read_json("search")["width"] if search.exists() else FALLBACK_WIDTH
    train = fp.DATA / "train.npy"
    if not train.exists():
        raise SystemExit(f"{train} is not there. Run the data step of final_project.py first.")
    ids = torch.from_numpy(np.load(train).astype(np.int32))
    log.info("width %d%s, %s training tokens", width, "" if search.exists() else " (no search.json yet)", f"{len(ids):,}")
    return fp.modern(width), ids, {"lr": fp.LR, "batch_size": fp.BATCH, "warmup": STEPS // 10}


def train(cfg, ids, settings, seed, fault=None):
    torch.manual_seed(seed)
    try:
        return logged_train(TinyLM(cfg), ids, STEPS, seed=seed, checkpoint_every=EVERY, fault=fault, **settings)
    except RuntimeError as problem:      # clip_grad_norm_ stops the run on a gradient that is not finite
        raise SystemExit(f"the run stopped: {problem}\nA gradient that is not finite is the loudest alarm of all. "
                         "Write that in the review, and plant again with another seed.")


def write_log(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_log(path):
    if not path.exists():
        raise SystemExit(f"{path} is not there. Run plant with the same --seed first.")
    with open(path, encoding="utf-8") as f:
        rows = [{c: float(v) for c, v in row.items()} for row in csv.DictReader(f)]
    for row in rows:
        row["step"], row["batch_index"] = int(row["step"]), int(row["batch_index"])
    return rows


def show_alarms(rows):
    found = alarms(rows)
    for step, text in found:
        log.info("alarm at step %4d: %s", step, text)
    log.info("%d alarm%s", len(found), "" if len(found) == 1 else "s")
    return found


def step_calm(args, work):
    cfg, ids, settings = setup(args.tiny)
    rows, _ = train(cfg, ids, settings, CALM_SEED)
    write_log(rows, work / "calm" / "log.csv")
    found = show_alarms(rows)
    if len(found) > 2:
        log.info("more than two alarms on a calm run: nobody will read them. Change the rules now.")
    log.info("every step is in %s", work / "calm" / "log.csv")


def step_plant(args, work):
    cfg, ids, settings = setup(args.tiny)
    fault, folder = hidden_fault(args.seed), work / f"seed_{args.seed}"
    rows, checkpoints = train(cfg, ids, settings, 100 + args.seed, fault)   # not the seed of the calm run
    write_log(rows, folder / "log.csv")
    for step, state in checkpoints.items():
        torch.save(state, folder / f"checkpoint_{step:03d}.pt")
    answers_path = work / "answer.json"
    answers = json.loads(answers_path.read_text()) if answers_path.exists() else {}
    answers[str(args.seed)] = {"cause": fault.name, "first_bad_step": fault.step}
    answers_path.write_text(json.dumps(answers, indent=1))
    show_alarms(rows)
    log.info("every step is in %s, checkpoints at steps %s. Do not open %s.",
             folder / "log.csv", sorted(checkpoints), answers_path)


def step_replay(args, work):
    cfg, ids, _ = setup(args.tiny)
    folder = work / f"seed_{args.seed}"
    rows = read_log(folder / "log.csv")
    saved = sorted(int(p.stem.split("_")[1]) for p in folder.glob("checkpoint_*.pt"))
    begin = max((s for s in saved if s <= args.from_step), default=0)
    state = torch.load(folder / f"checkpoint_{begin:03d}.pt", weights_only=True)
    again = replay(cfg, state, ids, min(100, STEPS - begin))
    log.info("replay from the checkpoint at step %d\n%6s %12s %12s", begin, "step", "logged loss", "replayed")
    logged = {r["step"]: r["loss"] for r in rows}
    first = None
    for new in again:
        old = logged[new["step"]]
        same = old == new["loss"]                    # the CSV keeps every digit, and the CPU repeats them
        if not same and first is None:
            first = new["step"]
        log.info("%6d %12.5f %12.5f%s", new["step"], old, new["loss"], "" if same else "   differs")
    log.info("first step that differs: %s", first)


def step_score(args, work):
    answers_path = work / "answer.json"
    if not answers_path.exists() or str(args.seed) not in json.loads(answers_path.read_text()):
        raise SystemExit(f"no planted run for seed {args.seed} in {work}. Run plant first.")
    truth = json.loads(answers_path.read_text())[str(args.seed)]
    off = args.step - truth["first_bad_step"]
    log.info("cause: %s (you said %s, it was %s)", "right" if args.cause == truth["cause"] else "wrong",
             args.cause, truth["cause"])
    log.info("first bad step: %s (you said %d, it was %d)", "right" if off == 0 else f"{off:+d} steps off",
             args.step, truth["first_bad_step"])
    rang = [s for s, _ in alarms(read_log(work / f"seed_{args.seed}" / "log.csv")) if s >= truth["first_bad_step"]]
    late = rang[0] - truth["first_bad_step"] if rang else None
    log.info("first alarm at or after the fault: %s", f"{late} steps after it" if rang else "none")
    if late is None or late > 10:
        log.info("no alarm within 10 steps: the review must name a rule that would have seen it")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["calm", "plant", "replay", "score"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from", type=int, dest="from_step", default=0, help="replay: from the last checkpoint up to here")
    parser.add_argument("--cause", choices=FAULTS, help="score: your answer")
    parser.add_argument("--step", type=int, help="score: the first bad step you found")
    parser.add_argument("--work", type=Path, default=HERE / "incident")
    parser.add_argument("--tiny", action="store_true", help="the model and made-up data of lesson 6.37")
    args = parser.parse_args()
    if args.command == "score" and (args.cause is None or args.step is None):
        parser.error("score needs --cause and --step")
    {"calm": step_calm, "plant": step_plant, "replay": step_replay, "score": step_score}[args.command](args, args.work)


if __name__ == "__main__":
    main()
