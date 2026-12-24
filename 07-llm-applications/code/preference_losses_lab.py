"""DPO, IPO, KTO, ORPO and SimPO side by side. The training command has not been run yet.

python code/preference_losses_lab.py hand              # both pairs of the lesson, every loss and push
python code/preference_losses_lab.py check             # compare the gradients with small nudges
python code/preference_losses_lab.py stop              # the push of each method as a pair gets more and more won
python code/preference_losses_lab.py train kto 1e-6    # GPU: one run with TRL (dpo, ipo, kto, orpo, simpo), then scores

uv pip install torch transformers peft trl datasets numpy
The first three commands need only torch and numpy.
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from dpo_lab import dpo_loss

SEED = 0
OUT = Path(__file__).parent / "results" / "preference_runs"

# Settings for the hand examples. They are examples, not advice.
BETA = 0.1                          # DPO and KTO
TARGET = 10.0                       # IPO: the margin to aim for, 1 / (2 * tau)
Z0 = 1.0                            # KTO: the comparison point
LAM = 0.1                           # ORPO: weight of the preference part
SIMPO_BETA, SIMPO_GAMMA = 2.0, 1.0


# --- the losses -------------------------------------------------------------
# chosen, rejected, ref_chosen, ref_rejected, logp, ref: summed log-probabilities, one per answer.
# n_chosen, n_rejected: tokens in each answer.

def ipo_loss(chosen, rejected, ref_chosen, ref_rejected, target):
    """target is 1 / (2 * tau) in the paper. The margin is a sum over tokens here."""
    margin = (chosen - ref_chosen) - (rejected - ref_rejected)
    return ((margin - target) ** 2).mean()


def kto_loss(logp, ref, good, beta, z0, w_good=1.0, w_bad=1.0):
    """One answer per row. good is a tensor of True and False. z0 is a plain number, with no gradient."""
    gain = logp - ref - z0
    side = torch.where(good, 1.0, -1.0)
    weight = torch.where(good, w_good, w_bad)
    return (weight * (1 - torch.sigmoid(beta * side * gain))).mean()


def kto_z0(mismatched, ref_mismatched):
    """Comparison point: average change on answers paired with the wrong prompt, never below zero."""
    return (mismatched - ref_mismatched).mean().clamp(min=0).detach()


def log_odds(average):
    """ln(P / (1 - P)), where P = exp(average log-probability per token). expm1 keeps it exact near P = 1."""
    return average - torch.log(-torch.expm1(average))


def orpo_loss(chosen, rejected, n_chosen, n_rejected, lam):
    w, l = chosen / n_chosen, rejected / n_rejected
    return (-w - lam * F.logsigmoid(log_odds(w) - log_odds(l))).mean()


def simpo_loss(chosen, rejected, n_chosen, n_rejected, beta, gamma):
    return -F.logsigmoid(beta * (chosen / n_chosen - rejected / n_rejected) - gamma).mean()


# --- one interface, so that every method sees the same pair --------------------

def losses(v, n):
    """v = [chosen, rejected, ref_chosen, ref_rejected], n = [tokens in chosen, tokens in rejected]."""
    c, r, rc, rr = v.unbind()
    return {
        "dpo": dpo_loss(c, r, rc, rr, BETA),
        "ipo": ipo_loss(c, r, rc, rr, TARGET),
        "kto": 2 * kto_loss(torch.stack([c, r]), torch.stack([rc, rr]), torch.tensor([True, False]), BETA, Z0),
        "orpo": orpo_loss(c, r, n[0], n[1], LAM),
        "simpo": simpo_loss(c, r, n[0], n[1], SIMPO_BETA, SIMPO_GAMMA),
    }                               # kto: twice the mean, so each answer counts once, as in the lesson


def pushes(name, v, n):
    """How hard training pushes each answer, in its summed log-probability. Plus means up."""
    v = torch.tensor(v, dtype=torch.float64, requires_grad=True)
    loss = losses(v, n)[name]
    loss.backward()
    return loss.item(), -v.grad[0].item(), -v.grad[1].item()


PAIRS = {
    "pair A, just started": ([-42.0, -33.0, -44.0, -30.0], (21, 15)),
    "pair B, already won": ([-14.0, -60.0, -44.0, -30.0], (21, 15)),
}
NAMES = ("dpo", "ipo", "kto", "orpo", "simpo")


def hand():
    for title, (v, n) in PAIRS.items():
        print(f"--- {title}")
        for name in NAMES:
            loss, up, down = pushes(name, v, n)
            print(f"{name:<6} loss {loss:9.4f}   push on chosen {up:+10.5f}   on rejected {down:+10.5f}")


def check(rounds=50, h=1e-5):
    """Autograd against moving each log-probability a little, on random pairs."""
    g = torch.Generator().manual_seed(SEED)
    for name in NAMES:
        worst = 0.0
        for _ in range(rounds):
            v = (-40 + 5 * torch.randn(4, generator=g, dtype=torch.float64)).requires_grad_()
            n = torch.randint(10, 40, (2,), generator=g).tolist()
            grad, = torch.autograd.grad(losses(v, n)[name], v)
            for i in range(4):
                step = torch.zeros(4, dtype=torch.float64)
                step[i] = h
                with torch.no_grad():
                    slope = (losses(v + step, n)[name] - losses(v - step, n)[name]) / (2 * h)
                worst = max(worst, abs(slope.item() - grad[i].item()))
        print(f"{name:<6} largest gap {worst:.1e}")


def stop():
    """Start at the reference. The chosen answer gains m / 2 and the rejected one loses m / 2."""
    print("margin  " + "".join(f"{n:>12}" for n in NAMES) + "   (push on the chosen answer)")
    for m in (-60, -20, 0, 5, 10, 20, 40, 60):
        v = [-44.0 + m / 2, -30.0 - m / 2, -44.0, -30.0]
        print(f"{m:>6}  " + "".join(f"{pushes(n, v, (21, 15))[1]:>+12.5f}" for n in NAMES))


# --- the real tool -------------------------------------------------------------

def make_trainer(method, pairs, lr):
    """pairs: dictionaries with prompt, chosen and rejected as plain text. Checked against TRL 1.20.0."""
    from datasets import Dataset
    from peft import LoraConfig
    from dpo_lab import MODEL

    def say(role, text):
        return [{"role": role, "content": text}]

    if method == "kto":                                         # one row per answer, no pairs needed
        rows = [{"prompt": say("user", p["prompt"]), "completion": say("assistant", p[side]), "label": side == "chosen"}
                for p in pairs for side in ("chosen", "rejected")]
    else:
        rows = [{"prompt": say("user", p["prompt"]), "chosen": say("assistant", p["chosen"]),
                 "rejected": say("assistant", p["rejected"])} for p in pairs]

    common = dict(output_dir=str(OUT / method), learning_rate=lr, num_train_epochs=1,
                  per_device_train_batch_size=8, seed=SEED, save_strategy="no")
    if method == "dpo":
        from trl import DPOConfig, DPOTrainer as Trainer
        args = DPOConfig(beta=0.1, **common)
    elif method == "ipo":                                       # per token in TRL: aims for 1 / (2 * beta) per token
        from trl import DPOConfig, DPOTrainer as Trainer
        args = DPOConfig(loss_type=["ipo"], beta=5.0, **common)
    elif method == "kto":
        from trl import KTOConfig, KTOTrainer as Trainer
        args = KTOConfig(beta=0.1, desirable_weight=1.0, undesirable_weight=1.0, **common)
    elif method == "orpo":                                      # beta is the lambda of the paper
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer as Trainer
        args = ORPOConfig(beta=0.1, **common)
    elif method == "simpo":                                     # cpo_alpha=0 removes the extra SFT part of CPO
        from trl.experimental.cpo import CPOConfig, CPOTrainer as Trainer
        args = CPOConfig(loss_type="simpo", cpo_alpha=0.0, beta=2.0, simpo_gamma=1.0, **common)
    else:
        raise ValueError(f"unknown method: {method}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return Trainer(model=AutoModelForCausalLM.from_pretrained(MODEL), args=args,
                   processing_class=AutoTokenizer.from_pretrained(MODEL), train_dataset=Dataset.from_list(rows),
                   peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))


def train(method, lr):
    """Train once, then score with the same yardsticks for every method (the loss is not one of them)."""
    from dpo_lab import both_sides, evaluate, load_pairs, score_all
    from testing_lab import wilson
    tok, sets, _ = load_pairs()
    trainer = make_trainer(method, sets["plain"], lr)
    trainer.train()
    model, test = trainer.model.eval(), sets["test"]
    model.config.use_cache = True                               # training switches it off; sampling needs it
    result = evaluate(model, tok, test, model.disable_adapter)
    with model.disable_adapter():
        ref = score_all(model, tok, both_sides(test)).reshape(2, -1)
    moved = [(c - rc) - (r - rr) for c, r, rc, rr in zip(result["chosen"], result["rejected"], *ref)]
    wins = sum(m > 0 for m in moved)
    result.update(method=method, lr=lr, moved=moved)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{method}-{lr:g}.json").write_text(json.dumps(result))
    drift = sum(o - u for o, u in zip(result["own"], result["under_ref"])) / len(result["own"])
    print(f"{method}, learning rate {lr:g}")
    print(f"chosen moved up more: {wins} of {len(moved)}, range {wilson(wins, len(moved))}")
    print(f"average answer length: {sum(result['length']) / len(result['length']):.0f} tokens")
    print(f"KL from the starting model: {drift:.2f}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "hand"
    if command == "train":
        train(sys.argv[2], float(sys.argv[3]))
    else:
        {"hand": hand, "check": check, "stop": stop}[command]()
