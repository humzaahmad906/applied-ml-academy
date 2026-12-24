"""Lesson 6.26: distillation. Not run in full yet: `maths` was checked, `run` only on a tiny random teacher.

    python distill_lab.py maths
    python distill_lab.py run --teacher ../runs/gpt2_style_seed0.pt --data-dir ../data

The teacher is the 6-layer model of lesson 6.10 or project 6.13. The student has 2 layers.
"""
import argparse
import math
from dataclasses import replace

import torch
import torch.nn.functional as F

END = "<|endoftext|>"


# ------------------------------------------------------------------ the losses

def soft_loss(student_logits, teacher_logits, T=2.0):
    """Forward KL(teacher || student) at temperature T, per token, times T squared."""
    teacher = F.log_softmax(teacher_logits.float() / T, dim=-1)
    student = F.log_softmax(student_logits.float() / T, dim=-1)
    per_token = (teacher.exp() * (teacher - student)).sum(-1)
    return per_token.mean() * T * T


def reverse_kl(student_logits, teacher_logits):
    """KL(student || teacher) per token, summed over the whole vocabulary. For on-policy work."""
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    return (student.exp() * (student - teacher)).sum(-1).mean()


def hard_loss(student_logits, targets):
    return F.cross_entropy(student_logits.float().flatten(0, 1), targets.flatten())


# ------------------------------------------------------------------ hand sums

def kl(p, q):
    return (p * (p / q).log()).sum().item()


def maths():
    teacher = torch.tensor([0.49, 0.02, 0.49], dtype=torch.float64)
    for name, s in (("A", [0.3, 0.4, 0.3]), ("B", [0.9, 0.05, 0.05])):
        s = torch.tensor(s, dtype=torch.float64)
        print(f"student {name}: forward {kl(teacher, s):.3f}  reverse {kl(s, teacher):.3f}")

    v = torch.tensor([4.0, 2.0, 0.0], dtype=torch.float64)            # teacher logits
    for T in (1, 2, 4, 10, 100):
        print(f"T {T:>3}: teacher {(v / T).softmax(0).numpy().round(3)}")
    z = torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)            # student logits
    for T in (1, 2, 10, 100):
        zz = z.clone().requires_grad_(True)
        soft_loss(zz[None], v[None], T).backward()
        print(f"T {T:>3}: gradient of T^2 x KL {zz.grad.numpy().round(4)}")
    print("high-T limit, (z - mean z) - (v - mean v) over 3:",
          (((z - z.mean()) - (v - v.mean())) / 3).numpy().round(4))

    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    q = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    noise, signal = (p * (1 - p)).sum().item(), ((q - p) ** 2).sum().item()
    print(f"noise of one hard label {noise:.3f}, signal {signal:.3f}, ratio {noise / signal:.1f}")

    # Two tokens: KL over whole answers equals the sum of KL per token, on the first one's prefixes.
    p1, q1 = torch.tensor([0.8, 0.2]), torch.tensor([0.6, 0.4])
    p2, q2 = torch.tensor([[0.9, 0.1], [0.5, 0.5]]), torch.tensor([[0.7, 0.3], [0.1, 0.9]])
    whole_p, whole_q = (p1[:, None] * p2).flatten(), (q1[:, None] * q2).flatten()
    per_token = kl(p1, q1) + sum(p1[i].item() * kl(p2[i], q2[i]) for i in range(2))
    print(f"forward: whole answers {kl(whole_p, whole_q):.4f}, token by token {per_token:.4f}")
    per_token = kl(q1, p1) + sum(q1[i].item() * kl(q2[i], p2[i]) for i in range(2))
    print(f"reverse: whole answers {kl(whole_q, whole_p):.4f}, token by token {per_token:.4f}")


# ------------------------------------------------------------------ data and models

def load_any(path, device):
    """Accept {"config", "weights"}, {"config", "model"} or a bare state dict of the GPT-2-style model."""
    from block_lab import Config, TinyLM
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in saved:
        cfg, weights = Config(**saved["config"]), saved.get("weights", saved.get("model"))
    else:
        cfg, weights = Config(), saved
    model = TinyLM(cfg)
    model.load_state_dict(weights)
    return model.to(device).eval()


def window_pool(ids, ctx, count, generator):
    """count random windows of ctx + 1 tokens, fixed once, so every method sees the same number."""
    starts = torch.randint(0, len(ids) - ctx, (count,), generator=generator)
    return torch.stack([ids[s:s + ctx + 1] for s in starts.tolist()]).long()


@torch.no_grad()
def teacher_pool(teacher, prompts, ctx, temperature, batch, generator):
    """Let the teacher continue each prompt to ctx + 1 tokens. temperature 0 means greedy."""
    device = next(teacher.parameters()).device
    out = []
    for first in range(0, len(prompts), batch):
        rows = prompts[first:first + batch].to(device)
        logits, cache = teacher(rows, cache=[])
        while rows.shape[1] < ctx + 1:
            last = logits[:, -1].float().cpu()
            if temperature == 0:
                new = last.argmax(-1, keepdim=True)
            else:
                new = torch.multinomial((last / temperature).softmax(-1), 1, generator=generator)
            rows = torch.cat([rows, new.to(device)], dim=1)
            if rows.shape[1] < ctx + 1:                  # the last token is never fed back
                logits, cache = teacher(new.to(device), cache=cache, start_pos=rows.shape[1] - 1)
        out.append(rows.cpu())
    return torch.cat(out)


def train_student(method, student, teacher, pool, steps, batch_size, lr, seed, T):
    from train_lab import lr_at, make_optimizer
    device = next(teacher.parameters()).device
    student.to(device).train()
    optimizer = make_optimizer(student, lr)
    generator = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        rows = pool[torch.randint(0, len(pool), (batch_size,), generator=generator)].to(device)
        x, y = rows[:, :-1], rows[:, 1:]
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, lr, 100, steps, lr / 10)
        logits, _ = student(x)
        if method == "soft":
            with torch.no_grad():
                teacher_logits, _ = teacher(x)
            loss = soft_loss(logits, teacher_logits, T)
        else:                                            # "hard" on real text, "sequence" on teacher text
            loss = hard_loss(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
    return student.eval()


def run(args):
    from block_lab import TinyLM, count_params
    from eval_lab import bits_per_byte
    from train_lab import load_ids, pick_device, read_stories

    device = pick_device()
    teacher = load_any(args.teacher, device)
    cfg = replace(teacher.cfg, n_layers=args.student_layers)
    ctx = cfg.ctx
    print(f"teacher {count_params(teacher.cfg)['total']:,} parameters, "
          f"student {count_params(cfg)['total']:,}")

    train_ids = load_ids(args.data_dir, "train", args.train_mb)
    val_ids = load_ids(args.data_dir, "valid", args.val_mb)
    val_bytes = len(read_stories(f"{args.data_dir}/TinyStories-valid.txt", args.val_mb).encode("utf-8"))
    score = lambda model: bits_per_byte(model, val_ids, val_bytes, device)
    print(f"teacher: {score(teacher):.4f} bits per byte")

    generator = torch.Generator().manual_seed(0)
    real = window_pool(train_ids, ctx, args.pool, generator)
    pools = {"hard": real, "soft": real}
    if "sequence" in args.methods:
        pools["sequence"] = teacher_pool(teacher, real[:, :args.prompt], ctx,
                                         args.teacher_temperature, 64, generator)

    results = {}
    for method in args.methods:
        for seed in range(args.seeds):
            torch.manual_seed(seed)                      # the student's first weights
            student = train_student(method, TinyLM(cfg), teacher, pools[method],
                                    args.steps, args.batch_size, args.lr, seed, args.T)
            results.setdefault(method, []).append(score(student))
            print(f"{method:9s} seed {seed}: {results[method][-1]:.4f} bits per byte")
    for method, values in results.items():
        print(f"{method:9s} mean {sum(values) / len(values):.4f}, "
              f"lowest {min(values):.4f}, highest {max(values):.4f}")
    if "hard" in results:
        for method in results:
            if method != "hard":
                gaps = [a - b for a, b in zip(results[method], results["hard"])]
                print(f"{method} minus hard, seed by seed: " + ", ".join(f"{g:+.4f}" for g in gaps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "run"])
    parser.add_argument("--teacher", default="../runs/gpt2_style_seed0.pt")
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--methods", nargs="+", default=["hard", "soft", "sequence"],
                        choices=["hard", "soft", "sequence"])
    parser.add_argument("--student-layers", type=int, default=2)
    parser.add_argument("--train-mb", type=int, default=50)
    parser.add_argument("--val-mb", type=int, default=1)
    parser.add_argument("--pool", type=int, default=8192, help="windows every method trains on")
    parser.add_argument("--prompt", type=int, default=16, help="real tokens before the teacher writes")
    parser.add_argument("--teacher-temperature", type=float, default=1.0)
    parser.add_argument("--T", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.command == "maths":
        maths()
    else:
        run(args)


if __name__ == "__main__":
    main()
