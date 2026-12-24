"""Lesson 6.11, choosing the next token. This script has not been run as a whole yet.

    python code/sampling_lab.py check             # small tests, no model needed
    python code/sampling_lab.py --data-dir data   # six decoders on the model from lesson 6.10
"""
import argparse

import torch
import torch.nn.functional as F


def filtered_probs(logits, temperature=1.0, top_k=None, top_p=None, min_p=None,
                   repetition_penalty=1.0, history=()):
    """The chances left after every rule, in this order: penalty, temperature, cuts."""
    logits = logits.detach().float().cpu().clone()
    if repetition_penalty != 1.0 and len(history) > 0:
        seen = torch.tensor(sorted(set(history)))
        old = logits[seen]
        logits[seen] = torch.where(old > 0, old / repetition_penalty, old * repetition_penalty)
    if temperature == 0:
        return F.one_hot(logits.argmax(), len(logits)).float()

    logits = logits / temperature
    if top_k is not None:
        smallest_kept = logits.topk(min(top_k, len(logits))).values[-1]
        logits[logits < smallest_kept] = -torch.inf
    if top_p is not None:
        probs, order = logits.softmax(-1).sort(descending=True, stable=True)
        before = probs.cumsum(-1) - probs              # total of the more likely tokens
        drop = before >= top_p
        drop[0] = False                                # never drop everything
        logits[order[drop]] = -torch.inf
    if min_p is not None:
        probs = logits.softmax(-1)
        logits[probs < min_p * probs.max()] = -torch.inf
    return logits.softmax(-1)


def sample_next(logits, temperature=1.0, top_k=None, top_p=None, min_p=None,
                repetition_penalty=1.0, history=(), generator=None) -> int:
    probs = filtered_probs(logits, temperature, top_k, top_p, min_p,
                           repetition_penalty, history)
    if temperature == 0:
        return int(probs.argmax())
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def continue_text(model, prompt_ids, max_new, seed=0, **sampling):
    """The plain loop: read everything again for each new token."""
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    ids = list(prompt_ids)
    for _ in range(max_new):
        logits, _ = model(torch.tensor([ids], device=device))
        ids.append(sample_next(logits[0, -1], history=ids, generator=generator, **sampling))
    return ids[len(prompt_ids):]


def beam_search(next_logprobs, width, max_new, end_id=None, length_power=0.0):
    """next_logprobs(list of B continuations) gives log chances of shape [B, V]."""
    def rank(item):
        score, ids = item
        return score / max(len(ids), 1) ** length_power

    live, done = [(0.0, [])], []
    for _ in range(max_new):
        logp = next_logprobs([ids for _, ids in live])
        total = logp + torch.tensor([score for score, _ in live]).unsqueeze(1)
        best = total.flatten().topk(min(width, total.numel()))
        grown = []
        for score, flat in zip(best.values.tolist(), best.indices.tolist()):
            row, token = divmod(flat, logp.shape[1])
            ids = live[row][1] + [token]
            (done if token == end_id else grown).append((score, ids))
        live = grown
        if not live:
            break
    return max(done + live, key=rank)


# ---------------------------------------------------------------- measuring text

def distinct_n(ids, n):
    """Different n-grams divided by all n-grams. 1 means nothing repeats."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)


def ends_in_loop(ids, max_period=20, min_tokens=12):
    """True if the text ends with one block repeated at least three times."""
    for period in range(1, max_period + 1):
        length = max(3 * period, min_tokens)
        if length > len(ids):
            break
        tail = ids[-length:]
        if all(tail[i] == tail[i - period] for i in range(period, length)):
            return True
    return False


@torch.no_grad()
def surprise(model, prompt_ids, new_ids):
    """Mean -ln p that the model gives to a continuation, at temperature 1."""
    ids = torch.tensor([list(prompt_ids) + list(new_ids)], device=next(model.parameters()).device)
    logits, _ = model(ids[:, :-1])
    first = len(prompt_ids) - 1
    return F.cross_entropy(logits[0, first:].float(), ids[0, first + 1:]).item()


# ---------------------------------------------------------------- checks and lab

def check():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    kept = filtered_probs(logits, min_p=0.1)
    assert (kept > 0).tolist() == [True, True, True, False]
    assert (filtered_probs(logits, top_k=2) > 0).sum() == 2
    assert (filtered_probs(logits, top_p=0.8) > 0).sum() == 2
    assert sample_next(logits, temperature=0) == 0
    assert sample_next(logits, temperature=0, repetition_penalty=2.5, history=[0]) == 1

    draws = torch.Generator().manual_seed(0)
    counts = torch.zeros(4)
    for _ in range(20000):
        counts[sample_next(logits, generator=draws)] += 1
    assert (counts / 20000 - logits.softmax(-1)).abs().max() < 0.02

    # The tree of the lesson: A then 0.4 at best, B then 0.9.
    tree = {(): [0.5, 0.4, 0.1], (0,): [0.4, 0.3, 0.3], (1,): [0.9, 0.05, 0.05],
            (2,): [0.4, 0.3, 0.3]}
    step = lambda rows: torch.tensor([tree[tuple(r)] for r in rows]).log()
    assert beam_search(step, 1, 2)[1] == [0, 0]
    assert beam_search(step, 2, 2)[1] == [1, 0]

    assert distinct_n([1, 2, 1, 2, 1], 2) == 0.5
    assert ends_in_loop([9, 8] + [1, 2, 3, 4] * 3) and not ends_in_loop(list(range(40)))
    print("all checks passed")


DECODERS = {
    "greedy": {"temperature": 0},
    "greedy, penalty 1.2": {"temperature": 0, "repetition_penalty": 1.2},
    "beam, width 4": None,
    "temperature 1": {},
    "top-p 0.9": {"top_p": 0.9},
    "min-p 0.1": {"min_p": 0.1},
}


def split_stories(ids, end_id):
    stories, current = [], []
    for token in ids:
        if token == end_id:
            stories.append(current)
            current = []
        else:
            current.append(token)
    return stories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["check", "lab"], default="lab")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model", default="runs/gpt2_style_seed0.pt")
    parser.add_argument("--prompts", type=int, default=50)
    args = parser.parse_args()
    if args.mode == "check":
        return check()

    import tokenizer_lab
    from train_lab import END, load_ids, load_model, load_tokenizer, pick_device
    vocab, merges = load_tokenizer(args.data_dir)
    val_ids = load_ids(args.data_dir, "valid", 5)
    end_id = tokenizer_lab.encode(END, vocab, merges, [END])[0]
    model = load_model(args.model, pick_device())
    device = next(model.parameters()).device
    prompt_len, scored = 32, 96

    stories = [s for s in split_stories(val_ids.tolist(), end_id) if len(s) >= prompt_len + scored]
    stories = stories[:args.prompts]
    texts = {"real stories": [s[prompt_len:prompt_len + scored] for s in stories]}

    for name, settings in DECODERS.items():
        texts[name] = []
        for number, story in enumerate(stories):
            prompt = story[:prompt_len]
            if settings is None:
                def step(rows):
                    batch = torch.tensor([prompt + r for r in rows], device=device)
                    with torch.no_grad():
                        logits, _ = model(batch)
                    return logits[:, -1].float().log_softmax(-1).cpu()
                new = beam_search(step, 4, scored, end_id)[1]
            else:
                new = continue_text(model, prompt, scored, seed=number, **settings)
            texts[name].append(new[:new.index(end_id)] if end_id in new else new)

    print(f"{'':22}{'full':>6}{'distinct-1':>12}{'distinct-4':>12}{'loops':>8}{'-ln p':>8}")
    for name, rows in texts.items():
        full = [(s, r) for s, r in zip(stories, rows) if len(r) == scored]
        if not full:
            print(f"{name:22}{0:6d}   every text ended early")
            continue
        def mean(values):
            return sum(values) / len(full)
        print(f"{name:22}{len(full):6d}"
              f"{mean([distinct_n(r, 1) for _, r in full]):12.3f}"
              f"{mean([distinct_n(r, 4) for _, r in full]):12.3f}"
              f"{mean([ends_in_loop(r) for _, r in full]):8.2f}"
              f"{mean([surprise(model, s[:prompt_len], r) for s, r in full]):8.3f}")

    for number in range(min(3, len(stories))):
        print(f"\n=== prompt {number}: {tokenizer_lab.decode(stories[number][:prompt_len], vocab)}")
        for name, rows in texts.items():
            print(f"--- {name}\n{tokenizer_lab.decode(rows[number], vocab)}")


if __name__ == "__main__":
    main()
