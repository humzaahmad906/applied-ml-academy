"""NOT RUN YET on a real model. Only the sums and the toy rounding have been checked.

From an adapter on disk to a model that answers: how big is it, how is it rounded, and is it still the same model?

python code/run_it_yourself_lab.py sums                    # sizes and memory, plain Python
python code/run_it_yourself_lab.py rounding                # the three rounding examples of the lesson
python code/run_it_yourself_lab.py template merged http://localhost:8080
                                                      # the prompt of a llama.cpp server against the tokenizer in merged/
python code/run_it_yourself_lab.py parity prompts.jsonl http://localhost:8000 sql-merged http://localhost:8080 sql-q4
                                                      # old server and model name, then new server and model name

prompts.jsonl has one {"prompt": "...", "answer": "..."} per line. 'template' needs transformers,
'parity' needs the packages of compare_models_lab.py.
"""
import json
import sys
import urllib.request

# Weights and layer sizes from the config files on Hugging Face, read on 23 December 2026.
MODELS = {
    "Qwen2.5-1.5B-Instruct": dict(params=1_543_714_304, layers=28, hidden=1536, inner=8960, kv_heads=2, head=128),
    "Qwen2.5-7B-Instruct": dict(params=7_615_616_512, layers=28, hidden=3584, inner=18_944, kv_heads=4, head=128),
}
# Average bits per weight that the llama.cpp quantize page lists for Llama 3.1 8B (23 December 2026).
# Another model mixes its layers a little differently, so the sizes below are estimates.
BITS = {"F16": 16.0005, "Q8_0": 8.5008, "Q6_K": 6.5633, "Q5_K_M": 5.7036, "Q4_K_M": 4.8944, "Q3_K_M": 3.9960,
        "Q2_K": 3.1593}


# --- sizes ------------------------------------------------------------------

def file_gb(params, bits):
    """Size of the weights in GB (10^9 bytes)."""
    return params * bits / 8 / 1e9


def lora_params(m, rank):
    """Numbers in an adapter on all seven linear layers of each block: rank * (inputs + outputs) for each layer."""
    h, i, kv = m["hidden"], m["inner"], m["kv_heads"] * m["head"]
    return rank * m["layers"] * (2 * (h + h) + 2 * (h + kv) + 3 * (h + i))


def cache_gb(m, tokens, value_bytes=2):
    """KV cache for this many tokens in total, over all conversations (lesson 7.18)."""
    return 2 * m["layers"] * m["kv_heads"] * m["head"] * value_bytes * tokens / 1e9


def serving_gb(m, n, rank):
    """(n merged copies, one base with n adapters), 16-bit weights, without cache."""
    base = file_gb(m["params"], 16)
    return n * base, base + n * file_gb(lora_params(m, rank), 16)


# --- rounding ---------------------------------------------------------------

def to_grid(w, step, top):
    """Nearest multiple of step, with at most top steps on each side of zero."""
    return max(-top, min(top, round(w / step))) * step


def best_step(weights, importance, steps, top):
    """The step with the smallest importance-weighted squared error. Importance is the mean squared input."""
    def cost(step):
        return sum(c * (w - to_grid(w, step, top)) ** 2 for w, c in zip(weights, importance))
    best = min(steps, key=cost)
    return best, cost(best)


def gptq_pair(w, rows, step, top=7):
    """GPTQ's idea with two weights: round the first, let the second repair the output, then round the second.

    rows are the calibration inputs (x1, x2). GPTQ does this for a whole row of weights.
    """
    q1 = to_grid(w[0], step, top)
    error = q1 - w[0]
    repair = -error * sum(a * b for a, b in rows) / sum(b * b for _, b in rows)
    return q1, to_grid(w[1] + repair, step, top)


def output_error(w, q, rows):
    """Sum over the inputs of (output with w - output with q) squared."""
    return sum(sum((a - b) * x for a, b, x in zip(w, q, row)) ** 2 for row in rows)


def awq_scale(weights, scales, top):
    """AWQ's idea: multiply before rounding, divide after. All weights share one step, set by the largest."""
    scaled = [w * s for w, s in zip(weights, scales)]
    step = max(abs(w) for w in scaled) / top
    return [to_grid(w, step, top) / s for w, s in zip(scaled, scales)]


# --- is it still the same model? --------------------------------------------

def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.load(reply)


def chat_client(url, model, max_tokens=200):
    """A model function: prompt in, (text, why it stopped) out. For any server with the OpenAI chat API."""
    def ask(prompt):
        choice = post(f"{url.rstrip('/')}/v1/chat/completions", dict(
            model=model, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]))["choices"][0]
        return choice["message"]["content"] or "", choice["finish_reason"]
    return ask


def parity(old_ask, new_ask, examples, check, margin=0.03):
    """Ask two model functions the same prompts. check(i, text) scores one answer, as in compare_models."""
    from compare_models_lab import compare_models
    old = [old_ask(e["prompt"]) for e in examples]
    new = [new_ask(e["prompt"]) for e in examples]
    result = compare_models([t for t, _ in old], [t for t, _ in new], check, margin)
    result["same_text"] = sum(a == b for (a, _), (b, _) in zip(old, new)) / len(examples)
    result["ran_to_limit"] = tuple(sum(why == "length" for _, why in answers) for answers in (old, new))
    result["broken"] = [i for i, ((a, _), (b, _)) in enumerate(zip(old, new)) if check(i, b) < check(i, a)]
    return result


def first_difference(a, b):
    """Position of the first character that differs, or None if the two texts are equal."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


# --- commands ---------------------------------------------------------------

def sums():
    for name, m in MODELS.items():
        print(f"\n{name}")
        for kind, bits in BITS.items():
            print(f"  {kind:<8}{file_gb(m['params'], bits):6.2f} GB")
        print(f"  cache for 4,096 tokens: {cache_gb(m, 4096):.2f} GB")
        print(f"  adapter, rank 16: {lora_params(m, 16):,} numbers, {file_gb(lora_params(m, 16), 16) * 1000:.0f} MB in 16 bits")
        for n in (1, 10, 50):
            merged, shared = serving_gb(m, n, 16)
            print(f"  {n:>2} tuned models: merged copies {merged:.1f} GB, one base with adapters {shared:.1f} GB")


def rounding():
    print("--- 1. Importance decides the step")
    for importance in ((1, 1), (1, 25)):
        step, cost = best_step((1.0, 0.4), importance, (0.5, 0.4), top=2)
        print(f"importance {importance}: step {step}, weighted error {cost:.2f}")
    print("--- 2. GPTQ: the calibration rows decide the second weight")
    w, together, opposite = (0.44, 0.34), ((1, 1), (2, 1)), ((1, -1), (2, -1))
    choices = dict(plain=(to_grid(w[0], 0.1, 7), to_grid(w[1], 0.1, 7)), together=gptq_pair(w, together, 0.1),
                   opposite=gptq_pair(w, opposite, 0.1))
    for name, q in choices.items():
        print(f"{name:<10}({q[0]:.1f}, {q[1]:.1f})  error on 'together' {output_error(w, q, together):.4f}, "
              f"on 'opposite' {output_error(w, q, opposite):.4f}")
    print("--- 3. AWQ: scale the weight that meets large inputs")
    w, x = (0.22, 0.90), (10, 1)
    for s in (1, 3, 4, 5):
        q = awq_scale(w, (s, 1), top=3)
        print(f"scale {s}: ({q[0]:.3f}, {q[1]:.3f}), output off by {sum((a - b) * v for a, b, v in zip(q, w, x)):+.3f}")


def template(folder, url):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    user = {"role": "user", "content": "How many users?"}
    for messages in ([user], [{"role": "system", "content": "Write SQL."}, user]):
        ours = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        theirs = post(f"{url.rstrip('/')}/apply-template", dict(messages=messages))["prompt"]
        at = first_difference(ours, theirs)
        print("same prompt" if at is None else f"differs at character {at}: {ours[at:at + 60]!r} against {theirs[at:at + 60]!r}")


def run_parity(path, old_url, old_model, new_url, new_model):
    with open(path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]

    def check(i, text):
        return " ".join(text.split()).lower() == " ".join(examples[i]["answer"].split()).lower()
    result = parity(chat_client(old_url, old_model), chat_client(new_url, new_model), examples, check)
    for key, value in result.items():
        print(f"{key:<14}{value}")


if __name__ == "__main__":
    commands = dict(sums=(sums, 0), rounding=(rounding, 0), template=(template, 2), parity=(run_parity, 5))
    function, count = commands.get(sys.argv[1] if len(sys.argv) > 1 else "", (None, 0))
    if function is None or len(sys.argv) != 2 + count:
        print(__doc__)
    else:
        function(*sys.argv[2:])
