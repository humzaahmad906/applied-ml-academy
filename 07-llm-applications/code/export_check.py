"""Exported graphs, parity checks and pruning, on toys that fit on any computer.

What was tried, on a CPU: `check` below, and compare() for a small model with random weights that was exported with
PyTorch's older ONNX exporter. What was not tried: `onnx` with a real model, and with the current exporter, which
needs the package onnxscript.

python code/export_check.py check       # hand sums, the toy recorder, torch.export and pruning (numpy, torch)
python code/export_check.py time        # one layer: full, half zeros, half removed. Seconds on your own processor
python code/export_check.py onnx sentence-transformers/all-MiniLM-L6-v2 texts.txt minilm_onnx
                                   # needs: uv pip install onnx onnxscript onnxruntime transformers
                                   # texts.txt has one text on each line, of very different lengths
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np


# ---------- 1. A recorder in a few lines: what an exported graph is ----------
class Traced:
    """A value that writes down every operation done with it."""
    def __init__(self, value, name, steps):
        self.value, self.name, self.steps = value, name, steps

    def _record(self, op, value, *inputs):
        name = f"v{len(self.steps) + 1}"
        self.steps.append((name, op, inputs))
        return Traced(value, name, self.steps)

    def __mul__(self, number):
        return self._record("mul", self.value * number, self.name, number)

    def __add__(self, number):
        return self._record("add", self.value + number, self.name, number)

    def sum(self):
        return self._record("sum", self.value.sum(), self.name)

    def __gt__(self, number):
        return bool(self.value > number)              # a plain True or False: nothing is recorded here


def record(function, example):
    steps = []
    out = function(Traced(np.asarray(example, float), "x", steps))
    return steps, out.name


def replay(graph, x):
    steps, out = graph
    values = {"x": np.asarray(x, float)}
    for name, op, inputs in steps:
        a = [values[i] if isinstance(i, str) else i for i in inputs]
        values[name] = a[0] * a[1] if op == "mul" else a[0] + a[1] if op == "add" else a[0].sum()
    return values[out]


def two_ways(x):
    if x.sum() > 0:
        return x * 2 + 1
    return x * -1


# ---------- 2. Parity ----------
def parity(old, new):
    """Compares two arrays of scores, one row for each input."""
    old, new = np.asarray(old, float), np.asarray(new, float)
    if old.shape != new.shape:
        raise ValueError(f"shapes differ: {old.shape} and {new.shape}")
    if not np.isfinite(new).all():
        raise ValueError("the new model returns inf or nan")
    gap = np.abs(old - new).max(axis=1)               # largest difference in each row
    best = np.sort(old, axis=1)
    margin = best[:, -1] - best[:, -2]                # first choice minus second choice
    return {"largest gap": float(gap.max()),
            "first choice changed": int((old.argmax(1) != new.argmax(1)).sum()),
            "could change": int((margin <= 2 * gap).sum())}


# ---------- 3. Sizes ----------
def bits_with_mask(bits, zeros):
    """Bits per weight when the zeros are left out and a mask of 1 bit says where they were."""
    return 1 + (1 - zeros) * bits


def bits_with_positions(bits, zeros, position=32):
    """Bits per weight when each weight that is left also stores its position."""
    return (1 - zeros) * (bits + position)


QWEN = dict(layers=28, hidden=1536, inner=8960, heads=12, kv_heads=2, head=128, vocab=151_936)   # its config file


def qwen_parts(m=QWEN):
    """Number of weights in one block, split into parts. Lesson 7.37 has the same model."""
    h, kv = m["hidden"], m["kv_heads"] * m["head"]
    inner = 3 * h * m["inner"]
    attention = (h * h + h) + 2 * (h * kv + kv) + h * h
    return {"inner": inner, "attention": attention, "norms": 2 * h, "block": inner + attention + 2 * h,
            "one head": 2 * h * m["head"]}


# ---------- 4. A small model to cut ----------
def make_model(width=32, inner=64, layers=4):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.up, self.down = nn.Linear(width, inner), nn.Linear(inner, width)

        def forward(self, x):
            return x + self.down(torch.relu(self.up(x)))

    class Tagger(nn.Module):
        """Scores 5 labels for a text of any length, from one vector per token."""
        def __init__(self):
            super().__init__()
            self.position = nn.Parameter(torch.randn(512, width) * 0.1)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.head = nn.Linear(width, 5)

        def forward(self, x):                         # x: texts, tokens, width
            x = x + self.position[:x.shape[1]]
            for block in self.blocks:
                x = block(x)
            return self.head(x.mean(dim=1))

    torch.manual_seed(0)
    return Tagger().eval()


def zero_smallest(weight, share):
    """A copy of the matrix in which the smallest weights are zero. The shape stays."""
    import torch
    k = int(weight.numel() * share)
    order = weight.abs().flatten().argsort()
    out = weight.clone().flatten()
    out[order[:k]] = 0
    return out.view_as(weight).to(torch.float32)


def neuron_scores(block):
    """Size of what goes in, times size of what comes out."""
    into = (block.up.weight.square().sum(dim=1) + block.up.bias.square()).sqrt()
    return into * block.down.weight.norm(dim=0)


def remove_neurons(block, keep):
    """A new block with only the `keep` strongest neurons. Both matrices really get smaller."""
    import torch
    from torch import nn
    chosen = neuron_scores(block).argsort(descending=True)[:keep].sort().values
    small = copy.deepcopy(block)
    small.up = nn.Linear(block.up.in_features, keep)
    small.down = nn.Linear(keep, block.down.out_features)
    with torch.no_grad():
        small.up.weight.copy_(block.up.weight[chosen])
        small.up.bias.copy_(block.up.bias[chosen])
        small.down.weight.copy_(block.down.weight[:, chosen])
        small.down.bias.copy_(block.down.bias)
    return small


def remove_layers(model, drop):
    """Leaves out whole blocks. The shortcut around each block keeps the shapes right."""
    from torch import nn
    small = copy.deepcopy(model)
    small.blocks = nn.ModuleList(b for i, b in enumerate(small.blocks) if i not in set(drop))
    return small


def count(model):
    return sum(p.numel() for p in model.parameters())


# ---------- 5. A real model in ONNX ----------
def compare(name, run_old, run_new, batches):
    """Both functions turn (ids, mask) into one vector of length 1 for each text."""
    old = np.concatenate([run_old(*b) for b in batches])
    new = np.concatenate([run_new(*b) for b in batches])
    if not np.isfinite(new).all():
        raise SystemExit(f"{name}: inf or nan in the output")

    def nearest(v):
        scores = v @ v.T
        np.fill_diagonal(scores, -2)
        return scores.argmax(axis=1)
    print(f"{name}: largest gap {np.abs(old - new).max():.2e}, lowest cosine {(old * new).sum(axis=1).min():.6f}, "
          f"nearest text changed for {(nearest(old) != nearest(new)).sum()} of {len(old)}")


def make_batches(tok, texts):
    """Batches of 1, 2, 3, ... texts in file order, so that size, length and padding all change."""
    batches, start, size = [], 0, 1
    while start < len(texts):
        enc = tok(texts[start:start + size], padding=True, truncation=True, max_length=512, return_tensors="np")
        batches.append((enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)))
        start, size = start + size, size % 8 + 1
    return batches


def make_embedder(model):
    import torch

    class Embedder(torch.nn.Module):
        """The averaging is part of the file, so the app cannot get it wrong."""
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return torch.nn.functional.normalize(mean, dim=1)
    return Embedder().eval()


def session_runner(path):
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda ids, mask: session.run(None, {"input_ids": ids, "attention_mask": mask})[0]


def export_onnx(name, texts_file, folder):
    try:
        import onnxscript  # noqa: F401
        import torch
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from transformers import AutoModel, AutoTokenizer
    except ImportError as problem:
        raise SystemExit(f"{problem}. Try: uv pip install onnx onnxscript onnxruntime transformers torch") from None
    texts = [t.strip() for t in Path(texts_file).read_text(encoding="utf-8").splitlines() if t.strip()]
    if len(texts) < 10:
        raise SystemExit("give at least 10 texts, from a few words to a few hundred")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(name)
    embedder = make_embedder(AutoModel.from_pretrained(name, dtype=torch.float32))
    example = tok(["two short", "texts to record with"], padding=True, return_tensors="pt")
    both = {0: "batch", 1: "tokens"}
    torch.onnx.export(embedder, (example["input_ids"], example["attention_mask"]), str(folder / "model.onnx"),
                      input_names=["input_ids", "attention_mask"], output_names=["vector"],
                      dynamic_shapes=(both, both), dynamo=True)
    tok.save_pretrained(folder)
    quantize_dynamic(folder / "model.onnx", folder / "model_int8.onnx", weight_type=QuantType.QInt8)

    def in_torch(ids, mask):
        with torch.no_grad():
            return embedder(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
    batches = make_batches(tok, texts)
    compare("model.onnx", in_torch, session_runner(folder / "model.onnx"), batches)
    compare("model_int8.onnx", in_torch, session_runner(folder / "model_int8.onnx"), batches)


# ---------- 6. The checks ----------
def check():
    import torch
    from torch.export import Dim, export
    from torch.nn.utils import prune

    # the recorder keeps one side of the if
    graph = record(two_ways, [1, 2])
    assert replay(graph, [1, 2]).tolist() == [3, 5]
    assert two_ways(np.array([-3.0, 1])).tolist() == [3, -1] and replay(graph, [-3, 1]).tolist() == [-5, 3]

    # a gap of 0.003 cannot turn a margin of 0.01, a gap of 0.02 can
    assert parity([[2.31, 2.30, 0]], [[2.307, 2.303, 0]])["could change"] == 0
    assert parity([[2.31, 2.30, 0]], [[2.29, 2.32, 0]])["first choice changed"] == 1

    # sizes
    assert bits_with_mask(16, 0.5) == 9 and bits_with_mask(4, 0.5) == 3 and bits_with_mask(4, 0.25) == 4
    assert bits_with_positions(16, 0.5) == 24 and abs(bits_with_positions(16, 2 / 3) - 16) < 1e-9
    p = qwen_parts()
    assert p["inner"] == 41_287_680 and p["attention"] == 5_507_072 and p["one head"] == 393_216
    assert 28 * p["block"] + QWEN["vocab"] * QWEN["hidden"] + QWEN["hidden"] == 1_543_714_304
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(70_000).astype(np.float16))      # the largest 16-bit float is 65,504

    # torch.export: a fixed length unless you say otherwise
    model, ten, twelve = make_model(), torch.randn(2, 10, 32), torch.randn(3, 12, 32)
    fixed = export(model, (ten,)).module()
    try:
        fixed(twelve)
        raise SystemExit("the fixed graph accepted another shape")
    except AssertionError:
        pass
    free = export(model, (ten,), dynamic_shapes=({0: Dim("texts", max=64), 1: Dim("tokens", max=512)},)).module()
    with torch.no_grad():
        for x in (ten, twelve, torch.randn(1, 300, 32)):
            assert parity(model(x).numpy(), free(x).numpy())["largest gap"] < 1e-5

    # zeros keep every shape; PyTorch's prune even stores a mask next to the old weights
    layer = copy.deepcopy(model.blocks[0].up)
    before = sum(t.numel() for t in layer.state_dict().values())
    prune.l1_unstructured(layer, "weight", amount=0.5)
    assert sum(t.numel() for t in layer.state_dict().values()) == before + layer.weight.numel()
    prune.remove(layer, "weight")
    assert sum(t.numel() for t in layer.state_dict().values()) == before
    assert torch.equal(layer.weight, zero_smallest(model.blocks[0].up.weight, 0.5))

    # removing neurons: the same result as setting them to zero, with smaller matrices
    block, x = model.blocks[0], torch.randn(7, 32)
    small, masked = remove_neurons(block, 48), copy.deepcopy(block)
    weak = neuron_scores(block).argsort()[:16]
    with torch.no_grad():
        masked.down.weight[:, weak] = 0
        assert torch.allclose(small(x), masked(x), atol=1e-5)
    assert small.up.weight.shape == (48, 32) and small.down.weight.shape == (32, 48)

    shorter = remove_layers(model, [2])
    assert count(model) - count(shorter) == count(model.blocks[2]) and shorter(ten).shape == model(ten).shape
    print("all checks passed")


def time_layers(width=2048, rounds=50):
    import torch
    torch.manual_seed(0)
    full, x = torch.randn(width, width), torch.randn(width, 64)
    kinds = {"full": full, "half zeros": zero_smallest(full, 0.5), "half the rows removed": full[: width // 2]}
    for name, w in kinds.items():
        times = []
        for _ in range(rounds):
            start = time.perf_counter()
            w @ x
            times.append(time.perf_counter() - start)
        print(f"{name:<22} {1000 * np.median(times):.3f} ms, middle of {rounds} rounds")


def main():
    words = sys.argv[1:]
    if words == ["check"]:
        check()
    elif words == ["time"]:
        time_layers()
    elif len(words) == 4 and words[0] == "onnx":
        export_onnx(*words[1:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
