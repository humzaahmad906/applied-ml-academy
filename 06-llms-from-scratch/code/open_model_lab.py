"""Lesson 6.27: open a released model. On 24 December 2026 `check` was run on a laptop CPU with random weights,
also against transformers 5.3. `count`, `load` and `--compare` were tried on small folders made by export_release.
The real SmolLM2-135M was not downloaded or run for this lesson.

python code/open_model_lab.py check                               # no download needed
python code/open_model_lab.py count data/smollm2-135m/config.json
python code/open_model_lab.py load data/smollm2-135m              # needs the download, and `tokenizers`
python code/open_model_lab.py load data/smollm2-135m --compare    # also needs `transformers`
"""
import argparse
import json
import logging
import struct
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from block_lab import Config, TinyLM, count_params

log = logging.getLogger(__name__)

DTYPES = {"F32": (torch.float32, 4), "F16": (torch.float16, 2), "BF16": (torch.bfloat16, 2)}
NAMES = {dtype: name for name, (dtype, _) in DTYPES.items()}

SMOLLM2_135M = {                 # copied from the config on its model page, read on 24 December 2026
    "architectures": ["LlamaForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 0,
    "eos_token_id": 0, "hidden_act": "silu", "hidden_size": 576, "initializer_range": 0.041666666666666664,
    "intermediate_size": 1536, "is_llama_config": True, "max_position_embeddings": 8192, "model_type": "llama",
    "num_attention_heads": 9, "num_hidden_layers": 30, "num_key_value_heads": 3, "pretraining_tp": 1,
    "rms_norm_eps": 1e-05, "rope_interleaved": False, "rope_scaling": None, "rope_theta": 100000,
    "tie_word_embeddings": True, "torch_dtype": "bfloat16", "transformers_version": "4.40.1", "use_cache": True,
    "vocab_size": 49152}


# ---------------------------------------------------------------- the file format

def read_header(path):
    """(header, data_start): the JSON dict, and the position in the file where the byte buffer starts."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]                  # little-endian, unsigned, 64 bits
        if 8 + size > Path(path).stat().st_size:
            raise ValueError(f"{path}: the header claims {size} bytes, more than the file holds")
        header = json.loads(f.read(size))
    return header, 8 + size


def load_safetensors(path):
    header, data_start = read_header(path)
    buffer = bytearray(Path(path).read_bytes()[data_start:])      # writable, as torch.frombuffer wants
    tensors, used = {}, 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in DTYPES:
            raise ValueError(f"{name}: this loader does not know the dtype {info['dtype']}")
        dtype, width = DTYPES[info["dtype"]]
        begin, end = info["data_offsets"]
        count = 1
        for side in info["shape"]:
            count *= side
        if end - begin != count * width or not 0 <= begin <= end <= len(buffer):
            raise ValueError(f"{name}: shape {info['shape']} and offsets {begin} to {end} do not agree")
        tensors[name] = torch.frombuffer(buffer, dtype=dtype, count=count, offset=begin).reshape(info["shape"])
        used += end - begin
    if used != len(buffer):
        raise ValueError(f"{path}: {len(buffer) - used} bytes belong to no tensor")
    return tensors


def save_safetensors(tensors, path, metadata=None):
    header, blobs, position = {}, [], 0
    if metadata:
        header["__metadata__"] = metadata
    for name, tensor in tensors.items():
        t = tensor.detach().cpu().contiguous()
        blob = t.flatten().view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [position, position + len(blob)]}
        blobs.append(blob)
        position += len(blob)
    text = json.dumps(header).encode("utf-8")
    text += b" " * (-len(text) % 8)                               # the format allows spaces at the end
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.writelines(blobs)


def load_release(folder):
    """All tensors of a release: one file, or the shards that the index file names."""
    index = Path(folder) / "model.safetensors.index.json"
    if not index.exists():
        return load_safetensors(Path(folder) / "model.safetensors")
    where = json.loads(index.read_text())["weight_map"]
    tensors = {}
    for shard in sorted(set(where.values())):
        tensors |= load_safetensors(Path(folder) / shard)
    if set(tensors) != set(where):
        raise ValueError(f"index and shards disagree about {sorted(set(tensors) ^ set(where))[:5]}")
    return tensors


# ---------------------------------------------------------------- the config

def head_size(config):
    return config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]


def params_from_config(config):
    """Count the weights of a Llama-shaped model from its config alone."""
    d, layers = config["hidden_size"], config["num_hidden_layers"]
    heads, size = config["num_attention_heads"], head_size(config)
    kv = config.get("num_key_value_heads") or heads
    parts = {"q and output": 2 * d * heads * size, "k and v": 2 * d * kv * size,
             "feed-forward": 3 * d * config["intermediate_size"], "two norms": 2 * d}
    parts["one block"] = sum(parts.values())
    parts["all blocks"] = layers * parts["one block"]
    parts["embedding"] = config["vocab_size"] * d
    parts["head"] = 0 if config["tie_word_embeddings"] else config["vocab_size"] * d
    parts["final norm"] = d
    parts["total"] = sum(parts[k] for k in ("all blocks", "embedding", "head", "final norm"))
    return parts


def kv_bytes_per_token(config, bytes_per_value=2):
    kv = config.get("num_key_value_heads") or config["num_attention_heads"]
    return 2 * config["num_hidden_layers"] * kv * head_size(config) * bytes_per_value


SHAPE_KEYS = {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "max_position_embeddings", "tie_word_embeddings", "rope_theta",
              "rope_parameters", "head_dim"}
# These change nothing in the forward pass at inference, or we check them elsewhere (the token ids).
HARMLESS_KEYS = {"architectures", "attention_dropout", "bos_token_id", "eos_token_id", "pad_token_id", "dtype",
                 "torch_dtype", "initializer_range", "is_llama_config", "transformers_version", "use_cache"}
# These would change the numbers. We can follow only one value of each.
ONLY_VALUE = {"model_type": "llama", "hidden_act": "silu", "rms_norm_eps": 1e-5, "attention_bias": False,
              "mlp_bias": False, "rope_scaling": None, "rope_interleaved": False, "pretraining_tp": 1}
KNOWN_KEYS = SHAPE_KEYS | HARMLESS_KEYS | set(ONLY_VALUE)
# A config that leaves one of these out relies on a default. We do not guess it.
MUST_BE_WRITTEN = {"model_type", "rms_norm_eps", "tie_word_embeddings", "max_position_embeddings"}


def tinylm_config(config):
    """Translate a config, or refuse it and name the key that we cannot follow."""
    unknown = sorted(set(config) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"config keys that this loader does not know: {unknown}")
    missing = sorted(MUST_BE_WRITTEN - set(config))
    if missing:
        raise ValueError(f"config keys that must be written down: {missing}")
    for key, value in ONLY_VALUE.items():
        if key in config and config[key] != value:
            raise ValueError(f"{key} is {config[key]!r}, and TinyLM can only follow {value!r}")
    heads = config["num_attention_heads"]
    if head_size(config) * heads != config["hidden_size"]:
        raise ValueError(f"head_dim is {config['head_dim']}, and TinyLM needs width divided by heads")
    rope = config.get("rope_parameters") or {}                    # newer configs keep theta in here
    if rope.get("rope_type", "default") != "default" or set(rope) - {"rope_type", "rope_theta"}:
        raise ValueError(f"rope_parameters is {rope}, and TinyLM can only follow the default type")
    theta = config.get("rope_theta", rope.get("rope_theta"))
    if theta is None:
        raise ValueError("the config gives no rope_theta")
    return Config(vocab_size=config["vocab_size"], n_layers=config["num_hidden_layers"],
                  d_model=config["hidden_size"], n_heads=heads,
                  n_kv_heads=config.get("num_key_value_heads") or heads, ctx=config["max_position_embeddings"],
                  d_ff=config["intermediate_size"], norm="rms", ffn="swiglu", pos="rope", rope_theta=float(theta),
                  fused_attention=True, tie=config["tie_word_embeddings"])


# ---------------------------------------------------------------- the name map

def name_map(n_layers):
    """Release name -> TinyLM name. The head is handled apart, because a tied release has none."""
    names = {"model.embed_tokens.weight": "embed.weight", "model.norm.weight": "final_norm.gain"}
    for i in range(n_layers):
        theirs, ours = f"model.layers.{i}.", f"blocks.{i}."
        names |= {theirs + "self_attn.q_proj.weight": ours + "attn.q.weight",
                  theirs + "self_attn.k_proj.weight": ours + "attn.k.weight",
                  theirs + "self_attn.v_proj.weight": ours + "attn.v.weight",
                  theirs + "self_attn.o_proj.weight": ours + "attn.out.weight",
                  theirs + "mlp.gate_proj.weight": ours + "ffn.gate.weight",
                  theirs + "mlp.up_proj.weight": ours + "ffn.up.weight",
                  theirs + "mlp.down_proj.weight": ours + "ffn.down.weight",
                  theirs + "input_layernorm.weight": ours + "attn_norm.gain",
                  theirs + "post_attention_layernorm.weight": ours + "ffn_norm.gain"}
    return names


def to_neighbours(weight, heads):
    """Rows of q or k: from the pairs (0, half), (1, half + 1) to the pairs (0, 1), (2, 3)."""
    size = weight.shape[0] // heads
    return weight.reshape(heads, 2, size // 2, -1).transpose(1, 2).reshape(weight.shape)


def to_halves(weight, heads):
    """The way back, as in to_llama of block_lab."""
    size = weight.shape[0] // heads
    return weight.reshape(heads, size // 2, 2, -1).transpose(1, 2).reshape(weight.shape)


def rotary_heads(name, cfg):
    """Number of heads if this matrix needs its rows reordered, else None."""
    return {"attn.q.weight": cfg.n_heads, "attn.k.weight": cfg.n_kv_heads}.get(name.split(".", 2)[-1])


def from_llama_state(state, cfg):
    names = name_map(cfg.n_layers)
    head = state.get("lm_head.weight")
    missing, extra = set(names) - set(state), set(state) - set(names) - {"lm_head.weight"}
    if missing or extra:
        raise ValueError(f"missing tensors {sorted(missing)[:5]}, unexpected tensors {sorted(extra)[:5]}")
    if head is None and not cfg.tie:
        raise ValueError("the config says untied, but the release has no lm_head.weight")
    if head is not None and cfg.tie and not torch.equal(head, state["model.embed_tokens.weight"]):
        raise ValueError("the config says tied, but lm_head.weight differs from the embedding")
    ours = {}
    for theirs, name in names.items():
        weight, heads = state[theirs].float(), rotary_heads(name, cfg)
        ours[name] = to_neighbours(weight, heads) if heads else weight
    ours["head.weight"] = ours["embed.weight"] if head is None else head.float()
    model = TinyLM(cfg)
    model.load_state_dict(ours, strict=True)
    if cfg.tie and model.head.weight is not model.embed.weight:
        raise RuntimeError("the head should be the embedding")
    return model.eval()


def export_release(model, folder):
    """Write config.json and model.safetensors as a Llama-shaped release."""
    c = model.cfg
    if (c.norm, c.ffn, c.pos) != ("rms", "swiglu", "rope"):
        raise ValueError("only the modern model has the Llama shape")
    config = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": c.vocab_size,
              "hidden_size": c.d_model, "intermediate_size": c.ffn_width, "num_hidden_layers": c.n_layers,
              "num_attention_heads": c.n_heads, "num_key_value_heads": c.n_kv_heads, "hidden_act": "silu",
              "max_position_embeddings": c.ctx, "rms_norm_eps": 1e-5, "rope_theta": c.rope_theta,
              "rope_scaling": None, "attention_bias": False, "tie_word_embeddings": c.tie, "torch_dtype": "float32"}
    ours, state = model.state_dict(), {}
    for theirs, name in name_map(c.n_layers).items():
        heads = rotary_heads(name, c)
        state[theirs] = to_halves(ours[name], heads) if heads else ours[name]
    if not c.tie:
        state["lm_head.weight"] = ours["head.weight"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    save_safetensors(state, folder / "model.safetensors", {"format": "pt"})


def open_release(folder):
    """(model, config). Refuses anything it does not understand."""
    config = json.loads((Path(folder) / "config.json").read_text())
    cfg, state = tinylm_config(config), load_release(folder)
    found = sum(t.numel() for t in state.values())
    if found != params_from_config(config)["total"]:
        raise ValueError(f"the files hold {found:,} weights, the config needs {params_from_config(config)['total']:,}")
    return from_llama_state(state, cfg), config


# ---------------------------------------------------------------- the parity ladder

@torch.no_grad()
def rungs(model, ids):
    """Embedding, every block (the last one after the final norm), and the logits."""
    if not isinstance(model, TinyLM):
        out = model(ids, output_hidden_states=True, use_cache=False)
        return [*out.hidden_states, out.logits]                   # transformers norms the last hidden state
    T = ids.shape[1]
    x, rope = model.embed(ids), (model.cos[:T], model.sin[:T])
    found = [x]
    for block in model.blocks:
        x, _ = block(x, rope)
        found.append(x)
    found[-1] = model.final_norm(x)
    return [*found, model.head(found[-1])]


@torch.no_grad()
def greedy(model, ids, new=20):
    """Greedy tokens without a cache, so that only the forward pass is tested."""
    for _ in range(new):
        out = model(ids)
        logits = out[0] if isinstance(model, TinyLM) else out.logits
        ids = torch.cat((ids, logits[:, -1:].argmax(-1)), dim=1)
    return ids[:, -new:]


def parity_ladder(ours, theirs, ids, tol):
    """Climb until the first rung that fails. A rung is (name, largest absolute difference, ok).

    The limit of a rung is tol times its largest number, and at least tol.
    """
    ids = torch.as_tensor(ids).reshape(1, -1)
    mine, other = rungs(ours, ids), rungs(theirs, ids)
    last = len(mine) - 2
    names = ["embedding"] + [f"block {i}" for i in range(last)] + ["logits"]
    names[last] += " and final norm"
    ladder = []
    for name, a, b in zip(names, mine, other, strict=True):
        gap = (a.float() - b.float()).abs().max().item()
        ladder.append((name, gap, gap <= tol * max(1.0, b.abs().max().item())))
        if not ladder[-1][2]:
            return ladder
    different = (greedy(ours, ids) != greedy(theirs, ids)).sum().item()
    return [*ladder, ("20 greedy tokens", float(different), different == 0)]


def show(ladder):
    for name, gap, ok in ladder:
        log.info("%-24s %.2e  %s", name, gap, "ok" if ok else "FAILS HERE")


# ---------------------------------------------------------------- the tokenizer

HARD_STRINGS = ("Hello world", "  two spaces,   then three", "3.14159 and 1,000,000", "naïve café 🙂", "Zażółć gęślą",
                "line one\nline two\n")


def check_tokenizer(folder, config):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit("this step needs tokenizers: uv pip install tokenizers") from None
    tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    if tokenizer.get_vocab_size() > config["vocab_size"]:
        raise ValueError(f"{tokenizer.get_vocab_size()} tokens, but only {config['vocab_size']} rows in the embedding")
    for key in ("bos_token_id", "eos_token_id"):
        log.info("%s is %s, which the tokenizer calls %r", key, config.get(key),
                 None if config.get(key) is None else tokenizer.id_to_token(config[key]))
    ids = tokenizer.encode("Hello world").ids
    log.info("ids of 'Hello world': %s. Starts with BOS: %s", ids, ids[0] == config.get("bos_token_id"))
    for text in HARD_STRINGS:
        back = tokenizer.decode(tokenizer.encode(text).ids)
        log.info("round trip %r: %s", text, "exact" if back == text else f"CHANGED to {back!r}")
    return tokenizer


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def refuses(make, word):
    try:
        make()
    except ValueError as error:
        return word in str(error)
    return False


def sharp_model(cfg, seed=0):
    """Random weights, with larger queries and keys. In a fresh model attention is nearly uniform,
    so a mistake in RoPE changes almost nothing, and a test would miss it."""
    torch.manual_seed(seed)
    model = TinyLM(cfg).eval()
    with torch.no_grad():
        for block in model.blocks:
            for layer, size in ((block.attn.q, 10), (block.attn.k, 10), (block.attn.out, 10), (block.ffn.down, 10)):
                layer.weight.mul_(size)
    return model


def check():
    parts = params_from_config(SMOLLM2_135M)
    require(parts["one block"] == 3_540_096 and parts["all blocks"] == 106_202_880, "SmolLM2-135M: blocks")
    require(parts["embedding"] == 28_311_552 and parts["total"] == 134_515_008, "SmolLM2-135M: total")
    require(count_params(tinylm_config(SMOLLM2_135M))["total"] == 134_515_008, "the same count from block_lab")
    require(kv_bytes_per_token(SMOLLM2_135M) == 23_040, "SmolLM2-135M: cache per token")
    exercise = dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=4,
                    intermediate_size=2816, vocab_size=32000, tie_word_embeddings=False)
    require(params_from_config(exercise)["total"] == 336_118_784, "exercise 1")
    order = to_neighbours(torch.arange(4.0)[:, None], heads=1).flatten().tolist()
    require(order == [0, 2, 1, 3], "row order for one head of size 4")
    order = to_neighbours(torch.arange(8.0)[:, None], heads=1).flatten().tolist()
    require(order == [0, 4, 1, 5, 2, 6, 3, 7], "row order for one head of size 8")

    for change, word in (({"rope_scaling": {"type": "linear", "factor": 2}}, "rope_scaling"),
                         ({"attention_bias": True}, "attention_bias"), ({"rms_norm_eps": 1e-6}, "rms_norm_eps"),
                         ({"hidden_act": "gelu"}, "hidden_act"), ({"rope_interleaved": True}, "rope_interleaved"),
                         ({"head_dim": 128}, "head_dim"), ({"sliding_window": 4096}, "sliding_window")):
        require(refuses(lambda c=change: tinylm_config(SMOLLM2_135M | c), word), f"refuses {word}")

    cfg = Config(vocab_size=300, n_layers=3, d_model=96, n_heads=6, n_kv_heads=2, ctx=64, norm="rms", ffn="swiglu",
                 pos="rope", rope_theta=100_000.0, fused_attention=True)
    ids = torch.randint(0, 300, (40,), generator=torch.Generator().manual_seed(1))
    for tie in (True, False):
        original = sharp_model(replace(cfg, tie=tie))
        with tempfile.TemporaryDirectory() as folder:
            export_release(original, folder)
            header, data_start = read_header(Path(folder) / "model.safetensors")
            total = sum(p.numel() for p in original.parameters())
            require((Path(folder) / "model.safetensors").stat().st_size == data_start + 4 * total,
                    f"file size is header plus 4 bytes per weight, tie {tie}")
            require(("lm_head.weight" in header) != tie, f"a head is stored only when untied, tie {tie}")
            loaded, config = open_release(folder)
            state = load_release(folder)
            ladder = parity_ladder(loaded, original, ids, 1e-6)
            require(ladder[-1][0] == "20 greedy tokens" and all(ok for *_, ok in ladder), f"round trip, tie {tie}")
            compare_with_transformers(folder, loaded, ids)

        if tie:
            half = {k: v.to(torch.bfloat16) for k, v in state.items()}
            a = parity_ladder(from_llama_state(half, loaded.cfg), original, ids, 1e-6)
            require(not a[0][2], "bf16 weights cannot pass at the fp32 limit against fp32 weights")
            swapped = dict(state)
            for name in swapped:
                if "q_proj" in name or "k_proj" in name:          # undo the reordering before it happens
                    heads = cfg.n_heads if "q_proj" in name else cfg.n_kv_heads
                    swapped[name] = to_halves(swapped[name], heads)
            wrong = parity_ladder(from_llama_state(swapped, loaded.cfg), original, ids, 1e-3)
            require(wrong[-1][0] == "block 0" and not wrong[-1][2], "planted: RoPE pairs not reordered, block 0")
            slow = replace(loaded.cfg, rope_theta=10_000.0)
            wrong = parity_ladder(from_llama_state(state, slow), original, ids, 1e-3)
            require(wrong[-1][0] == "block 0" and not wrong[-1][2], "planted: theta 10,000, block 0")
            require(refuses(lambda: from_llama_state(state, replace(loaded.cfg, tie=False)), "untied"),
                    "the loader refuses an untied config without a head")
            torch.manual_seed(5)
            careless = TinyLM(replace(loaded.cfg, tie=False)).eval()
            weights = {k: v for k, v in loaded.state_dict().items() if k != "head.weight"}
            left_out = careless.load_state_dict(weights, strict=False)
            require(left_out.missing_keys == ["head.weight"], "strict=False returns the missing name")
            wrong = parity_ladder(careless, original, ids, 1e-3)
            require(wrong[-1][0] == "logits" and not wrong[-1][2], "planted: head left random, logits")


def compare_with_transformers(folder, model, ids):
    try:
        from transformers import LlamaForCausalLM
    except ImportError:
        log.info("skipped: transformers is not installed")
        return
    theirs = LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    ladder = parity_ladder(model, theirs, ids, 1e-4)
    require(all(ok for *_, ok in ladder), "the ladder holds against transformers")


# ---------------------------------------------------------------- commands

def count(path):
    config = json.loads(Path(path).read_text())
    parts = params_from_config(config)
    for name, weights in parts.items():
        log.info("%-14s %15s", name, f"{weights:,}")
    log.info("in 16 bits: %.1f MB. Cache per token in 16 bits: %s bytes", 2 * parts["total"] / 1e6,
             f"{kv_bytes_per_token(config):,}")
    tinylm_config(config)
    log.info("TinyLM can follow this config")


def load(folder, compare):
    model, config = open_release(folder)
    log.info("loaded %s weights, every name and shape matched", f"{params_from_config(config)['total']:,}")
    tokenizer = check_tokenizer(folder, config)
    ids = torch.tensor([tokenizer.encode("Once upon a time there was a small boat that").ids])
    if compare:
        try:
            from transformers import LlamaForCausalLM
        except ImportError:
            raise SystemExit("--compare needs transformers: uv pip install transformers") from None
        show(parity_ladder(model, LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32).eval(), ids, 1e-3))
    log.info("read this yourself: %s", tokenizer.decode(ids[0].tolist() + greedy(model, ids)[0].tolist()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="what", required=True)
    commands.add_parser("check")
    commands.add_parser("count").add_argument("config")
    loader = commands.add_parser("load")
    loader.add_argument("folder")
    loader.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "count":
        count(args.config)
    else:
        load(args.folder, args.compare)
