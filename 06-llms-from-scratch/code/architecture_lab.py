"""Lesson NEW-1: read the config of a released model as answers to seven questions. No model is loaded or run.
On 25 December 2026 `check` was run on a laptop, and `card` on the config files of the six models below.
The bundled values were copied from those files on the same day; `source` is the link.

python code/architecture_lab.py check
python code/architecture_lab.py card gpt-oss-20b                  # a bundled model, or the path of a config.json
python code/architecture_lab.py compare gpt2 llama-3.1-8b gpt-oss-20b
"""
import argparse
import json
import logging
from itertools import groupby
from pathlib import Path

log = logging.getLogger(__name__)

QUESTIONS = {1: "Norm", 2: "Positions", 3: "Attention", 4: "Reach", 5: "Feed-forward", 6: "Residual path", 7: "Extras"}

WINDOW, FULL = "sliding_attention", "full_attention"
PRE = ("input_layernorm", "post_attention_layernorm")
QK = ("q_norm", "k_norm")
HF = "https://huggingface.co/{}/blob/main/config.json"

# `names`: the norm weights of one block, as they are called in the file of the weights.
MODELS = {
    "gpt2": {"source": HF.format("openai-community/gpt2"), "names": ("ln_1", "ln_2"), "config": {
        "model_type": "gpt2", "n_embd": 768, "n_layer": 12, "n_head": 12, "n_positions": 1024, "vocab_size": 50257,
        "activation_function": "gelu_new", "layer_norm_epsilon": 1e-5}},
    # The page of Meta needs a login, so this one was read in a copy.
    "llama-3.1-8b": {"source": HF.format("unsloth/Llama-3.1-8B"), "names": PRE, "config": {
        "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 14336, "hidden_act": "silu",
        "vocab_size": 128256, "tie_word_embeddings": False, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}},
    "qwen3-8b": {"source": HF.format("Qwen/Qwen3-8B"), "names": PRE + QK, "config": {
        "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288, "hidden_act": "silu",
        "vocab_size": 151936, "tie_word_embeddings": False, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6,
        "rope_theta": 1000000}},
    "olmo-3-32b": {"source": HF.format("allenai/Olmo-3-1125-32B"),
                   "names": ("post_attention_layernorm", "post_feedforward_layernorm") + QK, "config": {
        "model_type": "olmo3", "hidden_size": 5120, "num_hidden_layers": 64, "num_attention_heads": 40,
        "num_key_value_heads": 8, "intermediate_size": 27648, "hidden_act": "silu", "vocab_size": 100278,
        "tie_word_embeddings": False, "max_position_embeddings": 65536, "rms_norm_eps": 1e-6, "rope_theta": 500000,
        "rope_scaling": {"rope_type": "yarn", "factor": 8.0}, "sliding_window": 4096,
        "layer_types": ([WINDOW] * 3 + [FULL]) * 16}},
    "gemma-4-31b": {"source": HF.format("google/gemma-4-31B-it"),
                    "names": PRE + ("pre_feedforward_layernorm", "post_feedforward_layernorm") + QK, "config": {
        "model_type": "gemma4_text", "hidden_size": 5376, "num_hidden_layers": 60, "num_attention_heads": 32,
        "num_key_value_heads": 16, "head_dim": 256, "num_global_key_value_heads": 4, "global_head_dim": 512,
        "attention_k_eq_v": True, "intermediate_size": 21504, "hidden_activation": "gelu_pytorch_tanh",
        "vocab_size": 262144, "tie_word_embeddings": True, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
        "rope_parameters": {WINDOW: {"rope_theta": 10000.0, "rope_type": "default"},
                            FULL: {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25,
                                   "rope_type": "proportional"}},
        "sliding_window": 1024, "layer_types": ([WINDOW] * 5 + [FULL]) * 10, "final_logit_softcapping": 30.0}},
    "gpt-oss-20b": {"source": HF.format("openai/gpt-oss-20b"), "names": PRE, "config": {
        "model_type": "gpt_oss", "hidden_size": 2880, "num_hidden_layers": 24, "num_attention_heads": 64,
        "num_key_value_heads": 8, "head_dim": 64, "attention_bias": True, "intermediate_size": 2880,
        "hidden_act": "silu", "swiglu_limit": 7.0, "num_local_experts": 32, "num_experts_per_tok": 4,
        "vocab_size": 201088, "tie_word_embeddings": False, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
        "rope_theta": 150000, "rope_scaling": {"rope_type": "yarn", "factor": 32.0}, "sliding_window": 128,
        "layer_types": [WINDOW, FULL] * 12}},
}

# Which question does a config key belong to? 0 is the size of the model.
KEYS = {key: question for question, keys in {
    0: "model_type hidden_size n_embd num_hidden_layers n_layer vocab_size tie_word_embeddings max_position_embeddings "
       "n_positions n_ctx",
    1: "rms_norm_eps layer_norm_epsilon use_qk_norm qk_norm_type latent_moe_use_norm",
    2: "rope_theta rope_scaling rope_parameters partial_rotary_factor no_rope_layers no_rope_layer_interval "
       "mla_use_nope initial_context_length",
    3: "num_attention_heads n_head num_key_value_heads num_global_key_value_heads head_dim global_head_dim "
       "kv_lora_rank q_lora_rank qk_head_dim qk_rope_head_dim qk_nope_head_dim v_head_dim attention_bias attention_k_eq_v "
       "attn_output_gate mla_use_output_gate",
    4: "layer_types layers_block_type sliding_window use_sliding_window max_window_layers "
       "use_bidirectional_attention index_topk index_n_heads index_head_dim indexer_types indexer_budget "
       "indexer_compress_ratio sparse_attention_config dsa_config linear_attn_config compress_ratios "
       "kv_source_layers kv_source_layer_ids num_kv_shared_layers",
    5: "intermediate_size hidden_act hidden_activation activation_function mlp_hidden_act mlp_bias swiglu_limit "
       "moe_intermediate_size num_local_experts n_routed_experts num_experts n_shared_experts num_shared_experts "
       "num_experts_per_tok num_experts_per_token experts_per_token top_k_experts expert_intermediate_size "
       "enable_moe_block use_double_wide_mlp moe_latent_size routed_expert_hidden_size "
       "moe_shared_expert_intermediate_size shared_expert_intermediate_size mlp_layer_types",
    6: "hc_mult hc_count mhc attn_res_block_size loop_prelude_layers loop_layers loop_cycles loop_coda_layers",
    7: "num_nextn_predict_layers mtp_num_hidden_layers engram_layer_ids engram_num_embeddings engram_max_ngram_size "
       "ngram_size ngram_vocab_size_base hidden_size_per_layer_input vocab_size_per_layer_input "
       "final_logit_softcapping canvas_length",
}.items() for key in keys.split()}

# These say nothing about how the finished model is built: token ids, file formats, settings used only in training.
IGNORED = set(
    "architectures _name_or_path transformers_version dtype torch_dtype quantization_config use_cache "
    "bos_token_id eos_token_id pad_token_id initializer_range attention_dropout attn_pdrop embd_pdrop resid_pdrop "
    "router_aux_loss_coef output_router_logits pretraining_tp unsloth_fixed task_specific_params summary_activation "
    "summary_first_dropout summary_proj_to_labels summary_type summary_use_proj".split())

GPT_OSS = "gpt_oss"
QK_NUMBERS = {                                                    # weights of QK-norm per layer
    "llama": lambda heads, kv, size: 0, GPT_OSS: lambda heads, kv, size: 0,
    "qwen3": lambda heads, kv, size: 2 * size,                    # one norm that every head uses
    "olmo3": lambda heads, kv, size: (heads + kv) * size}         # one norm over all heads together


def pick(config, *keys):
    """The first of these keys that has a value."""
    return next((config[key] for key in keys if config.get(key) is not None), None)


def head_size(config):
    return pick(config, "head_dim") or pick(config, "hidden_size", "n_embd") // pick(
        config, "num_attention_heads", "n_head")


def kv_heads(config):
    return pick(config, "num_key_value_heads", "num_attention_heads", "n_head")


def unknown_keys(config):
    """Keys that no rule knows. They are shown, never skipped in silence."""
    return sorted(set(config) - set(KEYS) - IGNORED)


# ---------------------------------------------------------------- where the norm stands

def norm_place(names):
    """The place of the norms, from the names of the weights in one block. The config does not say it."""
    found = frozenset(names) - set(QK)
    places = {frozenset(PRE): "pre", frozenset(("ln_1", "ln_2")): "pre",
              frozenset(PRE + ("pre_feedforward_layernorm", "post_feedforward_layernorm")): "sandwich",
              frozenset(("post_attention_layernorm", "post_feedforward_layernorm")): "output"}
    if found not in places:
        raise ValueError(f"no rule for the norm names {sorted(found)}: read the forward function")
    return places[found]


# ---------------------------------------------------------------- the seven answers

def short(value):
    if isinstance(value, (list, dict)):
        return f"({len(value)} entries)"
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)


def rope_text(rope):
    text = f"RoPE, base {rope['rope_theta']:,.0f}"
    share = rope.get("partial_rotary_factor", 1)
    return text if share == 1 else f"{text} on {share} of each head"


def read_parts(name_or_config):
    """{question: short answer}. A key that a rule does not use is added at the end of its answer."""
    model = MODELS[name_or_config] if isinstance(name_or_config, str) else {"config": name_or_config, "names": None}
    config, names = model["config"], model["names"]
    used = {"rms_norm_eps", "layer_norm_epsilon"}

    def take(*keys):
        used.update(keys)
        return pick(config, *keys)

    if "rms_norm_eps" in config:
        norm = "RMSNorm"
    elif config.get("model_type") == "gpt2":
        norm = "LayerNorm"
    else:                                                         # some models with RMSNorm say layer_norm_epsilon
        norm = "kind of norm not stated, read the code"
    norm += ", place not in the config: read the names of the weights" if names is None else f", {norm_place(names)}"
    if set(QK) <= set(names or ()):
        norm += ", QK-norm"

    ropes, theta, scaling = take("rope_parameters") or {}, take("rope_theta"), take("rope_scaling")
    if theta is not None:
        positions = rope_text({"rope_theta": theta})
    elif "rope_theta" in ropes:
        positions = rope_text(ropes)
    elif ropes and all(isinstance(r, dict) and "rope_theta" in r for r in ropes.values()):
        positions = "; ".join(f"{kind}: {rope_text(r)}" for kind, r in ropes.items())
    elif config.get("model_type") == "gpt2":
        positions = f"learned, {config['n_positions']:,}"
    else:
        positions = "not stated"
    if scaling:
        positions += f", stretched {scaling.get('factor', 0):g} times ({scaling.get('rope_type', scaling.get('type'))})"

    heads, kv = take("num_attention_heads", "n_head"), take("num_key_value_heads")
    size = take("head_dim")
    if heads is None:
        attention = "not stated"
    else:
        width = pick(config, "hidden_size", "n_embd")
        note = "" if size else " (width / heads)"
        attention = f"{heads} query heads, {kv or heads} KV heads of {size or width // heads}{note}"
        if config.get("kv_lora_rank"):                            # MLA: the width does not give the size of a key
            parts_of_key = [take("qk_rope_head_dim"), take("qk_nope_head_dim")]
            key = take("qk_head_dim") or (sum(parts_of_key) if all(parts_of_key) else "a size that is not stated")
            attention = f"{heads} query heads, MLA with a latent of {take('kv_lora_rank')}, keys of {key}"
        if take("num_global_key_value_heads"):
            attention += (f"; in full layers {config['num_global_key_value_heads']} KV heads of "
                          f"{take('global_head_dim')}")

    window = take("sliding_window")
    if take("use_sliding_window") is False:
        window = None
        used.add("max_window_layers")
    kinds = take("layer_types")
    if kinds:                                                     # the words of the config: labels, not promises
        reach = ", ".join(f"{kinds.count(kind)} {kind}" for kind in dict.fromkeys(kinds))
        runs = [f"{len(list(group))} {kind}" for kind, group in groupby(kinds)]
        if len(runs) > 2:
            reach += f" (starts with {runs[0]}, {runs[1]})"
        reach += f", window {window:,}" if window else ""
    elif window:
        reach = f"window {window:,}, layers not stated"
    else:
        others = [k for k, q in KEYS.items() if q == 4 and k not in used and config.get(k)]
        reach = "not only plain attention" if others else "all full"

    act = take("hidden_act", "hidden_activation", "activation_function", "mlp_hidden_act")
    experts = take("num_local_experts", "n_routed_experts", "num_experts")
    chosen = take("num_experts_per_tok", "num_experts_per_token", "experts_per_token", "top_k_experts")
    inner = take("moe_intermediate_size", "intermediate_size") if experts else take("intermediate_size")
    if inner is None and config.get("model_type") == "gpt2":
        inner = 4 * config["n_embd"]                              # GPT-2 leaves this out: it is always 4 times
    feed = f"{act}, {inner:,} wide" if inner else "not stated"
    if experts:
        feed = f"{experts} experts, {chosen} work, {feed}"
        if pick(config, "moe_intermediate_size"):
            used.discard("intermediate_size")                     # then this is the width of the dense layers

    parts = {1: norm, 2: positions, 3: attention, 4: reach, 5: feed, 6: "", 7: ""}
    for question, text in parts.items():
        rest = [f"{key}={short(config[key])}" for key, q in KEYS.items()
                if q == question and key not in used and config.get(key)]
        parts[question] = "; also ".join(filter(None, [text, ", ".join(rest)]))
    doubt = " as far as the known keys tell" if unknown_keys(config) else ""
    parts[4] += doubt if parts[4] == "all full" else ""
    parts[6] = parts[6] or "one stream" + doubt
    parts[7] = parts[7] or "none" + doubt
    return parts


# ---------------------------------------------------------------- counting

def count_weights(config, names):
    """All weights of a model, for five layouts whose files were checked. Anything else is refused."""
    kind, unknown = config.get("model_type"), unknown_keys(config)
    if unknown:
        raise ValueError(f"no rule for the keys {unknown}")
    if kind != "gpt2" and kind not in QK_NUMBERS:
        raise ValueError(f"no rule for the model type {kind!r}")
    if norm_place(names) != ("output" if kind == "olmo3" else "pre") or (
            set(QK) <= set(names)) != (kind in ("qwen3", "olmo3")):
        raise ValueError(f"no rule for {kind} with the norm names {sorted(names)}")

    if kind == "gpt2":                                            # biases everywhere, output table shared
        d = config["n_embd"]
        attention = (d * 3 * d + 3 * d) + (d * d + d)
        feed = (d * 4 * d + 4 * d) + (4 * d * d + d)
        block = attention + feed + 2 * 2 * d                      # a LayerNorm has a gain and a bias
        return (config["vocab_size"] + config["n_positions"]) * d + config["n_layer"] * block + 2 * d

    d, heads, kv, size = config["hidden_size"], config["num_attention_heads"], kv_heads(config), head_size(config)
    if bool(config.get("attention_bias")) != (kind == GPT_OSS) or config.get("mlp_bias"):
        raise ValueError(f"no rule for {kind} with these biases")
    attention = 2 * d * heads * size + 2 * d * kv * size + QK_NUMBERS[kind](heads, kv, size)
    feed = 3 * d * config["intermediate_size"]
    if kind == GPT_OSS:
        experts = config["num_local_experts"]
        attention += heads * size + 2 * kv * size + d             # biases of q, k and v, output
        attention += heads                                        # one number per head: look at nothing
        feed = experts * (feed + 2 * config["intermediate_size"] + d) + experts * d + experts
    tables = 1 if config["tie_word_embeddings"] else 2
    return config["num_hidden_layers"] * (attention + feed + 2 * d) + d + tables * config["vocab_size"] * d


NOT_A_PLAIN_CACHE = ("kv_lora_rank", "num_kv_shared_layers", "kv_source_layers", "kv_source_layer_ids",
                     "layers_block_type", "linear_attn_config")


def cache_bytes(config, tokens, bytes_per_number=2):
    """Bytes of keys and values for one text. A window layer never keeps more than its window."""
    special = unknown_keys(config) + [key for key in NOT_A_PLAIN_CACHE if config.get(key)]
    if special:
        raise ValueError(f"no rule for a cache with {special}")
    layers = pick(config, "num_hidden_layers", "n_layer")
    window = None if config.get("use_sliding_window") is False else config.get("sliding_window")
    if window and not config.get("layer_types"):
        raise ValueError("no rule for a window without layer_types")
    total = 0
    for kind in config.get("layer_types") or [FULL] * layers:
        kv, size, kept = kv_heads(config), head_size(config), tokens
        if kind == WINDOW:
            kept = min(tokens, window)
        elif kind == FULL:
            kv, size = pick(config, "num_global_key_value_heads") or kv, pick(config, "global_head_dim") or size
        else:
            raise ValueError(f"no rule for a cache of {kind!r} layers")
        total += 2 * kv * size * kept * bytes_per_number
    return total


# ---------------------------------------------------------------- commands

def open_config(name_or_file):
    """A bundled name stays a name. A file gives a dict; a model with images keeps its text part inside."""
    if name_or_file in MODELS:
        return name_or_file
    if not Path(name_or_file).is_file():
        raise SystemExit(f"{name_or_file} is not a file, and not one of {', '.join(MODELS)}")
    config = json.loads(Path(name_or_file).read_text())
    return config.get("text_config", config)


def attempt(make):
    try:
        return f"{make():,}"
    except ValueError as error:
        return str(error)


def card(name_or_file):
    found = open_config(name_or_file)
    model = MODELS[found] if isinstance(found, str) else {"config": found, "names": None, "source": name_or_file}
    config, names = model["config"], model["names"]
    log.info("%s\nsource: %s", name_or_file, model["source"])
    layers, blocks = pick(config, "num_hidden_layers", "n_layer"), config.get("layers_block_type")
    depth = f"{layers} layers" if layers else f"{len(blocks)} parts in layers_block_type" if blocks else "depth not stated"
    log.info("size: %s, width %s", depth, short(pick(config, "hidden_size", "n_embd")))
    for question, text in read_parts(found).items():
        log.info("%d %-14s %s", question, QUESTIONS[question], text)
    log.info("weights: %s", "not counted, the config alone does not give the norm names" if names is None
             else attempt(lambda: count_weights(config, names)))
    tokens = min(4096, pick(config, "max_position_embeddings", "n_positions") or 4096)
    log.info("cache in bytes at %s tokens, 16 bits: %s", f"{tokens:,}", attempt(lambda: cache_bytes(config, tokens)))
    log.info("keys that no rule knows: %s", ", ".join(unknown_keys(config)) or "none")


def compare(names):
    found = {name: read_parts(open_config(name)) for name in names}
    for question, title in QUESTIONS.items():
        log.info("%d %s", question, title)
        for name, parts in found.items():
            log.info("    %-14s %s", name, parts[question])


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


def check():
    weights = {"gpt2": 124_439_808, "llama-3.1-8b": 8_030_261_248, "qwen3-8b": 8_190_735_360,
               "olmo-3-32b": 32_233_522_176, "gpt-oss-20b": 20_914_757_184}
    for name, expected in weights.items():
        require(count_weights(MODELS[name]["config"], MODELS[name]["names"]) == expected, f"{name}: weights")
    small, names = MODELS["gpt-oss-20b"]["config"], MODELS["gpt-oss-20b"]["names"]
    large = small | {"num_hidden_layers": 36, "num_local_experts": 128, "layer_types": [WINDOW, FULL] * 18}
    require(count_weights(large, names) == 116_829_156_672, "gpt-oss-120b: weights (exercise 3)")

    require(cache_bytes(small, 131_072) == 3_224_371_200, "gpt-oss-20b: cache at 131,072 tokens")
    all_full = small | {"layer_types": [FULL] * 24}
    require(cache_bytes(all_full, 131_072) == 6_442_450_944, "the same with 24 full layers")
    require(cache_bytes(MODELS["qwen3-8b"]["config"], 4096) == 603_979_776, "qwen3-8b: cache at 4,096 (exercise 2)")
    require(cache_bytes(small, 4096) == 103_809_024, "gpt-oss-20b: cache at 4,096 (exercise 2)")

    places = {name: norm_place(model["names"]) for name, model in MODELS.items()}
    require(places == {"gpt2": "pre", "llama-3.1-8b": "pre", "qwen3-8b": "pre", "olmo-3-32b": "output",
                       "gemma-4-31b": "sandwich", "gpt-oss-20b": "pre"}, "the place of the norms")
    require(refuses(lambda: norm_place(("input_layernorm", "mystery_norm")), "mystery_norm"),
            "an unknown set of norm names is refused")
    require(all(not unknown_keys(model["config"]) for model in MODELS.values()), "every bundled key has a question")
    strange = small | {"spiral_layers": 3}
    require(unknown_keys(strange) == ["spiral_layers"], "an unknown key is reported")
    require(refuses(lambda: count_weights(strange, names), "spiral_layers"), "and is not counted")
    gemma = MODELS["gemma-4-31b"]
    require(refuses(lambda: count_weights(gemma["config"], gemma["names"]), "no rule for"),
            "a layout without a rule is refused")
    require(refuses(lambda: cache_bytes(small | {"layer_types": ["linear_attention"] * 24}, 10), "linear_attention"),
            "a cache of an unknown kind of layer is refused")
    parts = read_parts("gpt-oss-20b")
    require("swiglu_limit=7.0" in parts[5] and parts[7] == "none", "swiglu_limit belongs to question 5")
    norm = read_parts({"model_type": "nemotron_h", "layer_norm_epsilon": 1e-5})[1]
    require(norm.startswith("kind of norm not stated"), "layer_norm_epsilon does not prove a LayerNorm")
    mla = {"hidden_size": 6144, "num_attention_heads": 64, "kv_lora_rank": 512}
    require("keys of 256" in read_parts(mla | {"qk_rope_head_dim": 64, "qk_nope_head_dim": 192})[3],
            "the size of a key in MLA")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="what", required=True)
    commands.add_parser("check")
    commands.add_parser("card").add_argument("model", help="a bundled name, or the path of a config.json")
    commands.add_parser("compare").add_argument("models", nargs="+")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "card":
        card(args.model)
    else:
        compare(args.models)
