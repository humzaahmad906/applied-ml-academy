"""Lab for lesson 7.42 (comparing VLMs). The sums were checked on the CPU. NO MODEL HAS BEEN RUN: the token
counts follow the published resizing rules, linked below.

uv pip install numpy
python code/vlm_compare_lab.py page                       # tokens for the page of 1,536 x 2,048 in eight settings
python code/vlm_compare_lab.py page --width 640 --height 480
python code/vlm_compare_lab.py positions                  # plain counting, M-RoPE and V2PE side by side
python code/vlm_compare_lab.py place                      # the six questions, answered from a few config lines
python code/vlm_compare_lab.py check                      # confirms every sum of the lesson

Nothing is downloaded. Rules and config lines were read on 25 December 2026.
"""
import argparse
import math

import numpy as np

PIXELS_PER_CHARACTER = 377      # lesson 7.41: a digit of 10 point type with its line spacing, on this page
CODE = "https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/"


# ---------- 1. How many tokens does a picture cost? Each function returns (columns, rows, image tokens) ----------
def smolvlm_tokens(width, height, longest=2048, tile=512, per_tile=64):
    """Lesson 7.23: longest side to 2,048, both sides up to whole tiles, plus an overview."""
    scale = longest / max(width, height)
    cols, rows = math.ceil(round(width * scale) / tile), math.ceil(round(height * scale) / tile)
    tiles = cols * rows
    return cols, rows, (tiles + (tiles > 1)) * per_tile


def internvl_tokens(width, height, tile=448, max_tiles=12, per_tile=256):
    """The grid of at most 12 tiles whose shape is closest to the picture, plus an overview.

    Rule: CODE + got_ocr2/image_processing_got_ocr2.py. A trap: preprocessor_config.json of InternVL3.5-8B-HF says
    crop_to_patches: false, but CODE + internvl/processing_internvl.py sets it to true.
    """
    grids = [(c, r) for c in range(1, max_tiles + 1) for r in range(1, max_tiles + 1) if c * r <= max_tiles]
    best, best_gap = (1, 1), math.inf
    for c, r in sorted(grids, key=lambda g: g[0] * g[1]):
        gap = abs(width / height - c / r)
        # with equal shapes, the larger grid wins only if the picture has more than half of its pixels
        if gap < best_gap or (gap == best_gap and width * height > 0.5 * tile * tile * c * r):
            best, best_gap = (c, r), gap
    tiles = best[0] * best[1]
    return *best, (tiles + (tiles > 1)) * per_tile


def native_tokens(width, height, cell, limit, rounding):
    """Keep the size, round the sides to whole tokens, and shrink only above `limit` tokens.

    rounding="nearest": Qwen3-VL and later, CODE + qwen2_vl/image_processing_qwen2_vl.py
    rounding="up":      Kimi K3, https://huggingface.co/moonshotai/Kimi-K3/blob/main/media_utils.py
    Leaves out the smallest size (Qwen) and the longest side (Kimi).
    """
    if rounding == "nearest":
        cols, rows = round(width / cell), round(height / cell)
        if cols * rows > limit:
            shrink = math.sqrt(width * height / (limit * cell * cell))
            cols, rows = math.floor(width / shrink / cell), math.floor(height / shrink / cell)
    else:
        patch = cell // 2
        scale = min(1.0, math.sqrt(4 * limit / ((width // patch) * (height // patch))))
        cols, rows = math.ceil(int(width * scale) / cell), math.ceil(int(height * scale) / cell)
    return cols, rows, cols * rows


def budget_tokens(width, height, cell=48, budget=280):
    """Gemma 4: scale the picture, up or down, to the largest size that fits the budget. Sides are rounded down.

    Rule: CODE + gemma4/image_processing_gemma4.py. Leaves out pictures so thin that a side rounds to 0.
    """
    scale = math.sqrt(budget * cell * cell / (width * height))
    cols, rows = math.floor(width * scale / cell), math.floor(height * scale / cell)
    return cols, rows, cols * rows


def longest_side_tokens(width, height, longest=1540, cell=28):
    """Mistral Large 4: shrink to the longest side if needed, then round both sides up to whole tokens.

    Rule: CODE + pixtral/image_processing_pixtral.py. The row markers are not counted.
    """
    ratio = max(width, height) / longest
    if ratio > 1:
        width, height = math.floor(width / ratio), math.floor(height / ratio)
    cols, rows = math.ceil(width / cell), math.ceil(height / cell)
    return cols, rows, cols * rows


def deepseek_with_markers(cols, rows):
    """One marker at the end of each row, one before and one after the picture."""
    return rows * (cols + 1) + 2


def deepseek_tokens(width, height, patch=14, join=3, limit=1024):
    """DeepSeek-V4.1: near the own size, but at most 1,024 tokens with the markers.

    Rule: solve_resize_ratio in https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/image_processor.py
    Leaves out the enlarging of very small pictures, and pictures so thin that a side has less than one token.
    """
    cell = patch * join
    cols, rows = math.ceil(math.ceil(width / patch) / join), math.ceil(math.ceil(height / patch) / join)
    if deepseek_with_markers(cols, rows) > limit:
        shape = height / width
        most_cols = math.sqrt((limit - 2) / shape + 0.25) - 0.5         # solves rows * (cols + 1) + 2 = limit
        scale = min(math.floor(most_cols) * cell / width, math.floor(most_cols * shape) * cell / height)
        cols = math.ceil(math.floor(width * scale / patch) / join)
        rows = math.ceil(math.floor(height * scale / patch) / join)
    return cols, rows, cols * rows


RULES = {
    "SmolVLM": smolvlm_tokens,
    "InternVL3.5-8B": internvl_tokens,
    "Qwen3-VL, 3.5, 3.8, Qwen4": lambda w, h: native_tokens(w, h, 32, 16384, "nearest"),
    "Kimi K3": lambda w, h: native_tokens(w, h, 28, 16384, "up"),
    "Mistral Large 4": longest_side_tokens,
    "DeepSeek-V4.1-Flash": deepseek_tokens,
    "Gemma 4, budget 280": budget_tokens,
    "Gemma 4, budget 1,120": lambda w, h: budget_tokens(w, h, budget=1120),
}


# ---------- 2. Where does each token sit? ----------
def mrope_positions(before, rows, cols, after):
    """(3, tokens): time, height and width for words, one picture, and more words."""
    words = np.tile(np.arange(before), (3, 1))
    r, c = np.divmod(np.arange(rows * cols), cols)
    picture = before + np.stack([np.zeros_like(r), r, c])
    start = max(before, picture.max() + 1)                             # the largest number so far, plus one
    return np.concatenate([words, picture, start + np.tile(np.arange(after), (3, 1))], axis=1)


def v2pe_positions(before, tokens, after, step):
    """One number per token. A word adds 1 to the number before it, a picture token adds `step`."""
    return np.cumsum([1.0] * before + [step] * tokens + [1.0] * after) - 1


# ---------- 3. DeepStack: add more picture features, keep the row as long as it is ----------
def add_features(hidden, extra, is_image):
    """hidden: (tokens, numbers). extra: one vector for each image token. Text tokens stay as they are."""
    out = hidden.copy()
    out[is_image] += extra
    return out


# ---------- 4. Six questions to a config ----------
# Only the lines that we need, copied from the config.json of each model. In the real file "tiles_up_to" does not
# exist: it is max_patches in preprocessor_config.json.
HUB = "https://huggingface.co/{}/blob/main/config.json"
CONFIGS = {
    "OpenGVLab/InternVL3_5-8B-HF": {
        "image_token_id": 151671, "downsample_ratio": 0.5, "tiles_up_to": 12,
        "text_config": {"num_hidden_layers": 36, "hidden_size": 4096},
        "vision_config": {"num_hidden_layers": 24, "hidden_size": 1024, "patch_size": [14, 14], "image_size": [448, 448]},
    },
    "Qwen/Qwen3-VL-2B-Instruct": {
        "image_token_id": 151655,
        "text_config": {"num_hidden_layers": 28, "hidden_size": 2048,
                        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20]}},
        "vision_config": {"depth": 24, "hidden_size": 1024, "patch_size": 16, "spatial_merge_size": 2,
                          "deepstack_visual_indexes": [5, 11, 17]},
    },
    "deepseek-ai/DeepSeek-V4.1-Flash": {
        "image_token_id": 129264,
        "text_config": {"num_hidden_layers": 40, "hidden_size": 5120, "rope_scaling": {"rope_type": "yarn"}},
        "vision_config": {"num_hidden_layers": 32, "hidden_size": 1024, "patch_size": 14, "downsample_ratio": 3,
                          "max_image_tokens": 1024},
    },
    "google/gemma-4-12B-it": {
        "image_token_id": 258880,
        "text_config": {"num_hidden_layers": 48, "hidden_size": 3840,
                        "rope_parameters": {"full_attention": {"rope_type": "proportional"},
                                            "sliding_attention": {"rope_type": "default"}}},
        "vision_config": {"model_patch_size": 48, "patch_size": 16, "pooling_kernel_size": 3, "num_soft_tokens": 280,
                          "mm_embed_dim": 3840},
    },
    # The one that section 8 of the lesson places by hand.
    "Qwen/Qwen3.8-27B": {
        "image_token_id": 248056,
        "text_config": {"num_hidden_layers": 64, "hidden_size": 5120,
                        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10]}},
        "vision_config": {"depth": 27, "hidden_size": 1152, "patch_size": 16, "spatial_merge_size": 2,
                          "deepstack_visual_indexes": []},
    },
}


def place(config):
    """Answers the six questions of the lesson. A missing key gives "not stated", never a guess."""
    vision, text = config.get("vision_config", {}), config.get("text_config", {})
    layers = vision.get("num_hidden_layers", vision.get("depth"))
    if layers:
        encoder = f"{layers} layers, {vision.get('hidden_size', 'not stated')} numbers per patch"
    elif "model_patch_size" in vision:
        encoder = "none: patches of raw pixels, and no layers listed"
    else:
        encoder = "not stated"

    patch = vision.get("patch_size")
    patch = patch[0] if isinstance(patch, list) else patch
    ratio = vision.get("downsample_ratio", config.get("downsample_ratio"))
    if ratio and ratio < 1:                                             # 0.5 means that 2 x 2 patches are joined
        ratio = round(1 / ratio)
    join = vision.get("spatial_merge_size", vision.get("pooling_kernel_size", ratio))
    cut = f"{patch * join} x {patch * join} pixels per token" if patch and join else "not stated"
    if "tiles_up_to" in config:
        cut += f", tiles of {vision['image_size'][0]}, up to {config['tiles_up_to']}"
    elif "num_soft_tokens" in vision:
        cut += f", budget of {vision['num_soft_tokens']}"
    elif "max_image_tokens" in vision:
        cut += f", at most {vision['max_image_tokens']}"

    rope = text.get("rope_parameters", text.get("rope_scaling")) or {}
    positions = "not stated"
    if "mrope_section" in rope:
        order = "interleaved" if rope.get("mrope_interleaved") else "in blocks"
        positions = f"M-RoPE {rope['mrope_section']}, {order}"
    elif rope:
        positions = "RoPE, no M-RoPE key"

    enters = "in the row" if "image_token_id" in config else "not stated"
    if vision.get("deepstack_visual_indexes"):
        enters += f", and added in the first {len(vision['deepstack_visual_indexes'])} layers"

    return {"1 encoder": encoder, "2 cut": cut, "3 connector": f"joins {join} x {join} patches" if join else "not stated",
            "4 positions": positions, "5 enters": enters, "6 trained together": "not stated here, read the model card"}


# ---------- The parts ----------
def part_page(width, height):
    print(f"{width} x {height} pixels. Pixels and characters are those of the picture you started with.")
    for name, rule in RULES.items():
        cols, rows, tokens = rule(width, height)
        pixels = width * height / tokens
        print(f"{name:27} {cols:3} x {rows:3}  {tokens:6,} tokens  {pixels:8,.0f} pixels per token"
              f"  {pixels / PIXELS_PER_CHARACTER:5.1f} characters")
    cols, rows, _ = deepseek_tokens(width, height)
    print("DeepSeek with its markers:", deepseek_with_markers(cols, rows))


def part_positions():
    print("three words, a picture of 2 rows and 3 columns, one word")
    print("counting   ", np.arange(10))
    for name, line in zip(("time", "height", "width"), mrope_positions(3, 2, 3, 1)):
        print(f"M-RoPE {name:7}", line)
    print("V2PE, 1/4  ", v2pe_positions(3, 6, 1, 1 / 4))


def part_place():
    for name, config in CONFIGS.items():
        print(name, HUB.format(name))
        for question, answer in place(config).items():
            print(f"   {question:20}", answer)


def part_check():
    page, photo, large = (1536, 2048), (640, 480), (1600, 1200)
    expected = {"SmolVLM": (3, 4, 832), "InternVL3.5-8B": (3, 4, 3328), "Qwen3-VL, 3.5, 3.8, Qwen4": (48, 64, 3072),
                "Kimi K3": (55, 74, 4070), "Mistral Large 4": (42, 55, 2310), "DeepSeek-V4.1-Flash": (27, 36, 972),
                "Gemma 4, budget 280": (14, 19, 266), "Gemma 4, budget 1,120": (28, 38, 1064)}
    for name, answer in expected.items():
        assert RULES[name](*page) == answer, name
    assert deepseek_with_markers(27, 36) == 1010
    qwen, gemma = RULES["Qwen3-VL, 3.5, 3.8, Qwen4"], RULES["Gemma 4, budget 280"]
    assert qwen(*photo) == (20, 15, 300) and gemma(*photo) == (19, 14, 266) and internvl_tokens(*photo) == (4, 3, 3328)
    assert qwen(*large) == (50, 38, 1900) and gemma(*large) == (19, 14, 266)                    # exercise 1

    for tokens, pixels, characters in ((3072, 1024, 2.7), (972, 3236, 8.6), (266, 11826, 31.4), (1064, 2957, 7.8)):
        assert round(1536 * 2048 / tokens) == pixels
        assert round(1536 * 2048 / tokens / PIXELS_PER_CHARACTER, 1) == characters

    grid = mrope_positions(3, 2, 3, 1)
    assert grid.tolist() == [[0, 1, 2, 3, 3, 3, 3, 3, 3, 6], [0, 1, 2, 3, 3, 3, 4, 4, 4, 6], [0, 1, 2, 3, 4, 5, 3, 4, 5, 6]]
    assert grid.max() + 1 - grid.shape[1] == -3                         # next position 7, but 10 tokens
    assert v2pe_positions(3, 6, 1, 0.25).tolist() == [0, 1, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 4.5]
    assert v2pe_positions(3, 6, 1, 1).tolist() == list(range(10))       # a step of 1 is plain counting
    tall = mrope_positions(2, 3, 2, 1)                                  # exercise 2
    assert tall[:, -1].tolist() == [5, 5, 5] and 5 - 8 == -3

    hidden, is_image = np.array([[0.5], [0.9]]), np.array([True, False])
    out = add_features(hidden, np.array([[0.2]]), is_image)
    assert np.allclose(out, [[0.7], [0.9]]) and out.shape == hidden.shape

    assert 48 * 48 * 3 == 6912 and 6912 * 3840 == 26_542_080 and 3840 * 3840 == 14_745_600 and 42 * 42 * 3 == 5292
    empty = place({})
    assert all(answer.startswith("not stated") for answer in empty.values())
    assert "added" not in place(CONFIGS["Qwen/Qwen3.8-27B"])["5 enters"]  # the key is there, the list is empty
    print("all sums of the lesson agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["page", "positions", "place", "check"])
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--height", type=int, default=2048)
    args = parser.parse_args()
    if args.part == "page":
        part_page(args.width, args.height)
    else:
        {"positions": part_positions, "place": part_place, "check": part_check}[args.part]()
