"""Inside a VLM. NOT RUN YET: this script compiles, but nobody has run its experiments.

uv pip install torch torchvision transformers pillow numpy
python code/vlm_parts_lab.py plan      # tiles and tokens for some page sizes, no model needed
python code/vlm_parts_lab.py shapes    # downloads SmolVLM-256M (about 0.5 GB) and prints the shape at every step
python code/vlm_parts_lab.py reading   # one invented page at 4 sizes: tokens, time and reading accuracy
"""
import argparse
import math
import random
import time

import numpy as np

from bm25_lab import bootstrap_diff

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
TILE, PATCH, SHUFFLE = 512, 16, 4          # from the model's config.json and preprocessor_config.json
SETTINGS = [512, 1024, 1536, 2048]         # the longest side, in pixels, that the processor resizes to


# ---------- 1. From a page size to a number of tokens ----------
def image_plan(width, height, longest=2048, tile=TILE):
    """The size after both resizes, and the rows and columns of tiles. Follows Idefics3ImageProcessor."""
    ratio = width / height
    if width >= height:                                     # first resize: longest side to `longest`
        w, h = longest, int(longest / ratio)
        h += h % 2
        ratio = w / h
        w = math.ceil(w / tile) * tile                      # second resize: both sides to whole tiles
        h = math.ceil(int(w / ratio) / tile) * tile
    else:
        w, h = int(longest * ratio), longest
        w += w % 2
        ratio = w / h
        h = math.ceil(h / tile) * tile
        w = math.ceil(int(h * ratio) / tile) * tile
    rows, cols = h // tile, w // tile
    if rows == cols == 1:
        rows = cols = 0                                     # one tile: only the overview is used
    return w, h, rows, cols


def image_tokens(width, height, longest=2048, tile=TILE, patch=PATCH, shuffle=SHUFFLE):
    rows, cols = image_plan(width, height, longest, tile)[2:]
    per_tile = (tile // patch) ** 2 // shuffle ** 2
    return (rows * cols + 1) * per_tile


# ---------- 2. The two steps between pixels and the language model, by hand ----------
def cut_patches(tile, patch=PATCH):
    """(512, 512, 3) to (1024, 768): each row is one 16 x 16 patch, written out as a list of numbers."""
    h, w, c = tile.shape
    x = tile.reshape(h // patch, patch, w // patch, patch, c)
    return x.transpose(0, 2, 1, 3, 4).reshape(-1, patch * patch * c)


def pixel_shuffle(x, r=SHUFFLE):
    """(tiles, 1024, 768) to (tiles, 64, 12288): glue each r x r block of neighbours into one long vector."""
    n, seq, d = x.shape
    side = int(seq ** 0.5)
    x = x.reshape(n, side // r, r, side // r, r, d)
    x = x.transpose(2, 3) if hasattr(x, "permute") else x.swapaxes(2, 3)
    return x.reshape(n, (side // r) ** 2, r * r * d)


def part_plan():
    print("width height | setting | resized to | tiles | image tokens")
    for width, height in [(1536, 2048), (1240, 1754), (200, 200), (864, 1296)]:
        for longest in SETTINGS:
            w, h, rows, cols = image_plan(width, height, longest)
            print(f"{width:5} {height:6} | {longest:7} | {w} x {h} | {rows} x {cols} + overview | "
                  f"{image_tokens(width, height, longest)}")


# ---------- 3. The real model ----------
def load_model(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
    return processor, model


def make_inputs(processor, image, question, longest):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    return processor(text=[prompt], images=[[image]], size={"longest_edge": longest}, return_tensors="pt")


def part_shapes(name):
    import torch
    processor, model = load_model(name)
    page = draw_page(random.Random(0))[0]
    inputs = make_inputs(processor, page, "What is the total?", 2048).to(model.device)
    print("pixel_values", tuple(inputs["pixel_values"].shape))
    print("input_ids", tuple(inputs["input_ids"].shape))

    core, caught = model.model, {}

    def watch(label, module):
        def hook(_, args, out):
            out = getattr(out, "last_hidden_state", out)
            out = out[0] if isinstance(out, tuple) else out
            caught[label] = out.detach()
            print(f"{label:32} {tuple(out.shape)}")
        module.register_forward_hook(hook)

    watch("patch embedding", core.vision_model.embeddings.patch_embedding)
    watch("patches plus position", core.vision_model.embeddings)
    watch("vision encoder", core.vision_model.post_layernorm)
    watch("projector (linear layer)", core.connector.modality_projection.proj)
    watch("projector (whole)", core.connector)
    watch("text model", core.text_model)
    watch("logits", model.lm_head)
    with torch.no_grad():
        model(**inputs)

    # Check our own pixel shuffle, and our token count, against the model.
    ours = core.connector.modality_projection(pixel_shuffle(caught["vision encoder"]))
    print("largest gap, our projector and theirs:", (ours - caught["projector (whole)"]).abs().max().item())
    found = int((inputs["input_ids"] == model.config.image_token_id).sum())
    print(f"image tokens: counted {found}, our formula {image_tokens(*page.size)}")
    for part, module in [("vision encoder", core.vision_model), ("projector", core.connector),
                         ("text model", core.text_model)]:
        print(f"{part:16} {sum(p.numel() for p in module.parameters()):,} parameters")


# ---------- 4. The experiment: the same page at 4 sizes ----------
def draw_page(rng, width=1536, height=2048):
    """An invented delivery note. Returns the page and, for each letter size, a code printed on it."""
    from PIL import Image, ImageDraw, ImageFont
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)
    draw.text((100, 80), "DELIVERY NOTE (invented)", fill="black", font=ImageFont.load_default(size=60))
    names = ["Order", "Batch", "Shelf", "Route", "Crate", "Label"]
    rng.shuffle(names)
    questions, y = [], 260
    sizes = [24, 24, 40, 40, 72, 72]
    rng.shuffle(sizes)                                  # else small print would always sit at the top
    for size in sizes:
        name, code = names.pop(), "".join(rng.choice("0123456789") for _ in range(6))
        draw.text((rng.randint(100, 600), y), f"{name} number: {code}", fill="black",
                  font=ImageFont.load_default(size=size))
        questions.append((size, name, code))
        y += rng.randint(220, 290)
    return page, questions


def shrink(page, longest):
    scale = longest / max(page.size)
    return page.resize((round(page.width * scale), round(page.height * scale)))


def ask(processor, model, image, question, longest):
    import torch
    inputs = make_inputs(processor, image, question, longest).to(model.device, dtype=model.dtype)
    start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    seconds = time.perf_counter() - start               # generate returns token ids, so the work is finished
    answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:].cpu(), skip_special_tokens=True)[0]
    tokens = int((inputs["input_ids"] == model.config.image_token_id).sum())
    return answer, tokens, seconds


def part_reading(name, pages):
    processor, model = load_model(name)
    # name of the condition -> (how the file is prepared, the processor setting)
    conditions = {f"setting {s}": (lambda p: p, s) for s in SETTINGS}
    conditions["small file, setting 2048"] = (lambda p: shrink(p, 512), 2048)      # many tokens, little detail
    scores = {}
    for label, (prepare, longest) in conditions.items():
        rng = random.Random(1)                          # the same pages for every condition
        right, by_size, used, times = [], {}, set(), []
        ask(processor, model, prepare(draw_page(random.Random(0))[0]), "What is this?", longest)     # warm-up
        for _ in range(pages):
            page, questions = draw_page(rng)
            image, hits = prepare(page), []
            for size, what, code in questions:
                question = f"What is the {what} number? Answer with the 6 digits only."
                answer, tokens, seconds = ask(processor, model, image, question, longest)
                digits = "".join(ch for ch in answer if ch.isdigit())
                hits.append(digits == code)
                by_size.setdefault(size, []).append(digits == code)
                used.add(tokens)
                times.append(seconds)
            right.append(np.mean(hits))
        scores[label] = np.array(right)                 # one score per page, so the bootstrap resamples pages
        detail = ", ".join(f"{s} px: {np.mean(v):.3f}" for s, v in sorted(by_size.items()))
        print(f"{label:26} tokens {sorted(used)}, median {np.median(times):.2f} s, "
              f"all six digits right {np.mean(right):.3f} ({detail})", flush=True)

    print("\nDifference from setting 2048, with a 95% range over pages")
    for label, score in scores.items():
        if label != "setting 2048":
            print(f"{label:26} %+.3f (%+.3f to %+.3f)" % bootstrap_diff(scores["setting 2048"], score))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["plan", "shapes", "reading"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--pages", type=int, default=40)
    args = parser.parse_args()
    if args.part == "plan":
        part_plan()
    elif args.part == "shapes":
        part_shapes(args.model)
    else:
        part_reading(args.model, args.pages)
