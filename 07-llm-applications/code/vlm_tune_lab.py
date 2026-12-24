"""Fine-tuning a small VLM on receipts, one part at a time. NOT RUN YET: nobody has run its experiment.

uv pip install torch torchvision transformers datasets peft pillow numpy
python code/vlm_tune_lab.py show       # one training example, token by token, and the parameter counts
python code/vlm_tune_lab.py run        # untuned, then four tuned versions. Use a GPU, for example on Colab

Uses the receipts, the prompt and the scoring from documents_lab.py.
"""
import argparse
import json
import math
import random
import re

import numpy as np
import torch

from bm25_lab import bootstrap_diff
from documents_lab import FIELDS, TASK, ask, field_scores, load_receipts, read_json, summary

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"       # Apache 2.0
END = "<end_of_utterance>"
LANGUAGE = r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
VISION = r".*vision_model\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"
VERSIONS = {"language, rank 8": (LANGUAGE, 8), "vision, rank 8": (VISION, 8),
            "vision, rank 22": (VISION, 22),        # about as many new numbers as "language, rank 8"
            "both, rank 8": (f"({LANGUAGE})|({VISION})", 8)}


# ---------- 1. The data ----------
def item_names(receipt):
    """The names of the things bought, letters only. Our only hint about which shop it was."""
    menu = receipt["truth"]["gt_parse"].get("menu", {})
    names = set()
    for item in menu if isinstance(menu, list) else [menu]:
        name = item.get("nm") if isinstance(item, dict) else None
        for text in name if isinstance(name, list) else [name]:
            letters = re.sub(r"[^a-z]", "", str(text or "").lower())
            if len(letters) >= 5:
                names.add(letters)
    return names


def drop_shared(receipts, against):
    """Remove every receipt that shares an item name with one in `against`. It may be from the same shop."""
    seen = set().union(*(item_names(r) for r in against))
    return [r for r in receipts if not item_names(r) & seen]


def encode(processor, receipt):
    """One example. The labels are -100 (ignored) everywhere except on the answer."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TASK}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)        # ends with "Assistant:"
    inputs = processor(text=[prompt], images=[[receipt["image"]]], return_tensors="pt")
    answer = " " + json.dumps({f: receipt["expected"][f] or None for f in FIELDS}) + END
    answer = processor.tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"]
    before = inputs["input_ids"]
    ids = torch.cat([before, answer], dim=1)
    labels = torch.cat([torch.full_like(before, -100), answer], dim=1)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
            "pixel_values": inputs["pixel_values"], "pixel_attention_mask": inputs["pixel_attention_mask"]}


# ---------- 2. The model ----------
def load_base(name):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float32).to(device)
    return AutoProcessor.from_pretrained(name), model


def add_lora(model, pattern, rank):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.05, target_modules=pattern))


def trainable(model):
    """How many numbers will be trained, split by the part of the model they sit in."""
    count = {"vision_model": 0, "connector": 0, "text_model": 0}
    for name, p in model.named_parameters():
        if p.requires_grad:
            part = next(k for k in count if k in name)
            count[part] += p.numel()
    return count


def lora_size(rank, layers, shapes):
    """rank x (inputs + outputs) for each matrix, by hand."""
    return layers * sum(rank * (a + b) for a, b in shapes)


# ---------- 3. Training ----------
def train(model, processor, receipts, args):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)                              # the same order for every version
    order = [i for _ in range(args.epochs) for i in rng.sample(range(len(receipts)), len(receipts))]
    updates = len(order) // args.accumulate
    warm = max(1, updates // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: min(1.0, (u + 1) / warm)
                                                 * 0.5 * (1 + math.cos(math.pi * u / max(updates, 1))))
    device = model.device
    half = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    if args.save_memory:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    running = []
    for step, i in enumerate(order[:updates * args.accumulate], 1):
        batch = {k: v.to(device) for k, v in encode(processor, receipts[i]).items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=half):
            loss = model(**batch).loss
        (loss / args.accumulate).backward()
        running.append(loss.item())
        if step % args.accumulate == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            if step // args.accumulate % 10 == 0:
                print(f"   update {step // args.accumulate}/{updates}, loss {np.mean(running):.3f}", flush=True)
                running = []
    model.eval()


# ---------- 4. Scoring ----------
def evaluate(name, processor, model, receipts, images=None):
    """`images` can hold other pictures than the right ones, to test whether the model looks at them."""
    images = images or [r["image"] for r in receipts]
    answers = [read_json(ask(processor, model, TASK, image)) for image in images]
    scores = [field_scores(a or {}, r["expected"]) for a, r in zip(answers, receipts)]
    s = summary(scores)
    print(f"{name:34} precision {s['precision']:.3f}, recall {s['recall']:.3f}, wrong {s['wrong']}, "
          f"missing {s['missing']}, invented {s['invented']}, no usable answer {sum(a is None for a in answers)}, "
          f"total right {np.mean([x['fields']['total'] == 'right' for x in scores]):.3f}", flush=True)
    return np.array([x["right"] / max(x["right"] + x["wrong"] + x["missing"], 1) for x in scores]), \
        np.array([x["invented"] for x in scores], dtype=float)


def data(args):
    test = load_receipts("test")                                # the same 100 receipts as in lesson 7.25
    val = drop_shared(load_receipts("validation"), test)
    pool = load_receipts("train")
    clean = drop_shared(pool, val + test)
    print(f"train {len(clean)} of {len(pool)} left after removing shared item names, "
          f"validation {len(val)}, test {len(test)}")
    random.Random(args.seed).shuffle(clean)
    return clean[:args.train], val, test


def run(args):
    train_set, val, test = data(args)
    print(f"training on {len(train_set)}")
    processor, model = load_base(args.model)
    model.eval()
    on_val = {"untuned": evaluate("untuned, validation", processor, model, val)[0].mean()}
    on_test = {"untuned": evaluate("untuned, test", processor, model, test)}
    for name, (pattern, rank) in VERSIONS.items():
        del model
        torch.manual_seed(args.seed)
        processor, model = load_base(args.model)
        model = add_lora(model, pattern, rank)
        print(f"\n{name}: trainable {trainable(model)}")
        train(model, processor, train_set, args)
        on_val[name] = evaluate(f"{name}, validation", processor, model, val)[0].mean()
        on_test[name] = evaluate(f"{name}, test", processor, model, test)
        evaluate(f"{name}, test, WRONG pictures", processor, model, test,
                 [r["image"] for r in test[1:] + test[:1]])
        if args.save:
            model.save_pretrained(f"{args.save}/{name.replace(', ', '-').replace(' ', '')}")

    print(f"\nbest on validation: {max(on_val, key=on_val.get)}")
    pairs = [("untuned", v) for v in VERSIONS] + [("vision, rank 22", "language, rank 8"),
                                                  ("language, rank 8", "both, rank 8")]
    print("Difference per test receipt, with a 95% range")
    for a, b in pairs:
        print(f"{b} minus {a}: share of printed fields right %+.3f (%+.3f to %+.3f)"
              % bootstrap_diff(on_test[a][0], on_test[b][0]))
        print("   invented fields per receipt %+.3f (%+.3f to %+.3f)" % bootstrap_diff(on_test[a][1], on_test[b][1]))


def show(args):
    processor, model = load_base(args.model)
    example = encode(processor, load_receipts("validation")[0])
    ids, labels = example["input_ids"][0].tolist(), example["labels"][0].tolist()
    image_id, last = model.config.image_token_id, None
    for i, (token, label) in enumerate(zip(ids, labels)):
        if token == image_id and last == image_id:              # print each run of <image> only once
            continue
        last = token
        print(f"{i:5} {processor.tokenizer.decode([token])!r:26} {'counts' if label != -100 else 'ignored'}")
    print(f"{len(ids)} tokens, {ids.count(image_id)} for the image, {sum(x != -100 for x in labels)} in the loss")

    text, vision = model.config.text_config, model.config.vision_config
    head = text.hidden_size // text.num_attention_heads * text.num_key_value_heads
    t, v = text.hidden_size, vision.hidden_size
    by_hand = {"text_model": lora_size(8, text.num_hidden_layers, [(t, t), (t, head), (t, head), (t, t)]),
               "vision_model": lora_size(8, vision.num_hidden_layers, [(v, v)] * 4)}
    print("rank 8, by hand:", by_hand)
    print("rank 8, by peft:", trainable(add_lora(model, VERSIONS["both, rank 8"][0], 8)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["show", "run"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--train", type=int, default=400, help="how many receipts to train on")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8, help="receipts per update")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-memory", action="store_true", help="slower, needs less memory")
    parser.add_argument("--save", default="", help="folder for the adapters")
    args = parser.parse_args()
    show(args) if args.part == "show" else run(args)
