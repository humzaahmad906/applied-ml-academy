"""Reading receipts in three ways, and scoring them. NOT RUN YET: nobody has run its experiment.

uv pip install torch torchvision transformers datasets pillow numpy pytesseract
Install the Tesseract program too: https://tesseract-ocr.github.io/tessdoc/Installation.html

python code/documents_lab.py toy                         # the invented receipt from the lesson, no downloads
python code/documents_lab.py run --split validation      # while you change the rules or the prompt
python code/documents_lab.py run --split test            # once, at the end
"""
import argparse
import json
import re

import numpy as np

from bm25_lab import bootstrap_diff

DATASET = "naver-clova-ix/cord-v2"                  # receipts, CC BY 4.0
MODEL = "Qwen/Qwen3-VL-2B-Instruct"                 # Apache 2.0, reads text alone or text with images
FIELDS = ["items", "subtotal", "discount", "service", "tax", "total", "cash", "change"]


# ---------- 1. Comparing values ----------
def amount(text):
    """'24,000' and '24.000' give 24000.0, '16.34' gives 16.34. The sign is dropped. No digits gives None."""
    s = re.sub(r"[^\d.,]", "", str(text)).strip(".,")
    if not s:
        return None
    cents = re.search(r"[.,](\d{2})$", s)           # exactly two digits after the last mark: cents
    whole = re.sub(r"\D", "", s[:cents.start()] if cents else s)
    return float(f"{whole or 0}.{cents.group(1) if cents else 0}")


def norm(value):
    """One form for every way to write the same thing. Empty values become None."""
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (list, tuple)):
        parts = [norm(v) for v in value]
        return tuple(sorted((p for p in parts if p is not None), key=str)) or None
    if isinstance(value, (int, float)):
        return round(abs(float(value)), 2)
    text = " ".join(str(value).lower().split())
    if re.fullmatch(r"[-+@:x\s]*(rp\.?|idr|eur|usd|[$€£])?[-\s]*\d[\d.,]*\s*(eur|usd|[$€£])?", text):
        return amount(text)
    return text or None


def field_scores(predicted, expected):
    """Put each field of one document in one of five boxes, and count the boxes."""
    fields = {}
    for name in sorted(set(predicted) | set(expected)):
        p, e = norm(predicted.get(name)), norm(expected.get(name))
        if e is None:
            fields[name] = "empty" if p is None else "invented"
        elif p is None:
            fields[name] = "missing"
        else:
            fields[name] = "right" if p == e else "wrong"
    counts = {box: list(fields.values()).count(box) for box in ("right", "wrong", "missing", "invented", "empty")}
    return {"fields": fields, **counts}


def summary(scores):
    """Precision: of the values it gave, how many are right. Recall: of the values printed, how many it got right."""
    n = {box: sum(s[box] for s in scores) for box in ("right", "wrong", "missing", "invented", "empty")}
    given, printed = n["right"] + n["wrong"] + n["invented"], n["right"] + n["wrong"] + n["missing"]
    return {**n, "precision": n["right"] / max(given, 1), "recall": n["right"] / max(printed, 1)}


# ---------- 2. Checks that need no labels ----------
def checks(values):
    """True: the sums agree. False: they do not. None: a number needed for the check is missing."""
    v = {k: norm(values.get(k)) for k in FIELDS}
    v = {k: x if isinstance(x, (float, tuple)) else None for k, x in v.items()}
    items = [x for x in v["items"] if isinstance(x, float)] if isinstance(v["items"], tuple) else []
    subtotal, total = v["subtotal"], v["total"]
    slack = 0.011 + 0.0005 * (total or subtotal or 0)               # shops round

    def agrees(value, options):
        return any(abs(value - x) <= slack for x in options)

    out = dict.fromkeys(("items", "total", "change"))
    discount, tax, service = v["discount"] or 0, v["tax"] or 0, v["service"] or 0
    if items and (subtotal or total):
        out["items"] = agrees(sum(items), [x + d for x in (subtotal, total) if x for d in (0, discount)])
    if subtotal and total:
        net = subtotal - discount + service
        out["total"] = agrees(total, [net + tax, net])              # some prices already include tax
    if v["cash"] and v["change"] is not None and total:
        out["change"] = agrees(v["cash"] - v["change"], [total])
    return out


def on_page(value, words):
    """Is this amount printed anywhere? A cheap test for made-up numbers."""
    return norm(value) in {amount(w) for w in words}


# ---------- 3. From words to rows ----------
def make_rows(words):
    """words: dicts with text, x, y (top left corner) and h (height). Returns lines of text, top to bottom."""
    rows = []
    for word in sorted(words, key=lambda w: w["y"] + w["h"] / 2):
        middle = word["y"] + word["h"] / 2
        if rows and abs(middle - rows[-1]["middle"]) < 0.5 * rows[-1]["h"]:
            row = rows[-1]
            row["words"].append(word)
            row["middle"] += (middle - row["middle"]) / len(row["words"])       # running average
        else:
            rows.append({"middle": middle, "h": word["h"], "words": [word]})
    return [" ".join(w["text"] for w in sorted(r["words"], key=lambda w: w["x"])) for r in rows]


def ocr_words(image):
    import pytesseract
    d = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    return [{"text": t, "x": x, "y": y, "h": h}
            for t, x, y, h in zip(d["text"], d["left"], d["top"], d["height"]) if t.strip()]


def label_words(truth):
    """The words typed in by the people who made the dataset: OCR without mistakes."""
    return [{"text": w["text"], "x": w["quad"]["x1"], "y": w["quad"]["y1"], "h": w["quad"]["y4"] - w["quad"]["y1"]}
            for line in truth["valid_line"] for w in line["words"]]


# ---------- 4. Way 1: rules ----------
LABELS = [("subtotal", r"sub\s*-?\s*total"), ("change", r"change|kembali"), ("cash", r"\bcash|tunai"),
          ("tax", r"\btax|pajak|ppn|\bpb\s?1"), ("service", r"serv"), ("discount", r"disc|diskon"),
          ("total", r"total|jumlah")]


def by_rules(rows):
    """Find a known word on a line and take the last amount on that line. Lines before the first label are items."""
    found = {"items": []}
    for row in rows:
        amounts = [w for w in row.split() if re.fullmatch(r"[-@:]*(rp\.?)?-?\d[\d.,]*", w.lower())
                   and len(re.sub(r"\D", "", w)) >= 3]
        name = next((n for n, pattern in LABELS if re.search(pattern, row.lower())), None)
        if not amounts:
            continue
        if name:
            found.setdefault(name, amounts[-1])
        elif len(found) == 1:
            found["items"].append(amounts[-1])
    return found


# ---------- 5. Ways 2 and 3: a model ----------
TASK = """Read this receipt and return one JSON object with exactly these keys:
items (a list with the price of each line), subtotal, discount, service, tax, total, cash, change.
Copy each amount exactly as printed. Use null for a key that is not printed on the receipt.
Do not calculate anything. Return only the JSON."""


def load_model(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16 if device == "mps" else torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device).eval()
    return AutoProcessor.from_pretrained(name), model


def ask(processor, model, text, image=None, max_new_tokens=400):
    import torch
    content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    picture = {} if image is None else {"images": [[image]]}
    inputs = processor(text=[prompt], return_tensors="pt", **picture).to(model.device, dtype=model.dtype)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:].cpu(), skip_special_tokens=True)[0]


def read_json(text):
    """The first JSON object in the answer, or None if there is none that parses."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        value = json.JSONDecoder().raw_decode(text[start:])[0]
    except json.JSONDecodeError:
        return None
    return {k: value.get(k) for k in FIELDS}


# ---------- 6. The data ----------
def expected_values(parse):
    """CORD's labels in our field names. A value can be a string or a list, so we take the first."""
    def rows(x):
        return [r for r in (x if isinstance(x, list) else [x]) if isinstance(r, dict)]

    def get(group, key):
        value = next((r[key] for r in rows(parse.get(group, {})) if key in r), None)
        return value[0] if isinstance(value, list) else value

    prices = []
    for item in rows(parse.get("menu", {})):
        for part in [item] + rows(item.get("sub", {})):
            price = part.get("price")
            prices += price if isinstance(price, list) else [price]
    return {"items": [p for p in prices if p and amount(p)],
            "subtotal": get("sub_total", "subtotal_price"), "discount": get("sub_total", "discount_price"),
            "service": get("sub_total", "service_price"), "tax": get("sub_total", "tax_price"),
            "total": get("total", "total_price"), "cash": get("total", "cashprice"),
            "change": get("total", "changeprice")}


def load_receipts(split):
    from datasets import load_dataset
    out = []
    for row in load_dataset(DATASET, split=split):
        truth = json.loads(row["ground_truth"])
        out.append({"image": row["image"].convert("RGB"), "truth": truth,
                    "expected": expected_values(truth["gt_parse"])})
    return out


# ---------- 7. The experiment ----------
def report(name, answers, receipts):
    scores = [field_scores(a or {}, r["expected"]) for a, r in zip(answers, receipts)]
    s = summary(scores)
    print(f"\n{name}: precision {s['precision']:.3f}, recall {s['recall']:.3f}, right {s['right']}, "
          f"wrong {s['wrong']}, missing {s['missing']}, invented {s['invented']}, no usable answer "
          f"{sum(a is None for a in answers)}")
    for field in FIELDS:
        boxes = [x["fields"].get(field, "empty") for x in scores]
        print(f"   {field:9}", {b: boxes.count(b) for b in ("right", "wrong", "missing", "invented", "empty")})

    # Of the bad amounts, how many are printed nowhere on the receipt?
    bad = [(a[f], r) for a, r, x in zip(answers, receipts, scores) if a for f in FIELDS[1:]
           if x["fields"][f] in ("wrong", "invented")]
    nowhere = sum(not on_page(value, [w["text"] for w in label_words(r["truth"])]) for value, r in bad)
    print(f"   of {len(bad)} wrong or invented amounts, {nowhere} are not among the labelled words")

    # The alarm: at least one sum does not agree. Does it ring when the total is bad?
    ring = np.array([False in checks(a or {}).values() for a in answers])
    wrong_total = np.array([x["fields"]["total"] in ("wrong", "missing", "invented") for x in scores])
    print(f"   alarm rings on {ring.sum()} of {len(ring)}. Total not right on {wrong_total.sum()}, "
          f"of which the alarm caught {(ring & wrong_total).sum()}")
    return np.array([x["right"] / max(x["right"] + x["wrong"] + x["missing"], 1) for x in scores]), \
        np.array([x["invented"] for x in scores], dtype=float)


def run(split, model_name):
    receipts = load_receipts(split)
    false_alarms = sum(False in checks(r["expected"]).values() for r in receipts)
    print(f"{len(receipts)} receipts. Alarm on the correct labels: {false_alarms}")

    pages = {"Tesseract": [make_rows(ocr_words(r["image"])) for r in receipts],
             "label words": [make_rows(label_words(r["truth"])) for r in receipts]}
    processor, model = load_model(model_name)
    answers = {}
    for source, rows in pages.items():
        answers[f"{source} + rules"] = [by_rules(p) for p in rows]
        answers[f"{source} + LLM"] = [read_json(ask(processor, model, TASK + "\n\n" + "\n".join(p))) for p in rows]
    answers["VLM alone"] = [read_json(ask(processor, model, TASK, r["image"])) for r in receipts]

    results = {name: report(name, a, receipts) for name, a in answers.items()}
    pairs = [("Tesseract + rules", "Tesseract + LLM"), ("Tesseract + LLM", "VLM alone"),
             ("Tesseract + rules", "VLM alone")]
    print("\nDifference per receipt, with a 95% range")
    for a, b in pairs:
        print(f"{b} minus {a}: share of printed fields right %+.3f (%+.3f to %+.3f)"
              % bootstrap_diff(results[a][0], results[b][0]))
        print("   invented fields per receipt %+.3f (%+.3f to %+.3f)" % bootstrap_diff(results[a][1], results[b][1]))


def toy():
    """The invented receipt from the lesson."""
    lines = [("Tea", "7.00"), ("Soup", "6.50"), ("Subtotal", "13.50"), ("Service", "1.35"), ("Tax", "1.49"),
             ("TOTAL", "16.34"), ("Cash", "20.00"), ("Change", "3.66")]
    words = [{"text": t, "x": x, "y": 40 * i + shift, "h": 30}
             for i, line in enumerate(lines) for t, x, shift in zip(line, (0, 400), (0, 6))]
    rows = make_rows(words)
    expected = {"items": ["7.00", "6.50"], "discount": None, **{k.lower(): v for k, v in lines[2:]}}
    print(rows, by_rules(rows), field_scores(by_rules(rows), expected), checks(expected), sep="\n")
    model_answer = {**expected, "total": "16.84", "service": None, "discount": "1.00"}
    print(field_scores(model_answer, expected), checks(model_answer), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["toy", "run"])
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    if args.part == "toy":
        toy()
    else:
        run(args.split, args.model)
