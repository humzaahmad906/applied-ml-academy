"""NOT RUN YET: nobody has run this script. One receipt image in, checked JSON out.

uv pip install torch torchvision transformers datasets peft pillow numpy pytesseract
Install the Tesseract program too: https://tesseract-ocr.github.io/tessdoc/Installation.html

python code/project_reader/reader.py photo.jpg          # needs rule.json, which `python code/project_reader/evaluate.py choose` writes
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from documents_lab import FIELDS, TASK, ask, checks, load_model, norm, ocr_words, on_page, read_json

RULE_FILE = HERE / "rule.json"


def load_reader(name, adapter=None):
    """The untuned model from lesson 7.25, or a base model with an adapter saved in lesson 7.44."""
    if adapter is None:
        return load_model(name)
    from peft import PeftModel
    from vlm_tune_lab import load_base
    processor, model = load_base(name)
    return processor, PeftModel.from_pretrained(model, adapter).eval()


def shape_errors(values):
    """Every field must be an amount or empty, and items must be a list of amounts."""
    bad = []
    for name in FIELDS:
        value, clean = values.get(name), norm(values.get(name))
        if clean is None:
            continue
        if name == "items":
            fine = isinstance(value, list) and all(isinstance(norm(v), (float, type(None))) for v in value)
        else:
            fine = isinstance(clean, float)
        if not fine:
            bad.append(name)
    return bad


def reasons(values, page_words, rule):
    """Why a person should look at this document. An empty list means: accept it."""
    if values is None:
        return ["no usable JSON"]
    why = [f"{name} is not an amount" for name in shape_errors(values)]
    if norm(values.get("total")) is None:
        why.append("no total")
    results = checks(values)
    if rule["alarm"]:
        why += [f"the {name} sum does not agree" for name, ok in results.items() if ok is False]
    passed = sum(ok is True for ok in results.values())
    if passed < rule["need"]:
        why.append(f"only {passed} sums could be confirmed, the rule needs {rule['need']}")
    if rule["page"] and not on_page(values.get("total"), page_words):
        why.append("the second reader did not find the total on the page")
    return why


def package(values, page_words, rule):
    """The JSON that the next program receives."""
    why = reasons(values, page_words, rule)
    return {"status": "person" if why else "accepted", "reasons": why, "values": values,
            "checks": checks(values) if values else None}


def read_image(processor, model, image):
    """The model's values and the words Tesseract sees."""
    return read_json(ask(processor, model, TASK, image)), [w["text"] for w in ocr_words(image)]


def main(path):
    from PIL import Image
    setup = json.loads(RULE_FILE.read_text())
    processor, model = load_reader(setup["model"], setup["adapter"])
    values, words = read_image(processor, model, Image.open(path).convert("RGB"))
    print(json.dumps(package(values, words, setup["rule"]), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
