"""Make toy data: files of customer messages, one broken file, and a labelled set.

Tried on a laptop. The messages are invented and put together from a few phrases, so a good
score on them says nothing about real customers.

    python toy.py files data --rows 20
    python toy.py labelled data/labelled.jsonl --rows 600
"""
import argparse
import json
import random
from pathlib import Path

PHRASES = {
    "billing": ["I was charged two times", "the invoice shows a wrong amount", "when do I get my refund",
                "my payment did not go through", "please send the bill again"],
    "delivery": ["my parcel is not here", "the courier left the box in the rain", "when will it arrive",
                 "the package came damaged", "the box was empty"],
    "account": ["I cannot log in", "how do I change my address", "the password mail never comes",
                "please close my account", "my name is spelled wrong in the profile"],
    "other": ["do you sell gift cards", "are you open on Sunday", "I like the new shop",
              "is this lamp also there in blue", "do you have a job for me"],
}
START = ["Hello,", "Hi team,", "Good morning,", "Listen,", "One question:"]
END = ["Thanks.", "Please answer today.", "I ordered last week.", "I paid already.", "My address is on file."]


def messages(rows, seed, prefix="m"):
    rng = random.Random(seed)
    for number in range(rows):
        category = rng.choice(list(PHRASES))
        text = f"{rng.choice(START)} {rng.choice(PHRASES[category])}. {rng.choice(END)}"
        yield {"id": f"{prefix}{number:04d}", "text": text, "category": category}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["files", "labelled"])
    parser.add_argument("where", type=Path)
    parser.add_argument("--rows", type=int, default=20)
    args = parser.parse_args()
    if args.what == "labelled":
        write(args.where, messages(args.rows, seed=0))
    else:
        for number in (1, 2):
            rows = [{"id": row["id"], "text": row["text"]} for row in messages(args.rows, seed=number)]
            write(args.where / "incoming" / f"day{number}.jsonl", rows)
        write(args.where / "incoming" / "bad.jsonl", [{"id": "m0000", "text": "fine"}, {"id": "m0001"}])
