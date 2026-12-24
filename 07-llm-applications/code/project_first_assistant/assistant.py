"""The assistant of Project 1: nine pages of an invented shop, a search, a writer and a citation check.

What was tried: the `copy` writer, on a CPU. What was not tried: `small` (it downloads a model of about 1 GB)
and `server` with a real model (only with the toy server of lesson 7.2).

python code/project_first_assistant/assistant.py "Are you open on Sunday?"
python code/project_first_assistant/assistant.py "Are you open on Sunday?" --set cut=true keep=3
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                  # the lab files live one folder up

from answers_lab import REFUSAL, STOP, build_prompt, check_citations  # noqa: E402
from assistant_page import MAX_WRITTEN, ToyAssistant  # noqa: E402
from bm25_lab import tokenize  # noqa: E402
from chat_call_lab import ask  # noqa: E402
from chunking_lab import chunk  # noqa: E402

PAGES = HERE / "pages"
PROMPT = HERE / "prompt.txt"
DATE_LINE = "Valid from:"
COMMON = STOP | set("can could you your my me we us our much many please".split())
SETTINGS = {"cut": False,                             # search pieces of pages, not whole pages
            "newest": False,                          # of two pages on one subject, keep the later one
            "keep": 2,                                # how many passages go to the writer
            "min_shared": 0.0,                        # below this share of the question's words: "I don't know"
            "hold": False,                            # an answer that fails the citation check: "I don't know"
            "writer": "copy",                         # copy, small or server
            "url": "http://localhost:8000/v1",        # only for writer=server, as in lesson 7.2
            "model": "Qwen/Qwen2.5-1.5B-Instruct"}    # only for writer=server


# ---------- 1. The pages ----------
def load_pages(folder=PAGES):
    """File name -> text."""
    return {path.name: path.read_text(encoding="utf-8").strip() for path in sorted(Path(folder).glob("*.md"))}


def valid_from(name, text):
    for line in text.splitlines():
        if line.startswith(DATE_LINE):
            return datetime.strptime(line[len(DATE_LINE):].strip(), "%d %B %Y").date()
    raise SystemExit(f"{name} has no line '{DATE_LINE} 1 March 2026'")


def newest(pages):
    """Two pages with the same heading are two versions of one page. Keeps the one with the later date."""
    kept = {}
    for name, text in pages.items():
        subject = text.splitlines()[0]
        if subject not in kept or valid_from(name, text) > valid_from(kept[subject], pages[kept[subject]]):
            kept[subject] = name
    return {name: pages[name] for name in pages if name in kept.values()}


def cut(pages, size=120):
    """Pieces of at most `size` tokens, named "prices.md, part 2"."""
    return {f"{name}, part {n}": piece for name, text in pages.items()
            for n, piece in enumerate(chunk(text, size), 1)}


def page_of(source):
    return source.split(", part ")[0]


# ---------- 2. Words ----------
def content_words(text):
    return set(tokenize(text)) - COMMON


def shared(question, passage):
    """Which share of the question's words is in the passage? Common words do not count."""
    words = content_words(question)
    return len(words & set(tokenize(passage))) / len(words) if words else 0.0


def sentences(passage):
    """Everything that can be copied: single sentences, and table rows with their column names."""
    names = None
    for line in passage.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if names is None:
                names = cells
            elif not set(line) <= set("|-: "):
                yield ", ".join(f"{name}: {cell}" for name, cell in zip(names, cells))
        elif line and not line.startswith(("#", DATE_LINE)):
            yield from re.split(r"(?<=[.!?])\s+", line)


# ---------- 3. The assistant ----------
class Assistant(ToyAssistant):
    """Search and events come from lesson 7.10. New are the settings, the refusal and the three writers."""
    def __init__(self, settings=None, folder=PAGES):
        self.settings = {**SETTINGS, **(settings or {})}
        pages = load_pages(folder)
        if self.settings["newest"]:
            pages = newest(pages)
        super().__init__(cut(pages) if self.settings["cut"] else pages)
        self.extra = PROMPT.read_text(encoding="utf-8").strip()
        self.one_at_a_time = threading.Lock()         # the page can get two questions at once
        if self.settings["writer"] == "small":
            from answers_lab import Reader
            self.reader = Reader(device="cpu")

    def search(self, question, keep=None):
        return super().search(question, keep or self.settings["keep"])

    def count(self, text):
        """Words for the copy writer. For a model an estimate: 3 characters per token, high for plain English."""
        return len(text.split()) if self.settings["writer"] == "copy" else -(-len(text) // 3)

    def prompt_size(self, question, passages):
        return self.count(build_prompt(question, passages, extra=self.extra))

    def write(self, question, passages):
        """Yields one finished text. It is checked before anybody sees it, so it does not come word by word."""
        if max(shared(question, p) for p in passages) < self.settings["min_shared"]:
            yield REFUSAL
            return
        writer = {"copy": self.copy, "small": self.small, "server": self.server}[self.settings["writer"]]
        text = writer(question, passages)
        if self.settings["hold"] and not check_citations(text, passages)["ok"]:
            text = REFUSAL
        yield text

    def copy(self, question, passages):
        """No model: the sentence that shares most words with the question. The first one wins a tie."""
        words = content_words(question)
        choices = [(n, s) for n, p in enumerate(passages, 1) for s in sentences(p)]
        n, best = max(choices, key=lambda c: len(words & set(tokenize(c[1]))))
        return f"{best.rstrip('.!?')} [{n}]."

    def small(self, question, passages):
        with self.one_at_a_time:
            prompt = build_prompt(question, passages, extra=self.extra)
            return self.reader.ask([prompt], max_new_tokens=80)[0][0]

    def server(self, question, passages):
        prompt = build_prompt(question, passages, extra=self.extra)
        reply = ask(self.settings["url"], [{"role": "user", "content": prompt}], model=self.settings["model"],
                    max_tokens=MAX_WRITTEN, key=os.environ.get("MODEL_API_KEY"))
        return reply["text"] if reply["stopped"] == "stop" else REFUSAL      # a cut text is not an answer

    def reply(self, question):
        """Runs the events of one question and returns everything in one dict."""
        start, sources = time.monotonic(), []
        for kind, value in self.answer(question):
            if kind == "sources":
                sources = value
            elif kind == "end":
                end = value
        return {**end, "sources": sources, "seconds": time.monotonic() - start}


# ---------- 4. Settings from the command line ----------
def read_settings(pairs):
    """["cut=true", "min_shared=0.5"] -> {"cut": True, "min_shared": 0.5}"""
    given = {}
    for pair in pairs:
        name, _, text = pair.partition("=")
        if name not in SETTINGS:
            raise SystemExit(f"no setting {name!r}. There are: {', '.join(SETTINGS)}")
        kind = type(SETTINGS[name])
        try:
            value = text if kind is str else json.loads(text)
        except json.JSONDecodeError:
            value = None
        if kind is float and type(value) is int:
            value = float(value)
        if type(value) is not kind:
            raise SystemExit(f"{name} needs a value like {json.dumps(SETTINGS[name])}, not {text!r}")
        given[name] = value
    if given.get("writer", "copy") not in ("copy", "small", "server"):
        raise SystemExit("writer is copy, small or server")
    if given.get("keep", 1) < 1:
        raise SystemExit("keep must be 1 or more")
    return given


def main():
    parser = argparse.ArgumentParser(description="Ask one question.")
    parser.add_argument("question")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    reply = Assistant(read_settings(args.set)).reply(args.question)
    print(reply["answer"])
    if reply["problems"]:
        print("Citation check:", ", ".join(reply["problems"]))
    for source in reply["sources"]:
        print(f"\n[{source['n']}] {source['name']}\n{source['text']}")


if __name__ == "__main__":
    main()
