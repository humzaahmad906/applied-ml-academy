"""Cut long documents into pieces, and measure which way of cutting finds the answer.

python code/chunking_lab.py path/to/qasper        # a folder with the dev and test JSON files

The first run downloads 41 papers from arXiv into that folder, three seconds apart.
"""
import json
import re
import sys
import time
import urllib.request
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from bm25_lab import BM25, bootstrap_diff, tokenize

TOKEN = re.compile(r"\w+|[^\w\s]")                # a word, or one punctuation mark
HEADING = re.compile(r"^#+ .*(?:\n+#+ .*)*", re.M)     # headings with nothing between them count as one
SIZES, OVERLAPS, METHODS = (50, 100, 200, 400, 800), (0, 0.2), ("fixed", "sentence", "structure")
BUDGET = 1000                                     # tokens handed to the model, the same for everyone
MODEL = "ibm-granite/granite-embedding-small-english-r2"     # reads up to 8,192 tokens, so nothing is cut


def count(text):
    return len(TOKEN.findall(text))


# ---------- 1. Three ways to cut. Each returns (start, end) positions in the text ----------
def fixed(text, size, overlap, start=0, end=None):
    """Every `size` tokens, wherever that lands."""
    marks = [m.span() for m in TOKEN.finditer(text, start, len(text) if end is None else end)]
    pieces = []
    for i in range(0, len(marks), size - overlap):
        window = marks[i:i + size]
        pieces.append((window[0][0], window[-1][1]))
        if i + size >= len(marks):
            break
    return pieces


def split_at(text, pattern, start, end):
    """Cut text[start:end] after every match of pattern."""
    cuts = [start] + [m.end() for m in re.compile(pattern).finditer(text, start, end)] + [end]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


def pack(text, units, size, overlap):
    """Add whole units until the next one does not fit. Start the next piece with the last few."""
    pieces, now, used = [], [], 0
    for unit in units:
        n = count(text[slice(*unit)])
        if now and used + n > size:
            pieces.append((now[0][0], now[-1][1]))
            keep, used = [], 0
            for old in reversed(now):
                m = count(text[slice(*old)])
                if used + m > overlap or used + m + n > size:
                    break
                keep, used = [old] + keep, used + m
            now = keep
        now, used = now + [unit], used + n
    return pieces + [(now[0][0], now[-1][1])] if now else pieces


SENTENCE = r"(?<=[.!?])\s+(?=[A-Z(\"'])|\n+"


def sentence_units(text, size, start, end):
    """Single sentences or table rows. One that is longer than a whole piece is cut by force."""
    units = []
    for s, e in split_at(text, SENTENCE, start, end):
        units += [(s, e)] if count(text[s:e]) <= size else fixed(text, size, 0, s, e)
    return units


def sentences(text, size, overlap):
    return pack(text, sentence_units(text, size, 0, len(text)), size, overlap)


def structure(text, size, overlap):
    """Never cross a heading. Keep paragraphs whole if they fit, cut them at sentences if not."""
    edges = sorted({0, len(text), *[m.start() for m in HEADING.finditer(text)]})
    pieces = []
    for start, end in zip(edges, edges[1:]):
        units = []
        for s, e in split_at(text, r"\n\n+", start, end):
            units += [(s, e)] if count(text[s:e]) <= size else sentence_units(text, size, s, e)
        pieces += pack(text, units, size, overlap)
    return pieces


CUT = {"fixed": fixed, "sentence": sentences, "structure": structure}


def heading(text, start):
    """The heading above this position, or nothing if the piece already begins with one."""
    above = [m for m in HEADING.finditer(text, 0, start + 1)]
    return above[-1].group() + "\n\n" if above and not text[start:].startswith("#") else ""


def table_header(text, start):
    """If the piece begins in the middle of a table, the first two lines of that table."""
    top = text.rfind("\n\n", 0, start) + 2
    if text[start:start + 1] != "|" or text[top:top + 1] != "|" or top == start:
        return ""
    return "\n".join(text[top:].split("\n")[:2]) + "\n"


def chunk(text, size=200, overlap=0):
    """Cut by structure, then repeat the heading and any table header on top of each piece.
    The repeated lines come on top of `size`."""
    return [(heading(text, s) + table_header(text, s) + text[s:e]).strip() for s, e in structure(text, size, overlap)]


# ---------- 2. Long papers, real questions, known answer positions ----------
def load_papers(path):
    """QASPER. Returns [(text, [(question, [(start, end), ...]), ...]), ...]."""
    papers = []
    for paper in json.loads(Path(path).read_text()).values():
        text = "\n\n".join(f"## {s['section_name'] or 'Start'}\n\n" + "\n\n".join(s["paragraphs"])
                           for s in paper["full_text"])
        questions = []
        for qa in paper["qas"]:
            options = [p for a in qa["answers"] if (p := positions(text, a["answer"]))]
            if options:                            # several people answered: keep the shortest route
                questions.append((qa["question"], min(options, key=len)))
        if questions:
            papers.append((text, questions))
    return papers


def positions(text, answer):
    """Where the highlighted evidence sits. None if it is in a figure or cannot be found."""
    marked = [h.strip() for h in answer["highlighted_evidence"]]
    if answer["unanswerable"] or not marked or any("FLOAT SELECTED" in h for h in marked + answer["evidence"]):
        return None
    spans = sorted((text.find(h), text.find(h) + len(h)) for h in marked)
    if spans[0][0] < 0:
        return None
    joined = [spans[0]]
    for s, e in spans[1:]:
        if s <= joined[-1][1] + 2:                 # touching pieces are one piece
            joined[-1] = (joined[-1][0], max(e, joined[-1][1]))
        else:
            joined.append((s, e))
    return joined


# ---------- 3. Search the pieces, hand over exactly BUDGET tokens, look for the answer ----------
def by_keywords(texts):
    engine = BM25(dict(enumerate(texts)))          # lesson 7.6
    return lambda question: [i for i, _ in engine.search(question, len(texts))]


def by_luck(texts, rng=np.random.default_rng(0)):
    return lambda question: rng.permutation(len(texts)).tolist()


def by_meaning(model):
    def index(texts):                              # lesson 7.7
        vectors = model.encode(texts, normalize_embeddings=True)
        return lambda q: np.argsort(-(vectors @ model.encode(q, normalize_embeddings=True)), kind="stable").tolist()
    return index


def take(text, pieces, order, budget):
    """Walk down the ranking until the budget is full. The last piece is cut to fit.
    Each piece also gets the blank space after it, so that two neighbours touch."""
    got = []
    for i in order:
        ends = [m.end() for m in TOKEN.finditer(text, *pieces[i])][:budget]
        if not ends:
            break
        got.append((pieces[i][0], re.compile(r"\s*").match(text, ends[-1]).end()))
        budget -= len(ends)
    return got


def found(answer, got):
    """True if every character of the answer is inside the text we handed over."""
    joined = []
    for s, e in sorted(got):
        if joined and s <= joined[-1][1]:
            joined[-1][1] = max(e, joined[-1][1])
        else:
            joined.append([s, e])
    return all(any(s <= a and b <= e for s, e in joined) for a, b in answer)


PAPER, PLACES, WHOLE, TOP5, FAIR = range(5)        # columns of the table that run() returns


def run(papers, method, size, overlap=0.0, index=by_keywords, budgets=(BUDGET,), label=False, parent=0):
    """One row per question. label: search with the heading on top. parent: hand over bigger pieces."""
    rows = []
    for number, (text, questions) in enumerate(papers):
        pieces = given = CUT[method](text, size, int(size * overlap))
        rank = index([(heading(text, s) if label else "") + text[s:e] for s, e in pieces])
        if parent:
            given = CUT[method](text, parent, 0)
            starts = [s for s, _ in given]
            home = [bisect_right(starts, s) - 1 for s, _ in pieces]
        for question, answer in questions:
            order = rank(question)
            if parent:
                order = list(dict.fromkeys(home[i] for i in order))
            rows.append([number, len(answer), any(s <= answer[0][0] and answer[-1][1] <= e for s, e in pieces),
                         found(answer, take(text, given, order[:5], count(text) * 2)),
                         *[found(answer, take(text, given, order, b)) for b in budgets]])
    return np.array(rows, dtype=float)


def one_place(rows):
    return rows[rows[:, PLACES] == 1]


def compare(name, old, new, column=FAIR):
    """Questions about one paper share its fate, so we resample papers, not questions.
    Scaling each paper's total by papers / questions keeps the mean equal to the plain average."""
    papers = np.unique(old[:, PAPER], return_inverse=True)[1]
    scale = (papers.max() + 1) / len(old)
    a, b = (np.bincount(papers, weights=r[:, column]) * scale for r in (old, new))
    d, lo, hi = bootstrap_diff(a, b)
    print(f"   {name}: {d:+.3f}  (95% interval {lo:+.3f} to {hi:+.3f})")


# ---------- 4. What a PDF stores, and reading it in the right order ----------
def fetch(ids, folder):
    folder.mkdir(exist_ok=True)
    for i in ids:
        if not (folder / f"{i}.pdf").exists():
            urllib.request.urlretrieve(f"https://export.arxiv.org/pdf/{i}", folder / f"{i}.pdf")
            time.sleep(3)                          # arXiv asks for one request every three seconds
    return [folder / f"{i}.pdf" for i in ids]


def lines_of(page):
    """Words at nearly the same height are one line. Each word has x0, x1, bottom, size and fontname.
    Spaces are not stored: a gap wider than 15% of the letter size starts a new word (chosen on dev papers)."""
    lines = []
    words = page.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size", "fontname"])
    for w in sorted(words, key=lambda w: w["bottom"]):
        if lines and w["bottom"] - lines[-1][-1]["bottom"] < 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def join(words):
    return " ".join(w["text"] for w in words)


def across(page):
    """Every line from the left edge to the right edge, as if there were no columns."""
    return "\n".join(map(join, lines_of(page)))


def by_columns(page):
    """Find the empty strip near the middle, then read the left side before the right side."""
    lines = lines_of(page)
    if not lines:
        return ""
    middle = np.arange(page.width * 0.4, page.width * 0.6)
    blocked = np.array([sum(any(w["x0"] < x < w["x1"] for w in line) for line in lines) for x in middle])
    if blocked.min() > len(lines) / 2:
        return "\n".join(map(join, lines))         # one column
    gutter = np.median(middle[blocked == blocked.min()])
    out, left, right = [], [], []
    for line in lines:
        a = [w for w in line if (w["x0"] + w["x1"]) / 2 < gutter]
        b = [w for w in line if (w["x0"] + w["x1"]) / 2 >= gutter]
        if a and b and b[0]["x0"] - a[-1]["x1"] < 8:         # no gap: a title or a wide caption
            out += left + right + [join(line)]
            left, right = [], []
        else:
            left += [join(a)] if a else []
            right += [join(b)] if b else []
    return "\n".join(out + left + right)


def letters(text):
    """Keep a to z only, so spaces, hyphens and joined letters such as the fi sign cannot matter."""
    for sign, plain in (("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb03", "ffi"), ("\ufb04", "ffl")):
        text = text.replace(sign, plain)
    return re.sub(r"[^a-z]", "", text.lower())


def split_at_gaps(line):
    """A line that runs over both columns becomes two."""
    parts = [[line[0]]]
    for w in line[1:]:
        if w["x0"] - parts[-1][-1]["x1"] > 8 and letters(join(parts[-1])):     # keep "3.1   Data" together
            parts.append([w])
        else:
            parts[-1].append(w)
    return parts


def big_or_bold(pdf):
    """Our guess at the headings: short lines where every word is bold or larger than the body text."""
    lines = [part for page in pdf.pages for line in lines_of(page) for part in split_at_gaps(line)]
    body = Counter(round(w["size"], 1) for line in lines for w in line).most_common(1)[0][0]
    strong = [line for line in lines if len(line) <= 12 and all(
        w["size"] > body + 0.5 or re.search("bold|medi|cmb", w["fontname"], re.I) for w in line)]
    return [name for line in strong if (name := letters(join(line)))]


def show_pdf(file):
    import pdfplumber
    import pypdf
    stored = pypdf.PdfReader(file).pages[0].get_contents().get_data().decode("latin1")
    print("first text stored on page 1:", stored[stored.index("BT"):][:130].replace("\n", " "))
    with pdfplumber.open(file) as pdf:
        for reader in (across, by_columns):
            print(f"page 2, {reader.__name__}:\n   " + "\n   ".join(reader(pdf.pages[1]).split("\n")[:4]))


def test_pdfs(path, how_many=40):
    import pdfplumber
    import pypdf
    papers = json.loads((path / "qasper-test-v0.3.json").read_text())
    kept, whole, total, n_words, heads, flat = Counter(), Counter(), 0, 0, np.zeros(4, int), []
    for file in fetch(list(papers)[:how_many], path / "pdf"):
        sections = papers[file.stem]["full_text"]
        lines = [s for part in sections for p in part["paragraphs"] for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p)]
        truth = [letters(s) for s in lines if len(s) > 60 and not re.search("REF|FORM", s)]
        with pdfplumber.open(file) as pdf:
            texts = {"left edge to right edge": "\n".join(map(across, pdf.pages)),
                     "our column reader": "\n".join(map(by_columns, pdf.pages)),
                     "pdfplumber extract_text": "\n".join(p.extract_text() or "" for p in pdf.pages),
                     "pypdf (stored order)": "\n".join(p.extract_text() for p in pypdf.PdfReader(file).pages)}
            picked = big_or_bold(pdf)
        words = [w for s in lines for w in tokenize(s) if not re.search("ref|form", w)]
        for name, text in texts.items():
            have, squeezed = set(tokenize(text)), letters(text)
            survived = sum(t in squeezed for t in truth)
            kept[name] += survived
            if name.startswith("left") and survived > len(truth) / 2:
                flat.append(survived)
            whole[name] += sum(w in have for w in words)
        total, n_words = total + len(truth), n_words + len(words)
        real = {letters(s["section_name"].split(":::")[-1]) for s in sections if s["section_name"]} - {""}
        heads += [len(real), len(real & set(picked)), len(picked), sum(p in real for p in picked)]
    print(f"{how_many} papers, {total} sentences")
    for name in texts:
        print(f"{name:<26} sentences in one piece {kept[name] / total:.3f}   words found {whole[name] / n_words:.3f}")
    print(f"{len(flat)} papers survive reading across; they hold {sum(flat) / kept['left edge to right edge']:.0%} "
          "of the sentences that do")
    print(f"headings: the rule finds {heads[1]} of {heads[0]} ({heads[1] / heads[0]:.0%}); "
          f"{heads[3]} of the {heads[2]} lines it picks are headings ({heads[3] / heads[2]:.0%})")


# ---------- 5. A made-up guide with one table ----------
ROWS = """Austria 7 11 19 3|Belgium 6 9 16 2|Bulgaria 10 16 29 6|Croatia 9 15 27 5|Cyprus 13 24 46 8|Czechia 7 12 20 3
Denmark 7 12 21 3|Estonia 10 17 30 5|Finland 10 17 31 5|France 6 10 17 2|Germany 5 8 14 2|Greece 11 19 35 6
Hungary 8 13 23 4|Iceland 15 28 54 8|Ireland 9 15 26 4|Italy 8 13 22 4|Latvia 10 16 29 5|Lithuania 9 16 28 5
Luxembourg 6 9 16 2|Malta 13 25 47 8|Norway 12 21 39 5|Poland 7 11 20 3|Portugal 9 15 26 5|Romania 10 16 28 6"""
TOP = "| Country | Up to 2 kg | 2 to 10 kg | 10 to 30 kg | Days |"
GUIDE = """# Delivery guide

## How we charge

We charge by weight and by country. Weigh the parcel after you close it, because the box and the filling count too. If the parcel is larger than 120 cm on any side, we add a fee of 15 euros. We do not carry batteries, plants or anything that must stay cold.

## Prices by country

All prices are in euros and include tax. The last column is the number of working days.

""" + TOP + "\n|---|---|---|---|---|\n" + "\n".join(
    "| " + " | ".join(row.split()) + " |" for row in re.split(r"[|\n]", ROWS)) + """

## If something goes wrong

Tell us within 14 days if a parcel is late or damaged. Send a photo of the box and of the item. We answer within two working days."""


def show_table():
    question = "What does a 5 kg parcel to Norway cost?"
    print(question)
    for name, pieces in (("fixed, size 100", [GUIDE[s:e] for s, e in fixed(GUIDE, 100, 0)]),
                         ("chunk(), size 100", chunk(GUIDE, 100))):
        order = by_keywords(pieces)(question)
        place = next(r for r, i in enumerate(order, start=1) if "Norway" in pieces[i])
        print(f"\n== {name}: best piece\n{pieces[order[0]]}")
        print(f"\n== {name}: the piece with Norway is number {place}\n{pieces[order[place - 1]]}")
    print()
    rows = [r for r in GUIDE.split("\n") if re.match(r"\| \w+ \| \d", r)]
    for size in (100, 200):
        for name, pieces in (("fixed", [GUIDE[s:e] for s, e in fixed(GUIDE, size, 0)]), ("chunk()", chunk(GUIDE, size))):
            good = sum(any(r in p and TOP in p for p in pieces) for r in rows)
            print(f"{name:<8} size {size}: {good} of {len(rows)} rows share a piece with the column names")


# ---------- 6. Figures ----------
def draw(unfair, fair, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, table, title in ((axes[0], unfair, "Five chunks each"), (axes[1], fair, f"{BUDGET:,} tokens each")):
        for method, colour, mark in zip(METHODS, ("#9aa0a6", "#e08a1e", "#1f5fbf"), "os^"):
            ax.plot(range(len(SIZES)), [table[method, s] for s in SIZES], color=colour, marker=mark, label=method)
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.set_xlabel("chunk size (tokens)")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
    axes[0].set_ylabel("answer found")
    axes[0].set_ylim(0, 1)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "fair-budget.svg")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    for ax, title in zip(axes, ("Left edge to right edge", "Column by column")):
        for i in range(8):
            for x in (0.05, 0.55):
                ax.add_patch(plt.Rectangle((x, 0.86 - i * 0.11), 0.4, 0.045, color="#d5dbe3"))
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_title(title, fontsize=11)
        ax.set_xticks([]), ax.set_yticks([])
    arrow = dict(arrowstyle="->", color="#c0392b", lw=1.6)
    for i in range(8):
        axes[0].annotate("", (0.97, 0.88 - i * 0.11), (0.03, 0.88 - i * 0.11), arrowprops=arrow)
    arrow["color"] = "#1f5fbf"
    for x in (0.25, 0.75):
        axes[1].annotate("", (x, 0.06), (x, 0.94), arrowprops=arrow)
    axes[1].annotate("", (0.73, 0.94), (0.27, 0.06), arrowprops=dict(arrow, linestyle="dashed"))
    fig.tight_layout()
    fig.savefig(folder / "reading-order.svg")


# ---------- 7. The experiments ----------
def grid(papers, index=by_keywords, methods=METHODS, overlaps=OVERLAPS, **more):
    return {(m, s, o): one_place(run(papers, m, s, o, index, **more)) for m in methods for s in SIZES for o in overlaps}


def show_grid(table, column, overlap=0):
    for method in dict.fromkeys(m for m, _, _ in table):
        print(f"{method:<10}" + "".join(f"{table[method, s, overlap][:, column].mean():8.3f}" for s in SIZES))


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "qasper")
    start = time.perf_counter()
    print("--- 1. A table cut in half (made-up guide)")
    show_table()

    print("\n--- 2. Reading PDFs: one paper, then the first 40 test papers")
    show_pdf(fetch(["2105.03011"], path / "pdf")[0])
    test_pdfs(path)

    dev, test = load_papers(path / "qasper-dev-v0.3.json"), load_papers(path / "qasper-test-v0.3.json")
    print("\n--- 3. The long papers")
    for name, papers in (("dev", dev), ("test", test)):
        places = [len(a) for _, qs in papers for _, a in qs]
        print(f"{name}: {len(papers)} papers, median {np.median([count(t) for t, _ in papers]):.0f} tokens; "
              f"{places.count(1)} questions answered in one place, {len(places) - places.count(1)} in several")
    lengths = np.array([count(t[a[0][0]:a[0][1]]) for t, qs in test for _, a in qs if len(a) == 1])
    print(f"answer passage: median {np.median(lengths):.0f} tokens, 90% are under {np.percentile(lengths, 90):.0f}")

    budgets = (BUDGET, 500, 2000)
    on_dev = grid(dev)
    on_test = grid(test, budgets=budgets)
    print("\n--- 4. How often does fixed cutting split the answer passage? (test)")
    for size in SIZES:
        for o in OVERLAPS:
            lap = int(size * o)
            formula = np.clip((lengths - lap - 1) / (size - lap), 0, 1).mean()
            print(f"size {size:>3}, overlap {lap:>3}: formula {formula:.3f}, "
                  f"measured {1 - on_test['fixed', size, o][:, WHOLE].mean():.3f}")
    for o in OVERLAPS:
        print(f"pieces to store at size 200, overlap {o:.0%}: {sum(len(fixed(t, 200, int(200 * o))) for t, _ in test)}")

    print("\n--- 5. Pick the setting on the dev papers (30 settings, keyword search)")
    for o in OVERLAPS:
        print(f"overlap {o:.0%}, sizes {SIZES}")
        show_grid(on_dev, FAIR, o)
    best = max(on_dev, key=lambda k: on_dev[k][:, FAIR].mean())
    print("winner on dev:", best)

    print("\n--- 6. Report on the test papers, no overlap")
    print("answer in the top 5 pieces (unfair)")
    show_grid(on_test, TOP5)
    print(f"answer in {BUDGET} tokens (fair)")
    show_grid(on_test, FAIR)
    print(f"{BUDGET} tokens, overlap 20%")
    show_grid(on_test, FAIR, 0.2)
    luck = one_place(run(test, "structure", 200, 0, by_luck, budgets))
    print("random pieces:", " ".join(f"{b} tokens {luck[:, FAIR + i].mean():.3f}" for i, b in enumerate(budgets)))
    win = on_test[best]
    print(f"winner {best}: {win[:, FAIR].mean():.3f}")
    compare("winner against fixed 200, no overlap", on_test["fixed", 200, 0], win)
    compare("winner against sentence 200, no overlap", on_test["sentence", 200, 0], win)
    for method in METHODS:
        compare(f"{method} 200: 20% overlap against none", on_test[method, 200, 0], on_test[method, 200, 0.2])
    for size in SIZES:
        if size != 200:
            compare(f"structure 200 against structure {size}", on_test["structure", size, 0], on_test["structure", 200, 0])
    for i, b in enumerate(budgets):
        print(f"structure, {b} tokens: " + "  ".join(
            f"{s}: {on_test['structure', s, 0][:, FAIR + i].mean():.3f}" for s in SIZES))

    print("\n--- 7. Two popular extras, added to the winner (test)")
    named = one_place(run(test, *best, label=True))
    print(f"heading added for the search: {named[:, FAIR].mean():.3f}")
    compare("against the winner", win, named)
    pairs = [(small, big) for small in (50, 100, 200) for big in (200, 400, 800) if small < big]
    scores = {p: one_place(run(dev, best[0], p[0], parent=p[1]))[:, FAIR].mean() for p in pairs}
    print("search small, hand over big, on dev:", "  ".join(f"{a}/{b}: {v:.3f}" for (a, b), v in scores.items()))
    small, big = max(scores, key=scores.get)
    grown = one_place(run(test, best[0], small, parent=big))
    print(f"test, search with {small}, hand over {big}: {grown[:, FAIR].mean():.3f}")
    compare("against the winner", win, grown)

    print("\n--- 8. Answers that sit in several places (test, winner)")
    rows = run(test, *best, budgets=budgets)
    several = rows[rows[:, PLACES] > 1]
    for i, b in enumerate(budgets):
        print(f"{b} tokens: one place {one_place(rows)[:, FAIR + i].mean():.3f}, "
              f"several places {several[:, FAIR + i].mean():.3f}")
    halves, example = Counter(), None
    for text, questions in test:
        pieces = CUT[best[0]](text, best[1], int(best[1] * best[2]))
        rank = by_keywords([text[s:e] for s, e in pieces])
        for question, answer in questions:
            if len(answer) == 2:
                got = take(text, pieces, rank(question), BUDGET)
                hits = [found([part], got) for part in answer]
                halves[sum(hits)] += 1
                if sum(hits) == 1 and example is None:
                    example = [question] + [f"[{'found' if h else 'missed'}] {text[a:b]}" for h, (a, b) in zip(hits, answer)]
    print(f"{sum(halves.values())} questions with exactly two places: "
          f"both found {halves[2]}, only one {halves[1]}, none {halves[0]}")
    print("the first question where only one was found:", *example, sep="\n   ")

    draw({(m, s): on_test[m, s, 0][:, TOP5].mean() for m in METHODS for s in SIZES},
         {(m, s): on_test[m, s, 0][:, FAIR].mean() for m in METHODS for s in SIZES}, Path(__file__).parent.parent / "images")
    print(f"\n{time.perf_counter() - start:.0f} s so far")

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("skipping section 9: uv pip install sentence-transformers")
        return
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    meaning = by_meaning(model)
    print(f"\n--- 9. The same test with embeddings ({MODEL}, {device})")
    texts = [t for t, _ in test[:50]]
    print(f"one of our tokens is {sum(len(model.tokenizer(t)['input_ids']) for t in texts) / sum(map(count, texts)):.2f} "
          "tokens for this model")
    e_dev = grid(dev, meaning, ("structure",), (0,))
    print("dev, structure")
    show_grid(e_dev, FAIR)
    e_best = max(e_dev, key=lambda k: e_dev[k][:, FAIR].mean())
    print("winner on dev:", e_best)
    e_win = one_place(run(test, *e_best, meaning))
    e_fixed = one_place(run(test, "fixed", e_best[1], 0, meaning))
    e_named = one_place(run(test, *e_best, meaning, label=True))
    print(f"test: winner {e_win[:, FAIR].mean():.3f}, fixed at the same size {e_fixed[:, FAIR].mean():.3f}, "
          f"winner with heading {e_named[:, FAIR].mean():.3f}")
    compare("structure against fixed", e_fixed, e_win)
    compare("heading added against not", e_win, e_named)
    compare("embeddings against keywords, both winners", win, e_win)
    print(f"\n{time.perf_counter() - start:.0f} s in total")


if __name__ == "__main__":
    main()
