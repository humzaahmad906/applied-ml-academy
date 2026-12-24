"""Lesson 1.3: text, code points, bytes. This script has not been run yet.

Run it from the course folder:  uv run code/text_lab.py
"""

import unicodedata


def clean(text):
    """Remove extra spaces, use one form for accents, and lower-case."""
    words = text.split()
    joined = " ".join(words)
    return unicodedata.normalize("NFC", joined).lower()


def parse_amount(text):
    """Turn "12.50" into 1250. First version: it trusts its input too much."""
    whole, _, part = text.strip().partition(".")
    return int(whole) * 100 + int(part.ljust(2, "0"))


def format_cents(cents):
    """Turn 1250 into "12.50". Only for amounts of zero or more."""
    return f"{cents // 100}.{cents % 100:02d}"


def report_line(category, cents):
    """Category padded to 10, amount right-aligned in 8."""
    return f"{category:<10}{format_cents(cents):>8}"


if __name__ == "__main__":
    print("--- 1. Sorting text and sorting numbers ---")
    print("as text:   ", sorted(["9", "10", "100"]))
    print("as numbers:", sorted([9, 10, 100]))
    print("codes of 1 and 9:", ord("1"), ord("9"))

    print("--- 2. Characters and bytes ---")
    word = "café"
    data = word.encode("utf-8")
    print("characters:", len(word), "bytes:", len(data))
    print("the bytes as numbers:", list(data))
    print("read with the wrong encoding:", data.decode("latin-1"))

    print("--- 3. One look, two spellings ---")
    one = "caf\u00e9"
    two = "cafe\u0301"
    print("equal:", one == two, "lengths:", len(one), len(two))
    print("equal after clean:", clean(one) == clean(two))

    print("--- 4. Making the invisible visible ---")
    category = " Food\u00a0"
    print("print:", category)
    print("repr: ", repr(category))
    print("clean:", repr(clean(category)))

    print("--- 5. Amounts ---")
    print("good:", parse_amount("12.50"), parse_amount("3"), parse_amount("0.5"))
    print("wrong, and silent:", parse_amount("1.234"), parse_amount("-1.50"))

    print("--- 6. The report ---")
    print(report_line("food", 4500))
    print(report_line("transport", 600))
    print(report_line("home", 6400))
    print(report_line("fun", 1500))
    print(report_line("all", 13000))

    print("--- 7. A comma inside a note ---")
    line = '2026-03-08,food,21.30,"bread, milk"'
    print("pieces:", len(line.split(",")), line.split(","))
