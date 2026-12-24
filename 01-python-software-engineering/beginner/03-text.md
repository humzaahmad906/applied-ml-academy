# 1.3 Text

Most data reaches a program as text: files, web pages, keyboards, settings. Even numbers and dates arrive that way. Text looks simple because we read it every day, and that is what makes it dangerous. Two words can look the same on the screen and be different to Python.

By the end you will be able to:

- take text apart and put it together, with slices, methods and f-strings
- explain the difference between a character, its number and its bytes
- find characters that you cannot see
- turn "12.50" into 1250 without a float, and print amounts in neat columns

**You need:** lessons [1.1](01-your-first-program.md) and [1.2](02-names-and-objects.md). **Time:** about 2 hours.

The script is [`code/text_lab.py`](../code/text_lab.py).

## 1. The problem

We want to see our purchases from small to large. The amounts were read from a file, so they are text. `sorted(...)` gives back a sorted list:

```python
sorted(["9", "10", "100"])
```

The order that comes back is "10", "100", "9". Nine is last.

Python is not doing arithmetic here, because these are not numbers. It compares text as a dictionary does: first character against first character, and only if those are equal does it look at the next one. "1" comes before "9", and the matter is settled. "10" against "100" is equal for two characters, then the shorter one runs out, so it comes first.

The worst part is how often this looks right. Sort "12.50", "15.00" and "21.30" as text, and the order is correct, since all have two digits before the point. The bug waits for the first amount below 10.

The same rule can work for us. Dates written as `2026-03-08` sort correctly **as text**, because each part has a fixed number of digits and the largest unit comes first. Dates written as `8.3.2026` do not. That is a good reason to store dates the first way.

## 2. Writing text

Text in Python has the type `str`, short for **string**: a string of characters. Single and double quotes mean the same. Use the kind that does not occur inside the text:

```python
note = "it's lunch"
line = '2026-03-08,food,21.30,"bread, milk"'
```

Three double quotes in a row start a text that may run over several lines.

Some characters are hard to type, so Python has **escapes**. A backslash changes the meaning of what follows:

| Written | Stands for |
|---|---|
| `\n` | the end of a line |
| `\t` | a tab |
| `\"` | a quote mark that does not end the text |
| `\\` | one backslash |
| `\u00e9` | the character with number e9 (é) |

An escape is **one** character in memory. `len("\n")` is 1, where `len` gives the length.

**The trap:** a Windows path such as `"C:\new"` contains `\n`, so it holds a line end instead of a backslash and an n. Put an `r` in front, `r"C:\new"`, and backslashes stay as they are.

## 3. Taking text apart

Each character has a position, called its **index**. Counting starts at 0. Negative numbers count from the end.

| Character | f | o | o | d |
|---|---|---|---|---|
| Index | 0 | 1 | 2 | 3 |
| From the end | -4 | -3 | -2 | -1 |

A **slice** takes a piece: `text[start:stop]`. The start is included, the stop is **not**. It helps to think of the numbers as standing *between* the characters. With `day = "2026-03-08"`:

| Slice | Result |
|---|---|
| `day[0:4]` | "2026" |
| `day[5:7]` | "03" |
| `day[:7]` | "2026-03" (start left out: from the beginning) |
| `day[-2:]` | "08" (stop left out: to the end) |

Leaving out the stop position has two benefits. The length of a slice is stop minus start: 7 - 5 = 2. And `day[:7]` and `day[7:]` meet exactly, with nothing lost or doubled. Later, `day[:7]` is all we need to pick out one month.

There is one more difference to remember. `day[50]` is an `IndexError`, but `day[50:60]` is quietly empty text.

### Text cannot change

A string is immutable, like a number. `day[0] = "3"` is a `TypeError`. Every method that seems to change text **makes a new string** and leaves the old one alone:

```python
category = " Food "
category.strip()
```

After these two lines, `category` still has its spaces. The cleaned text was made, no label was tied to it, and it was thrown away. You must write `category = category.strip()`.

### The methods you will use most

| Method | What the new value is |
|---|---|
| `s.strip()` | without spaces, tabs and line ends at both ends |
| `s.lower()` | in lower case |
| `s.replace("a", "b")` | with each "a" replaced |
| `s.split(",")` | a list of the pieces between commas |
| `", ".join(pieces)` | one text, with ", " between the pieces |
| `s.partition(".")` | three parts: before the first point, the point, after it |
| `s.startswith("2026")` | `True` or `False` |
| `s.ljust(2, "0")` | filled up on the right with "0" to a length of 2 |

`split()` with empty brackets is special. It splits at any run of spaces, tabs or line ends, and gives no empty pieces. With `split(" ")`, two spaces in a row do give an empty piece between them.

## 4. Putting text together

An **f-string** has an `f` before the quote. Python works out whatever stands in curly brackets and puts it into the text:

```python
category = "food"
cents = 4500
print(f"{category}: {cents} cents")
```

After a colon you can say how the value should be laid out:

| Written | Means |
|---|---|
| `{category:<10}` | at least 10 wide, text on the left |
| `{amount:>8}` | at least 8 wide, text on the right |
| `{part:02d}` | whole number, at least 2 wide, filled with zeros |
| `{x:.2f}` | a number with 2 digits after the point |
| `{category!r}` | the `repr`, explained in section 6 |

### Lay out a report line by hand

We want categories on the left and amounts lined up on the right, so that the points stand under each other. The f-string is `f"{'food':<10}{'45.00':>8}"`.

- `food` has 4 characters. Padded to 10, it gets 10 - 4 = 6 spaces after it.
- `45.00` has 5 characters. Right-aligned in 8, it gets 8 - 5 = 3 spaces before it.
- The whole line has 10 + 8 = 18 characters, with 6 + 3 = 9 spaces in the middle.

For `transport` and `6.00` there is 1 space after the name and 4 before the amount. Again 18 in all, so both amounts end in the same place.

The width is a **minimum**. A category with 14 characters is not cut. It takes 14, and its line becomes 22 wide and sticks out. That is a sound choice: a crooked line is ugly, but a shortened name is wrong.

## 5. What text is made of

A computer stores numbers, not letters. So there must be a list that gives every character a number. Today that list is **Unicode**. The number is called a **code point**. `ord("f")` gives the number of a character, and `chr(102)` goes the other way.

Some useful ones: the digits 0 to 9 have the numbers 48 to 57, capital A to Z have 65 to 90, and small a to z have 97 to 122. This explains the sorting in section 1: text is compared by code point, and 49 for "1" is below 57 for "9". It also explains why sorting puts "Home" before "food". All capitals come before all small letters.

### From code points to bytes

A Python string is a row of code points. A file or a network carries something else: **bytes**. A byte is 8 bits, so it is a number from 0 to 255. Unicode has far more characters than 255, so we need a rule that turns code points into bytes and back. Such a rule is an **encoding**.

The one to use is **UTF-8**. Small code points take one byte and larger ones take two, three or four:

| Code point | Bytes | Pattern in bits |
|---|---|---|
| 0 to 127 | 1 | `0xxxxxxx` |
| 128 to 2047 | 2 | `110xxxxx 10xxxxxx` |
| 2048 to 65535 | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| above that | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

The `x` places hold the code point. The first bits say how many bytes belong together, and every following byte starts with `10`. So a program that lands in the middle of a character notices it.

### Work it out: "café" (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

`c`, `a` and `f` are 99, 97 and 102. All are below 128, so they take one byte each, unchanged.

`é` is 233. That needs two bytes. In binary, 233 = 128 + 64 + 32 + 8 + 1, which is `11101001`. The pattern has 5 + 6 = 11 free places, so put three zeros in front: `00011101001`. Cut it into 5 and 6: `00011` and `101001`. Fill in the pattern:

- `110` + `00011` = `11000011` = 195
- `10` + `101001` = `10101001` = 169

So "café" is **4 characters and 5 bytes**: 99, 97, 102, 195, 169.

### When the encoding is wrong

In UTF-8 the word "café" has 4 characters and 5 bytes: 99, 97, 102, 195, 169. The last two belong to `é`. `"café".encode("utf-8")` makes these bytes, and `.decode("utf-8")` turns them back. Python shows bytes with a `b` in front. They have their own type, `bytes`, and you cannot add them to text by accident.

Bytes do not say which encoding made them. The reader has to know. Older systems used Latin-1, where each byte is one character. Read our five bytes with that rule, and 195 becomes `Ã` and 169 becomes `©`. The word turns into `cafÃ©`. You have seen this in emails and on receipts. When you see `Ã` followed by an odd sign, UTF-8 bytes were read as something older.

The other direction is louder. In Latin-1, `é` is the single byte 233, which is `11101001`. A UTF-8 reader sees `1110` and expects two more bytes. They are not there, and Python stops with a `UnicodeDecodeError`. This error is good news. The silent version writes `Ã©` into your data, and after a second wrong round it is worse.

Do not "fix" such an error by telling Python to ignore it. That throws characters away. Find out which encoding the file was written in. When you write a file yourself, always say UTF-8. Lesson 1.8 ([Files, one line at a time](08-files-and-iterators.md)) shows where to put it.

> Run it yourself: `uv run code/text_lab.py`

Look at parts 1 and 2. The list of byte numbers should be the five from above. The next line shows the same bytes under the wrong rule: count its characters and say why there is one more than in the word.

## 6. Characters you cannot see

Your report has two lines for food, although you typed one category. You print both names and they look the same. `==` says they are different.

`print` shows text to a person. `repr(...)` shows it to a programmer: with quote marks, and with escapes for characters that would not show up. Three usual suspects:

| What you see | What `repr` shows | What it is |
|---|---|---|
| food | `'food '` | a space at the end |
| food | `'food\n'` | a line end, from reading a file |
| food | `'food\xa0'` | a non-breaking space, often copied from a web page |

When two texts look equal and are not, print the `repr` of both. It costs one line and ends the guessing.

One case escapes even `repr`. The letter é can be written as one code point (e9), or as a plain `e` followed by a second code point (301) that puts an accent on it. Both are correct Unicode, and look the same. One "café" has 4 code points and the other 5. `==` says they differ. The cure is to **normalise**: turn both into one agreed form. The module `unicodedata` comes with Python, and its form "NFC" uses the short spelling where there is one. `len` on each word gives this case away, and so does `list(word)`.

## 7. Build it: clean text

We put the repairs into one tool. A **function** gives a name to a few lines so that you can use them again. `def` starts it, the text in brackets is what goes in, and `return` says what comes out. Lesson 1.6 ([Functions and modules](06-functions-and-modules.md)) covers them properly.

```python
import unicodedata


def clean(text):
    words = text.split()
    joined = " ".join(words)
    return unicodedata.normalize("NFC", joined).lower()
```

Follow `clean("  Eating   OUT\n")`:

| Step | Value |
|---|---|
| `words` | `["Eating", "OUT"]` |
| `joined` | `"Eating OUT"` |
| after `normalize` | unchanged, there are no accents |
| after `.lower()` | `"eating out"` |

`split()` and `join` together do two jobs: they remove spaces at the ends and shrink runs of spaces to one. `split()` also treats the non-breaking space as a space.

What does `clean` **not** do? It does not repair spelling: "grocery" and "groceries" stay two categories. And it is meant for categories. For a note that a person wrote, lower case would destroy information. Clean only as much as the use needs.

## 8. Build it: from "12.50" to 1250

In lesson 1.2 we saw why `float("19.99") * 100` is a bad route to cents. Text offers a better one. The digits are already there. We only have to split them at the point.

```python
def parse_amount(text):
    whole, _, part = text.strip().partition(".")
    return int(whole) * 100 + int(part.ljust(2, "0"))
```

`partition` always gives three parts, and one line can tie three names to them. The name `_` is a habit that means "I do not need this one".

| Text | `whole` | `part` | after `ljust` | Sum |
|---|---|---|---|---|
| "12.50" | "12" | "50" | "50" | 1200 + 50 = 1250 |
| "3" | "3" | "" | "00" | 300 + 0 = 300 |
| "0.5" | "0" | "5" | "50" | 0 + 50 = 50 |

The third row shows why `ljust` is needed. "0.5" means fifty cents. Without filling up on the right, `int("5")` would make it five. No float appears anywhere, so nothing can be slightly off.

And back again, for the report:

```python
def format_cents(cents):
    return f"{cents // 100}.{cents % 100:02d}"
```

For 1250, that is 12 and 50. For 1205 it is 12 and 5, and `02d` makes the 5 into "05". Forget the `02d` and 12.05 is shown as "12.5", which a reader takes for 12.50.

### Now attack it

A first version is not finished when it handles good input. Try bad input:

| Text | What happens | Verdict |
|---|---|---|
| "abc" | `ValueError` from `int` | good, it refuses |
| "1,50" | `ValueError` | good, it refuses |
| "1.234" | 100 + 234 = 334 | **wrong and silent** |
| "-1.50" | -100 + 50 = -50 | **wrong and silent** |

The last two rows are the ones to fear. A typing mistake becomes a believable amount, and nobody is told. To refuse them we need decisions (lesson 1.4) and a way to report an error (lesson 1.7). In project 1.9 `parse_amount` gets both. Until then we know exactly where it is weak, which is far better than believing that it works.

> Run it yourself: `uv run code/text_lab.py`, parts 3 to 6

In part 4, compare the plain line with the `repr` line and find both unwanted characters. In part 5, check the numbers against the two tables above. In part 6, the points should stand in one column. If they do not, count the characters of the crooked line.

## 9. Where it breaks

**Splitting at a comma.** One line in our file is

```text
2026-03-08,food,21.30,"bread, milk"
```

It has four fields. `line.split(",")` makes five pieces, because `split` knows nothing about quotes. The note is torn into `"bread` and ` milk"`. If a program takes only the first four pieces, it loses the milk without a word. Do not try to repair this with more `replace` and `split`. The rules for quotes have more cases than you expect. Python has a module, `csv`, that knows them, and lesson 1.8 uses it.

**Trusting the length.** `len` counts code points. That is not the space a word takes on the screen: some characters are twice as wide, and an accent stored on its own takes no width. Our columns are right for plain letters and may be a little off for others. `len` is not the number of bytes in a file either.

**Digits that are not 0 to 9.** `int` also accepts digits from other scripts, and underscores between digits, so `int("1_000")` is 1000. That is handy in code and may surprise you in a file. The check for plain digits is `text.isascii() and text.isdecimal()`.

**Lower case is not the whole story.** To compare words in many languages without regard to capitals, Python has `casefold()`, which goes further than `lower()`. It turns the German ß into "ss". For our short category names `lower()` is enough.

## Exercises

**1. Predict, then run.** `word = "spending"`. What are `word[0]`, `word[-1]`, `word[:5]`, `word[5:]` and `word[2:2]`?

<details>
<summary>Answer</summary>

"s", "g", "spend", "ing" and empty text `""`. The third and fourth join up to the whole word again. The last has length 2 - 2 = 0.
</details>

**2. Change a working program.** Make the report 24 characters wide. The amount keeps its 8 places. What do you change, and how many spaces stand between `food` and `45.00`?

<details>
<summary>Answer</summary>

The category gets 24 - 8 = 16 places: `{category:<16}`. After `food` come 16 - 4 = 12 spaces, and before `45.00` come 3, so 15 in all. Check: 4 + 15 + 5 = 24.
</details>

**3. Fix a broken one.** This should show `food` and `4.05`.

```python
category = " Food\n"
category.strip()
category.lower()
cents = 405
print(category, f"{cents // 100}.{cents % 100}")
```

<details>
<summary>Answer</summary>

Two mistakes. The results of `strip` and `lower` are thrown away, because text cannot change in place. And 405 % 100 is 5, which is shown as "5" and gives "4.5". Repaired:

```python
category = " Food\n"
category = category.strip().lower()
cents = 405
print(category, f"{cents // 100}.{cents % 100:02d}")
```

Methods can be chained: `strip()` gives a new text, and `lower()` works on that one.
</details>

**4. Write one from a description.** Write `flip_date(text)`, which turns "08.03.2026" into "2026-03-08". Then say which input it handles badly.

<details>
<summary>Answer</summary>

```python
def flip_date(text):
    day, month, year = text.strip().split(".")
    return f"{year}-{month:>02}-{day:>02}"
```

`>02` means: right-aligned, filled with "0", at least 2 wide. So "8.3.2026" also becomes "2026-03-08". With the wrong number of points, Python stops with a `ValueError`, because the pieces do not match the three names. "31.02.2026" passes, though no such day exists, and "aa.bb.cccc" passes too. The function moves pieces around and does not check them.
</details>

**5. By hand (optional).** Work out the UTF-8 bytes of `ñ`, which is code point 241. How many bytes does "año" take?

<details>
<summary>Answer</summary>

241 = 128 + 64 + 32 + 16 + 1, which is `11110001`. With three zeros in front: `00011110001`. Cut into `00011` and `110001`. The bytes are `11000011` = 195 and `10110001` = 177. "año" takes 1 + 2 + 1 = 4 bytes for 3 characters.
</details>

**6. Explain it.** Someone reads a UTF-8 file as Latin-1, sees `cafÃ©`, and saves it as UTF-8. How many bytes does the word have now? Can it be repaired?

<details>
<summary>Answer</summary>

The word is now five characters: c, a, f, Ã (195) and © (169). Both of the last two are above 127, so each takes two bytes in UTF-8: 3 + 2 + 2 = 7 bytes. The file is valid UTF-8, so no program will complain.

It can be repaired as long as nothing was thrown away. Go back the same way: `bad.encode("latin-1").decode("utf-8")`. If the wrong reading had ignored or replaced characters, they would be lost for good.
</details>

## Check yourself

<details>
<summary>Why does "10" come before "9" in sorted text?</summary>

Text is compared character by character, by code point. "1" is 49 and "9" is 57, and the first difference decides.
</details>

<details>
<summary>What is the difference between a code point and a byte?</summary>

A code point is the number of a character in Unicode. Bytes are what is stored or sent. An encoding such as UTF-8 turns one into the other, and a character may need up to four bytes.
</details>

<details>
<summary>Two names look the same and <code>==</code> says no. What do you do?</summary>

Print the `repr` of both, then their lengths. Look for spaces, line ends, or an accent stored on its own.
</details>

<details>
<summary>Why does <code>parse_amount</code> never use <code>float</code>?</summary>

The text already has the exact digits. A float would round them to binary first, and we would have to repair that.
</details>

## Summary

- Text is an immutable row of code points. Methods give back new text, so keep the result under a name.
- Files and networks carry bytes. UTF-8 turns code points into one to four bytes. Read with the encoding that was used to write.
- `repr` shows what `print` hides.
- Split "12.50" at the point and use whole numbers. Our first `parse_amount` still accepts "1.234" and "-1.50", and we know it.

**Next: [1.4 Decisions and Loops](04-decisions-and-loops.md).** So far every line runs exactly once. We teach the program to choose, and to repeat, so that eight purchases and eight thousand need the same code.

## Further reading

- [Unicode HOWTO](https://docs.python.org/3/howto/unicode.html) in the Python documentation. Code points, encodings and normal forms.
- [Format specification](https://docs.python.org/3/library/string.html#format-specification-mini-language). Everything that may follow the colon in an f-string.
- [RFC 3629](https://www.rfc-editor.org/rfc/rfc3629.html), section 3. The bit patterns of UTF-8, in one page.
