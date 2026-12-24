# 1.2 Names, Objects and Numbers

In lesson 1.1 we said that a name "stands for" a value. That was enough for eight whole numbers. It is not enough to explain why changing one list can change another, or why Python says that 0.1 + 0.2 is not 0.3. Both surprises have the same cure: know what is really in memory.

By the end you will be able to:

- draw what each name points to after any assignment
- choose between `==` and `is`
- say which values can change and which cannot
- explain why 0.1 is stored slightly wrong, and handle money without that error

**You need:** lesson 1.1. **Time:** about 2 hours.

The script for this lesson is [`code/names_and_objects.py`](../code/names_and_objects.py).

## 1. The problem

A shop sells something for 19.99. We want the price in cents, so we multiply by 100. `int(...)` turns a number into a whole number:

```python
cents = int(19.99 * 100)
```

`cents` is now 1998. One cent is missing. There was no error message, and this is the silent kind of mistake from lesson 1.1. A smaller example shows the same illness:

```python
0.1 + 0.2 == 0.3
```

The sign `==` asks "are these equal?". The answer is `True` or `False`. Here it is `False`.

Now something that looks unrelated. Square brackets make a **list**, a row of values. `.append(3)` adds a 3 at the end of it.

```python
a = [1, 2]
b = a
b.append(3)
```

We only touched `b`. Yet `a` has three values too.

Python is not broken in either case. Our picture of names and numbers is wrong. Names first.

## 2. Objects

Everything Python works with is an **object**: a number, a piece of text, a list. An object is a small region of memory, and it has three properties:

- an **identity**: which object it is. Python gives it a number, and `id(x)` shows it. In the usual Python, that number is the object's address in memory. It never changes while the object exists.
- a **type**: what kind of thing it is, and so what you can do with it. `type(x)` shows it.
- a **value**: what it holds.

These are the types we need now:

| Type | Example | What it is |
|---|---|---|
| `int` | `1250` | a whole number |
| `float` | `12.5` | a number with a decimal point |
| `str` | `"food"` | text, more in lesson 1.3 |
| `bool` | `True` | `True` or `False`, nothing else |
| `list` | `[1, 2]` | a row of values, more in lesson 1.5 |
| `NoneType` | `None` | the one object that means "nothing here" |

`None` deserves a word. If a purchase has no note, `note = None` says so clearly. It is not the same as `0` or as empty text `""`. Those are values. `None` says that there is no value.

The type decides what an operation means. `3 + 3` adds, `"3" + "3"` joins to `"33"`, and `3 + "3"` is a `TypeError`, because Python will not guess which of the two you wanted.

## 3. A name is a label

You may have heard that a variable is a box with a value inside. Drop that picture. It predicts the wrong result for the list above. If `a` and `b` were boxes, `b = a` would put a second copy in the second box, and changing one would leave the other alone.

A better picture: **a name is a label tied to an object.** The object lives somewhere in memory. Python keeps a table that says which name is tied to which object. Assignment, `name = something`, does two steps:

1. Work out the right side. The result is an object.
2. Tie the label on the left to that object. If the label was tied to something else, it comes off there.

Nothing in these steps copies an object, and nothing in them changes one. Assignment only moves labels.

### Work it out by hand

```python
a = [1, 2]
b = a
b.append(3)
b = [9]
```

| After line | What happened | `a` shows | `b` shows | Same object? |
|---|---|---|---|---|
| 1 | a list is made, label `a` tied to it | [1, 2] | none yet | |
| 2 | label `b` tied to the **same** list | [1, 2] | [1, 2] | yes |
| 3 | that one list gets a 3 | [1, 2, 3] | [1, 2, 3] | yes |
| 4 | a new list is made, label `b` moves to it | [1, 2, 3] | [9] | no |

![Two labels on one list, before and after changing the list and moving a label](../images/labels.svg)

Compare lines 3 and 4. They look alike, and do opposite things:

- `b.append(3)` **changes the object** that `b` is tied to. Everyone with a label on that object sees it.
- `b = [9]` **moves the label**. The old object does not notice.

When two names are tied to one object, they are called **aliases**. When a value changes "by itself", look for an alias.

What happens to an object when its last label moves away? Nobody can use it any more, and Python gives its memory back.

### When you want a copy, ask for one

```python
b = a.copy()
```

Now there are two lists with equal values, and changing one leaves the other alone. This copies only the outer row. What that means for a list inside a list comes in lesson 1.5 ([Lists, dicts and sets](05-collections.md)).

## 4. Equal, or the same?

There are two different questions about two names:

- `a == b`: do the objects have **equal values**?
- `a is b`: are they **one and the same object**?

Two copies of a book are equal. They are not the same book. If you write in one, the other stays clean.

```python
a = [1, 2]
b = a
c = [1, 2]
```

Here `a == b` and `a == c` are both true. `a is b` is true, but `a is c` is false, because each pair of square brackets makes a new list.

**The trap.** Try `is` with small numbers, and it seems to work as well as `==`. Numbers can never change, so Python is free to keep one object for `1` and tie many labels to it. The [Python reference](https://docs.python.org/3/reference/datamodel.html) says that after `a = 1; b = 1` the two names "may or may not refer to the same object". It depends on the size of the number, the Python version, and whether you use a script or the REPL. A test with `is` may pass with small numbers and fail on the day a larger one arrives.

The rule is short. Use `==` for values. Use `is` for `None`: write `note is None`, because there is only one `None` object in the whole program.

## 5. What can change and what cannot

A list can change after it is made. We call it **mutable**. Numbers, text, `True`, `False` and `None` cannot change. They are **immutable**.

So what does `total = total + 300` do, if the number 1250 cannot change? It makes a new object, 1550, and moves the label `total` to it. The object 1250 is still 1250. This is why aliases of numbers never hurt:

```python
old_total = total
total = total + 300
```

`old_total` keeps its label on the old number. With numbers, the box picture and the label picture predict the same thing.

### One sign, two behaviours

`total += 300` is a short form of `total = total + 300`. For numbers, the two do the same. For lists, they do not:

| Start: `first = [1, 2]`, `second = first` | `first` afterwards | `second` afterwards |
|---|---|---|
| `second += [3]` | [1, 2, 3] | [1, 2, 3] |
| `second = second + [3]` | [1, 2] | [1, 2, 3] |

`+` builds a new list from two old ones, and then the label moves. `+=` on a list adds to the existing list, so every alias sees it. The type of the object decides, not the sign.

> Run it yourself: `uv run code/names_and_objects.py`

Look at parts 1 to 3 of what it prints. Before each line, say whether an object changed or a label moved. In part 2, compare the two `id` numbers: different numbers mean two objects, even though the lists are equal.

## 6. Whole numbers

An `int` is exact, and it can be as large as your memory allows. Three operators divide, and it pays to know them apart:

| Written | Means | 1250 and 100 |
|---|---|---|
| `/` | ordinary division, always gives a `float` | 12.5 |
| `//` | how many whole times does it fit? | 12 |
| `%` | what is left over? | 50 |

With the last two, 1250 cents becomes 12 whole units and 50 cents. They always fit together. For any `x` and any `y` that is not zero:

$$
x = (x \mathbin{//} y) \cdot y + (x \mathbin{\%} y)
$$

Check: $12 \cdot 100 + 50 = 1250$.

**Below zero, be careful.** `//` rounds **down**, towards the smaller number, not towards zero. So `-1250 // 100` is -13, and `-1250 % 100` is 50. The rule still holds: $-13 \cdot 100 + 50 = -1250$. But if you glue the two parts together to show an amount, a refund of 12.50 turns into "-13.50". Take the sign off first, split the positive number, and put the sign back.

## 7. Why 0.1 is slightly wrong

A `float` has a fixed amount of space: 64 bits. A **bit** is a single 0 or 1. So a float must write every number with zeros and ones, and with a limited number of them.

### First in a system you know

Write 1/3 with decimal digits: 0.333... It never ends. If you have room for three digits, you must write 0.333. Add it three times and you get 0.999, not 1. Nobody made a mistake in the adding. The number was already slightly off when you wrote it down.

A decimal fraction ends only if its bottom part can be built from 2s and 5s, because 10 = 2 × 5. A 3 does not fit. For **binary** fractions the only building block is 2. So 1/2, 1/4 and 3/8 end. But 0.1 is 1/10, and 10 contains a 5. In binary, 0.1 never ends. A float has room for 53 binary digits. Python stores the nearest number that fits, and for 0.1 that is a tiny bit too large.

### Work it out (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Behind the point, the places in binary are worth 1/2, 1/4, 1/8, 1/16 and so on. To find the digits of 0.1, keep doubling. When the result reaches 1, write down a 1 and take it off. Otherwise write a 0.

| Step | Double it | Digit | Keep | Place is worth |
|---|---|---|---|---|
| 1 | 0.2 | 0 | 0.2 | 1/2 |
| 2 | 0.4 | 0 | 0.4 | 1/4 |
| 3 | 0.8 | 0 | 0.8 | 1/8 |
| 4 | 1.6 | 1 | 0.6 | 1/16 |
| 5 | 1.2 | 1 | 0.2 | 1/32 |
| 6 | 0.4 | 0 | 0.4 | 1/64 |

After step 5 we keep 0.2, which is what we had after step 1. So the steps repeat for ever, and the digits are 0.0 0011 0011 0011...

$$
0.1 = \frac{1}{16} + \frac{1}{32} + \frac{1}{256} + \frac{1}{512} + \dots
$$

The first two parts give 0.09375. With four parts we have 0.099609375. Each pair brings us closer, and no number of pairs arrives.

A float keeps 53 binary digits, counted from the first 1, and rounds the rest away. For 0.1 the rounding goes up. The object that you get when you type `0.1` holds exactly

0.1000000000000000055511151231257827021181583404541015625

(This is the value given in the [Python tutorial](https://docs.python.org/3/tutorial/floatingpoint.html).) When Python shows you `0.1`, it prints the shortest decimal number that leads back to the same float.

### Back to the two surprises

**0.1 + 0.2.** The float for 0.1 is a little too large. So is the one for 0.2. The float for 0.3 happens to be a little too **small**. The sum of two numbers that are too large, rounded again, lands on the next float above it. The difference is tiny, but `==` asks for exact equality, so the answer is `False`.

**19.99 × 100.** The float for 19.99 is a little below 19.99. Times 100, we get slightly less than 1999. And `int()` does not round. It **cuts off** everything behind the point. A number just below 1999 becomes 1998. The cut turned a tiny storage error into a whole cent.

> Run it yourself: `uv run code/names_and_objects.py`, parts 4 and 5

`Decimal(0.1)` in the script shows the exact value inside a float. For each stored value, ask whether it lies above or below the number you typed. That tells you which way `int()` or `==` will go wrong.

### Is a float bad, then?

No. A float has about 16 correct digits, which is far more than a thermometer or a scale can give. Measurements were never exact, so floats suit them, and most of machine learning runs on them. Two habits are enough:

- Do not compare floats with `==`. Ask whether they are close: write `import math` at the top of the file, then `math.isclose(0.1 + 0.2, 0.3)`. (`import` loads one of the modules that come with Python.)
- Round once, at the end, when you show a result. Do not round in between.

## 8. Money

Money is different from a measurement. It is **counted**, and the books must balance to the cent. There are two sound ways to store it.

**Whole cents in an `int`.** Adding, subtracting and multiplying by a count are exact. This is our choice for the whole course.

**`Decimal`.** This type comes with Python and works in base ten, so 0.1 is exact:

```python
from decimal import Decimal

price = Decimal("19.99")
cents = int(price * 100)
```

Here `cents` is 1999. The quote marks matter. `Decimal("19.99")` reads the text. `Decimal(19.99)` takes a float that is already wrong and keeps the error faithfully, all of its digits.

`Decimal` is not magic. 1/3 has no end in base ten either, so it is rounded too, by default after 28 digits. No type can store every fraction in limited space. You choose which ones are exact.

| Use | For |
|---|---|
| `int`, in cents | amounts that are added and counted |
| `Decimal` | interest, tax and exchange rates, with a stated rounding rule |
| `float` | measurements, averages, science |

What about `round(19.99 * 100)`? It gives 1999, because it goes to the nearest whole number instead of cutting. That repairs this case. But it means that we first make an error and then hope that it is small enough to remove. In lesson 1.3 we go from the text "12.50" to 1250 without ever making a float.

### Split a bill fairly

Three people share 10.00. With floats, each pays 3.3333..., and an amount like that cannot be paid. Rounded to 3.33 each, one cent disappears. In cents:

```python
amount = 1000
people = 3
share = amount // people
left_over = amount % people
```

By hand, `share` is 333 and `left_over` is 1. So one person pays 334 and two pay 333, and 334 + 333 + 333 = 1000. The operators cannot say **who** pays the extra cent. But they made the question visible, where rounding would have hidden it.

## 9. Changing one type into another

Text from a file or a keyboard is always text, even when it looks like a number. You have to convert it:

| Written | Result | Note |
|---|---|---|
| `int("300")` | 300 | text to whole number |
| `int("12.50")` | `ValueError` | this text is not a whole number |
| `float("12.50")` | 12.5 | a float, with all that this means |
| `int(12.9)` | 12 | cuts, does not round |
| `int(-3.7)` | -3 | cuts towards zero, unlike `//` |
| `str(1250)` | `"1250"` | number to text |

A conversion makes a **new** object. The old one keeps its type. After `text = "300"`, the line `int(text)` alone changes nothing you can use later. The new number has no label, so it is lost at once. Write `amount = int(text)`.

## 10. Where it breaks

**The hidden alias.** You keep `backup = purchases`, then change `purchases`, and find the backup changed as well. You made a second label, not a second list. Use `purchases.copy()`.

**`is` instead of `==`.** It passes your small test and fails later. Python prints a warning when you compare with a number written in the code, as in `x is 5`. Take it seriously.

**`round` surprises.** `round(2.5)` is 2 and `round(3.5)` is 4. When a number is exactly in the middle, Python picks the even neighbour, so that many roundings do not all push upwards. And `round(2.675, 2)` gives 2.67, because the float for 2.675 lies slightly below it and was never in the middle at all.

**A name that hides a tool.** `int = 5` is allowed. The label `int` now sits on a number, and `int("300")` fails, because 5 cannot convert anything. Avoid `int`, `list`, `str`, `sum`, `type` and `id` as names.

**Units in your head.** `amount = 1250`: is that cents or whole units? Python cannot know. Put the unit into the name, `amount_cents`, whenever two units are in play.

## Exercises

**1. Predict, then run.** What do `x`, `y` and `z` show at the end? How many lists were made?

```python
x = [5]
y = x
z = x.copy()
y.append(6)
z.append(7)
x = [0]
```

<details>
<summary>Answer</summary>

`x` shows [0], `y` shows [5, 6] and `z` shows [5, 7]. Three lists were made: by line 1, by `.copy()` and by the last line. `y` was tied to the first list all the time. When `x` moved away, that list stayed alive, because `y` still leads to it.
</details>

**2. Change a working program.** The bill in section 8 is now 100.00 for seven people. What are `share` and `left_over`, and who pays what?

<details>
<summary>Answer</summary>

`amount` is 10000 and `people` is 7. `share` is 1428, because 7 × 1428 = 9996, and `left_over` is 4. Four people pay 14.29 and three pay 14.28. Check: 4 × 1429 + 3 × 1428 = 5716 + 4284 = 10000.
</details>

**3. Fix a broken one.** This program should keep the old list and make a longer one. It should also find out that the two prices are equal.

```python
march = [1250, 300]
april = march
april.append(480)
price = 0.1 + 0.2
print(march, april, price == 0.3)
```

<details>
<summary>Answer</summary>

Line 2 makes an alias, so `march` grows too. The last line compares floats exactly. Repaired:

```python
march = [1250, 300]
april = march.copy()
april.append(480)
price_cents = 10 + 20
print(march, april, price_cents == 30)
```

`april = march + [480]` works as well, because `+` builds a new list. `math.isclose(price, 0.3)` would be right for a measurement. For a price, whole cents are better, since then "equal" really means equal.
</details>

**4. Write one from a description.** A film lasts 7,384 seconds. Print its length as hours, minutes and seconds. Use only `//` and `%`.

<details>
<summary>Answer</summary>

```python
length = 7384
hours = length // 3600
rest = length % 3600
minutes = rest // 60
seconds = rest % 60
print(hours, minutes, seconds)
```

By hand: 7384 = 2 × 3600 + 184, and 184 = 3 × 60 + 4. So 2 hours, 3 minutes and 4 seconds. Check: 7200 + 180 + 4 = 7384.
</details>

**5. Explain it.** Which of these can a float store exactly: 0.5, 0.2, 0.75, 12.50, 4.80, 64.00? Give the reason, not only the answer.

<details>
<summary>Answer</summary>

Write each as a fraction in its lowest terms. It is exact if the bottom is built only from 2s (and the number is not too long for 53 digits).

0.5 = 1/2, 0.75 = 3/4, 12.50 = 25/2 and 64.00 = 64/1 are exact. 0.2 = 1/5 and 4.80 = 24/5 have a 5 at the bottom, so they are not. This is why a program with float money can pass a test with 12.50 and fail with 4.80.
</details>

**6. Harder.** `a = [1, 2]` and `b = [a, a]`. Then `a.append(3)`. What does `b` show? And if you then write `a = [0]`?

<details>
<summary>Answer</summary>

A list holds references to objects, like labels without names. Both places in `b` lead to the one list that `a` is tied to. After the append, `b` shows [[1, 2, 3], [1, 2, 3]]. The line `a = [0]` only moves the label `a`. The two places in `b` still lead to the old list, so `b` does not change.
</details>

## Check yourself

<details>
<summary>Does <code>b = a</code> ever copy anything?</summary>

No. It ties a second label to the same object, whatever the type.
</details>

<details>
<summary>Why do aliases cause trouble with lists but not with numbers?</summary>

A list can change, and the change is seen through every label. A number cannot change. "Changing" a number always means moving a label to a different object.
</details>

<details>
<summary>When is <code>is</code> the right choice?</summary>

For `None`, and in the rare case where you really want to know whether two names lead to one object.
</details>

<details>
<summary>Why does <code>int(19.99 * 100)</code> lose a cent?</summary>

The float for 19.99 is slightly too small, so the product lies just below 1999, and `int()` cuts off everything behind the point.
</details>

## Summary

- An object has an identity, a type and a value. A name is a label tied to an object.
- Assignment moves a label. It never copies and never changes an object. Methods such as `.append` change the object, and all aliases see it.
- `==` compares values, `is` compares identity. Use `is` for `None`.
- Most decimal fractions have no end in binary, so floats round them. Keep money in whole cents, and use `//` and `%` to split it.

**Next: [1.3 Text](03-text.md).** The amounts in our file are text, "12.50" and not 1250. We learn what text is made of, and turn it into cents without a float.

## Further reading

- [Objects, values and types](https://docs.python.org/3/reference/datamodel.html) in the Python reference. Short and exact.
- [Floating-point arithmetic: issues and limitations](https://docs.python.org/3/tutorial/floatingpoint.html) in the Python tutorial.
- [The `decimal` module](https://docs.python.org/3/library/decimal.html). Rounding rules, and a section of common questions.
