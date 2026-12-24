# 1.10 Classes, Dataclasses and Type Hints

So far you have used types that others made: `int`, `list`, `Path`. In this lesson you make your own. You will see what an object is in memory, let Python write the dull parts, and use a tool that finds some mistakes before the program runs. You will also learn when *not* to write a class, which is often.

By the end you will be able to:

- write a class and explain what `self` is
- choose between a tuple, a dict, a dataclass and a class with rules
- read and write type hints, including `X | None`
- act as a type checker on a short function
- say why inheriting from `list` is usually a mistake

**You need:** lessons [1.5](05-collections.md), [1.6](06-functions-and-modules.md) and [1.7](07-errors-and-debugging.md). **Time:** about 3 hours with the lab.

The code is in [`code/classes_lab.py`](../code/classes_lab.py).

## 1. The problem

In lesson 1.8, an entry was a tuple: `(day, category, cents, note)`. The rest of the program uses positions:

```python
total = sum(entry[2] for entry in entries)
```

Later you want to record the tax in each purchase, and you put it before the amount: `(day, category, tax, cents, note)`. You update the function that reads the file. You forget the line above.

Take two entries: 12.50 with 0.60 tax, and 4.80 with 0.23 tax. The right total is 1250 + 480 = 1730 cents. The old line now adds the tax: 60 + 23 = 83. There is no error, because tax is a whole number too. Position 2 still exists. It just means something else.

The number 2 carries no meaning. We want to write `entry.cents`, which stays right however many fields we add.

A dict, `entry["cents"]`, would help with that. But nothing says which keys an entry must have, and a spelling mistake when you *write* a key makes a new one without a word.

## 2. A class by hand

A **class** describes a new type. Calling it makes an object of that type, called an **instance**.

```python
class EntryByHand:
    def __init__(self, day, category, cents, note=""):
        self.day = day
        self.category = category
        self.cents = cents
        self.note = note

lunch = EntryByHand("2026-03-02", "food", 480, "lunch")
```

The last line does two things. Python makes a new, empty object. Then it calls `__init__` with that object as the first argument, and your four values after it. Inside, `self` is an ordinary parameter name for "the object we are working on". `self.cents = cents` hangs the label `cents` on the object. Such a label is called an **attribute**.

In memory, think of an instance as two things: a reference to its class, and a dict of its attributes, which `vars(lunch)` shows you.

### Methods are functions with one argument filled in

A function inside a class is called a **method**. Here is a class that collects entries:

```python
class Ledger:
    def __init__(self):
        self._entries = []

    def add(self, entry):
        self._entries.append(entry)
```

If `march = Ledger()`, then these two lines do the same:

```python
march.add(lunch)
Ledger.add(march, lunch)
```

This is the whole secret of `self`. When you write `march.add`, Python looks for the name `add`:

1. In the object `march`. It holds `_entries`, but no `add`.
2. In its class, `Ledger`. There it finds a function.
3. If it is not there, in the classes that `Ledger` is built on (section 7). If nothing is found, you get an `AttributeError`.

When it finds a function in the class, it fills in the object as the first argument. That is why you define `add` with two parameters and call it with one. And it explains a common message, that a function "takes 1 positional argument but 2 were given": somebody forgot to write `self`.

![Two instances hold their own data and share the functions of one class](../images/attribute-lookup.svg)

A thousand ledgers have a thousand lists, but only one copy of `add`.

### The trap: a list that belongs to the class

```python
class SharedLedger:
    entries = []                       # wrong place

    def add(self, entry):
        self.entries.append(entry)
```

`entries = []` runs once, when Python reads the class, and hangs the list on the **class**. Follow `march.add(lunch)`: Python looks for `entries` in `march`, does not find it, and finds the list in the class. Every ledger appends to the same list. It is the shared default argument of lesson 1.6 in a new place.

The rule: what differs per object is made in `__init__`, on `self`. Only fixed values that all objects share belong in the class.

## 3. What Python does not know about your type

Our class works, but three ordinary things go wrong.

- **Printing** shows the name of the class and an address in memory, not the values.
- **Comparing** two entries with the same values gives `False`. Python cannot know what "equal" means for your type, so it asks whether both names point to the same object.
- **Reading** the class does not show what `day` should be. A text? A date?

You repair the first two with special methods. Their names have two underscores on each side, and Python calls them for you: `print` and the debugger use `__repr__`, and `==` uses `__eq__`.

```python
    def __repr__(self):
        return f"EntryByHand({self.day!r}, {self.category!r}, {self.cents!r}, {self.note!r})"

    def __eq__(self, other):
        if not isinstance(other, EntryByHand):
            return NotImplemented
        mine = (self.day, self.category, self.cents, self.note)
        theirs = (other.day, other.category, other.cents, other.note)
        return mine == theirs
```

`NotImplemented` means "I cannot compare with that type". Python then asks the other object, and if neither knows, they are not equal.

Now count the places where the word `note` stands: once as a parameter, twice in the assignment, once in `__repr__`, twice in `__eq__`. If you add a field and forget it in `__eq__`, two different entries count as equal. That is the bug from section 1 again.

## 4. Dataclasses

The list of fields is the only real information. So write only that, and let Python write the methods:

```python
from dataclasses import dataclass
from datetime import date

@dataclass(frozen=True)
class Entry:
    day: date
    category: str
    cents: int
    note: str = ""
```

The line with `@` is a **decorator**: a function that receives the class just defined and gives back a changed one. `dataclass` reads the fields and adds `__init__`, `__repr__` and `__eq__`. The words after the colons are type hints, which section 6 explains. A field without a default cannot come after one that has a default, as with parameters.

**What `frozen=True` does.** Assigning to a field, as in `lunch.cents = 500`, raises `FrozenInstanceError`. To "change" an entry you make a new one: `replace(lunch, cents=500)`, with `replace` from `dataclasses`. Why would you want that?

- **No surprise at a distance.** Lesson 1.2 showed that two names can point to one object. If nobody can change the object, sharing it is safe.
- **It can go into a set, or be a dict key.** Lesson 1.5 explained why a key must not change. A frozen dataclass gets a hash made from its fields. A normal dataclass, and our handwritten class with `__eq__`, cannot be hashed at all.

Frozen is only one level deep. If a field holds a list, that list can still grow.

**Defaults that can change.** `limits: dict = {}` would share one dict between all objects. For lists, dicts and sets, `dataclass` refuses this with a `ValueError`. Instead, give it a function to call for each new object:

```python
from dataclasses import dataclass, field

@dataclass
class Budget:
    name: str
    limits: dict[str, int] = field(default_factory=dict)
```

### Which one should you use?

| Use | When |
|---|---|
| tuple | Two or three values, used right where they are made: `for name, cents in ...` |
| dict | The keys are data, and not known before: totals per category |
| frozen dataclass | A record with known fields. **The usual choice** |
| class with methods | The data must obey a rule while it changes |
| plain function | There is nothing to remember between calls |

The last row deserves attention. A class with `__init__` and one other method is usually a function in disguise. `AmountParser().parse(text)` offers nothing over `parse_amount(text)`. Write a class when several functions share data that must stay consistent.

## 5. A class that guards a rule

Here is such a case. Every amount in a ledger must be above zero. If any part of the program could append to the list, every part would have to know the rule. So we allow one door only:

```python
class Ledger:
    """A collection of entries. Every entry in it has an amount above zero."""

    def __init__(self, entries=()):
        self._entries = []
        for entry in entries:
            self.add(entry)

    def add(self, entry):
        if entry.cents <= 0:
            raise ValueError(f"amount must be more than zero, got {entry.cents}")
        self._entries.append(entry)

    def total(self, category=None):
        return sum(e.cents for e in self._entries if category is None or e.category == category)
```

A sentence that is true after every method call is called an **invariant**. Here it stands in the first line of the class. Check it like a loop in lesson 1.4: it is true for an empty ledger, and `add` either keeps it true or raises before changing anything. So it is always true, and `total` need not check.

**By hand.** Three calls on a new ledger:

| Call | `_entries` holds | `total()` |
|---|---|---|
| `add` groceries, 1250 | 1 entry | 1250 |
| `add` refund, -480 | raises `ValueError`, still 1 entry | 1250 |
| `add` lunch, 480 | 2 entries | 1730 |

The order inside `add` matters: check first, then change. If it appended first and checked afterwards, the bad entry would stay in the list after the error.

`__init__` uses `add` too, so the rule stands in one place. The underscore in `_entries` is a sign for people: "inside use only". Python does not stop you from touching it.

Should the rule live in `Entry` instead? If *no* entry may ever be zero, yes. A dataclass can have a method `__post_init__`, which runs after the fields are set and may raise. Put a rule where it is always true. If a refund is a valid entry that merely does not belong in this ledger, the ledger is the right place.

## 6. Type hints

A **type hint** says what type you mean:

```python
def total_for(entries: list[Entry], category: str) -> int:
    return sum(e.cents for e in entries if e.category == category)
```

After each parameter comes a colon and its type, and `->` gives the type of the result. Common forms:

| Hint | Meaning |
|---|---|
| `int`, `str`, `date`, `Entry` | an object of that type |
| `list[Entry]`, `dict[str, int]` | a collection, and what is in it |
| `Iterable[Entry]` | anything you can loop over: a list, a generator, a file |
| `int \| str` | one or the other |
| `Entry \| None` | an entry, or nothing |
| `Literal["month", "week"]` | exactly one of these values |

`Iterable` comes from `collections.abc`, and `Literal` from `typing`. Prefer `Iterable` for a parameter that you only loop over, so that the caller may pass a generator.

**Python does not check hints when the program runs.** [The documentation says so plainly](https://docs.python.org/3/library/typing.html). `Entry("yesterday", "food", "4.80")` makes an entry with a text for the day and a text for the amount. The error comes later, when somebody adds the amounts. So hints do not protect you from bad files. For data that comes from outside you still need checks that run, as in `parse_amount`.

What are they for, then? A **type checker** is a separate program. It reads your code without running it, follows every path, and reports where the types do not fit. One such tool is `ty`:

> Run it yourself: `uvx ty check code/classes_lab.py`
>
> `uvx` fetches a tool and runs it, without adding it to your project. The file has one planted mistake, in `headline`. Do the next section by hand first, then see whether the tool names the same line.

Lesson 1.22 compares checkers and runs one on every change.

### By hand: be the type checker

```python
def largest(entries: Iterable[Entry]) -> Entry | None:
    best: Entry | None = None                              # line 1
    for entry in entries:                                  # line 2
        if best is None or entry.cents > best.cents:       # line 3
            best = entry                                   # line 4
    return best                                            # line 5

def headline(entries: Iterable[Entry]) -> str:
    winner = largest(entries)                              # line 6
    return f"largest: {winner.category}"                   # line 7
```

For each line, ask which types a name can have *at this point*:

| Line | What we know | Is it allowed? |
|---|---|---|
| 1 | `best` is `None`, and may become an `Entry` | yes |
| 3, left | `best` may be `Entry` or `None` | yes, comparing with `None` is always fine |
| 3, right | `or` goes on only if the left side was false, so `best` is an `Entry` here | yes, `best.cents` exists |
| 4 | `entry` is an `Entry` | yes |
| 5 | `Entry` or `None` | yes, that is what the hint promises |
| 6 | `winner` is an `Entry` or `None` | yes |
| 7 | `winner` may still be `None`, and `None` has no `category` | **no** |

Line 3 shows **narrowing**: a check on one path removes a possibility on that path. Line 7 has no such check. It works in every test with data, and fails on the first empty month. This is the `NoneType` error of lesson 1.7, found without running anything.

The repair forces a decision that the author had missed:

```python
    winner = largest(entries)
    if winner is None:
        return "no spending yet"
    return f"largest: {winner.category}"
```

This is the greatest value of hints. `Entry | None` is a promise that the result may be missing, and the checker makes every caller answer the question "and then what?".

Two warnings. The hint `Any` turns checking off for that value, so use it rarely. And a checker finds types that do not fit, not wrong ideas: adding the tax in place of the amount passes, because both are `int`.

### `Protocol`: say what you need, not what it is (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

A function needs entries from somewhere: a file, a web service, or a fixed list in a test. It cares about one thing only, that the object has a method `entries()`:

```python
from typing import Protocol

class Source(Protocol):
    def entries(self) -> Iterable[Entry]: ...

def total_of(source: Source) -> int:
    return sum(entry.cents for entry in source.entries())
```

Any class with a fitting `entries` method is accepted. It need not mention `Source`. When the program runs, Python only looks for the method, as it always did. The protocol lets the checker look for it too. Lesson 1.35 uses this to keep a mail program out of the rules.

## 7. Inheritance, in one page

`class BadLine(ValueError):` from lesson 1.7 means that `BadLine` **inherits** from `ValueError`. The lookup of section 2 goes on: object, class, then parent class. So the child has everything the parent has, and `isinstance(error, ValueError)` is true. If the child defines a method with the same name, the search stops there, and the child's version is used. Inside it, `super().add(entry)` calls the parent's version.

Inheritance is a promise: *wherever a parent works, the child works too*. For error types that is exactly right. It is tempting elsewhere, because it looks like free code:

```python
class ListLedger(list):
    def add(self, entry):
        if entry.cents <= 0:
            raise ValueError("amount must be more than zero")
        self.append(entry)
```

You get length, loops and sorting for nothing. You also get `append`, `extend`, `insert`, `+=` and assignment to a position. Each of them is a door around your rule. `ledger.extend([refund])` puts the refund in, and `add` is never asked. The invariant is gone.

Our `Ledger` **has** a list. `ListLedger` **is** a list. Having is called **composition**, and it lets you choose what to show. When unsure, use it. Inherit when the child really is a kind of the parent, and when you would accept every method of the parent on it.

## 8. Lab: predict, then look

`classes_lab.py` prints eight numbered results. Before you run it, read `main` and write down what you expect for each, with a reason.

> Run it yourself: `uv run code/classes_lab.py`

| Number | The question | If you were wrong, read |
|---|---|---|
| 1 | Two entries with the same values: equal? identical? | section 3 |
| 2 | How many are in a set made from both? | section 4 |
| 3 | What happens to a frozen entry, and what does `replace` give? | section 4 |
| 4, 5 | One ledger gets an entry. How long is the other one? | section 2 |
| 6 | Which ledger lets a refund in? | sections 5 and 7 |
| 7 | An entry made with wrong types: is there an error? | section 6 |
| 8 | (optional) Can `total_of` use a class that never mentions `Source`? | section 6 |

Then change one thing at a time and predict again. Remove `frozen=True`: which numbers change, and does the program reach its end? Move `entries = []` in `SharedLedger` into an `__init__`: which number changes? A wrong prediction is the useful result here. It shows you which part of your picture of memory needs repair.

## 9. Where this goes wrong

- **Forgetting `self.`** Inside a method, `cents = 5` makes a local name that vanishes at the end. `self.cents = 5` changes the object.
- **A class for everything.** Three small classes that pass data to each other are harder to follow than three functions.
- **Trusting hints on outside data.** They describe what you believe. A file does not read them.
- **Silencing the checker.** `# type: ignore` hides the message, not the mistake. If you must use it, write the reason beside it.

## Exercises

**1. Predict.** What are the three results? Explain with the lookup rule.

```python
class Shop:
    currency = "none"

a, b = Shop(), Shop()
a.currency = "points"
print(a.currency, b.currency, Shop.currency)
```

**2. Change.** Add a method `largest()` to `Ledger` that returns an `Entry` or `None`. Write its hints. Why should it not return 0 for an empty ledger?

**3. Repair.** This class has two mistakes. Find them and say what each one does.

```python
class Counter:
    counts = {}

    def add(name):
        self.counts[name] = self.counts.get(name, 0) + 1
```

**4. Write.** Write a frozen dataclass `Limit` with a category and a number of cents. Making one with zero or fewer cents must raise `ValueError`. Add a method `is_passed(spent)` that says whether `spent` is above the limit.

**5. Be the checker.** Which lines are wrong, and why?

```python
def first_note(notes: dict[str, str], key: str) -> str:
    note = notes.get(key)          # line 1
    if key:
        return note.upper()        # line 2
    return note                    # line 3
```

**6. Design.** A colleague wants `class MonthlyLedger(Ledger)` that refuses entries from other months. Does the child keep the promise of the parent? What would you do?

<details>
<summary>Answers</summary>

**1.** "points", "none", "none". Reading `a.currency` finds the attribute on `a`. Assigning made it there, and did not touch the class. `b` has none of its own, so the lookup goes on to the class. Compare the shared list: `self.entries.append(...)` assigns nothing. It changes the one object that all of them find.

**2.**

```python
    def largest(self) -> Entry | None:
        best: Entry | None = None
        for entry in self._entries:
            if best is None or entry.cents > best.cents:
                best = entry
        return best
```

0 is not an entry, so every caller would need a special case, and `0.category` fails. With `None` in the hint, the checker reminds them.

**3.** `counts` belongs to the class, so all counters share it. And `self` is missing from `add`. `c.add("food")` passes two arguments to a function with one parameter, which is a `TypeError`. Repair: make `self.counts = {}` in `__init__(self)`, and write `def add(self, name)`.

**4.**

```python
@dataclass(frozen=True)
class Limit:
    category: str
    cents: int

    def __post_init__(self) -> None:
        if self.cents <= 0:
            raise ValueError(f"a limit must be more than zero, got {self.cents}")

    def is_passed(self, spent: int) -> bool:
        return spent > self.cents
```

A limit of 5000 is not passed by 5000, and is passed by 5001. `__post_init__` may read a frozen object. It may not assign to it.

**5.** `notes.get(key)` gives `str | None`. Line 2 is wrong: the check was on `key`, and says nothing about `note`. Line 3 is wrong: it may return `None`, and the hint promises `str`. Repair: `if note is None: return ""`, and then `return note.upper()`. Or change the hint to `str | None`, and let the caller decide.

**6.** No. Code that receives a `Ledger` may add any entry above zero. With the child it would suddenly fail. A simpler design is a function that selects one month's entries and gives them to a normal `Ledger`. If the rule must hold over time, write a separate class that *has* a ledger and a month, and does not claim to be a `Ledger`.
</details>

## Check yourself

<details>
<summary>What is self?</summary>

The object on the left of the dot. `march.add(e)` is `Ledger.add(march, e)`.
</details>

<details>
<summary>What do type hints do when the program runs?</summary>

Python does not check them. A separate tool reads them. (`dataclass` reads which fields exist, but it does not check the values.)
</details>

<details>
<summary>When is a class better than a function?</summary>

When data must be remembered between calls and must keep obeying a rule.
</details>

## Summary

- An object holds its own attributes and a reference to its class. A name that is not in the object is looked up in the class, then in the parents.
- Make per-object lists in `__init__`, never in the class.
- A frozen dataclass is the usual choice for a record. You name the fields, and Python writes the rest.
- A class earns its place by guarding a rule. Check first, then change.
- Hints are read by a checker, not by the running program. `X | None` makes every caller think about the missing case.
- Prefer having a list to being a list.

**Next: [1.11 NumPy Arrays and Speed](11-numpy-arrays.md).** Your data has a shape now. Next you will measure real seconds, and put a million numbers into one block. If you want to write software and do not plan to work with data or models, read only the first two sections, on measuring, and then go to lesson 1.13.

## Further reading

- [Python tutorial: Classes](https://docs.python.org/3/tutorial/classes.html). The section on class and instance variables has the shared list again.
- [`dataclasses`](https://docs.python.org/3/library/dataclasses.html). All options, among them `slots` and `kw_only`.
- [`typing`](https://docs.python.org/3/library/typing.html). Look things up here. It is not a text to read from start to end.
