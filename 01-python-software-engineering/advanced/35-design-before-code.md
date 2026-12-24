# 1.35 Design Before Code: Where the Lines Go

A request comes in (an example, like all people and messages in this lesson):

> **Ann:** Ben and I share Spendlog now. Please tell us when we go over a limit.

The obvious change is three lines in the route `add_entry`: add up the month, compare it with the limit, send a mail. It works on the first try.

On Friday the mail server is slow, and each purchase takes two seconds longer. On Monday it is down. The route stores the purchase, fails at the mail and answers 500. Ann sees an error, types the purchase again, and now it is there twice.

Nobody wrote a wrong line. The lines are in the wrong place. This lesson is about finding the right place first, and getting others to agree on it.

By the end you will be able to:

- turn a vague wish into five answers that decide the design
- choose which module knows what, and check it with a test
- choose between work inside a request, after it, and in a second program
- write a design note of one page, with numbers and small steps
- review somebody else's design, with the most harmful point first

**You need:** lessons [1.10](../beginner/10-classes-and-types.md) (`Protocol`), [1.24](../intermediate/24-project-spendlog-package.md) (the package), [1.31](../intermediate/31-protecting-a-service.md) and [1.32](../intermediate/32-a-service-with-a-database.md) (transactions). If you are new to Spendlog, read [the page about it](README.md#spendlog) first. **Time:** about 2.5 hours with the lab.

The code is [`code/design_lab.py`](../code/design_lab.py). It needs only Python. Web pages were checked on 24 December 2026.

## 1. Ask before you draw

"Tell us" can mean many things. Five questions, and the answers that we assume here:

| Ask | Ann says | What it decides |
|---|---|---|
| Who is told? | both of us | two addresses, one message |
| How fast? | within an hour is fine | we may do it later |
| How often? | once per category and month | we must remember what we have said |
| What if it does not arrive? | try again for a day, then forget it | the message must be stored |
| Must the purchase wait for it? | **no** | the mail does not belong in the route |

The second and the last answer decide the design.

Then look at what exists. `core.py` has `over_limits`. The command with `--month` prints what is over, and `GET /totals?month=2026-03` shows it. So the limits are known already. What is missing is somebody who tells.

This also gives the cheapest option: build nothing, and let Ann look at the totals. We reject it, because Ann does not want to have to look. But we write it down.

## 2. What changes together belongs together

Here are two designs.

- **Design A.** The rule and the mail go into the route, in `service.py`.
- **Design B.** The rule goes into `core.py`. The store writes the message as a row beside the entry. A new module `notify.py` sends it.

How do you compare them before they exist? Write down the next wishes that are likely, and count the files that each would touch. Count each wish alone, from the design as first drawn:

| Wish | Files in A | Files in B |
|---|---|---|
| a chat message in place of a mail | service, settings | notify, settings |
| the command names the day of the crossing | core, service, cli | cli |
| a warning at 80% as well | service | core |
| only one message per month and category | service, store | store |
| another language | service | notify |
| **Edits in all** | **9** | **6** |

In the second row, A must first move the rule out of the route, because the command cannot import the service.

Do not trust the sum too much, because you chose the wishes yourself. Look at the pattern: in A, `service.py` is touched by all five wishes. In B, no file is touched by more than two. A file that changes for every reason becomes the old code of lesson 1.37.

**These wishes may never come.** So do not build for them: no chat, no second language, no plug-in system. Use them only to choose where the lines go. That choice costs almost nothing today.

## 3. What does a module hide?

Where should you cut in general? A [paper by David Parnas from 1972](https://doi.org/10.1145/361598.361623) gave the answer that is still used. Do not cut along the steps of the program: read, compute, write. Begin with a list of the decisions that are difficult or likely to change, and let each module **hide** one of them from the others.

| Module | Hides |
|---|---|
| `store`, `db_store` | where the entries are kept, and how |
| `service` | that anybody talks HTTP |
| `notify` | how people are told |
| `settings` | where a limit is written down |
| `core` | nothing. It holds the rules, and everybody may know them |

To hide means that you can change the decision and nobody else notices. In Project 4 the file became a database, and no route changed.

**A test for each module:** can you say in one sentence what it hides, without the word "and"? "It adds entries and sends mails" fails. So does a file `utils.py`. It hides nothing, everybody imports it, and it only grows.

Each line has a cost, because the reader has one more place to look. Three modules of 60 lines that always change together are harder to read than one with 180. If you cannot name what a new module hides, do not make it.

## 4. The direction of the arrows

![Left, the service knows the rule and the mail server. Right, all arrows between our modules point towards the rules](../images/where-the-lines-go.svg)

An arrow means that one module uses another. Now ask which way it may point. **Rules do not know tools.** `core.py` must not import `sqlite3`, `fastapi` or a mail library. Then you can test the rules without any of them, and a new mail library cannot break a rule.

But what if the inner part needs something from outside? There are three ways. Take the first that is enough.

**Return a value.** The rule only says yes or no, and the caller acts on it. This is the whole rule of our feature:

```python
def crossed(before, after, limit):
    return before <= limit < after
```

**Take a function.** `warn_if_over(total, limit, send)` in lesson [1.19](../beginner/19-tests.md) did that.

**Name what you need**, as a `Protocol` from lesson 1.10. This pays when there is more to decide around the call. "Try for a day, then give up" is a rule, and we want to test it without a mail server:

```python
class Mailbox(Protocol):
    def send(self, to: str, text: str) -> None: ...

def deliver(to, text, age_hours, mailbox: Mailbox):
    if age_hours >= 24:
        return "given up"
    try:
        mailbox.send(to, text)
    except OSError:
        return "waiting"
    return "sent"
```

In a test, the mailbox is a class of a few lines that always fails. In the program it is a small class around `smtplib`, whose errors are kinds of `OSError`.

### Let a test hold the lines

A picture is soon out of date. So write the allowed arrows as a table in code:

```python
ALLOWED = {
    "core": set(),
    "settings": {"core"},
    "store": {"core"},
    "client": {"core"},
    "db_store": {"core", "store"},
    "cli": {"core", "settings"},
    "service": {"core", "settings", "store", "db_store"},
}
```

`wrong_arrows` reads the imports with `import_map` from lesson [1.20](../beginner/20-reading-code-you-did-not-write.md) and returns each one that is not in the table. A module that is missing from the table is reported too, so `utils.py` cannot slip in. Run as a test on each pull request, it stops the first wrong import and not the fiftieth. Whoever wants a new arrow must change the table, where a reviewer sees it.

## 5. When is the message sent?

There are three moments:

| Option | Wins when | Loses when |
|---|---|---|
| inside the request | the answer is wrong without it | the other side is slow or down |
| after the answer, in the same process | nobody is hurt if it gets lost | the process restarts |
| later: a row in a table, and a second program that sends it | somebody would miss it | you do not want to look after a second program |

FastAPI has a tool for the second row, `BackgroundTasks`. The next lesson uses it and shows how a restart loses the work. The third is called an **outbox**. We take it, because Ann wants a day of tries, and a day is longer than many processes live.

Could we stay inside the request and be careful? Put a number on it. Say 20 purchases come at the same moment, a mail takes 2 seconds, and it is sent **inside** the transaction of lesson 1.32. Only one writer can hold the lock. The first waits 0 seconds, the second 2, the third 4. The twentieth would wait $19 \times 2 = 38$. But the timeout is 10 seconds. So the first six get through, the sixth after waiting just 10, and the other 14 fail with "database is locked". A slow mail server has stopped people from storing purchases.

Sending *after* the transaction, still in the route, gives the Monday from the beginning.

### Two rows in one transaction

The outbox moves the decision into the store:

```python
connection.execute("BEGIN IMMEDIATE")
before = month_sum(connection, entry.day, entry.category)
insert(connection, entry)
if crossed(before, before + entry.cents, limit):
    connection.execute(
        "INSERT INTO outbox (month, category) VALUES (?, ?) ON CONFLICT DO NOTHING",
        (entry.day.isoformat()[:7], entry.category),
    )
connection.execute("COMMIT")
```

(The rollback and the idempotency key are left out here.) The entry and its message are saved together or not at all. The table has a primary key on month and category, so it cannot hold a second message for the same month. "Once per category and month" is now kept by the database, whoever writes.

`notify.py` runs every ten minutes. It reads the waiting rows, calls `deliver`, and stores the new state. If it stops after sending and before marking, it sends the same message again. For us that is harmless. Section 9 of lesson [3.22](../../03-data-engineering/intermediate/22-incremental-loading-and-cdc.md) shows what to do when it is not.

![The route writes the purchase and the message together, and notify.py reads, sends and marks the message later](../images/outbox.svg)

The dangerous place moved: a stop can now repeat a message, but it can no longer lose one.

**What would change my mind:** if one more table were too much for the message, or if a lost one hurt nobody, I would take `BackgroundTasks`. If five services had to react to a purchase, I would look at a queue (lesson [9.16](../../09-cloud-kubernetes/intermediate/16-queues-and-functions.md)).

## 6. The rule, exactly

"When we go over a limit" sounds clear. Is 40.00 with a limit of 40.00 over? `over_limits` already says no, and two rules in one program must agree. So: `before <= limit < after`.

Food in March with a limit of 4000 cents, by hand:

| Purchase | Before | After | Crossed? |
|---|---|---|---|
| 1250 | 0 | 1250 | no |
| 480 | 1250 | 1730 | no |
| 2130 | 1730 | 3860 | no |
| 640 | 3860 | 4500 | **yes** |
| 300 (new) | 4500 | 4800 | no, it was over before |

With the simpler rule "after is above the limit", the last row and each further purchase would send another message.

**Two purchases at the same time.** The sum is 3860. Ann stores 300 while Ben stores 640.

- *Each reads and writes in one transaction.* If Ann is first: 3860 to 4160 crosses, then 4160 to 4800 does not. If Ben is first: 3860 to 4500 crosses, then 4500 to 4800 does not. One message either way.
- *Both read first.* Both see 3860. Ann works out 4160, Ben 4500, and both cross. Two messages.

So the reading of the sum belongs **inside** the transaction. That is why this part lives in the store and not in the route.

One odd case remains. If the limit is raised from 40 to 60 in the middle of the month, the primary key swallows the second message. That may be right or not, but the note must say it.

## 7. The note

One page, seven headings, written *before* the code, while somebody can still say no.

---

**Tell people when a limit is crossed.** Owner: Cara. Version 1. Decided by: Ann, Ben.

**Request.** Two people share one Spendlog. Both want to know within an hour when a category goes over its limit for the month.

**Not now.** No chat, no warning at 80%, no limits per person. It works only with the database, not with the file. If a limit is raised, there is no second message in that month.

**Numbers.** 4 categories, so at most 4 messages a month and 8 mails. `notify` runs every 10 minutes, so a message is told within about 10 minutes. It tries for 24 hours, so up to 144 times.

**Options.**
- *Build nothing.* The totals show it already. But one must look.
- *Mail in the route.* The least code. A mail server that is down turns stored purchases into errors.
- *After the answer.* A restart loses the message, and we promised a day of tries.
- *A row in the store and a second program.* Chosen. The price is one table and one more program to look after.

**Decision.** `core.crossed` decides. `db_store` writes entry and message in one transaction. `notify` sends. New arrows: `notify` to `core`, `db_store` and `settings`. No others.

**How it can fail, and how we see it.**
- *The mail server is down.* The row waits. `notify` logs each failed try.
- *`notify` does not run at all.* It cannot report that itself. So the service logs a warning when it adds a message and finds an older one that has waited for more than an hour.
- *A message is sent twice.* Possible after a crash. We accept it.

**Slices.** 1. The rule, with tests. 2. The command names the day of the crossing. 3. The store writes the row. 4. `notify` sends.

**Look again if** more than one house uses the service, or somebody must be told within a minute.

---

It says what we will *not* do, so nobody expects it. Each rejected option has its reason, so nobody proposes it again next month. And the second failure is one that you find only if you ask: **who tells us that `notify` is dead?**

Write a note when the work takes more than a few days, when somebody else must agree, or when a step cannot be undone. Lesson [11.25](../../11-system-design/advanced/25-decisions.md) goes further into which decisions need a record. Lesson [11.1](../../11-system-design/beginner/01-from-request-to-design.md) does such a page for a whole system, and [3.35](../../03-data-engineering/advanced/35-from-request-to-data-design.md) for data.

## 8. Slices

One large pull request is hard to review and hard to take back. Cut the work so that each piece can be merged alone, and `main` works after each.

| Slice | What it adds | If the work stops here |
|---|---|---|
| 1 | `crossed` in `core.py`, with tests. Nobody calls it | nothing is broken |
| 2 | the command prints "food over limit since 20 March" | Ann and Ben already have a use for it |
| 3 | the table and the row in the store | rows are written, nobody reads them |
| 4 | `notify` sends them | done |

The order is not by layer. Slice 2 comes early because it shows the rule to Ann on her own data before any mail goes out.

**A trap between 3 and 4.** Say that slice 3 is live for three weeks before slice 4. On the first run, `notify` finds all the old rows. Would it send them all? Look at `deliver` again: it checks the age *before* it sends, so rows older than a day are given up without a mail. With the check after the failed try, Ann and Ben would get three weeks of old news in one minute.

For each slice, also ask how you would go back. Slices 1, 2 and 4 are taken back by the old version. Slice 3 has changed the tables, and the old service must still work with the new table there. It does, because it never looks at `outbox`.

## 9. Reading somebody else's design

Six questions, in this order:

1. Is the problem real, and whose is it?
2. What did they leave out on purpose?
3. Which number carries the decision?
4. What happens on the worst day?
5. Which step cannot be undone?
6. Which part would I cut?

The sixth is easy to forget. Google's [guide for reviewers](https://google.github.io/eng-practices/review/reviewer/looking-for.html) asks them to be especially watchful about over-engineering: solve the problem that is known now, not one that might come.

Then write **one main point first**, and the small ones after it, marked as small. If you send twelve points of equal size, the author repairs the ten easy ones. Ask where you do not know. "What happens to the purchase if the mail fails?" teaches more than "this is wrong".

## 10. The lab

Before each part, write down what you expect.

> Run it yourself: `uv run code/design_lab.py crossing`, then the same with `mail`, `edits` and `arrows`.

| Part | What it does | How to read it |
|---|---|---|
| `crossing` | the table of section 6, and the two purchases at once | one message with transactions. Two when both read the old sum |
| `mail` | 20 writers on a made-up clock, with a mail inside the lock and without | compare with 6 and 14. In the second case nobody should give up |
| `edits` | counts the table of section 2 | look at the file with the most wishes, not only at the sum |
| `arrows` | reads the imports of the real service | any line behind "wrong arrows" breaks the table |

`mail` is a model. It serves the writers in order, and SQLite does not promise that. With a real database about as many would fail, but not the same ones.

Now three changes of your own:

1. In `DESIGNS`, replace the five wishes with five that *you* think likely. Does B still win?
2. Copy the folder `code/project_service/src/spendlog` to another place, under the same name, add `import sqlite3` and `from spendlog.settings import Settings` to its `core.py`, and point `SERVICE` in the script at the copy. Both checks should complain.
3. Write the `ALLOWED` table of a program from your work from memory, and run `wrong_arrows` on it. Each difference is a wrong arrow or a wrong memory.

> Run it yourself: `uv run --with pytest pytest -v code/design_lab.py`

## 11. Where it breaks

- **Layers for their own sake.** An interface with one user, and a folder for each pattern. Every reader pays for them.
- **A design for wishes that never come.** The table of section 2 chooses lines. It is not a list of things to build.
- **A note that is written after the code.** It explains, but nobody can say no any more.
- **Ten pages.** Nobody reads them.
- **Right arrows, wrong behaviour.** `wrong_arrows` sees only imports. A route that waits for a mail through three clean modules still waits.

## Exercises

**1. By hand.** Fun has a limit of 1500 cents. A purchase of 1500 comes, then one of 1. Which one sends the message?

**2. Cut.** For the store, a colleague proposes an `EntryRepositoryInterface`, an `EntryRepositoryFactory` and one class that uses them. What do you ask?

**3. Choose.** Inside the request, after the answer, or a row in a table? (a) A receipt that the law asks for. (b) A counter of page views. (c) A check that the card is valid.

**4. Review.** Write one main point and two small ones on this note:

> **Public API for partners.** Partners want to read our totals. We will add `GET /partner/totals` with the same fields as our internal route. We looked at several ways, and this is the best one. It will be fast enough. If the fields turn out to be wrong, we can always change them later. Slice 1 (three weeks): the route, the keys for partners, the documentation and a page to manage the keys. Slice 2: the launch.

<details>
<summary>Answers</summary>

**1.** The second. From 0 to 1500 is not above 1500. From 1500 to 1501 is.

**2.** Which second store exists, or is planned? If there is none, one class is enough. When the second one comes, a `Protocol` costs four lines, and by then you know what the two have in common.

**3.** (a) A row in a table: somebody would miss it. (b) After the answer: a lost count hurts nobody. (c) Inside the request: without it, the answer is wrong.

**4.** Main point: "We can always change it later" is not true for a public address. Once partners read these fields, each change breaks somebody (lesson 1.36). So the fields need the most thought, and they should not simply copy an internal route. Which three fields does the first partner need? Small points: the other options and their reasons are missing, and "fast enough" needs a number. Also small: three weeks is not a slice. Start with one partner, one key made by hand, and the route.

</details>

## Check yourself

<details>
<summary>Why does the store write the message, and not the route?</summary>

The old sum, the new entry and the message must be one step. Only the transaction in the store can promise that.
</details>

<details>
<summary>What may <code>core.py</code> import from our own modules, and why?</summary>

Nothing. Then the rules can be tested without the web, the database or a mail server, and none of these can break a rule.
</details>

<details>
<summary>Your outbox has no errors in the log, and nobody has had a mail for a month. What do you check?</summary>

Whether the second program runs at all. A dead program logs nothing, so another one must notice how long the oldest message has waited.
</details>

## Summary

- Ask who, how fast, how often, what if it fails, and whether the user must wait. The answers choose the design.
- A module hides one decision that may change. Likely wishes help you choose the lines. They are not a list to build.
- Arrows point towards the rules. A small test keeps them there.
- Work that somebody would miss goes into a table, in the same transaction as its cause.
- One page with numbers, rejected options, failures and slices lets others say no while it is still cheap.

**Next: [1.36 An API That Grows](36-an-api-that-grows.md).** The design is agreed and the lines are drawn. Soon other programs depend on the service, and you have to change it without breaking them.

## Further reading

- [On the Criteria To Be Used in Decomposing Systems into Modules](https://doi.org/10.1145/361598.361623), D. L. Parnas, 1972. Six pages, and most of them are an example.
- [What to look for in a code review](https://google.github.io/eng-practices/review/reviewer/looking-for.html), Google. The parts on design and complexity also work for a note.
- [`typing.Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol) in the Python documentation.
