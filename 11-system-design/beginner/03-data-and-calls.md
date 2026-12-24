# 11.3 What It Stores and What It Answers

The new page for the swimming pools survives Monday. At 19:00 two people stand in front of one free place in the lane. Both have a mail that says "see you at seven".

Every machine was up, and every line of code did what it says. The mistake is in the design of one table and one call.

By the end you will be able to:

- write the list of questions that a system must answer, with how often and how fresh
- turn that list into tables and calls
- make sure that two people never get the same last place
- make a call safe to send twice
- say how much data there will be, and what not to store at all

**You need:** lesson [11.2](02-parts-of-a-system.md) and lesson [1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md) (Calling an API that Fails). If you have never used SQL, lessons [3.2](../../03-data-engineering/beginner/02-tables-and-first-queries.md) and [3.6](../../03-data-engineering/beginner/06-writing-and-transactions.md) help. The SQL here is short and explained. **Time:** about 2 hours with the lab.

The code is in [`code/data_lab.py`](../code/data_lab.py). It needs only plain Python, which brings a small database, SQLite, with it. The pools and all numbers are examples.

## 1. From screens to a list of questions

It is tempting to start with the screens: here is a calendar, so we need a calendar table. But screens change often, and what people need to know changes slowly. So first write down **what the system must answer**.

| Question or change | Read or change | How often | How old may it be? | Who may ask |
|---|---|---|---|---|
| Which slots are free this week? | read | 235 a second on Monday at 8:00 | 10 seconds | anyone |
| Book a place | change | 23.5 a second at the same time | must use the true number | a customer, for themselves |
| Cancel a booking | change | not known, ask the city | must use the true number | the customer who booked |
| Show my bookings | read | about once for each booking (guess) | not at all: I have just booked | that customer |
| Who is booked at 19:00? | read | once for each slot, at the door | 1 minute | staff of that pool |
| How full were the pools last month? | read | once a month | a day | the city office |

A **slot** is one hour of one day in one pool.

This is the most useful page of the whole design. The third column shows where the load is, the fourth where you may keep copies, and the last what to protect.

## 2. How often, by hand

Lesson 11.2 borrowed two numbers. Here is where they come from.

Each pool has 14 slots a day, and each slot has 40 places:

$$
12 \text{ pools} \times 14 \text{ slots} \times 7 \text{ days} = 1{,}176 \text{ slots a week}
$$

$$
1{,}176 \times 40 = 47{,}040 \text{ places a week}
$$

Say that 60% of them are booked: 28,224 bookings a week. And say that people look at the page 10 times for each booking: 282,240 views.

But the week opens on Monday at 8:00. If half of everything happens in the first ten minutes, we get 14,112 bookings and 141,120 views in 600 seconds:

$$
14{,}112 / 600 = 23.5 \text{ bookings a second} \qquad 141{,}120 / 600 = 235 \text{ views a second}
$$

The 60%, the 10 and the half are guesses. Mark them.

## 3. From nouns to tables

Underline the nouns in the list that we must remember: slot, customer, booking. Each becomes a table. For each table, answer three things: what is one row, how do we point at it, and what may never happen?

| Table | One row is | Key | Never |
|---|---|---|---|
| `slots` | one hour in one pool, with `places` and `taken` | `id` | `taken` above `places`. Two rows for the same pool and hour |
| `customers` | one person who can log in | `id` | two rows for one mail address |
| `bookings` | one place for one customer in one slot | `id` | the same customer twice in one slot |

A **key** is a column that points at exactly one row. The last column becomes rules in the database. Here is the booking table:

```sql
CREATE TABLE bookings (
    id          INTEGER PRIMARY KEY,
    slot_id     INTEGER NOT NULL REFERENCES slots (id),
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    request_key TEXT NOT NULL UNIQUE,
    UNIQUE (slot_id, customer_id)
);
```

`REFERENCES` means that the slot and the customer must exist. `UNIQUE (slot_id, customer_id)` means that the same pair may not appear twice. Section 5 explains `request_key`.

Why not check these rules in our program? Because next year a second program will write into the same table: an app, an import, a colleague with a script at midnight. Only the database sees all of them. Lesson [3.7](../../03-data-engineering/beginner/07-schema-design.md) teaches the design of tables in full.

## 4. The last place

Now the two people at 19:00. The slot has 40 places, and 39 are taken. The first version of our program did this: read how many are taken, compare with 40, write the new number, send the mail. With two visitors:

| Time | A | B | `taken` in the database |
|---|---|---|---|
| 1 | reads "39 of 40" | | 39 |
| 2 | | reads "39 of 40" | 39 |
| 3 | one is free, so writes 40 and stores the booking | | 40 |
| 4 | | one is free, so writes 40 and stores the booking | 40 |

Two mails, and 41 people for 40 places. Nothing went wrong in any single line. Between B's look and B's write, the world changed, and B did not notice. This is called a **race**: the result depends on who comes first.

There is a quieter kind of damage. Look at the number in the last row. It says 40, and there are 41 bookings. Both wrote "what I read, plus one". If 60 people read "0 taken" at the same moment, all of them write 1. Then `taken` says 1 while 60 people have a booking, and the page goes on offering places.

### The repair

Do not look first and change later. Ask the database to check and change **in one step**:

```sql
UPDATE slots SET taken = taken + 1 WHERE id = ? AND taken < places
```

(The question mark is a gap that the program fills with the number of the slot.)

The database lets only one change at a time touch this row. A comes first, and `taken` goes from 39 to 40. When B's turn comes, the database checks the condition with the number as it is **now**. 40 is not below 40, so nothing changes.

That is not an error. The database only reports how many rows it changed, so our program must look at that number:

- **One row:** the place is ours. Store the booking.
- **No row:** the slot is full.

Taking the place and storing the booking must both happen or both not happen. If the program dies between them, a place is taken by nobody. So we put them into one **transaction**: a group of changes that the database treats as one. `BEGIN` opens it, `COMMIT` makes it final, `ROLLBACK` throws it away.

A transaction around the two writes does not repair the first version, because the look came before it. What saves us is the condition inside the change.

## 5. From questions to calls

A **call** is one request that a client may send to our program. Make one for each line of the list, and name it after the thing it is about:

| Question or change | Call |
|---|---|
| Which slots are free? | `GET /slots?pool=3&week=2027-W02` |
| Book a place | `POST /bookings` |
| Cancel | `DELETE /bookings/17` |
| Show my bookings | `GET /bookings` |
| Who is booked in this slot? | `GET /slots/88/bookings` |

`GET` promises to change nothing. `POST` creates something. For most calls this one line is enough. For the one or two that matter most, write everything down.

**`POST /bookings`**

- **Comes in:** the slot, a request key, and the login of the customer.
- **Goes out:** the number of the booking, the pool and the hour.

| What happened | Status | What the visitor sees |
|---|---|---|
| Booked | `201`, something was created | "Booked: Monday, 19:00" |
| Slot is full | `409`, it does not fit the present state | "This slot has just filled up", and the next free ones |
| Not logged in | `401` | the login page |
| No such slot | `404` | "This slot does not exist" |

The meanings of 201 and 409 are fixed in [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html), the standard for HTTP. For 409 it says that the answer should help the user to see the cause (checked 24 December 2026).

### The answer that got lost

A visitor presses "Book" in a tunnel. The booking is stored, but the answer never reaches the phone. The app sees only silence, and sends again. Now the visitor might get two places, or read "full" although the last place is theirs.

So the app makes a **request key**: a long random text, made **once** for each time somebody presses "Book". Every repeat carries the same key. The table has it as `UNIQUE`, so a second booking with the same key cannot exist. The program finds the first one and gives the same answer again.

In our small table, the rule "one customer, once in a slot" already stops the double booking. But only the key can tell a repeat, which deserves "booked", from a new wish an hour later, which deserves "you already have a place". And if the city allows two places for one customer, only the key is left.

When no row changes, do not answer "full" at once. First look if this customer already has a booking. Otherwise the person who got the last place, and whose answer was lost, is told that they have nothing.

Here is the core of it, without the handling of other errors:

```python
db.execute("BEGIN IMMEDIATE")
try:
    changed = db.execute("UPDATE slots SET taken = taken + 1 "
                         "WHERE id = ? AND taken < places", (slot,)).rowcount
    if changed == 1:
        db.execute("INSERT INTO bookings (slot_id, customer_id, request_key) "
                   "VALUES (?, ?, ?)", (slot, customer, key))
        db.execute("COMMIT")
        return "booked"
    db.execute("ROLLBACK")
except sqlite3.IntegrityError:      # a UNIQUE rule said no
    db.execute("ROLLBACK")          # the place is given back too
return "known" if has_booking(db, slot, customer) else "full"
```

`BEGIN IMMEDIATE` is SQLite's way to say "I am going to write, give me my turn". `rowcount` is the number of changed rows. "known" means that this customer already has a place. To choose between the two messages above, compare the stored key with the new one.

## 6. What a client may never decide

A request is a text from a stranger. Anyone can write one by hand, with any content. So these never come from the request:

- **The price.** Take it from your own table.
- **The customer number.** Take it from the login. If `POST /bookings` accepts "customer 88", anybody can book and cancel for customer 88.
- **"I am staff."** Look it up.

The same holds for `DELETE /bookings/17`. Being logged in is not enough. The program must check that booking 17 belongs to this customer. Lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) goes on from here.

## 7. How big is it, and which store?

$$
28{,}224 \times 52 = 1{,}467{,}648 \text{ bookings a year}
$$

At an example 200 bytes for each, that is 294 MB. It fits on any phone. Choose one ordinary **relational database**, one that keeps tables and speaks SQL. It has the transactions and rules of section 4.

| You have | Then look at |
|---|---|
| Pictures and files | object storage, and keep only the name in the table |
| Search in long texts | a search index ([7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md)) |
| Large reports over years | a warehouse ([3.14](../../03-data-engineering/beginner/14-where-data-lives.md)) |
| More changes than one machine can take, or several regions | the choices in [3.36](../../03-data-engineering/advanced/36-copies-and-choosing-a-database.md) |

## 8. How old may an answer be?

The page with the free places may be 10 seconds old. Then it can say "1 free" when the last place has just gone. Is that a mistake? No, because the page only shows. The booking decides, and it uses the true number.

**Show from the copy, decide from the source.** Lesson [11.6](06-caches.md) builds on it.

"Show my bookings" is different. Somebody who has just booked and sees an empty list will book again. That answer must come from the source.

## 9. What not to store

Each stored field is something to protect, to explain and to delete one day. So ask for each: which line of the list needs it?

- **Date of birth?** The price only asks "adult or child". Store that.
- **A booking from three years ago with a name?** The city wants to know how full the pools were. Keep the count for each slot, and delete the names after a time that the city decides.
- **"It might be useful later"** is not a line in the list.

Lesson [11.18](../intermediate/18-misuse.md) looks at the same question from the side of somebody who wants to misuse the data.

## 10. Where it goes in the design

In the eight parts of lesson 11.1, the list of questions belongs to part 3, the load. The tables and the one or two most important calls belong to part 6, the choice. Half a page is enough for all of it.

## 11. The lab

> Run it yourself: `python code/data_lab.py`

**The two people.** The script plays the table of section 4 in its exact order, first with "look, then take", then in one step. Compare who is told "booked", the number in `taken`, and the rows in `bookings`.

**The rush.** Then 60 people want 40 places at once, each with a connection of their own. You see three numbers for each version: how many were told "booked", what `taken` says, and how many rows there are.

- All three must be equal, and at most 40.
- If `taken` and the rows differ, updates were lost.
- If there are more than 40 rows, the slot was sold too often.

The wrong version pauses for 10 ms between looking and taking, as a program does when it has other work in between. Set `PAUSE` to 0 and run it a few times. If it passes now and then, that is luck and not proof. So such mistakes survive every test on a quiet afternoon.

**The lost answer.** The last line sends the same booking twice, for the last place. The second answer must not be "full".

**Then break it.** In `book_in_one_step`, remove `AND taken < places`. The table has a second guard, `CHECK (taken BETWEEN 0 AND places)`. Is the result still right? The same guard did not stop the wrong version, because there `taken` never went above 40. It was only wrong.

SQLite lets only [one connection write at a time](https://sqlite.org/lang_transaction.html), for the whole file. Postgres makes the second person wait only if both want the same row, and then [checks the condition again](https://www.postgresql.org/docs/current/transaction-iso.html) (both checked 24 December 2026). The same `UPDATE` is safe in both.

## 12. Where it breaks

**The check lives in the program only.** A second program writes to the table and does not have it.

**The table copies the screen.** There is a column for each box on the page, `monday_19`, `monday_20`. The next screen needs a new table.

**A list without a limit.** `GET /bookings` for staff works in the first week. After a year it returns 1,467,648 rows. Every list call needs a largest size and a way to ask for the next page.

**A new key for each try.** The app makes the request key just before sending, also when it repeats. Then every try looks new, and the key protects nothing.

## Exercises

**1. At the door.** Which three questions does the person at the pool door ask, and how old may each answer be? (Answer: who is booked now, is this person booked, and how many are still missing. About a minute is fine for all three.)

**2. A family ticket** takes 3 places at once. Write the condition. Why is `taken < places` wrong here? (Answer: `SET taken = taken + 3 WHERE id = ? AND taken + 3 <= places`. At 39 of 40, the old condition is true, and three people would come in for one place.)

**3. More pools.** 5,000 gyms offer 20 classes a day with 15 bookings each, at 300 bytes. How many rows and how many bytes in a year? (Answer: $5{,}000 \times 20 \times 15 = 1.5$ million a day, so 547.5 million a year and 164 GB. That is still one database. But now it matters how the database finds a row, and old bookings need a plan.)

**4. A bug?** The app says "sold out", and a second later a friend gets a place in the same slot. (Answer: no. Somebody cancelled, or the page was some seconds old. It would be a bug if both had been promised the same last place.)

**5. Harder: cancelling** must free the place. Write the two steps. What happens if the program dies between them, and what if the visitor presses "Cancel" twice? (Answer: delete the booking, and take 1 from `taken`, both in one transaction, so that a crash undoes both. Take 1 away only if a row was really deleted. Otherwise the second press frees a place that nobody left.)

## Check yourself

<details>
<summary>Two people read "39 of 40". Which one step prevents 41 bookings?</summary>

A change that carries its own condition: add one only where `taken` is below `places`. The database checks it at the moment of the change, not with a number that somebody read earlier.
</details>

<details>
<summary>The UPDATE changed no row. Is the slot full?</summary>

Perhaps. It may also be that this customer already got the place and the answer was lost, or that the slot does not exist. Look before you answer.
</details>

<details>
<summary>Why may the calendar be 10 seconds old, and the booking not?</summary>

The calendar only shows. A wrong "1 free" costs one click. The booking decides, and a wrong decision puts two people in one place.
</details>

## Summary

- Start with the questions that the system must answer: how often, how old, and who may ask.
- One table for each thing you must remember. Let the database refuse what must never happen.
- Check and change in one step, look at the number of changed rows, and store the booking in the same transaction.
- Give a call that creates something a request key, made once for each wish.
- Show from the copy, decide from the source. And do not store what no question needs.

**Next: [11.4 Sums on Paper](04-sums-on-paper.md).** We know what the system stores and which calls it answers. Now we take 40 million requests a day and work out machines, storage and money.

## Further reading

All checked 24 December 2026.

- [UPDATE in SQLite](https://sqlite.org/lang_update.html).
- [Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html), PostgreSQL. Read the part on Read Committed.
- [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html), sections 15.3.2 and 15.5.10, for 201 and 409.
