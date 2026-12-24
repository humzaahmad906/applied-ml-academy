# 11.4 Sums on Paper

A team plans a service for 40 million requests a day. They divide by the seconds in a day, get 463 a second, see in a test that one machine handles 200, and rent three. The first morning goes well. At eight in the evening the service stops answering, and it does so again every evening after that.

The division was right, but it answered the wrong question. Here we do the sums that a plan needs, by hand, and find out which of our guesses matters.

By the end you will be able to:

- turn users into requests a second, machines, storage, memory and dollars
- say why a plan for the average fails at the peak
- give a low, a middle and a high answer, and not one false exact number
- name the one input to measure first

**You need:** lesson [11.1](01-from-request-to-design.md). **Time:** about 2 hours with the lab.

The code is in [`code/sums_lab.py`](../code/sums_lab.py). It needs only plain Python. All loads, limits and prices here are examples, not measurements.

## 1. Units, and a few numbers to know by heart

**Powers of ten.** Write big numbers as a small number and a count of zeros. Then multiplying means adding zeros, and dividing means taking them away.

| Name | Size | Storage |
|---|---|---|
| thousand | $10^3$ | KB |
| million | $10^6$ | MB |
| billion | $10^9$ | GB |
| trillion | $10^{12}$ | TB |

So 50 million things of 1 KB are $5 \times 10^7 \times 10^3 = 5 \times 10^{10}$ bytes, which is 50 GB.

**Seconds.** A day has 86,400 seconds. Call it $10^5$ when you need a quick answer: 40 million a day is then about 400 a second. The true figure is 463, so the shortcut is 14% too low. That is fine in a meeting, but not when you order machines. Also worth remembering: **one million a day is about 12 a second.**

**Months.** We use 730 hours, which is a year of 8,760 hours divided by 12.

**Two traps.** Memory is often counted in powers of two. One GiB is $2^{30} = 1.074 \times 10^9$ bytes, [7% more than a GB](https://physics.nist.gov/cuu/Units/binary.html). For a TiB the gap is 10%. And networks are sold in **bits** per second, while files are counted in **bytes**. One byte is 8 bits, so forgetting this makes you wrong by a factor of eight.

Always write the unit next to the number, and cancel units as you would cancel numbers.

## 2. From users to the peak

Our example is a reading app with 2 million users a day. Each makes 20 requests:

$$
2{,}000{,}000 \times 20 = 40{,}000{,}000 \text{ requests a day}
$$

$$
\frac{40{,}000{,}000}{86{,}400} = 463 \text{ requests a second, on average}
$$

But nobody uses an app on average. People sleep at night and read after dinner. The **peak factor** is the busiest rate divided by the average rate.

If you have a log, you can work it out. Take the busiest hour and ask what share of the day it holds. An even day puts $1/24$ in every hour. So

$$
\text{peak factor} = \text{share in the busiest hour} \times 24
$$

If 12.5% of our requests arrive between eight and nine in the evening, the factor is $0.125 \times 24 = 3$. Then

$$
463 \times 3 = 1{,}389 \text{ requests a second at the peak}
$$

Check it the other way: 12.5% of 40 million is 5 million in one hour, and $5{,}000{,}000 / 3{,}600 = 1{,}389$.

If you have no log, say that the factor is a guess. And think about what your factor hides. An hour is long: a message sent to all users at once can fill a single minute. A weekday average hides Sunday. An app for one country has a sharper peak than one for the whole world. A new product has a launch day.

### What happens to the team with three machines?

Three machines at 200 each can answer 600 a second. At the peak 1,389 arrive. The rest wait, and the line grows by

$$
1{,}389 - 600 = 789 \text{ requests every second}
$$

After ten minutes there are 473,000 requests waiting. At 600 a second, clearing them would take 13 minutes even if no new request came. Nobody waits that long. People press the button again, which adds more requests.

So a system that is too small at the peak is not "a bit slow". It falls over.

## 3. How many machines?

One machine passed a test at 200 requests a second. We need 1,389, so $1{,}389 / 200 = 6.9$, and seven machines should do?

No, for two reasons.

**A full machine is a slow machine.** When work arrives at random, waiting time grows sharply as a machine gets close to its limit. Lesson [11.5](05-queues.md) shows why, with a formula. For now we plan to use at most 60% of the tested limit, which is a choice and not a law:

$$
200 \times 0.6 = 120 \text{ requests a second for each machine}
$$

$$
\frac{1{,}389}{120} = 11.6 \rightarrow 12 \text{ machines}
$$

Always round up. There is no 0.6 of a machine, and rounding down eats the room we just made.

**Machines fail, and we also restart them to update them.** So we add a spare: **13 machines**.

Now test the plan, by taking parts away:

| What happened | Machines left | Each gets | Share of its limit |
|---|---|---|---|
| Normal peak | 13 | 107 a second | 53% |
| One lost | 12 | 116 | 58% |
| Three lost | 10 | 139 | 69% |
| Seven lost | 6 | 232 | 116%, falls over |

One spare covers one lost machine. It does not cover a lost building. Cloud providers split a region into zones, which are separate sites. If our 13 machines sit in three zones, one zone holds 4 or 5 of them. To stay below 60% with a whole zone gone, the other two must hold 12 between them. So each zone needs 6, and the total is 18. That is a real choice, with a price, and it belongs in the options table of your design.

### Where does 200 come from?

It must come from a test of **your** service, with real requests, on the machine you will rent. Raise the load in steps until the answers become too slow. The last step that was still fine is the limit. A number from a product page describes somebody else's requests.

A model that writes text needs a different sum, because requests stay on the machine for many seconds and fill its memory. Lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) explains that, and lesson [11.16](../intermediate/16-design-chat-service.md) uses it.

## 4. Money

At an example price of \$1 an hour for one machine:

$$
13 \times \$1 \times 730 = \$9{,}490 \text{ a month}
$$

Eighteen machines in three zones cost \$13,140. So surviving the loss of a zone costs \$3,650 a month. Now somebody can decide if it is worth it.

Divide by the work as well: 40 million a day for about 30.4 days is 1.22 billion requests a month, so one million requests cost about \$7.80. Lesson [11.21](../intermediate/21-unit-cost.md) builds on this number.

**Do we need 13 machines at four in the morning?** No. If the number of machines could follow the load perfectly, we would need $463 / 120 = 3.9$ on average, so 4 and a spare. Five machines all day cost \$3,650. That is the lowest bill that scaling could reach, and a real system stays above it, because new machines need time to start. The sum still helps: we can win at most \$5,840 a month. If the work to build and watch the scaling costs more than that, leave the 13 running. Lesson 9.21 (Scaling up and down) covers how it is done.

Sums on paper rarely tell you what is best. They tell you what **cannot** be worth it.

## 5. Reads, writes and storage

### Reads and writes are not the same load

Say 5% of our requests change something, such as saving an article, and 95% only read.

- Writes: 2 million a day, or 23 a second, and 69 at the peak
- Reads: 38 million a day, or 440 a second, and 1,319 at the peak

Reads are easy to spread. Copy the data to more machines, or keep popular answers in a cache (lesson [11.6](06-caches.md)). Writes are harder. **Every copy must take every write.** With three copies, 69 writes a second become 208 in total. A plan that adds copies to make reads faster makes each write more expensive. So find the share of writes before you choose a database.

### Storage grows until you stop it

We log every request, at 2 KB each:

$$
40{,}000{,}000 \times 2 \text{ KB} = 80 \text{ GB a day}
$$

$$
80 \times 365 = 29.2 \text{ TB a year}
$$

Data that matters is stored more than once. With three copies that is 87.6 TB.

Machines are a rate: if traffic stays the same, the bill stays the same. Storage is a **sum over time**: with the same traffic, the bill grows every month. At an example price of \$0.02 for a GB each month, 87,600 GB cost \$1,752 a month after one year, and twice that after two.

So the question that changes the answer is not "how big is a log line?" but "how long do we keep it?" With 90 days, we hold $80 \times 90 \times 3 = 21.6$ TB, and it never grows beyond that. Check your provider's price, too. If it already includes the copies, do not multiply by three again.

### Memory

Some data must sit in memory, because the disk is too slow. For search by meaning, each item is stored as a list of numbers. With 50 million items, 256 numbers each, at 4 bytes a number:

$$
5 \times 10^7 \times 256 \times 4 = 5.12 \times 10^{10} \text{ bytes} = 51.2 \text{ GB}
$$

A machine with 64 GB seems to be enough. But the search index needs its own space, the system needs some, and when you load a new version you may hold the old and the new one together: 102.4 GB. Storing each number in 1 byte brings one version down to 12.8 GB, with some loss of precision that you must test. Lesson [7.12](../../07-llm-applications/intermediate/12-vector-search.md) covers both the index and the smaller numbers.

### The network

If an answer has 50 KB, the peak sends $1{,}389 \times 50 \text{ KB} = 69$ MB a second. In bits that is 556 million a second. It fits a 1 gigabit connection, but not with much room. With pictures of 500 KB it would not fit at all.

![From users to requests, to the peak, to machines and money, with storage as a second branch](../images/sums-chain.svg)

## 6. How wrong can we be?

"\$9,490 a month" looks exact. It is built on five guesses, so let us be honest about each of them. For every input we write a low, a middle and a high value:

| Input | Low | Middle | High |
|---|---|---|---|
| Users a day | 1 million | 2 million | 4 million |
| Requests for each user | 10 | 20 | 30 |
| Peak factor | 2 | 3 | 5 |
| Requests a second one machine can take | 100 | 200 | 300 |
| Dollars an hour | 0.80 | 1.00 | 1.20 |

Low and high should surprise you a little, but not be impossible.

**All cheap or all expensive.** With every input at its cheap end, we need 3 machines and pay \$1,752. With every input at its expensive end, we need 117 machines and pay \$102,492. The second is 58 times the first. Nobody can plan with that range.

It is also very unlikely, because all five guesses must be wrong in the same direction. Our sum is a chain of multiplications and divisions, so errors multiply. But when guesses are independent, some are too high while others are too low, and they partly cancel.

### Move one input at a time

Here is a more useful question. Keep everything in the middle and move **one** input from low to high. For the users:

- 1 million: the peak is 694, and $694 / 120 = 5.8$, so 6 + 1 = 7 machines, \$5,110
- 4 million: the peak is 2,778, and $2{,}778 / 120 = 23.1$, so 24 + 1 = 25 machines, \$18,250

The bill moves by \$13,140. Do the same for each input:

| Input | Cheapest | Most expensive | Swing |
|---|---|---|---|
| Users a day | \$5,110 | \$18,250 | \$13,140 |
| Requests one machine can take | \$6,570 | \$18,250 | \$11,680 |
| Requests for each user | \$5,110 | \$13,870 | \$8,760 |
| Peak factor | \$6,570 | \$15,330 | \$8,760 |
| Dollars an hour | \$7,592 | \$11,388 | \$3,796 |

The price of a machine is easy to argue about, and it has the smallest swing.

### Which one do we measure first?

Users have the largest swing. But we cannot measure next year's users today. The second, what one machine can take, is nearly as large, and a load test answers it in days. **So we measure that first.** The rule is: take the largest swing among the things you can find out before you must decide.

For the users we do something else. We cannot remove the doubt, so we make it cheap: rent machines by the month and not for three years, and check that going from 13 to 25 needs only more of the same machines.

## 7. The code

Three small functions do the main chain. Other lessons in this course import them.

```python
def peak_rate(per_day, peak_factor):
    return per_day / SECONDS_PER_DAY * peak_factor

def machines(peak, per_machine, target_busy=0.6, spare=1):
    needed = peak / (per_machine * target_busy)
    return math.ceil(round(needed, 9)) + spare

def monthly_cost(count, dollars_per_hour):
    return count * dollars_per_hour * HOURS_PER_MONTH
```

So our plan is one line: `monthly_cost(machines(peak_rate(40e6, 3), 200), 1.0)`.

Why is there a `round` inside `ceil`? Computers store most decimal numbers slightly wrong. Take 176.4 million requests a day, a factor of 3, and machines with a limit of 350 used to 70%. By hand that is $6{,}125 / 245 = 25$ machines exactly. Python gets 25.000000000000004, and `ceil` turns that into 26. Rounding to nine places first prevents it.

`swings` moves one input at a time and sorts the inputs by how much the bill moves:

```python
middle = {name: values[1] for name, values in ranges.items()}
for name, (low, _, high) in ranges.items():
    costs = [plan_cost({**middle, name: value}) for value in (low, high)]
    rows.append((name, min(costs), max(costs)))
```

Taking `min` and `max` of the costs matters. A *low* limit for each machine gives the *high* bill, so the two ends do not always come in the same order.

`sampled_costs` moves everything together. For each of 10,000 made-up plans, it draws every input between low and high, with values near the middle more likely, and works out the bill. The spread of those bills shows how far the errors cancel.

## 8. The lab

> Run it yourself: `python code/sums_lab.py`

**First, check it against your hand sums.** The middle plan and all five swings are in this lesson.

**Then read the range from the random plans.** The script gives three bills: 10%, 50% and 90% of the plans cost at most that much.

- Compare it with the range from \$1,752 to \$102,492. If it is much narrower, the errors cancel, and this is the range to put in your design.
- Look at whether the 50% bill sits above \$9,490. Several of our ranges reach further up than down (users go from 2 million down by 1 and up by 2). In that case the middle plan is too hopeful, although each guess in it looked fair.
- The range is only as honest as the inputs. It also assumes that they are independent. If more users also means more requests from each, both rise together, and the true range is wider.

**Then test the plan to measure first.** Pretend the load test is done: set `per_machine` to (190, 200, 210) and run again. If the range hardly gets narrower, your first measurement would not have changed the decision, and you should pick another one. If it gets clearly narrower, the test is worth its days.

**Last, put in your own system.** Change `RANGES`. The honest part is the low and high column. Ask a colleague to fill it in separately, then compare. Where you differ most is where you know least.

## 9. Saying it to other people

A useful answer has four parts, and it fits in three sentences:

> "About 13 machines and \$9,500 a month, if we have 2 million users. It could be half or double that, mostly because we do not know our users yet and have not tested what one machine can take. We can test the second this week, and I would not sign a long contract before that."

The number, the range, the reason for the range, and the next step.

Do the sum with full numbers, and round once, at the end. "\$9,490" on a slide claims a precision that five guesses cannot give.

At work, these sums live in a shared spreadsheet or a small script next to the design page, with one line for each input and a note of where it came from: measured, looked up, or guessed.

## 10. Where it breaks

**The limit is not where you looked.** You counted web machines, and the database behind them can take 1,000 requests a second. Do the sum for each part that a request passes through. The smallest answer is the limit of the system.

**The average request does not exist.** If 1% of requests take 100 times as long as the others, that 1% is about half of all the work: $1 \times 100$ against $99 \times 1$. Split the load into kinds, and do one sum for each.

**The tested limit was a lucky one.** The test sent the same request again and again, so every answer came from a cache. Real requests differ.

**Growth is missing.** A plan for today is late on the day it is ready. If the load grows by 10% a month, it is 1.77 times as large after six months ($1.1^6$). Say for which date the plan is meant.

**The sum is right and leaves something out.** Test systems, backups, traffic between zones and the people who look after it are not in our \$9,490. Lesson 9.28 (Reading a cloud bill) shows what else appears.

## Exercises

**1. Another app.** 500,000 users make 60 requests each a day. The peak factor is 4, and a machine passed a test at 150 a second. Use 60% and one spare. How many machines, and what do they cost at \$0.50 an hour? (Answer: 30 million a day, 347 a second, 1,389 at the peak. $1{,}389 / 90 = 15.4$, so 16 + 1 = 17. They cost \$6,205 a month.)

**2. Find the peak factor.** In a shop, 20% of the day's orders arrive between noon and one. What is the factor? The busiest minute in that hour gets twice the average of that hour. What is the factor for that minute? (Answer: $0.20 \times 24 = 4.8$. For the minute, 9.6.)

**3. How long to keep it?** A service writes 5 million records of 10 KB a day, in three copies. The disk holds 100 TB. How long can you keep the records? (Answer: 50 GB a day, 150 GB with copies. $100{,}000 / 150 = 666$ days.)

**4. Harder: what is worth measuring?** In section 6, suppose a load test narrows the limit for one machine to between 180 and 220. How large is its swing now, and what should you measure next? (Answer: at 180, $1{,}389 / 108 = 12.9$, so 14 machines and \$10,220. At 220, $1{,}389 / 132 = 10.5$, so 12 machines and \$8,760. The swing falls from \$11,680 to \$1,460. After the users, the largest are now requests for each user and the peak factor. A small trial group or the log of a similar product can tell you about both.)

## Check yourself

<details>
<summary>Why does a service with enough capacity for the average fall over every evening?</summary>

At the peak, more requests arrive than leave. The line grows every second, waits get longer than people accept, and their repeated tries add load.
</details>

<details>
<summary>Traffic is flat. Which bill stays the same and which one grows?</summary>

The machine bill stays the same. The storage bill grows each month, until you delete old data as fast as you write new data.
</details>

<details>
<summary>You double the number of copies of a database. What gets better and what gets worse?</summary>

Reads can be spread over twice as many machines. Each write must now go to twice as many machines, and storage doubles.
</details>

<details>
<summary>The input with the largest swing cannot be measured. What do you do?</summary>

Measure the largest one that you can. For the other, keep the plan easy to change: short contracts, and a design that grows by adding machines.
</details>

## Summary

- Machines follow the peak. Storage follows time. Write the unit next to every number.
- Peak factor is the share in the busiest hour times 24, if you have a log. If not, it is a guess, so call it one.
- Divide the peak by a part of the tested limit, round up, add a spare, then take machines away on paper and see what happens.
- Give a range. Move one input at a time to see which guess the answer depends on.
- Measure first the input with the largest swing that you can really find out.

**Next: [11.5 Why Busy Systems Get Slow](05-queues.md).** We used machines to only 60% and promised a reason. It is a short formula, and it explains why a service at 95% looks efficient to its owner and broken to its users.

## Further reading

- [Introducing Non-Abstract Large System Design](https://sre.google/workbook/non-abstract-design/), from Google's Site Reliability Workbook. A long worked example, from one machine to several data centres.
- [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/), from Google's Site Reliability Engineering book. What overload does, and why to test each part until it breaks.
- [Prefixes for binary multiples](https://physics.nist.gov/cuu/Units/binary.html), NIST. Where GB and GiB differ.
