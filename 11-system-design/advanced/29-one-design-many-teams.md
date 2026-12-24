# 11.29 One Design, Many Teams

An online shop wants to show a delivery day on every product page, and to keep it. Six teams have a part in this: stock, warehouse, delivery forecast, product page, checkout and support. The teams agree on the calls between them, and start. For almost three months, every team reports green.

In week 12 the parts are joined, and the page shows the wrong day for nearly every product. For the warehouse, "date" is the day on which a parcel leaves. For the page, it is the day on which it arrives. Both teams built what was agreed. Both are done.

The mistake sits between the parts. Looking there is the job of the person who leads the design.

By the end you will be able to:

- cut a large design so that most teams do not need to talk to each other
- write a contract that says what a value means, not only its type
- share one promise out between teams, so that each has a number of its own
- find the longest path through a plan, and say which work is worth making faster
- join unfinished parts early, and work out when that pays

**You need:** lessons [11.23](../intermediate/23-reading-failures.md) (the ten questions) and [11.25](25-decisions.md) (decision records). Lesson [3.24](../../03-data-engineering/intermediate/24-data-quality-and-contracts.md) on data contracts helps. **Time:** about 2.5 hours.

The code is in [`code/many_teams_lab.py`](../code/many_teams_lab.py), in plain Python. The shop is the invented one of lessons [11.12](../intermediate/12-design-product-search.md) and [11.22](../intermediate/22-migrations.md). Its teams and numbers are examples too.

## 1. What you decide, and what you leave alone

| You decide | The teams decide |
|---|---|
| The cut: which part does what, and who owns it | How their part works inside |
| The contracts between the parts | Their language, their tables, their tests |
| The order of the work, and when parts are joined | How they plan their own weeks |
| The few rules that hold for everybody | Everything that no rule mentions |

You decide the left side *with* the teams. But if two of them cannot agree, the answer has to come from you.

There is a simple test. **If a team must ask you before it changes its own code, you cut badly.** Either the border is in the wrong place, or the contract says too little.

## 2. Where to cut

If everybody had to talk to everybody, $n$ teams would have $n(n-1)/2$ pairs. Six teams have $6 \times 5 / 2 = 15$. Eight have 28. So a good cut is one in which most pairs have nothing to say to each other. Here are two ways to cut the delivery day.

**Cut A: everyone works it out.** The page asks stock and the warehouse, and calculates the day. So does checkout, and so does the support screen. There are three users and two sources, which makes $3 \times 2 = 6$ borders just for this one number, and the rule for public holidays exists three times. When the rule changes, three teams must release on the same day. Until then, the page says Friday and checkout says Saturday.

**Cut B: one part owns the answer.** The forecast team asks stock and the warehouse. Everybody else asks the forecast.

| Border | What passes | Owner |
|---|---|---|
| Stock to forecast | How many pieces are free, and where | Stock |
| Warehouse to forecast | The day on which an order placed now would leave | Warehouse |
| Forecast to page | The delivery day | Forecast |
| Forecast to checkout | The delivery day for this basket and this address | Forecast |
| Checkout to warehouse | The order, with the day that we promised | Checkout |
| Checkout to support | The same order, with the same day | Checkout |

These are six borders out of 15 pairs, for the whole design. A new holiday rule is one release by one team. Cut B has a price. If the forecast is down, page and checkout have no day. We choose B all the same, because we can plan for a missing answer (section 3). Different answers go straight to the customer.

Two rules led us there. **What changes together stays together:** the holiday rule and the carrier's times belong in one part. **Each fact has one home:** the stock team knows what is in stock, and everybody else asks.

The second rule finds a trap in our own design. The page shows an *estimate*, which may change every hour. When the customer pays, it becomes a *promise*, which may not change at all. These are two facts: the forecast owns the estimate, and checkout stores the promise with the order. If support asked the forecast again, it would read a new estimate to a customer who holds an old promise.

**Look at who talks before you draw.** Systems tend to copy the way people talk to each other (Conway's law, lesson [11.31](31-influence.md)). If the warehouse and forecast teams have never met, an arrow in your picture will not change that. Bring the two leads together first.

## 3. A contract is more than fields

The opening failure had a contract. It said this:

```json
{"product": "integer", "postcode": "string", "date": "date"}
```

Every answer passes a test of these types. The word "date" hid the question *of what?*

For each border, write six things in addition to the fields. Here is the one between the forecast and its users, in full:

> **Contract: delivery day.** Owner: forecast team. Users: page, checkout.
>
> **Meaning.** `delivery_day` is the last day on which we expect the parcel at the customer's door, as a calendar day at the customer's address. We choose it so that at least 95 of 100 parcels arrive on that day or earlier.
>
> **Example.** Ordered on Thursday at 15:00. The warehouse sends orders made after 14:00 on the next day, so the parcel leaves on Friday. The carrier needs one day. The answer is **Saturday**. It is not Friday, and not "2 days".
>
> **How old it may be.** On the page, up to 15 minutes. In checkout it is asked for again, and that answer is stored with the order.
>
> **If it is not known.** `delivery_day` is empty and `reason` is filled in. The page then shows no day. Nobody replaces it with a guess such as "in 3 days".
>
> **How fast.** 99 of 100 answers within 100 ms. After 200 ms the user of the call stops waiting and treats the answer as not known.
>
> **At night.** The forecast team is on call. If it does not react within 15 minutes, page and checkout go on without a day, and nobody else is woken up.
>
> **A change** is announced four weeks ahead in the channel for this border. A new field is a small change. A new *meaning* is never a change to an old field: it gets a new name.

Look at the example. "Leaves on Friday, arrives on Saturday" would have shown the warehouse lead at once that their "date" is a different one. **Choose the example so that each possible misunderstanding gives a different answer.** Names help as well: `leaves_on` at the warehouse border, `delivery_day` at this one, and `date` nowhere.

### Let the user write the test

The owner of a border tests what the owner had in mind, and that was the problem. So turn it round. The *user* of a border writes down what they rely on, as a test. The *owner* runs that test before every release. The page team would write: "for an order on Thursday at 15:00, in the example above, `delivery_day` is Saturday" and "for an unknown postcode, the day is empty and there is a reason".

This follows an idea that Ian Robinson described in 2006 as [consumer-driven contracts](https://martinfowler.com/articles/consumerDrivenContracts.html): the owner's obligations are built from what its users really need. It has a limit: if the page team never thought of public holidays, no test will. Lesson [1.36](../../01-python-software-engineering/advanced/36-an-api-that-grows.md) shows how to change a call without breaking its users.

## 4. One promise, shared out

The shop promises: *95 of 100 parcels arrive by the day shown*. If "all of us" are responsible for it, nobody is. The promise allows 5 late parcels in 100, so share them out like a budget:

| Cause of a late parcel | May cause, of 100 | Who owns the number |
|---|---|---|
| The piece was not there, although stock said so | 1.5 | Stock |
| The parcel left later than `leaves_on` | 1.5 | Warehouse |
| The carrier took longer than planned | 2.0 | Forecast, which plans the carrier's time |
| **Together** | **5.0** | The lead of the design |

Now each team has a number that it can measure alone. To add the three numbers, each late parcel must have one main cause. Real parcels can have two, so this is a simplification. Write a rule next to the table, for example: the first border that was crossed late counts.

**What if the shares do not fit?** Suppose last year's records show that the carrier alone is late for 4 of 100. Then $1.5 + 1.5 + 4 = 7$, and we would keep the promise for 93. There are three honest ways out:

1. **Ask the others for more.** Stock and the warehouse would have 1 left between them, a third of what they have now.
2. **Show a later day.** Plan one more day for the carrier, and many of its late parcels become punctual ones. The price is that a later day may lose orders.
3. **Promise less.** Say 93, if the business can live with it.

Keeping the 95 and hoping is not on the list. Choose with whoever owns the business result, and write a decision record.

## 5. The order of the work

There are seven pieces of work. The contracts come first and take 2 weeks. Then four teams work side by side: stock 6 weeks, forecast 8, page 3, checkout 4. Then the parts are joined in 2 weeks, and tried in one region for 3. (The warehouse hands over data that it already has, and support learns the new screen during the trial, so neither has a piece of its own.)

![Seven pieces of work. The longest path is contracts, forecast, join, trial: 15 weeks](../images/work-graph.svg)

All the work together is $2 + 6 + 8 + 3 + 4 + 2 + 3 = 28$ weeks. But four pieces overlap, so the project takes as long as its **longest path**, also called the critical path:

$$
2 + 8 + 2 + 3 = 15 \text{ weeks}
$$

A piece that is not on this path has **slack**: time it can lose without moving the end. Stock has $8 - 6 = 2$ weeks, checkout 4, the page 5.

Now three people offer help:

- **"We can build the page in 1 week, not 3."** The project still takes 15 weeks.
- **"With one more engineer, the forecast takes 6 weeks, not 8."** The project takes 13. This is worth paying for.
- **"With three more, it takes 4."** The project still takes 13, because now stock is the longest at 6: $2 + 6 + 2 + 3$.

Before you ask for more people, ask whether they shorten the longest path, and when another path takes over.

The core of the calculation is short. Each task starts when the last thing it waits for has ended, and must be listed below it:

```python
def longest_path(tasks, weeks):
    end, before = {}, {}
    for name, (_, waits_for) in tasks.items():
        before[name] = max(waits_for, key=lambda w: end[w], default=None)
        end[name] = weeks[name] + (end[before[name]] if waits_for else 0)
    name = max(end, key=end.get)
    length, path = end[name], []
    while name is not None:                 # walk back along the reasons for waiting
        path.append(name)
        name = before[name]
    return length, path[::-1]
```

### Why the plan is optimistic by its shape

The join waits for *all four* teams. Suppose each one keeps its own date with a chance of 80%, and that they are independent. Then all four keep their dates in

$$
0.8^4 = 0.41, \text{ so } 41\% \text{ of cases}
$$

Every lead can honestly say "probably on time", and somebody is still likely to be late. For this plan, 41% is too dark, because the page can be five weeks late and hurt nobody. The lab below draws the weeks at random and respects the slack.

## 6. Join early

The surprise came in week 12 because the plan put it there. Do it differently. After the contracts, each team first delivers its *border*, with a **fixed answer** behind it. The forecast service answers "Saturday" to every question. Stock says "3 pieces" for every product. This takes a team up to two weeks, and by the end of week 4 the parts are joined. Every answer is silly, and every connection is real. Then each team replaces its fixed answer with the real one, and the joined system runs every day.

At this first join, somebody looks at the page and asks: "Is Saturday the day it leaves or the day it arrives?" How much work was done before that question came up?

| First join | Work done before, in team-weeks |
|---|---|
| End of week 4 | $2 + 4 \times 2 = 10$ |
| After all parts are finished, end of week 10 | $2 + 6 + 8 + 3 + 4 = 23$ |

Not all of the 13 extra weeks are lost, but somebody must find out which are.

**It is not free.** Suppose the fixed answers cost every team one extra week. The forecast is on the longest path, so the plan grows from 15 to 16 weeks. Say that a wrong meaning found in week 12 would cost 4 weeks of repair, and one found in week 4 almost nothing. Then the early join pays if the chance $p$ of such a mistake satisfies

$$
p \times 4 > 1 \quad\Rightarrow\quad p > 25\%
$$

With six borders between teams that have never worked together, we take the early join. Two teams that share a room and have done this before may decide differently.

### The largest doubt first

The early join tests the borders, not the idea. The largest doubt here is: *can anyone forecast the day well enough to keep 95 of 100?*

You can test this alone. Take last month's parcels. For each one, use only what was known when the order was placed, let a rough forecast name a day, and compare it with the day of arrival. Write the pass mark first (lesson [11.25](25-decisions.md)). For example: "With days that are on average no more than one day later than the carrier's own, 95 of 100 arrive in time. If the rough version reaches 90, we go on. Below that, we stop and talk about the promise."

So each step of the plan answers the largest question that is still open. The weeks are those of the plan with the early join, 16 in all:

| Step | Question | If the answer is no |
|---|---|---|
| Week 2: old parcels | Can the day be forecast at all? | Change the promise, before four teams build |
| Week 4: fixed answers | Do the parts mean the same thing? | Repair a contract |
| Week 13: real answers | Is it fast enough, and right? | Repair one part |
| Week 16: one region | Do we keep the promise with real customers? | Show a later day, or stop |

One public [career framework](https://dropbox.github.io/dbx-career-framework/ic6_principal_software_engineer.html) lists this at its principal level, as "designing an appropriately staged validation plan".

## 7. Few rules for all

Lesson [11.28](28-platforms.md) gave the test for a rule that binds everybody: *what breaks for other people if a team ignores this?* For our design, five rules pass:

1. **One id for a parcel**, created by checkout and carried by everyone.
2. **Moments are stored in UTC. Calendar days are days at the customer's address.** Without this, an order at midnight has two dates.
3. **One shape for errors**, with "not known" and "try again" as different answers.
4. **One trace id passes through all calls**, so that a slow page can be followed to the slow part (lesson [9.25](../../09-cloud-kubernetes/intermediate/25-logs-metrics-traces.md)).
5. **One way to announce a change**, with the same four weeks.

Everything else is free. "All teams use the same language" does not pass, because nobody across the border can tell. A team that needs an exception writes a short decision record: which rule, why, and until when.

Do not start by building a shared platform for the five rules. Six teams would wait for it. Whether it pays is a separate sum, also in lesson 11.28.

## 8. Stay in the picture without sitting in every meeting

"Green" in our story meant "my part goes well". It was true, and useless. **Ask for the state of each border**, on one page:

| Border | Agreed | Fixed answer | Real answer | Tested by its user |
|---|---|---|---|---|
| Stock to forecast | yes | yes | no | no |
| Warehouse to forecast | yes | yes | no | no |
| Forecast to page | yes | yes | no | no |
| Forecast to checkout | yes | yes | no | no |
| Checkout to warehouse | yes | **no** | no | no |
| Checkout to support | **no** | no | no | no |

This example is from the end of week 4. No team would call itself red, but two borders are not joined, and you know whom to call today.

Three habits are enough.

**Thirty minutes a week, about borders only,** with one person from each team.

**Decide within two days.** When two teams disagree about a border, both have to stop or guess. Say that each has five people, and that half of their work waits. At \$5,217 for a working week, one week of waiting costs $2 \times 5 \times 0.5 \times 5{,}217 = \$26{,}085$. Many border questions cost less than that to change later. So listen, decide, and write down the reason. Take longer only if going back would be expensive.

**One review after the first join.** Walk through the ten questions of lesson [11.23](../intermediate/23-reading-failures.md) with all six teams. Question 9 asks whether each fallback has been tried. So try it: switch the forecast off, and see whether the page really shows no day.

## 9. The lab

In the lab, every task gets a low, a likely and a high value, and the project is played 5,000 times.

> Run it yourself: `python code/many_teams_lab.py`

The script checks the hand sums of this lesson and then shows three things. The low and high values are invented, so look at the shape and not at the exact shares.

**How often is the project done by a certain week?** Look at week 15 first. Two things push the end back: the high values lie further from the likely ones than the low values do, and the join waits for the slowest team. Then look at the week that holds in 8 of 10 runs. That is a date you can offer to a director.

**How often is each task on the longest path?** Every path passes through contracts, join and trial, so look at the four in the middle. If one of them leads nearly every time, protect that team first. If two share the first place, there is no single task to speed up.

**What does one more week do?** The script makes one task a week longer and plays everything again. Near a full week, the task sets the end date. Near zero, its slack absorbs the week. Compare the forecast with the page.

Then put a plan of your own into `TASKS`. Ask the people who do the work for the high value, with this question: "It took this long. What happened?"

## 10. Where it breaks

**The architect draws, and leaves.** In week 6 two teams find a gap, and close it in different ways.

**One big day.** All parts go live together, for all customers. Start with one region, and give each part its own switch (lesson [11.22](../intermediate/22-migrations.md)).

**A border that nobody owns.** The parcel comes back because the address was wrong. Is that checkout, the warehouse or support? Go through the design once with the bad cases (returned, cancelled, half delivered), and write an owner next to each.

**The lead writes the hardest part.** Then nobody watches the borders. Choose one of the two jobs.

## Exercises

**1. Pairs.** Seven teams work on a design. How many pairs are there? You cut so that each team has a border with two others at most. How many borders are there at most? (Answer: $7 \times 6 / 2 = 21$ pairs. At most $7 \times 2 / 2 = 7$ borders, because each border belongs to two teams.)

**2. Where does the engineer go?** The forecast needs 8 weeks and stock 6. You get one more engineer, who saves 2 weeks wherever they go. Where do you send them? And where does the next one go? (Answer: to the forecast, and the project takes 13 weeks. Now both need 6. One more engineer on either of them alone saves nothing, because the other still takes 6.)

**3. Write the meaning.** A contract says `in_stock: 3`. Write the meaning, how old it may be, and what comes when it is not known. (Answer, for example: the number of pieces that can be sold now, without the ones that somebody has put into a basket in the last 15 minutes. At most 60 seconds old. If not known, the value is empty, not 0, and the page shows no number. A 0 would say "sold out".)

**4. The director asks.** Three teams must finish before the launch. Each says that it will be on time with a chance of 90%, and they are independent. What do you tell the director? (Answer: all three are on time in $0.9^3 = 73\%$ of cases, so about one time in four the date slips. Offer a later date with its chance, or an early join, so that bad news comes while there is still time.)

**5. Harder.** The warehouse cannot say at which hour a parcel leaves, only on which day. The contract asked for the hour. Do you change the contract, the promise or the cut? (Answer: first ask who uses the hour. If only the forecast does, to tell early orders from late ones, change the contract to the day, and let the forecast plan one more day for late orders. The promise "95 of 100" then stays true, and some customers see a later day. The cut stays.)

## Check yourself

<details>
<summary>Every team reports green. What do you ask?</summary>

The state of each border: is it agreed, does it give a fixed answer, does it give the real one, and has its user tested it?
</details>

<details>
<summary>What does a contract need besides names and types?</summary>

The meaning in one sentence with an example, how old a value may be, what comes when it is not known, how fast the answer is, who is called at night, and how a change is announced.
</details>

<details>
<summary>A team offers to finish two weeks early. When does that help the project?</summary>

Only if its work is on the longest path, and only until another path becomes the longest.
</details>

## Summary

- You decide the cut, the contracts, the order and a few shared rules. The teams decide the rest.
- Cut so that most pairs of teams have nothing to discuss, and give each fact one home.
- A contract says what a value means, with an example in which a misunderstanding would give a different answer.
- Share one promise out as numbers that add up. If they do not fit, change the promise and not the arithmetic.
- Only the longest path moves the end date. Test the largest doubt first, and join the parts early.

**Next: [11.30 Writing a Strategy](30-strategy.md).** You can lead one large design. When the same kind of question keeps coming back in all of them, you need a document that settles many at once.

## Further reading

All pages were opened on 24 December 2026.

- Ian Robinson, [*Consumer-Driven Contracts*](https://martinfowler.com/articles/consumerDrivenContracts.html) (2006). The first half, on why owners need to know what their users rely on, is still useful.
- Melvin Conway, [*How Do Committees Invent?*](https://www.melconway.com/Home/Committees_Paper.html) (1968). The original of Conway's law. Read what it says about two groups who must agree on an interface.
