# 11.1 From a Vague Request to a Design

"We want AI to sort our support tickets." That is the whole request.

This lesson turns that line into one page that people can check and approve. We also write one that says "do not build this".

By the end you will be able to:

- find the decision behind a request, and the number that decides if a system helps or harms
- write numbers that a design must meet, and say what is out of scope
- compare a simple system with a model on the same sums
- tell a decision you can undo from one you cannot, and write the whole design on one page

**You need:** nothing from this course. **Time:** about 2 hours with the exercises.

The company in this lesson is made up. Its numbers are examples.

## 1. Two teams, two systems, one request

Imagine that two teams get this request.

**Team one** reads "sort" as "label". Every night their model gives each ticket a topic, for a report.

**Team two** reads "sort" as "send". Their live service reads each ticket as it arrives and puts it in the queue of one of 12 support teams.

A wrong label in a report changes one bar a little, and a wrong queue makes a customer wait.

Neither team asked the question that separates the two: **what happens after sorting?**

So let us ask it. In our company, 20,000 tickets arrive each day. People called sorters read each one, which takes about 2 minutes, and pass it to one of the 12 teams. The head of support wants the sorters to spend less time on this, and does not want urgent tickets to get lost.

So team two was closer. The output is a decision about where a person's problem goes next.

## 2. Who decides what from the output?

A model's output has no value by itself. Value appears when somebody, or some program, acts on it. So first fill in this sentence:

> When the system says **X**, then **who** does **what**, by **when**, and if X is wrong, **this** happens.

For the tickets: when the system says "billing", the ticket goes to the billing queue with nobody looking first, within a minute. If that is wrong, a billing agent reads it, sees the mistake and sends it back, and a sorter finds the right team. That takes about 10 minutes of work in total, and the customer waits longer.

That sentence gives us most of the design. The system acts by itself. It runs as tickets arrive, but milliseconds do not matter. And a mistake costs 10 minutes.

If nobody can finish the sentence, stop.

For the rest, ask five things in the first meeting:

1. What do people do today, step by step?
2. What will be different on the day after launch?
3. What does each kind of mistake cost?
4. How many, how often, how fast?
5. What have you tried already?

Where an answer is missing, write down what you assumed, and mark it. A wrong assumption on paper gets corrected by a reader. A wrong assumption in your head gets built.

## 3. The number that decides: is it better than by hand?

**By hand today:** 20,000 tickets at 2 minutes each.

$$
20{,}000 \times 2 = 40{,}000 \text{ minutes} = 667 \text{ hours a day}
$$

### With a model that may say "not sure"

Suppose a model sorts 90% of the tickets and passes the other 10% to a person, because it is not sure. Of those it sorts, 5% go to the wrong team, and each takes 10 minutes to repair.

- Sorted by the model: $20{,}000 \times 0.90 = 18{,}000$
- Wrong among those: $18{,}000 \times 0.05 = 900$
- Left for people: $2{,}000$

The work that is left:

$$
900 \times 10 + 2{,}000 \times 2 = 9{,}000 + 4{,}000 = 13{,}000 \text{ minutes}
$$

We saved 27,000 minutes, or 450 hours.

![20,000 tickets: 18,000 sorted by the model, 2,000 left to people, and the minutes each path costs](../images/ticket-paths.svg)

The 900 mistakes cost more than twice as much as the 2,000 tickets that the model refused.

### With a worse model

Now let 25% of the sorted tickets be wrong:

$$
4{,}500 \times 10 + 2{,}000 \times 2 = 45{,}000 + 4{,}000 = 49{,}000 \text{ minutes}
$$

That is **more** than the 40,000 we started with. The model is right three times out of four, and the support team would be better off without it.

### Where is the line?

Take $N$ tickets. The system handles a share $c$ and gets a share $e$ of those wrong. One ticket takes $h$ minutes by hand, and a repair takes $f$ minutes.

- By hand, the work is $N h$.
- With the system, it is $N c\, e f$ for repairs plus $N (1 - c) h$ for what is left.

Subtract the second from the first:

$$
\text{saved} = N h - N c\, e f - N (1 - c) h = N c\,(h - e f)
$$

Check: $18{,}000 \times (2 - 0.05 \times 10) = 27{,}000$, as before.

The formula tells us two separate things.

**The bracket decides the sign.** The system helps only if $h > e f$, so only if

$$
e < \frac{h}{f} = \frac{2}{10} = 20\%
$$

**The share $c$ only sets the size.** Handling more tickets makes a good system better and a bad system worse. It can never turn a harmful system into a useful one.

One warning: real sorters make mistakes too. If they send 5% to the wrong team, each ticket sorted by hand really costs $2 + 0.05 \times 10 = 2.5$ minutes, and the limit for the model moves up to 25%. Measure the people too.

### What "not sure" is worth (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The same idea works for one ticket. If the model thinks a ticket has a chance $p$ of being sent to the wrong place, letting it go costs $p \times 10$ minutes on average, and asking a person costs 2. So the model should decide only when $p$ is below 20%, and otherwise say "not sure".

Try removing that exit. Suppose that on the 2,000 hard tickets the model would be wrong 45% of the time. That is 900 more mistakes, which cost 9,000 minutes, where people would have needed 4,000. The system now "handles 100%" and saves 22,000 minutes, not 27,000.

The rule needs a $p$ that means what it says: of the tickets marked 10%, about one in ten should really be wrong. Lesson 4.12 (Can you trust the probability?) shows how to check that.

## 4. Numbers a design must meet

"Fast, accurate and cheap" cannot be tested. Turn each word into a number, a way to measure it, and a source.

| What | Must meet | How we measure it | Where it comes from |
|---|---|---|---|
| Work saved | at least 300 hours a day | sorting plus repair time, counted for one week before and one after | head of support |
| Wrong queue, all tickets | at most 8% of those sorted | tickets sent back, plus a random sample read by people | our sum: harm starts at 20% |
| Wrong queue, urgent tickets | at most 1 a day | every urgent ticket is checked for its path | head of support |
| Time to sort, for tickets the system sorts | 95 of 100 within 1 minute | time from arrival to queue | assumed, to confirm |

**The average hides the ticket that matters.** Say 1% of tickets are urgent: a customer is locked out, or money has gone missing. That is 200 a day. If 5% of those go wrong as well, 10 urgent tickets a day sit in the wrong queue. The total score would still say 5%. "At most 1 a day" means at most 1 in 200, or 0.5%, ten times stricter. So urgent tickets need a row of their own.

**A limit is not a target.** Below 20% the system stops doing harm. We ask for 8%. Can that reach 300 hours? Yes: if the system handles 90%, it saves $18{,}000 \times (2 - 0.08 \times 10) = 21{,}600$ minutes, or 360 hours.

**Every number has an owner.** If the head of support asked for "1 a day", only they can relax it.

**Say what is out of scope.** List what a reasonable reader might expect and will not get: we do not answer tickets, and we do not change the 12 teams, even if two of them overlap.

## 5. The simplest system that could work

Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) begin with "Don't be afraid to launch a product without machine learning." So start from the cheapest idea.

1. **Change the process.** Could the customer choose a topic in the form? If 70% of tickets came with a choice and 10% of those were wrong, the formula gives $14{,}000 \times (2 - 0.1 \times 10) = 14{,}000$ minutes saved, without any model. It does nothing for tickets that arrive by email.
2. **Write rules.** "Refund" or "invoice" in the subject goes to billing.
3. **Use a model** with a "not sure" exit.
4. **Add a search over old tickets** to help the model.

We do not start at step 4. Each step adds parts that can fail, and we could not say which part earned the gain.

### Rules against a model

Rules fire when they see a known word and stay silent otherwise, so they have their own "not sure". Say our rules cover 40% of the tickets and get 2% of those wrong:

- sorted: 8,000, of which 160 wrong, so 1,600 minutes of repair
- left for people: 12,000, so 24,000 minutes
- saved: $40{,}000 - 25{,}600 = 14{,}400$ minutes, or 240 hours a day

Here are both on the same sums. We assume \$20,000 a month for an engineer and \$20 for an hour of sorting.

| | Keyword rules | Model with "not sure" |
|---|---|---|
| Tickets handled | 40% | 90% |
| Wrong among those | 2% | 5% |
| Saved a day | 240 hours, \$4,800 | 450 hours, \$9,000 |
| To build | 1 person, 1 month: \$20,000 | 3 people, 3 months: \$180,000 |
| Paid back after | 4.2 days | 20 days |
| When a team changes | edit a line | new examples, a new test |

Every accuracy here is a guess until somebody tests it on real tickets. So the table tells us **what to find out**.

Now ask the question that people skip. If the rules already run, what does the model add *on top of them*? 210 hours a day, worth \$4,200, for its \$180,000. That pays back in 43 days. Still good, but more than twice the 20 days in the table, because the rules already took the easy tickets.

There is a trap in the money rows. 450 saved hours are worth \$9,000 only if they turn into something, such as fewer late tickets or people moved to answering. Ask what the freed time is for, and write the answer into the design.

## 6. Doors you can walk back through

Some choices are easy to undo. In a letter to shareholders, Amazon's founder called them [two-way doors](https://www.sec.gov/Archives/edgar/data/1018724/000119312516530910/d168744dex991.htm): if you do not like the other side, you go back. The others are one-way doors. Decide the first kind quickly, with few people, and the second kind slowly and with advice.

| Choice | Door | Why |
|---|---|---|
| Which model we call | two-way | swap it, run the test again |
| Keeping only the label and deleting the text | one-way | deleted text is gone, and so is every future test |
| Sending ticket text to an outside company | one-way | you cannot take back what you sent |
| Letting all sorters go in the first month | one-way | their knowledge leaves with them, and so do your future correct labels |

If switching the model takes two days, do not study the choice for two weeks. If the choice sends private text outside, two weeks are cheap.

The best move is often to **turn a one-way door into a two-way door**. Keep the text for 90 days. Remove names before anything leaves the building. Keep some sorters, and let them check a sample each week. Send 5% of the tickets through the system first, while the old way still runs.

## 7. The eight parts

Every design case in this course has them.

| Part | The question it answers |
|---|---|
| 1. The request, in the client's words | What did they ask for? |
| 2. Questions and assumed answers | What did we not know? |
| 3. Load | How much, how often, how fast? |
| 4. Sums | How many machines, people and dollars? |
| 5. Two options in one table | What else could a sensible person do? |
| 6. The choice | What do we do, and why? |
| 7. The failure plan | What fails, what do users see, who acts? |
| 8. What would change the decision | When are we wrong? |

People usually skip parts 5 and 8.

If the system stores data, part 3 also holds the list of questions that it must answer, and part 6 the tables and calls. Lesson [11.3](03-data-and-calls.md) shows how to write them.

**Two options.** "Our plan, or do nothing and fail" is not a comparison. The second option is real if you can say when *it* wins.

**What would change the decision.** Name a number and who watches it. "If wrong tickets pass 8% for a week, we go back to rules" can be acted on. "We will monitor quality" cannot.

## 8. The whole page

Here is the finished document for the tickets.

---

**Sorting support tickets. Design, version 1.** Owner: the support tools team. Decision needed by: head of support.

**1. Request.** "We want AI to sort our support tickets." Agreed aim: sorters spend less time passing tickets on, and urgent tickets do not get lost. Out of scope: answering tickets, changing the 12 teams, languages other than English.

**2. Questions and answers.** *What happens after sorting?* The ticket enters a team's queue with no check in between. *What does a wrong one cost?* About 10 minutes of work (assumed, to be timed on 50 tickets). *How much is urgent?* About 1% (assumed). *May the text leave the company?* Not decided. Until it is, we test only inside. *What will the freed time be used for?* Answering the oldest tickets.

**3. Load.** 20,000 tickets a day. That is 0.23 a second on average and 0.7 at three times the average. What the system sorts is in a queue within 1 minute.

**4. Sums.** Today: 667 hours a day. The system helps only if fewer than 20% of its choices are wrong. One machine keeps up if it needs less than a second for each ticket. Add one as a spare. At 4 KB each, a year of tickets is 29 GB. The main cost is people's time, not computers.

**5. Options.**

| | A. Rules | B. Rules, then a model that can say "not sure" |
|---|---|---|
| Hours saved a day (example rates, to be tested) | 240 | 450 |
| Cost to build | \$20,000 | \$200,000 in all |
| Ready in | 1 month | 4 months |
| Wins if | the model is wrong too often, or teams change often | many tickets have no clear keyword |

**6. Choice.** Do A now. In the same month, test B on 2,000 old tickets that two sorters have labelled separately. Build B if it is wrong on at most 8% of what it handles and handles at least 80%. Urgent tickets take their own path in both options: a list of urgent words and phrases, chosen to catch too much and not too little, sends them straight to a person.

**7. Failure plan.**

| What fails | What users see | Who acts |
|---|---|---|
| The service is down | Nothing. After 1 minute, tickets go to the sorters as today | Support tools, same day |
| The kind of ticket changes, for example after a price change | More tickets come back | Support tools check when the daily share sent back passes 8% |
| An urgent ticket is missed | A customer waits too long | The lead sorter corrects it, and the case joins our test set |

**8. What would change this.** Repair takes 4 minutes and not 10: then handle more and worry less. Volume falls below 3,000 a day: stay with rules. Customers accept a topic menu in the form: test that before B.

---

Check the limit in part 8. At 3,000 tickets a day, the model adds $210 \times 3{,}000 / 20{,}000 = 31.5$ hours over the rules, or \$630. Paying back \$180,000 then takes 286 working days.

Show the page first to somebody who does the job today. They will find the wrong assumption fastest. And skip the page if the solution is obvious and has no real alternative.

Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows how big the test in part 6 should be. Two sorters label separately because, if they often disagree, no model can score well. Then the real problem is that the 12 teams are not clearly defined.

## 9. When the answer is "do not build"

The next week, the legal department asks: "Can we have the same for our contracts?" Every incoming contract is given one of eight types.

150 contracts arrive a day, a clerk needs 2 minutes each, and a mistake takes 10 minutes to repair. With the same good rates, 90% handled and 5% wrong, we would save:

$$
150 \times 0.9 \times (2 - 0.05 \times 10) = 202.5 \text{ minutes} = 3.4 \text{ hours a day}
$$

At \$20 an hour that is \$67.50 a day. With 250 working days it is about \$16,900 a year. Two people for two months cost \$80,000. It pays back after 4.7 years before upkeep. The page:

> **Sorting contracts. Decision: do not build.**
>
> - **Request:** the same system as for tickets. **Load:** 150 a day, 5 hours of work.
> - **Sums:** saves at most about \$16,900 a year, costs \$80,000 before upkeep.
> - **Instead:** add a "contract type" menu to the upload form. The sender knows the type. One day of work.
> - **We would look again if:** volume passes 1,000 a day, or if a wrong type starts to cost far more than 10 minutes, for example a missed legal deadline.

At 1,000 a day the saving would be \$450 a day, and \$80,000 would come back in 178 working days. A refusal with a sum and a better idea is easier to accept than "we have no time".

## 10. Where this breaks

**The page becomes a ritual.** It is filled in after the decision was made, and option B is one that nobody could want. Ask: which sentence on this page could have stopped us?

**Minutes are not everything.** Some mistakes cannot be added up like that: a customer in danger, a broken law, private data in the wrong hands. Give them a limit of their own, as we did for urgent tickets.

**People change when the system arrives.** Teams that receive wrong tickets may stop sending them back, and then your measured error falls while the real one rises. That is why the table in section 4 also asks for a random sample.

## Exercises

**1. Find the line.** Sorting by hand takes 1 minute and a repair takes 4. Of 10,000 tickets a day, a system handles 80% and gets 10% of those wrong. Which share of mistakes is the limit, and how much work does it save? (Answer: $1/4 = 25\%$. It saves $8{,}000 \times (1 - 0.1 \times 4) = 4{,}800$ minutes, or 80 hours a day.)

**2. Which setting?** The same model can run in two ways, on our 20,000 tickets. Setting X handles 95% with 8% wrong. Setting Y handles 70% with 2% wrong. Which is better if a repair takes 10 minutes, and which if it takes 4? (Answer: at 10 minutes, X saves $19{,}000 \times 1.2 = 22{,}800$ and Y saves $14{,}000 \times 1.8 = 25{,}200$, so Y. At 4 minutes, X saves $19{,}000 \times 1.68 = 31{,}920$ and Y saves $14{,}000 \times 1.92 = 26{,}880$, so X. The cost of a mistake chose the setting.)

**3. Write the page.** A sales manager asks for "an AI that writes my weekly sales report". One analyst needs 90 minutes for it each week. Write the page, with a decision. (Answer: 90 minutes a week is 78 hours a year, or \$1,560 at \$20 an hour. Ask who reads the report and what they do with it. Then most likely: do not build. Save the database query and fill a template. It would change if 50 managers each needed their own.)

## Check yourself

<details>
<summary>A system handles 95% of the cases, and people still lose time. How?</summary>

Its mistakes cost more than they save. If the share of wrong answers is above the time by hand divided by the time to repair, each extra case it handles makes things worse.
</details>

<details>
<summary>The rules already run. The model saves 450 hours a day. What do you compare its cost with?</summary>

With the 210 hours it adds on top of the rules, and only if those hours become something useful.
</details>

## Summary

- Ask what happens after the output. Who does what, by when, and what if it is wrong?
- A system that acts for people saves $N c\,(h - e f)$. The bracket says if it helps. The share it handles only says how much.
- Give each goal a number, a way to measure it and an owner. Rare and serious cases get a row of their own.
- Start with the simplest system, and ask what the next step adds on top of it.
- Be quick with choices you can undo.
- Eight parts, one page, a real second option. Sometimes the page says no.

**Next: [11.2 The Parts of a System](02-parts-of-a-system.md).** The page says what the system must do. Next we look at what it is made of, and why each part should have to earn its place.

## Further reading

- [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), Google. Start with the first three.
- [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/), Malte Ubl. Also on when not to write one.
- [Amazon's 2015 letter to shareholders](https://www.sec.gov/Archives/edgar/data/1018724/000119312516530910/d168744dex991.htm). Two kinds of doors.
