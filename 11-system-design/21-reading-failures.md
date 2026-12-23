# 11.21 Learning from other people's failures

Some of the most useful documents in our field describe something going wrong. A company explains why its service was down, or an investigator explains why somebody died. The lesson was expensive, and reading it is free. Most people read these reports as stories. This lesson teaches you to leave with a question that you can ask about your own system next week.

By the end you will be able to:

- say what a failure report proves, and what it does not
- name the check that would have caught the failure, and say what that check costs
- size the damage of a bad change before it happens
- run a design review with ten questions, and write findings that somebody will act on

**You need:** lesson [11.5](05-when-parts-fail.md) for timeouts and fallbacks, and [7.19](../07-llm-applications/19-did-it-get-better.md) for ranges. **Time:** about 2 hours.

## 1. The problem

A team reads that a large network went down because a file was too big. Somebody says:

> "They crashed on a file? We would have caught that in code review."

The team's own service loads a list of blocked words every five minutes, on every machine at once, and nobody knows what it does with an empty list.

The team made three mistakes:

1. **They judged with the ending in hand.** Once you know which line failed, it looks obvious.
2. **They kept the detail and lost the pattern.** "File too big" does not apply to them. "A file we make ourselves goes everywhere at once, and nobody checks it" does.
3. **They stopped at the first cause.** Serious failures usually need several things to go wrong together.

## 2. How to read a report

Read the original, and write down five things:

1. **Timeline.** When did the cause appear, when was it noticed, when was it understood, and when did it end?
2. **What the report proves.** Only what it states, with evidence.
3. **What it does not prove.** Gaps, guesses, and claims that others added later. Ask who wrote it. A company that reports on itself knows the most, and it also chooses what to say.
4. **The check that would have caught it**, and what that check costs.
5. **The question** for your own designs. It must make sense to somebody who has never heard of the case.

The gaps in the timeline tell you where to spend money. Slow to notice: better alarms. Slow to understand: better tools for finding causes. Slow to end: a faster way back.

We will do this for four reports. The facts come from the linked originals, read on 23 December 2026. Sums and opinions of our own are marked.

## 3. Cloudflare, 18 November 2025: our own file

Cloudflare carries traffic for many websites. One part of its software uses a machine learning model to score how likely a request is to come from a bot. The model reads a **feature file**, a list of the inputs it uses. A new version is made every five minutes and sent to the whole network ([Cloudflare's report](https://blog.cloudflare.com/18-november-2025-outage/)).

| Time (UTC) | What happened |
|---|---|
| 11:05 | A change to database permissions goes out |
| 11:28 | First errors on customer traffic |
| 11:31 | An automated test notices |
| 14:24 | The team stops new feature files |
| 14:30 | A good file is everywhere, and most traffic flows again |

**What went wrong.** After the change, a database query returned some columns twice, because it never said which database it meant. The feature file grew. The software had a fixed limit of 200 features, far above the 60 or so in use. The larger file went over the limit, and the program stopped with an error it did not handle.

**Read the gaps.** From first error to first alarm: 3 minutes. From first alarm to stopping the bad file: 173 minutes. Understanding was slow, and the report says why. The database was being changed piece by piece, so some files were good and some were bad. The service failed, recovered and failed again, which looked like an attack.

**What it proves.** A file made inside the company was trusted in a way that a customer's file would not have been. The report's first repair says so: treat such files like input from users.

**What it does not prove.**

- That the limit was a mistake. It protected memory.
- That "the file doubled" is the whole story. Twice 60 is 120, which is below 200. The report says that the bad file had more than 200 features, and does not walk through the count. When a sum does not close, write that down.

**A detail worth more than the headline.** Two versions of the software were in use. The new one returned errors. The old one kept running and gave every request a bot score of zero, so customers who blocked bots by score also blocked real people. One failed loudly, and the other was quietly wrong. Decide in advance which you want.

**The check.** Before a new file is used, compare it with the last good one: number of rows, repeated names, size. If it differs too much, keep the old file and raise an alarm. The cost: now and then a large change is correct, and somebody has to approve it by hand.

> **Question 1.** Which files do we make ourselves and load without checking?  
> **Question 2.** When this part gets bad input, does it stop, use the last good version, or give a wrong answer quietly?

### By hand: everywhere at once, or 1% first

This is our own sum, with example numbers. You have 1,000 machines, and a bad file is noticed after 10 minutes.

- **Sent everywhere:** $1{,}000 \times 10 = 10{,}000$ machine-minutes of failure.
- **Sent to 1% first, with a wait of 10 minutes:** $10 \times 10 = 100$ machine-minutes.

The damage is 100 times smaller. Now the costs:

- **Every good file arrives 10 minutes late.** Cloudflare's report stresses that this file must go out fast, to answer new attacks. So check the content of every file, and keep the slow start for changes that can wait.
- **The wait must be longer than the time to notice.** If you notice after 10 minutes and wait only 5, the file has gone everywhere before the alarm. You save only about half: $10 \times 5 + 1{,}000 \times 5 = 5{,}050$ machine-minutes.
- **It only works for faults that show.** A crash on 1% of machines is easy to see. A slightly worse answer on 1% of machines is not.

## 4. Anthropic, August and September 2025: slightly worse answers

Three faults in the serving system made the answers of some Claude models worse for some users, for several weeks ([the company's report](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)). Nothing was down.

| Date | What happened |
|---|---|
| 5 August | Fault 1: some short requests go to servers set up for very long ones. About 0.8% of requests to one model |
| 25 and 26 August | Faults 2 and 3 arrive: a wrong setting on one type of chip, and new code that woke up an old compiler bug |
| 29 August | A routine change in how load is spread sends more requests to the wrong servers |
| 31 August | Worst hour of fault 1: 16% of requests to that model |
| 2 to 12 September | Fixes and returns to older versions |
| 18 September | The fix for fault 1 has reached the last platform |

**Read the gaps.** The first fault came on 5 August, and its fix went out from 4 September: 30 days. Early complaints looked like normal variation.

**What it proves.** The company's own tests did not show what users were reporting. Small groups of servers got changes first, as good practice asks, and that was not enough. The three faults overlapped, with different signs on different hardware.

Fault 3 holds a second lesson. The team had removed an earlier workaround, because it believed that the cause was fixed. The workaround had also been hiding a deeper bug.

**What it does not prove.** The report gives the share of requests that were hit, but not how much worse the answers were. So nobody can work out the total loss.

### By hand: why nobody saw it

Our own sum again. Suppose 0.8% of requests are hit, and that a hit request fails 50 points more often. The 50 is a guess for the example. The average falls by

$$
0.008 \times 50 = 0.4 \text{ points}
$$

Now take a test with 1,000 questions, of which 80% are normally right. Its 95% range is

$$
\pm 1.96 \sqrt{\frac{0.8 \times 0.2}{1{,}000}} = \pm 2.5 \text{ points}
$$

A fall of 0.4 disappears in that. To bring the range down to 0.4 points, you would need $0.16 \times (1.96 / 0.004)^2 \approx 38{,}400$ questions.

Splitting is much cheaper. If you score each group of servers by itself, the bad group shows a fall of 50 points, not 0.4. A hundred questions are enough to see that.

**The check.** Run a small fixed set of questions all the time against the live service, and report it for each server group, hardware type and version. The cost is the price of those requests, and keeping the list of groups up to date. Lesson [7.27](../07-llm-applications/27-keeping-it-healthy.md) covers alarms on quality.

> **Question 3.** If 1% of requests got much worse, which number would move, and who would see it?  
> **Question 4.** We are removing a part. What else did it protect us from?  
> **Question 5.** Which changes of the last month touch the same requests, and can we undo each one alone?

## 5. Zillow Offers, 2021: a prediction with money behind it

Zillow, an American property website, bought homes, repaired them and sold them again. The price it offered depended on a forecast of what the home would sell for months later. On 2 November 2021, it announced that it would close this business ([quarterly results](https://www.sec.gov/Archives/edgar/data/1617640/000161764021000085/q32021991.htm), [letter to shareholders](https://www.sec.gov/Archives/edgar/data/1617640/000161764021000085/exhibit993.htm)).

| Date | What happened |
|---|---|
| July to September 2021 | It buys 9,680 homes. More sellers than expected say yes. At the end it owns 9,790 |
| 2 November | It writes down the value of its homes by about $304 million, announces the end of the business, and expects to cut about 25% of its staff |
| End of the year | The write-down for 2021 is $407.9 million ([annual report](https://www.sec.gov/Archives/edgar/data/1617640/000161764022000013/z-20211231.htm)) |

A **write-down** means: we now expect to get less for these homes than our books said. Divided by the homes it owned, it is $304 million / 9,790, or about $31,000 for each home. The division is ours.

You may read elsewhere that the write-down for that quarter was more than $500 million. The company's filings say $304 million, and give a separate figure for losses it *expected* in the next quarter. Go to the original for numbers that everybody repeats.

**What it proves.** The company bought homes for more than it later expected to sell them for. It named the reason: forecasting prices was far less predictable than it had thought, with errors in both directions, and growing further was too risky.

**What it does not prove.** That "the algorithm failed". The filings do not show how the forecast, the rules on top of it and the people who approved prices each contributed.

### By hand: why errors that cancel still cost you money

Suppose 100 homes are each worth $300,000. Your offers are wrong by $10,000, too high for 50 homes and too low for the other 50. The average error is zero.

Sellers can compare. All 50 with a high offer say yes, and only 10 with a low offer do. The average error on the homes that you *bought* is

$$
\frac{50 \times 10{,}000 - 10 \times 10{,}000}{60} \approx +\$6{,}700
$$

You overpay, although your forecast is right on average, because the other side chooses your mistakes. The filings do not say how large this effect was for Zillow, but it gives a useful alarm: **if more people than expected accept your price, suspect the price.**

**The check.** Measure the forecast only on accepted deals. Set a limit on how much you own at once, and lower it when errors grow. The cost is slower growth, because the limit also stops you in good months.

> **Question 6.** How much can we lose between a wrong decision and the day we find out?  
> **Question 7.** Who gains when the model is wrong, and can they choose when to use it?

## 6. Uber's test car, Tempe, 2018: every layer relied on the next

On 18 March 2018, a test car driven by Uber's software hit and killed a woman who was walking across a road with a bicycle, away from any crosswalk. A person sat behind the wheel to take over if needed. The American safety board investigated ([NTSB report HAR-19/03](https://www.ntsb.gov/investigations/AccidentReports/Reports/HAR1903.pdf)). Outsiders wrote this report, unlike the other three.

| Seconds before impact | What the car's records show (pages 15 and 16) |
|---|---|
| 5.6 | First detected, and classified as a vehicle |
| 5.2 to 1.5 | The class changes many times: other, vehicle, bicycle, other |
| 1.2 | The system sees that a crash is about to happen, and holds back braking for one second |
| 0.2 | The second ends. A sound warns the person at the wheel, and a gentle slowdown is planned |
| 0.02 | The person takes the wheel |

**What went wrong in the software.** Each time the class changed, the system dropped the history of where the object had been. Without a history, it often treated the object as standing still. It never classified her as a pedestrian, and the design did not expect people to cross outside a crosswalk.

**What happened to the layers behind it:**

- The car maker's own emergency braking was switched off while Uber's software drove, among other reasons because the two radars could disturb each other.
- The software held back hard braking for one second, to avoid braking for false alarms. If a crash could no longer be prevented, it was not designed to brake hard just to make it less severe.
- Some months earlier, the crew had been cut from two people to one.
- The last layer was that one person, who was looking away from the road for much of the trip. The first warning sound came 0.2 seconds before the impact.

Each decision had a reason. Together, they left one layer: human attention.

**What it proves.** The board names the probable cause: the person at the wheel failed to watch the road, distracted by a phone. It then lists what contributed, including the company's weak assessment of risk and its poor oversight of the people in the cars.

**What it does not prove.** "The software killed her" is not the board's finding, and "it was only the driver" is not either. Nor is it certain that the car maker's braking would have saved her. In a simulation by that car maker, it avoided the crash in 17 of 20 variations, and the simulation assumed perfect sensors (pages 21 and 22).

**The check.** Before anyone switches off a layer, write down what it catches and what will catch that from now on. Replay old recordings and count how often an object loses its history. Test whether the person responds, and how fast. All of this costs time on every change.

> **Question 8.** What does the system do with something that it cannot classify?  
> **Question 9.** For each fallback: is it switched on today, and does it work when the main part is confused?  
> **Question 10.** If a person is the last layer, what do they see, how many seconds do they have, and who checks that they can do it?

## 7. Using the questions: a worked review

We now ask all ten questions about a different design: the live order check from lesson [11.20](20-migrations.md). An invented shop scores each order as it arrives, and decides whether to ship it, hold it, or ask for proof of address. A list of risky address codes is rebuilt every hour and loaded by all 40 machines. If the scoring service does not answer, orders are shipped. Held orders go to a team of six people.

| Question | Result | Finding |
|---|---|---|
| 1. Unchecked files | **Problem** | The address list is loaded without a check. An empty list means that no address is risky |
| 2. Bad input | **Problem** | A broken line is skipped silently. Nobody would know |
| 3. 1% much worse | **Problem** | Only the total share of holds is watched. A fault in one country would not show |
| 4. Removed part | Fine | The old night job stays on until the move is finished |
| 5. Overlapping changes | Fine | One change at a time during the move, and each has its own switch |
| 6. Loss before we know | **Accepted risk** | Stolen orders show up after weeks. Head of operations signs for $20,000 a week |
| 7. Who gains | **Problem** | A thief can place small orders until one passes. Nobody counts attempts |
| 8. Cannot classify | Fine | A customer with no history gets "ask" |
| 9. Fallback | **Problem** | "Ship everything" was never tried. During an outage, it is an open door |
| 10. Person as last layer | **Problem** | Six people can check 480 orders a day. On a sale day the design sends them 900 |

Nobody can act on the word "Problem". A finding says what can happen, how bad it is, what to do, and who does it by when. Here are two:

> **Finding A (questions 1 and 2). Must be done before launch.**  
> *What can happen:* a failed job writes an empty address list, and all 40 machines load it. No address counts as risky, and no alarm goes off.  
> *How bad:* up to an hour of unchecked orders for each bad file. At 300 orders an hour, of which 2% have a risky address, about 6 orders an hour ship that should have been held.  
> *What to do:* if the length changes by more than 20%, keep the last good list and send an alarm. Two days of work.  
> *Owner:* engineer for the scoring service. *Date:* 12 March.

> **Finding B (question 10). Must be done before the first sale day.**  
> *What can happen:* 900 held orders meet a team that can check 480, and people start to click "ship" without looking.  
> *How bad:* $900 - 480 = 420$ late orders a day, and a last layer that checks nothing.  
> *What to do:* on busy days, hold only the 480 orders with the highest risk times value.  
> *Owner:* head of the checking team. *Date:* 2 April.

The damage in finding A is small, and the repair is still worth it, because it takes only two days. If it took two months, the honest answer would be "accepted risk", signed by somebody who may accept it.

## 8. Where this breaks

**1. The checklist becomes a form.** After a year, people write "fine" ten times and go home. Ask for evidence with each "fine": a test, a graph, a date when the fallback was last tried. Add a question after each failure of your own.

**2. Only large failures become public.** Your most likely ones are smaller. Read your own incident notes first. Lesson 10.24 (The bad Monday) is about those.

**3. Blame closes mouths.** Ask what made the mistake easy to make, not who made it.

**4. One case is not a rate.** Four reports show what *can* happen. They say nothing about how often.

## Exercises

**1. What would you see?** 2% of requests go to a broken server group, and there answers are right 40 points less often. By how much does the average fall? Can a test with 1,000 questions, 80% right, see it? (Answer: by $0.02 \times 40 = 0.8$ points. The range is ± 2.5 points, so no. Score each server group by itself.)

**2. They choose your mistakes.** You offer loans at a price that is wrong by $200, too cheap for 100 people and too expensive for 100. 80 of the first group accept, and 20 of the second. What is your average error on the loans you made? (Answer: $(80 \times 200 - 20 \times 200) / 100 = \$120$ too cheap for each loan.)

**3. Harder.** Choose a public report that is not in this lesson, and write one page with the five parts from section 2. Then ask your question about a system that you work on, and write one finding with a damage sum, an owner and a date. (No fixed answer. Test it: does the question still make sense without the company's name?)

## Check yourself

<details>
<summary>Why did a small release to a few servers not catch the faults in section 4?</summary>

A small release shows faults that are visible in the numbers you watch. These faults made some answers worse, and the tests in use did not show it.
</details>

<details>
<summary>What must a review finding contain?</summary>

What can happen, how bad it would be (with a sum), what to do, and an owner with a date. Or a signature from someone who may accept the risk.
</details>

## Summary

- Read the original report, and write down the timeline, what it proves, what it does not, the check with its cost, and a question for your own designs.
- Check your own files like strangers' files, and send changes to a few machines first.
- Small faults vanish in an average, so score each group by itself.
- A forecast can be right on average and still lose money, because others choose when to accept it.
- A fallback counts only if it is switched on, tested, and independent of the part that failed.

**Next: [11.22 Choosing problems and recording decisions](22-decisions.md).** You cannot fix everything on your list. We look at how to choose, and how to write a decision down.

## Further reading

The originals are linked in sections 3 to 6. Read at least one in full.

- [A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues), above all the part on why detection was difficult.
- [NTSB report HAR-19/03](https://www.ntsb.gov/investigations/AccidentReports/Reports/HAR1903.pdf). Start with the summary.
