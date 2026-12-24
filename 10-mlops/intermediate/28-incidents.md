# 10.28 The Bad Monday

Wednesday, 5 October 2011, 09:00. The account team calls: "Why is one of our best customers on the list?" Somebody remembers that a new model went live two weeks ago, and moves the alias back. The list is made again from the older model. It looks just as strange. At 09:40 the team is asked to stop calling.

The model was never the fault. Since 19 September the prices had arrived in pence. Every version of the model read the same wrong number.

This lesson is about the hour after something breaks, and the week after that hour. (The shop is real. The fault, the calls and the times are our example.)

By the end you will be able to:

- stop the damage before you know the cause
- find out which of four things changed, with a test and not by guessing
- choose what to send when today's list cannot be trusted
- work out which past lists, features and labels a fault has touched
- prove that you can restore the model, with a clock running
- write a review that makes the next incident shorter

**You need:** lessons [10.12](12-when-a-run-fails-halfway.md) (backfills), [10.17](17-the-registry.md) (the registry) and [10.26](26-alarms.md) (alarms). **Time:** about 2 hours with the lab.

The code is in [`code/incident_lab.py`](../code/incident_lab.py). It has only been tried on an invented shop, so this lesson reports no results.

## 1. What the clock says

Write the times down first. They show where the harm came from.

| When | What |
|---|---|
| Mon 19 September, 00:00 | the fault starts |
| Mon 26 September, 00:40 | first wrong list goes out |
| Mon 3 October, 00:40 | second wrong list goes out |
| Wed 5 October, 09:00 | somebody notices |
| Wed 5 October, 09:40 | the calls stop |

The list of 19 September is clean, because a snapshot uses only orders from *before* that midnight. So two lists are wrong, and up to $2 \times 100 = 200$ calls were made from them. "Up to", because many names may have been right anyway.

Now two durations:

- **Time to notice:** from 19 September 00:00 to 5 October 09:00 is 16 days and 9 hours.
- **Time to contain:** from 09:00 to 09:40 is 40 minutes.

Suppose you train the team to act twice as fast. You save 20 minutes. Suppose the data check of lesson 10.6 or the price alarm of 10.26 had held the first list. Then no wrong list goes out at all. Here, nearly all the harm was in the noticing. Do this sum before you decide what to improve.

## 2. Stop the damage first

Look at the 40 minutes again. The team used them to *repair* something, and the calls went on. The first action should have been one sentence: "Please stop calling until 11:00."

Google's guide to incidents puts it in [one line](https://sre.google/sre-book/managing-incidents/): "Stop the bleeding, restore service, and preserve the evidence for root-causing." In that order.

**Stop.** Choose the action that you can take back. A pause of two hours costs little. A call that was made cannot be unmade (lesson [10.22](22-canary.md)). You do not need to know the cause in order to pause.

**Keep the evidence.** Before anybody runs the job again, copy the export, the list and the log lines of that day to a safe place. A rerun that overwrites the wrong list also destroys the only proof of what the team saw.

**Give out three jobs.** One person decides. One person looks for the cause. One person writes down the times and talks to the account team. The person in the logs should not also be answering "is it fixed yet?" every five minutes.

## 3. What changed?

It worked before, so something changed. There are only four places:

| Suspect | Where to look | Can you go back? |
|---|---|---|
| **Data** | the checks at the door, the raw lines of the week | not by moving an alias |
| **Code** | the commit in the run record ([10.7](../beginner/07-project-rebuild.md)) | yes, the previous release |
| **Model** | the history of the registry | yes, `undo` |
| **World** | the same weeks last year, the news, the shop's own plans | no |

The most tempting suspect is the thing that changed most recently *and that you know about*. In our story that was the model. But a coincidence in time is only a reason to test.

### Swap one thing at a time

You have two releases, the champion and the previous one. You also have two sets of rows: today's, and those of the last good Monday, which are in the prediction log ([10.23](23-the-prediction-log.md)). That makes four combinations, and you can compute all of them in minutes without sending anything.

**By hand.** Follow one customer. They bought for £120 before the fault. Then they returned one item of £15, and the return arrived as 1,500. The true `spend_90d` is $120 - 15 = 105$. The system computes $120 - 1500 = -1380$. The difference is 1,485 "pounds".

Take a simple logistic model where one pound adds 0.004 to the log-odds (lesson 4.5, Logistic regression). An older version uses 0.003. Say both give this customer 60% on correct data, which is a log-odds of $\ln(0.6/0.4) = 0.405$. (All example values.)

- Champion: $0.405 - 0.004 \times 1485 = -5.535$, a chance of 0.4%.
- Previous: $0.405 - 0.003 \times 1485 = -4.050$, a chance of 1.7%.

| | Rows of the last good Monday | Today's rows |
|---|---|---|
| **Champion** | 60% | 0.4% |
| **Previous release** | 60% | 1.7% |

Read the table like this:

- **The columns differ and the rows do not:** the input is the cause. Going back to an old model is useless. This is our case, and both versions put a good customer among the lowest 100.
- **The rows differ and the columns do not:** the release is the cause. Go back.
- **Only one cell is strange:** the two need each other. For example, the new release handles a missing country badly, and today a country is missing. Going back helps at once, and you still have two things to repair.
- **Nothing is strange:** then perhaps the list is right, and the world changed. Or you have not yet found the right question.

Notice *who* was harmed. Buyers in the broken weeks look rich, and drop off the list. Customers with a *return* in those weeks look terrible, and go onto it. So a complaint about one customer can be the first good clue.

## 4. What do you send today?

The account team wants a list now. There are five possible answers, and none is always right:

| Stand-in | Good when | Not when |
|---|---|---|
| Previous release | the data is fine and a release is new | the data is broken |
| Baseline (recency only) | the fault does not touch `days_since_order` | orders or customer numbers are missing |
| Last good list | it is recent | it is old, or was itself made from bad data |
| Today's list | the harm of a wrong name is small, and you say so | the action cannot be taken back |
| No list | nothing above can be trusted | the pause itself does harm |

**Work out what each one reads.** For pence, the baseline is safe: it never looks at a price. When customer numbers are missing, it is not. A French customer who ordered yesterday has an order without a number, so for us they have been silent for weeks.

**Check that "last good" was good.** On 5 October the obvious choice is last week's list. It is from 26 September, and it is broken too. The last good list is that of 19 September, 16 days old. If you use such a list, take out everybody who has ordered since then. That is possible even now, because an order in pence is still an order.

Decide this on a calm day and write it as code. Then nobody has to argue at 09:05:

```python
def first_move(data_ok, new_release, baseline_ok, days_since_good_list):
    if data_ok:
        return "list from the previous release" if new_release else "today's list, and ask what changed in the world"
    if baseline_ok:
        return "baseline list"
    if days_since_good_list <= 14:
        return "last good list, without the customers who ordered since"
    return "no list"
```

The 14 days are our choice. The order of the questions matters more. **Data comes first**, because if the data is broken, the question about the release has no useful answer.

What if you cannot tell yet whether the data is fine? Treat it as broken.

## 5. Repair, in this order

The calls are paused, and a stand-in is out. Now there is time.

**1. Fix the source.** The export sends pounds again. Say this happens on 5 October at 12:00.

**2. Repair the stored lines.** Many teams stop after step 1, and the fault lives on. Our features look back 90 days. A line of 5 October is still inside the window on Monday 2 January. So every list until then, 15 Mondays from 26 September on, would read some broken prices.

Correct exactly the lines from 19 September 00:00 to 5 October 12:00, chosen by their *time*. Do not correct "all prices above £50". That also changes real, expensive items and misses cheap ones in pence.

Never change the file in place. If somebody runs the correction twice, prices are 100 times too *low*. Read the original by its key ([10.5](../beginner/05-data-versions.md)), write a corrected copy with a new key, and note both. Then a second run gives the same result.

**3. Compute again.** Rebuild the snapshots of the touched Mondays, as a backfill (10.12). A corrected list is a new thing with its own name, and somebody decides whether it is sent. The log keeps the list that was really sent.

**4. Protect the next training.** Which rows may the next model learn from? Look in both directions:

- **Features look back 90 days.** Without step 2, all snapshots from 26 September on are damaged.
- **Labels look forward 30 days.** For pence they are safe, because the label asks *whether* somebody bought and not for how much. For missing customer numbers they are not: a purchase without a number is counted as "did not buy". Then the snapshot of 22 August is already damaged, four weeks *before* the fault, because its label window ends on 21 September.

The lab's `touched` lists both kinds of Mondays.

**5. Send the normal list again,** after the checks have passed on the repaired data. Watch the next Monday by hand.

### Do you tell anyone outside?

Ask three questions. Did somebody outside receive something wrong? Did it cost them money, a right or a fair decision? Can they do something about it only if they know? Here, a loyal customer got a friendly call too many. If the same model had refused credit, all three answers would be yes, and the decision would belong to people outside your team. Write down who decides this *before* you need them (lesson [10.32](../advanced/32-the-model-record.md)).

## 6. The experiment: one fault, five lists

**What is compared.** The list of Monday 3 October, made in different ways while a fault runs since 19 September: by the champion, by a previous model (trained only on Mondays up to 27 December 2010), by the baseline, and the last good list without the customers who ordered since.

**On which data.** The live weeks, once for each fault of `break_orders`. All faults are injected.

**The scores.** *Wrong names* counts the customers who would not be on the list if the same recipe had read clean data. It measures the damage of the fault, and nothing else. *Bought again* is the share of the list that returned within 30 days, taken from the clean orders. For our purpose lower is better, because we want to call people who would stay away.

> Run it yourself: `python code/incident_lab.py lists` (add `--toy` to try the code on invented orders first)

How to read it:

- **Wrong names stay high when you go back to the previous model.** That is the opening of this lesson, in numbers. The rollback did not reach the cause.
- **The baseline has no wrong names for `pence`.** This must be so, because it reads no price. If it is not zero, there is an error in the code. For the other faults, look at how many it gets wrong.
- **A stand-in has a "bought again" near that of the clean champion.** Then it is good enough for a week, and you can repair without hurry.
- **A fault changes few names.** Then a long pause may cost more than it saves. But this is only the second broken list, and a fault inside a 90-day window grows for weeks.
- **Do not rank the stand-ins from this table alone.** It is one Monday with 100 names. At a rate of 40%, luck alone moves a list by about $1.96 \times \sqrt{0.4 \times 0.6 / 100} = 10$ points either way. The last good list is also shorter.

## 7. The restore drill

So far the model file was there. Now imagine that the disk is gone, or that somebody deleted the wrong folder. "We have backups" is a hope until you have used one. Google's book quotes [an old remark](https://sre.google/sre-book/data-integrity/): no one really wants to make backups, what people want are restores.

Two numbers describe what you need. Give them as questions to the person who owns the list:

- **How much may we lose?** If a copy is made every night at 02:00 and the disk dies at 17:00, the last 15 hours are gone. This is called the **recovery point**.
- **How long may it take?** If the list must be out at 09:00 and the disk dies at 06:00, you have 3 hours. This is the **recovery time**.

### What must be in the copy?

| Thing | If it is lost |
|---|---|
| Prediction log | gone for good, nobody can make it again |
| Order lines and the data store | perhaps the shop can export them again, but without the later corrections and their history |
| Registry with its history | models can be trained again, but who approved what cannot be |
| Code, settings, lock file | on the Git server, if everybody pushed |
| Password or key of the backup itself | everything above is lost too |

Check the last row today. If the key is only on the machine that burned, there is no backup. Keep the copy under another account as well, so that one wrong command cannot delete both.

### Do it

The drill in the lab takes about ten steps, all inside a temporary folder. It trains a champion, stores its data and its record, and saves its answers on a fixed batch. It copies the registry and the store away and deletes the original. Then it starts a clock and uses **only the copy**, on two routes:

1. **Load.** Read the model through the alias. `load_model` checks the hash and the package versions.
2. **Rebuild.** Fetch the training rows by their key and train again.

In both cases it compares the answers on the fixed batch with the saved ones:

```python
gap = np.abs(predict(restored, batch) - expected).max()
```

> Run it yourself: `python code/incident_lab.py drill`

It passes if both differences are at most 1e-9. How to read it:

- **Route 1 passes and route 2 fails.** You can bring the model back, but not make it. Something is missing from the record: a setting, a seed, a package version (lesson [10.3](../beginner/03-the-same-result-twice.md)).
- **Route 2 passes and takes much longer.** If it is slower than your recovery time, route 1 must work, so protect the registry better.
- **Both pass.** Good, and now do the real one: another computer, a person who did not write the code, and only the written instructions. The minutes of the script are the smallest part. You wrote down how long a second person needed in project [10.7](../beginner/07-project-rebuild.md): put that number next to your recovery time.

Put it in the calendar, for example every three months.

You can drill faults too. A colleague injects one with `break_orders` into a copy of the data and tells nobody which. Measure the two durations of section 1. Project 10.29 is exactly this.

## 8. The review

A few days later, write one page. Not to find the guilty person, but the reasons why a reasonable person did what they did. Google's teams call this a [blameless postmortem](https://sre.google/sre-book/postmortem-culture/). The reason is practical: people who fear punishment stop telling you what happened, and then you repair the wrong thing.

Compare two sentences about the same event:

- "Kim changed the export without telling anybody."
- "The export can change its unit, and nothing between the export and the list notices."

The first ends with a talk to Kim. The second ends with a check that also catches the next person. A short review of our incident:

> **What happened.** From 19 September to 5 October prices arrived in pence. Two lists were made from them.
> **Harm.** Up to 200 calls from wrong lists. 38 names (example) should not have been there.
> **Noticed** after 16 days and 9 hours, by the account team and not by us. **Contained** after 40 minutes.
> **What made it possible.** The check on prices wrote a warning to a file that nobody reads. The export has no field for its unit.
> **What made it longer.** We went back to the old model first, because it was new. We did not ask the team to pause.
> **What went well.** The log showed the wrong spend for the first customer within minutes.
> **Changes.** The price check holds the list (Sam, 12 October). The export carries its currency unit (Kim, 26 October). "Pause the calls" is step 1 of the instructions (Ana, today).

Each change has a name and a date. Prefer changes that work when everybody is tired. "Be more careful" is not a change.

One more question belongs in every review: **which test would have failed?** Add that test. For us it is `break_orders(orders, "pence", ...)` followed by the check, and the test asserts that no list comes out.

## 9. Where it breaks

**The fault repairs itself.** On Thursday the prices are right again. The broken lines are still in the window, and nobody knows why it happened. An incident without a known cause stays open.

**Two faults at once.** You find one, repair it, and the list is still strange. So make the four-way table again after the repair.

**The stand-in stays.** The baseline list "for this week" is still running in January, because nobody complained. Give every stand-in an end date.

## Exercises

**1. The clock.** A fault starts on Sunday at 22:00. An alarm rings on Monday at 05:40. The list is held at 06:10, and a correct list is out on Tuesday at 11:10. Give the time to notice, to contain, and from containing to repaired. (Answer: 7 hours 40 minutes, 30 minutes, 29 hours.)

**2. Which snapshots?** Customer numbers are missing from Wednesday 5 October 00:00 to Friday 7 October 00:00, and the lines are never repaired. Which is the first Monday with damaged features? Which is the first with a damaged label? (Answer: 10 October. For the label, the 30 days must reach past 5 October, so the Monday is later than 5 September: 12 September, whose window ends on 12 October.)

**3. Read the table.** On the last good rows, both releases give a median chance of 0.55. On today's rows, the champion gives 0.20 and the previous release 0.54. What do you do now, and what do you still have to look for? (Answer: go back to the previous release. Then find what is new in today's rows, because the champion was fine on the old ones. The two together cause the fault.)

**4. Choose.** Sunday's orders are missing. No new release. The last good list is 7 days old. What does `first_move` say, and why is the baseline not used? (Answer: the last good list, without those who ordered since. The baseline reads the days since the last order, and Sunday's buyers look more silent than they are.) What is still wrong with this list? (Sunday's buyers cannot be taken out, because we do not see their orders.)

**5. The copy.** A backup runs every 6 hours. A restore takes 25 minutes and a rebuild 3 hours. The owner accepts a loss of one day and a gap of 2 hours. What is enough, and what is not? (Answer: 6 hours of loss is fine. The restore is fast enough, the rebuild is not. So the backup of the registry has to work, and must be tested.)

**6. Harder.** Write a function `correct_pence(orders, start, end)` that returns a corrected copy, and a test which shows that running your *pipeline* twice changes nothing the second time. Where must the function read its input from?

## Check yourself

<details>
<summary>Why did going back to the previous model not help?</summary>

Both versions read the same broken feature. A rollback changes the model or its code. It does not touch the data.
</details>

<details>
<summary>What do you do first, if you do not know the cause?</summary>

Pause the action that cannot be taken back, and keep the evidence. A pause needs no diagnosis.
</details>

<details>
<summary>The export is fixed. Why can lists stay wrong for weeks?</summary>

The features look back 90 days, and the stored lines are still broken. They need to be corrected and the snapshots computed again.
</details>

<details>
<summary>What does a restore drill prove that a backup report does not?</summary>

That the copy is complete, that the packages still fit, that the answers are the same, that somebody can do it, and how long it takes.
</details>

## Summary

- Measure two durations: until somebody notices, and until the damage stops. Improve the longer one.
- Pause first, keep the evidence, then look for the cause.
- Four things can change: data, code, model, world. Swap one at a time and read the four-way table.
- A rollback does not repair broken data. Choose a stand-in by what it reads.
- After fixing the source, repair the stored lines from the original copy, and check which features and labels were touched.
- A backup counts when somebody has restored from it, against a clock.
- A review ends with changes that have an owner and a date, and with a test that would have failed.

**Next: [10.29 Project 4: Replay the Bad Month](29-project-bad-month.md).** Ten Mondays, hidden faults, and you are on duty.

## Further reading

- Beyer et al., *Site Reliability Engineering*: [Managing Incidents](https://sre.google/sre-book/managing-incidents/) and [Postmortem Culture](https://sre.google/sre-book/postmortem-culture/). Both are short, and free to read.
- The same book, [Data Integrity](https://sre.google/sre-book/data-integrity/). A longer chapter on copies and restores.
