# 10.33 What a Model Costs, and When to Switch It Off

It is January. The finance team asks what the Monday call list costs, and what it brings.

You open the bill for computing. The job runs for an hour a week on a small machine. That is about £10 a year, so you answer: "Nearly nothing."

The £10 is true, and it answers neither question. People look after this model every month, and others call 90 customers a week. And nobody has said whether those customers come back because of the call, or because of the *model*, which is not the same thing.

By the end you will be able to:

- add up a year of one model, people included
- work out what the action brings and, separately, what the model adds to a simple rule
- decide with a range: keep, make cheaper, or stop
- find who still reads a model's output, also when nobody remembers
- switch a model off in the right order

**You need:** lessons [10.20](../intermediate/20-batch-or-online.md) (list or service), [10.27](../intermediate/27-when-to-retrain.md) (the uncalled group) and [10.32](32-the-model-record.md) (who owns the model). Lesson [9.28](../../09-cloud-kubernetes/advanced/28-cloud-bills.md) (Reading a cloud bill) helps. **Time:** about 2 hours.

The code is in [`code/model_cost_lab.py`](../code/model_cost_lab.py). It needs only Python. **All prices, hours and rates in this lesson are examples.** The team and its calls are invented.

## 1. A year on paper

Write one line for everything that would stop if the model stopped.

| Line | Sum | £ a year |
|---|---|---|
| Computing for the list | 52 hours at £0.20 | 10 |
| Looking after it | 2 hours a month, 4 retrains of 4 hours, 3 incidents of 8 hours: 64 hours at £40 | 2,560 |
| Making the calls | 90 calls of 5 minutes a week: 390 hours at £20 | 7,800 |
| **Together** | | **10,370** |

The machine is a rounding error. **Acting on the answer costs most, and people cost nearly all of it.**

Three rules keep this table honest.

**Count only what would stop.** The database that holds the orders is there with or without the model. If you add a share of it, the model looks expensive, and switching it off saves less than the report promised.

**Count hours that nobody wrote down.** Ask each person who touches the model: what did you do for it last month? The two hours a month are questions from the account team, a red check that turned out to be a holiday, a colleague who needed a file. No bill shows them.

**Leave out what is already spent.** The weeks that went into building the model are gone, whatever you decide now. They belong in the *next* decision to build, not in the decision to keep.

## 2. What do the calls bring?

Lesson 10.27 left 10 of the 100 names uncalled each week, chosen at random. A quick recap: after a year there are 520 uncalled and 4,680 called customers. Of the uncalled, 20% came back. Of the called, 35% did. The difference is 15 points, with a 95% range from 11.3 to 18.7.

So the calls brought back

$$
90 \times 52 \times 0.15 = 702 \text{ customers}
$$

If one of them is worth £20 of margin, that is **£14,040**, with a range from £10,577 to £17,503.

The cost was £10,370. Even the low end covers it, by £207. That is narrow, and the range is too narrow as well: the same customer can be on many lists, and the sum treats every call as a new person. Lesson 10.27 warned about this. So write "the calls probably pay for themselves", and not "the calls earn £3,670".

Another way to say the same thing is the cost for each customer who came back:

$$
\frac{10{,}370}{702} = £14.77
$$

This number is easier to use in a meeting. The finance team knows better than you what a returning customer is worth. If they say less than £14.77, the calls lose money.

### What the uncalled group costs

The ten uncalled names are not free either. They are 520 a year, and 15 points of them did not come back who might have: $520 \times 0.15 \times £20 = £1{,}560$. This does not belong in the table above, because nobody pays it. But it is the price of every sentence in this section. Without the group you would know that 35% of the called customers returned, and nothing else. People would read that as success, and more than half of it (20 of the 35 points) would have happened anyway.

## 3. What does the model bring?

This is the second question, and it is easy to mix up with the first. "The calls bring £14,040" is not "the model brings £14,040". Without the model there would still be a list. It would come from the four numbers of lesson [10.1](../beginner/01-a-notebook-is-not-a-product.md), the buy-again rate by days since the last order.

So compare the two lists. Suppose nobody were called (example values):

- on the model's list, 20 of 100 come back by themselves
- on the list of the four numbers, 23 of 100 do

The model's list has three better names in every 100. What is a better name worth?

**A call to somebody who comes back anyway changes nothing.** So the whole effect of 15 per 100 calls comes from the other 80:

$$
\frac{0.15}{0.80} = 0.1875
$$

A call to a customer who would have stayed away brings them back with a chance of about 0.19. Now follow the three better names. The team makes 4,680 calls a year:

$$
4{,}680 \times 0.03 = 140 \text{ better names}, \qquad 140.4 \times 0.1875 = 26.3 \text{ customers}, \qquad 26.3 \times £20 = £526
$$

And what does the model cost *more* than four numbers? The list, the checks and the calls stay. What goes is the four retrains and one incident that only a trained model can have. That is $16 + 8 = 24$ hours, or **£960**.

So the model costs £960 and adds £526. In this example **the calls pay, and the model does not. Keep the calls and ship the four numbers.** The shop is £434 better off, and one person gets three days back.

### Is it three points?

The three points are a guess with a range too. Say it goes from 1 to 5 points. Then the model adds between £175 and £877 a year. Even the high end stays below £960, so the decision holds.

Now let a customer be worth £50 and not £20. The middle becomes £1,316, and the range goes from £439 to £2,194. The middle says "keep", but the range includes £960. You do not know yet. Lesson [10.9](../beginner/09-was-the-list-right.md) asks the same question about a few Mondays: is the difference more than luck?

Where do the points come from? You need to know how customers on *both* lists behave when nobody calls. Two sources are honest:

- **The months before the calls began.** Make both lists for each Monday and count who came back. Nobody was called, so nothing is disturbed. This is the "rate in the lowest 100" of lesson 10.1, and it is all that our real data can give.
- **A random group from both lists.** Leave ten names of each list uncalled. The names that are on both lists cancel out, so only the others can show a difference. If the lists share 80 names, you learn from the 20 that differ, and it takes much longer.

One assumption is hidden in the 0.1875: a call works equally well for everybody who would have stayed away. It may not. Some customers are gone for good, and those have the lowest chance of all. A model that finds *them* better makes the calls worse. Lesson [4.35](../../04-machine-learning/advanced/35-uplift.md) (Who should get it?) looks for the customers for whom a call changes the most.

> Run it yourself: `python code/model_cost_lab.py hand`

It repeats the sums of this lesson and stops if one is wrong. Then use your own values: `python code/model_cost_lab.py year --margin 50 --uncalled 10`. Try the smallest margin at which the calls get "keep", and then look for the one at which the model does. They are far apart.

## 4. The same list as a service

Lesson 10.20 began with a team that built a live service and asked it once a week. What would our year look like?

- Two copies, always on: $2 \times 8{,}760 \times £0.05 = £876$.
- Somebody on duty, because a service can fail at any hour: 100 hours at £40, so £4,000.

These come on top of the £10,370. Together that is **£15,246**.

The calls still bring £14,040. The middle value of the gain no longer covers the cost. The model is the same, the names are the same, the calls are the same. Only the *form* changed, and it turned a gain into a loss.

What did the £4,876 buy? An answer in milliseconds, at any hour, for a team that reads the list on Monday at nine. Nobody was waiting. A service is worth its price when an input is newer than last night. Here nothing is.

Note which line did the damage. The machines are £876, and the person on duty is £4,000. When somebody says that a service costs "only a small machine", ask who gets up when it stops.

## 5. Make it cheaper, in this order

Before you stop something, see whether it can cost less. Go by size, and people come first.

**1. Alarms that lead to nothing.** Go through last year's alarms and mark those after which somebody *did* something. Remove or change the others (lesson [10.26](../intermediate/26-alarms.md)). If one of our three incidents was a false alarm, that is £320, about 30 years of computing for the list.

**2. Retrains that change nothing.** Four a year cost £640. Lesson 10.27 has the sum for the best interval. If the last three new models were no better than the old one, make it one a year.

**3. Reports that nobody opens.** Stop sending one, and wait for the question.

**4. The form.** A list in place of a service, as above.

**5. The machine.** A smaller one, or fewer hours. For our list this can save at most £10. For a model on a GPU it may be the first line and not the last.

### Fewer calls, or more?

The largest line is the calls. One call costs $5/60 \times £20 = £1.67$, and on average it brings $0.15 \times £20 = £3.00$. So each call leaves £1.33, and making fewer of them loses money.

The £1.33 also has to pay for the fixed part, £10 of computing and £2,560 of care:

$$
\frac{2{,}570}{1.333} = 1{,}928 \text{ calls a year, or about 37 a week}
$$

Below 37 calls a week, the whole thing loses money at these values, however good the list is. A model needs a certain size of action behind it.

Prices of cloud parts are in lesson 9.28. The cost of one more customer for a whole product is in lesson [11.21](../../11-system-design/intermediate/21-unit-cost.md), and the choice between building and buying is in lesson [11.26](../../11-system-design/advanced/26-build-or-buy.md).

## 6. Decide

Put the range of the gain next to the cost. There are three cases:

| The range of the gain | Decision |
|---|---|
| The low end is above the cost | Keep. Look again in a year |
| The cost lies inside the range | Make it cheaper, or measure longer, **until a fixed date** |
| The high end is below the cost | Stop |

The middle row is where projects live for years, because "we need more data" is always true. Two rules help.

**Fix the date and the rule before you see the number.** "On 1 July we compare. If the low end is below the cost then, we switch to the four numbers." Afterwards, everybody finds a reason why this year was special.

**Ask whether waiting can answer the question at all.** The range gets narrower with the square root of the number of customers. Half the width needs four times the data. If one year gives 11 to 19 points, you need three more years for a range half as wide. If that would not settle it, do not wait. Decide with what you have, and choose the option that is easier to take back.

Who decides? The owner from the model's record, because they know what a wrong call and a missing call cost. Not the person who built the model. And say clearly that "stop" is no verdict on the builder. The model may have been right when it was built.

## 7. Who still reads it?

The decision is made: the trained model goes, and the four numbers take its place. You could delete the job this afternoon. First find out who would notice.

Here are three readers of the file with the chances:

1. **The account team.** They get the list every Monday. Everybody knows them.
2. **A dashboard.** Somebody built it in spring. It shows the average chance of all customers, and a manager looks at it once a month.
3. **The spend model.** A colleague predicts how much each customer will spend. "Chance to buy again" is a useful input, so they read our file. They told somebody at lunch. It is written down nowhere.

The third one is the dangerous one. Switch our model off, and the other model gets an empty column. Will it at least crash? Not surely. The boosted trees of this course accept missing values and go on ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), read 24 December 2026). The spend model would keep giving numbers, just worse ones. And even if the column is *filled*, with the chances from the four numbers, it now has another meaning under the same name. That is the skew of lesson [10.14](../intermediate/14-training-serving-skew.md).

### Where to look

- **The code.** Search all repositories for the name of the file or table.
- **The access log** of the storage or database. It shows who really read it in the last three months, also people who are not in any repository.
- **The calendar and the mail** of whoever gets the file by hand.
- **The model's record** (10.32), if readers were written down there. From now on, write them down.

> Run it yourself: `python code/model_cost_lab.py readers`

It writes three small scripts into a temporary folder. All three read the file. Then it searches them for the word `chances`. Compare the two lines, and find the reason for the difference in `TOY_SCRIPTS`: one script puts the name together from parts. A search in code finds what is spelled out, and nothing else. This is why the access log is on the list.

### The test

After you have asked everybody, one check is left. **Announce it, then leave out one Monday, and see who calls.**

Do this only for a model where a missing day does little harm, and tell the known readers before. Have the file ready, so that you can deliver it within minutes. One Monday is not enough for a reader who comes once a month, like our manager with the dashboard. Look at the longest rhythm in the access log and wait at least that long before you delete anything.

## 8. Switching off, step by step

The US standards institute NIST has a framework for the risks of AI. It asks that "processes and procedures are in place for decommissioning and phasing out AI systems safely" ([GOVERN 1.7](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/), read 24 December 2026). In MANAGE 2.4 it asks for the same for systems that must be stopped because their results do not fit the intended use, with responsibilities that "are assigned and understood". Here is such a procedure for one model:

| Step | Why at this place |
|---|---|
| 1. Find the readers | everything after this can hurt them |
| 2. Tell them, with a date and a stand-in | they need time to change, and something to change to |
| 3. Run the stand-in next to the model for some weeks | you see the differences while you can still go back |
| 4. Stop the job | the first step that somebody can feel. It can be undone in a minute |
| 5. Stop its alarms, at once | "no list since Monday" is now correct, and would ring for ever |
| 6. Take away its keys and rights | an unused key is still a key (lesson [9.10](../../09-cloud-kubernetes/beginner/10-identity.md)). After step 4, because the job needs them |
| 7. Sort what is stored: keep, or delete | see below |
| 8. Write down the sign that would bring it back | so that nobody has to have the whole discussion again |

Leave some weeks between steps 4 and 6. Until then, going back means starting the job again. After step 6 it is a project.

**What to keep.** A customer may ask in March why they were called in November. To answer, you need the record, the prediction log, the model file and the key of its training data (lesson 10.32). Keep them as long as such a question may come. **What to delete.** The log is personal data. It has an end date, and switching off the model does not move that date. Tables that were only made for this model have no reason left to exist. If a law sets a time for either, that time wins, so ask the person who knows.

**The sign.** For our model it could be: "A returning customer is worth more than £40, or the team makes more than 180 calls a week." By hand: either one doubles the £526 to £1,053, and the care still costs £960. Then it is worth a new look, and not yet a yes.

And the stand-in is a product now. The four numbers need an owner, a check at the door, a review date and a line in the table of section 1.

## 9. Where it breaks

**"It costs nothing."** The bill shows £10, and a person loses part of every Monday. If people's hours are not in the table, the table is wrong by a factor of a thousand.

**One gain, claimed twice.** The account team reports £14,040 from calls, and the data team reports £14,040 from the model. It is the same money. The model's part is only the difference to the simple rule.

**An alarm for a model that is gone.** It rings each Monday, somebody mutes the channel, and the next real alarm goes to the same channel.

**The stand-in becomes permanent, without an owner.** A year later the buying habits have changed, and the four numbers are still those of 2011.

**The log was deleted a week before a customer asked.** Decide what to keep before step 4, not while you clean up.

**The model comes back by itself.** The scheduled retrain was in another system, and it registers a new version next month. Search for everything that *starts* the model, not only for what reads it.

## Exercises

**1. A smaller effect.** After a year the difference is 8 points, not 15, with a range from 4 to 12. Everything else stays. What do the calls bring, and what do you decide? (Answer: $4{,}680 \times 0.08 \times 20 = £7{,}488$, from £3,744 to £11,232, against £10,370. The cost is inside the range, so there is no clear stop. But the middle loses money, and each call brings $0.08 \times 20 = £1.60$ and costs £1.67. So fewer calls do not repair it, and neither does less care. Set a near date, and stop then unless the team finds customers for whom a call does more.)

**2. How good must the model be?** At £20 margin, how many points better than the four numbers must the model's list be to earn its £960? (Answer: $960/20 = 48$ customers. $48/0.1875 = 256$ better names a year. Out of 4,680 calls that is 5.5 points.)

**3. Put these in order:** take away access, tell the readers, stop the alarms, find the readers, stop the job. (Answer: find the readers, tell them, stop the job, stop the alarms, take away access.)

**4. Two reports.** A team says: "35% of the customers we called came back. At £20 each, that is £32,760 a year." Which number is missing, and what remains? (Answer: the share of uncalled customers who came back, 20%. Of the $4{,}680 \times 0.35 = 1{,}638$ customers, 936 would have come back anyway. 702 remain, or £14,040. And that is the gain of the calls, not of the model.)

**5. Harder.** Write down one year of cost for a model or a regular report at your work, hours included. Ask its owner to guess the total first. Which line surprised them? Then ask who reads it.

## Check yourself

<details>
<summary>Why is the computing bill the wrong place to start?</summary>

For many models it is the smallest line. The hours of people who look after the model, and of those who act on its answers, cost far more. Start with everything that would stop if the model stopped.
</details>

<details>
<summary>The calls pay for themselves. Does that prove that the model is worth keeping?</summary>

No. Without the model there would still be a list from a simple rule. The model is worth only the difference between the two lists, minus what it costs more than the rule.
</details>

<details>
<summary>Why can the same model be worth keeping as a list and not as a service?</summary>

The names and the gain stay the same. The service adds machines that are always on and a person on duty. If nobody waits for the answer and no input is fresh, this buys nothing.
</details>

<details>
<summary>What is a hidden reader, and how do you find one?</summary>

Somebody, or another model, that uses the output without having told you. Search the code, read the access log, ask, and then leave out one announced delivery and see who calls.
</details>

## Summary

- Add up everything that would stop with the model. People cost more than machines, and acting on the answer often costs most.
- Ask two questions: what does the action bring, measured against a random group, and what does the model add to a simple rule?
- Decide with the range, and fix the date and the rule before you see the number.
- A service that nobody waits for can turn a gain into a loss.
- Switch off in order: find the readers, tell them, stop the job, stop the alarms, take away access. Keep what may be asked for, and give the stand-in an owner.

**Next: [10.34 One Way In for Every Model](34-one-way-in.md).** One model has a price and an owner. The shop now has five, each built in its own way, and all of them ring on your phone.

## Further reading

- NIST, [AI Risk Management Framework, core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/). Read GOVERN 1.6 and 1.7, and MANAGE 2.4 and 4.1.
- Sculley et al., [*Hidden Technical Debt in Machine Learning Systems*](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (2015). Its "undeclared consumers" are our hidden readers.
