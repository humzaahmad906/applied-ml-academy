# 7.28 An Evaluation Other Teams Can Trust

Two teams at Oddwell Tool Hire report to the owner. The team for the counter says: "Our assistant is 86% right." The team for the website says: "Ours is 91%." The owner wants to keep only one of the two, and the choice looks easy.

Then somebody asks how they counted. The first team marks an answer about a deposit as wrong if it does not say when the money comes back. The second team does not. They used different questions. A person marked the first set, a model marked the second. The two numbers cannot be compared, and neither team lied.

By the end you will be able to:

- start a test from the decision that it serves
- write rules that two people read in the same way, and repair the ones that they do not
- find the loss that a rising average hides
- say when two scores may stand next to each other, and when they may not
- put all of it into one file that a program can check

**You need:** lesson [7.5](../beginner/05-build-the-test-first.md) (ranges, kappa, a judge) and lesson [7.15](../intermediate/15-testing-rag.md) (scoring the parts). **Time:** about 2.5 hours.

The code is in [`code/eval_contract_lab.py`](../code/eval_contract_lab.py) and needs only NumPy. All counts and dates are examples for a made-up shop, not results.

## 1. An evaluation is an agreement

A score answers a question that somebody has to act on. So the first line of a test is not a metric. It is a decision:

| The decision | The test that it needs |
|---|---|
| May this version replace the one in use? | Both versions on the same questions, a pass mark, and a margin for "not worse" (lesson [7.36](36-did-it-get-better.md)) |
| Which of two products do we keep? | Both on *one* set, with one set of rules that neither team wrote alone |
| What do we repair next? | Search and answer scored apart (lesson 7.15), and failures that somebody reads |
| Is it still as good as last month? | Real traffic, watched every day (lesson [7.20](../intermediate/20-keeping-it-healthy.md)) |

The counter team built its test for the first decision. The owner used the number for the second.

So an evaluation is an agreement between people. It says what is measured, on which questions, who marks, and what will be done with the result.

**Do you need all this?** One team with one product can start with 30 examples and the habits of lesson 7.5. The agreement pays when a second team also reports "right", or when somebody who was not in the room decides with the number.

## 2. Write the rule so that two people agree

"Is the answer good?" asks for an opinion. Break it into questions that can only be answered with yes or no, each with one example that passes and one that fails:

| Rule | Passes | Fails |
|---|---|---|
| **Amount.** Is every amount that the customer asked for in the answer, and equal to the page? | "The deposit for the cement mixer is 100 pounds." | "The deposit is between 100 and 150 pounds." |
| **Deposit back.** If they asked about the deposit: does the answer say when it comes back? | "You get the 100 pounds back when the mixer returns clean." | "The deposit is 100 pounds." |
| **In the pages.** Is everything that the answer states in the pages? | "We charge 18 pounds for each hour." | "We charge 18 pounds for each hour, but the first hour is free." |
| **Says no.** If the pages do not hold the answer: does it say so, and nothing else? | "I don't know. Please ask at the counter." | "I don't know, but probably about 50 kilos." |

An answer is right when it passes every rule that applies to it. Code can check the first rule and the last. The other two need a reader.

### Test the rule before you test the product

Suppose the first two rows had been one rule: "The answer names the deposit and says when it comes back." Two people mark the same 100 answers with it, without talking:

| | Second says yes | Second says no |
|---|---|---|
| **First says yes** | 70 | 12 |
| **First says no** | 8 | 10 |

They agree on 80 of 100. How much of that is luck? The first says yes 82 times and the second 78 times:

$$
0.82 \times 0.78 + 0.18 \times 0.22 = 0.6396 + 0.0396 = 0.679
$$

$$
\kappa = \frac{0.80 - 0.679}{1 - 0.679} = 0.38
$$

That is weak. Do not train a judge model on it: two people do not yet agree on what it should learn.

Now the two people **read the 20 answers on which they differ**, together. Many of them look like this one: "The deposit is 100 pounds." The first person passed it, because the deposit is named. The second failed it, because the return is missing. The rule had an "and" in it, and one of them read it as "or".

So the rule becomes two rules, "Amount" and "Deposit back". They mark 100 *new* answers with the second one. Both say yes 74 times, both no 20 times, only the first says yes 4 times, only the second 2 times. The agreement is 0.94, luck gives $0.78 \times 0.76 + 0.22 \times 0.24 = 0.646$, and kappa is $0.294 / 0.354 = 0.83$.

**Repair the rule, not the people.** Three shortcuts look cheaper and are not:

- **A vote.** A third person decides the 20 cases. The next person who marks will read the old rule in the old way.
- **An average.** Half a point for an answer on which people differ. Now the score mixes the product with the rule.
- **Leaving them out.** Then your test holds only the easy cases.

The [exam guide of Databricks](https://www.databricks.com/sites/default/files/2026-10/databricks-certified-gen-ai-associate-exam-guide-august-2026.pdf) has a sample question on this (read on 24 December 2026). Four experts rate the same answers very differently. The right reply is to define clear rubrics and to align the experts on them. Averaging, and dropping the disputed cases, are two of the wrong ones.

People find out what they mean by "good" while they mark. The authors of [a study on this](https://arxiv.org/abs/2404.12272) (2024) call it **criteria drift**: you need criteria to grade, and grading helps you find them. So plan two or three rounds of 100 answers, and only then freeze the rules. Lesson [10.15](../../10-mlops/intermediate/15-labels.md) has more on guides for people who label.

> Run it yourself: `python code/eval_contract_lab.py check`

It proves the sums of this lesson. For your own marks, call `agreement(first, second)` with two lists of 0 and 1. It returns kappa, and the rows to read together. If one of them gave the same mark every time, kappa is 0 or has no value. Then the sample needs more bad answers.

## 3. One average hides the loss

A new version of the assistant is tested on 200 questions:

| Group | Questions | Before | After |
|---|---|---|---|
| Easy questions | 150 | 135 right, 90% | 147 right, 98% |
| Late returns | 50 | 30 right, 60% | 23 right, 46% |
| **All** | **200** | **165 right, 82.5%** | **170 right, 85.0%** |

The average went up. On late returns, where a wrong answer costs a customer 18 to 63 pounds for each hour, the product got worse.

Is that fall real, or luck? The pairs decide (lesson 7.5). If the new version fixed 1 of the 50 and broke 8, a fair coin gives a split this uneven 3.9% of the time. If it fixed 2 and broke 9, 6.5%. Either way, read the broken ones before you ship.

**Which groups?** Only those where a bad result would lead to a different action. "Late returns" is one, because you would stop the release. "Questions with more than ten words" is not. And name them **before** you see results. If you cut the data in 20 ways afterwards, one cut will look bad by luck.

**How large must a group be?** To know a rate near $p$ to within $h$ either way, you need about

$$
n = \frac{1.96^2 \; p (1 - p)}{h^2}
$$

For 80%, to within 10 points: $3.84 \times 0.16 / 0.01 = 61.5$, so 62 questions. With only 20 questions and 16 right, the range is 58% to 92%, and the group tells you almost nothing.

Four groups need about 250 questions, ten groups more than 600. When a rare kind matters, collect it on purpose. Then report the groups one by one, because your set no longer has the mix of real traffic. For one overall number, weight each group by its share of real messages.

## 4. Questions wear out

Each time you look at the final set, you learn a little about it. You choose the version that did best there, and part of its lead is luck. Section 6 of lesson 7.5 shows how versions that change nothing "improve" in this way. Five teams wear a set out faster than one, and public benchmarks go the same way (lesson [6.20](../../06-llms-from-scratch/intermediate/20-evaluating-base-models.md)).

Four habits slow it down:

- **Count the looks.** Write down each run on the final set, and set the number in advance. Four a quarter is our choice.
- **Keep the final part hidden.** Teams see the rules, the development questions and their own scores. One person runs the final questions, and returns the score for each group, not the questions.
- **Add new questions every quarter,** drawn from new real messages. Otherwise the test describes last year's customers, and the shop now also lends boats.
- **Give the set a version number.**

### What is a new version?

Any change that can move a score while the product stays the same: another question, a changed rule, another judge, another prompt for the judge. A new pass mark is *not* one. It changes what you decide, not what you measure. Record it all the same.

Then one rule keeps your charts honest: **scores of different versions never stand in one chart without a line between them.**

How do you join two versions? Score *one and the same system* on both. Suppose last quarter's product had 84% on version 3. You run that same product on version 4, and it gets 79%. So the new questions are harder, by about 5 points for *this* product. Now this quarter's product gets 82% on version 4. A chart shows a fall from 84 to 82. On the same questions, it went from 79 to 82.

Do not add 5 points to all the old scores. The step may differ for each system. Run again what you want to compare. So keep the old version in a state in which you can start it.

## 5. The judge is part of the ruler

When a model marks the answers, its mistakes are in every score. Lesson 7.5 gave the sum. A judge passes a share $c$ of the good answers, and it fails a share $f$ of the bad ones. If the true rate is $t$, it reports

$$
r = t\,c + (1 - t)(1 - f)
$$

Take one product, with 88% of its answers right, and two judges:

- Judge 1 has $c = 0.95$ and $f = 0.80$. It reports $0.88 \times 0.95 + 0.12 \times 0.20 = 0.836 + 0.024 = 86\%$.
- Judge 2 has $c = 0.98$ and $f = 0.60$. It reports $0.88 \times 0.98 + 0.12 \times 0.40 = 0.862 + 0.048 = 91\%$.

These are the two numbers of the opening, and *one* product. The friendlier judge lets more bad answers through, so its score looks better.

This gives three duties:

1. **Pin the judge.** Write down the exact model version and the version of its prompt. "The latest" is not a version.
2. **Check it against people, rule by rule.** Use 100 answers that people have marked, and work out one kappa for each rule. Do it again when the model or the prompt changes, and every few months in any case. We take 180 days and a kappa of at least 0.6 as our limits. They are choices, not laws.
3. **Correct for its mistakes,** if you report a rate and not only a comparison: $t = (r + f - 1)/(c + f - 1)$. For judge 1 that is $0.66 / 0.75 = 88\%$.

Do the 100 answers hold enough *bad* ones? If only 6 are bad, you know nearly nothing about $f$ (lesson 7.15). Pick the sample so that there are at least 20 or 30, from all groups.

**What does this cost?** Two rules are judged by a model. For each, two people mark 100 answers, at about a minute and a half per answer. That is $2 \times 2 \times 100 \times 1.5 = 600$ minutes, or 10 hours. At 20 pounds an hour and twice a year, it is 400 pounds. If the decisions that hang on the score are worth less than that, use rules that code can check, and leave the rest out.

## 6. The contract

Now put it all into one file, for people to read and a program to check. This is the outline. The whole file is [`code/eval_contract.json`](../code/eval_contract.json).

| Part | For the counter assistant |
|---|---|
| Name and version | counter-assistant, version 3 |
| Decision | May a new version replace the one in use? |
| Questions | Messages to the counter, July to November, drawn at random within each group. Only the owner of the contract sees the final ones |
| Groups | Prices and deposits 80, late returns 80, delivery and collection 70, not in the pages 70 |
| Rules | The four of section 2, each with its two examples, the groups to which it applies, and who marks |
| Judge | Model and prompt, both with a version. Kappa and its date for each rule |
| Pass mark | The low end of the overall range is at least 80%, and every group has at least 75% right |
| Looks | 4 allowed, 1 used |
| Owner, and who may allow an exception | One name for each |
| Next check | 1 March 2027 |

**Work out what the pass mark asks.** With 300 questions, 254 right (84.7%) has a low end of 80.2%, and 253 has 79.8%. So a team needs 254. In a group of 80, 75% means 60 right. The low end there is only 65%, so the line for groups catches a collapse and does not prove quality. If late returns must be *proven* good, that group needs more questions.

**Let a program refuse.** `check_contract` returns a list of what is missing or wrong. An excerpt:

```python
for group, n in (questions.get("groups") or {}).items():
    if n < least:
        wrong.append(f"group '{group}' has {n} questions, and needs {least}")
...
age = (today - datetime.date.fromisoformat(rule["kappa_date"])).days
if age > KAPPA_DAYS:
    wrong.append(f"{name} was last checked against people {age} days ago")
```

> Run it yourself: `python code/eval_contract_lab.py contract code/eval_contract.json --on 2026-12-24`

`--on` sets the day of the check. Leave it out, and the program takes today. Then try a date in August 2027, and read which parts went stale on their own, although nobody touched the file. Next, delete the owner, or set a group to 20. The command ends with an error code when the list is not empty, so your pipeline can stop on it.

The program cannot see whether the rules are *good*. A person has to read them.

### May these two scores be compared?

`same_ruler` takes two reports and returns the reasons against it: another contract or version, other questions, rules or judges.

> Run it yourself: `python code/eval_contract_lab.py compare`

It loads the two reports of the opening. An empty list would mean: go on, and compare question by question with a paired test.

So what do you tell the owner? "We cannot tell yet. Give us three days. We take the four rules, 300 questions from both places, and the same judge for both. Then we compare them question by question." Agree on the rules *before* either team runs anything. If the website team argues that its customers never ask about deposits, count.

## 7. Getting others to use it

**Start with one team that has the problem.** Here it is the website team, whose 91% does not count. If the shared test finds one real fault for them, they will tell the others.

**Make the shared way the easy way.** A template to copy, one command to run, an example that works.

**Let teams add, but not remove.** The common rules are the same for everybody, so that scores can stand side by side. A team may add its own rules and groups, and report them separately.

**Say who may allow an exception, and until when.** There will be a Friday on which something has to go out. An exception has a name, a reason and an end date, and it is written in the report.

**Throw tests away.** Ask every quarter: which decision was made with this number? If the answer is "none" for three months, delete the test.

What may go live, and who says so, is a wider subject. Lesson [10.16](../../10-mlops/intermediate/16-the-model-gate.md) builds the gate for a model. For tests of systems that *act*, see lesson [8.6](../../08-ai-agents-security/beginner/06-tasks-and-graders.md). Even a perfect score on this test does not say that customers are better off. For that you compare groups of users (lesson [4.28](../../04-machine-learning/intermediate/28-designing-an-ab-test.md)).

## 8. Where it breaks

**The rule book has 30 rules.** Nobody reads it, and people mark from memory. Keep the few rules that would change a decision.

**The people who built it mark it.** They know what the answer was *meant* to say. Let at least one of the two come from the counter.

**The rule becomes the goal.** Suppose "Deposit back" applied to every answer. Soon every reply mentions the deposit, also the one about opening hours, and the score is excellent. So say where each rule applies, and read 20 passing answers now and then, not only the failures.

**The pass mark moves in the last week.** "85 was too strict anyway." If that is true, change it *after* this release, for the next one, and write down who did.

**Everybody trusts it too much.** If all teams use the same four rules, none of them notices an insult in a correct answer. Keep reading real conversations.

## Exercises

**1. By hand.** Two people mark 100 answers. Both say yes 60 times, both no 20 times. Only the first says yes 12 times, only the second 8 times. What is kappa? Would you let a model learn this rule now? (Answer: they agree on 0.80. Yes shares are 0.72 and 0.68, so luck is $0.4896 + 0.0896 = 0.579$, and kappa is $0.221/0.421 = 0.52$. Not yet. Read the 20 answers together first.)

**2. New version or not?** (a) You correct a typing mistake in a question. (b) You change the judge model. (c) You add a group of 60 questions. (d) You raise the pass mark. (Answer: a new version for a, b and c. The typing mistake counts because it changes what the product reads. The pass mark does not change what is measured.)

**3. Better?** A team reports 88% on version 3 and, after three months of work, 91% on version 4. Did the product get better? (Answer: unknown. Version 4 may be easier. Run the old product on version 4 and compare the pairs.)

**4. Plan.** How many questions do you need to know a rate near 90% to within 5 points? (Answer: $3.84 \times 0.09 / 0.0025 = 138.3$, so 139.)

**5. Two judges.** A product is right on 70% of its answers. What do the two judges of section 5 report? By how much do they differ now? (Answer: judge 1 reports $0.665 + 0.06 = 72.5\%$, judge 2 $0.686 + 0.12 = 80.6\%$. The gap grew from 5 points to 8, because there are more bad answers.)

**6. Harder.** Write the contract for a product that you know, and run the check on it. Let somebody else find what is missing, and mark ten answers with your rules. Compare with your own marks.

## Check yourself

<details>
<summary>Two people agree on 80% of the answers. Is the rule clear enough?</summary>

You cannot tell from that number. If both say yes most of the time, luck alone gives nearly as much. Work out kappa, and read the answers on which they differ.
</details>

<details>
<summary>The average rose by 2.5 points. What do you look at before you agree to ship?</summary>

The groups that were named in advance, and in each one the questions that were fixed and broken. A large easy group can hide the loss in a small important one.
</details>

<details>
<summary>Your provider replaces the judge model with a newer and better one. What happens to your scores?</summary>

They may move although the product is the same. It is a new version of the test. Check the new judge against the marked answers, and score the current product again before you compare anything with it.
</details>

<details>
<summary>A team wants to leave out one of the common rules, because it does not fit its product. What do you say?</summary>

If the rule never applies to their questions, it costs them nothing and can stay. If it does, leaving it out makes their score look better. That needs an exception with an end date, or a new rule for everybody.
</details>

## Summary

- An evaluation is an agreement: what is measured, on which questions, who marks, and which decision follows.
- Test the rule first. When two people differ, read those answers together and repair the rule. Do not vote, average or drop them.
- Name a few groups in advance and give each about 60 questions or more. An average can rise while the group that matters falls.
- Questions, rules and judge together are the ruler. If one changes, it is a new version, and only a system scored on both can join the two.
- Put it into one file with an owner, limits and a date, and let a program refuse a report without it.

**Next: [7.29 Training Data: Templates, Masks and Leaks](29-training-data.md).** With a test that you trust, you can ask whether a model of your own would do better than a prompt. That starts with the data, where one wrong token can spoil the whole run.

## Further reading

- Shankar and others, [*Who Validates the Validators?*](https://arxiv.org/abs/2404.12272) (2024). Where the term criteria drift comes from.
- Yan and others, [What We've Learned From A Year of Building with LLMs](https://applied-llms.org/). Section 1.4 on evaluation, with the case for yes-or-no marks, and 3.3.2.
- AWS, [exam guide, domain 5](https://docs.aws.amazon.com/aws-certification/latest/ai-professional-01/ai-professional-01-domain5.html). Task 5.1 is a good list of what a company is expected to have.
