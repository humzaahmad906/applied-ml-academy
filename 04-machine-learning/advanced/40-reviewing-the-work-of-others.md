# 4.40 Reviewing the Work of Others

A message arrives: "Can you have a look before Thursday?"

Attached are six pages: a model that predicts who will cancel, with an AUC of 0.94, and a test of a new mail with $p = 0.03$. The last line says "We recommend a launch." The code runs. The author is good and has worked on it for three weeks. You have two hours.

Where do you look?

The simple method is to start on page one and write down whatever you notice. After two hours you have 30 remarks about the first three pages. The mistake that matters was on page five.

By the end you will be able to:

- read a piece of work in the order in which mistakes cost most
- find impossible numbers with a pencil
- sort your findings into three kinds
- write a question that evidence can answer
- turn a finding that keeps coming back into a standard

**You need:** lessons [4.14](../intermediate/14-question-to-training-table.md) and [4.15](../intermediate/15-where-the-model-fails.md) (tables and errors), [4.29](../intermediate/29-reading-an-ab-test.md) and [4.30](../intermediate/30-ab-test-traps.md) (tests), and [4.32](32-the-number-that-decides.md) (the number that decides). This lesson uses the whole course. **Time:** about 2.5 hours with the lab.

The code is in [`code/review_lab.py`](../code/review_lab.py). **Do not read it yet:** it holds the answers to the last exercise of the lab. All reports in it are invented.

## 1. What a review is for

A review has two results: **a safer decision**, and **an author who knows more than before**.

The second one is not politeness. A review that finds everything and hurts the author gets fewer requests next time. People show their work later, or not at all. Then the reviewer finds nothing, because nothing arrives.

This lesson is about reviewing a **result**: a model, a test, a recommendation. Reviewing a change to a data table is in lesson [3.43](../../03-data-engineering/advanced/43-standards-reviews-self-service.md), and telling somebody that their design should not go ahead is in lesson [11.31](../../11-system-design/advanced/31-influence.md), section 5.

## 2. The order

Read in the order in which mistakes cost most, not in the order of the pages:

| Read | Ask | Lesson |
|---|---|---|
| 1. decision | What will somebody do on Monday because of this? | 4.2 |
| 2. row and label | Would we have had this row, and these columns, at that moment? | 4.14 |
| 3. split | Could a test row have a relative in training? | 4.3 |
| 4. baseline | What does the simplest rule score on the same rows? | 4.2 |
| 5. score | Does it measure the decision? | 4.32 |
| 6. range | Could it be luck, and how many things were tried? | 4.8, 4.30 |
| 7. recommendation | Does the sentence follow from the number? Or is it a cause without a test? | 4.27 |

Why this order? Each step stands on the ones above it. If the columns come from after the moment, the split, the score and the range all describe a problem that does not exist.

So **stop at the first one that breaks the work**, and report it the same day. Do not polish the plots of a model whose label is wrong.

There is one exception to "stop". If the first fault takes the author two weeks to repair, use ten more minutes to look for a second one of the same size.

The first question deserves more time than it gets. If nobody can say what will happen on Monday, the review is over. Not because the work is bad, but because you cannot say what would be good enough.

How common is this kind of mistake? Researchers at Princeton collect papers that found **leakage** in published work that uses machine learning. Their table, last updated in May 2024, lists 41 such papers from 30 fields, with errors that affect 648 papers in all ([list](https://reproducible.cs.princeton.edu/), read on 24 December 2026). It is a running list and not a random sample, so it does not say how often leakage happens. It shows that rows 2 and 3 of the table are missed in published work too.

## 3. Ten minutes with a pencil

Before you open the code, check whether the numbers can be true at all. Here are four short reports. Read each one first, and stop until you have your own finding.

> Run it yourself: `python code/review_lab.py report 1`

Then do the same with 2, 3 and 4. `check 1` shows the sums afterwards.

### Report 1: the groups

A new product page, planned half and half. Group A: 10,240 people, 5.0% bought. Group B: 9,760 people, 5.7% bought. "Significant, $p = 0.03$."

Many reviewers repeat the test. It is right: 0.028. But look at the first numbers, not at the last one. There are 20,000 people, so we expected 10,000 in each group:

$$
\chi^2 = \frac{240^2}{10{,}000} + \frac{240^2}{10{,}000} = 11.5
$$

A fair coin gives a split this uneven in 0.07% of cases. People are missing from B, or were added to A, and we do not know which people. So the p-value has no meaning (lesson 4.30).

### Report 2: the constant

"91% accuracy" at predicting which orders come back, and 9% of the orders do come back. Whoever says "no" to every order has 91%.

The model may still be useful. It may rank the orders well. But this report does not show it, and the question to the author is short: what does the constant score on the same rows?

### Report 3: too many hits

"2,000 test rows, 5% are false claims. We flag 500 and are right in 40% of them."

- False claims in the data: 5% of 2,000 is 100.
- False claims found: 40% of 500 is 200.

Two hundred hits among one hundred is impossible. At least one of the numbers comes from other rows. Perhaps the 5% is from all data, and the test set was made richer. Perhaps the 40% was measured in training. You cannot tell from here, and you do not have to: you ask.

This works for any report that gives a base rate, a number of flagged rows and a precision:

```python
def possible(rows, base, flagged, precision):
    yes = rows * base
    hits = flagged * precision
    fits = hits <= yes and flagged - hits <= rows - yes
    return {"yes in the data": yes, "hits claimed": hits, "recall": hits / yes,
            "times better than chance": precision / base, "possible": fits}
```

When the numbers *are* possible, you get the recall as a gift. Reports often leave it out when it is low.

### Report 4: the relatives

"Bookings of three years. Each guest has about four. Random split, 80 to 20. AUC 0.93."

Take one test row of a guest with four bookings. Each of the three others lands in the test part with chance 0.2. All three land there with chance $0.2^3 = 0.008$. So at least one is in training with chance

$$
1 - 0.2^3 = 99.2\%
$$

Nearly every test guest was already seen in training. If one column can recognise the guest, such as a guest number or a rare combination of city and room, the score is partly a memory test (lesson 4.3). A split by time is the honest one here.

The report has a second fault, in its last line: "Guests who use our app cancel less often, so we recommend bringing all guests to the app." The guests chose the app themselves. Loyal guests may simply like apps. This is a comparison, not a cause (lesson 4.27).

**What the four have in common.** None of them needed the code. The numbers were all in the report, and nobody had put them next to each other.

## 4. Three kinds of findings

Mark every finding with one of three words:

| Mark | Meaning | The author |
|---|---|---|
| **Blocks** | The decision may be wrong because of this | must answer before the decision |
| **Should fix** | The decision stands, the work gets better | does it, or says why not |
| **Taste** | I would do it differently | may ignore it |

A review with 30 equal remarks hides the one that matters. The author repairs them from the top, reaches number 12 by Thursday, and the blocking one was number 23. So put the blocking ones first, in the first lines, with the words "this blocks".

How do you tell the first two apart? Ask: **if this is as bad as it could be, would we do something else on Monday?** A missing baseline can be either. If the model costs nothing and only replaces a coin, it should be fixed. If the model costs a team half a year, and the simple rule may be just as good, it blocks.

And taste? Say that it is taste, or say nothing. Google's guide for code reviews uses the prefix "Nit:" for this, and its first rule is to approve a change once it clearly improves things, "even if the CL isn't perfect" (a CL is a proposed change; [*The Standard of Code Review*](https://google.github.io/eng-practices/review/reviewer/standard.html), read on 24 December 2026). The same holds for an analysis. The question is not "is this how I would do it?" but "can we decide with it?"

## 5. Write a question, with the evidence that would settle it

A finding in its worst form:

> This is leakage.

The author reads: you made a beginner's mistake. They also do not know which column you mean. Better:

> **Blocks.** `last_contact` is filled for 98% of those who left and for 3% of the others. When is it written? If it is written after the customer leaves, the score without this column is the one to look at.

It has three parts:

1. **What I saw**, with a number and a place. Everybody can check it.
2. **Why it matters** for the decision.
3. **What would settle it.** A date, a second score, a count.

The third part is the important one, because then **the author can also show that you are wrong.** Perhaps `last_contact` is written on the first of every month for everybody, and the empty cells have another reason. A verdict leaves only two ways out, to give in or to fight. A question with a test leaves a third: to look.

Two more habits. Write about the work and not about the person: "the split is random", not "you forgot". And say what is good, if it is true and specific: "the funnel on page two saved me an hour".

### Ask before you accuse

Some faults are only faults if something is true that you cannot see. Then the finding *is* the question: "Was the end date fixed before the start?" If the answer is yes, there is nothing to repair.

## 6. Rebuild one number

You cannot check everything in two hours. You can check one thing properly.

Choose the number that carries the decision: the 5.7% in group B, or the hits among the first 1,000. Start from the raw rows, **without the author's code**, and get it again. If you use their code, you repeat their mistakes and call it a confirmation.

Two outcomes:

- **You get the same number.** Now you know that the rows, the filter and the definition are as described. That is worth more than reading ten pages. Say so in the review.
- **You get another one.** Do not write "your number is wrong". Write how you counted. Often the difference is a definition: you counted people, they counted visits. This is the most useful finding of the review, whoever is right, because the next reader would have stumbled over it too.

If you cannot even start, because no one can say which rows went in, that is a finding of its own.

## 7. How much review?

By what a mistake costs and how easily you can go back. Not by the number of pages, and not by who wrote it.

| Work | If it is wrong | Way back | Review |
|---|---|---|---|
| A chart for a team meeting | A short discussion goes astray | Tomorrow | Ten minutes, one person |
| A call list for one month | 1,000 calls to the wrong people | Next month | Two hours, one person, one number rebuilt |
| New prices for all customers | Money and trust | Hard | Two people, one day, one of them from outside the team |

The times are examples. Lesson [10.32](../../10-mlops/advanced/32-the-model-record.md), section 4, uses the same idea to decide how many people must approve a model.

You can also put a number on it. Suppose the wrong price costs 200,000 euros, and you believe that one analysis in twenty has a fault of that kind. If a day of review by two people finds half of them, it saves $0.05 \times 0.5 \times 200{,}000 = 5{,}000$ euros on average. Two days of work cost less than that in most places. For the chart in the meeting the same sum says: ten minutes.

**What would change my mind:** a second safety net. If the new prices start in one city, with a holdout and a date to look again, a mistake costs a small part of the money. Then I review the *plan for going back* more carefully, and the analysis less.

## 8. You will be wrong too

You see the work for two hours. The author saw it for three weeks. Some of your findings will be mistakes. That is no reason to stay silent, only a reason to write well.

- **Say how sure you are.** "I am sure that the groups are uneven. I only suspect the redirect."
- **Let the author repair it.** If you rewrite their query, they have learned that you write queries.
- **Take a finding back where you made it.** If you wrote it in the document, write "I was wrong, the dates are fine" in the document. A finding withdrawn in private stays alive in public.

And if you disagree at the end? Then neither of you decides. The person who owns the decision gets both views in two sentences each, with the evidence that would settle it.

## 9. The third time, make it a rule

You have asked three people this year for the baseline. These are not three careless people. The way of working lets everybody forget it.

So change the way of working. For the findings of this course:

| Finding that comes back | Make it a rule |
|---|---|
| Nobody knows which rows were left out | the funnel of lesson 4.14 is on page one of the template |
| No baseline | the table of scores has a first row "simplest rule", and it may not be empty |
| Broken groups found late | the program checks the group sizes and shows no result if they are broken |
| Ten numbers, one of them green | the plan names the deciding number, and the report prints it first |

The third row is the best kind: nobody has to remember anything. Lesson 3.43 works out when such a check pays for the hours it costs, and when a template or a person is the better place for a rule.

If your team starts from nothing, do not invent a list. [REFORMS](https://reforms.cs.princeton.edu/) is a checklist for research that uses machine learning, with 32 items in 8 parts, agreed on by 19 researchers (read on 24 December 2026). It is too long for a monthly report. Take the five items that your last reviews would have needed.

## 10. The lab: two pages, two hours, no hints

Report 5 is the message from the beginning, shortened to two pages.

> Run it yourself: `python code/review_lab.py report 5`

Give yourself 30 minutes. Follow the order of section 2, use the pencil of section 3, and write a review with these parts:

```text
The decision, and my answer today:
Blocks:            (what I saw, why it matters, what would settle it)
Should fix:
Taste:
Checked and fine:
```

The last line is often left out. It tells the owner how far your "yes" reaches, and saves the next reviewer the same work.

Then compare:

> Run it yourself: `python code/review_lab.py check 5`

It prints the sums and one possible review. The report has three faults of different weight, and two things that are only taste. How to read the comparison:

- **You found a fault but gave it another mark.** Ask the question of section 4: would Monday change? If you have a good reason, keep your mark. The printed review is one opinion.
- **You missed one.** Look at which row of the table in section 2 it belongs to. That is the row to read more slowly next time.
- **You found something that is not on the list.** Write down what would settle it. If you cannot, it was a feeling, and it may still be right.
- **Most of your lines are taste.** Then you read the report as a writer and not as the person who must decide.

Afterwards take a report of your own, at least three months old, and review it in the same way. That is the harder exercise.

## 11. Where it breaks

- **You review the person.** The best colleague gets a quick yes, the new one gets 30 remarks. Let the cost of a mistake decide, as in section 7.
- **You rewrite the work in your own style.** The author changes 40 lines, the decision stays the same, and nobody looked at the label.
- **You find a small mistake early and relax.** The search ends. Finish the seven rows first.
- **The review arrives after the decision.** A half-finished review on Wednesday is worth more than a perfect one on Friday. Send the blocking finding as soon as you have it.
- **Nobody writes down what was accepted with open eyes.** "We know that the test ran for only one week, and we launch because going back is easy" is a good decision. Unwritten, it looks like a mistake in three months, and somebody will find it again.

## Exercises

**1. By hand.** Two groups of 5,050 and 4,950 people, planned half and half. Is that a problem? (Answer: $50^2/5{,}000 \times 2 = 1.0$. A fair coin gives a split at least this uneven in 32% of cases. No.)

**2. Possible or not?** 3,000 rows, 10% are yes, 400 are flagged, and the flags are right in 30% of cases. Can this be true? How good is it? (Answer: 120 hits among 300, so it is possible. The recall is 40%, and the flagged rows are three times richer than the average row. That can be useful. Next question: what does a simple rule find with 400 flags?)

**3. Two questions.** "Our forecast error is 4%. Last year's was 6%." What do you ask? (Answer: are these the same months and the same products? And what does the seasonal naive forecast score on the same rows? If this year is calmer, everybody's error fell.)

**4. A better finding.** Rewrite: "Your test is wrong, you looked every day." (One answer: "**Blocks.** The report has one p-value, and the log shows 14 looks. With daily looks a false win is far more likely than 5% (4.30). Was the end date fixed before the start? If not, can we read it once more on new weeks?")

**5. Harder.** A report lists ten numbers. One has $p = 0.03$, and the report recommends a launch because of it. How often does this happen when nothing works? What do you write? (Answer: $1 - 0.95^{10} = 40\%$, if the ten are independent. If they move together, it is less often, but still more than 5%. Ask which number was named in the plan, and suggest a new test in which this one decides alone.)

## Check yourself

<details>
<summary>Why do you check the label before the score?</summary>

The score is computed from the label. If the label or the moment is wrong, the score answers another question, and every remark about it is wasted.
</details>

<details>
<summary>The p-value in a report is computed correctly. Why is that not enough?</summary>

It assumes groups that were split as planned, one look and one number. Check the group sizes, the end date and how many numbers were tried.
</details>

<details>
<summary>What are the three parts of a good finding?</summary>

What you saw, with a number and a place. Why it matters for the decision. What evidence would settle it, also against you.
</details>

<details>
<summary>When does a finding block?</summary>

When we might do something else on Monday because of it. Everything else is "should fix" or taste.
</details>

<details>
<summary>You rebuild the main number and get another one. What do you write?</summary>

How you counted, step by step, and ask how they did it. The difference is often a definition, and one that other readers would miss too.
</details>

## Summary

- A review should give a safer decision and an author who knows more.
- Read decision, row and label, split, baseline, score, range, recommendation. Stop at the first one that breaks the work.
- Ten minutes with a pencil find broken groups, scores no better than a constant, impossible hits and relatives in training.
- Mark each finding: blocks, should fix or taste. Write what you saw, why it matters and what would settle it.
- Rebuild the one number that carries the decision. When a finding comes back a third time, make it a rule.

**Next: [4.41 Final Project: Predict, Forecast, Decide](41-final-project.md).** One shop, three questions, and data with traps in it. You will predict, forecast and decide. Three months later the owner wants to stop what you started.

## Further reading

- Kapoor and colleagues, [*REFORMS*](https://reforms.cs.princeton.edu/) (2024). The checklist, and a guide to each item.
- Kapoor and Narayanan, [*Leakage and the Reproducibility Crisis in ML-based Science*](https://reproducible.cs.princeton.edu/). The list of fields, and a sorting of the kinds of leaks.
- Google, [*Good Data Analysis*](https://developers.google.com/machine-learning/guides/good-data-analysis). See "Be both skeptic and champion".
- Google, [*The Standard of Code Review*](https://google.github.io/eng-practices/review/reviewer/standard.html). Progress before perfection.
