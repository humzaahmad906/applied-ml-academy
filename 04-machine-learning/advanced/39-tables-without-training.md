# 4.39 Tables Without Training: TabPFN and Its Family

A clinic wants to know which patients will miss their appointment. It has 400 rows and one week. (This is an example.)

Boosting has settings to choose, and with 400 rows the choice is shaky: another split of the same rows may prefer other settings. But people have solved thousands of small tables before this one. Could a model learn from *solving tables*, and bring that skill to yours?

There is a family of models that does this. You give it your rows and a new row, and it answers in one pass. Nothing is trained on your table.

By the end you will be able to:

- say what `fit` means for a model that never learns from your table
- work out a vote of rows by hand
- explain three designs: rows as tokens, cells as tokens, and three stages
- estimate the cost from the number of rows and columns
- decide if you may use such a model at work, and if you should

**You need:** lessons [4.9](../beginner/09-trees-and-forests.md), [4.10](../beginner/10-gradient-boosting.md) and [4.12](../beginner/12-calibration.md). **This lesson needs another course.** It uses attention, which is taught in [lesson 6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md). If that is new to you, go on to [4.40](40-reviewing-the-work-of-others.md) and come back later. Nothing after this lesson needs it. **Time:** about 2.5 hours with the lab.

The code is in [`code/in_context_lab.py`](../code/in_context_lab.py). All facts about models were read on 25 December 2026.

## 1. What it has to beat

A new method needs a rival. For the clinic there are two: a logistic regression, and the boosting model of lesson 4.10 with a small search over its settings. If the new model does not beat them on the same frozen split, you are done.

## 2. Two ways to use rows

You know the first way. Training looks at your rows and changes numbers inside the model, such as the cuts of a tree. Then the rows can go. The model holds what it learned.

The second way leaves the model as it is. The rows become part of the *question*: "Here are 400 patients, and whether they came. Here is a new one. Will this one come?" Learning from examples inside the question, with fixed weights, is called **in-context learning**.

A network that was trained for this on artificial tables is a **prior-data fitted network**, or PFN. That is where the name TabPFN comes from.

![Above, your rows train a model. Below, a network that others trained once gets your rows and the new row together](../images/fit-or-one-pass.svg)

In the lower row nothing is trained on your table: your rows are part of the question.

On the left, somebody trained a network once, on millions of artificial tables. Its weights are the same for every user. Your rows and the new row go in together from below. So "fitting" only stores and prepares the rows.

## 3. A vote of rows, by hand

How can a network with fixed weights use rows that it has never seen? Let the rows vote.

Take the six people of lesson 4.9, with their age and whether they bought. A new person is 33. Give each known person a score: minus the distance in years, divided by 5. The weight is $e^{\text{score}}$, and the share is the weight divided by the sum of all weights. That is a softmax.

| Age | Distance | Weight | Share | Bought |
|---|---|---|---|---|
| 20 | 13 | 0.0743 | 0.041 | 0 |
| 25 | 8 | 0.2019 | 0.110 | 0 |
| 30 | 3 | 0.5488 | 0.299 | 1 |
| 35 | 2 | 0.6703 | 0.366 | 1 |
| 40 | 7 | 0.2466 | 0.135 | 0 |
| 45 | 12 | 0.0907 | 0.050 | 1 |

The weights add up to 1.8326. The people who bought hold $0.5488 + 0.6703 + 0.0907 = 1.3098$ of it. So the chance is

$$
\frac{1.3098}{1.8326} = 0.715
$$

The three nearest neighbours (35, 30 and 40) would say $2/3 = 0.667$. The vote is softer: everybody counts, and near people count more.

**This is attention.** The new row asks (query), each known row can be found by its age (key), and it hands over its label (value).

Two things were our choice: the distance in years, and the number 5. With thirty columns, which ones should count, and how much? A trained network does not get this rule from us. It *learns* what "near" means, from millions of tables.

The real thing is not far away. In TabPFN-3 the last step of a classification is such a vote. The new row compares itself with the known rows, and the answer is a weighted average of their labels ([report](https://arxiv.org/abs/2605.13986), section 2.2). What it compares is no longer the age, but a vector that many layers have prepared.

## 4. Where do millions of tables come from?

Real tables are few, often private, and may sit in your test. So the authors make tables. The recipe is called the **prior**:

1. Draw a small random graph of causes. Some nodes push others.
2. Let random numbers flow through it, one flow for each row.
3. Pick some nodes as columns and one as the label. Hide the rest.
4. Add noise, gaps and odd scales.

**By hand.** One hidden cause $z$. Column A is $2z$ plus noise, column B is $z^2$ plus noise, and the label is 1 if $z > -0.5$. Three rows:

| $z$ (hidden) | Noise in A, B | A | B | Label |
|---|---|---|---|---|
| 1 | 0.1, 0 | 2.1 | 1.0 | 1 |
| -1 | -0.2, 0.1 | -2.2 | 1.1 | 0 |
| 0 | 0.3, 0.1 | 0.3 | 0.1 | 1 |

The network sees only A, B and some of the labels. It must guess the hidden labels, and the loss is the log loss that you know. The next table has another graph, so remembering a rule does not help. What helps is a skill: find out from the known rows what matters *here*.

TabPFN version 2 was trained on about [100 million artificial tables](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/).

The word *prior* is the one of [lesson 4.36](36-bayesian-models.md): what the model believes before it sees your rows. Here it is a program that makes tables. If it never makes a kind of pattern, the network has never practised it. The lab in section 9 tests this.

## 5. How the table enters the network

A transformer reads a list of tokens, and a table is not a list. The three generations of these models differ mainly in what they turn into a token.

### Rows as tokens (2022)

In the [first TabPFN](https://arxiv.org/abs/2207.01848), one row became one vector, together with its label. Then rows looked at rows, in 12 layers.

This is cheap, because 1,000 rows are 1,000 tokens. But all columns are squeezed into one vector in the first step, before anything has looked at the data. That step has to work for any table, whatever its columns mean. The model was made for up to 1,000 rows and 100 columns, all of them numbers.

### Cells as tokens (2025)

In version 2, each *cell* is a token. It knows its column and its row. One layer has three parts:

1. **Along the row.** The cells of one person look at each other: which columns matter together?
2. **Down the column.** The cells of one column look at each other: which people are alike here?
3. **A small feed-forward network** for each cell.

![One layer of TabPFN version 2: attention between the cells of a row, then attention between the cells of a column, then a small network, twelve times; the output is a distribution](../images/tabpfn-v2-layer.png)

<sub>Picture: [Figure 1b of "Accurate predictions on small data with a tabular foundation model"](https://www.nature.com/articles/s41586-024-08328-6) by Hollmann et al., Nature 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped to panel b and resized.</sub>

Look at the two attention steps: the first goes along a row, the second goes down a column.

In the figure, *feature* means column and *sample* means row. The last column, $y$, holds the label, and its unknown cell is what the network fills. MLP is the feed-forward part. The example predicts a number, so the output on the right is a whole distribution, not one value.

Versions 2.5 and 2.6 keep this design. They put several columns into one token to save work.

### Three stages (2025 and 2026)

Cells are thorough, but there are many of them. [TabICL](https://arxiv.org/abs/2502.05564), from another group, split the work, and [TabPFN-3](https://arxiv.org/abs/2605.13986) took over the idea:

1. **Describe each column by itself.** Is 33 high or low *in this column*? The column's cells exchange information, but only through a few helper vectors (section 6).
2. **Press a row into one vector.** Some extra summary tokens are added to the row, and they and the cells look at each other. Then only the summary tokens are kept. In TabPFN-3 there are 4 with 128 numbers each, so a row becomes $4 \times 128 = 512$ numbers. In [TabPFN-3.5](https://arxiv.org/abs/2609.17895) there are 8, so 1,024.
3. **Rows look at rows**, as in 2022. TabPFN-3 has 24 layers of this.

![Three designs side by side: one token for each row, one for each cell, and columns first and then rows](../images/three-ways-to-read-a-table.svg)

The third design brings back the rows of the first, but only after each column has been understood by itself.

Read each design from bottom to top. The colour in the small table shows what one token covers.

### Two rules that all of them share

**The order of the rows does not matter.** A language model needs a position for each token, because the order of words carries meaning. Rows can be shuffled without changing what they say, so they get no position. The order of the *columns* can still move the answer a little. The tool softens this: by default TabPFN-3.5 asks eight times, with the table arranged differently, and combines the answers.

**New rows look at known rows, and never at each other.** In the figure from Nature, the pink arrows only arrive at the test row. None leave it. So the answer for one patient does not depend on who else is asked at the same time.

## 6. What it costs, by hand

Attention compares pairs, so count pairs. Take 10,000 rows and 100 columns.

**Cells, down every column.** Each column has $10{,}000^2 = 10^8$ pairs, and there are 100 columns:

$$
10{,}000^2 \times 100 = 10^{10} \text{ pairs in one layer}
$$

Looking along the rows adds only $10{,}000 \times 100^2 = 10^8$. The rows are the problem, because their number is squared.

**Whole rows as tokens.** $10{,}000^2 = 10^8$ pairs, 100 times fewer.

**Stage 1 without the square.** The third design also has to look down each column. It does this with 128 helper vectors for each column. First the helpers read all the rows. Then all the rows read the helpers. That is two passes with $10{,}000 \times 128$ pairs, in 100 columns:

$$
2 \times 10{,}000 \times 128 \times 100 = 2.56 \times 10^8
$$

This grows with the rows and not with their square.

So the design went from rows to cells and back to rows, to reach large tables. The authors of TabPFN-3 say why: attention over cells "becomes prohibitively expensive as the dataset size grows".

These are counts of pairs, not seconds. They leave out layers, width and the grouping of columns.

## 7. The family on one page

| Model | Date | Tokens | Size of the network | Recommended up to | Weights |
|---|---|---|---|---|---|
| [TabPFN](https://arxiv.org/abs/2207.01848) | July 2022 | rows | 12 layers, width 512, 4 heads | 1,000 rows, 100 columns | replaced by version 2 |
| [TabPFN v2](https://www.nature.com/articles/s41586-024-08328-6) | January 2025 | cells | 12 layers | 10,000 rows, 500 columns | Apache 2.0 with an attribution clause |
| [TabPFN-2.5](https://arxiv.org/abs/2511.08667) | November 2025 | cells, in groups | 18 layers for numbers, 24 for classes | 50,000 rows, 2,000 columns | non-commercial |
| [TabICLv2](https://arxiv.org/abs/2602.11139) | February 2026 | three stages | about 28M parameters | see its page | [BSD 3-clause](https://huggingface.co/jingang/TabICL) |
| [TabPFN-3](https://arxiv.org/abs/2605.13986) | May 2026 | three stages | 24 layers on rows, width 512, 8 heads | 1,000,000 rows, 2,000 columns, not both at once | non-commercial |
| [TabPFN-3.5](https://arxiv.org/abs/2609.17895) | September 2026 | three stages | width 1,024, 16 heads, 220M parameters (Fast: 84M) | 1,000,000 rows, 6,000 columns | non-commercial |
| [TabPFN-4](https://docs.priorlabs.ai/models) | December 2026 | not described | not described | 10,000,000 rows (limit of the service) | no download yet |

**TabPFN-4** came out on [1 December 2026](https://docs.priorlabs.ai/changelog). You use it through a service of its makers, not as a download. They write that its time now grows more slowly than the square of the rows, and they announce [open weights for 2027](https://priorlabs.ai/blog-posts/tabpfn-4). We found no description of its design, so we cannot say which column of our picture it belongs to.

Each report calls its own model the best on a public ranking such as TabArena. That is the claim of the authors. It does not replace your own test.

## 8. The tool people use

The package is [`tabpfn`](https://github.com/PriorLabs/TabPFN) (version 10.5.0 of 16 December 2026, code under Apache 2.0). It looks like scikit-learn:

```python
from tabpfn import TabPFNClassifier              # uv pip install tabpfn

model = TabPFNClassifier()                       # downloads the newest open weights on first use
model.fit(X_train, y_train)                      # prepares and stores the rows, trains nothing
chance = model.predict_proba(X_test)[:, 1]       # known and new rows go through the network
```

This follows the project's own page and has not been run. Four things to know:

- **The default needs a login.** On first use a browser opens, and you accept a licence. Read section 10 before you click.
- **For freer weights, take version 2:**

  ```python
  from tabpfn.constants import ModelVersion

  model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
  ```

- **Ask for all new rows in one call.** By default every call reads the training rows again. By their page, 100 calls for 100 rows are almost 100 times slower than one call. If you must answer one by one, `fit_mode="fit_with_cache"` keeps what the network computed from the known rows.
- **Do not scale the columns or turn categories into 0 and 1 first.** The package does its own preparation.

## 9. The lab: a tiny one of our own

The lab builds the first design, rows as tokens, small enough for a laptop. A known row is a vector for its two columns plus a vector for its label. A new row gets a learned "no label" vector in its place. The rule of section 5 takes one line:

```python
known = h[:, :n_known]                                 # nobody can look at a new row
rows = rows + self.attention(h, known, known, need_weights=False)[0]
```

All rows ask. Only the known rows can be read.

The prior has two worlds. In **lines**, the label depends on which side of a random line a row lies. In **rings**, it is 1 inside a random circle. Every table has a new line or a new circle, 64 known rows, 32 new ones, and 10% wrong labels.

> Run it yourself: `python code/in_context_lab.py check`

This checks the hand sums and the two rules, on a network that knows nothing yet: shuffled known rows give the same answers, and a row gets the same answer alone and among 32.

> Run it yourself: `python code/in_context_lab.py`

This trains on lines only. Then it draws 200 new tables from each world and compares four methods on the same rows: the share of ones among the known rows (base rate), a logistic regression fitted on the 64 rows, the 5 nearest neighbours, and the tiny network. The score is the log loss on the new rows. The ranges come from a bootstrap over whole tables ([lesson 2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md)), because the 32 rows of one table share one rule.

> Run it yourself: `python code/in_context_lab.py --train both`

**How the test stays honest.** The test tables come from another seed than the training tables. We did not tune any method.

**How to read it**

- **What is possible?** Somebody who knew the true rule would still meet 10% wrong labels. They would say 0.9 or 0.1 and score $-(0.9 \ln 0.9 + 0.1 \ln 0.1) = 0.325$ on average. Nobody can do much better than that, so measure the distance to it.
- **New tables with lines.** Logistic regression has exactly the right form here, and it is fitted on each table. If the network comes close *without fitting*, that is the success. It has learned how to find a line.
- **New tables with rings, after training on lines.** Expect trouble. The network has only practised worlds where one straight cut explains everything. Logistic regression fails here too, for the same reason. The nearest neighbours assume no shape, so watch them. Look at their column *right* too, the share of correct answers. When all five neighbours agree, this method says 0 or 1. The script changes that to 0.01 or 0.99, but one such answer that is wrong still costs $-\ln 0.01 = 4.6$. So their log loss can be poor although most of their answers are right.
- **Rings after `--train both`.** If the loss on rings falls, the gap was in the prior and not in the design. Then look at lines again: did the wider prior cost anything there?
- **Near the base rate everywhere** means that the training was too short. Raise it with `--steps 4000`.

The tiny network accepts exactly two columns, because its first layer has a fixed size. In the cell design, a third column is only more tokens.

## 10. Where it breaks

**Licence.** The weights of 2.5, 2.6, 3 and 3.5 are for non-commercial use. By the [3.5 report](https://arxiv.org/abs/2609.17895), a company may test the model on its own data. It may not use the model *or its outputs* in production, for clients, or as input to internal commercial decisions, without a paid licence. Ask before a pilot, not after. TabPFN v2 and TabICLv2 have freer licences.

**Price per answer.** A tree answers with a few comparisons. Here every answer needs the known rows, or a cache computed from them. So your table goes to production with the model, personal data included. If a patient asks you to delete their row, the "model" changes. With a hosted service, the rows also leave your house.

**Time and groups.** The network treats rows as separate cases from one world. Tables with a time order or several rows per customer break that. The authors of 3.5 write about their harder benchmark: "Tuned and ensembled MLPs retain the highest performance on grouped, temporal, and large datasets", although the gap has become much smaller. The makers of TabPFN-4 say that it leads there too. That is again their own test.

**Leaks.** All rules from [lesson 4.3](../beginner/03-splits-and-leakage.md) stay. A column that is only known after the appointment fools this model as well as any other.

**Hardware.** A GPU is recommended, and an older one with about 8 GB often does. On a CPU the package allows up to 5,000 rows for versions 3 and 3.5, and 1,000 for older ones.

**Explaining.** There is no rule to read. The tools of [lesson 4.17](../intermediate/17-explanations-and-fairness.md) still work from outside, because they only ask the model many questions. But each question costs a pass through the network.

## 11. Which one?

| Your situation | Start with |
|---|---|
| Under some thousand rows, no time for tuning, licence allowed | a tabular foundation model, next to a logistic regression and boosting |
| Hundreds of thousands of rows, and boosting already runs | boosting. Test the other one if a small gain is worth a GPU |
| An answer in milliseconds, or on a small device | boosting or a linear model |
| People must read and check the rule | a linear model or a small tree |
| Data may not leave the house | local weights with a licence that fits, never a hosted service |

**Back to the clinic.** 400 rows fit any of these models, even on a CPU. The clinic would act on the answers, by phoning people. That is not a test any more, so the non-commercial weights need a paid licence or a clear yes from their owner. Version 2 can be tried without that question.

Plan the week like this. Day 1: freeze the split, and score the base rate and a logistic regression. Day 2: boosting with a small search. Day 3: TabPFN v2, one call. Then compare log loss with ranges from the same rows, as in [lesson 4.8](../beginner/08-cross-validation.md), and check the probabilities as in lesson 4.12.

What would change your mind? If the range of the difference includes zero, take the logistic regression: the desk can read it, and it needs no patient rows in production. With 400 rows the ranges are wide, so this can easily happen.

## Exercises

**1. Vote again.** A new person is 44. Use the rule of section 3. (Answer: the weights are $e^{-4.8} = 0.0082$, $e^{-3.8} = 0.0224$, $e^{-2.8} = 0.0608$, $e^{-1.8} = 0.1653$, $e^{-0.8} = 0.4493$ and $e^{-0.2} = 0.8187$. They add up to 1.5247. The buyers hold $0.0608 + 0.1653 + 0.8187 = 1.0448$, so the chance is 0.685.)

**2. Count pairs.** You have 1,000 rows and 20 columns. How many pairs does a layer have for cells down the columns, and for whole rows? Do you need the third design here? (Answer: $1{,}000^2 \times 20 = 2 \times 10^7$ against $10^6$. No. It is 20 times more, but both numbers are small. The gain grows with the columns, and it matters when there are many rows.)

**3. Find the mistake.** A colleague scales all columns with the mean of the full table before the split, "because the model does not train anyway". What is wrong? (Answer: the known rows then carry information from the test rows. No training does not mean no leak.)

**4. Harder.** Add a third world of your own to `make_task`, for example two stripes. Before you run it, write down which of the two trainings will cope better, and why. (Hint: ask which practised world looks most like yours *near a single new row*.)

## Check yourself

<details>
<summary>What does <code>fit</code> do in TabPFN?</summary>

It prepares and stores your rows. The weights of the network do not change.
</details>

<details>
<summary>Why do the rows get no position?</summary>

Because the order of the rows in a table means nothing. Without a position, shuffled rows give the same answer.
</details>

<details>
<summary>Why may new rows not see each other?</summary>

Otherwise the answer for one person would depend on who else is in the same call.
</details>

<details>
<summary>What is the prior here, and why should you care?</summary>

The program that makes the artificial tables. It decides which patterns the network has practised. If your table follows a pattern that the prior never makes, expect a poor answer.
</details>

<details>
<summary>When is boosting the better choice?</summary>

With very many rows, when answers must come in milliseconds, when the rows may not go to production, or when the licence does not allow the other model.
</details>

## Summary

- These models learn once, from millions of artificial tables, how to solve a table. Your rows are part of the question, and `fit` trains nothing.
- The core is a vote: near rows count more, and the network has learned what "near" means.
- The first design used rows as tokens, the second cells. The third describes columns, presses each row into one vector, and lets rows look at rows.
- Cells cost the square of the rows in every column. Helper vectors and whole rows bring that down.
- Read the licence first, keep your split honest, and always run a logistic regression and boosting beside it.

**Next: [4.40 Reviewing the Work of Others](40-reviewing-the-work-of-others.md).** You can choose and test a method of your own, even one that came out this autumn. A senior spends as much time on the work of others: their tables, their numbers and their decisions.

## Further reading

- Hollmann and others, [*Accurate predictions on small data with a tabular foundation model*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) (Nature, 2025). The part on artificial tables is clear and has a good figure.
- Grinsztajn and others, [*TabPFN-3: Technical Report*](https://arxiv.org/abs/2605.13986) (2026). Section 2 explains the three stages and the vote at the end.
