# 10.15 Labels: Guides, Agreement and Active Learning

After each call, the account team writes a short note. (Team and notes are invented.) The shop wants to know *why* customers stay away, so every note should get one reason: `delivery`, `quality`, `price` or `other`.

Two colleagues each label the same notes. One of them reads:

> Mugs arrived broken. Friendly.

The first writes `delivery`, because it broke on the way. The second writes `quality`, because the mug was broken. Neither was careless. **The question did not have one answer.** A model trained on their labels learns to guess which colleague was working that day.

Until now our label came for free: the order table says who bought within 30 days. Many labels have to be decided by a person, who costs time and makes mistakes.

By the end you will be able to:

- write a label guide, and measure whether two people read it the same way
- say when a second label is worth its price
- combine rough rules into labels, and use a model as one more labeller
- let a model choose what to label, without ruining your test set
- turn corrections by users into training data that you can trust

**You need:** lessons [10.5](../beginner/05-data-versions.md) and [10.6](../beginner/06-data-checks.md), and kappa from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/labels_lab.py`](../code/labels_lab.py). It was tried on invented notes only. All counts in this lesson are example numbers for sums by hand, not results.

## 1. Write the question first

The **label guide** says how to decide. Its first line is the decision that the label serves:

> The shop reads the counts per reason each month, and decides which team has to act.

This line settles our mug. If the warehouse has to act on broken goods, "broken on the way" is `quality`. If the shop had another decision to make, the same note could get another label.

For each class, write three things. Here is one of ours:

| Part | `quality` |
|---|---|
| Choose it when | The product was damaged, faulty or not as shown |
| Not when | The product is fine and came late: `delivery` |
| Border example | "Mugs arrived broken": `quality`, because the warehouse has to act |

Border examples do most of the work. Then answer three questions that people will otherwise answer in silence:

- **Two reasons in one note?** "Late, and too expensive." Take the first one, or allow several labels. Decide.
- **What is `other`?** A reason that is not on the list. "I cannot tell" gets its own answer, `unclear`. Count those notes and keep them out of training.
- **What may the labeller see?** Only the note. The model will not know that the customer never came back, so the labeller should not either.

**Test the guide like code.** Take 50 notes. Two people label them alone, without talking. Discuss the differences, and change the *guide*, not just the labels. Then repeat with 50 **new** notes.

Give the guide a version number, and store it with every label. A label made before a rule changed answers another question.

## 2. How much do two people agree?

### By hand

Two people label the same 100 notes. Rows are the first person, columns the second:

| | delivery | quality | price | other | Total |
|---|---|---|---|---|---|
| **delivery** | 30 | 8 | 0 | 2 | 40 |
| **quality** | 2 | 16 | 0 | 2 | 20 |
| **price** | 0 | 0 | 18 | 2 | 20 |
| **other** | 3 | 2 | 1 | 14 | 20 |
| **Total** | 35 | 26 | 19 | 20 | 100 |

They agree on the diagonal: $30 + 16 + 18 + 14 = 78$ of 100.

How much of that is luck? For kappa (lesson 7.5), multiply the two shares of each class, then add up:

$$
0.40 \times 0.35 + 0.20 \times 0.26 + 0.20 \times 0.19 + 0.20 \times 0.20 = 0.27
$$

$$
\kappa = \frac{0.78 - 0.27}{1 - 0.27} = 0.70
$$

Is 0.70 good? A well-known [survey on agreement](https://aclanthology.org/J08-4004/) says that 0.8 is a good value if you need a limit, and in the same place doubts that one limit fits all purposes. Use the number to compare two versions of your guide, and the table to see what to *do*.

There are 22 disagreements, and 8 of them sit in one cell: `delivery` for the first person, `quality` for the second. Read those 8 notes. If most say "arrived broken", one new line in the guide can repair up to a third of all disagreements.

### When one class is rare

Now both people also mark notes that mention an **injury**, for example a cut from a broken glass. Of 100 notes, each marks 5, and only 2 of these are the same.

- Agreement: 2 notes both yes, 92 both no. That is 94%.
- Luck: $0.05^2 + 0.95^2 = 0.905$. So $\kappa = (0.94 - 0.905)/0.095 = 0.37$.

94% sounded excellent. Now look at the class itself. Together they said "injury" ten times, and four of those ten had a partner: $2 \times 2/10 = 40\%$. Report this number for every class.

A kappa needs a range, like any score. `kappa_range` draws notes with replacement (lesson 2.14, Confidence intervals and the bootstrap). And **agreement is not truth**: two people with the same wrong habit agree perfectly.

## 3. What does a second label buy?

Say a labeller is right on 85% of yes-or-no questions. If three people vote, the majority is right when all three are, or exactly two:

$$
0.85^3 + 3 \times 0.85^2 \times 0.15 = 0.614 + 0.325 = 0.939
$$

That is 94% for three times the price. There is a cheaper way. Ask two people, and a third only if they differ. They differ in $2 \times 0.85 \times 0.15 = 25.5\%$ of cases, so you pay **2.26 labels per note** instead of 3, for the same 94%.

With 60% right, three votes reach only 65%. And the sum assumes that mistakes are independent. If all three read an unclear guide in the same way, they are wrong together, and voting makes the mistake look certain. So repair the guide first.

### Where should the money go?

Is it better to buy 2,260 notes with one label, or 1,000 notes with the careful method?

**For training, usually more notes.** A model averages over many examples, so scattered mistakes partly cancel. That stops being true when the mistakes have a pattern, like our mugs. To find out, train on half of your notes and on all of them. If the score still climbs, buy more.

**For the test set, better labels.** Take a yes-or-no task and labels that are 85% right. A model that is truly right 95% of the time gets a point when both are right or both are wrong. If their mistakes are independent, that is

$$
0.95 \times 0.85 + 0.05 \times 0.15 = 0.815
$$

A weaker one, right 90% of the time, gets $0.90 \times 0.85 + 0.10 \times 0.15 = 0.78$. The gap of 5 points has shrunk to 3.5. [Researchers estimated](https://arxiv.org/abs/2103.14749) that at least 3.3% of the test labels in ten widely used data sets are wrong, on average, and showed that this can change which model looks best.

So the test set gets two labels per note, and a third person decides the differences. Training notes get one label, and every tenth gets a second one, to show whether agreement drops over time.

## 4. Rules as labellers

You have 20,000 old notes and money for 500 labels. But if "expensive" is in the text, the reason is probably `price`. Write that as a small function that votes, or stays silent:

```python
RULES = {
    "says_late": lambda t: "delivery" if re.search(r"late|waiting|courier|address", t) else None,
    "says_damage": lambda t: "quality" if re.search(r"broke|crack|smash|came off", t) else None,
    ...
}
```

This is called a **labelling function**, and training on its votes is **weak supervision**. A well-known system for it is [Snorkel](https://arxiv.org/abs/1711.10160). It is free, but [its page](https://github.com/snorkel-team/snorkel) says that the team now works on a commercial platform.

### Combine by weight, not by count

A note asks "is this about quality?". One rule that is right 90% of the time says yes. Two rules that are right only 60% of the time say no. A plain vote gives no, 2 against 1.

Weigh each vote by the log of its odds, $\ln\frac{a}{1-a}$:

- yes: $\ln(0.9/0.1) = 2.20$
- no: $\ln(0.6/0.4) = 0.41$, twice, so 0.81

Yes wins. By Bayes' rule (lesson 2.9), independent pieces of evidence multiply their odds, so their logs add. (This starts from even odds. If only 10% of notes are about quality, first add $\ln(0.1/0.9) = -2.20$, and yes loses.) A rule that is right half the time gets weight 0, as it should.

### How good is each rule?

Check them on 200 random notes that people have labelled. There is also a surprising way that needs **no labels at all**. Take three rules that answer yes or no. Let $c = 2a - 1$, which is 1 for a perfect rule and 0 for a coin. Two rules agree when both are right or both are wrong. If their mistakes are independent, and each rule is better than a coin, then

$$
2 \times \text{agreement} - 1 = c_1 c_2
$$

Say the pairs agree on 74%, 66% and 62% of the notes. So $c_1c_2 = 0.48$, $c_1c_3 = 0.32$, $c_2c_3 = 0.24$. Multiply the first two and divide by the third:

$$
c_1^2 = \frac{0.48 \times 0.32}{0.24} = 0.64, \qquad c_1 = 0.8, \qquad a_1 = 0.9
$$

Then $c_2 = 0.6$ and $c_3 = 0.4$, so the others are right 80% and 70% of the time.

The weak point is the word *independent*. Two rules that search for the same words agree because they are copies, and the sum mistakes this for quality. Label the 200 notes anyway.

Three warnings:

- **Read what a rule catches.** Our rule for `late` also fires on "two p**late**s cracked". The lab keeps this mistake, so that you can find it.
- **Silence is not random.** The notes on which no rule votes are the unusual ones, and a model trained on the rest has never seen them.
- **Train a model on the result, but test it on labels by people.** A model can learn words that stand next to your rule words, and so go further than the rules. If the rules also made the test labels, you only measure how well it copies them.

## 5. Let the model choose

The tenth "came too late" teaches the model little. In **active learning** the model picks the notes that go to people next. Look at the **margin**, the gap between its best and second-best class:

| Note | delivery | quality | price | other | Margin |
|---|---|---|---|---|---|
| A | 0.90 | 0.05 | 0.03 | 0.02 | 0.85 |
| B | 0.48 | 0.45 | 0.04 | 0.03 | **0.03** |

Note B goes first, because the model hesitates.

The loop: label a random start, train, send the 20 notes with the smallest margin to people, repeat.

### The test set you must not use

After some rounds it is tempting to keep some of the labelled notes as a test. Look at what happens. A pool has 1,000 notes: 800 easy ones, where the model is right 98% of the time, and 200 hard ones, where it is right 60%. Its true accuracy is

$$
0.8 \times 0.98 + 0.2 \times 0.60 = 0.904
$$

Active learning picks 100 notes, 90 hard and 10 easy. On these, the model scores $0.1 \times 0.98 + 0.9 \times 0.60 = 0.638$. The model is right 90% of the time, and your report says 64%.

**So draw the test set at random, before the first round, and lock it.** No picked note ever enters it.

![Three streams of notes. Only the random one may enter the test set](../images/three-streams.svg)

If each note was picked with a *known* chance above zero, let it stand for one divided by that chance, and the bias goes away (`python code/labels_lab.py hand` shows the sum). "Take the 20 smallest margins" gives most notes no chance at all, so it cannot be repaired.

### Does it save labels?

Not always. A [study across models and tasks](https://arxiv.org/abs/1807.04801) found that the gains do not carry over reliably. [Another one](https://arxiv.org/abs/2107.02331) found that many methods did not beat random choice when a model answers questions about pictures.

Two things to watch:

- **Copies.** The 20 most uncertain notes can be 20 versions of one sentence. Take only one of each kind in a batch.
- **A cold start.** If the model has never seen an injury, it may be quite sure that the note is about `quality`. Search for rare classes by keyword too, and mark where these notes came from.

So compare on your own notes: the same number of labels, picked against random, scored on the locked test set. If picking does not win, choose at random.

## 6. A model as a labeller

Today the quickest labeller is a language model: give it the guide and a note, and ask for one of the reasons ([lesson 7.3](../../07-llm-applications/beginner/03-reliable-output.md)). Treat it as **one more person who joined the team**. It reads the same guide, takes the same agreement test, and gets a name and a version in the label table. A [test on 27 labelling tasks](https://arxiv.org/abs/2306.00176) with GPT-4 found that its quality varied by task, and says that such labels must be checked against people.

It differs from a person in three ways:

- **Its mistakes have a pattern.** It makes the same one 10,000 times. More of its labels do not average that out.
- **People follow it.** In [an experiment with crowd workers](https://aclanthology.org/2025.findings-acl.1323), showing the model's suggestion did not make people faster. They followed it often enough to change the share of each label, and models scored on those labels looked better. So for the test set, **people label before they see the model's answer.**
- **Notes leave the building.** Remove personal details, and check that the provider's terms allow you to train on its answers.

### Many cheap labels and a few good ones

The model labels 10,000 notes and says that 30% are about quality. To check, draw 200 more notes at random, and let people label them blind. On these 200:

- the model says yes and people say no: 16 notes
- the model says no and people say yes: 4 notes

So the model counts too many, by $(16 - 4)/200 = 6$ points. Take that off: $30 - 6 = 24\%$.

And the range? For each note, "people minus model" is $-1$, $+1$ or 0. Its average is $-0.06$, and its variance is $20/200 - 0.06^2 = 0.0964$. So its standard error is $\sqrt{0.0964/200} = 0.0220$. The 10,000 model labels add a little: $\sqrt{0.3 \times 0.7/10000} = 0.0046$. Together:

$$
\sqrt{0.0220^2 + 0.0046^2} = 0.0224, \qquad 24\% \pm 1.96 \times 2.24 = 24\% \pm 4.4 \text{ points}
$$

The 200 human labels alone would say, for example, 26% $\pm$ 6.1 points. The model made the range narrower, and its mistakes were taken out. This is called [prediction-powered inference](https://arxiv.org/abs/2301.09633). It needs no belief in the model: a bad one only gives you a wide range.

## 7. Corrections by users

After each call, a small page now suggests a reason, and the team can change it. Each change is a free label. There are two traps.

**Silence is not a yes.** In one month there are 1,000 suggestions. The team changes 100 and leaves 900. Is the model wrong 10% of the time? Take 100 of the 900 untouched ones at random and label them with care. Suppose that 12 are wrong. Then about $0.12 \times 900 = 108$ mistakes went by unseen:

$$
\frac{100 + 108}{1000} = 20.8\%
$$

If you train on "untouched means right", you teach the model 108 of its own mistakes.

**Corrections are a strange sample.** Each one is a case that somebody noticed. Use them for training, next to normal data, and never as a test.

So write down what happened, not only the result:

| Field | Why |
|---|---|
| note id, customer id | all notes of one customer stay on one side of the split |
| suggested reason, model version | which model was corrected |
| action: changed, confirmed, not touched | only the first two are labels |
| new reason, guide version, who, when | the label, what it means, whose habit it is |

A "correct" button costs one click and turns silence into an answer. And for a small random share of calls, say 5%, show **no** suggestion and ask for the reason. These labels are free of the model's influence.

Now close the loop. Corrections collect in a queue. A person checks them against the guide, because users make mistakes too. The accepted ones become a new data version (lesson 10.5). The retrained model has to pass a gate on random notes (lesson [10.16](16-the-model-gate.md)) before anyone sees its suggestions.

## 8. Build it, then use a tool

The heart of the code is the table and its kappa:

```python
def kappa(counts):
    share = np.asarray(counts, float) / np.sum(counts)
    luck = float(share.sum(axis=1) @ share.sum(axis=0))
    return float("nan") if luck == 1 else (float(np.trace(share)) - luck) / (1 - luck)
```

The `@` multiplies the two people's shares class by class and adds up, as we did by hand. If both used only one class, luck explains everything and kappa has no value. scikit-learn has the same thing as [`cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).

For the labelling itself, start with a spreadsheet, one file per person. Later, look at a tool. (Pages read on 23 December 2026.)

- [Label Studio](https://labelstud.io/guide/label_studio_compare) gives you a page for labelling, and the free edition can show suggestions from your model. By its own comparison, agreement scores belong to the paid editions. So export the labels and use your `kappa`.
- [cleanlab](https://github.com/cleanlab/cleanlab) looks for labels that are probably wrong. It needs predictions from a model that did not train on the same row (cross-validation, lesson 4.8), or the model has already learned the mistake. Read the notes on its list again before you delete any.

## 9. The lab

All notes and people in the lab are invented. It shows how the methods behave when we know the truth, and nothing about your labellers.

> Run it yourself: `python code/labels_lab.py agree`

Two people, before and after the rule about broken goods. Compare the tables cell by cell. The rule should repair one cell and leave most others alone.

> Run it yourself: `python code/labels_lab.py rules`

Which rule would you delete? Compare the plain vote with the weighted vote. In the last part, one voter copies another half of the time. Which estimates move away from the truth?

> Run it yourself: `python code/labels_lab.py active`

Three ways to spend the same labels: random, picked, and picked without copies. The invented notes repeat the same sentences, so copies are far more common than in real life. If "picked" loses and "no copies" does not, copies were the reason. The last line scores the same models twice, on the notes they asked for and on the random test set.

> Run it yourself: `python code/labels_lab.py correct`

The correction of section 6, 1,000 times with a known truth. The range should hold it in about 95% of the rounds. Compare its width with that of the human labels alone.

## 10. Where it breaks

**The guide changes, and the old labels stay.** Relabel the classes that changed, or leave out the old rows. The guide version tells you which they are.

**The world gets a new reason,** such as a new payment page. Every tool here will press it into `other`. Read a few of those each month.

**The honest answer is that people differ.** Is a note "rude"? Careful people may never agree. Keep both labels, and report how large the disagreement is.

## Exercises

**1. Kappa.** Two people label 50 notes with yes or no. Both say yes on 20, both say no on 15. The first alone says yes on 10, the second alone on 5. What is kappa? (Answer: agreement is $35/50 = 0.70$. Yes shares are 0.6 and 0.5, so luck is $0.6 \times 0.5 + 0.4 \times 0.5 = 0.50$. Kappa is $0.20/0.50 = 0.40$.)

**2. Correct a share.** A model marks 12% of 50,000 notes as `price`. On 400 random notes, it says yes and people say no on 6, and the other way round on 14. What is your estimate? (Answer: people minus model is $(14 - 6)/400 = +2$ points, so 14%. The variance is $20/400 - 0.02^2 = 0.0496$ and the standard error $\sqrt{0.0496/400} = 0.0111$. The model's own part is tiny, so the range is about $\pm 2.2$ points.)

**3. Harder.** Write a guide for a label in your own work. Get two people to label 50 items alone. Find the largest cell off the diagonal, add one rule, and repeat with 50 new items. Report both kappas with their ranges. Could the improvement be luck?

## Check yourself

<details>
<summary>Why may the notes chosen by active learning not be used as a test?</summary>

They were chosen because the model finds them hard. Only a random sample, drawn beforehand, describes the notes that really arrive.
</details>

<details>
<summary>Users corrected 5% of the suggestions. Is the model right 95% of the time?</summary>

You do not know. Label a random sample of the untouched ones and add those mistakes.
</details>

## Summary

- Start a label guide with the decision it serves. Border examples and a version number make it useful.
- Read the table of disagreements before you quote kappa. One large cell is a missing rule. Report the agreement for each rare class.
- Ask for a third label only when two differ, and spend that care on the test set.
- Rules, language models and users are all labellers. Measure each one against people on a random sample, and store who made each label.
- A model may choose what to train on. It may never choose what it is tested on.

**Next: [10.16 Is the New Model Good Enough?](16-the-model-gate.md)** The features and the labels can be trusted. The pipeline trains a new model on them, and its score is a little better. Should it replace the old one?

## Further reading

- Artstein and Poesio, [*Inter-Coder Agreement for Computational Linguistics*](https://aclanthology.org/J08-4004/) (2008). What the agreement numbers mean, and how skewed classes affect them.
- Farquhar, Gal and Rainforth, [*On Statistical Bias in Active Learning*](https://arxiv.org/abs/2101.11665) (2021). When the biased choice harms the training, and weights that repair it.
