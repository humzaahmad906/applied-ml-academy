# 2.9 Conditional Probability and Bayes

A fraud alarm catches 90% of fraud. It rings for a payment. What is the chance that this payment is fraud? Most people say 90%, or something close. With ordinary numbers for the rest of the problem, the right answer is about 15%.

They answered a different question. This lesson is about telling the two questions apart, and turning the one you can measure into the one you need.

By the end you will be able to:

- solve a "it rang, now what?" problem with a table of counts
- derive Bayes' rule from counting, and solve the same problem with odds
- say when two pieces of evidence can be multiplied, and when they cannot
- build a small spam scorer and explain why it is too sure of itself
- correct a probability when fraud becomes rarer or more common

**You need:** fractions, and logs from [lesson 2.6](06-chain-rule-exp-log.md). **Time:** about 2 hours with the lab.

The code is in [`code/bayes_lab.py`](../code/bayes_lab.py). It needs only NumPy.

## 1. The problem

Here is the full description of our example alarm:

- 1% of payments are fraud.
- When a payment is fraud, the alarm rings 90% of the time.
- When a payment is good, the alarm still rings 5% of the time.

The alarm rings, and someone must decide whether to block the payment. At 90%, blocking is easy to defend. At 15%, most blocks hit an honest customer.

The simple method is to read the 90% off the description. It fails, because that 90% was measured **among frauds**, and we are looking at a payment **among rings**. Those are two different groups.

## 2. A probability is a share of rows

Think of a table with one row for each payment. A **probability** is the share of rows where something is true. If 100 rows in 10,000 are fraud, then the probability of fraud is $P(F) = 100/10{,}000 = 0.01$. We call something that is true or false for each row an **event**.

This picture gives us three rules:

- **Not.** Every row is either fraud or not, so $P(\text{not } F) = 1 - P(F)$.
- **And.** $P(A \text{ and } B)$ is the share of all rows where both are true. It is never larger than $P(A)$ or $P(B)$.
- **Or.** $P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$. Adding the two counts takes the rows with both twice, so remove them once.

## 3. "Given" means throw rows away

The bar in $P(F \mid R)$ is read as "given". $P(F \mid R)$ is the chance of fraud, given that the alarm rang.

**Throw away every row where the alarm did not ring. Then ask what share of the remaining rows is fraud.**

$$
P(F \mid R) = \frac{\text{rows with fraud and a ring}}{\text{rows with a ring}} = \frac{P(F \text{ and } R)}{P(R)}
$$

The second form divides top and bottom by the total number of rows. It needs $P(R) > 0$, because an empty table has no shares.

Now compare the two questions:

| Written | Rows we keep | Question |
|---|---|---|
| $P(R \mid F)$ | the frauds | Of the frauds, how many ring? |
| $P(F \mid R)$ | the rings | Of the rings, how many are fraud? |

The top of the fraction is the same in both: rows with fraud **and** a ring. The bottom is different. That is the whole gap between 90% and 15%.

In normal speech, "90% of frauds ring" and "90% of rings are fraud" sound nearly alike. When you read a percentage, ask: **a percentage of what?**

## 4. Solve it with a table

Take 10,000 payments and follow the description.

- 1% are fraud: $10{,}000 \times 0.01 = 100$. The other 9,900 are good.
- 90% of the frauds ring: $100 \times 0.9 = 90$. The other 10 are silent.
- 5% of the good ones ring: $9{,}900 \times 0.05 = 495$. The other 9,405 are silent.

| | Rings | Silent | Total |
|---|---|---|---|
| Fraud | 90 | 10 | 100 |
| Good | 495 | 9,405 | 9,900 |
| Total | 585 | 9,415 | 10,000 |

It rang, so throw away the silent column. We keep 585 rows, and 90 are fraud:

$$
P(F \mid R) = \frac{90}{585} = 0.154
$$

![10,000 payments split into fraud and good, and then into rings and silence](../images/bayes-counting.svg)

The alarm is wrong on only 5% of good payments, but there are 99 good payments for each fraud. A small share of a big group beats a large share of a small one.

Is the alarm useless? No. The ring moved the chance from 1% to 15.4%. And when the alarm is silent, the chance falls to $10/9{,}415$, about 0.1%.

The starting share, 1%, is called the **base rate**. Forgetting it is called the **base rate fallacy**. Course 4 will call 90 of 585 the *precision* of the alarm, and the 90% its *recall*.

## 5. Bayes' rule, from the same table

Now write the same steps with letters. Start from the meaning of "given", in both directions:

$$
P(F \mid R) = \frac{P(F \text{ and } R)}{P(R)}, \qquad P(R \mid F) = \frac{P(F \text{ and } R)}{P(F)}
$$

Multiply the second one by $P(F)$. This is allowed because $P(F)$ is not zero:

$$
P(F \text{ and } R) = P(R \mid F)\,P(F)
$$

Put this in the first equation:

$$
P(F \mid R) = \frac{P(R \mid F)\,P(F)}{P(R)}
$$

This is **Bayes' rule**. We counted one box, fraud and ring, in two ways.

We still need $P(R)$. Every ring comes from a fraud or from a good payment, never from both, so the two boxes add up:

$$
P(R) = P(R \mid F)\,P(F) + P(R \mid \text{good})\,P(\text{good})
$$

This is the **law of total probability**. It works for any set of groups, as long as each row is in exactly one. With our numbers:

$$
P(R) = 0.9 \times 0.01 + 0.05 \times 0.99 = 0.0585, \qquad P(F \mid R) = \frac{0.009}{0.0585} = 0.154
$$

The parts have names that you will meet everywhere:

- $P(F)$ is the **prior**: what we believed before the evidence.
- $P(R \mid F)$ is the **likelihood**: how well "fraud" explains the evidence.
- $P(F \mid R)$ is the **posterior**: what we believe after it.

With more than two classes nothing changes. Compute likelihood times prior for each class $c$, then divide each one by their sum:

$$
P(c \mid \text{evidence}) = \frac{P(\text{evidence} \mid c)\,P(c)}{\sum_{k} P(\text{evidence} \mid k)\,P(k)}
$$

The bottom is the same for every class. If you only want the most likely class, you can skip it.

## 6. The short way: odds

There is a form of Bayes' rule that you can often do in your head. The **odds** of an event are its probability divided by the probability of the opposite:

$$
\text{odds} = \frac{p}{1 - p}, \qquad p = \frac{\text{odds}}{1 + \text{odds}}
$$

A probability of 0.5 is odds of 1. A probability of 0.01 is odds of $0.01/0.99 = 1/99$: one fraud against 99 good payments.

Write Bayes' rule once for fraud and once for good, and divide the first by the second. Both have $P(R)$ at the bottom, so it cancels:

$$
\underbrace{\frac{P(F \mid R)}{P(\text{good} \mid R)}}_{\text{odds after}}
= \underbrace{\frac{P(F)}{P(\text{good})}}_{\text{odds before}}
\times \underbrace{\frac{P(R \mid F)}{P(R \mid \text{good})}}_{\text{likelihood ratio}}
$$

The **likelihood ratio** says how many times more often the evidence appears for fraud than for good payments. For our alarm it is $0.9/0.05 = 18$. So:

$$
\frac{1}{99} \times 18 = \frac{18}{99} = 0.182, \qquad p = \frac{18}{99 + 18} = \frac{18}{117} = 0.154
$$

The same answer in one multiplication. This form also separates two things:

- **The likelihood ratio belongs to the alarm.** It says how strong the evidence is.
- **The odds before belong to the world.** They change with the country, the season and the kind of shop.

Whether a ratio of 18 is enough depends on where you start. Starting from even odds, one ring gives $18/19 = 94.7\%$. Starting from 1 in 99, it gives 15.4%.

A ratio of 1 means the evidence tells you nothing. A ratio below 1 is evidence against. For silence the ratio is $0.1/0.95 = 0.105$, so silence cuts the odds of fraud to about a tenth.

## 7. When may we multiply twice?

A second alarm, made by another team, has the same two rates. It rings for the same payment. What now?

If its ring is new evidence, multiply again:

$$
\frac{18}{99} \times 18 = \frac{324}{99} = 3.27, \qquad p = \frac{324}{324 + 99} = 0.766
$$

Two rings take us from 1% to 76.6%. But that "if" matters, so let us be exact about it.

### Independence

Two events are **independent** when knowing one does not change the chance of the other: $P(B \mid A) = P(B)$. Use the meaning of "given" on the left, multiply by $P(A)$, and you get the form used in calculations:

$$
P(A \text{ and } B) = P(A)\,P(B)
$$

"Independent" is not the same as "cannot happen together". If two events cannot happen together, seeing one tells you that the other is false, so they are strongly dependent.

### Independent given the class

Our two alarms are **not** independent. Suppose each one decides separately once the class is fixed. A ring from the first makes fraud more likely, and so it makes a ring from the second more likely. With $A$ and $B$ for the two rings:

$$
P(A \text{ and } B) = 0.01 \times 0.9^2 + 0.99 \times 0.05^2 = 0.0081 + 0.002475 = 0.010575
$$

$$
P(B \mid A) = \frac{0.010575}{0.0585} = 0.181
$$

The second alarm normally rings 5.85% of the time. After a ring from the first, 18.1%.

What we need is different. The alarms must be independent **among the frauds**, and independent **among the good payments**. This is called **conditional independence**:

$$
P(A \text{ and } B \mid F) = P(A \mid F)\,P(B \mid F)
$$

and the same for good payments. The alarms may be linked, but only through the class.

Ask: *among good payments, does a false ring from one alarm make a false ring from the other more likely?* If both dislike large amounts at night, then yes, and you may not multiply by 18 twice.

## 8. Build it

The lesson so far fits in a few lines:

```python
def odds(p):
    return p / (1 - p)

def probability(o):
    return o / (1 + o)

def update(prior, p_if_true, p_if_false):
    return probability(odds(prior) * p_if_true / p_if_false)
```

`update(0.01, 0.9, 0.05)` is the first ring. Feed its answer back in as the new prior and you have the second ring. **The posterior of one step is the prior of the next.**

The lab also has `by_table`, which counts as we did in section 4. It uses `np.isclose` to compare the two methods with each other and with the hand sums in this lesson. If one is wrong, the script stops.

A third check trusts neither formula. Make a world with these rules and count:

```python
fraud = rng.random(n) < base_rate
ring_rate = np.where(fraud, catch_rate, false_rate)
ring = rng.random(n) < ring_rate

share = fraud[ring].mean()
```

`rng.random(n)` gives numbers spread evenly from 0 to 1, so on average a share `base_rate` of them falls below `base_rate`. The last line is section 3 in NumPy: `fraud[ring]` throws away the rows that did not ring, and `.mean()` takes the share of fraud in what is left. When a problem about chance confuses you, simulate it first.

## 9. A spam scorer from the same idea

Now each word in a message is a small alarm. Its likelihood ratio says how much more often it appears in spam than in normal mail. We multiply the odds by one ratio for each word.

This is **naive Bayes**. "Naive" is the assumption that words are independent once we know the class. That is false for real language: "credit" and "card" often come together. We assume it because the honest version would need the chance of every whole message, and nearly every message is new.

### Train it by hand

Here is our toy training set:

- **Spam (3):** "free prize now", "free free money", "claim prize money now"
- **Normal (5):** "meeting notes", "lunch money", "meeting friday", "project meeting", "free lunch"

Both groups have 10 words in total. The vocabulary, which is all the different words, also has 10.

"Prize" never appears in normal mail. Its chance there would be 0 and its ratio infinite, so one word would settle every message. To avoid this we add 1 to each count. This is called **add-one smoothing**. The totals become $10 + 10 = 20$:

| Word | In spam | In normal | Ratio |
|---|---|---|---|
| free | $(3+1)/20$ | $(1+1)/20$ | 2 |
| money | $(2+1)/20$ | $(1+1)/20$ | 1.5 |
| prize | $(2+1)/20$ | $(0+1)/20$ | 3 |
| meeting | $(0+1)/20$ | $(3+1)/20$ | 0.25 |

The odds before we read anything are $3/5 = 0.6$. For the message "free money":

$$
0.6 \times 2 \times 1.5 = 1.8, \qquad p = \frac{1.8}{2.8} = 0.643
$$

For "free meeting" the odds are $0.6 \times 2 \times 0.25 = 0.3$, so $p = 0.231$. "Meeting" is the stronger clue.

### Use logs

Multiply hundreds of small numbers and the product becomes too small for the computer to store. It turns into 0. So we add logs instead of multiplying, because $\ln(ab) = \ln a + \ln b$:

$$
\ln(\text{odds after}) = \ln(\text{odds before}) + \sum_{\text{words}} \ln(\text{ratio of the word})
$$

For "free money" this is $\ln 0.6 + \ln 2 + \ln 1.5 = -0.511 + 0.693 + 0.405 = 0.588$. A log odds of 0 means 50%. Above it leans towards spam, below it leans towards normal.

```python
def log_odds(self, text):
    return self.prior + sum(self.weight.get(w, 0.0) for w in text.split())
```

(The version in the script has one more option, which counts a repeated word only once.) `prior` is $\ln 0.6$ and `weight` holds one log ratio for each word. A word never seen in training gets 0, a ratio of 1: no evidence either way.

That line is a starting value plus a sum of weights. To get back to a probability we use $p = \text{odds}/(1 + \text{odds})$. With $\text{odds} = e^z$, that is the sigmoid from lesson 2.6. So naive Bayes is a linear model with a sigmoid at the end, like the model in lesson 4.5 (Logistic regression). The difference is how they find the weights. Naive Bayes counts each word alone. Logistic regression tunes all the weights together, so it can lower two weights that say the same thing.

At work you would use a library, for example [`MultinomialNB`](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html) in scikit-learn. Its `alpha` is the number added to each count, and the default is 1.0, the same as ours. It is a cheap first model for text, because training is one pass of counting.

## 10. The lab: how much is a second ring worth?

> Run it yourself: `python code/bayes_lab.py`

**What is compared.** The formula for two independent alarms, which says 76.6%, against what happens in a simulated world where the second alarm sometimes copies the first. The setting `copy` goes from 0 (its own opinion every time) to 1 (always the same as the first).

**How it stays honest.** Each alarm, taken alone, keeps the same two rates at every value of `copy`: 90% and 5%. Testing the second alarm by itself would show no difference between these worlds. Each setting is repeated 200 times with 100,000 payments. The score is the share of fraud among payments with two rings: the average, and the range that holds the middle 95% of the repeats.

**How to read it.**

- At `copy` 0, the formula should lie inside the range. If it does not, suspect the code before the maths.
- As `copy` grows, the share for two rings should move away from the formula and towards the share for one ring.
- At `copy` 1 the two columns must be equal. The second alarm does not help at all.
- In the spam demo, the two columns differ only where a message repeats a word.

Work out the middle case by hand. With `copy` at 0.5, take a payment where the first alarm rang. Half the time the second repeats that ring. Otherwise it decides alone:

- fraud: $0.5 \times 1 + 0.5 \times 0.9 = 0.95$
- good: $0.5 \times 1 + 0.5 \times 0.05 = 0.525$

So the second ring has a ratio of $0.95/0.525 = 1.81$, not 18. The odds are $18/99 \times 1.81 = 0.329$, and the probability is 24.8%, not 76.6%. Copying half the time destroyed most of the value of the second alarm, because shared false rings are now common.

## 11. Where it breaks

### The same evidence counted twice

An alarm that always copies the first has a ratio of 1. Naive Bayes makes this mistake with repeated words. Our scorer gives "free money" 64.3%. For "free free free money" it multiplies by 2 three times:

$$
0.6 \times 2^3 \times 1.5 = 7.2, \qquad p = \frac{7.2}{8.2} = 0.878
$$

But the second "free" is hardly news. A writer who has used a word once is likely to use it again. The score is pushed too far towards 0 or 1. The [scikit-learn guide](https://scikit-learn.org/stable/modules/naive_bayes.html) calls naive Bayes a decent classifier but a bad estimator, and warns against trusting its probabilities.

One simple fix is to count each word at most once per message, which the demo shows. It does not help with pairs like "credit card". If you need the probability itself, check it against real outcomes, as in lesson 4.12 (Can you trust the probability?).

### The base rate moved

Fraud is rare, so teams often train on a balanced set: half fraud, half good. Such a model says 90% for a payment. What is the chance in the real world, where 1% are fraud?

Use odds. The model's odds are $0.9/0.1 = 9$, and they contain prior odds of 1. Take the old prior out and put the real one in:

$$
9 \times \frac{1/99}{1} = \frac{1}{11}, \qquad p = \frac{1}{12} = 8.3\%
$$

In general:

$$
\text{new odds} = \text{model odds} \times \frac{\text{real prior odds}}{\text{training prior odds}}
$$

This works only if nothing but the base rate moved. If thieves have changed their method, the likelihood ratio is wrong too, and you need new labelled data.

### A prior of exactly 0 or 1

If the prior is 0, the odds are 0, and 0 times any ratio is still 0. No evidence will ever change that belief. Never put a hard zero in a model unless the thing is truly impossible.

### Rates taken from the wrong group

The 5% must be measured on good payments like the ones you will see. If it comes from small shop payments and you use it on bank transfers, the sum is right and the answer is wrong.

## Exercises

**1. By table.** A test finds 80% of broken machines and gives a false alarm for 10% of working ones. 5% of machines are broken. The test is positive. What is the chance that the machine is broken? Use 1,000 machines.

<details>
<summary>Answer</summary>

50 are broken and 40 of them test positive. 950 work, and 95 of them test positive. So $40/135 = 0.296$, about 30%.
</details>

**2. By odds.** Solve exercise 1 again with odds. Then add a second positive result from a test that is independent given the state of the machine, with the same rates.

<details>
<summary>Answer</summary>

Odds before: $5/95 = 1/19$. Ratio: $0.8/0.1 = 8$. After one: $8/19$, so $p = 8/27 = 0.296$. After two: $64/19$, so $p = 64/83 = 0.771$.
</details>

**3. Set a target.** The fraud team wants at least half of all rings to be real. The catch rate stays at 90% and the base rate at 1%. How low must the false ring rate be?

<details>
<summary>Answer</summary>

We need odds of at least 1, so a ratio of at least 99: $0.9/f \geq 99$, which gives $f \leq 0.0091$. The false ring rate must fall from 5% to about 0.9%. For rare events, work on false alarms first.
</details>

**4. Table and odds together.** A model was trained on data with 20% fraud. It gives a payment 60%. Real fraud is 2%. What should you report? Check your answer with a table of 10,000 payments.

<details>
<summary>Answer</summary>

Model odds: $0.6/0.4 = 1.5$. Training prior odds: $0.2/0.8 = 0.25$. So the evidence has a ratio of $1.5/0.25 = 6$. Real prior odds: $2/98$. New odds: $12/98 = 0.122$, so $p = 12/110 = 0.109$.

As a table: 200 frauds and 9,800 good. Say this evidence appears for 60% of frauds and 10% of good payments, a ratio of 6. That is 120 frauds and 980 good ones, and $120/1100 = 0.109$.
</details>

## Check yourself

<details>
<summary>What is the difference between P(ring | fraud) and P(fraud | ring)?</summary>

The first keeps only the frauds and asks how many ring. The second keeps only the rings and asks how many are fraud.
</details>

<details>
<summary>Two alarms are independent given the class. Are they independent overall?</summary>

Usually not. One ring makes fraud more likely, which makes the other ring more likely.
</details>

<details>
<summary>A colleague adds five more alarms, all built from the same three signals. The combined score jumps to 99%. What do you say?</summary>

The alarms share their reasons to ring, so multiplying the ratios counts the same evidence many times. Measure the combined score directly on labelled data.
</details>

## Summary

- "Given" means throw away the other rows. Always ask: a percentage of what?
- With 1% fraud, a 90% catch rate and 5% false rings, a ring means 15.4%.
- Bayes' rule counts the box "fraud and ring" in two ways. In odds it is one multiplication: odds before times likelihood ratio.
- Ratios may be multiplied only when the evidence is independent given the class. Repeated evidence is not new evidence.
- When the base rate changes, correct the odds. When the behaviour changes, collect new data.

**Next: [2.10 Random Variables and Distributions](10-distributions.md).** So far each row was true or false. Next, each row holds a number, and we ask which numbers to expect.

## Further reading

- [Probability for Computer Scientists, Bayes' Theorem](https://chrispiech.github.io/probabilityForComputerScientists/en/part1/bayes_theorem/). A free course text with more worked examples.
- [scikit-learn guide to naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html). The other versions of the model, including one for numbers instead of words.
- MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itila/book.html) (2003). A full textbook that uses Bayes' rule throughout.
