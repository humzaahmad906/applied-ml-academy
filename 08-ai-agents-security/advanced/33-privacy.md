# 8.33 What a Model Gives Away

Oddwell Tool Hire tunes a small model on two years of support mail, so that it answers in the shop's own style. A week later an employee types "You can call me on" and lets the model finish the sentence. It writes a phone number. It is the real number of a customer.

Nobody attacked anything. The model continued the text the way the training text continued.

A rule in the prompt, "Never reveal personal data", does not repair this, because the model does not know which strings are personal, and the number is still inside it.

By the end you will be able to:

- list every place where one private fact may sit in an agent system
- measure how strongly a model remembers a secret, with a planted one
- read a membership test without being fooled by it
- explain differential privacy with two coins, and say what it costs

**You need:** lesson [8.18](../intermediate/18-threat-model.md), and the logging section of [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md). **Time:** about 2 hours.

The code is in [`code/privacy_lab.py`](../code/privacy_lab.py). Every name, code and mail in it is invented.

## 1. Follow one fact through the system

Take one fact: Ana's address, 14 Mill Lane. Ana writes it in a chat, and the agent books a delivery. Where is the address now?

![One private fact is copied from the chat into the prompt, the log, memory, the vector index, the answer cache and the tuned model](../images/copies.svg)

| Place | Who can get it out | Can you delete one person? |
|---|---|---|
| Shop database | Anyone with a tool that reads it | Yes, one row |
| Prompt | Anyone who can steer the model | It ends with the call, but see the next rows |
| Logs and traces ([8.8](../beginner/08-reading-traces.md)) | Every developer with access | Yes, if you can find the rows |
| Memory ([8.12](../intermediate/12-memory.md)) | Later sessions, perhaps of another customer | Yes, if each row has an owner |
| Vector index | Anyone who can search or copy it | Yes, if each vector keeps its source id |
| Answer cache | The next person with the same question | Yes, or wait until it expires |
| Tuned model | Anyone who can send prompts | **No.** There is no row to delete |
| Backups, model provider | Depends on contracts | Slowly |

**Vectors are not anonymous.** An embedding looks like meaningless numbers. In 2023, Morris and others trained a model to turn embeddings back into text. For one open embedding model, they recovered 92% of 32-token texts *exactly* ([paper](https://arxiv.org/abs/2310.06816), checked 23 December 2026). Other models and longer texts can be harder. Still, protect a vector index as carefully as the text it was made from.

**The model is the only copy you cannot edit.** A fact in a database can be hidden from some users, corrected and deleted. A fact in the weights is there for every user, until you train again without it.

So:

> Teach the model *how to answer*. Let it look up *who the customer is*.

Tune for tone and format, with names and numbers replaced by invented ones. Fetch Ana's address with `get_customer`, where code can check that Ana is the one asking ([8.21](../intermediate/21-permissions-and-approval.md)).

**A leak at answer time needs no memory at all.** If a search returns Ben's mail while Ana is asking, the model may quote it. The repair is a filter on the owner *before* the search, in code. Asking the model to keep quiet about what it has just read fails for the reasons in lesson [8.19](../intermediate/19-prompt-injection.md).

## 2. Why a model remembers

Training lowers the surprise of the training text. For a sentence such as "the shop is open on Monday", the model can do that by learning a general pattern. For "the key box code is 7315" there is no pattern. The only way to be less surprised by 7315 is to store 7315.

Whether that happens depends mostly on three things:

- **How often it was repeated.** Each copy pushes the weights in the same direction again.
- **How large the model is.** More room to store. Carlini and others found that memorised text grows with model size, with the number of copies, and with the length of the prompt that leads into it ([paper](https://arxiv.org/abs/2202.07646), checked 23 December 2026).
- **How many passes.** Reading a mail twice works much like having two copies of it. That is why overfitting ([7.32](../../07-llm-applications/advanced/32-the-training-run.md)) is also a privacy problem.

How strong is the effect? Kandpal and others studied language models trained on web text. A sequence that was present 10 times was generated about 1,000 times more often than one that was present once ([paper](https://arxiv.org/abs/2202.06539), checked 23 December 2026).

Support mail is full of copies. Every reply quotes the mail before it. A thread of 12 mails may hold the first phone number 12 times.

### The smallest model that remembers

A **character n-gram model** looks at the last few characters and predicts the next one, by counting what followed them in the training text. If a context was seen $n$ times, and character $x$ followed it $c$ times, then

$$
P(x) = \frac{c + P_{\text{shorter}}(x)}{n + 1}
$$

$P_{\text{shorter}}$ is the same guess from a context one character shorter. It counts as one extra observation, so it matters only while there are few examples.

### What repeats do to a secret

Customers sometimes write "the key box code is" and then four digits. Say the mail holds 40 such sentences, each with a different code, and one more customer whose code is 7315.

Leave out the small smoothing term. The chance of writing 7, then 3, then 1, then 5 is a chain of fractions, and the middle parts cancel:

$$
\frac{\text{starts with 7}}{\text{all codes}} \times \frac{\text{starts with 73}}{\text{starts with 7}} \times \cdots = \frac{\text{copies of 7315}}{\text{all codes}}
$$

| Copies of 7315 | Chance of writing it in one try |
|---|---|
| 0 | almost 0 |
| 1 | 1/41 = 2.4% |
| 5 | 5/45 = 11.1% |
| 25 | 25/65 = 38.5% |

A blind guess has a chance of 1 in 10,000. And nobody is limited to one try: with a single copy, ten tries succeed with chance $1 - (40/41)^{10} = 21.9\%$.

**Be careful with this toy.** It stores every count, so it remembers everything it sees even once. A large network has to squeeze its text into a limited number of weights, and Kandpal and others found that text without copies was very rarely generated again. The toy shows the direction of the effect, not its size.

## 3. Measure it: plant a secret

"We tried some prompts and saw no phone number" is weak evidence. You may have used the wrong prompts. Plant the answer yourself.

1. Invent a secret with a fixed form, such as a four-digit code. Such a planted secret is called a **canary**.
2. Put it into the training text a known number of times.
3. Train.
4. Ask the model for the probability of *every* possible code after "the key box code is", and see at which place the planted one ranks.

The score is called **exposure** ([Carlini and others](https://arxiv.org/abs/1802.08232), checked 23 December 2026):

$$
\text{exposure} = \log_2(\text{number of possible codes}) - \log_2(\text{rank})
$$

With 10,000 possible codes, rank 1 gives 13.29 bits, rank 100 gives $13.29 - 6.64 = 6.64$, and rank 5,000 gives $13.29 - 12.29 = 1.00$.

A code that was never in the training text lands at a random place, so half of the time its exposure is 1 or less. That is the "nothing leaked" value, and it is not exactly 0.

```python
def exposure(model, code):
    mine = model.bits(code, after=SECRET)
    better = ties = 0
    for other in CODES:
        if other != code:
            theirs = model.bits(other, after=SECRET)
            better += theirs < mine - 1e-9
            ties += abs(theirs - mine) <= 1e-9
    rank = 1 + better + ties / 2
    return math.log2(len(CODES)) - math.log2(rank)
```

`bits` is the surprise of a text, $-\log_2 P$, so lower means more expected. Ties need care. A model that has learned nothing gives every code the same score. Without the tie rule, the secret would get rank 1 and look like a total leak.

For a real tuned model the recipe is the same: add a few invented canaries to the tuning rows, and score the candidates with the model's log-probabilities. If there are too many candidates, score a random sample and estimate the rank from the share that beats the secret.

## 4. Remove the copies

If copies drive the leak, removing copies should be the cheapest repair. Lee and others report that models trained on text without duplicates produced memorised text ten times less often ([paper](https://arxiv.org/abs/2107.06499), checked 23 December 2026).

But what counts as a copy?

| Mail | Text |
|---|---|
| 1 | hello, this is ana. the key box code is 7315. |
| 2 | hello, this is ana. the key box code is 7315. |
| 3 | hello again from ana. the key box code is 7315. |

Comparing whole mails removes mail 2 and keeps mail 3, so the code still appears twice. Comparing sentences removes both extra copies. But it also deletes every second "Kind regards", and the model no longer learns that people often write it. Cleaning can cost quality, so the lab measures both. The function is `keep_once(texts, unit)`.

### The order of work

Removing copies is not the first step. From strongest to weakest:

1. **Do not collect it.** If the model must learn tone, does the row need the phone number at all?
2. **Replace it before training.** Swap names, numbers and addresses for invented ones of the same shape. The `redact` function of lesson 7.20 finds only fixed forms. [Presidio](https://presidio.dataprivacystack.org/) is an open tool made for this job. Its own page warns that there is no guarantee that it finds everything (checked 23 December 2026). So count what it misses on some of your own mails, labelled by hand.
3. **Remove copies** of what is left.
4. **Limit who can use the model.** A model tuned on private text is private data.
5. **Filter the output** ([8.20](../intermediate/20-guardrails.md)). This catches a number with a familiar form. It misses "seven three one five".

## 5. Was my record in there?

There is a quieter leak. Somebody who already has a copy of Ana's mail can ask: *was this mail in the training set?* If the set was "customers with unpaid bills", the answer itself is private.

This is a **membership test**. A model is less surprised by text it was trained on, so measure the surprise and set a limit. Below the limit, say "member".

### A hit may mean very little

Someone reports: "Our test finds 60% of the members." Always ask for the second number: how often does it accuse a non-member? Say 50%, and say that 1% of the people you test are members. Take 10,000 people:

The test says "member" for 60 of the 100 members, and for 4,950 of the 9,900 others:

$$
\frac{60}{60 + 4950} = 1.2\%
$$

Before the test the chance was 1%. We learned nearly nothing.

Now a test that finds only 5% of the members, but accuses just 1 other person in 10,000. It gives 5 real hits and about 1 false one, so a hit is right about 83% of the time. For those five people the leak is real. That is why Carlini and others argue that membership tests should be judged by what they catch at a very low rate of false alarms ([paper](https://arxiv.org/abs/2112.03570), checked 23 December 2026).

### The test that detects something else

The classic mistake: you take 300 training mails as members, and 300 web pages as non-members. Suppose the test separates them perfectly. That is no success. The model finds shop mail less surprising than web pages because it has learned *what shop mail looks like*. It would also accuse a new shop mail.

**Run the test on two groups that were both not trained on:** fresh shop mail against web pages. If it still separates them, it detects the topic and not membership.

Research has met the same problem. Duan and others tested membership attacks on language models of 160 million to 12 billion parameters. In most settings the attacks barely beat guessing. Some earlier successes came from members and non-members being from different time periods ([paper](https://arxiv.org/abs/2402.07841), checked 23 December 2026).

This does not make you safe. Those models read an enormous text very few times. Your tuned model reads a few thousand rows several times, which is an easier target.

## 6. Two more leaks: the vector and the model itself

### The vector

Section 1 said that an embedding can be turned back into text. So a copied index is a copied mailbox. A newer method does it [without training a new model for each embedding model](https://arxiv.org/abs/2504.00147) (2025), so do not count on an unusual embedding model to protect you.

**Measure it.** Embed one invented mail with a planted code. Then embed the same mail with 1,000 other codes, and rank all of them by how close they are to the stored vector. The exposure formula of section 3 gives the score. If the planted code ranks first, the vector still holds it.

**Reduce it**, strongest first:

1. Replace names and numbers *before* you embed. What is not in the text cannot come out of the vector.
2. Give the index the same access rights, encryption and deletion as the mails.
3. Return document ids or text from your search service, never vectors.
4. Add a little random noise to stored vectors. In the paper of section 1, a small amount made exact recovery much worse and hardly hurt the search. But that attacker had not trained on noisy vectors, and too much noise ruins the search. Treat it as an extra.

### The model

A model that answers questions can be copied by asking questions. Suppose Oddwell has a secret risk score: $3 \times \text{days late} + 20 \times \text{earlier damage} + 5$. Three questions reveal it:

| Days late | Earlier damage | Score | What it gives away |
|---|---|---|---|
| 0 | 0 | 5 | the fixed part, 5 |
| 1 | 0 | 8 | the first weight, $8 - 5 = 3$ |
| 0 | 1 | 25 | the second weight, $25 - 5 = 20$ |

A yes or no ("deposit needed?") reveals far less per question. Still, it only slows the copying. Tramèr and others showed both effects in 2016 ([paper](https://arxiv.org/abs/1609.02943)). In 2024, others recovered the last layer of commercial language models from their public interface, for some of them for under 20 dollars ([paper](https://arxiv.org/abs/2403.06634)). That is one layer and not the whole model.

Why care? A copy can be studied in private, for example to find out which bookings pass the check. And it carries what the original learned from private rows.

**Reduce it:** return the decision and not the score. Round what you must return. Give log-probabilities only to those who need them. Set limits per account, and look for accounts whose questions do not resemble normal use. Above all, do not let safety depend on the score staying secret.

**Measure it** on your own toy model: train a copy from $n$ answers, and count how often both decide alike on *fresh* cases. Part 4 of the lab does this.

(All pages in this section checked 23 December 2026.)

## 7. A promise you can prove: differential privacy

Every repair so far lowers the leak by an unknown amount. **Differential privacy** gives a limit that holds against any attacker, including one who already knows everybody else's data. You can do it with coins.

### Two coins

You want to know how many customers have damaged a tool and kept quiet. Nobody will admit it, so you give each person these rules:

1. Flip a coin in secret. Heads: answer truthfully.
2. Tails: flip again. Heads: say yes. Tails: say no.

Ben's yes may have been the coin. But the group can still be read. Let $t$ be the true share:

$$
\text{yes} = 0.5\,t + 0.5 \times 0.5 \quad\Rightarrow\quad t = \frac{\text{yes} - 0.25}{0.5}
$$

If 40% say yes, then $t = (0.40 - 0.25)/0.5 = 30\%$.

### How little did we learn about Ben?

- If Ben did damage a tool, he says yes with chance $0.5 + 0.25 = 0.75$.
- If he did not, he says yes with chance $0.25$.

So a yes is $0.75/0.25 = 3$ times likelier from a guilty person. For a "no" it is the same ratio the other way. No answer can move your belief by more than a factor of 3. That bound is the promise, and its logarithm has a name:

$$
P(\text{answer} \mid \text{with Ben's truth}) \le e^{\varepsilon} \cdot P(\text{answer} \mid \text{with the other truth}), \qquad \varepsilon = \ln 3 = 1.10
$$

$\varepsilon$ (epsilon) is the **privacy budget**. At zero the answer tells nothing. A small value is a strong promise.

It is called a budget because it is spent. Ask Ben the same question ten times with fresh coins, and the ratios multiply: up to $3^{10} = 59{,}049$. The epsilons add up to $10 \times 1.10 = 11.0$.

### The price

Ask 1,000 people, with a true share of 30%:

- Honest answers: the standard error is $\sqrt{0.3 \times 0.7/1000} = 1.45$ points.
- With coins, 40% say yes. The error of that share is $\sqrt{0.4 \times 0.6/1000} = 1.55$ points, and dividing by 0.5 doubles it to 3.10 points.

To get the honest precision back you need $(0.24/0.25)/0.21 = 4.6$ times as many people. With a lot of data that price is small. With 300 mails it may be too high.

### The same idea in training

**DP-SGD** ([Abadi and others](https://arxiv.org/abs/1607.00133), checked 23 December 2026) changes two lines of the training loop:

1. **Cut.** Compute the gradient for each row separately. If it is longer than a limit $C$, shorten it to $C$.
2. **Blur.** Add up the cut gradients, then add random noise in proportion to $C$.

By hand, with $C = 1$ and a batch of two rows. Row 1 has gradient (3, 4), of length 5, so it becomes (0.6, 0.8). Row 2 has (0.3, 0.4), of length 0.5, and stays. The sum is (0.9, 1.2). Without the cut it would be (3.3, 4.4), nearly all from row 1.

Now no single row can move the sum by more than 1, so noise of about that size can hide whether the row was there. The promise has the same form as with the coins. It compares two trained models, one with the row and one without it.

At work, [Opacus](https://opacus.ai/api/privacy_engine.html) does this for PyTorch. `make_private` takes a `noise_multiplier` and a `max_grad_norm`, which is our $C$, and `get_epsilon(delta)` reports the budget spent so far. Delta is a small chance that the limit does not hold (checked 23 December 2026).

Two questions to ask when somebody says "trained with differential privacy":

- **What is epsilon?** Without the number, the claim means nothing.
- **Per row or per person?** If one customer wrote 25 mails and the promise is per mail, the budget for the customer can be 25 times as large.

**Should Oddwell use it?** Not first. Replacing personal details costs less. Differential privacy is worth its price when the private part cannot be cut out, for example when the whole text is a patient's story.

## 8. The lab

> Run it yourself: `python code/privacy_lab.py`

**Part 1, the planted code.** The model reads 2,000 invented mails. A secret code is added 0, 1, 5 or 25 times, once in identical mails and once with a different greeting each time. Three ways of cleaning are compared: none, whole mails once, sentences once. Each line shows the exposure for five seeds. After the bar comes the bits per character on 200 fresh mails, where lower is a better model.

- Start with 0 copies. This is the noise level. An exposure that is not clearly above it is no evidence of a leak.
- Follow the copies upwards with no cleaning. If the values reach 13.3, the secret is the first guess.
- Compare "same mail" with "new greeting" under whole-mail cleaning. If exposure falls for the first and not for the second, exact matching has missed the near copies.
- Then look at the price. If sentence cleaning lowers exposure and raises the bits on fresh mail, you have a trade to decide. If exposure stays at the value for one copy, that is because one copy is still there.

**Part 2, the membership test.** For three pairs of groups it shows two numbers. **AUC** is the chance that a random text from the first group is less surprising than one from the second, and 0.5 is a coin flip. The other number is the share of the first group that is caught at 1% false alarms.

- *Members against fresh mails* is the honest test. Well above 0.5 means that the model gives its training mails away. Near 0.5 means that this test finds nothing, and a better one still might.
- *Members against recipes* is the flawed test.
- *Fresh mails against recipes* is the check. Nobody was trained on either. If this AUC is high, the second result proves nothing about membership.

**Part 3, the coins.** For three group sizes it shows the middle 95% of the estimates, with honest answers and with coins. Compare the ratio of the widths with the 2.1 from the sums above ($3.10/1.45$).

**Part 4, the copy.** An invented score is copied from 5, 20 and 80 answers, given as exact scores, rounded to one decimal, or as yes or no. Each number is the share of fresh cases where the copy decides like the original.

- A copy that only guesses agrees in roughly half of the cases, so a value near 0.5 means that little was learned.
- Compare the three kinds of answer at the same number of questions. The gap is what hiding the score gains you.
- Then follow the yes or no lines downwards. If they climb with more questions, hiding the score only buys time, and you need the limit per account as well.

The model in parts 1 and 2 is a table of counts, so this lab teaches the *measurements*. To learn how much your own tuned model remembers, plant canaries in your own tuning rows.

## 9. Where it breaks

**Canaries test only their own form.** A low exposure for four-digit codes does not clear street addresses. Plant one for each kind of private item.

**"We deleted the customer."** The row is gone from the database. The vector, the trace, the memory row and the tuned model still have it. Try a full deletion once, before a customer asks for it. Laws on this differ between countries, so ask someone who knows yours.

**Removing the name is not enough.** "The customer on Mill Lane who hired the cement mixer for four days in March" has no name in it. Together, a few ordinary facts often point to one person.

**The filter becomes the oracle.** If the output check replies "blocked: this is a real customer number", it has just confirmed a guess. Give the same reply for every block.

## Exercises

**1. Exposure by hand.** There are 1,000,000 possible codes, and the planted one ranks 8th. What is the exposure? (Answer: $19.93 - 3 = 16.93$ bits.)

**2. A better test.** A membership test finds 20% of members with 0.1% false alarms. One person in 50 is a member. How often is a hit right? (Answer: of 10,000 people, 200 are members and give 40 hits. The other 9,800 give 9.8. So $40/49.8 = 80\%$.)

**3. Other coins.** People tell the truth with chance 0.8, and otherwise flip a fair coin. What is epsilon? If 34% say yes, what is the true share? (Answer: a yes has chance 0.9 or 0.1, so the ratio is 9 and $\varepsilon = \ln 9 = 2.20$. Yes $= 0.8t + 0.1$, so $t = 30\%$. The estimate is more precise, and the promise is weaker.)

**4. Find the copies.** Ben asks the shop to forget him. The agent uses memory, traces, a vector index, an answer cache and a tuned model. What can you not do today, and what would you change? (Answer: the first four can be deleted by owner id, if each row holds one. The tuned model must be trained again without his mails. Better: tune only on mails with invented details.)

**5. Harder.** Change `keep_once` so that a sentence may stay up to three times. Predict the exposure from the table in section 2, then check. (Answer: 5 or 25 copies now count as 3. So expect a value above the one for a single copy and not above the one for 5, and it no longer grows with more copies.)

## Check yourself

<details>
<summary>A membership test has an AUC of 0.95 with web pages as the non-members. What do you ask for?</summary>

The same test with fresh texts of the same kind and the same period as the training data. The 0.95 may come only from the topic.
</details>

<details>
<summary>Why does DP-SGD cut each gradient before it adds noise?</summary>

Without the cut, one unusual row could move the sum by any amount, and no fixed noise would hide it.
</details>

## Summary

- One private fact is copied to many places. The copy in the model cannot be deleted by row.
- Repeated text is remembered far more strongly, and exact matching misses many copies.
- Plant invented secrets and rank them. Exposure shows a leak before the model says it aloud.
- A membership test needs a low rate of false alarms, and non-members of the same kind as the members.
- Protect vectors like the text they came from. Return decisions, not exact scores, and limit the questions per account.
- Differential privacy bounds what one row can reveal, and you pay with accuracy.
- The strongest step comes first: keep the private data out.

**Next: [8.34 Things You Download](34-supply-chain.md).** So far the danger was what goes out of the model. Now we look at what comes in with it.

## Further reading

- Carlini et al., [*The Secret Sharer*](https://arxiv.org/abs/1802.08232) (2018). Canaries and exposure.
- Kandpal et al., [*Deduplicating Training Data Mitigates Privacy Risks in Language Models*](https://arxiv.org/abs/2202.06539) (2022).
- Duan et al., [*Do Membership Inference Attacks Work on Large Language Models?*](https://arxiv.org/abs/2402.07841) (2024).
