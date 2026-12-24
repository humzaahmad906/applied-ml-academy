# 2.22 Entropy, Cross-Entropy and KL

Almost every classifier and language model is trained on one loss, cross-entropy. In lesson [2.13](../beginner/13-maximum-likelihood.md) it appeared as algebra: minus the log of the chance given to the right answer. This lesson explains what the number *means*. It is an average cost, and it splits into two parts: one that no model can avoid, and one that you pay for being wrong.

By the end you will be able to:

- derive $-\log p$ as the only sensible measure of surprise
- compute entropy, cross-entropy and KL by hand, and say what each one pays for
- prove that KL is never negative
- choose between the two directions of KL, and predict what each will do

**You need:** logarithms ([2.6](../beginner/06-chain-rule-exp-log.md)), distributions ([2.10](../beginner/10-distributions.md)), expectation ([2.11](../beginner/11-expectation-and-variance.md)) and maximum likelihood ([2.13](../beginner/13-maximum-likelihood.md)). **Time:** about 2 hours with the lab.

The code is in [`code/entropy_lab.py`](../code/entropy_lab.py).

## 1. The problem

Two classifiers sort photos into cat and dog. On your test photos, both are always right. Classifier A gives the right class a chance of 0.51 every time. Classifier B gives it 0.99.

Accuracy says they are equal: 100% each. But a small change in lighting could push A over the line on any photo.

Accuracy looks only at which side of the line the answer fell. We need a score that looks at the chance itself. It should be near zero for 0.99, clearly worse for 0.51, and terrible for a model that gave the truth a chance of 0.01. What shape should that score have?

## 2. Surprise

Start with one event that has chance $p$. We want a number $s(p)$ that says how surprised we should be when it happens. Ask for three things:

1. A certain event is no surprise: $s(1) = 0$.
2. Rarer events surprise more: $s$ goes up as $p$ goes down.
3. **Independent surprises add.** Two unrelated events with chances $p$ and $q$ happen together with chance $pq$. The total surprise should be the sum of the two: $s(pq) = s(p) + s(q)$.

The third demand nearly settles the matter. Assume $s$ is smooth. Differentiate both sides with respect to $q$, holding $p$ still. The left side needs the chain rule:

$$
p\, s'(pq) = s'(q)
$$

Set $q = 1$. Then $p\,s'(p) = s'(1)$, and $s'(1)$ is just some constant $c$:

$$
s'(p) = \frac cp \quad\Rightarrow\quad s(p) = c \ln p + \text{constant}
$$

The first demand makes that last constant 0. The second makes $c$ negative. So

$$
s(p) = -\log p
$$

and the only freedom left is the size of $c$, which is the same as choosing the base of the log. Base 2 measures surprise in **bits**. One bit is the surprise of a fair coin flip, since $-\log_2 \frac12 = 1$. The natural log measures in **nats**. To turn nats into bits, divide by $\ln 2 = 0.693$.

Back to the classifiers, in nats:

| Chance given to the truth | 0.99 | 0.51 | 0.49 | 0.01 |
|---|---|---|---|---|
| Surprise | 0.010 | 0.673 | 0.713 | 4.605 |

A pays 0.673 per photo and B pays 0.010. Notice 0.51 and 0.49. Accuracy jumps from right to wrong between them, while surprise hardly moves. That smoothness is why we can train on surprise and not on accuracy: accuracy is flat almost everywhere, so its slope is zero.

## 3. Entropy: the surprise you cannot avoid

Now take a whole distribution. Four letters appear in a stream with these chances:

| Letter | A | B | C | D |
|---|---|---|---|---|
| $p$ | 1/2 | 1/4 | 1/8 | 1/8 |
| Surprise in bits | 1 | 2 | 3 | 3 |

**Entropy** is the average surprise, where each outcome counts as often as it happens:

$$
H(p) = -\sum_x p(x)\log p(x)
$$

Here it is $\frac12(1) + \frac14(2) + \frac18(3) + \frac18(3) = 1.75$ bits.

You know the true chances and are still surprised by 1.75 bits per letter. Entropy measures how uncertain the source itself is. If one outcome is certain, it is 0. If all $K$ outcomes are equally likely, it is $\log K$, and we will soon prove that this is the maximum. For four letters that is 2 bits.

An outcome with $p = 0$ adds nothing. The formula shows $0 \times \log 0$, which looks undefined, but $p \log p$ goes to 0 as $p$ goes to 0. An outcome that never happens never surprises you. Code has to be told this.

### Bits are real

The word "bits" is meant literally. Suppose you send the letters over a wire as zeros and ones. Give common letters short codes:

| Letter | A | B | C | D |
|---|---|---|---|---|
| Code | 0 | 10 | 110 | 111 |

No code is the start of another, so the stream can be read without gaps. The text AABACDAB becomes 0 0 10 0 110 111 0 10, which is 14 bits for 8 letters: 1.75 per letter. That text contains the letters in exactly the proportions of $p$, and the cost is exactly the entropy.

Each code is as long as the surprise of its letter. Claude Shannon showed in 1948 that this is the limit. No code that can be decoded beats the entropy on average, and by coding long blocks together you can get as close to it as you like. When the chances are not powers of 1/2, single-letter codes have to round up, so they waste a little. Exercise 2 shows it.

## 4. Cross-entropy: paying with the wrong beliefs

You do not know $p$. You believe some other distribution $q$, and you build your code from that:

| Letter | A | B | C | D |
|---|---|---|---|---|
| Truth $p$ | 1/2 | 1/4 | 1/8 | 1/8 |
| Belief $q$ | 1/8 | 1/2 | 1/4 | 1/8 |
| Code length $-\log_2 q$ | 3 | 1 | 2 | 3 |

You thought B was the common one, so B got the short code. But the letters still arrive as $p$ says. The average cost is

$$
\tfrac12(3) + \tfrac14(1) + \tfrac18(2) + \tfrac18(3) = 2.375 \text{ bits}
$$

This is the **cross-entropy**:

$$
H(p,q) = -\sum_x p(x)\log q(x)
$$

The two distributions have different jobs. **$p$ decides how often each thing happens. $q$ decides how much it costs you.** Reality does the weighting, and your beliefs set the price.

## 5. KL: the part you could have saved

With the right beliefs you would have paid 1.75. You paid 2.375. The difference, 0.625 bits per letter, is the **Kullback-Leibler divergence**, or **KL**:

$$
\text{KL}(p\,\|\,q) = H(p,q) - H(p) = \sum_x p(x)\log\frac{p(x)}{q(x)}
$$

![The cost of a code built for p next to a code built for q. The extra part is the KL](../images/code-lengths.svg)

Look at where the 0.625 comes from, letter by letter:

| Letter | Extra bits each time | How often | Adds |
|---|---|---|---|
| A | $3 - 1 = +2$ | 1/2 | $+1$ |
| B | $1 - 2 = -1$ | 1/4 | $-0.25$ |
| C | $2 - 3 = -1$ | 1/8 | $-0.125$ |
| D | $3 - 3 = 0$ | 1/8 | 0 |

The wrong code is *cheaper* for B and C. It loses because it is dearer for A, and A is what arrives half the time. Could some wrong belief come out ahead overall?

### No: KL is never negative

We need one fact: $\ln x \le x - 1$ for every positive $x$. To see it, let $g(x) = x - 1 - \ln x$. Its slope is $1 - 1/x$, which is negative before $x = 1$ and positive after. So $g$ has its lowest point at $x = 1$, where it is 0.

Now take minus the KL, in nats, summing over the outcomes with $p(x) > 0$, and use the fact with $q(x)/p(x)$ in place of $x$:

$$
\begin{aligned}
-\text{KL}(p\,\|\,q) &= \sum_x p(x)\ln\frac{q(x)}{p(x)} \\
&\le \sum_x p(x)\left(\frac{q(x)}{p(x)} - 1\right) \\
&= \sum_x q(x) - \sum_x p(x) \;\le\; 1 - 1 = 0
\end{aligned}
$$

The last step holds because the $p(x)$ add up to 1 and the $q(x)$ to at most 1, since we may have skipped some outcomes. So $\text{KL} \ge 0$. It is 0 only when $q(x)/p(x) = 1$ everywhere, which means $q = p$.

**True beliefs are always cheapest.** And with $u$ the uniform distribution over $K$ outcomes, $\text{KL}(p\,\|\,u) = \log K - H(p) \ge 0$, so no distribution has more entropy than the uniform one.

### KL has a direction

Swap the roles, so that $q$ is the truth and $p$ the belief. The extra bits per letter change sign, and are now weighted by $q$:

$$
\tfrac18(-2) + \tfrac12(1) + \tfrac14(1) + \tfrac18(0) = 0.5
$$

That is 0.5, not 0.625. KL is not a distance, and "the KL between $p$ and $q$" is not a complete sentence. Read $\text{KL}(p\,\|\,q)$ as: things happen as $p$ says, and I believed $q$.

The gap between the two directions can be as large as you like. Take $p = [\frac12, \frac12, 0]$ and $q = [\frac12, \frac14, \frac14]$.

- $\text{KL}(p\,\|\,q) = \frac12\log_2 1 + \frac12\log_2 2 = 0.5$ bits. You kept a code ready for something that never comes.
- $\text{KL}(q\,\|\,p)$ is infinite. The third outcome happens a quarter of the time, and you had called it impossible.

## 6. Why this trains models

Take a photo of a cat, with classes cat, dog, bird. The label is a distribution too: $p = [1, 0, 0]$. This is called a **one-hot** label. The model gives $q = [0.7, 0.2, 0.1]$. In the cross-entropy, every term with $p(x) = 0$ disappears:

$$
H(p,q) = -\ln q(\text{cat}) = -\ln 0.7 = 0.357 \text{ nats}
$$

So the classification loss is the surprise at the right answer, averaged over the examples, the negative log-likelihood of lesson 2.13. **Minimising cross-entropy, maximising the likelihood and minimising the KL from labels to model are one task with three names.** The entropy of the labels does not depend on the model, so $H(p,q)$ and the KL differ by a constant and share the same lowest point.

### The floor is not always zero

A one-hot label has entropy 0, so it looks as if a perfect model should reach a loss of 0. Often it cannot. Suppose ten emails look identical to the model. Seven are spam and three are not. The model must give all ten the same chance $q$, so its average loss is

$$
-0.7\ln q - 0.3\ln(1-q)
$$

This is the cross-entropy between $[0.7, 0.3]$ and $[q, 1-q]$. By the proof above, the best choice is $q = 0.7$. The loss there is the entropy, $0.611$ nats. (It is the $6.109$ of lesson 2.13 divided by ten.) At $q = 0.5$ the loss is 0.693, and the difference of 0.082 is the KL.

Each email has a certain label. The uncertainty is about the label *given what the model can see*. When a training loss stops falling, ask which part is left. KL can be removed with a better model or more training. Entropy can only be removed with better inputs. The loss alone does not tell you which one you have.

### Perplexity

A language model gives a chance to every possible next token. Its loss is the average surprise at the tokens that really came. People often report the exponential of it, called **perplexity**:

$$
\text{perplexity} = e^{\text{average loss in nats}}
$$

**By hand.** Over four tokens, the model gave the right one a chance of 1/2, 1/4, 1/8 and 1/8. The surprises are 1, 2, 3 and 3 bits, on average 2.25. The perplexity is $2^{2.25} = 4.76$. The model is as unsure, on average, as if it had to pick among 4.76 equally likely tokens.

Two traps. Average the losses first and take the exponential once: the average of several perplexities is a different number. And only compare models that use the same tokeniser on the same text. A model that cuts text into larger pieces has fewer, harder guesses, so "per token" means something different.

## 7. Build it

The formulas are one line each. The work is in the zeros.

```python
def cross_entropy(p, q, base=np.e):
    p, q = as_distribution(p), as_distribution(q)
    if p.shape != q.shape:
        raise ValueError("p and q must list the same outcomes")
    happens = p > 0                       # an outcome that never happens costs nothing
    if np.any(q[happens] == 0):           # it happens, and we called it impossible
        return np.inf
    return -np.sum(p[happens] * np.log(q[happens])) / np.log(base)

def entropy(p, base=np.e):
    return cross_entropy(p, p, base)

def kl(p, q, base=np.e):
    return cross_entropy(p, q, base) - entropy(p, base)
```

If you write `-np.sum(p * np.log(p))` instead, one zero in `p` makes NumPy compute zero times minus infinity. That is `nan`, and it spreads to the whole sum.

A common patch is to add a tiny number inside the log: `np.log(q + 1e-9)`. It stops the crash and also hides the message. A chance of exactly zero for something that happened is a fault in the model, and the patch turns it into a finite score that depends on the tiny number you picked. In a trained classifier the clean fix is to compute the log of the chance directly from the scores, so that it never rounds to zero. Lesson [2.23](23-softmax.md) does that.

`as_distribution` refuses input that does not add up to 1. The proof in section 5 needs that. Without it, a "KL" can come out negative.

## 8. The tools at work

| Tool | What to know |
|---|---|
| [`scipy.stats.entropy`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) | With one input it returns the entropy, with two the KL. It uses nats unless you pass `base=2`. It rescales inputs that do not add up to 1, so it will not warn you about raw counts or a bug |
| PyTorch [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html) | Takes raw scores, not probabilities. It applies the log of softmax itself |
| PyTorch [`KLDivLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.KLDivLoss.html) | The model's output comes first, as **logs**, and the target second. That is the reverse of the written order. The default `mean` does not give the true KL. Use `batchmean` |

(Pages checked 23 December 2026.) Before you trust any of them, feed in the four-letter example and look for 0.625 bits, which is 0.433 nats.

## 9. Lab: the two directions pull differently

Often the truth $p$ is complicated and your model $q$ is simple. No choice of $q$ fits, so *which* KL you minimise decides what kind of wrong you get.

- **Truth:** two humps. 60% of the mass is a bell around $-3$ and 40% is a bell around $+3$, both with spread 1.
- **Model:** a single bell. We choose its mean and its spread.
- **Compared:** the bell that minimises $\text{KL}(p\,\|\,q)$ and the bell that minimises $\text{KL}(q\,\|\,p)$.
- **Keeping it honest:** we try the same grid of means and spreads for both. There is no random sampling and no optimiser that could get stuck. Any difference comes from the direction.

**Truth first, $\text{KL}(p\,\|\,q)$.** Everything is weighted by $p$, so $q$ pays heavily wherever $p$ has mass and $q$ has almost none. It must cover both humps. In fact this is maximum likelihood with endless data from $p$, and for a bell the answer is the mean and variance of $p$ (lesson 2.13). The mean is $0.6(-3) + 0.4(3) = -0.6$. The variance is the average square minus the squared mean: $(1 + 9) - 0.36 = 9.64$, a spread of 3.10. This bell is centred in the valley between the humps.

**Model first, $\text{KL}(q\,\|\,p)$.** Now the weights are $q$'s own. $q$ pays for putting mass where $p$ has almost none, such as the valley. It pays nothing for ignoring a hump. If it sits exactly on the left hump, then $p \approx 0.6\,q$ there, and the cost is about $\ln(1/0.6) = 0.51$ nats. On the right hump it would be $\ln(1/0.4) = 0.92$.

> Run it yourself: `python code/entropy_lab.py`

**How to read it.** Compare the first fit with $-0.6$ and 3.10. The grid has steps of 0.1 and 0.05, so expect agreement to within one step. For the second, check whether it chose one hump, which one, and whether its KL is near 0.51. If it did, you have seen a fit that is good where it looks and silent about 40% of reality. Do not compare the two KL values with each other. They measure different things.

"Chance of the middle" shows what each fit would do if you drew samples from it. Compare it with the true chance printed next to the distance.

The script then moves the humps closer, to $\pm2$ and $\pm1$. At some point covering both humps becomes cheaper than choosing one, even with the model first. **If they agree, the direction did not matter there**, and that is the normal case when your model can describe the truth well.

**Which one do you want?** Supervised training puts the data first: you have samples from $p$ and must not call them impossible. Model first is common when you can draw samples from your own model but not from the truth. In lesson [7.34](../../07-llm-applications/advanced/34-dpo.md) the KL is averaged over the new model's own answers and keeps it close to a reference. That direction punishes answers the reference finds strange. It says little about good answers the new model has stopped giving.

## 10. Where it breaks

**1. One confident zero ruins everything.** Give a chance of 0 to something that happens, once in a million examples, and the average loss is infinite. This is the price of rule 3 in section 2, not a bug.

**2. Wrong labels.** Suppose 2% of your yes-or-no labels are wrong, and the model is otherwise perfect. If it claims 0.98, its loss is the entropy, 0.098 nats. If it claims 0.9999, it pays $0.02 \times \ln 10{,}000 = 0.184$ on the wrong labels alone. The model that is more sure of the truth scores worse. So read the examples with the highest loss. They are often label errors, and they also have the most pull in training.

**3. Bits against nats.** A loss of 2.0 in one report and 2.9 in another may be the same result, because 2.0 nats is 2.89 bits.

**4. Density is different.** For continuous values the sum becomes an integral over a density, and a density can be above 1. A uniform value on $[0, 0.5]$ has density 2, so its entropy is $-\ln 2 = -0.693$. Negative entropy is normal there, and it changes if you switch from metres to centimetres. KL stays safe: it compares two densities, so the unit cancels.

**5. Entropy measured on little data is too low.** If you see one letter, your estimate of the distribution puts everything on it, and the entropy is 0. Outcomes you have not met yet are missing from the sum.

## Exercises

**1. By hand.** The truth is $p = [\frac34, \frac14]$ and you believe $q = [\frac12, \frac12]$. Find $H(p)$, $H(p,q)$ and both directions of KL, in bits. (Answer: 0.811, 1, 0.189, and 0.208 reversed.)

**2. Codes that do not fit.** Three letters have chances 0.5, 0.3 and 0.2. Use the codes 0, 10 and 11. What is the average length, and how far is it from the entropy? (Answer: $0.5(1) + 0.3(2) + 0.2(2) = 1.5$ bits against 1.485. The code acts as if the chances were 1/2, 1/4, 1/4, and the 0.015 is the KL from that belief.)

**3. Soft labels.** **Label smoothing** replaces a one-hot label by a mixture with the uniform distribution. With 10 classes and a smoothing of 0.1, the right class gets 0.91 and the others 0.01 each. What is the lowest loss any model can reach? (Answer: the entropy of the label, $-0.91\ln 0.91 - 9 \times 0.01\ln 0.01 = 0.086 + 0.414 = 0.500$ nats. A loss with smoothing cannot be compared with one without.)

**4. In code.** Give the left hump a weight of 0.5 in `two_humps`. Which hump should the model-first fit choose now? (Hint: both humps cost about $\ln 2$. Grid order or rounding breaks the tie here. In an optimiser, the starting point does.)

**5. Say what it pays for.** A weather app claims a 50% chance of rain every day. It rains on 25% of days. Explain to a colleague, without a formula, what the 0.189 bits per day in exercise 1 pays for, and what would still remain after fixing it. (Answer: the app does not know that dry days are more common, and 0.189 is the average price of that ignorance. After fixing it, 0.811 bits remain. They come from not knowing which days are the wet ones, and only better inputs, such as air pressure, can lower them.)

## Check yourself

<details>
<summary>In H(p, q), which distribution does the weighting?</summary>

p, the truth. It decides how often each outcome happens. q sets how much each outcome costs.
</details>

<details>
<summary>Your training loss is stuck at 0.6. Is the model bad?</summary>

You cannot tell from the loss alone. It may be KL, which a better model removes, or entropy, which comes from inputs that do not settle the answer. Look at examples with nearly equal inputs and different labels, or ask how well people do with the same inputs.
</details>

<details>
<summary>Which direction of KL is infinite when the model gives zero chance to something real?</summary>

Truth first, KL(p || q). Model first ignores it, because the model never goes there.
</details>

## Summary

- Surprise is $-\log p$. It follows from asking that independent surprises add.
- Entropy is the average surprise when your beliefs are right. It is also the shortest possible average code.
- Cross-entropy is entropy plus KL. The first part belongs to the problem, the second to your model.
- KL is never negative and has a direction. Truth first covers everything. Model first may settle on one part.
- With one-hot labels, cross-entropy is minus the log of the chance given to the right class.

**Next: [2.23 Softmax and Its Gradient](23-softmax.md).** A model produces raw scores, not probabilities. We turn scores into chances, and find that the gradient of today's loss is remarkably simple.

## Further reading

- Claude Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948). Section 6 derives entropy from a few demands, much like section 2 here. Section 9 has the coding limit.
- David MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itprnn/book.html). Free to download.
- Tom Minka, [*Divergence measures and message passing*](https://tminka.github.io/papers/message-passing/) (2005). For what each direction of KL does to a fit.
