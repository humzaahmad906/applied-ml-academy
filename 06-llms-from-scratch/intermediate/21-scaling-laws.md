# 6.21 Scaling Laws

You have a fixed amount of compute. You can spend it on a big model that reads a little text, or a small model that reads a lot. Both cost the same, and one ends with a lower loss. This lesson derives which one, shows how the rule is measured, and explains why the famous "20 tokens per parameter" is not what the published formula says.

By the end you will be able to:

- derive the best split of a budget between parameters and tokens from $L(N, D) = E + A/N^\alpha + B/D^\beta$
- work out the published Chinchilla optimum at $10^{21}$ FLOPs by hand
- find the bottom of an IsoFLOP bowl, and run that method on our TinyStories model
- decide when to train a smaller model for longer

**You need:** $C \approx 6ND$ from [lesson 6.9](../beginner/09-flops-and-memory.md), the training loop of [lesson 6.10](../beginner/10-training-loop.md), and logarithms. **Time:** about 2 hours, plus a long run for the lab.

The code is [`code/scaling_lab.py`](../code/scaling_lab.py). It has not been run on real training data yet; its `check` command tests the formulas on toy inputs.

```bash
python code/scaling_lab.py check     # the hand sums of this lesson, and the fitters on a known law
python code/scaling_lab.py run       # the IsoFLOP lab: 3 model sizes x 2 budgets
```

## 1. The problem

$N$ is the number of parameters, $D$ the number of training tokens and $C$ the training compute in FLOPs. One training token costs about $6N$ FLOPs, so $C \approx 6ND$. Fix $C$, and doubling $N$ halves the tokens you can afford.

The simple method is "build the biggest model the hardware allows and train it until the money runs out". Up to 2021 that is roughly what happened. The Chinchilla paper ([Hoffmann and others, 2022](https://arxiv.org/abs/2203.15556), opened 23 December 2026) lists GPT-3 with 175 billion parameters and Gopher with 280 billion, both trained on about 300 billion tokens: under 2 tokens per parameter.

The paper then trained **Chinchilla**, 70 billion parameters on 1.4 trillion tokens. Check the compute:

- Gopher: $6 \times 280 \times 10^9 \times 300 \times 10^9 = 5.04 \times 10^{23}$
- Chinchilla: $6 \times 70 \times 10^9 \times 1.4 \times 10^{12} = 5.88 \times 10^{23}$

About the same budget, and the model four times smaller beat Gopher on the paper's benchmarks. The big model had been starved of data. To avoid that mistake we need a formula for loss.

## 2. Power laws

A **power law** is $y = k\,x^{-p}$. Take logs: $\ln y = \ln k - p \ln x$. On log-log axes it is a straight line with slope $-p$, which is why scaling papers are full of log-log plots.

Each doubling of $x$ multiplies $y$ by the same $2^{-p}$, which tempts people to fit cheap runs and extend the line.

**By hand.** A loss term falls as $N^{-0.34}$. To halve it we need $f^{-0.34} = 1/2$, so $f = 2^{1/0.34} = 7.68$ times more parameters. Halving it again costs another 7.68 times. Steady returns on a log scale are fast-growing costs on a normal one.

[Kaplan and others (2020)](https://arxiv.org/abs/2001.08361) (opened 23 December 2026) fitted single power laws like this, counting only **non-embedding** parameters. That choice returns in section 5.

## 3. One formula for both

A power law in $N$ alone assumes data is free. Chinchilla uses

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

- $E$ is the loss of a perfect model: what cannot be predicted from the text before it.
- $A / N^\alpha$ is the cost of a model too small for the job.
- $B / D^\beta$ is the cost of training on a finite number of tokens.

The fitted values (equation 10 of the paper) are $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$, in nats per token on the paper's data and tokenizer. Our TinyStories model will have its own constants. What carries over is the shape.

## 4. The best split, derived

Substitute $D = C / (6N)$:

$$
L(N) = E + A\,N^{-\alpha} + B\left(\tfrac{C}{6}\right)^{-\beta} N^{\beta}
$$

The second term falls with $N$. The third rises, because a bigger model leaves fewer tokens. Set the derivative to zero and multiply by $N$:

$$
-\alpha A\,N^{-\alpha} + \beta B\left(\tfrac{C}{6}\right)^{-\beta} N^{\beta} = 0
\quad\Longrightarrow\quad
\alpha \frac{A}{N^\alpha} = \beta \frac{B}{D^\beta}
$$

At the optimum the two penalties are balanced in the ratio of their exponents. Solving for $N$:

$$
N_{\text{opt}} = G \left(\tfrac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}},
\qquad
D_{\text{opt}} = \frac{C}{6 N_{\text{opt}}},
\qquad
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}
$$

$E$ has gone: a constant does not move a minimum. With the published constants, $N$ grows as $C^{0.28/0.62} = C^{0.452}$ and $D$ as $C^{0.548}$. Almost the same rate.

### Work it out at $10^{21}$ FLOPs

- $\alpha A = 138.18$, $\beta B = 115.00$, ratio 1.2016. With $1/(\alpha+\beta) = 1.6129$, $G = 1.2016^{1.6129} = 1.3447$.
- $C/6 = 1.667 \times 10^{20}$, and $(1.667 \times 10^{20})^{0.4516} = 1.357 \times 10^9$.
- $N_{\text{opt}} = 1.3447 \times 1.357 \times 10^9 = 1.82 \times 10^9$.
- $D_{\text{opt}} = 1.667 \times 10^{20} / 1.824 \times 10^9 = 9.14 \times 10^{10}$.

That is **50 tokens per parameter**. Check the balance: $A/N^\alpha = 0.2885$ and $B/D^\beta = 0.3504$; times the exponents, both are 0.0981. The loss is $1.69 + 0.2885 + 0.3504 = 2.3289$.

### So where does "20" come from?

Not from this formula, where the ratio is not even constant:

$$
\frac{D_{\text{opt}}}{N_{\text{opt}}} = \frac{1}{G^2}\left(\tfrac{C}{6}\right)^{\frac{\alpha - \beta}{\alpha+\beta}}
$$

Since $\alpha > \beta$, it grows as $C^{0.097}$. At Gopher's budget, which the paper counts as $5.76 \times 10^{23}$, it is $50 \times 576^{0.097} \approx 93$. Yet Chinchilla was trained at $1.4 \times 10^{12} / 70 \times 10^9 = 20$.

The paper used three methods (section 6). The first two give exponents of 0.50 and 0.49 for $N$, and its Table 3 pairs 1 billion parameters with 20.2 billion tokens. That is the 20. The formula gave 0.46, and the paper notes that it "predicts even smaller models being optimal at larger compute budgets".

[Besiroglu and others (2024)](https://arxiv.org/abs/2404.10102) (opened 23 December 2026) rebuilt the data from the paper's plots and refitted. The printed constants are rounded (the source file has $\beta \approx 0.2849$), and the optimiser had stopped before converging. Their refit, $E = 1.82$, $A = 482.0$, $B = 2085.4$, $\alpha = 0.348$, $\beta = 0.366$, gives an exponent of 0.51. Put through the same steps at $10^{21}$, it gives about 22 tokens per parameter. The form was fine; the published fit was off by more than a factor of two.

### How much does a wrong split cost?

Hand sums with the published constants at $10^{21}$ FLOPs:

| Model size | Tokens | Loss |
|---|---|---|
| 0.25 x $N_{\text{opt}}$ = 456M | 365B | 2.3899 |
| 0.5 x = 912M | 183B | 2.3438 |
| 1 x = 1.82B | 91B | 2.3289 |
| 2 x = 3.65B | 46B | 2.3433 |
| 10 x = 18.2B | 9.1B | 2.4895 |

A factor of two either way costs about 0.015 nats. The 20-tokens split, $N = \sqrt{10^{21}/120} = 2.89 \times 10^9$, gives 2.3352, only 0.006 worse. A factor of ten, the GPT-3 era mistake, costs ten times more than doubling.

The bowl is flat at the bottom: an error in the optimum is cheap, and the optimum is hard to measure.

## 5. Why Kaplan and Chinchilla disagreed

Kaplan found $N_{\text{opt}} \propto C^{0.73}$; Chinchilla about $C^{0.5}$. Over a thousand-fold budget that is a model $10^{2.19} = 155$ times bigger against $10^{1.5} = 32$. Three papers explain the gap:

1. **The schedule.** Chinchilla says Kaplan used one learning rate schedule and token count for all models. A loss read halfway through a long cosine schedule is higher than that of a run whose schedule *ends* there, which makes short training look bad and pushes the fit to big models.
2. **What counts as a parameter.** [Pearce and Song (2024)](https://arxiv.org/abs/2406.12907) attribute much of the gap to counting non-embedding parameters at small sizes, where the embedding table is a large share.
3. **Smaller details.** [Porian and others (2024)](https://arxiv.org/abs/2406.19146) reproduce Kaplan, then fix the FLOPs of the last layer, the warm-up length and the tuning of each scale, and land on Chinchilla. They also find that careful decay of the learning rate is *not* essential, against explanation 1.

(Both opened 23 December 2026.) A scaling law describes a *recipe*: how you count $N$ and $C$ and how well each run is tuned all move the exponent.

In our lab's smallest model, 950,912 parameters, the embedding table is $4{,}096 \times 128 = 524{,}288$ of them. With tied weights that table is also the output layer, which costs FLOPs on every token. So we count **total** parameters.

## 6. Three ways to measure the law

**Approach 1: the lowest curve.** Train several sizes for several token counts, each run with its own schedule. At each compute level, take the size of the run with the lowest loss, and fit $N_{\text{opt}} \propto C^a$ through those.

**Approach 2: IsoFLOP profiles.** For each of a few budgets, train several sizes, each with $D = C/(6N)$, so the whole group costs the same. Loss against $\ln N$ is a bowl. Fit a parabola, take its bottom, and fit a line through the bottoms on a log-log plot. The Llama 3 report ([Grattafiori and others, 2024](https://arxiv.org/abs/2407.21783), opened 23 December 2026) did exactly this, with budgets from $6 \times 10^{18}$ to $10^{22}$ FLOPs and models from 40 million to 16 billion parameters.

**Approach 3: fit the formula** to all runs at once with a **Huber loss** on the log of the loss (squared for small errors, linear for large ones, so a few odd runs cannot drag the fit), using L-BFGS from a grid of starts. It uses every run, and it is the most fragile, as section 4 showed.

### The bottom of a bowl, by hand

Three runs at one budget, at $x = \log_{10} N$ = 6, 6.5 and 7, with losses 3.10, 2.95 and 3.00. For points spaced by $h$, the parabola's bottom is

$$
x^* = x_2 - h\,\frac{y_3 - y_1}{2\,(y_1 - 2y_2 + y_3)}
$$

$y_1 - 2y_2 + y_3 = 0.20$, positive, so the curve opens upwards. $y_3 - y_1 = -0.10$, so $x^* = 6.5 - 0.5 \times (-0.10)/0.40 = 6.625$, and $N_{\text{opt}} = 10^{6.625} = 4.2 \times 10^6$. The best size actually tried was $3.2 \times 10^6$.

If $y_1 - 2y_2 + y_3 \le 0$ there is no bowl, and the "bottom" means nothing. And three points always fit a parabola exactly, so the fit cannot report its own error. Only more sizes or repeated seeds can.

## 7. The code

The two functions other lessons import:

```python
def chinchilla_optimum(C, A, B, alpha, beta):
    g = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    n = g * (C / 6) ** (beta / (alpha + beta))
    return n, C / (6 * n)

def isoflop_minimum(sizes, losses):
    x = np.log(np.asarray(sizes, dtype=float))
    a, b, _ = np.polyfit(x, np.asarray(losses, dtype=float), 2)
    if a <= 0:
        raise ValueError("the losses do not curve upwards: no bowl, so no minimum to read")
    x_min = -b / (2 * a)
    if not x.min() <= x_min <= x.max():
        log.warning("the bottom lies outside the sizes tried; move the sizes before trusting it")
    return float(math.exp(x_min))
```

There is no `E` in the first signature, because it cannot move the optimum. The parabola is fitted in $\ln N$, where the bowl is close to symmetric. The two guards matter most: without them the function would happily return the top of an upside-down parabola, or a "minimum" far outside every size you trained.

`fit_parametric` is Approach 3, following appendix D.2 of the paper: $L$ is a log-sum-exp of $\ln A - \alpha \ln N$, $\ln B - \beta \ln D$ and $\ln E$, so every term stays positive; a Huber loss with $\delta = 10^{-3}$; L-BFGS in 64-bit floats, run until the gradient is tiny.

`python code/scaling_lab.py check` tests:

1. The hand sums of section 4, and that 0.5, 0.9, 1.1 and 2 times $N_{\text{opt}}$ all give a higher loss.
2. The hand bowl, which must return $10^{6.625}$, and a straight line, which must be refused.
3. Bowls built from the formula at three budgets, which must land within 3% of the closed form. They are not exact parabolas in $\ln N$, hence the room.
4. Approach 3 on runs made from a law *we chose*, with a little noise. It must give back the true exponent. A fitter that cannot recover a law you planted will not recover one hidden in your runs.

## 8. What people do at work

There is no standard scaling-law library. A fitter is a few dozen lines with a general optimiser such as `scipy.optimize.minimize`, or PyTorch as here. The effort goes into the runs:

- **Each run tuned for its own length.** Llama 3 reports a cosine schedule with 2,000 warm-up steps and a peak rate between $2 \times 10^{-4}$ and $4 \times 10^{-4}$ depending on size.
- **Predicting what matters.** Llama 3 predicts benchmark accuracy in two steps: compute to the model's loss on benchmark answers, then that loss to accuracy.
- **Using the flatness.** The same report notes that the bowls flatten as the budget grows, and chose 405 billion parameters where its fit suggested 402 billion.
- **Settings that transfer.** **μP** ([Yang and others, 2022](https://arxiv.org/abs/2203.03466), opened 23 December 2026) rescales initialisation and learning rates by width so that settings tuned on a small model stay best on a large one. The paper transfers them from 40 million to 6.7 billion parameters for 7% of one pretraining run's cost.

## 9. The lab: an IsoFLOP sweep on TinyStories

**Question.** At two small budgets, which of three sizes gives the lowest validation loss, and does the best size grow with the budget?

**Compared.** Three GPT-2 style models from [lesson 6.8](../beginner/08-transformer-block.md), $d_{\text{head}} = 32$:

| Layers | Width | Total parameters |
|---|---|---|
| 2 | 128 | 950,912 |
| 4 | 192 | 2,606,784 |
| 6 | 256 | 5,836,032 |

Each is trained at $3 \times 10^{14}$ and $1.2 \times 10^{15}$ FLOPs with $D = C/(6N)$. The smallest model at the larger budget reads $1.2 \times 10^{15} / (6 \times 950{,}912) = 2.1 \times 10^8$ tokens; the course model at the smaller budget reads $8.6 \times 10^6$.

**Honest test.** The same tokenizer and validation tokens for every run, and no validation text in training. Each run gets only the first $D$ tokens of the training file, so all runs share text and none has more than its budget. Each schedule ends at the run's own last step, with warm-up over the first 5%. One learning rate, $10^{-3}$, for all sizes, which is a weakness (section 10).

**Score.** Final validation loss in nats per token, fair here because every model shares one tokenizer. Use three seeds, so you can compare the bowl's depth with the seed spread.

**Cost.** $3 \times (3 \times 10^{14} + 1.2 \times 10^{15}) = 4.5 \times 10^{15}$ FLOPs per seed. As an example only, at a sustained $10^{11}$ FLOP/s that is 45,000 seconds, 12.5 hours. Measure your own rate with lesson 6.9 first.

**No GPU?** Run one seed at a tenth of the cost: `python code/scaling_lab.py run --budgets 3e13 1.2e14 --seeds 0`. That is $3 \times (3 \times 10^{13} + 1.2 \times 10^{14}) = 4.5 \times 10^{14}$ FLOPs, about 75 minutes at the example speed. The bowls are shallower at these budgets, so compare their depth with the seed spread of Project 1.

> Run it yourself: `python code/scaling_lab.py run --seeds 0 1 2` (after lesson 6.3 has saved `data/tokenizer.json`)

Runs are saved to `data/scaling_runs.json`, so you can resume; `python code/scaling_lab.py fit data/scaling_runs.json` refits without training. It logs, per budget, the mean loss of each size, the bowl's depth, the largest seed spread and the parabola's bottom, then the exponent through the bottoms and Approach 3.

| You see | It means |
|---|---|
| A bowl at both budgets, its bottom at a larger size for the larger budget | The law shows up even here. The exponent from two bottoms is a rough first value with no error bar |
| A warning that the bottom is outside the sizes | The sizes do not bracket the optimum. Move them; do not report the number |
| Loss falls or rises steadily with size | No bowl, and the script refuses it. Same remedy |
| Bowl depth under twice the seed spread | This budget cannot tell the sizes apart. Use a bigger budget or sizes further apart |
| The bottom moves to a *smaller* size at the larger budget | Suspect the single learning rate before the law. Try exercise 4 |
| Approach 3 disagrees with Approach 2 | Expected with six runs and five unknowns |

Do not compare your tokens per parameter with Chinchilla's: different data, tokenizer and scale. The lab teaches the method, not the constant.

## 10. Where it breaks

**1. Extrapolating far.** A fit describes the range you measured. Hold back your largest affordable run, fit without it, and check that the fit predicts it.

**2. Changing the recipe.** The law belongs to one data mix, tokenizer, architecture and optimiser. Every filter in the next lesson changes your constants, and runs on two datasets cannot share a fit.

**3. Small runs tuned worse than big ones.** The small end of the fit rises and the exponent tilts towards big models. That is section 5 in miniature, and the weakness of our lab.

**4. Running out of data.** [Muennighoff and others (2023)](https://arxiv.org/abs/2305.16264) (opened 23 December 2026) found up to 4 epochs of repeated data gave negligible changes in loss against unique data, and that with much more repetition extra compute became worth less and less. If $D_{\text{opt}}$ exceeds your clean corpus, the optimum moves to a bigger model.

**5. Training-optimal is not serving-optimal.** Every served token costs about $2N$ FLOPs. [Sardana and others (2024)](https://arxiv.org/abs/2401.00448) (opened 23 December 2026) add that cost and conclude that with large demand you should train smaller and longer; their models kept improving up to 10,000 tokens per parameter. They note the Llama 3 family was trained on 15 trillion tokens: $15 \times 10^{12} / 8 \times 10^9 = 1{,}875$ tokens per parameter for the 8B model.

### A worked decision

With the published constants we want the optimum's loss of 2.3289 from half the model, $N = 9.12 \times 10^8$.

- Model term: $406.4 / (9.12 \times 10^8)^{0.34} = 0.3652$.
- So the data term must be $2.3289 - 1.69 - 0.3652 = 0.2737$, and $D = (410.7 / 0.2737)^{1/0.28} = 2.21 \times 10^{11}$ tokens, 242 per parameter.
- Training: $6 \times 9.12 \times 10^8 \times 2.21 \times 10^{11} = 1.208 \times 10^{21}$ FLOPs, 21% more.

Each served token saves $2 \times (1.824 - 0.912) \times 10^9 = 1.824 \times 10^9$ FLOPs, so the extra $2.08 \times 10^{20}$ is repaid after $2.08 \times 10^{20} / 1.824 \times 10^9 = 1.14 \times 10^{11}$ served tokens. Past that, the half-size model is cheaper, and needs half the memory. Each further halving costs much more (exercise 4).

**6. Loss is not ability.** A smooth loss curve does not promise smooth benchmark curves. [Lesson 6.20](20-evaluating-base-models.md) showed how to measure base models more carefully.

## Exercises

**1. By hand.** With the published constants, if the budget grows 100 times, by what factor do $N_{\text{opt}}$ and $D_{\text{opt}}$ grow? (Answer: $100^{0.452} = 8.0$ and $100^{0.548} = 12.5$. Their product is 100, as it must be.)

**2. By hand.** Runs at $\log_{10} N$ = 5, 5.5 and 6 have losses 3.40, 3.28 and 3.22. Where is the bottom? (Answer: $y_1 - 2y_2 + y_3 = 0.06$, and $x^* = 5.5 - 0.5 \times (-0.18)/0.12 = 6.25$, outside the sizes tried. Add larger sizes before believing it.)

**3. Kaplan's advice.** Over a 1,000-fold budget, how much bigger does Kaplan's rule make the model than an exponent of 0.49? (Answer: $1000^{0.24} = 5.2$ times.)

**4. Harder: a quarter-size model.** Repeat the worked decision with $N = 4.56 \times 10^8$. (Answer: the formula asks for $1.05 \times 10^{12}$ tokens and $2.886 \times 10^{21}$ FLOPs. The extra $1.886 \times 10^{21}$ divided by a saving of $2 \times (1.824 \times 10^9 - 4.56 \times 10^8) = 2.74 \times 10^9$ per token gives a break-even of $6.9 \times 10^{11}$ tokens, six times the half-size case.)

**5. Fix the learning rate.** Run each lab size at the smaller budget with rates $5 \times 10^{-4}$, $10^{-3}$ and $2 \times 10^{-3}$, choosing the best on a held-out slice of the training file, not the validation tokens. Refit. If the bottom moves by more than the seed spread, the single-rate lab was measuring the learning rate, not the size.

## Check yourself

<details>
<summary>Why does E not appear in the formula for N_opt?</summary>

Adding a constant to a function does not move its minimum. It only changes the loss at the minimum.
</details>

<details>
<summary>Someone says Chinchilla's formula gives 20 tokens per parameter. What do you say?</summary>

The published constants give about 50 at 10^21 FLOPs, growing with the budget. The 20 comes from the paper's other two methods, and a converged refit of the formula agrees with them.
</details>

<details>
<summary>Your IsoFLOP bowl is lowest at the smallest size you tried. What do you do?</summary>

Train smaller sizes at the same budget. A parabola's bottom beyond the edge is an extrapolation.
</details>

<details>
<summary>Your model will serve a trillion tokens. Train it at the compute-optimal size?</summary>

Probably not. A smaller model trained longer can reach the same loss and repay its extra training through cheaper serving. Work out the break-even with your own constants.
</details>

## Summary

- With $L = E + A/N^\alpha + B/D^\beta$ and $C = 6ND$, the best size grows as $C^{\beta/(\alpha+\beta)}$, and at the optimum $\alpha$ times the model term equals $\beta$ times the data term.
- The published constants give $1.8 \times 10^9$ parameters and $9.1 \times 10^{10}$ tokens at $10^{21}$ FLOPs, about 50 per parameter. The famous 20 comes from the paper's other methods; a converged refit agrees with 20.
- Kaplan and Chinchilla differed in scheduling, counting and tuning, not in the physics.
- The bowl is flat: small errors are cheap, and the optimum is hard to measure.
- Use many budgets and sizes, test the fitter on a planted law, never trust a bottom outside your sizes, and train smaller and longer when the model will serve a lot.

**Next: [6.22 Data for Pretraining](22-pretraining-data.md).** Every constant here depends on the data. We follow web text from a raw crawl to a training set, and build the near-duplicate finder that decides what the model reads twice.

## Further reading

- Hoffmann and others, [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (2022). Section 3 and appendix D.
- Besiroglu and others, [*Chinchilla Scaling: A replication attempt*](https://arxiv.org/abs/2404.10102) (2024). A model of how to check a published fit.
- Porian and others, [*Resolving Discrepancies in Compute-Optimal Scaling*](https://arxiv.org/abs/2406.19146) (2024). Kaplan's result taken apart one setting at a time.
