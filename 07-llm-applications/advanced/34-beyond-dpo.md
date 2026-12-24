# 7.34 Beyond DPO: IPO, KTO and ORPO

[Lesson 7.33](33-dpo.md) built DPO. It asks for a lot: pairs of answers, a frozen reference model, and a model that already behaves well. It also never quite stops pushing a pair that it has already won.

Four newer methods each remove one of these problems. We derive each loss from its problem, and work it out on the same two pairs.

By the end you will be able to:

- derive IPO, KTO, ORPO and SimPO from the problem each one solves
- compute all of them by hand, and say where each one stops pushing
- choose a method from the data you have

**You need:** lessons 7.29 (training data), 7.30 (LoRA) and 7.33 (DPO). **Time:** about 3 hours.

The code is in [`code/preference_losses_lab.py`](../code/preference_losses_lab.py). No training has been run for this lesson.

> Run it yourself: `cd 07-llm-applications/code && python preference_losses_lab.py hand`

## 1. The problem

Imagine a help assistant with thumbs buttons. After a month you have 900 up and 100 down (example numbers). DPO cannot use them. It needs two answers to the *same* question, and you have one answer per question.

Now suppose you do have pairs, each judged once by one person. For DPO, one vote means "100% of people prefer this". In lesson 7.33 the loss was smallest at $\sigma(\beta m) = p$, where $p$ is the share of people who prefer the winner. So the margin it aims for is

$$
m^* = \frac{1}{\beta} \ln \frac{p}{1 - p}
$$

With $p = 1$ this is infinite. The push fades as the margin grows, but it never reaches zero.

| Complaint about DPO | Method |
|---|---|
| It never stops pushing a won pair | IPO |
| It needs pairs | KTO |
| It needs a reference model, and a separate SFT run first | ORPO |
| It needs a reference model, and pushes long answers harder | SimPO |

**SFT** (supervised fine-tuning) is plain training on good answers, as in lesson 7.29.

## 2. Two pairs for every method

We keep the pair from lesson 7.33, and add one where training has gone much further. The answer lengths are example values.

| | Reference | Pair A, now | Pair B, now |
|---|---|---|---|
| Chosen (21 tokens) | -44 | -42 | -14 |
| Rejected (15 tokens) | -30 | -33 | -60 |

The methods read three different things from this table:

| | Used by | Pair A | Pair B |
|---|---|---|---|
| Change of each answer, $r = \ln \pi(y) - \ln \pi_{\text{ref}}(y)$ | KTO | +2 and -3 | +30 and -30 |
| Margin, $m = r_w - r_l$ | DPO, IPO | 5 | 60 |
| Average per token, $\bar{\ell} = \ln \pi(y) / n$ | ORPO, SimPO | -2.0 and -2.2 | -0.667 and -4.0 |

By **push** we mean minus the derivative of the loss with respect to the log-probability of an answer. Plus means "make it more likely". For DPO with $\beta = 0.1$ it is $\beta(1 - \sigma(\beta m))$:

- Pair A: $0.1 \times (1 - 0.622) = 0.0378$. The loss is 0.474.
- Pair B: $\sigma(6) = 0.9975$, so the push is $0.1 \times 0.0025 = 0.00025$. The loss is 0.0025.

The push on pair B is small, but it still says *further apart*.

## 3. IPO: give the margin a target

The infinity comes from the logarithm in $\ln \frac{p}{1-p}$. The authors of [IPO](https://arxiv.org/abs/2310.12036) (identity preference optimization) use the plain probability $p$ instead, which can never be above 1. That is the "identity" in the name. Their loss, equation 17, is

$$
\mathcal{L}_{\text{IPO}} = \left( m - \frac{1}{2\tau} \right)^2
$$

A larger $\tau$ (tau) keeps the model closer to the reference, like DPO's $\beta$. Write $t = \frac{1}{2\tau}$ for the target. The winner should gain $t$ more than the loser, and no more than that.

What does it do with split votes? If B wins, the margin changes its sign. So with a share $p$ for A, the average loss is $p\,(m - t)^2 + (1 - p)(-m - t)^2$. Set the derivative to zero:

$$
2p(m - t) + 2(1 - p)(m + t) = 0
\quad\Rightarrow\quad
m^* = (2p - 1)\,t
$$

Compare, with $t = 10$ and DPO's $\beta = 0.1$:

| Votes for A | DPO aims for | IPO aims for |
|---|---|---|
| 50% | 0 | 0 |
| 75% | $10 \ln 3 = 11.0$ | $0.5 \times 10 = 5$ |
| 100% | infinity | 10 |

**By hand.** The push on the chosen answer is $2(t - m)$.

- Pair A: the loss is $(5 - 10)^2 = 25$, and the push is $2 \times 5 = +10$.
- Pair B: the loss is $(60 - 10)^2 = 2500$, and the push is $2 \times (-50) = -100$.

For pair B, IPO pushes *backwards*, until the margin is 10 again. No other method here does that. But IPO's push has no upper limit, while DPO's is at most $\beta$. One strange pair can dominate a batch, so keep gradient clipping on.

**A trap: sum or average?** We used sums over tokens. TRL uses the *average per token* for IPO. A comment in [its code](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_trainer.py) says that the paper does not discuss this, and that its authors confirmed it.

So in TRL the target is $\frac{1}{2\beta}$ *per token*. The default $\beta = 0.1$ asks for a gap of 5, a factor of $e^5 = 148$ at every token. No gentle change does that. Choose the target first. For a margin of about 13 on answers of 130 tokens, you want 0.1 per token, so $\beta = \frac{1}{2 \times 0.1} = 5$.

## 4. KTO: learn from single thumbs

Without pairs we cannot ask "did the winner go up more than the loser?". So we ask: *did this answer go up more than a normal answer does?*

For "normal", the authors of [KTO](https://arxiv.org/abs/2402.01306) (Kahneman-Tversky optimization) use how far the model has moved in general, the KL divergence from lesson 7.33. They call it the **reference point**, $z_0$. The idea is from psychology: people judge a result against a starting point, and each extra gain matters less. A sigmoid has that shape:

$$
v = \begin{cases}
\sigma(\beta (r - z_0)) & \text{thumbs up} \\
\sigma(\beta (z_0 - r)) & \text{thumbs down}
\end{cases}
\qquad
\mathcal{L}_{\text{KTO}} = \lambda\,(1 - v)
$$

$\lambda$ is a weight, one for good answers and one for bad ones.

Why subtract $z_0$? Suppose the model lazily makes *every* text more likely. Then $r$ rises for good answers, but $z_0$ rises too, and nothing is gained.

The true KL needs fresh samples at every step, which is slow. So the paper shifts the answers in a batch by one, so that each prompt gets somebody else's answer. It takes the average change on these wrong pairs, or 0 if that is negative. Changes of +2.5, -1.0 and +1.5 give $z_0 = 3.0 / 3 = 1$. This needs at least 2 examples per batch. The [TRL page](https://huggingface.co/docs/trl/main/en/kto_trainer) asks for at least 4.

**By hand.** Take $z_0 = 1$, $\beta = 0.1$ and weights of 1. The size of the push is $\beta\,\sigma(1 - \sigma)$.

| | $\sigma$ | Loss | Push |
|---|---|---|---|
| A, good, $r = 2$ | $\sigma(0.1) = 0.525$ | 0.475 | +0.0249 |
| A, bad, $r = -3$ | $\sigma(0.4) = 0.599$ | 0.401 | -0.0240 |
| B, good, $r = 30$ | $\sigma(2.9) = 0.948$ | 0.052 | +0.0049 |
| B, bad, $r = -30$ | $\sigma(3.1) = 0.957$ | 0.043 | -0.0041 |

**It gives up at both ends.** $\sigma(1 - \sigma)$ is largest in the middle and goes to zero on *both* sides. Take a good answer with $r = -60$. KTO's push is $0.1 \times \sigma(-6.1) \times (1 - \sigma(-6.1)) = 0.0002$. DPO pushes a pair with margin -60 with almost the full 0.1.

If the label is wrong, that is good. If it is right and the example is just hard, KTO ignores what it most needs to learn. The paper names both sides, and suggests a lower $\beta$ and more epochs against the second.

## 5. ORPO: one run, no reference

The usual path is SFT first, then DPO with the SFT model as its reference. Skipping SFT is risky: the reference is then a model that does not write good answers yet. Skipping DPO has a cost too, because SFT never says what to avoid. The [ORPO](https://arxiv.org/abs/2403.07691) paper (odds ratio preference optimization) trained a small model on chosen answers alone, and the *rejected* answers became more likely as well.

So keep the SFT loss, and add a penalty while the rejected answer is about as likely as the chosen one:

$$
\mathcal{L}_{\text{ORPO}} = \underbrace{-\bar{\ell}_w}_{\text{SFT}} \;-\; \lambda \ln \sigma\!\left( \ln \frac{\text{odds}_w}{\text{odds}_l} \right),
\qquad
\text{odds} = \frac{P}{1 - P}, \quad P = e^{\bar{\ell}}
$$

$P$ is the typical chance of one token of the answer. The **odds** compare it with its opposite: a chance of 0.75 means odds of 3 to 1. No reference appears.

**By hand**, with $\lambda = 0.1$, a value from the paper:

- Pair A: $P_w = e^{-2.0} = 0.1353$, with odds of 0.1565. $P_l = e^{-2.2} = 0.1108$, with odds of 0.1246. The log ratio is 0.228, and $\sigma(0.228) = 0.557$. The penalty is $-\ln 0.557 = 0.586$, and the loss is $2.0 + 0.1 \times 0.586 = 2.059$.
- Pair B: $P_w = 0.513$ and $P_l = 0.018$. The log ratio is 4.035, the penalty is 0.0175, and the loss is $0.667 + 0.002 = 0.668$.

The push on the average $\bar{\ell}_w$ is 1 from SFT, plus $\lambda \frac{1 - \sigma}{1 - P_w}$ from the penalty. For pair A that is $1 + 0.1 \times 0.443 / 0.865 = 1.051$, and for pair B it is 1.004. The penalty is nearly gone in pair B, but SFT keeps pushing: it always wants its text to be more likely.

So **the chosen answers must be good enough to copy.** DPO only needs them to be *better*. If your pairs are "bad" against "terrible", ORPO teaches "bad". $\lambda$ sets the balance: with Mistral 7B, the authors found $\lambda = 1$ worse than 0.1 at extraction, maths and reasoning, and better at open tasks such as roleplay.

## 6. SimPO: score the way the model writes

DPO scores an answer by how far it *moved*. In pair A the rejected answer is at -33 and the chosen one at -42, and DPO still counts a win. But when the model writes, the reference is not there.

Why not score an answer by its own summed log-probability? Because long answers have lower sums. For a long winner to pass a short loser, its tokens must become far too likely. [SimPO](https://arxiv.org/abs/2405.14734) (simple preference optimization) uses the average per token:

$$
\mathcal{L}_{\text{SimPO}} = -\ln \sigma\big( \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma \big)
$$

$\gamma$ (gamma) is a head start for the loser: the winner must lead by $\gamma$ before the pair counts as even. The paper advises $\beta$ from 2.0 to 2.5 and $\gamma$ from 0.5 to 1.5. This $\beta$ only sets the scale of a per-token average, so DPO's 0.1 would be far too small.

**By hand**, with $\beta = 2$ and $\gamma = 1$:

- Pair A: $2 \times (-2.0 + 2.2) - 1 = -0.6$. $\sigma(-0.6) = 0.354$, and the loss is 1.037. The chosen answer leads, but not by enough.
- Pair B: $2 \times (-0.667 + 4.0) - 1 = 5.667$. $\sigma(5.667) = 0.9966$, and the loss is 0.0035.

The push on each average is $\beta(1 - \sigma)$, or 1.291 for pair A. Per token that is $1.291 / 21 = 0.061$ for the chosen answer and $1.291 / 15 = 0.086$ for the rejected one. In DPO every token gets the same push, so long answers get more in total. Here they do not.

This removes the length effect of *summing*. If your raters prefer long answers, that is still in the labels, so keep the length check from lesson 7.33. SimPO also has no leash: its authors warn that in principle the loss could fall while the model gets worse.

## 7. Where does each one stop?

| | Already won | Badly lost | Ever zero? |
|---|---|---|---|
| **DPO** | small push, same direction | full push, up to $\beta$ | never |
| **IPO** | pushes *back* | very large, no limit | yes, at the target |
| **KTO** | small push | small push | never, but fades at both ends |
| **ORPO** | penalty fades, SFT push stays | full penalty and SFT push | never |
| **SimPO** | small push, delayed by $\gamma$ | full push | never |

This also shows how each one treats a wrong label, which often looks like a badly lost pair: the model prefers the other answer, and it is right. DPO and SimPO push at full strength. IPO pushes hardest, although its goal is modest. KTO nearly ignores it.

> Run it yourself: `python preference_losses_lab.py stop`
>
> It prints the push on the chosen answer for margins from -60 to +60. Look for where each column fades or changes sign.

## 8. The code

```python
def ipo_loss(chosen, rejected, ref_chosen, ref_rejected, target):
    margin = (chosen - ref_chosen) - (rejected - ref_rejected)
    return ((margin - target) ** 2).mean()

def kto_loss(logp, ref, good, beta, z0, w_good=1.0, w_bad=1.0):
    gain = logp - ref - z0
    side = torch.where(good, 1.0, -1.0)
    weight = torch.where(good, w_good, w_bad)
    return (weight * (1 - torch.sigmoid(beta * side * gain))).mean()

def log_odds(average):                          # for ORPO
    return average - torch.log(-torch.expm1(average))
```

`kto_loss` has one row per answer, and `good` holds the thumbs. $z_0$ is a plain number: the paper sends no gradient through it. `expm1(x)` computes $e^x - 1$ without losing digits when $P$ is close to 1.

> Run it yourself: `python preference_losses_lab.py check` (compares every gradient with small nudges; the gaps should be tiny)

## 9. The real tool

We read the documentation and source of [TRL](https://huggingface.co/docs/trl/main/en/index) 1.20.0 on 23 December 2026:

| Method | Import | Key settings |
|---|---|---|
| IPO | `from trl import DPOConfig, DPOTrainer` | `loss_type=["ipo"]`, `beta` is $\tau$ |
| KTO | `from trl import KTOConfig, KTOTrainer` | `beta`, `desirable_weight`, `undesirable_weight` |
| ORPO | `from trl.experimental.orpo import ORPOConfig, ORPOTrainer` | `beta` is $\lambda$ |
| SimPO | `from trl.experimental.cpo import CPOConfig, CPOTrainer` | `loss_type="simpo"`, `cpo_alpha=0.0`, `simpo_gamma` |

Anything under `experimental` may change or be removed, so pin the version. KTO wants one row per answer, with the columns `prompt`, `completion` and `label` (true or false). The others want `prompt`, `chosen` and `rejected`.

Four traps:

1. **One name, four meanings.** `beta` is the price of leaving the reference (DPO, KTO), $\tau$ per token (IPO), the weight of the penalty (ORPO), or a scale (SimPO). The default is always 0.1. That does not suit IPO or SimPO.
2. **SimPO needs `cpo_alpha=0.0`.** The default of 1.0 adds an SFT loss.
3. **`loss_type="sigmoid_norm"` in `DPOTrainer` is not the full SimPO.** The documentation links it to that paper, but the code still uses the reference and has no $\gamma$.
4. **ORPO's SFT part covers the prompt too**, as a comment in the [source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/orpo/orpo_trainer.py) says. Lesson 7.29 explained why we normally mask it.

Search the learning rate for each method separately. Sources differ: the KTO paper starts at 5e-6, and the TRL page advises at most 1e-6 for most models at $\beta = 0.1$.

## 10. Which data, and how much?

| | Needs | Reference | SFT first? |
|---|---|---|---|
| **DPO, IPO** | pairs for the same prompt | yes | yes |
| **KTO** | single answers with a yes or no | yes | usually |
| **ORPO** | pairs whose chosen answer is worth copying | no | included |
| **SimPO** | pairs for the same prompt | no | yes |

With LoRA, "no reference" saves little memory, because the reference is your model with the adapter off. You save its forward passes, and `precompute_ref_log_probs=True` in `DPOConfig` does those once, before training.

**How much is enough?** No number holds for every task. In the KTO paper, a Llama 7B model trained with only 10% of the good examples still did better than DPO on all pairs. For your task, train on a quarter, a half and all of the data. If the score still rises at the end, collect more.

**Balance the thumbs.** The paper advises

$$
1 \le \frac{\lambda_{\text{good}} \times n_{\text{good}}}{\lambda_{\text{bad}} \times n_{\text{bad}}} \le 1.5
$$

For 900 up and 100 down with $\lambda_{\text{good}} = 1$, a ratio of 1.5 gives $\lambda_{\text{bad}} = 900 / 150 = 6$, and a ratio of 1 gives 9. So use 6 to 9.

### The decision rule

Take the first line that fits.

1. **Code can check the answer:** lesson [7.35](35-grpo.md).
2. **Only good answers:** SFT.
3. **Single thumbs:** KTO. Do not invent pairs from answers to different questions.
4. **Pairs with good chosen answers, a base model, and time for one run:** ORPO, compared with SFT and then DPO.
5. **Any other pairs:** SFT if the model needs it, then DPO.

Leave DPO only for a reason you can see. If margins keep growing while samples get worse, raise $\beta$, and then try IPO. If answers grow longer than the labels explain, or the reference passes cost too much, try SimPO. Check labels and learning rate first.

## 11. The experiment

We compare the methods on the 640 training pairs of lesson 7.33, from the same model, with the same adapter size.

> Run it yourself: `python preference_losses_lab.py train kto 1e-6`
>
> Use `dpo`, `ipo`, `kto`, `orpo` or `simpo`, and a learning rate. It needs a GPU.

**Keep it honest.** Give each method the same number of learning rates. Choose the rate on training pairs that you hold back, not on the 400 test pairs. You must make that split yourself.

**Score what they share.** The script reports how often the chosen answer moved up more than the rejected one, the answer length, and the KL from the starting model. The first is DPO's own idea of a win, so it favours DPO and IPO. For the real decision, sample answers to the same new questions, let people or a checked judge compare them blind, and use the paired range from [lesson 7.36](36-did-it-get-better.md).

**Read it.** If the range of the difference includes zero, you have not found a better method, so keep the simplest. If one wins with much longer answers, compare again at similar length. If nothing beats the starting model, suspect the data before the loss.

## 12. Where it breaks

**1. Noisy labels.** IPO limits how far one vote can go, but still aims at the wrong side of a wrong label. KTO skips absurd labels, and hard true ones too. Neither repairs the data. Let a second person judge 100 pairs. If the two agree about as often as a coin would, no loss will help.

**2. One-sided thumbs.** People click when they are annoyed or delighted, and "no click" is not a thumbs up. With *only* thumbs up, KTO has nothing to push down, and SFT is simpler.

**3. The thumb judges the question.** If billing questions get thumbs down because prices went up, KTO learns to avoid how you talk about billing. In DPO both answers share the question, so this cancels. Count the share of thumbs down per topic before you train.

**4. Comparing loss values.** When the model equals the reference, DPO gives $\ln 2 = 0.693$, KTO gives 0.5 (with $z_0 = 0$ and weights of 1), and our IPO gives $t^2 = 100$. ORPO and SimPO have no fixed start. So "ORPO 2.06, DPO 0.47" says nothing. Use the start values as a free test instead: if DPO, IPO or KTO starts elsewhere, check the reference and the masking.

## Exercises

**1. By hand.** The chosen answer went from -50 to -45 and the rejected one from -20 to -21. Find the margin, the DPO loss for $\beta = 0.1$, and the IPO loss and push for $t = 4$. (Answer: $m = 5 + 1 = 6$. $\sigma(0.6) = 0.646$, so the DPO loss is 0.437. The IPO loss is $(6 - 4)^2 = 4$, with a push of $2(4 - 6) = -4$ on the chosen answer. DPO pushes the pair apart, and IPO pulls it back.)

**2. Split votes.** Four of five raters prefer A. Where do DPO ($\beta = 0.1$) and IPO ($t = 10$) want the margin? (Answer: $10 \ln 4 = 13.9$, and $(2 \times 0.8 - 1) \times 10 = 6$.)

**3. Harder: break the labels.** Swap chosen and rejected in 20% of the training pairs, with a fixed seed. Train DPO, IPO and KTO on clean and on swapped data. Which loses least? Guess from section 7 first. (No fixed answer. Compare each method with *itself* on clean data, and report a range.)

## Check yourself

<details>
<summary>Why does DPO never stop, when IPO does?</summary>

A pair judged once says "100%". DPO's best margin is the log of the odds, which is then infinite. IPO uses the probability itself, so its target is finite.
</details>

<details>
<summary>Your pairs are "poor" against "awful". Why is ORPO a bad choice?</summary>

Most of its loss is SFT on the chosen answers, so it copies the poor ones. DPO only learns the direction from awful to poor.
</details>

## Summary

- **IPO** gives the margin a finite target and pulls back a pair that went too far. In TRL the target is per token.
- **KTO** learns from single labels, and nearly ignores both easy and hopeless examples.
- **ORPO** adds a small penalty to SFT. It needs no reference, but it copies the chosen answers.
- **SimPO** scores answers by their average per token and asks for a lead of $\gamma$.
- Let the data choose: thumbs mean KTO, and pairs usually mean DPO first.

**Next: [7.35 Checkable Rewards: GRPO](35-grpo.md).** Sometimes code can say whether an answer is right. We train on that, and see how to cheat a badly written check.

## Further reading

- Azar et al., [*A General Theoretical Paradigm to Understand Learning from Human Preferences*](https://arxiv.org/abs/2310.12036) (2023). Section 5 derives IPO.
- Ethayarajh et al., [*KTO: Model Alignment as Prospect Theoretic Optimization*](https://arxiv.org/abs/2402.01306) (2024). Section 4.5 asks "KTO or DPO?".
- Hong et al., [*ORPO: Monolithic Preference Optimization without Reference Model*](https://arxiv.org/abs/2403.07691) (2024). Appendix E shows what $\lambda$ does.
- Meng et al., [*SimPO: Simple Preference Optimization with a Reference-Free Reward*](https://arxiv.org/abs/2405.14734) (2024). Appendix F compares its gradient with DPO's.
- TRL pages for [ORPO](https://huggingface.co/docs/trl/main/en/orpo_trainer) and [CPO with SimPO](https://huggingface.co/docs/trl/main/en/cpo_trainer).
