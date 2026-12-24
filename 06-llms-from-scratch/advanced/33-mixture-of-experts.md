# 6.33 Mixture of Experts

A bigger model knows more, and costs more. With an ordinary transformer the two are tied together: every parameter works on every token, so twice the parameters is twice the work per token (lesson 6.9).

A **mixture of experts** (MoE) unties them. It keeps many copies of the feed-forward part, the **experts**, and lets each token use only a few. The model can then store far more than it computes with. Many of the largest open models are built this way.

The idea fits in one sentence. Making it train is harder, because the part that picks the experts tends to pick the same few again and again. Most of this lesson is about that problem.

By the end you will be able to:

- count the total and the active parameters of a published MoE from its configuration
- write a router with top-k choice, and two ways to keep its load even
- derive why the balancing loss is written as a product of $f$ and $P$
- say what capacity, dropped tokens, shared experts and expert parallelism are for
- explain why a phone almost always runs a dense model

**You need:** the transformer block and SwiGLU ([lesson 6.8](../beginner/08-transformer-block.md)), FLOPs per token ([lesson 6.9](../beginner/09-flops-and-memory.md)) and the training loop ([lesson 6.10](../beginner/10-training-loop.md)). **Time:** about 2.5 hours, plus training time.

The code is in [`code/moe_lab.py`](../code/moe_lab.py). The experiment has not been run yet, so this lesson reports no scores. One command checks every hand sum below:

> Run it yourself: `python code/moe_lab.py check`

## 1. The problem

Our modern model from lesson 6.8 has 5,868,800 parameters. Its feed-forward parts hold 3,244,032 of them, 540,672 per layer. They are the largest part of every block.

Suppose you want four times as much room in them. Make the hidden width 2,816 instead of 704. The model grows to 15,600,896 parameters, and the feed-forward work per token grows four times as well.

The hope is that no single token needs all of that room. A story about a dragon may not need the parts that learned about breakfast. We would like each token to use only the parts that suit it, so that the work stays as it was while the room grows.

## 2. Experts and a router

Replace the one feed-forward part by $E$ smaller ones, the experts. Add a small linear layer, the **router**, that gives each expert a score for the current token:

$$
p = \text{softmax}(W_r\, x)
$$

Keep the $k$ experts with the highest scores. Run only those, and add their outputs, each weighted by its score:

$$
y = \sum_{i \in \text{top-}k} g_i\, \text{FFN}_i(x) \qquad g_i = \frac{p_i}{\sum_{j \in \text{top-}k} p_j}
$$

The weights $g$ are rescaled so that the $k$ of them add up to 1.

![A router picks two of four experts for one token](../images/router.svg)

**By hand.** Four experts. The router gives a token the logits $[2, 1, 0, 0]$. The softmax is $[0.6103,\ 0.2245,\ 0.0826,\ 0.0826]$. Keep experts 1 and 2. Rescale: $0.6103 / 0.8348 = 0.7311$ and $0.2245 / 0.8348 = 0.2689$. Experts 3 and 4 do no work for this token.

[Mixtral](https://arxiv.org/abs/2401.04088) writes this differently. It keeps the two largest *logits* first and takes a softmax over only those: $\text{softmax}([2, 1]) = [0.7311,\ 0.2689]$. The same numbers. The two orders always agree, because the softmax denominator cancels when you rescale. `check` tests it on random logits.

**Total and active.** Two counts now matter.

- **Total parameters** decide the memory needed to hold the model.
- **Active parameters** are the ones used for one token. They decide the work, so they are the $N$ in the $2N$ and $6N$ rules of lesson 6.9.

## 3. Count a real one

The Mixtral paper (checked on 23 December 2026, like the DeepSeek-V3 numbers below) lists its shape: width 4,096, 32 layers, a SwiGLU hidden size of 14,336, 32 query heads and 8 KV heads of 128, a vocabulary of 32,000, and 8 experts with 2 active.

| Part | Sum | Parameters |
|---|---|---|
| One expert | $3 \times 4{,}096 \times 14{,}336$ | 176,160,768 |
| All experts | $\times\, 8 \times 32$ | 45,097,156,608 |
| Attention, per layer | $2 \times 4{,}096^2 + 2 \times 4{,}096 \times 1{,}024$ | 41,943,040 |
| Attention, all layers | $\times\, 32$ | 1,342,177,280 |
| Embedding and output | $2 \times 32{,}000 \times 4{,}096$ | 262,144,000 |

The total is about 46.70 billion. The routers add about one million more, and the norms less than that. Only 2 experts work per token, so the active count is $2 \times 32 \times 176{,}160{,}768 + 1{,}342{,}177{,}280 + 262{,}144{,}000 = 12.88$ billion.

The paper says 47B total and 13B active. Note that the name "8x7B" suggests 56B. It is less because only the feed-forward part is copied. Attention and the embedding are shared.

[DeepSeek-V3](https://arxiv.org/abs/2412.19437) goes much further: 671B total and 37B active. Each of its 58 MoE layers has 256 routed experts and 1 shared expert (section 7), each of hidden size 2,048, at a width of 7,168. One expert has $3 \times 7{,}168 \times 2{,}048 = 44{,}040{,}192$ parameters. All 257 experts in 58 layers make 656 billion, which is nearly all of the model. The 9 that work per token make 23 billion of the 37 billion active.

## 4. Why the router collapses

The choice of experts is a top-k, and a top-k has no gradient. The gradient reaches the router only through the weights $g_i$ of the experts that were chosen.

Follow what happens. An expert that is chosen a little more often at the start is trained more, so it gets a little better, so the router learns to choose it more. The others are trained less, get relatively worse, and are chosen less. Left alone, routing can **collapse**: a few experts take nearly all the tokens, and the rest are parameters that never learn.

Collapse costs twice. Quality: the model has the room of 8 experts and uses 2. Speed: when experts live on different GPUs (section 8), the GPU with the popular expert does all the work while the others wait.

## 5. Fix 1: a balancing loss

We add a small term to the loss that is lowest when the load is even. For a batch, measure two things for each expert $i$:

- $f_i$, the share of the token assignments that went to it. This is a count.
- $P_i$, the router's average probability for it over the batch. This is smooth.

The loss used in [Switch Transformer](https://arxiv.org/abs/2101.03961) is

$$
L_\text{balance} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i
$$

**By hand.** Four experts. Half of the assignments go to expert 1, a quarter each to experts 2 and 3, none to expert 4. The average probabilities are the same: $f = P = [0.5,\ 0.25,\ 0.25,\ 0]$. Then

$$
4 \times (0.25 + 0.0625 + 0.0625 + 0) = 1.5
$$

With an even load, every $f_i$ and $P_i$ is $0.25$, and the sum is $4 \times 4 \times 0.0625 = 1.0$.

### Why a product of f and P

Each half of the product has a job.

**$f$ cannot be trained.** It is a count of top-k choices, so it has no gradient. Only $P$ carries one.

**$P$ alone is useless.** The probabilities of every token add up to 1, so $\sum_i P_i = 1$ always. A loss of $\sum_i P_i$ is a constant, and its gradient pushes nothing.

**Together they work.** Treat $f$ as fixed. The gradient of the loss with respect to $P_i$ is $\alpha E f_i$. For our example that is $\alpha \times [2,\ 1,\ 1,\ 0]$. Gradient descent lowers each $P_i$ in proportion to the load of its expert. Because the probabilities must still add up to 1, the share taken from the busy expert goes to the idle ones.

**The even load is the lowest point.** If the router's probabilities match its choices, so $f = P$, the loss is $E \sum_i P_i^2$. With $\sum_i P_i = 1$, this is smallest when all $P_i$ are equal (the Cauchy-Schwarz inequality), and then it is exactly 1.

### Choosing alpha

Too small, and the routing may collapse anyway. Too large, and the router stops caring about which expert *suits* a token, only about spreading them evenly. Then it gains nothing from having experts. Switch Transformer used $\alpha = 0.01$.

One warning before you copy a value. Implementations scale this loss differently. In `transformers`, the counts are divided by the number of tokens, not by the number of assignments, so an even load gives $k$ instead of 1. The same $\alpha$ then means a different push. Read the code before you compare.

### The z-loss

A second small term keeps the router's logits from growing ([ST-MoE](https://arxiv.org/abs/2202.08906)):

$$
L_z = \text{mean over tokens of } \big(\log \textstyle\sum_j e^{\ell_j}\big)^2
$$

For the logits $[2, 1, 0, 0]$, the log-sum-exp is 2.494 and the term is 6.22. For $[20, 10, 0, 0]$ it is about 400. Why care? In bf16, the numbers between 16 and 32 are 0.125 apart, so large logits are stored roughly, and the exponential makes that error worse. ST-MoE reports that this term stabilised training without hurting quality, with a weight of 0.001.

## 6. Fix 2: a bias instead of a loss

Any extra loss also pulls on the rest of the model. DeepSeek proposed [a balance with no loss at all](https://arxiv.org/abs/2408.15664). Each expert gets a bias $b_i$, added to its score **only when choosing** the top $k$. The weights $g_i$ still come from the plain scores. After each step:

- if expert $i$ got more than its share, $b_i \leftarrow b_i - \gamma$
- if it got less, $b_i \leftarrow b_i + \gamma$

This is a thermostat. A busy expert becomes a little harder to choose, an idle one a little easier, and no gradient is involved. (DeepSeek-V3 scores experts with a sigmoid in place of the softmax, and rescales the chosen scores in the same way.) It uses $\gamma = 0.001$ for most of its training. It also keeps a very small balancing loss ($\alpha = 0.0001$), only to avoid extreme imbalance inside a single sequence.

```python
choose_by = probs + self.bias if self.balance == "bias" else probs
chosen = choose_by.topk(self.top_k, dim=-1).indices
weights = probs.gather(-1, chosen)
weights = weights / weights.sum(dim=-1, keepdim=True)
...
self.bias += self.bias_speed * torch.sign(load.float().mean() - load.float())
```

## 7. Capacity, shared experts and smaller experts

**Capacity.** On real hardware, each expert gets a buffer of fixed size. The size is

$$
\text{capacity} = \left\lceil \text{capacity factor} \times \frac{k\,T}{E} \right\rceil
$$

for $T$ tokens. Tokens that arrive after the buffer is full are **dropped**: the layer adds nothing for them, and they continue through the residual connection unchanged.

**By hand.** 8 tokens, 4 experts, $k = 1$, and the loads are $[4, 2, 1, 1]$. With a factor of 1.0, the capacity is 2, so expert 1 drops 2 tokens. With 1.5, the capacity is 3, so it drops 1. But now the buffers have $4 \times 3 = 12$ places and hold 7 tokens, so 5 of the 12 places are padding. A larger factor drops less and wastes more.

`check` builds such a case on purpose, and confirms that the dropped tokens get zeros from the layer. Our lab runs with no capacity limit, so nothing is dropped. Small models can afford that.

**Shared experts.** Some knowledge is needed by almost every token: grammar, common words. If every expert must learn it, it is stored many times. A **shared expert** is used by every token, in addition to the routed ones. It takes the common part, and the routed experts are free to specialise. DeepSeek-V3 has 1 shared and 256 routed experts.

**Smaller experts, more of them.** [DeepSeekMoE](https://arxiv.org/abs/2401.06066) cuts each expert into smaller ones and chooses more of them. The work per token is the same, and the number of possible combinations explodes:

| Experts | Chosen | Combinations |
|---|---|---|
| 8 | 2 | $\binom{8}{2} = 28$ |
| 64 | 8 | $\binom{64}{8} = 4{,}426{,}165{,}368$ |

More combinations let the router build a closer match for each token. The price is more, smaller pieces of work, which are harder to run fast.

Two other ideas, briefly. In **expert choice** routing, each expert picks its top tokens instead, so the load is even by construction, but a token may get zero experts or many. In **sparse upcycling**, an MoE starts as copies of a trained dense model's feed-forward part, plus a new router.

### Experts in a smaller space

More and smaller experts cost traffic: each chosen expert must receive the whole token. With 22 chosen experts that is 22 copies. Must they all see the full width?

[LatentMoE](https://arxiv.org/abs/2601.18089) (January 2026) says no. Shrink the token once with a matrix, "down". The chosen experts work in the small space, and their results are added there. Then enlarge the sum once with a second matrix, "up". The router and the shared expert still read the full token.

![Left, 22 of 512 experts each receive the full token of 4,096 numbers. Right, the token is shrunk once to 1,024 numbers, the experts work on the small version, and their sum is enlarged once](../images/latent-experts.svg)

The two yellow boxes run once per token, however many experts are chosen.

**By hand, tiny.** Take $x = [1, 2, 3, 4]$. "Down" adds places 1 and 3, and places 2 and 4: $[4, 6]$. Two experts read this and return $[1, 0]$ and $[0, 2]$. With the weights 0.7311 and 0.2689 of section 2, the sum is $[0.7311,\ 0.5379]$ (from unrounded weights). "Up" copies it back to four places: $[0.7311,\ 0.5379,\ 0.7311,\ 0.5379]$. In a real model both matrices are learned.

**By hand, real.** [Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/main/config.json) (checked on 25 December 2026) has the sizes of the picture. Its experts have a hidden size of 2,688 and two matrices, because they have no gate.

| Part | Sum | Weights |
|---|---|---|
| One expert, full width | $2 \times 4{,}096 \times 2{,}688$ | 22,020,096 |
| One expert, small space | $2 \times 1{,}024 \times 2{,}688$ | 5,505,024 |
| "Down" and "up", once per layer | $2 \times 4{,}096 \times 1{,}024$ | 8,388,608 |

Each expert is a quarter of the size, and the two extra matrices together cost less than two small experts. The traffic falls by the same factor. At 2 bytes per number, 22 copies are $22 \times 4{,}096 \times 2 = 180{,}224$ bytes at full width, and 45,056 in the small space. This is one way only. Section 8 looks at that bill.

**What it costs, and what it buys.** The experts see a compressed token, so something may be lost. In return there can be more experts, and more of them chosen, for equal work and equal weights. That is how the authors compare it with a normal MoE. [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf) uses the same idea with 896 experts and 16 chosen, at half the width (3,584 of 7,168). It adds a norm before "up".

## 8. Many GPUs, and small devices

A large MoE does not fit on one GPU, so the experts are spread out: some on each GPU. This is **expert parallelism**. Before each MoE layer, every GPU sends each of its tokens to the GPUs that hold the chosen experts, and the results come back. This exchange, in which everyone sends to everyone, is called an **all-to-all**.

**What does it move?** Take DeepSeek-V3's width of 7,168 and 2 bytes per number. If each of the 8 copies of a token travels on its own, that is $8 \times 7{,}168 \times 2 = 114{,}688$ bytes out and the same back: 229,376 bytes per token, per MoE layer. Real systems try hard to reduce this. DeepSeek-V3 sends each token to at most 4 machines, and still describes the ratio of computation to communication as "approximately 1:1", which it then hides by overlapping the two. A busy expert makes everyone wait for its GPU. That is the second reason balance matters. [Lesson 6.24](../intermediate/24-many-gpus.md) covers parallel training in general.

**Why small devices stay dense.** A phone has little memory. An MoE must keep *all* experts in memory, even though it uses few of them. Mixtral stores 47B parameters to do the work of 13B: in bf16, about 93 GB. In the same memory you could hold a dense model of 47B, and the DeepSeekMoE paper treats such a dense model as the upper bound that an MoE of the same total size approaches. So when memory is the limit, the MoE is the weaker use of it. It wins only on work per token, which is not what a phone runs out of first.

When memory is plentiful and the batch is large, the trade is good. Compute follows the active count. But note what happens to memory traffic. With 8 experts and 2 chosen at random, an expert is skipped by one token with probability $6/8$. With a batch of 8 tokens, it is skipped by all of them with probability $(3/4)^8 = 0.10$. So about 90% of the experts must be read anyway. The Mixtral paper puts it as "more suitable for batched workloads".

## 9. The lab

The question: at equal work per token, does an MoE learn more than a dense model? And does it need help to keep its load even?

All runs use the modern model of lesson 6.8, the same tokens, the same steps, the loop of lesson 6.10, and three seeds. The MoE versions have 8 experts of hidden size 352 with 2 active. Two of them make 704, the size of the dense layer, so the active count is the dense count plus the small routers: 5,881,088.

| Run | Total | Active |
|---|---|---|
| Dense | 5,868,800 | 5,868,800 |
| Dense, 4 times wider | 15,600,896 | 15,600,896 |
| MoE, no balancing | 15,613,184 | 5,881,088 |
| MoE, balancing loss with $\alpha = 0.01$ | 15,613,184 | 5,881,088 |
| MoE, bias | 15,613,184 | 5,881,088 |

The wide dense model has nearly the same total as the MoE, and four times its work. It shows what the extra room is worth when every token may use all of it.

> Run it yourself: `python code/moe_lab.py --data-dir data`

For each run, the script prints the validation loss and, for every layer, the share of tokens each expert got over the last 100 steps. An even load is 0.125 each. How to read it:

- **Look at the shares first.** A layer where one or two experts take most of the tokens has collapsed. Compare "no balancing" with the other two.
- **If "no balancing" stays even, say so.** At this size, with this data and only a few thousand steps, there may be no collapse to see. Then try more steps, or a higher learning rate, before concluding that balancing is not needed.
- **Compare validation losses with the spread over seeds.** The MoE runs are worth something if they beat the dense model by more than that spread. Where they land relative to the wide dense model tells you how much of the extra room they use.
- **Balancing that costs quality** shows up as an even load with a worse loss than the bias version. That is the effect the loss-free method was designed to avoid.
- **Do not read the seconds as the speed of MoE.** Our layer loops over experts in Python, and real systems use special kernels. The seconds only tell you how long to wait.

To test the z-loss, add `--z 0.001` and compare the loss curves for spikes.

## 10. Where it breaks

**Fine-tuning a sparse model.** Routing that was balanced on broad pretraining data can become unbalanced on a narrow fine-tuning set. Keep watching the load.

**A batch of one.** Balance is measured over a batch. With one short sequence, it means little. This is one reason DeepSeek-V3 adds a balance term for each sequence.

**Comparing at equal total parameters.** An MoE should be expected to lose to a dense model of its total size on the same data, since that model does more work per token. That is the wrong comparison. Compare at equal work, or equal cost to serve, and state which.

**Dropped tokens at test time.** A capacity limit that dropped few tokens in training can drop many on a strange input. Count the drops when you serve, and do not use a capacity limit at all if you can afford it.

## Exercises

**1. By hand.** Four experts, $f = [0.4, 0.3, 0.2, 0.1]$, and $P = f$. Find the balancing loss before $\alpha$. (Answer: $4 \times (0.16 + 0.09 + 0.04 + 0.01) = 1.2$.)

**2. By hand.** Mixtral, but with 16 experts and 2 active. Find the total and the active count. (Answer: the experts become $16 \times 32 \times 176{,}160{,}768 = 90.19$ billion, so about 91.80 billion total. The active count does not change: 12.88 billion.)

**3. By hand.** 12 tokens, 3 experts, $k = 1$, capacity factor 1.0. The loads are $[7, 3, 2]$. How many tokens are dropped, and what share of the buffer places is empty? (Answer: capacity 4, so 3 dropped. The places hold $4 + 3 + 2 = 9$ of 12, so a quarter are empty.)

**4. Shared or not.** In `experiment`, add a run built with `moe_model(cfg, n_experts=8, top_k=1, width=352, n_shared=1)`. The active count stays the same (`check` counts this model). Compare its loss and load with the top-2 model.

## Check yourself

<details>
<summary>An MoE has 100B total parameters and 10B active. What does each number tell you?</summary>

The total decides the memory needed to hold the model. The active count decides the work per token, so use it in 2N and 6N.
</details>

<details>
<summary>Why does the router collapse without help?</summary>

Only the chosen experts are trained on a token. An expert that wins early gets more training, becomes better, and wins more often.
</details>

<details>
<summary>Why is the balancing loss not simply the sum of the average probabilities?</summary>

They always add up to 1, so that sum is a constant with zero gradient. Multiplying by the load f makes the push on each expert proportional to how busy it is.
</details>

<details>
<summary>Should a model for a phone be an MoE?</summary>

Usually not. The phone must store every expert. For the same memory, a dense model with all its parameters active is stronger.
</details>

## Summary

- An MoE copies the feed-forward part into experts, and a router picks $k$ of them for each token. Total parameters set the memory, active ones set the work.
- The router tends to collapse onto a few experts. A balancing loss $\alpha E \sum f_i P_i$ or a selection bias keeps the load even.
- Capacity limits drop tokens. Shared experts hold common knowledge. Smaller experts give the router more combinations. Experts can also work on a smaller copy of the token (LatentMoE).
- Spreading experts over GPUs needs an all-to-all exchange, and a busy expert makes everyone wait.
- MoE trades memory for compute. It suits large batches on large machines, not small devices.

**Next: [6.34 Before Attention: Recurrent Networks, LSTM and Seq2seq](34-recurrent-networks.md).** A mixture of experts makes the feed-forward half larger at the same cost. Attention, the other half, still grows with every token. We go back to the networks that kept a memory of fixed size, and see why they lost.

## Further reading

- Shazeer and others, [*Outrageously Large Neural Networks*](https://arxiv.org/abs/1701.06538) (2017). The sparse MoE layer, between LSTM layers.
- Fedus, Zoph and Shazeer, [*Switch Transformers*](https://arxiv.org/abs/2101.03961) (2021). Top-1 routing, the balancing loss and capacity.
- Zoph and others, [*ST-MoE*](https://arxiv.org/abs/2202.08906) (2022). A practical guide to stable training, with the z-loss.
- DeepSeek-AI, [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437) (2024). Section 2.1 for shared experts and the loss-free bias.
