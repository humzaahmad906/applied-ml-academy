# 6.7 Many Heads and Positions: RoPE and Long Context

Two sentences with the same words:

> The dog chased the cat, so it hid.
> The cat chased the dog, so it hid.

In the first, "it" is the cat. In the second, it is the dog. The attention layer of [lesson 6.6](06-attention-by-hand.md) cannot separate them, because it does not see order. It has a second limit too: each token gets one row of weights, so it can make only one choice about where to look.

This lesson repairs both. Then we ask what happens when the text is longer than anything the model was trained on.

By the end you will be able to:

- split attention into heads, and explain why this costs no extra parameters
- derive RoPE, the way Llama and many other open models mark positions, and work it out by hand
- explain what position interpolation, NTK-aware scaling and YaRN each change (optional)
- say why a long context window does not mean the model uses it well (optional)

**You need:** lesson 6.6, and sine and cosine. **Time:** about 2.5 hours with the lab.

The code is [`code/rope_lab.py`](../code/rope_lab.py). It needs only PyTorch, and no GPU.

```bash
python code/rope_lab.py checks      # the hand example and the tests
python code/rope_lab.py lookback    # three ways to mark positions, on a small task
```

## 1. One head can only blend

Suppose "it" needs two facts: the last animal and the last verb. One head must split its attention between them. Say it gives 0.5 to each, the first has value 4 and the second has value 0. The output is

$$
0.5 \times 4 + 0.5 \times 0 = 2
$$

Values of 3 and 1 also give 2. The next layer sees only the 2, and cannot recover what was read. **An average cannot be undone.**

Two heads solve this. Each has its own weights and its own output slot. Head 1 reads the first token, head 2 the second, and the result is $[4, 0]$.

## 2. Splitting into heads

Running $h$ full attention layers side by side would cost $h$ times as much. Instead, we split the vector. With $d = 256$ and $h = 8$, each head works with $d_{head} = 256/8 = 32$ numbers:

$$
\text{head}_n = \text{Attention}(X W_Q^{(n)},\ X W_K^{(n)},\ X W_V^{(n)})
$$

$$
\text{output} = [\,\text{head}_1,\ \dots,\ \text{head}_h\,]\; W_O
$$

Each $W^{(n)}$ is a $256 \times 32$ matrix. Eight of them, side by side, make one $256 \times 256$ matrix. So the parameters are

$$
4 \times d^2 = 4 \times 256^2 = 262{,}144
$$

for $W_Q$, $W_K$, $W_V$ and $W_O$ together, **whatever the number of heads**. The work to build the scores is the same too: $T^2 \times 256$ multiplications for one head, $8 \times T^2 \times 32$ for eight. What does grow is the number of score tables: eight tables of $T \times T$ in place of one.

![The vector of 256 numbers is cut into eight pieces of 32. Eight heads work side by side, each with its own table of weights. Their results are joined to 256 numbers and mixed by one last matrix.](../images/heads-split-join.svg)

The heads do not talk to each other until $W_O$ at the top. The number of parameters does not depend on the cut: the bottom box and the top box have the same size for 1 head and for 8. Only the middle changes, from one table of weights to eight.

**What is $W_O$ for?** After joining, slots 1 to 32 hold only what head 1 found, and so on. $W_O$ lets each head write to any part of the token's vector.

**How many heads?** More heads means more separate choices, but each has fewer numbers to match with. With $d_{head} = 1$, a query is a single number, and all it can say is "large keys" or "small keys". Our model uses 8 heads of 32.

### In code

We never loop over heads. We reshape, so that the head becomes one more batch dimension:

```python
def split(self, x):
    """[B, T, d] -> [B, h, T, d_head]"""
    B, T, _ = x.shape
    return x.view(B, T, self.h, self.d_head).transpose(1, 2)
```

The order matters. `view` cuts each token's 256 numbers into 8 pieces of 32, and `transpose` then moves the head in front of the time. If you write `x.view(B, self.h, T, self.d_head)` directly, the shape is the same, but numbers from different tokens end up in the same row. Nothing crashes. That is why our `check_heads` test compares this version with a plain loop over the heads. After attention, `y.transpose(1, 2).reshape(B, T, d)` joins the heads again.

## 3. First try at positions: add a vector

The simplest way to mark positions is a second embedding table. Row 0 is added to the first token, row 1 to the second, and so on. These are **learned positions**. The first version of our model works like this. The table has $256 \times 256 = 65{,}536$ parameters.

It works, with two weaknesses. To see the first, look inside a score. If token $x_i$ has position vector $p_i$ added, then

$$
\big((x_i + p_i) W_Q\big) \cdot \big((x_j + p_j) W_K\big)
$$

opens into four terms: word with word, word with position, position with word, and position with position. The last one is where the model can learn "look one token back". But it depends on $i$ and $j$ separately. Nothing links the pair (2, 1) to the pair (5, 4), although both mean "one token back". The model must learn the same fact again for every place in the text.

The second weakness is a hard wall. Position 256 has no row in the table.

The original transformer paper used fixed vectors made of sines and cosines at different speeds, in place of a learned table. The authors tried both and [report nearly identical results](https://arxiv.org/abs/1706.03762) (section 3.5). The fixed vectors remove the wall, but they are still added to the word, so scores still depend on $i$ and $j$ separately.

## 4. RoPE: turn instead of add

We want a score that depends on the words and on the **distance** $i - j$, and on nothing else about position. And we want to get it by changing each query using only its own position $i$, and each key using only $j$, so that the score table is still one matrix multiplication.

**Rotation does exactly this.** Start with vectors of two numbers. Turning a vector by the angle $a$ means multiplying it by

$$
R(a) = \begin{bmatrix} \cos a & -\sin a \\ \sin a & \cos a \end{bmatrix}
$$

We need two facts. Turning by $b$ and then by $a$ is the same as turning by $a + b$. And the transpose turns the other way: $R(a)^\top = R(-a)$, because $\cos(-a) = \cos a$ and $\sin(-a) = -\sin a$.

Now turn the query at position $i$ by $i\theta$, and the key at position $j$ by $j\theta$, where $\theta$ is a fixed angle per step:

$$
\big(R(i\theta)\,q\big) \cdot \big(R(j\theta)\,k\big)
= q^\top R(i\theta)^\top R(j\theta)\,k
= q^\top R\big((j - i)\theta\big)\,k
$$

The positions are gone, and only the distance is left. This is **RoPE**, rotary position embedding, from the [RoFormer paper](https://arxiv.org/abs/2104.09864) (2021).

Think of two clock hands. Moving both tokens along the text turns both by the same amount. The angle between them stays, and the dot product depends only on that angle and the lengths.

![A query and a key at positions 2 and 1, then at 5 and 4: both turn, the angle between them stays](../images/rope-angles.svg)

### Work it out by hand

Take $q = [1, 0]$, $k = [0, 1]$ and $\theta = \pi/6$, which is 30 degrees per position.

**Query at position 2, key at position 1.** The query turns by 60 degrees, the key by 30:

$$
R(60°)\,q = [\cos 60°,\ \sin 60°] = [0.5,\ 0.866]
$$

$$
R(30°)\,k = [-\sin 30°,\ \cos 30°] = [-0.5,\ 0.866]
$$

$$
\text{score} = -0.25 + 0.75 = 0.5
$$

**Query at 5, key at 4.** The query turns by 150 degrees to $[-0.866,\ 0.5]$, the key by 120 degrees to $[-0.866,\ -0.5]$:

$$
\text{score} = 0.75 - 0.25 = 0.5
$$

The vectors are different and the score is the same. For this $q$ and $k$ there is a short formula: the score is $\sin((i-j)\theta)$. A query and key both at 2 give $\sin 0° = 0$. A query at 1 and a key at 2 give $\sin(-30°) = -0.5$. So the score knows direction as well as distance.

### How a head learns "three back"

Training can choose the direction of $q$ and $k$. Let $q = [1, 0]$ and let the key start at the angle $a$, so $k = [\cos a, \sin a]$. The score is then

$$
\cos\big(a - (i - j)\theta\big)
$$

This is largest when $(i - j)\theta = a$. A head that wants the token three steps back learns $a = 3\theta$. It learns this once, for every place in the text.

## 5. Many speeds

One angle is not enough. At 30 degrees per token, the hand is back where it started after 12 tokens, so distance 1 and distance 13 look the same.

A clock solves this with several hands, and so does RoPE. It cuts the head's vector into pairs and turns each pair at its own speed:

$$
\theta_r = 10000^{-2r/d_{head}}, \qquad r = 0, 1, \dots, \tfrac{d_{head}}{2} - 1
$$

Our heads have 32 numbers, so 16 pairs. Pair $r$ comes back to its start after $2\pi/\theta_r$ tokens. That is its **wavelength**:

| Pair | Angle per token (radians) | Wavelength (tokens) |
|---|---|---|
| 0 | 1 | 6.3 |
| 4 | 0.1 | 63 |
| 8 | 0.01 | 628 |
| 15 | 0.000178 | 35,333 |

Fast pairs tell neighbours apart. Slow pairs tell "near" from "far". The score is the sum over all pairs, and it is highest where they agree.

The number 10000 is called the **base**, or `rope_theta` in model settings.

**Why not turn $v$ as well?** Positions should decide *where to look*. The value is *what is handed over*. If we turned it, the same word would arrive as a different vector depending on where it stood.

**What does it cost?** No parameters, and one small multiplication per token. Rotation also keeps the length of a vector, so the reasoning about $\sqrt d$ in lesson 6.6 still holds.

## 6. Build it

```python
def rope(x, positions, freqs, factor=1.0):
    """Rotate the pairs (0,1), (2,3), ... of x: [..., T, d_head] by position x freq."""
    angle = positions[:, None].float() * freqs                 # [T, d_head / 2]
    cos, sin = angle.cos() * factor, angle.sin() * factor
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
```

The last line is the matrix $R$ written out. (`factor` stays at 1, except for YaRN in the optional section 7.) The layer calls it between splitting and attention:

```python
pos = torch.arange(start_pos, start_pos + T, device=x.device)
q, k = rope(q, pos, freqs), rope(k, pos, freqs)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

`start_pos` is there for text generation. When a model writes one token at a time, the new token comes in alone, but its position is not 0. [Lesson 6.12](12-kv-cache.md) uses it.

The `checks` part tests the hand example, the heads against a loop, that lengths are kept, and this, which matters most:

```python
near = rope(q, pos, freqs) @ rope(k, pos, freqs).T
far = rope(q, pos + 1000, freqs) @ rope(k, pos + 1000, freqs).T
torch.testing.assert_close(near, far)
assert not torch.allclose(near, q @ k.T)
```

Shift all positions by 1,000, and no score may move. The last line makes sure that `rope` does something: a function that returned its input unchanged would pass the shift test.

> Run it yourself: `python code/rope_lab.py checks`. Then change one sign in `rope` and see which tests notice.

### Two traps in real code

**1. Two layouts.** We pair neighbours: (0, 1), (2, 3). The Llama code in Hugging Face Transformers pairs the first half with the second half: (0, 16), (1, 17), and so on. Both are correct, because training decides what each number means. But weights trained with one layout give nonsense with the other.

**2. Low precision.** Compute the angles in 32-bit floats. The 16-bit format bf16 keeps only 8 significant bits, so it stores 257 as 256. Two neighbouring tokens would get the same position.

## 7. Longer than the training text (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Our model trains on 256 tokens. What happens at 1,024? A learned table has no row for position 256. RoPE has no table, so it runs. But running is not the same as working. The model has never seen a distance above 255. In training, the angle of pair 8 goes from 0 to 2.55. At distance 1,000 it is 10, which the layers have never met.

The fixes share one idea: **slow the hands down**, so that a longer text covers angles the model knows. Let $s$ be how many times longer we want to go. Here $s = 1024/256 = 4$.

**Position interpolation (PI).** Divide every speed by $s$. Position 1,020 now gets the angle that position 255 had. The price is at short distances. Remember the head that learned $a = 3\theta$ to look three back. The score is largest where the distance times the speed equals $a$. With speed $\theta/4$ that is a distance of **12**. The head now looks at the wrong token. This is why PI comes with extra training: [the paper](https://arxiv.org/abs/2306.15595) extends LLaMA models up to 32,768 tokens with fine-tuning of about 1,000 steps or fewer.

**NTK-aware scaling.** The fast pairs do not need slowing. They already make many full turns within the training length, so a longer text shows them no new angle. So raise the base instead:

$$
\text{base}' = \text{base} \times s^{\,d_{head}/(d_{head} - 2)}
$$

Why that power? Pair 0 has speed $\text{base}^0 = 1$, whatever the base is, so it never changes. For the slowest pair, $r = d_{head}/2 - 1$, the speed is $\text{base}^{-(d_{head}-2)/d_{head}}$. Put in the new base, and the two powers of $s$ cancel to leave exactly $1/s$. The pairs in between are slowed by something in between. For us, $4^{32/30} = 4.39$, so the base becomes about 43,870.

**YaRN.** [YaRN](https://arxiv.org/abs/2309.00071) decides for each pair by counting full turns within the training length $L$: $\text{turns} = L\,\theta_r / 2\pi$.

- More than 32 turns: leave the pair alone.
- Fewer than 1 turn: slow it by $s$, as PI does.
- In between: mix the two, in a straight line.

The limits 1 and 32 are the values the authors recommend for the Llama family. Pair 3, for example, makes $256 \times 0.1778 / 6.283 = 7.245$ turns. The share left alone is $(7.245 - 1)/31 = 0.2015$, so its new speed is

$$
0.7985 \times \frac{0.1778}{4} + 0.2015 \times 0.1778 = 0.0713
$$

All three, in radians per token:

| Pair | Turns in 256 tokens | Original | PI | NTK-aware | YaRN |
|---|---|---|---|---|---|
| 0 | 40.7 | 1 | 0.25 | 1 | 1 |
| 3 | 7.25 | 0.178 | 0.0445 | 0.135 | 0.0713 |
| 7 | 0.72 | 0.0178 | 0.00445 | 0.00931 | 0.00445 |
| 15 | 0.007 | 0.000178 | 0.0000445 | 0.0000445 | 0.0000445 |

PI hurts pair 0, which needed no help. NTK-aware leaves pair 7 too fast, although it never completed a turn in training. YaRN avoids both.

YaRN also makes the softmax a little sharper, because with more tokens to choose from, attention spreads out. It multiplies the rotated $q$ and $k$ by $0.1 \ln s + 1$. For $s = 4$ this is 1.139 for each, so the scores grow by $1.139^2 = 1.30$. That is `factor` in our code. The formula was fitted to experiments, not derived.

### In a real model

In Hugging Face Transformers, this is a setting ([documentation](https://huggingface.co/docs/transformers/main/en/internal/rope_utils), checked 23 December 2026):

```python
config.rope_parameters = {
    "rope_type": "yarn",
    "rope_theta": 10000.0,
    "factor": 4.0,
    "original_max_position_embeddings": 256,
}
```

PI is called `"linear"` there, and `"dynamic"` is the NTK-aware kind. For a published model, use the settings on the model card, and test at the length you need.

## 8. The experiment: look three back

**The task.** The text is random tokens, 32 kinds. At each position the model must repeat the token it saw three steps earlier. One attention layer with 4 heads trains on texts of 64 tokens and is tested on new texts of 256.

**What we compare.** No positions, learned positions, and RoPE, with three seeds each. We report the accuracy inside the training length and beyond it separately, on the same test texts. The learned table has 256 rows, but rows 64 to 255 are never trained. For RoPE, we then change the speeds with PI, NTK-aware scaling and YaRN, for $s = 4$, **without** any extra training (optional, section 7).

> Run it yourself: `python code/rope_lab.py lookback`. Each line shows the accuracy inside the training length, then beyond it. Guessing gives $1/32$.

How to read the result:

- **No positions.** It can only guess among the tokens it has seen. If it does well, the mask is leaking.
- **Learned positions, good inside and near guessing beyond.** This is the wall from section 3.
- **RoPE, good inside and about equal beyond.** Looking three back is the same angle everywhere, so distance alone should not break it. If accuracy falls, a likely reason is the extra tokens at distances the head never learned to ignore.
- **RoPE with PI (optional, section 7).** By our reasoning, the head should now look 12 back and fail, even inside the training length. If it does not, our picture of the head is wrong. Look at its weights.
- **NTK-aware and YaRN (optional, section 7).** They keep pair 0, but they change others. Compare them with plain RoPE too. If plain RoPE wins, that is a fair result. This task needs only short distances, so it shows the *cost* of scaling and none of its benefit. It does not rank the methods for real long texts.

## 9. A long window is not a good memory (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Suppose the model now accepts 128,000 tokens. Two problems remain.

**It costs memory.** To write text, a model stores the key and value of every past token. [Lesson 6.12](12-kv-cache.md) computes that store, and [lesson 6.17](../intermediate/17-smaller-attention.md) makes it smaller.

**It may not find what is there.** In 2023, [Liu and others](https://arxiv.org/abs/2307.03172) moved the useful passage around inside a long input. Models did best when it was at the start or the end, and worse when it was in the middle. This is called **lost in the middle**. It is not a law. In [lesson 7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md) we tested a small model on 15 questions. The first place minus the middle was 0 points, with a 95% range of -18 to +17. That is too wide to say anything, so test your own model.

A **needle test** hides one fact in a long text and asks for it. To make it useful:

1. Change two things separately: the length of the text, and how deep the needle sits.
2. Make up the fact, so the model cannot know it from training. Check by asking without the text.
3. Use many different needles for each cell of the grid.

Even then, a pass proves little. The [RULER](https://arxiv.org/abs/2404.06654) authors gave 17 long-context models harder jobs, such as finding several needles, following a chain of facts and counting words. Most had scored almost perfectly on the simple needle test, and almost all dropped sharply as the text grew.

So there are three different lengths: what the software accepts, what the angles were trained for, and what the model can really use. If you need one passage out of a large pile, searching for it (course 7) is often cheaper than sending the whole pile.

## Exercises

**1. By hand.** With $q = [1, 0]$, $k = [0, 1]$ and 30 degrees per position, what is the score for a query at 7 and a key at 4? And at 14 and 1? What does the second one show? (Answer: distance 3 gives $\sin 90° = 1$. Distance 13 gives $\sin 390° = \sin 30° = 0.5$, the same as distance 1. One speed cannot tell them apart.)

**2. Count the turns.** How many of our 16 pairs make at least one full turn in 256 tokens? (Answer: the wavelength is $2\pi \times 10000^{r/16}$, and it must be at most 256. So $10000^{r/16} \le 40.7$, which gives $r \le 6.4$. That is pairs 0 to 6, so 7 pairs.)

**3. Rotate the value too.** Change the layer so that $v$ is rotated as well. Does the shift test on the scores still pass? Does the layer's output still stay the same? (Answer: the scores do not involve $v$, so that test still passes. The output now changes when all positions shift, because each value arrives turned by its own absolute position. A test on scores alone misses this bug.)

**4. Harder (optional, section 7).** Change the look-back task to need a long distance, for example 40 back, and train on 64 tokens. Which of the four RoPE versions do you expect to suffer least, and why? Write it down before you run it.

## Check yourself

<details>
<summary>RoPE turns each vector by its absolute position. Why does the score depend only on the distance?</summary>

The dot product of two vectors depends on the angle between them. Moving both by the same number of positions turns both by the same angle, so the angle between them does not change.
</details>

<details>
<summary>Why does position interpolation need fine-tuning, even for short texts? (optional)</summary>

It slows every pair, the fast ones too. Heads that learned to look a few tokens back now point at tokens s times further away.
</details>

<details>
<summary>A model passes a needle test at 128,000 tokens. Can you trust it to summarise a contract of that length? (optional)</summary>

No. The test shows that it can find one odd sentence. A summary needs many facts from all over the text. Test that task, at that length.
</details>

## Summary

- One head can only blend. Heads split the vector, so a token can make several choices for the same number of parameters.
- A learned position table teaches "one back" separately at every place, and ends at a wall.
- RoPE turns queries and keys by an angle that grows with position. The score then depends only on the distance.
- To go beyond the training length, slow the rotation. PI slows every pair. The others protect the fast ones. (Optional, section 7.)
- Accepting a long text and using it well are different things. (Optional, section 9.)

**Next: [6.8 The Transformer Block](08-transformer-block.md).** Attention moves information around. We add the part that computes with it, and stack the two into a deep model.

## Further reading

- Su and others, [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864) (2021).
- Peng and others, [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071) (2023). Section 3 explains PI, NTK-aware scaling and YaRN in one notation.
- Hsieh and others, [*RULER: What's the Real Context Size of Your Long-Context Language Models?*](https://arxiv.org/abs/2404.06654) (2024).
