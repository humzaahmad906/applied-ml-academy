# 6.35 Before Attention: Recurrent Networks, LSTM and Seq2seq

Before 2017, a neural network usually read text one word after another, with a memory that it updated as it went. That is a **recurrent network**. The transformer replaced it, and the usual reasons are slogans: "RNNs forget" and "RNNs are slow". In this lesson we derive both.

Two reasons to care. Attention was invented to repair a recurrent network, and it makes more sense once you have seen what was broken. And recurrence is back: the models in [lesson 6.36](36-hybrids.md) carry a memory from step to step again.

By the end you will be able to:

- write a recurrent layer and an LSTM layer from scratch, and check them against PyTorch
- derive why a gradient shrinks or explodes as it travels back through time
- explain what each LSTM gate does
- work out one step of the original attention by hand
- say why transformers dropped recurrence, and what that cost them

**You need:** lesson 2.20 (The chain rule with matrices), a training loop ([lesson 6.10](../beginner/10-training-loop.md)) and attention ([lesson 6.6](../beginner/06-attention-by-hand.md)). **Time:** about 2.5 hours, plus training time.

The code is in [`code/rnn_lab.py`](../code/rnn_lab.py). One command checks the hand sums. The experiments have not been run yet, so this lesson reports no scores.

> Run it yourself: `python code/rnn_lab.py check`

## 1. The problem

Read this:

> Lily found a red ball under the bed. It was old and a bit flat, and the dog had chewed one side of it. She picked it up and ran to the garden. "Look!" said ___

You know who is speaking. The name is more than thirty words back.

The bigram model of [lesson 6.2](../beginner/02-bigram-model.md) cannot do this, because it sees one token. We would like a model that reads a text of any length, uses the same weights at every position, and carries what matters forward.

## 2. A network with a memory

Keep a vector $h$, the **hidden state**. At each step, mix the old state with the new input:

$$
h_t = \tanh(W h_{t-1} + U x_t + b)
$$

Here $x_t$ is the embedding of token $t$. $U$ reads the input, $W$ carries the memory, and $\tanh$ keeps every number between -1 and 1. To predict the next token, turn $h_t$ into logits, as in [lesson 6.4](../beginner/04-neural-next-token.md).

$W$, $U$ and $b$ are the same at every step, so the network can read ten tokens or ten thousand.

```python
def forward(self, x, h=None):                       # x [B, T, d_in]
    if h is None:
        h = x.new_zeros(x.shape[0], self.d_hidden)
    states = []
    for t in range(x.shape[1]):
        h = torch.tanh(self.U(x[:, t]) + self.W(h))
        states.append(h)
    return torch.stack(states, dim=1), h
```

Two things to remember. Step 5 needs the state of step 4, so the steps cannot be computed at the same time (section 8). And the state has a fixed size: after ten words or a whole book, everything the network knows must fit in those numbers (section 6).

### Three steps by hand

Make everything a single number: $w = 0.5$, $u = 1$, $b = 0$. The inputs are 1, 0, 0. So something happens at step 1 and then nothing.

$$
\begin{aligned}
h_1 &= \tanh(1) = 0.7616 \\
h_2 &= \tanh(0.5 \times 0.7616) = 0.3634 \\
h_3 &= \tanh(0.5 \times 0.3634) = 0.1797
\end{aligned}
$$

The memory of step 1 is fading. A larger $w$ would keep it longer. The real question is whether training can *find* a better $w$.

## 3. Learning backwards through time

To train the network, unroll the loop. A sequence of 100 tokens is a network of 100 layers that all share the same weights. Backpropagation on it is called **backpropagation through time**.

Suppose the loss is at step $T$, and the useful information came in at step $t$. The gradient walks back from $h_T$ to $h_t$, one step at a time:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}}
$$

For our single-number network, the slope of $\tanh$ is $1 - \tanh^2$, so one factor is

$$
\frac{\partial h_k}{\partial h_{k-1}} = w\,(1 - h_k^2)
$$

Here:

- step 3 back to 2: $0.5 \times (1 - 0.1797^2) = 0.4838$
- step 2 back to 1: $0.5 \times (1 - 0.3634^2) = 0.4340$
- step 1 back to its input: $1 - 0.7616^2 = 0.4200$

Multiply them: $0.4838 \times 0.4340 \times 0.4200 = 0.0882$. Nudge the first input a little, and the final state moves by 9% of that. This was only two steps back.

### Why it goes wrong

The gradient is a **product** with one factor for each step.

| Factor per step | After 10 steps |
|---|---|
| 0.5 | $0.5^{10} = 0.00098$ |
| 1.5 | $1.5^{10} = 57.7$ |

Below 1, it goes to zero. This is the **vanishing gradient**. Above 1, it blows up. This is the **exploding gradient**. Only a factor very near 1 survives a long walk, and nothing in the network holds it there.

### You cannot fix it with a larger weight

A natural idea is to pick $w$ a little above 1. Take $w = 1.2$ with no input. The state settles where $h = \tanh(1.2\,h)$, which is at $h = 0.6586$. Check: $\tanh(1.2 \times 0.6586) = \tanh(0.7903) = 0.6586$. The factor there is

$$
1.2 \times (1 - 0.6586^2) = 0.6795
$$

The weight is above 1 and the gradient *still* vanishes: $0.6795^{10} = 0.021$. The state stays away from zero, so the network remembers that something happened. But the $\tanh$ is flatter there, so small changes no longer reach the end. [Pascanu and others](https://arxiv.org/abs/1211.5063) work this out in detail.

### With real vectors

For vectors, one factor is a matrix:

$$
\frac{\partial h_k}{\partial h_{k-1}} = \operatorname{diag}(1 - h_k^2)\; W
$$

The diagonal part stretches a vector by at most 1. $W$ stretches it by at most its largest singular value $\sigma$, from lesson 2.25 (SVD from scratch). So $n$ steps stretch by at most $\sigma^n$:

- If $\sigma < 1$, the gradient **must** vanish.
- If $\sigma > 1$, it **may** explode. It does not have to, as $w = 1.2$ just showed.

### What this does to learning

The gradient for $W$ is a sum over all the steps where $W$ was used. The nearby steps still give healthy terms, and the *far* ones become invisible next to them. So the loss goes down and the training looks fine. The network learns that "the" is followed by a noun. It never learns that "Lily" thirty words ago decides the next word. **A vanishing gradient does not look like a bug. It looks like a model that is a bit disappointing.**

## 4. The easy half: clipping

Exploding gradients are loud: the loss jumps, or becomes NaN. The fix is to measure the length of the whole gradient, and if it is above a limit $\tau$, scale it down to that limit:

$$
g \leftarrow g \cdot \frac{\tau}{\lVert g \rVert} \quad \text{if } \lVert g \rVert > \tau
$$

With $g = [30, 40]$, the length is 50. With $\tau = 5$ we get $[3, 4]$. The direction stays the same. You used this in lesson 6.10 as `clip_grad_norm_`.

Clipping does nothing for vanishing. There the total is not too small. It is made of the wrong parts, and scaling keeps the proportions.

## 5. LSTM: keep, then edit

The plain network rebuilds its whole memory at every step. The **LSTM** (long short-term memory, Hochreiter and Schmidhuber, 1997) edits it instead. It has a second vector, the **cell** $c$, which moves forward almost untouched:

$$
c_t = f_t \odot c_{t-1} + i_t \odot g_t
$$

The sign $\odot$ means multiply number by number. $g_t$ is the new content, and $f_t$ and $i_t$ are **gates**: vectors of numbers between 0 and 1 that say how much passes.

- The **forget gate** $f_t$ says how much of each old number to keep.
- The **input gate** $i_t$ says how much new content to write.
- The **output gate** $o_t$ says how much of the cell to show to the rest of the network.

Each one looks at the input and the last hidden state:

$$
\begin{aligned}
f_t &= \sigma(U_f x_t + W_f h_{t-1} + b_f) \qquad
i_t = \sigma(U_i x_t + W_i h_{t-1} + b_i) \\
o_t &= \sigma(U_o x_t + W_o h_{t-1} + b_o) \qquad
g_t = \tanh(U_g x_t + W_g h_{t-1} + b_g) \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

![An LSTM cell. The input x and the last state h feed four small networks. Three of them are gates. The cell c runs straight through the middle: it is multiplied by the forget gate, and the new content is added](../images/lstm-cell.png)

<sub>Picture: ["lstm_cell"](https://github.com/dvgodoy/dl-visuals/blob/main/RNNs/lstm_cell.png) from dl-visuals by Daniel Voigt Godoy, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). White background added.</sub>

Follow the grey line in the middle: the cell is only multiplied once and added to once.

The colours are those of the author. Blue is the output gate, red the forget gate, green the input gate, and black makes the new content $g$. `Sig` is the sigmoid, and `*` multiplies number by number. A mark such as c' means the value after this step, which our formulas write as $c_t$.

**One step for one number.** The cell holds 2. The gates are $f = 0.9$, $i = 0.1$, $o = 0.5$, and the new content is $g = 0.5$. Then $c = 0.9 \times 2 + 0.1 \times 0.5 = 1.85$, and the network shows $h = 0.5 \times \tanh(1.85) = 0.476$.

### Why this helps the gradient

Follow the cell back one step. Along the direct path,

$$
\frac{\partial c_t}{\partial c_{t-1}} = f_t
$$

There is no $W$ and no slope of $\tanh$. The factor is a gate, and the network *chooses* it. For a number worth keeping, it can learn to hold the gate near 1.

![The path of the gradient in a plain recurrent network and in an LSTM](../images/gradient-path.svg)

With a gate of 0.9 over ten steps, $0.9^{10} = 0.349$ survives. Compare that with 0.00098 for the plain factor of 0.5.

There are other paths, because $c_{t-1}$ also changes $h_{t-1}$ and so the gates of step $t$. Those can vanish or explode as before. But the gradient is the sum over all paths, so one good path helps. The residual connection in [lesson 6.8](../beginner/08-transformer-block.md) is the same idea, across depth instead of time.

### The gate starts half shut

There is a trap here. A forget gate with zero bias and small weights starts at $\sigma(0) = 0.5$. A fresh LSTM can forget as fast as the network it was built to replace. The fix is to start with the gate more open, by giving $b_f$ a positive value:

| Starting bias $b_f$ | Gate | After 10 steps |
|---|---|---|
| 0 | 0.500 | 0.00098 |
| 1 | 0.731 | 0.044 |
| 3 | 0.953 | 0.615 |

[Jozefowicz and others](https://proceedings.mlr.press/v37/jozefowicz15.html) compared thousands of recurrent designs, and reported that a bias of 1 closed the gap between the LSTM and its main rival, the GRU. PyTorch does not set it for you. It also keeps two bias vectors and adds them, so if you set both to 1, you get 2.

### It is not infinite

A gate of 0.9 over 100 steps leaves $0.9^{100} = 0.000027$. To keep half of the signal that long, the gate must be $0.5^{1/100} = 0.9931$. The LSTM moved the wall. It did not remove it.

**The GRU** (Cho and others, 2014) is a lighter version. It drops the separate cell and uses one gate for both jobs: $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$. Whatever share it writes, it forgets the same share. It has three sets of weights where the LSTM has four.

## 6. Seq2seq, and the sentence in a bottle

In translation, the output has a different length and order from the input. In 2014 [Sutskever and others](https://arxiv.org/abs/1409.3215) used two LSTMs. The **encoder** reads the source sentence and hands its final state to the **decoder**, which writes the translation one word at a time. This is a **sequence-to-sequence** model, or seq2seq.

One state of fixed size passes between them. A 5-word sentence and a 50-word sentence get the same room. This is the **bottleneck**.

- Sutskever's team fed the source sentence in **backwards**, and their BLEU score, a measure of translation quality, went from 25.9 to 30.6. Their explanation is that the first source words then sit close to the first target words. In our terms: fewer factors in the product.
- [Bahdanau and others](https://arxiv.org/abs/1409.0473) plotted quality against sentence length for a model with a single vector. It fell steeply as sentences grew longer.

## 7. Attention is born

Bahdanau's idea was to stop squeezing. Keep *all* the encoder states $h_1, \dots, h_n$. Each time the decoder wants to write a word, let it look back and choose.

A small network compares the decoder state $s$ with every encoder state. The scores go through a softmax, and the result is a weighted average, the **context**:

$$
e_j = v^\top \tanh(W s + U h_j) \qquad
\alpha_j = \frac{\exp(e_j)}{\sum_k \exp(e_k)} \qquad
\text{context} = \sum_j \alpha_j h_j
$$

### One step by hand

Three source words, with states $h_1 = [1, 0]$, $h_2 = [0, 1]$, $h_3 = [1, 1]$. The decoder state is $s = [1, 0]$. To keep it readable, let $W$ and $U$ be the identity, and $v = [2, -1]$. We need $\tanh(1) = 0.7616$ and $\tanh(2) = 0.9640$.

| Word | $s + h_j$ | tanh | Score $e_j$ | $\exp(e_j)$ | Weight |
|---|---|---|---|---|---|
| 1 | [2, 0] | [0.9640, 0] | 1.9281 | 6.8761 | 0.5623 |
| 2 | [1, 1] | [0.7616, 0.7616] | 0.7616 | 2.1417 | 0.1751 |
| 3 | [2, 1] | [0.9640, 0.7616] | 1.1665 | 3.2106 | 0.2626 |

The exponentials add up to 12.2284. The context is

$$
0.5623\,[1, 0] + 0.1751\,[0, 1] + 0.2626\,[1, 1] = [0.8249, 0.4377]
$$

The vector is made mostly from word 1, for this output word only. At the next word the decoder chooses again.

![Left, the decoder receives only the last encoder state. Right, the decoder looks at all three encoder states with the weights 0.56, 0.18 and 0.26 and receives their mix](../images/bottle-or-look-back.svg)

On the left everything must fit through one arrow; on the right the number of arrows grows with the sentence.

Two things changed at once. The memory now **grows** with the input, so there is no bottle. And the gradient has a **short path**, from the output straight to $h_1$, with no product over time.

Rename the parts: $s$ is the query, and $h_j$ is both the key and the value. Replace the small scoring network by a dot product, and you have lesson 6.6.

## 8. Why the transformer dropped recurrence

Bahdanau's model had both: recurrence to read, attention to look back. The transformer paper, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), removed the recurrence. Compare one layer of each on $n$ tokens of width $d$:

| | Recurrent layer | Self-attention layer |
|---|---|---|
| Work | $n\,d^2$ | $n^2\,d$ |
| Steps that must wait for each other | $n$ | 1 |
| Longest path between two tokens | $n$ | 1 |
| Memory while generating | fixed | grows with $n$ |

**Recurrence is not more work.** When $n$ is larger than $d$, it is less.

The second row matters most on a GPU, which is built to do thousands of things at once. With 256 tokens, a recurrent layer does 256 small jobs in a queue, and self-attention does one large job. In training we know all the tokens in advance. Attention can use that and recurrence cannot. So in the same time the transformer can read more text, and [lesson 6.21](../intermediate/21-scaling-laws.md) shows what more text is worth.

The third row is section 3. The last row is the price: the KV cache of [lesson 6.12](../beginner/12-kv-cache.md) grows with every token, while an LSTM carries the same few numbers forever.

But the queue exists only because of the $\tanh$ and the gates that depend on $h$. Without them the update is linear in the state, and a linear chain can be computed in parallel. That thought is the start of lesson 6.36.

## 9. Check the cells

The LSTM is as short as its formulas. One matrix computes all four rows, and we cut the result in four:

```python
i, f, g, o = (self.U(x[:, t]) + self.W(h)).chunk(4, dim=-1)
c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
h = torch.sigmoid(o) * torch.tanh(c)
```

The order is the one in the [PyTorch documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html), so `check` can copy the weights of `nn.LSTM` into our class and demand the same states. It also cuts a sequence in two, carries the state across, and demands the same answer as in one go. That catches a common bug, which is losing the state between batches. At work, use `nn.LSTM`: our Python loop is slow.

**How many weights?** Four rows, each with $d_\text{in}\,d$ for the input, $d^2$ for the memory, and two biases of size $d$ in PyTorch. With $d_\text{in} = d$ that is $8d^2 + 8d$ per layer. A plain RNN has a quarter of that. For $d = 489$, two layers give 3,833,760, and the embedding, shared with the output, adds $4{,}096 \times 489 = 2{,}002{,}944$.

## 10. The lab

**1. Does the gradient survive?** No training. Feed random input to fresh layers, and measure the size of the gradient that arrives $k$ steps before the end, for a plain RNN and for LSTMs with a forget bias of 0, 1 and 3.

> Run it yourself: `python code/rnn_lab.py gradients`

If the size shrinks by the same factor from 0 to 10 as from 10 to 20, there is a constant factor per step, as in section 3. Then compare the LSTM with bias 0 to the plain RNN, and to bias 3.

**2. Can it learn to remember?** The first token is one of 8 symbols. Then comes filler. At the end the network must name the symbol. Guessing scores 0.125. Hidden size, steps, learning rate and test set are equal, and there are three seeds.

> Run it yourself: `python code/rnn_lab.py recall --distances 5 20 50 100`

Look for the distance at which each network falls to 0.125, and at the spread between seeds. If one seed is near 1.0 and another at 0.125, the network *can* hold the symbol but training does not always find out how. An average would hide that. If the plain RNN copes at every distance, make the distance longer. If nothing learns even at 5, raise `--steps`. Note that an LSTM of the same hidden size has four times the weights. Exercise 3 removes that advantage.

**3. Does it matter for stories?** We train a plain RNN, an LSTM and the GPT-2-style transformer of [lesson 6.13](../beginner/13-project-story-model.md), on the same tokens, with the `train` function of lesson 6.10. The sizes are matched by choosing the width:

| Model | Layers | Width | Parameters |
|---|---|---|---|
| Plain RNN | 2 | 800 | 5,840,000 |
| LSTM | 2 | 489 | 5,836,704 |
| Transformer | 6 | 256 | 5,836,032 |

> Run it yourself: `python code/rnn_lab.py stories --data-dir data`

It reads the data and tokenizer exactly as lesson 6.10 does. The score is the validation loss, next to the bigram loss, with the bigram's alpha chosen on training ids as in lesson 6.10.

- **Compare the gap between models with the spread over seeds.** If the ranges overlap, you cannot name a winner.
- **If the LSTM is close to the transformer, or ahead, say so.** This is possible. The stories are short, the window is 256 tokens and the budget is small.
- **Look at the seconds too.** Equal tokens and equal time are both fair budgets, and can give different winners. Write down which one you used.
- **Be fair with the learning rate.** Try 0.0003, 0.001 and 0.003 for each model with one seed (`--lr`), keep the best for each, then run the other seeds.

## 11. Where it breaks

**The state is lost, or kept, at the wrong time.** Carry the state across two pieces of the same text. Do not carry it into an unrelated one. Both mistakes run without an error.

**A whole book is too long.** Unrolling 100,000 steps needs the memory of all of them. In practice you cut the text in pieces, carry the state forward, and stop the gradient at each cut with `detach()`. This is **truncated** backpropagation through time. Nothing beyond one piece can be *learned* directly.

**The state is full.** Even with perfect gates, 489 numbers cannot hold a phone book. Lesson 6.36 is about that limit.

**When is an LSTM still a good choice?** When input arrives one step at a time, forever, on a small device. Constant memory and constant work per step are what you want there.

## Exercises

**1. By hand.** Repeat section 2 with $w = 1$ and inputs 1, 0, 0. Find $h_3$ and the gradient of $h_3$ with respect to $x_1$. Is a weight of 1 enough to stop the vanishing? (Answer: $h_1 = 0.7616$, $h_2 = 0.6420$, $h_3 = 0.5663$. The factors are $0.6793$, $0.5878$ and $0.4200$, which multiply to $0.1677$. It is slower, but still shrinking, because of the slope of $\tanh$.)

**2. By hand.** In section 7, change the decoder state to $s = [0, 1]$. Which source word gets the largest weight? (Answer: the sums are [1, 1], [0, 2] and [1, 2]. The scores are 0.7616, -0.9640 and 0.5592. Word 1 is still first, with a weight of 0.501, and word 3 follows with 0.409.)

**3. A fair fight.** In the recall task, choose hidden sizes so that the plain RNN and the LSTM have the same number of weights. Does the order change?

## Check yourself

<details>
<summary>Why does a gradient vanish in a plain RNN?</summary>

Going back one step multiplies it by W and by the slope of tanh, which is at most 1. Over many steps this is a product of many factors. If they are below 1, it goes to zero.
</details>

<details>
<summary>A colleague says transformers won because they need less computation. Correct them.</summary>

For long sequences they need more: n squared times d, against n times d squared. They won because the work can be done in parallel during training, and because no two tokens are far apart.
</details>

## Summary

- The gradient through time is a product, one factor per step. It vanishes or explodes unless the factors stay very near 1.
- Clipping fixes the explosion. The LSTM fights the vanishing by keeping a cell and editing it, so that the factor is a gate. Start that gate open.
- One vector between encoder and decoder is a bottleneck. Attention keeps all states and chooses among them.
- Transformers dropped recurrence because of the queue, not the amount of work. The price is a cache that grows.

**Next: [6.36 Linear Attention, State Space Models and Hybrids](36-hybrids.md).** We take the squashing out of the recurrence, and get a model that trains in parallel and still remembers in constant space. Then we find out what it cannot remember.

## Further reading

- Pascanu, Mikolov and Bengio, [*On the difficulty of training Recurrent Neural Networks*](https://arxiv.org/abs/1211.5063) (2012). Vanishing, exploding and clipping, with proofs.
- Greff and others, [*LSTM: A Search Space Odyssey*](https://arxiv.org/abs/1503.04069) (2015). Removes each part of the LSTM in turn.
- Bahdanau, Cho and Bengio, [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) (2014).
- Vaswani and others, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017). Its Table 1 has the first three rows of our section 8.
