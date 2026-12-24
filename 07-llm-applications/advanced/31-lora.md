# 7.31 LoRA from Scratch

A full fine-tune changes every weight of a model. For most models people want to tune, that does not fit on one normal GPU. LoRA trains a small correction next to the weights and leaves the weights alone.

By the end you will be able to:

- count what a full fine-tune needs, and what LoRA needs
- explain rank with a matrix you can write on paper
- derive the gradients of a LoRA layer, and say why one half must start at zero and the other must not
- build the layer in PyTorch, check it and merge it
- test whether the "low rank" idea is true for your own model

**You need:** lesson 7.30 for the task and its data, matrix multiplication, and the chain rule. SVD returns from [lesson 7.7](../beginner/07-embeddings.md). **Time:** about 2 hours, plus the training runs.

The code is [`code/lora_lab.py`](../code/lora_lab.py). It has not been run yet, so this lesson has sums you can check by hand and no measured results. Section 7 marks their place.

```bash
uv pip install torch transformers datasets numpy peft
python code/lora_lab.py check    # the layer against hand sums and peft
python code/lora_lab.py          # everything, with 16 training runs
```

## 1. A model that does not fit

In lesson 7.30 we trained all 135 million weights of a tiny model. Now try the same with [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). It has 7,615,616,512 weights (checked 23 December 2026).

Training with the Adam optimizer keeps four numbers for every weight: the weight, its gradient, and Adam's running averages of the gradient and of the squared gradient. In ordinary 32-bit numbers, each takes 4 bytes. So every weight costs 16 bytes:

$$
7{,}615{,}616{,}512 \times 16 = 121.8 \text{ GB}
$$

(1 GB is $10^9$ bytes here.) That is before the model has read one token. A large consumer GPU has 24 GB.

Three quarters of that exists only because the weights are *changing*. A weight that never changes needs no gradient and no averages.

The simple fix is to freeze most of the model and train only the last layers. But that decides in advance that the early layers have nothing to learn. We would like to adjust *every* layer, and still train very few numbers.

## 2. Rank: a big table made from a few numbers

Call one weight matrix $W$, and the change that fine-tuning makes to it $\Delta W$ ("delta W"). After training, the layer uses $W + \Delta W$. The change is as big as $W$. Does it need that many *separate* numbers?

Here is a change with 3 rows and 4 columns:

$$
\Delta W = \begin{pmatrix} 2 & 4 & 0 & 2 \\ 1 & 2 & 0 & 1 \\ 3 & 6 & 0 & 3 \end{pmatrix}
$$

It has 12 numbers. But each row is a multiple of $(1, 2, 0, 1)$: two times, one time, three times. So the whole table is a column times a row:

$$
\Delta W = \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix} \begin{pmatrix} 1 & 2 & 0 & 1 \end{pmatrix}
$$

Now it takes 3 + 4 = 7 numbers, and nothing was lost.

A matrix that is one column times one row has **rank 1**. The **rank** is the smallest number of column-times-row pieces that rebuild the matrix.

In general, a matrix with $d$ rows and $k$ columns and rank $r$ can be written as $BA$:

- $B$ has $d$ rows and $r$ columns
- $A$ has $r$ rows and $k$ columns

That takes $r(d + k)$ numbers instead of $dk$. For one 576 x 576 matrix of our small model and $r = 4$, that is $4 \times 1{,}152 = 4{,}608$ numbers instead of 331,776, or 72 times fewer.

It is not always a saving. For our 3 x 4 table, rank 2 needs 14 numbers, more than the 12 we started with.

### Almost low rank is enough

Real changes are rarely exactly low rank. So we ask how much we lose by keeping only the best $r$ pieces. SVD answers that. It splits any matrix into column-times-row pieces, sorted from largest to smallest. The size of each piece is its **singular value**.

If you add up the squares of all entries of a matrix, you get the sum of its squared singular values. So the share we keep with the first $r$ pieces is

$$
\frac{\sigma_1^2 + \dots + \sigma_r^2}{\sigma_1^2 + \dots + \sigma_n^2}
$$

where $\sigma_1$ is the largest singular value and $n$ is how many there are. No other rank $r$ matrix keeps more.

Take singular values 6, 3, 2 and 1. Their squares are 36, 9, 4 and 1, which add up to 50.

| Pieces kept | Share kept |
|---|---|
| 1 | 36 / 50 = 72% |
| 2 | 45 / 50 = 90% |
| 3 | 49 / 50 = 98% |

Section 7 uses this test on a real fine-tune.

## 3. Why should the change be low rank?

There is a reason to hope, but no proof. Take one linear layer, $h = Wx$. Here $x$ is the input for one token, and $g$ is the gradient of the loss with respect to the output $h$. By the chain rule, the gradient for the whole matrix is

$$
\frac{\partial \mathcal{L}}{\partial W} = g\,x^\top
$$

That is a column times a row. **Each token contributes a rank 1 change.** The sum over all the tokens can have a high rank, but only if the tokens pull in many different directions.

Fine-tuning on one narrow task may not do that. All our rows ask for the same thing: read a table definition, write SQL. If inputs and gradients look alike from row to row, a few pieces dominate the sum.

There are two reasons for doubt. Adam rescales every number separately, which breaks the clean column-times-row shape. And a broad dataset has many directions.

Published results point both ways:

- [Aghajanyan and others](https://arxiv.org/abs/2012.13255) tuned a RoBERTa model on one small task by training only 200 numbers, spread out over the whole model by a fixed random map. It reached 90% of the performance of full tuning.
- [Biderman and others](https://arxiv.org/abs/2405.09673) compared the methods on programming and mathematics. Full tuning learned changes with a rank 10 to 100 times higher than usual LoRA settings, and LoRA scored substantially lower. It also forgot less of what the model knew before.

(Both checked 23 December 2026.) So "the update is low rank" is a bet that depends on the task. Test it.

## 4. The LoRA layer

![A frozen matrix W plus a thin matrix B times a flat matrix A](../images/lora-layer.svg)

LoRA stands for low-rank adaptation. Instead of training $\Delta W$ and hoping it is low rank, we *force* it, by training $B$ and $A$ directly:

$$
h = Wx + \frac{\alpha}{r}\,B(Ax)
$$

- $W$ is the original matrix. It is frozen.
- $A$ squeezes the input down to $r$ numbers. $B$ spreads them out again.
- $r$ is the rank we choose.
- $\alpha$ (alpha) is a fixed number that sets the strength. More on it below.

The brackets matter. If you build $BA$ first, you have made a full-size matrix again.

### The gradients

Write $s = \alpha / r$, and let $G = g\,x^\top$ be the gradient that a full fine-tune would have used for this layer. The layer acts like one matrix $W + sBA$, so the chain rule gives

$$
\frac{\partial \mathcal{L}}{\partial B} = s\,G A^\top
\qquad
\frac{\partial \mathcal{L}}{\partial A} = s\,B^\top G
$$

The shapes fit: the first is $d \times r$, like $B$, and the second is $r \times k$, like $A$.

The gradient of $B$ contains $A$, and the gradient of $A$ contains $B$. That decides how to start:

| Start | At step one | Good? |
|---|---|---|
| Both random | The model is changed by random noise before it learns anything | No |
| Both zero | Both gradients are zero, at every step, forever | No, it never learns |
| **$B$ zero, $A$ random** | $BA = 0$, so the model is unchanged, and $B$ has a gradient | **Yes** |

$A$ zero and $B$ random would also start cleanly. The usual choice is $B = 0$, in the [LoRA paper](https://arxiv.org/abs/2106.09685) and in the `peft` library.

This gives you a free test: a new LoRA model must give the same answers as the original.

### One step by hand

Take a 2 x 2 layer with $r = 1$ and $\alpha = 2$, so $s = 2$.

$$
W = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix},\quad
A = \begin{pmatrix} 1 & 2 \end{pmatrix},\quad
B = \begin{pmatrix} 0 \\ 0 \end{pmatrix},\quad
x = \begin{pmatrix} 1 \\ 1 \end{pmatrix}
$$

We want the output $y = (2, 0)$, and the loss is half the squared distance.

**Forward.** $B$ is zero, so $h = Wx = (1, 1)$. The loss is $\frac{1}{2}(1 + 1) = 1$.

**Gradient at the output.** $g = h - y = (-1, 1)$, so

$$
G = g\,x^\top = \begin{pmatrix} -1 & -1 \\ 1 & 1 \end{pmatrix}
$$

**Gradient of B.** $G A^\top$ is $(-1 \cdot 1 - 1 \cdot 2,\; 1 \cdot 1 + 1 \cdot 2) = (-3, 3)$. Times $s$: $(-6, 6)$.

**Gradient of A.** It contains $B$, which is zero, so it is $(0, 0)$. In the first step only $B$ moves.

**Update** with learning rate 0.02: $B = (0.12, -0.12)$. The change to the matrix is now

$$
sBA = 2 \begin{pmatrix} 0.12 \\ -0.12 \end{pmatrix} \begin{pmatrix} 1 & 2 \end{pmatrix}
= \begin{pmatrix} 0.24 & 0.48 \\ -0.24 & -0.48 \end{pmatrix}
$$

**Forward again.** The correction adds $(0.72, -0.72)$, so $h = (1.72, 0.28)$. The loss is $\frac{1}{2}(0.0784 + 0.0784) = 0.0784$, down from 1.

**Second step.** Now $g = (-0.28, 0.28)$, and $B$ is no longer zero. The gradient of $A$ is $s\,B^\top G$, and both of its entries are $2 \times (0.12 \times -0.28 - 0.12 \times 0.28) = -0.1344$. From here on both halves learn.

### What alpha does

$BA$ is a sum of $r$ pieces, and more pieces tend to make a bigger sum. Dividing by $r$ turns it into something like an average, so the strength does not jump when you change the rank.

$\alpha$ is then one more dial on that strength, and it overlaps with the learning rate. The LoRA paper says that with Adam, tuning $\alpha$ is roughly the same as tuning the learning rate, so they set it once and left it.

Dividing by $r$ is right if all the pieces push the same way. If they push in unrelated directions, their sum grows only like $\sqrt{r}$, and dividing by $r$ makes high ranks too weak. A variant called [rsLoRA](https://arxiv.org/abs/2312.03732) divides by $\sqrt{r}$ for that reason.

In practice, fix $\alpha$ and tune the learning rate. **Never compare two ranks at one learning rate only.** You may be comparing step sizes.

## 5. What it saves

Our small model, `SmolLM2-135M-Instruct`, has 30 blocks. Each block has seven linear layers. A layer costs its inputs plus its outputs for each unit of rank:

| Layer | Inputs | Outputs | Numbers per rank |
|---|---|---|---|
| `q_proj` | 576 | 576 | 1,152 |
| `k_proj`, `v_proj` | 576 | 192 | 768 each |
| `o_proj` | 576 | 576 | 1,152 |
| `gate_proj`, `up_proj` | 576 | 1,536 | 2,112 each |
| `down_proj` | 1,536 | 576 | 2,112 |
| **One block** | | | **10,176** |

The `q`, `k`, `v` and `o` layers belong to attention. Thirty blocks make $30 \times 10{,}176 = 305{,}280$ numbers per rank. The whole model has 134,515,008.

| Rank | Trainable numbers | Share of the model |
|---|---|---|
| 1 | 305,280 | 0.23% |
| 4 | 1,221,120 | 0.91% |
| 16 | 4,884,480 | 3.63% |
| 64 | 19,537,920 | 14.5% |

The same sum for the 7B model gives 2,523,136 per rank. At rank 16 that is 40,370,176 numbers, or 0.53%.

Back to memory. The trainable part needs all four numbers, at 16 bytes: $40{,}370{,}176 \times 16 = 0.65$ GB. The frozen weights need one number each. Stored in 16 bits, which is how this model is published, they take $7{,}615{,}616{,}512 \times 2 = 15.2$ GB. Together that is **15.9 GB instead of 121.8**.

This leaves out the values the model must remember during the forward pass. Lesson 7.32 adds them.

**What it does not save is computing time in the same proportion.** Every token still goes through all of $W$, forwards and backwards, because the gradient must reach the layers before it. You skip only the gradient *of* $W$ and its update.

## 6. Build it

```python
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
```

PyTorch stores each token as a *row*, so $B(Ax)$ becomes `x @ A.T @ B.T`, worked out from left to right.

The `kaiming_uniform_` line draws each number of $A$ evenly between $-1/\sqrt{k}$ and $1/\sqrt{k}$, where $k$ is the number of inputs. We use it because `peft` does.

To put it in a model, freeze everything, then replace each linear layer:

```python
def add_lora(model, r, alpha):
    names = linear_layers(model)            # every nn.Linear except the output head
    model.requires_grad_(False)
    for name in names:
        replace(model, name, LoRALinear(model.get_submodule(name), r, alpha))
    return model
```

Take the list of names *before* you replace anything, or you will find the linear layers inside your own LoRA layers.

**Merging.** After training, add $sBA$ to $W$ once and throw $A$ and $B$ away. The result is a normal model with no extra work per token. Lesson 7.37 covers what can go wrong.

### How to know it is right

`python code/lora_lab.py check` tests three things:

1. **The hand example.** Automatic gradients must give $(-6, 6)$ and $(0, 0)$, then a loss of 0.0784, then $-0.1344$ twice.
2. **The merge.** A network must give the same output before and after merging.
3. **The library.** We copy the same starting $A$ into our layer and into `peft`, train both on the same data for 20 steps, and stop with an error if any output differs by more than 0.0001.

The third is the strongest, because it tests scale, gradients and updates together.

## 7. The experiment

There are two questions. How much rank does this task need? And is the change of a full fine-tune really low rank?

**Data.** The text-to-SQL task from lesson 7.30, with the same template, mask and 300 test questions. About 200 of the 1,500 training rows become a **validation set**. Rows with the same column names stay on one side of every split.

**Runs.** A full fine-tune, and LoRA with rank 1, 4, 16 and 64 and $\alpha = 16$, for two passes. Each gets three learning rates. The best one is picked on the validation rows, and only then do we look at the test score. Full tuning gets three tries too, because tuning only your favourite method is an easy way to fool yourself.

**Score.** The share of test answers that match the reference query, as in 7.30. We compare each rank with full tuning, with the bootstrap range, and record the time.

**The rank of a full update.** We take $\Delta W$ of the full fine-tune for all 210 matrices, run SVD on each, and count how many pieces keep 50%, 90% and 99% of the squared size. We do the same for a random matrix of the same shape, as a comparison.

Then comes the test that matters most. We cut the full update down to its best $r$ pieces, put it back in the model, and score that model. Squared size is not usefulness. A small piece may carry the thing you care about, such as writing the end token.

> Run it yourself: `python code/lora_lab.py | tee code/results/lora_lab.txt`

### How to read what you get

| You see | It means |
|---|---|
| The range for a small rank against full tuning includes zero | You cannot tell them apart with 300 questions. Take the smaller one, and do not call them equal |
| The score climbs with every rank up to 64 | The task needs more room. Try a higher rank, or full tuning if you can afford it |
| Rank 64 is *worse* than rank 16 | If the best rate is at the edge of the three you tried, the search was too narrow. If not, more room may mean more memorising |
| LoRA beats full tuning | Possible. First check that the full run was tuned fairly |
| No LoRA run comes near full tuning | The low-rank bet failed here, or the learning rates were wrong. See whether the SVD part agrees |

If the full update needs nearly as many pieces as the random matrix does, it is *not* low rank.

It may have a high rank while a small LoRA scores just as well. That is no contradiction. Full tuning is free to change many things that do not matter for the score. LoRA has to find *a* good low-rank change, not copy that one.

**The limits.** Each setting is trained with one seed, so the range covers the choice of questions, not the luck of training. And this is one narrow task on a tiny model.

## 8. The real tool

At work you would use [`peft`](https://huggingface.co/docs/peft), and hand its settings to the trainer from lesson 7.30:

```python
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

lora = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")

trainer = SFTTrainer(
    model="HuggingFaceTB/SmolLM2-135M-Instruct",
    args=SFTConfig(output_dir="out", assistant_only_loss=True, learning_rate=2e-4),
    train_dataset=dataset,
    peft_config=lora,
)
```

`target_modules` says which layers get a correction. `"all-linear"` means every linear layer except the output head. The [QLoRA paper](https://arxiv.org/abs/2305.14314) found that covering all the linear layers was needed to match full tuning, and that the rank mattered much less. A later study, [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/), found the same: LoRA on attention only did worse, even with the same number of trainable values (both checked 23 December 2026). So spread the numbers over all layers before you raise the rank.

Tune the rate.

## 9. Where it breaks

**1. The learning rate of a full fine-tune.** LoRA Without Regret found the best rate for LoRA to be about 10 times the best rate for full tuning. TRL's default is 0.00002 ([source](https://github.com/huggingface/trl/blob/main/trl/trainer/sft_config.py), checked 23 December 2026), whether you use LoRA or not. With the default, a poor result may only mean that training was too slow.

**2. Changing the rank and forgetting alpha.** With $\alpha = 16$, rank 4 has $s = 4$ and rank 64 has $s = 0.25$. Some guides fix $\alpha$, others fix $\alpha / r$. If you change either, tune the learning rate again.

**3. New special tokens.** Suppose you add your own end token to the vocabulary. Its row in the embedding table is untrained, and LoRA on the linear layers leaves that table *frozen*. Use a token the model already has, or tell `peft` to train those rows, with `trainable_token_indices`.

**4. The wrong base.** An adapter file holds only $A$ and $B$. It corrects *one* exact set of weights. Put it on another version of the model with the same shapes, and the shapes fit, so nothing stops you. Save the name and version of the base model with every adapter.

## Exercises

**1. By hand.** Is this matrix rank 1? If so, write it as a column times a row: rows $(2, 6)$, $(1, 3)$, $(4, 12)$. (Answer: yes. The column is $(2, 1, 4)$ and the row is $(1, 3)$.)

**2. Break-even.** For a 576 x 576 matrix, at which rank does LoRA have as many numbers as the matrix itself? (Answer: $576^2 / 1{,}152 = 288$, half the side.)

**3. Count.** You put LoRA only on `q_proj` and `v_proj` of the small model, with rank 16. How many trainable numbers? (Answer: $16 \times (1{,}152 + 768) \times 30 = 921{,}600$.)

**4. By hand.** A change has singular values 4, 2, 2 and 1. What share do you keep with one piece, and how many do you need for at least 90%? (Answer: the squares are 16, 4, 4 and 1, which add up to 25. One piece keeps 64%. Three keep 24 / 25 = 96%, and two keep only 80%.)

**5. Harder: where should the numbers go?** Give attention layers only a higher rank, so that the trainable count matches rank 16 on all layers. Which rank is that? Compare the two on the validation rows. (Answer to the count: attention has 3,840 numbers per rank in each block and all layers have 10,176, so $16 \times 10{,}176 / 3{,}840 = 42.4$. Use 42.)

## Check yourself

<details>
<summary>You add LoRA to a model, and before any training its answers are already different. What is wrong?</summary>

$B$ does not start at zero, or something other than LoRA changed, such as the number format or dropout. With $B = 0$ the correction is exactly zero.
</details>

<details>
<summary>The full update needs 200 pieces to keep 90% of its size. Does that prove rank 16 will fail?</summary>

No. Full tuning can change many things that do not affect the score. LoRA looks for any good low-rank change. Test it.
</details>

## Summary

- A full fine-tune with Adam in 32 bits keeps 16 bytes per weight. For a 7B model that is 121.8 GB before activations.
- A rank $r$ change needs $r(d + k)$ numbers instead of $dk$.
- LoRA trains $B$ and $A$ and freezes $W$. $B$ starts at zero so the model starts unchanged. $A$ must not, or nothing ever learns.
- With LoRA at rank 16, the same sum gives 15.9 GB.
- Low rank is a bet, not a law. Published results point both ways. Tune the learning rate for each rank, then compare with a range.

**Next: [7.32 QLoRA and Memory: What Fits on Your GPU](32-qlora-and-memory.md).** The 0.65 GB we train is now the small part. We will squeeze the frozen 15.2 GB to about 4 bits per weight, and work out the full memory bill.

## Further reading

- Hu and others, [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021). Sections 4 and 7 are the ones to read.
- Schulman and others, [*LoRA Without Regret*](https://thinkingmachines.ai/blog/lora/) (2025). A comparison with full tuning, with a learning rate search for every setting.
- [The `peft` LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora), for the other ways to start $A$ and $B$.
