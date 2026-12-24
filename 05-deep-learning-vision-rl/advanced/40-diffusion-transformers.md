# 5.40 Inside an Image Generator: Diffusion Transformers

The shop wants a poster: a red boot on the left, a blue shoe on the right, and the words "NEW TODAY" above.

The U-Net of lesson [5.39](39-latent-diffusion.md) gets a class number, and one number cannot say "red on the left and blue on the right". In the version for text, each cell of the picture may ask the words a question, but the words never learn what is being drawn. Such a model can easily give the boot the colour of the shoe.

Many newer picture generators have thrown the U-Net away. What stands in its place, and how do the words get in?

By the end you will be able to:

- explain how a transformer replaces the U-Net, and follow a latent through it with all shapes
- work out by hand what the time does to one value inside a block, and why the gates start at 0
- compare three ways for text to reach the picture, and count what each costs
- read the design of a generator from its configuration file

**You need:** lessons [5.38](38-diffusion.md) and [5.39](39-latent-diffusion.md), and the ViT block from [5.26](../intermediate/26-vision-transformers.md). **Time:** about 2.5 hours with the lab.

The code is [`code/generator_blocks_lab.py`](../code/generator_blocks_lab.py). It needs `torch`, `numpy` and `torchvision`.

> Run it yourself: `python code/generator_blocks_lab.py check` repeats the sums of this lesson. Each line should start with "ok".

Facts about models were read on 25 December 2026 in the papers and files that are linked.

## 1. What the U-Net brings, and what it costs

The denoiser gets a noisy latent and a time, and returns a guess of the noise.

The U-Net was a natural first choice. Its convolutions assume that neighbours belong together. It shrinks the grid to see the whole layout and grows it again to place details. Its skips carry fine detail past the narrow middle. It has this knowledge before it sees any data, so it can learn from fewer pictures (lesson 5.26, section 7).

The price is a machine of many different parts. And **each new kind of input needs a new door**. A class is added to the time vector. Text comes in through cross-attention, at some of the sizes. An edge map needs yet another way in.

A transformer has only one kind of input: a row of tokens. Whatever you can turn into tokens can join the row. And it has one kind of block, repeated.

Can we throw away the built-in knowledge about pictures, and pay with data and computing?

## 2. A ViT that removes noise

The answer of [Peebles and Xie](https://arxiv.org/abs/2212.09748) (December 2022) was yes. Their **diffusion transformer**, or **DiT**, is the ViT of lesson 5.26 with a noisy latent as its input and the noise as its output. A flow model (lesson 5.39, section 6) uses the same network and lets it answer with the speed.

At the end there is no mean over the tokens and no class. Each token must say what the noise was in *its* patch.

**By hand.** Take the largest model of the paper, DiT-XL, with patches of 2 x 2, and a picture of 256 x 256 pixels.

1. The autoencoder shrinks each side by 8. The latent is 32 x 32, with 4 numbers in each cell.
2. Cut it into patches of 2 x 2. That gives $16 \times 16 = 256$ patches. Each holds $2 \times 2 \times 4 = 16$ numbers.
3. One matrix, the same for all patches, turns the 16 numbers into 1,152. Add a position. Now we have 256 tokens of 1,152 numbers.
4. The row goes through 28 blocks. The shape does not change.
5. A last linear layer turns each token of 1,152 back into 16 numbers.
6. Put the 256 small patches back in place. The result is 32 x 32 x 4 again: a guess for the noise in every cell.

DiT also guesses how much noise to add back at each step, the variance, so its real output has twice as many numbers per token, 32.

![A noisy latent is cut into 256 tokens, passes 28 blocks and becomes a noise guess, while time and class reach every block as one vector](../images/dit.svg)

Leave out the lower row, and it is the vision transformer of lesson 5.26.

Step 6 is easy to get wrong. The numbers must go back in the order in which they were cut out:

```python
def put_back(tokens, side, patch):
    b, _, size = tokens.shape
    c = size // patch ** 2
    x = tokens.reshape(b, side, side, c, patch, patch)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, side * patch, side * patch)
```

Here `side` is the number of patches along one side, 16 in our example. If you leave out the `permute`, all shapes still fit and no error appears. So test it: cut a random latent, put it back, and compare.

### The size of the patch

Take patches of 4 x 4 in place of 2 x 2. The latent now gives $8 \times 8 = 64$ tokens in place of 256. That is 4 times fewer tokens and 16 times fewer pairs in attention.

What do you lose? Each token must now describe 64 numbers. In the paper's table for equal training (400,000 updates, no guidance), DiT-XL has a Fréchet distance of 43.01 with patches of 4 and 19.47 with patches of 2. Lower is better. Both have 675 million weights, because only the first and the last layer see the patch.

That is the main finding of the paper: **more computing gave steadily better scores**, whether it came from a larger model or from smaller patches. So the number of weights alone says little about a generator. Ask for the number of tokens too.

## 3. How does a block know the time?

At the noisy end, the network should work on the layout, at the clean end on texture. The weights are the same at every step, so the time must change what the blocks do.

The paper tried four ways to bring in the time $t$ and the class:

1. **Extra tokens.** Put one token for the time and one for the class into the row.
2. **Cross-attention.** An extra attention layer in each block, in which the picture tokens ask the time and the class. This adds about 15% computing.
3. **Shift and stretch.** After each norm, multiply by one number and add another. Both come from the time and the class.
4. **Shift, stretch and a gate that starts at 0.** The paper calls it **adaLN-Zero**: an adaptive LayerNorm with a zero start.

The fourth gave the best scores at every stage of training. In the same table as above, the largest model has a distance of 19.47 with it, and 35.24 with extra tokens.

First add the vectors of time and class. The sum is one vector $c$. Each block has a linear layer of its own that turns $c$ into six rows of numbers: a shift, a stretch and a gate for the attention half, and the same three for the MLP half. This is `DiTBlock` in `code/few_step_lab.py`, the file of the next lesson:

```python
y = self.norm1(x) * (1 + stretch1) + move1
x = x + gate1 * self.attn(y, y, y, need_weights=False)[0]
```

The norm has no learned stretch and shift of its own any more (`elementwise_affine=False`), because they now come from the time.

![The transformer block with a new linear layer that turns time and class into a stretch, a shift and a gate for each half](../images/adaln-zero-block.svg)

At the start both gates are shut, and the thick line carries the tokens through unchanged.

Follow the arrows from the bottom. The tokens are normed, then stretched and shifted, so the same attention receives other numbers at another time. The tokens look at each other. The gate decides how much of the result joins the thick line. Then the same happens with the MLP.

### One value by hand

Take one number of one token. On the thick line it is 2. After the norm it is 0.5. The linear layer gives a shift of 0.1 and a stretch of 0.2:

$$
0.5 \times (1 + 0.2) + 0.1 = 0.7
$$

This goes into attention. Say that 2.1 comes out at this place.

- With gate 0, the new value is $2 + 0 \times 2.1 = 2$. The block has done nothing.
- With gate 0.5, it is $2 + 0.5 \times 2.1 = 3.05$.

At another time, the same weights get another shift, stretch and gate. A block can work at the noisy end and rest at the clean end.

**Why start at 0?** The linear layer starts with all weights at 0, so all gates are 0 and each block passes its input on. You know this safe start from the residual networks of lesson [5.19](../intermediate/19-residual-networks.md).

Can a closed gate ever open? Yes. The slope for the gate is the output of attention times the error, and the output of attention is not 0. The gate moves first. The attention weights get a slope as soon as the gate is no longer 0.

### What it costs

In DiT-XL, the linear layer goes from 1,152 numbers to $6 \times 1{,}152 = 6{,}912$:

$$
1{,}152 \times 6{,}912 + 6{,}912 = 7{,}969{,}536 \text{ weights}
$$

All 28 blocks together have $28 \times 7{,}969{,}536 = 223{,}147{,}008$, or 223 million.

The paper lists 675 million weights for this design and 449 million for the one with extra tokens. The difference is 226 million, almost exactly our sum. **A third of the model only tells it the time and the class.** The computing hardly grows, because this layer runs once per picture and not once per token. But the weights must be stored and loaded.

## 4. How does it read the prompt?

DiT knows classes, not sentences. Its vector $c$ is the same for all tokens. It can say "make it a boot", but it is a poor place for "red on the left". A prompt needs a vector for each word, and the picture needs a way to look at them.

### Cross-attention: the picture asks

This is the way of Stable Diffusion 1.5 in lesson 5.39. The questions come from the picture tokens, the keys and values from the text. It is cheap, and the text encoder has already connected the words with each other.

But it is a one-way street. The word vectors stay the same in every block and at every step. The word "red" cannot find out which shape is turning into the boot.

### Joint attention: all look at all

[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) (March 2024) puts the text tokens and the picture tokens into one row. Every token looks at every token. The picture reads the words, and **the words read the picture**. So the vector for "red" can depend on what is forming on the left.

But word vectors and vectors from a noisy latent are very different things. Should the same matrices handle both? The authors decided against it. Each kind has its own norm, its own matrices for question, key and value, its own MLP, and its own shift, stretch and gate. Only the attention is shared. They call this block **MM-DiT**, for multimodal DiT. People also speak of **two streams**.

In code, each kind makes its own q, k and v. Then we join, run one attention, and split:

```python
q, k, v = torch.cat(asked, dim=1).permute(2, 0, 3, 1, 4)
mixed = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
parts = mixed.split([x.shape[1], text.shape[1]], dim=1)
```

`asked` holds the two rows of questions, keys and values, picture first. The full version is `JointBlock` in the script.

**By hand.** A picture of 1024 x 1024 pixels gives a latent of 128 x 128, and patches of 2 x 2 give $64 \times 64 = 4{,}096$ tokens. The model in the paper reads 77 tokens from its CLIP encoders and 77 from a second encoder, T5, so 154. The pairs in each block:

$$
(4{,}096 + 154)^2 = 4{,}250^2 = 18{,}062{,}500
$$

The picture alone has $4{,}096^2 = 16{,}777{,}216$. The text adds only 7.7%. So the price of joint attention is not the longer row. **The price is the second set of weights**, which works for only 154 of the 4,250 tokens.

![Three ways for text to reach the picture: cross-attention in one direction, one attention with two sets of weights, and one shared block](../images/joint-block.svg)

Count the green boxes: own weights for each kind of token, or the same for both.

On the left, the text leaves as it came. In the middle, two columns meet in one wide attention and part again. The right panel comes next.

Stable Diffusion 3 also makes one summary vector of the prompt and adds it to the time vector, where DiT has the class.

## 5. Two sets of weights, or one?

If the picture tokens and the text tokens looked alike from the start, one set of weights would do. Then the block is the plain DiT block again, only with a longer row. This is a **single stream**.

[Z-Image](https://arxiv.org/abs/2511.22699) (November 2025) is built like this:

- The text encoder is a whole language model, Qwen3-4B. We take its vectors, not its answers.
- Each kind of token first passes two blocks of its own. They bring the two kinds closer together.
- Then the joined row passes 30 shared blocks, with a width of 3,840.
- The model has 6.15 billion weights.

Every weight in the shared blocks works for all tokens. The risk: one set of matrices must serve two jobs.

**It also saves on the time layer.** By hand: Z-Image uses a stretch and a gate for each half, so 4 rows of numbers and no shift. A full linear layer of width 3,840 would need

$$
3{,}840 \times 15{,}360 + 15{,}360 = 58{,}997{,}760
$$

weights in each block, or 1.77 billion in 30 blocks. So the paper cuts the layer in two: one narrow part that all blocks share, and a small part for each block. In the [code of `diffusers`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_z_image.py) the narrow vector has 256 numbers, so the part for each block has $256 \times 15{,}360 + 15{,}360 = 3{,}947{,}520$ weights. That is about 15 times fewer.

### See the design in the configuration

Open `transformer/config.json` on the model page and look for the block counts:

| Model | What the file says | What it means |
|---|---|---|
| [DiT-XL/2](https://huggingface.co/facebook/DiT-XL-2-256/blob/main/transformer/config.json) | `num_layers: 28`, `norm_type: "ada_norm_zero"`, no cross-attention size | one kind of token, class and time through the gates |
| [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/main/transformer/config.json) | `n_layers: 30`, `n_refiner_layers: 2` | one list of shared blocks, with two small blocks before it for each kind |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/transformer/config.json) | `num_layers: 5`, `num_single_layers: 20` | two lists: first 5 blocks with two streams, then 20 with one |

Two lists mean a mixture. One list only says that all its blocks have the same design, not which design. The [code for Stable Diffusion 3](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_sd3.py) also has a single count, `num_layers`, and yet each block has two streams. So with one list, take the `_class_name` from the top of the file, find that class in `diffusers`, and look at the block it uses.

Which is better? You cannot tell from two finished models: they differ in data, size and text encoder at the same time. Ask for a comparison in which only the block changes.

## 6. What did not change

A diffusion transformer is a new part in an old machine:

- The **autoencoder** still makes the latent, and its errors are still the ceiling.
- **Guidance** still runs the network with and without the prompt and moves along the difference.
- The **sampler** still walks from noise to picture in steps.
- The **loss** is still a squared error on the noise or on the speed.

Adding inputs became easier. To edit a photo, put its tokens into the row as well. Lesson [5.41](41-image-and-video-generation.md), section 4, counts what that costs.

## 7. Lab: does a two-way street help?

**The task** is our poster in small. The "latent" has 8 x 8 cells with 3 numbers each. It holds one coloured square in the left half and another in the right half, always in two different colours out of four. The prompt has four tokens, such as "red left blue right" or "blue right red left". Half of the prompts name the right side first, so the model cannot learn that the first colour belongs on the left. It must connect each colour with its place.

**What is compared.** Two small diffusion transformers with three blocks each. One uses cross-attention followed by the `DiTBlock` of section 3 (the left panel in section 4 has the two attentions in the other order). The other uses the `JointBlock`. Both are trained as flow models on the same examples in the same order.

**Keeping it honest.**

- A joint block of the same width has more weights. So the widths differ, 64 against 50, and the two models have about the same number of weights.
- Both draw 1,000 pictures from the same starting noise and for the same prompts. There are only 24 different prompts: 12 pairs of colours, each said in two orders. Training shows all of them. So the test asks whether a model obeys a prompt that it knows, from new noise. It does not ask whether it understands a new prompt.
- There are three training seeds. Compare seed by seed.
- Each model is scored three times, after a third, two thirds and all of its updates. So you see which one learns the places first, not only who arrives.
- The vectors for the word order start as large as the word vectors. If they start much smaller, the model hardly sees the order, and both designs can stay at half right, half swapped.
- The reader that names the colours in a drawing is tested first on real examples, where it must be right every time.

**The two scores.** *Both right* is the share of pictures with both colours in the right place. *Swapped* is the share with both colours exchanged. A drawing with two random colours gets $\frac14 \times \frac14 = 6\%$ in each.

> Run it yourself: `python code/generator_blocks_lab.py lab --quick` to see that it works, then `python code/generator_blocks_lab.py lab`. The full lab takes some minutes on a CPU.

| You see | It means |
|---|---|
| Both scores near 6% | the prompt has no effect yet. Train longer before you compare |
| *Both right* and *swapped* about equal, and together far above 12% | the model knows which colours, but not where. It did not connect the words |
| One seed stays there and the others do not | the same design can miss the connection by a bad start. With a single seed you would have drawn the wrong conclusion |
| Joint clearly ahead for all three seeds | on this task, the two-way street helps at equal weights |
| Both near 100% at the end | the end cannot tell them apart. Compare the first two scores, or use fewer updates for both |
| Cross-attention ahead | possible, and a fair result. Its width is larger, and four words may not need to see the picture |
| The order changes from seed to seed | no difference that three seeds can show |

**What this toy cannot prove.** Its words come from a plain table. In a real model, a text encoder has already connected "red" with "left", which helps cross-attention. In the last joint block, the new text vectors are never used, so the joint model carries some idle weights. It proves nothing about large models.

## 8. Where it breaks

**A new size.** The network accepts any number of tokens, but it must know where each one belongs. DiT adds fixed sine and cosine positions, made for its grid. At another size you need positions for places that it has not seen in training, as in lesson 5.26, section 10. Newer models such as Z-Image turn the questions and keys by an angle that depends on the place (RoPE, lesson 6.7). That gives every place a position, but no promise of good pictures at sizes that were never trained.

**A larger picture.** Twice the side gives 4 times the tokens and 16 times the pairs. From 1024 to 2048 pixels, attention goes from about 16.8 million to about 268 million pairs in each block.

**A forgotten zero start.** No error appears. Check the first loss. In our toy, the network starts with an output of 0, so the first loss is the mean square of the target, noise minus data. The noise gives 1. In the data, 18 of 64 cells hold values of 1 or $-1$, which gives $18/64 = 0.28$. So the first loss must be close to 1.28. If it is clearly higher, some layer adds random numbers before it has learned anything.

**A prompt that is too long.** The text encoder reads a fixed number of tokens, and the rest is cut off. In `diffusers`, the pipeline for Stable Diffusion 3 writes a warning to the log. The one for Z-Image cuts at 512 tokens by default and says nothing. So count the tokens of long prompts yourself, and put the important part first.

## Exercises

**1. By hand.** A picture has 512 x 512 pixels. The autoencoder shrinks each side by 8, and the patch is 2. How many tokens? (Answer: the latent is 64 x 64, so $32 \times 32 = 1{,}024$.)

**2. By hand.** How many weights has the steering layer of one block at width 768, with shift, stretch and gate for both halves? (Answer: $768 \times 4{,}608 + 4{,}608 = 3{,}543{,}552$.)

**3. By hand.** How many pairs does joint attention compare for the 1,024 tokens of exercise 1 and 154 text tokens? What share does the text add? (Answer: $1{,}178^2 = 1{,}387{,}684$ against $1{,}048{,}576$ without text, so 32% more. For small pictures the text is not free.)

**4. Think.** All gates of a block are 0. Do its attention weights learn in the first step? (Answer: no. Their slope is multiplied by the gate, so it is 0. The gate itself has a slope and moves. After that, the attention weights learn too.)

**5. Think.** When would you still take a U-Net? (Answer: with little data, small pictures or a small device. Its built-in knowledge then replaces data and computing.)

**6. Harder.** Add a third model to the lab: a single stream. Join the two rows, send them through `DiTBlock`, and split them again. Which width gives the same number of weights? (Answer: a joint block of width $d$ has about $36d^2$ weights, a `DiTBlock` about $18d^2$. So the width grows by $\sqrt2$, from 50 to about 70.)

## Check yourself

<details>
<summary>Why does a DiT block with new weights change nothing?</summary>

The layer that makes the gates starts at zero. Both gates are 0, so nothing is added to the thick line.
</details>

<details>
<summary>Two models have the same number of weights. One needs far more time per step. How can that be?</summary>

It has more tokens, from smaller patches or a larger picture. The weights are used once per token, and attention grows with the square of the tokens.
</details>

## Summary

- A diffusion transformer is a ViT on latent patches. Each token ends as a guess for its own patch.
- Time and class become a shift, a stretch and a gate in each half of each block. The gates start at 0, so the network starts by changing nothing.
- This steering cost a third of the weights in DiT-XL. Later models share a part of it.
- Text can be asked (cross-attention), can join the row with its own weights (two streams), or can share all weights (one stream). The configuration shows the block counts and the name of the class, and the code of that class shows which.

**Next: [5.41 Image and Video Generation Today](41-image-and-video-generation.md).** The method works, and it is slow. We see how current models need only a few steps, follow instructions, and make video.

## Further reading

- Peebles and Xie, [*Scalable Diffusion Models with Transformers*](https://arxiv.org/abs/2212.09748) (2022). The long table in the appendix has all sizes.
- Esser and others, [*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*](https://arxiv.org/abs/2403.03206) (2024). Figure 2 is the full plan of the two-stream model.
- Z-Image Team, [*Z-Image*](https://arxiv.org/abs/2511.22699) (2025). Section 4.1 describes a complete single-stream model.
