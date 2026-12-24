# 5.38 Latent Diffusion and Guidance

The generator of lesson 5.37 has two problems. It works on every pixel at every step, which gets very expensive for large pictures. And you cannot ask it for anything: it draws a shirt or a boot as it likes. This lesson fixes the first with an autoencoder and the second with **guidance**.

By the end you will be able to:

- say what each network in an image generator does, and when it runs
- derive the loss of a variational autoencoder, and work out its KL part by hand
- explain why latents must be scaled before diffusion
- derive guidance, and predict what a larger scale does to match and variety
- test fairly whether working on latents helps

**You need:** [lesson 5.37](37-diffusion.md), and KL divergence from lesson 2.22 (Entropy, cross-entropy and KL). **Time:** about 3 hours, plus the training.

The code is [`code/latent_diffusion_lab.py`](../code/latent_diffusion_lab.py). It needs `torch`, `torchvision` and `numpy`. `python code/latent_diffusion_lab.py hand` repeats the sums below.

## 1. Too many numbers

A colour picture of 512x512 has $512\times512\times3 = 786{,}432$ numbers. With 50 steps, a U-Net reads and writes all of them 50 times.

Most of those numbers say little. Next to a blue sky pixel there is usually another blue sky pixel. What if we first squeeze the picture into a small grid, run diffusion there, and unpack it once at the end?

Stable Diffusion 1.5 uses a grid of 64x64 with 4 numbers per cell: $64\times64\times4 = 16{,}384$ numbers, **48 times fewer**. The work drops even more. A convolution does its work once per cell, and there are $512^2/64^2 = 64$ times fewer cells. Attention compares all cells with all cells, so there it is $64^2 = 4{,}096$ times fewer pairs.

This is **latent diffusion** ([Rombach and others](https://arxiv.org/abs/2112.10752)). The small grid is the **latent**. The simple idea hides two questions: how do we get a grid that diffusion can work with, and what do we lose?

## 2. An autoencoder, and why it cannot draw

An **autoencoder** is two networks in a row. The **encoder** turns a picture into a small latent. The **decoder** turns the latent back into the picture. You train both together, with squared error between input and output.

Can we draw with it? Pick a random latent, decode it, done? No. Here is a case with a single latent number. The encoder may put all boots near $-5$ and all shirts near $+5$. Reconstruction is perfect, so the loss is happy. Now draw a random latent from a standard normal. It lands near 0, where the decoder has never been trained. It will output something, but nothing has told it what.

The latent space has **gaps**. Nothing in the loss says where the codes should lie, or that the space between them should mean anything.

### The variational autoencoder

A **VAE** ([Kingma and Welling](https://arxiv.org/abs/1312.6114)) changes two things.

**The encoder gives a small cloud, not a point.** For each latent number it outputs a mean $\mu$ and a variance $\sigma^2$. We draw $z = \mu + \sigma\,\epsilon$ with standard normal noise $\epsilon$. The decoder must now work for the whole cloud, so nearby codes must mean similar pictures. Writing the draw in this form also lets gradients through: the slope of $z$ is 1 for $\mu$ and $\epsilon$ for $\sigma$, and the randomness sits in $\epsilon$, which needs no gradient.

**The clouds are pulled towards the standard normal.** Without this, the encoder would set $\sigma$ to almost 0, move the clouds far apart, and we would be back at the gaps.

Both follow from one goal: make the real pictures likely. The probability of a picture averages over all latents $z$, drawn from the standard normal $p(z)$. We cannot compute that average, but we can bound it. Let $q(z)$ be the cloud the encoder gives for $x$. Multiply and divide by $q$:

$$
\ln p(x) = \ln \mathbb{E}_{q}\left[\frac{p(x \mid z)\,p(z)}{q(z)}\right] \;\ge\; \mathbb{E}_{q}\left[\ln\frac{p(x \mid z)\,p(z)}{q(z)}\right] = \underbrace{\mathbb{E}_q\left[\ln p(x\mid z)\right]}_{\text{rebuild } x} - \underbrace{\text{KL}(q \,\|\, p)}_{\text{stay near normal}}
$$

The step in the middle holds because the logarithm bends downwards: the log of an average is at least the average of the logs. So raising the right side pushes up a floor under $\ln p(x)$.

### The KL part by hand

For one latent number, $q$ is normal with mean $\mu$ and variance $\sigma^2$. We need the mean of $\ln q - \ln p$ under $q$. The $\ln 2\pi$ cancels, and what remains is

$$
\left(-\tfrac12\ln\sigma^2 - \tfrac12\right) - \left(-\tfrac12(\mu^2+\sigma^2)\right) = \tfrac12\left(\mu^2 + \sigma^2 - 1 - \ln\sigma^2\right)
$$

because the mean of $(z-\mu)^2/\sigma^2$ is 1 and the mean of $z^2$ is $\mu^2+\sigma^2$.

Take $\mu = 1$ and $\sigma^2 = 0.25$:

$$
\tfrac12\left(1 + 0.25 - 1 + 1.386\right) = 0.818
$$

The 1 from the mean asks the cloud to move to 0. The $\ln$ term asks it not to shrink. With $\mu=0$ and $\sigma^2=1$ the result is 0: then the code says nothing about the picture, and the decoder cannot rebuild it. **The two parts of the loss pull against each other. That is the design.**

### How hard to pull

If the decoder's error is normal with variance $s^2$, then $-\ln p(x\mid z)$ is the summed squared error divided by $2s^2$, plus a constant. Multiply the whole loss by $2s^2$ and you get the usual form:

$$
\mathcal{L} = \sum_{\text{pixels}}(x-\hat x)^2 + \beta\sum_{\text{latents}}\text{KL}, \qquad \beta = 2s^2
$$

So $\beta$ is not a mystery number. It says how large an error you accept.

```python
error = ((x - rebuilt) ** 2).flatten(1).sum(1)
leash = kl_to_normal(mean, logvar).flatten(1).sum(1)
return (error + beta * leash).mean()
```

Note the **sums**. Many scripts take the mean over pixels and the mean over latents instead. With 1,024 pixels and 256 latents, this makes the KL part $1{,}024/256 = 4$ times stronger for the same $\beta$. If you copy a $\beta$ from somewhere, copy the way it was summed too.

A large $\beta$ gives a latent space you can draw from, but blurred pictures: the clouds overlap, and squared error answers with the mean, as in lesson 5.37. A tiny $\beta$ gives sharp rebuilt pictures but keeps gaps. A VAE that must draw alone has to live with this conflict.

**Latent diffusion does not.** It uses a tiny pull, about $10^{-6}$ in the paper, only to stop the latents from growing without limit. The gaps stay, and that is fine, because we will not draw latents from a normal distribution. We let a diffusion model learn where the real latents lie. To keep rebuilt pictures sharp, the paper also adds a discriminator and a loss on the features of a trained network.

## 3. Diffusion on latents

![Three stages: train the autoencoder, train the denoiser on latents, draw with the denoiser and then the decoder](../images/latent-diffusion.svg)

Nothing changes in the method of lesson 5.37. The data is now a tensor of latents, not pictures.

| Network | Its job | When it runs |
|---|---|---|
| Encoder | picture to latent | to prepare training data, or to edit an existing picture |
| Denoiser (U-Net or transformer) | guess the noise in a latent | at every step |
| Decoder | latent to picture | once, at the end |
| Text encoder | words to vectors | once per prompt |

Beginners often think that the VAE draws the picture. It does not. It is a translator between pixels and latents. What will be in the picture is decided by the denoiser.

### Scale the latents

The noise has variance 1, and the schedule was chosen for data of about that size. The encoder promises nothing of the kind when the pull is tiny.

Stable Diffusion's code multiplies latents by 0.18215. This is one divided by the standard deviation of its latents, so that was about $1/0.18215 = 5.49$, and the variance about 30. What would happen without scaling? At a level where the schedule intends signal and noise to be equal, the signal would be 30 times stronger. The picture would still be clearly visible at levels meant to be nearly destroyed. Training would spend much of its time on levels that are too easy, and drawing would have to fix the whole layout in the few noisiest steps.

So measure the spread on the **training** latents, divide, and store the number with the model. When drawing, multiply back before decoding. Forgetting either half raises no error. The pictures just come out washed out or harsh.

```python
means = in_parts(lambda x: vae.encode(x)[0], train)
scale_factor = 1 / means.std()
```

## 4. Asking for a class

To draw a boot on request, tell the network during training which picture is a boot. Each class gets a learned vector, which we add to the time embedding:

```python
emb = time_embedding(t, self.width)
emb = emb + self.label(y)
```

The training loss does not change. The label is an extra clue about the noise, and the network will use it as far as it helps.

For text, one vector is not enough, because different words matter for different places. Text models use **cross-attention**: each cell of the latent asks a question, and the words of the prompt supply the keys and values. The mechanism is the one from [lesson 5.25](../intermediate/25-vision-transformers.md), with questions from the picture and answers from the text. In Stable Diffusion 1.5 the word vectors come from the text encoder of [CLIP](../../07-llm-applications/intermediate/22-clip.md).

## 5. Guidance

Labels alone often work weakly. The noisy picture already says a lot about the noise, so the network can nearly ignore the label and still have a low loss. We want a knob that says "listen to the label more".

### The derivation

Bayes' rule for a noisy picture $x$ and a label $y$, in logs:

$$
\ln p(y \mid x) = \ln p(x \mid y) - \ln p(x) + \ln p(y)
$$

Take the slope with respect to $x$. The last term does not depend on $x$ and drops out:

$$
\nabla \ln p(y\mid x) = \nabla\ln p(x\mid y) - \nabla\ln p(x)
$$

On the left is the direction in which the picture looks *more like a boot*. On the right are two things we already have. For one known $x_0$, the noisy picture follows a bell curve, and its log has the slope $-(x-\sqrt{\bar\alpha}\,x_0)/(1-\bar\alpha) = -\epsilon/\sqrt{1-\bar\alpha}$. Averaged over all possible $x_0$, $\epsilon$ becomes the best noise guess, which is what our network learns. So up to a factor, **the boot direction is the noise guess with the label minus the guess without it.** No classifier is needed.

Now start from the guess without the label and walk $s$ times in that direction:

$$
\tilde\epsilon = \epsilon_{\text{without}} + s\,(\epsilon_{\text{with}} - \epsilon_{\text{without}})
$$

This is **classifier-free guidance** ([Ho and Salimans](https://arxiv.org/abs/2207.12598)), and $s$ is the **guidance scale**.

**By hand.** One number of the latent: the guess is 0.2 without the label and 0.5 with it.

- $s = 0$: 0.2. The label is ignored.
- $s = 1$: $0.2 + 0.3 = 0.5$. The normal labelled model.
- $s = 3$: $0.2 + 3\times0.3 = 1.1$. Outside the range of both guesses. We extrapolate.

**Watch the convention.** The paper writes $(1+w)\,\epsilon_{\text{with}} - w\,\epsilon_{\text{without}}$. This is the same formula with $s = 1 + w$. A "scale of 0" means no guidance in one and no label in the other.

### Where the "without" guess comes from

We do not train a second network. In training we hide the label from time to time, and put a special "no label" vector in its place. The same network then learns both guesses. Our script hides 10%. The paper compared 10%, 20% and 50%, and found 50% consistently worse than the other two.

```python
both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([nothing, labels]))
without, with_label = both.chunk(2)
return without + scale * (with_label - without)
```

Every step now costs two passes.

### What a large scale does

Put the formula back into probabilities. At a given noise level, the guided direction is the slope of $\ln p(x) + s\ln p(y\mid x)$. So we aim at pictures with a weight of

$$
p(x)\;p(y\mid x)^{s}
$$

Take two kinds of pictures, equally common, $p(x) = 0.1$ each. *Clear boots* are boots with probability 0.9. *Vague boots* could be a sneaker: 0.5.

| $s$ | clear: $0.1\times0.9^s$ | vague: $0.1\times0.5^s$ | share of clear boots |
|---|---|---|---|
| 1 | 0.0900 | 0.0500 | 64% |
| 3 | 0.0729 | 0.0125 | 85% |
| 7 | 0.0478 | 0.0008 | 98% |

This table is the whole story of guidance. **The match with the label rises and the variety falls, for the same reason.** Real data contains 36% vague boots here. At scale 7 they are nearly gone. Guidance does not make the model better at drawing boots. It makes it draw only the most typical ones.

This view holds at one noise level, with perfect guesses. Over a whole walk, the result is not exactly this distribution. The paper also warns that the guided guess need not match any real classifier. Very large scales also push the numbers outside the range seen in training. In pixel space, clipping then turns this into hard black and white.

## 6. Another path: flow matching

Many newer models replace the noise schedule by a straight line: $x_t = (1-t)\,x_0 + t\,\epsilon$, with $t$ from 0 to 1. The network predicts the speed along the line, $\epsilon - x_0$, again with squared error. To draw, start at noise and take steps against the speed. By hand: $x_0 = 1$ and $\epsilon = 0.5$ give $x_{0.5} = 0.75$ and speed $-0.5$. A step of length 0.5 back gives $0.75 - 0.5\times(-0.5) = 1$. This is **flow matching** ([Lipman and others](https://arxiv.org/abs/2210.02747)), and [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) uses this straight-line form. Autoencoder, labels and guidance stay as you learned them. So does the averaging of section 4 in lesson 5.37, which is why one step is still not enough without extra training.

## 7. A trained model

`diffusers` packs all four networks into one pipeline:

```python
pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5")
starts = [torch.Generator("cpu").manual_seed(i) for i in range(4)]
images = pipe(prompt, num_images_per_prompt=4, guidance_scale=3.0,
              num_inference_steps=50, generator=starts).images
```

We use this older model because its numbers are the ones in this lesson. **Read the licence before you use any model.** This one is under [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) (checked 2026-12-23). It allows many uses, but Attachment A lists forbidden ones, medical advice among them, and you must pass these limits on if you pass on the model. The [model page](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) also says that it is a mirror of a repository that is now deprecated.

> Run it yourself: `uv pip install diffusers transformers accelerate`, then `python code/latent_diffusion_lab.py pretrained`

It saves a grid. Columns share the starting noise, rows have guidance 1, 3 and 7.5. Go down a column: does the picture follow the prompt more closely? Then along a row: do the four pictures become more alike? In this pipeline, a scale of 1 or less switches guidance off and saves the second pass.

## 8. Lab: does the detour pay?

On Fashion-MNIST our latent is 8x8x4 for a 32x32x1 picture, so 256 numbers for 1,024. That is only 4 times fewer, not 48. The pictures are small and simple, and training the VAE costs time. **Latents may well lose here.** That would be a fair result, not a failed lab.

**What is compared.** A labelled diffusion model on pixels and one on latents, each with guidance 1, 3 and 7, for three training seeds.

**The same budget.** Both get the same training time on your machine, 30 minutes by default. For latents this *includes* training the VAE and encoding the data. Leaving that out is the most common way to make latents look good. The two networks have the same width, but the pixel model has one more level, because its input is larger. Time is a budget that depends on the machine, so your result holds for yours.

**The scores.** The judge from lesson 5.37 gives three:

- **Class match:** the share of drawings that the judge puts in the class we asked for.
- **Spread:** the mean squared distance between a drawing and the middle of its class, in the judge's features. This is variety. Compare it with the spread of real pictures.
- **Fréchet distance** to real pictures, which mixes both.

Keep match and spread apart. A model that draws one perfect boot 500 times has full match and no spread.

**Two reference rows.** *Other real pictures* shows what real data gets. *Real pictures through the VAE* are encoded and decoded, with no diffusion. This is the **ceiling** for the latent model: a perfect denoiser would still go through this decoder.

**Honesty.** Choose the guidance scale on validation pictures, then run once with `--final` on the test pictures. For one model, all scales start from the same noise and labels, so the script gives a paired bootstrap range for the change in class match, as in [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). For latents against pixels, compare the three seeds.

> Run it yourself: `python code/latent_diffusion_lab.py lab`

| You see | It means |
|---|---|
| Match rises and spread falls with the scale | the table in section 5 at work. Pick the scale by what your use needs |
| Match above that of real pictures | not "better than real". The vague pictures that the judge misreads are gone |
| Fréchet distance best at a middle scale, or at 1 | the gain in match is eaten by the lost variety |
| Match does not move with the scale | the labels do not reach the network, or the "no label" case was never trained |
| The VAE row is already poor | the decoder is the limit. More diffusion training cannot help |
| VAE row good, latent drawings poor | the denoiser needs more time, or the latents are scaled wrongly |
| Pixels win for all three seeds | at this size, keep the simpler system |

## 9. Where it breaks

**The VAE sets a ceiling.** In Stable Diffusion's grid, each cell holds 4 numbers for a patch of $8\times8\times3 = 192$. Flat sky fits easily. A small letter or a distant face does not. If such details come out wrong, first encode and decode a *real* picture that has them. If the damage is there already, no prompt, scale or number of steps will repair it.

**Changing the VAE breaks the denoiser.** The denoiser learned the latents of one encoder. Another encoder gives another language, even if the shape fits and no error appears.

**Guidance hides a weak model.** Eight drawings at a high scale can look good while the model covers only a corner of the data. Always report the spread, and look at guidance 1.

**If you use drawings as training data,** the missing vague boots are exactly the hard cases your classifier needs. Test on real pictures only.

To teach a trained model a new style you rarely train all of it. Small added matrices do the job: [LoRA, lesson 7.30](../../07-llm-applications/advanced/30-lora.md).

## Exercises

**1. By hand.** Work out the KL of a latent with mean 0 and variance 4. Which part of the formula punishes it? (Answer: $\frac12(0 + 4 - 1 - 1.386) = 0.807$. The variance itself.)

**2. By hand.** The guesses are 0.4 without and 0.1 with the label. What is the guided guess at $s = 7$? What is $w$ in the paper's form? (Answer: $0.4 + 7\times(-0.3) = -1.7$, and $w = 6$.)

**3. By hand.** In the boot table, vague boots have $p(y\mid x) = 0.8$ instead of 0.5. What share is clear at $s = 7$? (Answer: $0.9^7 = 0.478$ and $0.8^7 = 0.210$, so $0.478/0.688 = 70\%$. Guidance separates slowly when the classes are close.)

**4. Remove the scaling.** Multiply the scaled latents by 5.5 in `lab`, keep the decoding consistent, and train again. Compare all scores with the same seeds. Before you run it, write down what you expect from section 3.

**5. Harder.** Raise $\beta$ in steps of 10 and draw from the VAE alone, by decoding standard normal noise. Score each with the Fréchet distance, next to the row of rebuilt pictures. Where does each one get better, and where worse?

## Check yourself

<details>
<summary>Which network decides that there is a boot in the picture?</summary>

The denoiser, with the label or the text vectors. The decoder only translates the finished latent into pixels.
</details>

<details>
<summary>Why may the VAE in latent diffusion have gaps in its latent space?</summary>

Because we never draw latents from a normal distribution. The diffusion model learns where the real latents are, and starts its walk from noise.
</details>

<details>
<summary>Class match rises from guidance 3 to 7. Is 7 better?</summary>

Not necessarily. Check the spread. The gain may come from dropping all unusual pictures. Whether that matters depends on the use.
</details>

<details>
<summary>What does guidance cost?</summary>

A second pass through the denoiser at each step, and variety. In training it costs almost nothing: some labels are hidden.
</details>

## Summary

- Latent diffusion runs on a small grid. For 512x512 pictures that is 48 times fewer numbers.
- A VAE loss is rebuild error plus a pull towards the normal distribution. Latent diffusion keeps the pull tiny and scales the latents to spread 1.
- The denoiser decides what is drawn. The decoder translates, and its errors are a ceiling.
- Guidance is $\epsilon_{\text{without}} + s(\epsilon_{\text{with}}-\epsilon_{\text{without}})$. It raises the match and lowers the variety, for the same reason.
- Compare with equal time, count the VAE, and report match and spread apart.

**Next: [5.39 Image and Video Generation Today](39-image-and-video-generation.md).** The method works, and it is slow. We see how current models need only a few steps, follow instructions, and make video.

## Further reading

- Rombach and others, [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) (2021). Appendix G covers the autoencoder and the scaling.
- Ho and Salimans, [*Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598) (2022). Short and clear.
- Peebles and Xie, [*Scalable Diffusion Models with Transformers*](https://arxiv.org/abs/2212.09748) (2022). The U-Net replaced by a transformer on latent patches.
