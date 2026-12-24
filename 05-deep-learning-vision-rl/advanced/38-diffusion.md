# 5.38 Diffusion from Scratch

So far our networks named what is in a picture. Now we want one that draws a picture nobody has seen before. The method is called **diffusion**: train a network to remove noise, then start from pure noise and let it work.

By the end you will be able to:

- explain why squared error alone draws a blur, and why the same loss works inside diffusion
- derive the formula that jumps to any noise level in one go
- do one DDIM and one DDPM step by hand, and say why they differ
- write a sampler and test it without training anything
- score a generator honestly

**You need:** the U-Net from [lesson 5.25](../intermediate/25-segmentation.md), the training loop from [lesson 5.6](../beginner/06-training-loop.md), and variances from course 2. **Time:** about 3 hours, plus the training.

The code is [`code/diffusion_lab.py`](../code/diffusion_lab.py). It needs `torch`, `torchvision` and `numpy`.

## 1. The average shoe

The simplest plan for drawing a shoe: give a network some random numbers, let it output a picture, and use squared error against a real shoe.

Which real shoe? The random numbers do not say. So the network must give one answer that is close to all of them.

Take one pixel that is white (1) in half of the shoes and black (0) in the other half. If the network outputs $c$, its mean loss is

$$
\tfrac12(1-c)^2 + \tfrac12(0-c)^2
$$

The slope is $-(1-c) + c = 2c - 1$, which is zero at $c = 0.5$. The best answer is grey, although no shoe is grey there. Do this for every pixel and you get the **average shoe**, a soft cloud.

The network did nothing wrong. **Squared error asks for the mean, and the mean of many good pictures is not a good picture.** We will use squared error again, in a place where the mean is the right thing to ask for.

### One way out: GANs

A **GAN** ([Goodfellow and others, 2014](https://arxiv.org/abs/1406.2661)) trains two networks against each other. The **generator** turns random numbers into a picture. The **discriminator** is a two-class classifier that outputs $D$, its belief that a picture is real. The generator is trained to raise $D$ on its own pictures. A blur is easy to recognise as fake, so blurs are punished. The result is sharp, and takes one pass. There are two costs.

**The balance is delicate.** Say the discriminator is winning, and gives a fake $D = 0.01$. Let $z$ be its output before the sigmoid. If the generator minimises $\ln(1-D)$, the slope in $z$ is $-D = -0.01$. If it minimises $-\ln D$, the slope is $-(1-D) = -0.99$. The first learns almost nothing just when the generator is at its worst, so the original paper recommends the second. But no single loss goes down, because each network keeps changing the other's task.

**It may draw only a few things.** The generator is paid for fooling the discriminator, not for covering the data. If one boot works, it can draw that boot every time. This is **mode collapse**.

### The GAN family

One round of training has two halves. `g` is the generator, `d` returns $z$, and `softplus(-z)` is $-\ln D$:

```python
fake = g(torch.randn(batch, 2))
loss_d = (F.softplus(-d(real)) + F.softplus(d(fake.detach()))).mean()     # real up, fake down
opt_d.zero_grad(); loss_d.backward(); opt_d.step()

loss_g = F.softplus(-d(fake)).mean()                                      # now raise D on the fakes
opt_g.zero_grad(); loss_g.backward(); opt_g.step()
```

The `detach()` keeps the first half away from the generator: no slopes flow into `g`, and the graph of `fake` is still there for the second half. The second half does leave slopes in `d`, and the next `opt_d.zero_grad()` clears them.

Most later GANs answer one of three questions.

**How do we keep the balance?** [DCGAN](https://arxiv.org/abs/1511.06434) (2015) found convolutional designs that train more steadily. [Wasserstein GAN](https://arxiv.org/abs/1701.07875) (2017) changed the question put to the second network. Say all real data sits at 0, and the fakes at 3. A perfect classifier says "fake" with full certainty. Move the fakes to 2, and it says exactly the same, so the generator does not learn that 2 is better. Now ask for the *distance* the fakes must travel: it falls from 3 to 2. WGAN trains a **critic**, a network whose output may not change faster than its input. The best critic here is $f(x) = -x$. Its gap between real and fake is $0 - (-3) = 3$, then 2, and its slope is $-1$ at 3 and at 2 alike, so the generator always knows which way to go.

**How do we say what we want?** Give both networks a condition. [pix2pix](https://arxiv.org/abs/1611.07004) takes a picture as the condition, such as an outline, and learns from pairs to return a photo. Often there are no pairs: nobody has the same field in summer and winter from the same spot. [CycleGAN](https://arxiv.org/abs/1703.10593) trains one generator for each direction and demands that going there and back returns the first picture. Without this demand, the winter generator could turn every photo into the same good winter scene.

**How do we control the details?** [StyleGAN](https://arxiv.org/abs/1812.04948) (2018) feeds the random code into every layer, not only the first. Codes at the coarse layers steer things like the pose, and codes at the fine layers steer small details.

GANs are not gone. A [2025 paper](https://arxiv.org/abs/2501.05441) reports that a better loss and a modern network make them far easier to train. More often you meet the discriminator as a *helper*: it sharpens the decoder in [lesson 5.39](39-latent-diffusion.md), and it helps to cut a diffusion model down to a few steps ([one example](https://arxiv.org/abs/2403.12015), and [lesson 5.41](41-image-and-video-generation.md)).

Diffusion keeps one network and one plain loss, and pays with many passes per picture.

## 2. Adding noise is the easy direction

Take a picture $x_0$ with pixels between -1 and 1, and add a little noise again and again until the picture is gone. Step $t$ is

$$
x_t = \sqrt{1-\beta_t}\;x_{t-1} + \sqrt{\beta_t}\;z_t
$$

Here $z_t$ is fresh standard normal noise, and $\beta_t$ is a small number we choose. The list of all $\beta$ is the **noise schedule**.

**Why the square roots?** Scaling by $a$ multiplies a variance by $a^2$, and variances of independent things add up. If $x_{t-1}$ has variance 1, then $x_t$ has $(1-\beta_t) + \beta_t = 1$. The picture fades and the noise grows, but the network always sees inputs of a similar size.

### Jumping straight to any level

For training we want level 700 without doing 700 steps. Write $\alpha_t = 1-\beta_t$, and let $\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$ be the product so far. The claim is

$$
x_t = \sqrt{\bar\alpha_t}\;x_0 + \sqrt{1-\bar\alpha_t}\;\epsilon
$$

with a single draw of noise $\epsilon$.

**Proof by induction.** For $t=1$ this is just the first step. Now assume it holds for $t-1$ and take one more step:

$$
x_t = \sqrt{\alpha_t}\left(\sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon'\right) + \sqrt{1-\alpha_t}\,z_t
$$

The factor of $x_0$ is $\sqrt{\alpha_t\bar\alpha_{t-1}} = \sqrt{\bar\alpha_t}$. The rest is a sum of two independent normal draws. It is again normal, with variance

$$
\alpha_t(1-\bar\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\bar\alpha_{t-1} = 1-\bar\alpha_t
$$

So one draw $\epsilon$ can replace the two. Done.

So $\bar\alpha_t$ is the share of the variance that still comes from the picture.

**By hand.** Three steps with $\beta = 0.1, 0.2, 0.5$. Then $\alpha = 0.9, 0.8, 0.5$ and the products are $\bar\alpha = 0.9,\; 0.72,\; 0.36$. Take one pixel with $x_0 = 1$, noise $\epsilon = 0.5$, and jump to step 2:

$$
x_2 = \sqrt{0.72}\times 1 + \sqrt{0.28}\times 0.5 = 0.8485 + 0.2646 = 1.113
$$

If you know the noise, you can go back exactly: $(1.113 - 0.2646)/0.8485 = 1$. So it is enough to teach a network to find the noise.

The original paper, [DDPM](https://arxiv.org/abs/2006.11239), uses 1,000 steps with $\beta$ rising in a straight line from 0.0001 to 0.02. The product of all 1,000 factors is $\bar\alpha \approx 0.00004$. Almost nothing of the picture is left.

## 3. Training: guess the noise

![Training guesses the noise at a random level; drawing walks from pure noise to a clean picture](../images/diffusion.svg)

Pick a real picture $x_0$ and a random level $t$. Draw noise $\epsilon$ and mix them with the jump formula. Ask the network for the noise, given $x_t$ and $t$, and take the squared error:

$$
\mathcal{L} = \text{mean}\left[\left(\epsilon - \epsilon_\theta(x_t, t)\right)^2\right]
$$

$\epsilon_\theta$ is the network. In code, the mixing has one trap:

```python
def add_noise(x0, noise, t, alpha_bar):
    """x0 and noise (B, ...), t (B,) of int64: jump straight to level t."""
    ab = alpha_bar[t].reshape(-1, *[1] * (x0.dim() - 1))      # (B,) -> (B,1,1,1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise
```

Every picture has its own level, so `alpha_bar[t]` has shape `(B,)`, and the pictures `(B, C, H, W)`. Without the `reshape`, broadcasting lines up $B$ with the **width**. 128 pictures of 32x32 give an error. 32 pictures of 32x32 give none: every column gets its own noise level. This is the silent shape bug from [lesson 5.5](../beginner/05-tensors-and-shapes.md).

### Telling the network the level

A grey speck can be real detail at level 10 and noise at level 900, so the network needs $t$. We turn it into a vector of sines and cosines with different speeds, a **time embedding**. It works like a clock: fast waves separate level 10 from 11, as the second hand does, and slow ones give the rough time. Each block of the U-Net adds it to its channels, after two linear layers.

The network, `NoiseUNet`, has the shape from lesson 5.25. The skips matter even more here, because noise is different in each pixel. We use GroupNorm, not BatchNorm, because a batch mixes nearly clean and nearly destroyed pictures. The last layer starts at zero, so the first guess is "no noise" and the first loss should be close to 1, the variance of the noise. Check that before you train for hours.

We also keep a slow **moving average** of the weights and draw with that copy. Each batch has other levels and other noise, so the weights jitter, and the average smooths this out. PyTorch has it as `AveragedModel` with `get_ema_multi_avg_fn`.

## 4. Why squared error does not blur this time

The loss is squared error, so the network again learns a mean: the average of all noises that could have led to this $x_t$. Did we not just say that means are blurry?

Take a tiny world. All data is either $-1$ or $+1$, equally often. Given a noisy $x$, what is the average $x_0$? The noisy value from $+1$ is normal around $+\sqrt{\bar\alpha}$, and from $-1$ around $-\sqrt{\bar\alpha}$, both with variance $1-\bar\alpha$. Divide the two bell curves:

$$
\frac{P(+1 \mid x)}{P(-1 \mid x)} = \exp\left(\frac{(x+\sqrt{\bar\alpha})^2-(x-\sqrt{\bar\alpha})^2}{2(1-\bar\alpha)}\right) = \exp\left(\frac{2\sqrt{\bar\alpha}\,x}{1-\bar\alpha}\right)
$$

If the odds are $e^{2u}$, the mean of the two points is $(e^{2u}-1)/(e^{2u}+1) = \tanh(u)$. So the best guess is

$$
\hat x_0 = \tanh\left(\frac{\sqrt{\bar\alpha}\,x}{1-\bar\alpha}\right)
$$

No network could do better. Now use the three-step schedule and start at $x = 0.5$, at level 3.

| Level | $\bar\alpha$ | $x$ | best guess $\hat x_0$ | noise that goes with it |
|---|---|---|---|---|
| 3 | 0.36 | 0.500 | tanh(0.469) = 0.437 | 0.297 |
| 2 | 0.72 | 0.528 | tanh(1.601) = 0.922 | -0.480 |
| 1 | 0.90 | 0.723 | tanh(6.856) = 1.000 | -0.715 |

In the first row, 0.437 is the blur: it is not a data point. But we do not stop there. We go down **one** level, by mixing the guess with less noise: $\sqrt{0.72}\times0.437 + \sqrt{0.28}\times0.297 = 0.528$. There the network looks again. The input now leans more to one side, so the guess is less of an average. At the end it lands on $+1$, a real data point.

**The mean is a poor place to stop, but a good direction for a small step.** Many small steps decide which picture this will be. For a small step, the way back is close to a bell curve, and a bell curve with known spread is fully described by its mean, which is what squared error gives.

## 5. The step down: DDIM and DDPM

The sampler we just used is **DDIM** ([Song and others](https://arxiv.org/abs/2010.02502)). Work out the clean picture, then put back less of the *same* noise:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\;\epsilon_\theta}{\sqrt{\bar\alpha_t}},
\qquad
x_{\text{next}} = \sqrt{\bar\alpha_{\text{next}}}\;\hat x_0 + \sqrt{1-\bar\alpha_{\text{next}}}\;\epsilon_\theta
$$

Nothing is random after the starting noise, so the same start gives the same picture. And "next" need not be $t-1$. It can be 100 levels lower.

**By hand.** Continue from section 2: $x_2 = 1.113$, and the network guesses the noise perfectly, 0.5. Go to level 1, where $\bar\alpha = 0.9$:

$$
\sqrt{0.9}\times 1 + \sqrt{0.1}\times 0.5 = 0.9487 + 0.1581 = 1.107
$$

**DDPM**, the older sampler, asks a different question: if we know $x_2$ and $x_0$, where could $x_1$ have been? Bayes' rule multiplies two bell curves in $x_1$: one from "$x_1$ was made from $x_0$" and one from "$x_2$ was made from $x_1$". When you multiply bell curves, their precisions (one over the variance) add up:

$$
\frac{1}{\tilde\beta} = \frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar\alpha_{t-1}}
\qquad\text{here}\qquad
\frac{0.8}{0.2} + \frac{1}{0.1} = 14, \quad \tilde\beta = 0.0714
$$

The mean is the average of the two centres, weighted by precision. After replacing $x_0$ by the noise guess, it simplifies to

$$
\mu = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta\right)
= \frac{1}{0.8944}\left(1.113 - \frac{0.2}{0.5292}\times0.5\right) = 1.033
$$

Then DDPM adds fresh noise of variance $\tilde\beta$.

**Why 1.107 and 1.033?** Look at how much of the old noise is left. DDIM keeps $\sqrt{0.1} = 0.316$ of it. DDPM keeps $(1.033 - 0.9487)/0.5 = 0.169$, about half. But 1.033 is only the centre, and new noise comes on top. Add the variances: $0.169^2 + 0.0714 = 0.0286 + 0.0714 = 0.1$. This is exactly $1-\bar\alpha_1$.

So both arrive at the same noise level, DDIM with old noise only, DDPM with part old and part new. With fresh variance $s$:

$$
x_{\text{next}} = \sqrt{\bar\alpha_{\text{next}}}\,\hat x_0 + \sqrt{1-\bar\alpha_{\text{next}}-s}\;\epsilon_\theta + \sqrt{s}\;z
$$

$s=0$ is DDIM and $s=\tilde\beta$ is DDPM.

**Which one to use?** In [Table 1 of the DDIM paper](https://arxiv.org/abs/2010.02502) (CIFAR-10, checked 2026-12-23), the score FID, where lower is better, is 13.36 for DDIM and 41.07 for this DDPM step at 10 steps. At 1,000 steps it is 4.04 against 4.73. With few steps, take DDIM.

## 6. The sampler in code

```python
def time_steps(total, steps):
    """Evenly spaced levels that always start at the noisiest one, total - 1."""
    return [round(total - i * total / steps) - 1 for i in range(steps)]

@torch.no_grad()
def sample(model, x, alpha_bar, steps, ddpm=False, clip=None):
    times = time_steps(len(alpha_bar), steps)
    for i, t in enumerate(times):
        now = alpha_bar[t]
        last = i + 1 == len(times)
        after = torch.ones_like(now) if last else alpha_bar[times[i + 1]]
        noise = model(x, torch.full((len(x),), t, device=x.device))
        clean = (x - (1 - now).sqrt() * noise) / now.sqrt()
        if clip is not None:
            clean = clean.clamp(-clip, clip)
            noise = (x - now.sqrt() * clean) / (1 - now).sqrt()
        fresh = (1 - after) / (1 - now) * (1 - now / after) if ddpm else torch.zeros_like(now)
        x = after.sqrt() * clean + (1 - after - fresh).clamp(min=0).sqrt() * noise
        if ddpm and not last:
            x = x + fresh.sqrt() * torch.randn_like(x)
    return x
```

Three places go wrong often, and none of them raises an error.

**The first level.** The code counts from 0, so level 1,000 is index 999. With 10 steps we visit 999, 899, ..., 99. Another common rule visits 900, 800, ..., 0. Then the first input is pure noise, but the network is told "level 900". [A paper on this flaw](https://arxiv.org/abs/2305.08891) argues that samplers should start from the last level.

**The last level.** The final step goes from index 99 to a clean picture. Clean means $\bar\alpha = 1$, which is not in the list. Stopping at `alpha_bar[0]` leaves a trace of noise. Worse is `alpha_bar[t - 1]` at $t = 0$: in Python, index -1 is the **last** entry, 0.00004, so the final step returns nearly pure noise.

**The next level.** `after` must be the level you will visit next, not $t-1$. If you skip 100 levels but remove the noise of only one, the network is told "level 899" while the picture is still at 998.

One more line needs a reason, the **clipping**. At the noisiest level, $\hat x_0$ divides by $\sqrt{0.00004} = 0.00635$. An error of 0.01 in the noise becomes an error of about 1.57 in the picture, on a scale from -1 to 1. So we clip the guess, then work out the noise again so that the two still fit together.

### Test the sampler before you train

Section 4 gave us the *perfect* noise guess for two points. Put it into the sampler:

> Run it yourself: `python code/diffusion_lab.py hand`

Every sample must end at -1 or +1, about half on each side. If not, the sampler is wrong, not the network. Both faults can give equally ugly pictures, so test them apart.

## 7. The tool people use

In the `diffusers` library, a model such as `UNet2DModel` guesses the noise, and a **scheduler** owns the noise levels and the step down. Our sampler is `DDIMScheduler`:

```python
scheduler = DDIMScheduler(num_train_timesteps=1000, clip_sample=False,
                          timestep_spacing="trailing")
scheduler.set_timesteps(50)
for t in scheduler.timesteps:
    x = scheduler.step(predict(x, t), t, x).prev_sample
```

Two settings match the traps above ([source, version 0.43.0](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/schedulers/scheduling_ddim.py), checked 2026-12-23). The default `timestep_spacing` is `"leading"`, which does not start at the last level. `"trailing"` is our rule. `set_alpha_to_one`, on by default, makes the last step go to 1.

> Run it yourself: `uv pip install diffusers`, then `python code/diffusion_lab.py library`

It prints the largest difference between the two samplers. Tiny means rounding. Large means that they visit different levels.

## 8. Lab

### Part 1: points in the plane

Start with data where the truth is known: eight small spots on a circle. Two scores:

- **Close** (quality): the share of points within three spreads of a centre. In two dimensions, real points reach about $1 - e^{-4.5} = 98.9\%$.
- **Least visited** (variety): the share of points at the least popular spot. The ideal is $1/8 = 0.125$, a little less by chance. Mode collapse gives 0.

> Run it yourself: `python code/diffusion_lab.py points`

It trains three networks with different seeds and draws with 1, 10, 50 and 1,000 DDIM steps from the same noise, then 1,000 DDPM steps.

- **One step** should score badly. The best possible guess is the mean of eight spots on a circle, which is the empty middle (section 1). A trained network also has small errors, and the division by 0.00635 from section 6 makes them large, so expect a loose cloud and not one tidy point.
- **50 and 1,000 steps differ less than the seeds do:** you cannot show that the extra 950 steps bought anything.
- **Close is high but least visited is low:** quality without variety.
- **All rows are poor:** the network is the problem. The sampler passed its test in section 6.

> Run it yourself: `python code/diffusion_lab.py gan`

This trains the GAN of section 1 on the same points, with the same three seeds, and prints both scores several times *during* training. A least visited share near 0 while close is high is mode collapse. Scores that jump up and down between prints show the missing balance. If both scores stay in the middle, many points lie *between* the spots: a smooth network turns neighbouring random numbers into neighbouring points, so it finds it hard to jump from one spot to the next. If all eight spots are covered in every seed, this small task was easy enough for a GAN, and it did it in one pass.

### Part 2: Fashion-MNIST

The [dataset](https://github.com/zalandoresearch/fashion-mnist) has 60,000 training and 10,000 test pictures of clothes, 28x28, grey, in 10 classes, under the MIT licence. We pad them to 32x32 and scale them to -1 to 1.

**What is compared.** The same steps as in part 1, without the single one, for three training seeds.

**The score.** We train the `SmallCNN` from [lesson 5.9](../beginner/09-small-cnn.md) as a judge and take the 64 numbers before its last layer. Generated and real pictures give two clouds of points. The **Fréchet distance** compares their means $m$ and covariances $C$:

$$
d = \lVert m_1 - m_2\rVert^2 + \text{trace}\left(C_1 + C_2 - 2\,(C_1C_2)^{1/2}\right)
$$

In one dimension this is $(m_1-m_2)^2 + (s_1-s_2)^2$, with $s$ the spreads. Means 0 and 1 with spreads 1 and 3 give $1 + 4 = 5$. Missing variety shows in the spreads. The well-known **FID** is this distance with [features of a particular ImageNet network](https://arxiv.org/abs/1706.08500). Ours uses another judge, so never compare our number with a published FID. It also depends on the number of pictures, so every row uses the same.

**Reference points.** A distance means nothing alone, so the script prints two more rows. *Other real pictures* is real against real, the best you can hope for. *Average picture of each class* is the blur of section 1. A useful generator lies near the first.

**Did it only copy?** We compare the median distance to the nearest training picture with that of real pictures not used in training. If drawings are *much* closer, suspect copying. But a blur is also close to everything, so look at the saved files too: eight drawings above their nearest training pictures.

**Staying honest.** Choose the number of steps on validation pictures. Then run once with `--final`, which uses the test pictures.

> Run it yourself: `python code/diffusion_lab.py images`

| You see | What to do |
|---|---|
| 50 steps as good as 1,000, within the range of the seeds | use 50, and save most of the work |
| The best row far from "other real pictures" | train longer or use a wider network before touching the sampler |
| No better than the average picture | look for a bug; go to section 9 |

Report the lowest and highest of the three seeds. The bootstrap from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) does not fit here: this distance is not a mean over pictures, and repeated pictures would change the covariance itself.

## 9. Where it breaks

**The loss falls but the pictures stay poor.** At very noisy levels, copying the input is nearly the right answer, since the input *is* nearly all noise. How well can a rule do that looks at one pixel and knows nothing about pictures? For pixels with mean 0 and variance 1, the best such rule is $\hat\epsilon = \sqrt{1-\bar\alpha}\;x$, and its loss is $1-(1-\bar\alpha) = \bar\alpha$. Averaged over our schedule that is about 0.28, while a guess of zero gives 1. So the loss drops far before the network knows anything about shoes. The script prints the loss in five bands of levels beside this rule, adjusted for the real pixel variance. Read each band against its rule, and judge by drawings and scores.

**Pictures scaled 0 to 1.** Forgetting to rescale raises no error. Halving the range divides the variance by 4. The picture is then weaker against the noise at every level than the schedule intended, and clipping to -1 to 1 allows values that no picture has. DDPM chose its $\beta$ for data between -1 and 1.

**The judge is only a judge.** It learned to tell shirts from boots, so it may not punish a crooked seam. If the drawings look bad, trust the drawings.

## Exercises

**1. By hand.** Use $\bar\alpha = 0.9, 0.72, 0.36$. A pixel has $x_0 = -1$ and noise $\epsilon = 1$. Work out $x_3$, then one DDIM step to level 2 with a perfect guess. (Answer: $-0.6 + 0.8 = 0.2$. Then $-0.8485 + 0.5292 = -0.319$.)

**2. By hand.** For the step from level 3 to level 2, work out the variance $\tilde\beta$ of the fresh DDPM noise. (Answer: $\alpha_3/\beta_3 = 0.5/0.5 = 1$ and $1/(1-0.72) = 3.571$. The sum is 4.571, so $\tilde\beta = 0.219$.)

**3. Break the ending.** Replace `torch.ones_like(now)` by `alpha_bar[-1]` and run `hand` again. What happens to the DDIM row, and why? (Answer: the samples no longer sit at -1 and +1. The last step keeps 0.00635 of the clean value and adds nearly a full share of the noise guess.)

**4. Harder.** Let the network predict $x_0$ instead of the noise. Change `train_denoiser` and `sample`. At which end of the schedule is each choice easy, and at which is it hard? (Answer: near level 0, $x_0$ is almost the input, so predicting it is easy and predicting the noise is hard. At the noisy end it is the other way round.)

## Check yourself

<details>
<summary>Why does a network trained with squared error not draw blurs here?</summary>

It does predict an average, but we take only a small step towards it and look again. The input gets clearer, so later averages run over fewer possible pictures.
</details>

<details>
<summary>Your final pictures are pure noise, although the loss looks fine. What do you check first?</summary>

The sampler, with the exact two-point guess. A typical cause is index -1 in the last step.
</details>

## Summary

- Squared error asks for the mean. One big jump to the mean gives a blur; many small steps towards it give a picture.
- $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ reaches any level in one go. The network learns to guess $\epsilon$.
- DDIM reuses the old noise and can skip levels. DDPM swaps part of it for fresh noise.
- Start at the last index, end at $\bar\alpha = 1$, and test the sampler with an exact guess before training.
- Judge by scores next to real pictures and a blur, and by your own eyes. Not by the loss.

**Next: [5.39 Latent Diffusion and Guidance](39-latent-diffusion.md).** Large pictures make every step expensive, and we cannot yet ask for a boot. We fix both.

## Further reading

- Ho, Jain and Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (2020). Algorithms 1 and 2 fit on half a page.
- Song, Meng and Ermon, [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502) (2020). Skipping levels.
- Lin and others, [*Common Diffusion Noise Schedules and Sample Steps are Flawed*](https://arxiv.org/abs/2305.08891) (2023). The first and last level.
