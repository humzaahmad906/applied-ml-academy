# 5.39 Image and Video Generation Today

A shop has a photo of a shoe. It wants the same shoe on a beach, in under a second, and then five seconds of video of it.

The system of lesson [5.38](38-latent-diffusion.md) fails at each wish. With 50 steps and guidance it runs the network 100 times for one picture. It cannot promise that the shoe stays the same shoe. And a video is far more than one picture.

Newer systems keep the ideas you know: an autoencoder, a network that removes noise, a text prompt. They change the path, the network and the number of steps.

By the end you will be able to:

- derive flow matching, and say why its straight lines do not give straight walks
- explain how a transformer replaces the U-Net, and count its cost for pictures and video
- teach a model to draw in one or a few steps, and say what that costs
- choose a way to control or edit a picture
- score a generator without trusting one number

**You need:** lessons [5.37](37-diffusion.md) and [5.38](38-latent-diffusion.md) in full, and attention from [5.25](../intermediate/25-vision-transformers.md). **Time:** about 3 hours with the lab.

The code is [`code/few_step_lab.py`](../code/few_step_lab.py).

> Run it yourself: `python code/few_step_lab.py hand` checks the sums of this lesson. Each line should start with "ok".

## 1. Flow matching in full

Section 6 of lesson 5.38 gave the recipe. Mix data and noise on a straight line, with $t = 0$ for data and $t = 1$ for noise, and learn the speed along it:

$$
x_t = (1-t)\,x_0 + t\,\epsilon, \qquad \text{target speed} = \epsilon - x_0
$$

To draw, start at noise and walk against the speed.

### What the network really learns

Many lines pass through the same place, and the network sees only the place. With squared error it learns the **mean speed** of all lines through it.

**By hand.** Take the tiny world of lesson 5.37: all data is $-1$ or $+1$, equally often. We are at $x = 0.25$ at time $t = 0.5$. Which lines pass here?

- From $+1$: the noise was $(0.25 - 0.5)/0.5 = -0.5$, and the speed is $-0.5 - 1 = -1.5$.
- From $-1$: the noise was $(0.25 + 0.5)/0.5 = 1.5$, and the speed is $1.5 + 1 = 2.5$.

Noise of 1.5 is rarer than noise of $-0.5$. The bell curve gives them weights $e^{-1.125} = 0.325$ and $e^{-0.125} = 0.882$. So the share of the first line is $0.882/1.207 = 0.731$, and the mean speed is

$$
0.731\times(-1.5) + 0.269\times2.5 = -0.424
$$

No single line has this speed. **Why is the mean still right?** Think of a crowd crossing a square. If you know, for each spot, the mean speed of the people there, you know how the crowd as a whole moves, although no person walks at that speed. Someone who always follows the local mean speed ends up in a random place of the final crowd. That is all we want.

For this world the best speed has a formula. The best guess of the clean value is $\hat x_0 = \tanh((1-t)\,x/t^2)$, as in lesson 5.37, and since $\epsilon = (x - (1-t)\hat x_0)/t$, the speed is

$$
v = \frac{x - \hat x_0}{t}
$$

Check: $\tanh(0.5) = 0.462$, and $(0.25 - 0.462)/0.5 = -0.424$.

### Straight lines, curved walks

Start at noise $x = 0.5$ and draw with the perfect speed.

- **One step.** At $t = 1$ the best guess is $\tanh(0) = 0$, so the speed is 0.5. One full step gives $0.5 - 0.5 = 0$. That is the mean of the data, the blur again.
- **Two steps.** Half a step gives $0.5 - 0.25 = 0.25$. There the speed is $-0.424$, so we land at $0.25 + 0.212 = 0.462$. Better, but still no data point.
- **Many steps** end at $+1$.

The speed turned from 0.5 to $-0.424$ on the way. **The lines are straight in training, but the walk is not.** "Straight paths, so one step is enough" is a common mistake.

![Straight crossing lines in training, curved walks when drawing, and straight lines again after pairing each start with its own end](../images/paths.svg)

### The same knowledge as diffusion

Is this a new kind of model? Take the level $\bar\alpha = 0.36$ of lesson 5.37: $x = 0.6\,x_0 + 0.8\,\epsilon$. Divide by $0.6 + 0.8 = 1.4$ and you get $0.429\,x_0 + 0.571\,\epsilon$. That is flow matching at $t = 0.571$. A perfect noise guess can be turned into a perfect speed, and back. What changes is which errors count most in the loss, and how evenly the steps are spread.

### Two settings to know

**Which times to train.** Very near $t = 1$, the input says almost nothing about the picture, and the best answer is close to a fixed mean. [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) trains more often in the middle, where the decisions fall.

**Larger pictures need more noise.** Imagine a flat grey picture with $n$ noisy pixels. Averaging them finds the grey value with an error of about $\frac{t}{(1-t)\sqrt n}$. Four times the pixels halve the error, so at the same $t$ the large picture gives away more. To hide it equally well, $t/(1-t)$ must grow by $s = \sqrt{4} = 2$, which gives

$$
t' = \frac{s\,t}{1 + (s-1)\,t}
$$

*By hand:* $t = 0.5$ becomes $1/1.5 = 0.667$. The rule is only a starting point. The authors asked people which pictures they liked and took $s = 3$ for 1024 x 1024, so 0.5 becomes 0.75. In `diffusers` this setting is called `shift`.

## 2. The network: a diffusion transformer

The U-Net of lesson 5.38 mixes convolution, attention and skips. The **diffusion transformer**, or **DiT** ([Peebles and Xie](https://arxiv.org/abs/2212.09748)), is the ViT of lesson 5.25 with a noisy latent as its input and the noise as its output. Flow models use the same network and let it answer with the speed. The paper found that more computing gave steadily better scores, by making the model larger or the patches smaller.

**Count the tokens.** A picture of 1024 x 1024 gives a latent of 128 x 128. Patches of 2 x 2 give $64\times64 = 4{,}096$ tokens. Attention compares $4{,}096^2 \approx 16.8$ million pairs in each block.

**How does it know the time?** The time vector goes through one linear layer that outputs a shift, a stretch and a gate for each half of the block:

```python
y = self.norm1(x) * (1 + stretch1) + move1
x = x + gate1 * self.attn(y, y, y, need_weights=False)[0]
```

At the noisy end the block can work on layout, at the clean end on texture, with the same weights. The linear layer starts at zero, so each gate starts at 0 and each block starts by changing nothing. You know this safe start from lesson [5.19](../intermediate/19-residual-networks.md). The paper compared several ways, and this one gave the best scores.

**How does it read the prompt?** Stable Diffusion 3 puts text tokens and picture tokens into one row and lets all look at all. Text and picture have their own weights but share the attention. So words can also react to the picture, which one-way cross-attention does not allow.

## 3. Fewer steps

100 network runs for one picture is the main cost. The walk needs many steps because it bends. There are three ways out. Each trains a **student** from a finished **teacher**, which is called **distillation**.

### Make the walk straight

The lines cross because each noise is paired with a random picture. So change the pairs. Let the teacher walk from a noise $\epsilon$ to its end $\hat x$, and keep *this* pair. Then train flow matching again on the fixed pairs. This is **reflow** ([Liu and others](https://arxiv.org/abs/2209.03003)).

**By hand.** In our world every positive noise walks to $+1$ and every negative one to $-1$. The new pair of $0.5$ is $+1$. At $t = 1$ only one line starts at 0.5, so its speed is not a mean: $0.5 - 1 = -0.5$. One step gives $0.5 + 0.5 = 1$. **One step, and we are at a data point.**

The student never sees real data in this training. It copies the teacher, with all its mistakes. And with many dimensions, one round makes walks straighter, not perfectly straight.

### Learn the jump

Keep the curved walk, but predict where it goes. Let $u(x, t, r)$ be the **average speed** from time $t$ down to $r$. Then one step $x - (t-r)\,u$ lands exactly.

*By hand.* The two steps from above had the speeds $0.5$ and $-0.424$, for half the time each. The average is $0.038$. One jump gives $0.5 - 0.038 = 0.462$, where the two steps landed. So a student that learns averages of two teacher steps needs half the steps. Repeat this, and you have [progressive distillation](https://arxiv.org/abs/2202.00512). [Consistency models](https://arxiv.org/abs/2303.01469) always predict the end of the walk, and train neighbouring points of one walk to agree. [MeanFlow](https://arxiv.org/abs/2505.13447) (2025) derives a rule between average speed and present speed, and can train without a teacher.

### Match the crowd, not the walk

Copying each walk is stricter than needed. We only want pictures that look like the teacher's as a group. [Distribution matching distillation](https://arxiv.org/abs/2311.18828) keeps two noise guessers: one knows real pictures, the other is trained all the time on the student's pictures. Noise a student picture and ask both. The difference says which way is "more real and less like the student", and the student moves there. [Its second version](https://arxiv.org/abs/2405.14867) adds a discriminator, as in the GAN of lesson 5.37. It compares the student with *real* pictures, so the student is no longer bound to every mistake of its teacher.

**What it costs.** The authors of that second version report slightly less variety than the teacher. That fits: a student that never draws a rare picture is hardly punished. Always count variety after distillation.

### Using one

The guidance can be learned in too, so the second pass disappears. [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (January 2026, Apache 2.0) is a distilled flow transformer. Its page draws in 4 steps:

```python
image = pipe(prompt=prompt, height=1024, width=1024, guidance_scale=1.0,
             num_inference_steps=4, generator=generator).images[0]
```

That is 4 network runs in place of 100. The price is a lost knob: with guidance baked in, turning up the scale no longer does what lesson 5.38 taught.

> Run it yourself: `uv pip install -U diffusers transformers accelerate`, then `python code/few_step_lab.py pictures "a red boot on wet stone"`. It needs an NVIDIA card. The model page speaks of about 13 GB of its memory.

It draws the same four starts with 1, 2 and 4 steps. Look at small parts first, such as eyelets.

## 4. Control, repair, edit

"A shoe on a beach" leaves nearly everything open. Choose the tool by what must stay fixed.

| What must stay | Method | How it works |
|---|---|---|
| Rough layout and colours | start late ([SDEdit](https://arxiv.org/abs/2108.01073)) | Noise your picture to $t = 0.6$, not 1, and walk from there. A larger $t$ gives more freedom |
| Everything outside a mask | inpainting | see below |
| Pose, edges or depth | [ControlNet](https://arxiv.org/abs/2302.05543) | A trained copy of part of the network reads the edge map and adds to the frozen original |
| A style or a character | [LoRA](../../07-llm-applications/advanced/30-lora.md) | Small added matrices, trained on your pictures |
| "This shoe, but on a beach" | editing models | The source picture becomes extra tokens |

**ControlNet has a neat safe start.** The copy is joined through convolutions whose weights are all 0. At first it adds nothing, so the good model stays good. Can a zero weight learn? Yes: its slope is input times error, and the input is not 0.

**Inpainting without extra training.** At each step, keep the model's answer inside the mask. Outside, put back the original at the current noise level:

```python
return mask * x + (1 - mask) * mix(original, noise, t)
```

Two traps. The new part and the old part may not fit together, because the old part never reacts to the new one. [RePaint](https://arxiv.org/abs/2201.09865) helps by adding noise again and repeating steps. Models trained with the mask as an input do better. And in latent space one cell covers 8 x 8 pixels, so the "unchanged" part still goes through the decoder. Paste the original pixels back at the end.

**Editing by instruction.** [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742) puts the tokens of the source picture in the same row as the new ones. *By hand:* $4{,}096 + 4{,}096 = 8{,}192$ tokens, so 4 times the pairs. Attention can copy details from the source. Nothing *forces* it to. So check: compare the pixels that should not have changed, and compare the product with its photo. After many edits in a row, small changes add up, so edit from the original each time.

## 5. Pictures as a row of words

Language models write one token after another. Can pictures work like this?

[Pixel by pixel](https://arxiv.org/abs/1601.06759) it works, but a picture of 256 x 256 has 65,536 places, one after the other. So first make "words". A [VQ autoencoder](https://arxiv.org/abs/1711.00937) has a **codebook**, a list of learned vectors, and replaces each latent cell by the nearest one. *By hand:* with the codebook $(0,0), (1,0), (0,1)$, the cell $(0.8, 0.3)$ has squared distances 0.73, 0.13 and 1.13. It becomes number 1, counting from 0. A picture is now a row of whole numbers, and [a transformer can write it](https://arxiv.org/abs/2012.09841).

The price is detail. With 1,024 codes, each token carries at most 10 bits. A grid of 16 x 16 tokens holds $256\times10 = 2{,}560$ bits, or 320 bytes for the whole picture.

Later work attacks both problems. [MaskGIT](https://arxiv.org/abs/2202.04200) fills in many tokens at once. [VAR](https://arxiv.org/abs/2404.02905) writes a tiny picture first, then larger ones. [Another line](https://arxiv.org/abs/2406.11838) drops the codebook and uses a small diffusion model for each token.

Why bother? **One model for text and pictures.** It can read a long instruction, look at a picture, reason, then draw. OpenAI's [system card for 4o image generation](https://cdn.openai.com/11998be9-5319-4302-bfbf-1167e093f1fb/Native_Image_Generation_System_Card.pdf) calls it an autoregressive model inside ChatGPT, unlike the diffusion model DALL·E. The open [HunyuanImage 3.0](https://arxiv.org/abs/2509.23951) mixes both: text is written token by token, and the picture is made by diffusion inside the same network.

## 6. Video

The simple method: draw 80 pictures with the same prompt. Played in a row, the shoe changes in every frame, because each frame made its own random choices. The frames must be drawn **together**.

So noise a whole block of video and let all tokens look at each other, across space and time.

**By hand.** Take 81 frames of 480 x 832, about 5 seconds at 16 frames per second. The autoencoder of the open model [Wan](https://arxiv.org/abs/2503.20314) shrinks time by 4 and each side by 8. It keeps the first frame alone, so a single picture is also a valid video:

- time: $1 + 80/4 = 21$
- space: 60 x 104, and with patches of 2 x 2, 30 x 52
- tokens: $21\times30\times52 = 32{,}760$

That is 8 times the tokens of our 1024 x 1024 picture, and $8^2 = 64$ times the pairs in attention. This one square explains why clips are short, why resolution is low before a second model enlarges it, and why few-step students matter even more here.

**Longer clips.** Draw the next part from the last frames, and small errors feed on themselves. Colours drift, faces change. In training the model saw real past frames, in use it sees its own. [Self Forcing](https://arxiv.org/abs/2506.08009) trains on the model's own past for this reason.

**Sound.** Newer open models such as [LTX-2](https://arxiv.org/abs/2601.03233) draw video and audio together, in two streams that look at each other.

**A video that looks right is not a simulation.** The loss asks for likely pixels. Nothing in it keeps a glass from filling itself. Lesson [5.42](42-world-models-and-robots.md) takes up what such models can and cannot predict.

## 7. How to score a generator

**FID alone is not enough.** You know from lesson 5.37 that it compares two clouds with a mean and a covariance. [A study](https://arxiv.org/abs/2401.09603) found cases where it disagrees with people and changes with the number of samples. It also never looks at the prompt.

**Does it follow the prompt?** Break the prompt into questions. "Two red cups left of a bowl" gives: two cups? red? left of the bowl? [GenEval](https://arxiv.org/abs/2310.11513) answers them with an object detector. But judges age. [Its successor](https://arxiv.org/abs/2512.16853) reports that GenEval had drifted from human judgement by as much as 17.7% for current models. When models get better than the judge, the score measures the judge.

**Which do people like?** Show two pictures for the same prompt, in random order, without names. Learned preference scores copy such votes, and they can be gamed by glossy pictures if you train on them.

**Your own test,** in half a day:

1. Write 50 prompts from your real use, with yes/no questions for each. Freeze them.
2. Draw 4 pictures per prompt, with fixed seeds, for each model. Never pick the best.
3. Two people answer the questions blind. Give a range over *prompts*, because 4 pictures of one prompt are not independent ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).
4. Note variety separately: are the 4 pictures of one prompt different?
5. Note time and price per *usable* picture. With 30% usable, each one costs 3.3 drawings.

For video, score motion apart from looks. [VBench](https://arxiv.org/abs/2311.17982) uses 16 separate scores. One reason is easy to see: a still picture has no flicker at all.

## 8. Marking what was made

Three methods, and each fails alone.

- **Signed notes in the file.** [C2PA](https://spec.c2pa.org/specifications/specifications/2.2/explainer/Explainer.html) attaches a signed record of how a file was made. Its own explainer says that the record can be removed.
- **Invisible watermarks** in the pixels, such as [SynthID](https://arxiv.org/abs/2510.09263), are built to survive common changes. [Research](https://arxiv.org/abs/2306.01953) shows that pixel-level marks can be removed by adding noise and redrawing.
- **Detectors** guess from the look. *By hand:* of 10,000 photos, 500 are generated. A detector finds 90% of them, 450, and wrongly flags 2% of the 9,500 real ones, 190. Of 640 flagged photos, 30% are real.

So a mark can show that something *was* generated. **A missing mark proves nothing.** Never accuse a person on a detector's word.

In the EU, Article 50 of the AI Act asks providers for machine-readable marks and some users for visible labels, from 2 August 2026. Systems that were already on the market had until 2 December 2026, says the [Commission's page](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content) (checked 2026-12-23). This is not legal advice. Whatever the law: no real person's face or voice without their consent, and no generated product picture that promises what the customer will not get.

## 9. Lab: how few steps?

We use the eight spots of lesson 5.37, where the truth is known.

**What is compared.** A flow teacher, and two students that start from its weights: *fixed pairs* (reflow) and *average speed* (jumps learned on the teacher's recorded walks). Each draws with 1, 2, 4 and 50 steps, from the same noise, for three seeds.

**Keeping it honest.** The students get extra training. Perhaps any extra training helps? So a fourth model is the teacher trained for the same number of further updates. The two scores come from lesson 5.37: *close* is quality, *least visited* is variety, ideally near 0.125.

> Run it yourself: `python code/few_step_lab.py points --quick` to see that it works, then `python code/few_step_lab.py points`. It runs on a CPU.

| You see | It means |
|---|---|
| Teacher poor at 1 step, good at 50 | the curved walk of section 1 |
| The longer trained teacher also poor at 1 step | more training does not straighten the walk |
| A student at 1 step near the teacher at 50 | distillation worked. It can hardly be better, since the teacher made its data |
| Close high, least visited lower than the teacher | the student lost variety |
| Points between the spots | a smooth network cannot jump between two ends. Nearby starts must go to different spots |
| Teacher poor at 50 steps | stop. Fix the teacher first |

This toy shows the mechanism, not how good a picture model will be.

## Exercises

**1. By hand.** $x_0 = -1$, $\epsilon = 0.6$, $t = 0.25$. Find $x_t$ and the target speed. Walk to $t = 0$. (Answer: $-0.75 + 0.15 = -0.6$. The speed is 1.6. $-0.6 - 0.25\times1.6 = -1$.)

**2. By hand.** In the two-point world, where does the perfect speed point at $x = 0$, $t = 0.5$? What does this mean? (Answer: $\hat x_0 = 0$, so the speed is 0. The walk stands on the ridge between two ends. Real starts are never exactly there.)

**3. By hand.** How many tokens has a video of 121 frames at 720 x 1280 with Wan's numbers? How many times the pairs of the example in section 6? (Answer: $31\times45\times80 = 111{,}600$. Then $(111{,}600/32{,}760)^2 = 11.6$.)

**4. Think.** A colleague shows eight great pictures from a 4-step model. Name three questions. (Answer: how many were drawn to get eight? How different are several pictures for one prompt? Were the prompts chosen before or after?)

**5. Harder.** In `points`, give the student only 1,000 pairs in place of 50,000. Which score should suffer, and why? Test it with three seeds.

## Check yourself

<details>
<summary>Training lines are straight. Why is one step not enough?</summary>

Many lines cross at one place, and the network learns their mean speed. The mean changes along the way, so the walk bends. From pure noise, one step lands on the mean of the data.
</details>

<details>
<summary>What does reflow change?</summary>

Only the pairs. Each noise is paired with the end that the teacher's walk reaches, so far fewer lines cross. In our world of two points, none do.
</details>

<details>
<summary>A photo carries no watermark. Is it real?</summary>

Unknown. The maker may not mark, or the mark was lost.
</details>

## Summary

- Flow matching learns the mean speed of all lines through a place. It is the same family as diffusion.
- A diffusion transformer works on latent patches. Its cost grows with the square of the tokens, and video has many.
- Few steps come from straighter walks, learned jumps, or matching the teacher's crowd. Check variety afterwards.
- Choose control by what must stay fixed, then measure whether it did.
- Test with your own frozen prompts, blind, without picking the best.

**Next: [5.40 Networks on Graphs](40-networks-on-graphs.md).** Pictures are neat grids. Next come friendships, molecules and roads, where each point has a different number of neighbours. If you came only for vision, you may go straight to lesson 5.43.

## Further reading

- Lipman and others, [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747) (2022). Section 3 has the proof behind the crowd picture.
- Esser and others, [*Scaling Rectified Flow Transformers*](https://arxiv.org/abs/2403.03206) (2024).
