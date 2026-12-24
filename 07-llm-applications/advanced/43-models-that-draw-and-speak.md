# 7.43 Models That See, Draw and Speak

The returns desk of a lamp shop wants a new assistant. A customer sends a photo of a broken lamp and a voice message. The assistant should look at the photo, say out loud what is wrong, and draw a label for the parcel, with an arrow to the broken part.

Today that is a chain of four models: one hears, one looks and thinks, one draws, one speaks. Can a single model do it all, and what is lost?

A model from lesson 7.23 takes pictures in, but only text comes out. This lesson opens the other end.

By the end you will be able to:

- explain how a transformer can draw with a list of picture codes, and count what the list throws away
- say why reading and drawing want different encoders
- build the attention mask for a row that mixes text and pictures
- take a speaking model apart, and find the place where you can still check its words
- choose between a chain and one model, with tests for each part

**You need:** lessons [7.23](../intermediate/23-inside-a-vlm.md), [7.24](../intermediate/24-speech.md) and [7.42](42-comparing-vlms.md). Helpful: [5.38](../../05-deep-learning-vision-rl/advanced/38-diffusion.md) on diffusion and [5.41](../../05-deep-learning-vision-rl/advanced/41-image-and-video-generation.md) on flow matching. **Time:** about 2 hours.

The lab is [`code/any_to_any_lab.py`](../code/any_to_any_lab.py). It needs only NumPy and downloads nothing. It works on toy drawings, not on a real model. All papers and model cards were read on 25 December 2026.

## 1. The chain, and what it loses

The chain for the returns desk:

1. **Speech to text** writes down what the customer said.
2. A **VLM** reads that text and the photo, and writes an answer.
3. A **picture generator** gets a sentence from the VLM and draws.
4. **Text to speech** reads the answer aloud.

Look at what passes between the parts: always text. Two things do not fit into it.

**The tone.** "Great, it broke again" can be a joke or a complaint. After step 1 the two look the same.

**The look of the lamp.** The VLM saw a brass foot, a green glass shade and a crack on the left. It passes on "a desk lamp with a cracked shade". The generator never saw the photo, so it draws *a* lamp, not *this* lamp.

But text between the parts is also a gift. You can log it, read it and test it. If the speech recogniser fails on names, you replace it and leave the rest alone. Every step towards one model wins back something that text loses, and takes away a place where you can look.

## 2. A picture as a row of codes

A language model does one thing: it chooses the next token from a fixed list. A pixel colour is not on that list. So the first idea is simple: **make a list for pictures too.**

You know the tool from the sound codec in lesson 7.24. It has three parts:

1. An **encoder** turns each small square of the picture into a vector.
2. A **codebook**, a learned list of vectors, replaces it with the number of the nearest entry. That number is the **code**.
3. A **decoder** turns the entries back into pixels.

Now a picture is a row of whole numbers, and the model can write it like a sentence: 576 or 1,024 choices, one after the other.

[Chameleon](https://arxiv.org/abs/2405.09818) (May 2024) works like this. It turns 512 x 512 pixels into 1,024 tokens from a list of 8,192. These 8,192 are simply part of its vocabulary of 65,536, next to the pieces of words. One transformer reads and writes both, in any order.

### By hand: how much survives?

[Janus-Pro](https://arxiv.org/abs/2501.17811) (January 2025) draws pictures of 384 x 384 pixels, with one code for 16 x 16 pixels.

- Tokens: $384 / 16 = 24$ on each side, so $24 \times 24 = 576$.
- The list has 16,384 entries. That is $2^{14}$, so one code carries at most 14 bits.
- The whole picture: $576 \times 14 = 8{,}064$ bits, about 1 kilobyte.
- The raw picture has 24 bits for each pixel: $384 \times 384 \times 24 = 3{,}538{,}944$ bits.

That is 439 times more. The decoder fills the gap with what usually belongs there. For grass this is fine. For the seventh digit of an order number it is a guess.

### Which shape dies first?

Take squares of 2 x 2 pixels, written as four numbers, and a codebook with only two entries: empty $(0, 0, 0, 0)$ and full $(1, 1, 1, 1)$.

| Square | Distance to empty | Distance to full | Code |
|---|---|---|---|
| edge of a block $(1, 1, 1, 0)$ | 3 | 1 | full |
| dot of a thin line $(0, 1, 0, 0)$ | 1 | 3 | empty |

(The distances are squared.) The block grows by one pixel, and nobody minds. The line is gone. Thin strokes cover few pixels, so losing them costs little in the distance. Letters are made of thin strokes.

> Run it yourself: `python code/any_to_any_lab.py codes`

The script draws a block and a thin line, learns codebooks of 4, 16 and 64 entries, and rebuilds drawings that were not used for learning. It gives the share of the pixels that come back, for block and line apart. Look for the size at which the line is still broken while the block is already good.

The Chameleon authors name this as a core weakness: their codes rebuild pictures with a lot of text badly, and this limits the model on tasks that need heavy text reading.

So a model that *reads* through such codes has lost much of the small print before it starts. To read documents you need neither these codes nor the method of section 4.

## 3. Reading and drawing want different eyes

"Is the shade broken?" needs **meaning**. It does not matter whether the crack is 200 or 210 pixels long. To draw the lamp again you need the opposite: every edge, colour and shadow, and no opinion about whether it is broken.

An encoder such as SigLIP was trained to match pictures with captions, so it keeps what a caption would mention. A codebook encoder was trained to rebuild the picture, so it keeps what the pixels need. Use one of them for both jobs, and one job suffers.

Janus-Pro takes the direct way out: **two encoders for one transformer.**

- **To read:** SigLIP, with pictures of 384 x 384. A small network of two layers, the *understanding adaptor*, brings its vectors to the size of the language model. This is the projector from lesson 7.23.
- **To draw:** the codebook encoder of section 2. A second adaptor of two layers turns the entry of each code into a vector for the language model.
- **To write:** the usual head chooses words. A second, new head chooses among the 16,384 picture codes.

![Janus-Pro: an understanding encoder and a generation encoder feed one transformer, which writes text or picture codes.](../images/janus-pro-figure-3.png)

<sub>Picture: [Figure 3](https://arxiv.org/abs/2501.17811) by Chen et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

Two ways in and two ways out, one transformer between them.

"Und." and "Gen." stand for understanding and generation. Read the left half first: picture and question go in, an answer comes out. The right half is drawing. The instruction goes in as text, and the transformer writes 576 picture codes, one after the other. The box "Gen. Encoder" at the bottom right shows training, where the codes of a real picture go in. When the model draws for you, there is no picture yet. Each code that it has just written goes back in, as in any language model. At the end the image decoder turns all codes into pixels.

Two limits are stated by the authors themselves. Reading at 384 x 384 is weak for small text. And drawn pictures lack fine detail, for example in small faces, because of the low resolution and the losses of the codebook.

## 4. Drawing without a list

The codebook is the bottleneck. Can we drop it?

Then each picture token is no longer a choice from a list but a vector of real numbers. A softmax cannot choose among those. But course 5 has a method that makes real numbers: start with noise and remove it in steps ([5.38](../../05-deep-learning-vision-rl/advanced/38-diffusion.md)).

[Transfusion](https://arxiv.org/abs/2408.11039) (August 2024) does both in **one** transformer. For text it predicts the next token. For pictures it uses diffusion. Each kind of token has its own loss, and the two are added.

**What a token can hold now.** [BAGEL](https://arxiv.org/abs/2505.14683) (May 2025) draws in the small space of an autoencoder: 8 times smaller on each side, 16 numbers at each place. Blocks of 2 x 2 places become one token. So one token covers $8 \times 2 = 16$ pixels on each side, the same as in Janus-Pro. But it stands for $2 \times 2 \times 16 = 64$ real numbers, not for one code of 14 bits.

The work is different too. With codes, the model takes 576 steps, and each step adds one token. With diffusion, every step works on *all* tokens of the picture, and the number of steps is a setting.

### Two experts, one row

BAGEL goes one step further than Janus-Pro. Not only the encoders are double. The transformer itself consists of two **experts**, each with its own weights: one for text and for reading pictures, one for drawing. Both work on the same row, and in every layer they share the attention.

![BAGEL: two experts with their own weights share one self-attention. The left one predicts text, the right one predicts how to remove noise from a picture.](../images/bagel-figure-2.png)

<sub>Picture: [Figure 2](https://arxiv.org/abs/2505.14683) by Deng et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

Only the long bar in the middle is shared; everything above and below it exists twice.

Go through it from the bottom:

1. **Three ways in.** Text goes through the tokenizer. A photo to be read goes through the "Und Encoder", which started from SigLIP 2. A picture to be drawn goes through the "Gen Encoder", an autoencoder taken from FLUX that stayed frozen in training.
2. **QKV** are the matrices that make queries, keys and values. Each expert has its own.
3. **The shared bar.** All tokens of the row meet here. A token of the drawing can look directly at the tokens of the photo and of the question. No sentence stands between them. This is what the chain in section 1 could not do.
4. **FFN** is the MLP, again one for each expert.
5. **Two ways out.** On the left the next word. On the right "velocity prediction": the speed of flow matching (lesson [5.41](../../05-deep-learning-vision-rl/advanced/41-image-and-video-generation.md)).

In a mixture of experts, a router chooses for each token. Here the kind of token decides: a drawing token always goes to the drawing expert.

### By hand: who may look at whom?

A language model uses a causal mask: each token sees itself and what came before. Is this right for a picture? Text has a first word. A picture has no first pixel. While noise is removed, the left half of the lamp should know what the right half is becoming.

So the rule for a mixed row is:

- everybody may look back
- tokens of the **same picture** may also look forward, at each other

The row: 2 words, a picture of 3 tokens, 1 word.

| May look at | w1 | w2 | p1 | p2 | p3 | w3 | Sum |
|---|---|---|---|---|---|---|---|
| **w1** | x | | | | | | 1 |
| **w2** | x | x | | | | | 2 |
| **p1** | x | x | x | x | x | | 5 |
| **p2** | x | x | x | x | x | | 5 |
| **p3** | x | x | x | x | x | | 5 |
| **w3** | x | x | x | x | x | x | 6 |

Together 24 allowed pairs. A plain causal mask has $1 + 2 + 3 + 4 + 5 + 6 = 21$. The three extra pairs are p1 to p2, p1 to p3 and p2 to p3.

In code it is the usual triangle plus one filled square for each picture:

```python
mask = np.tril(np.ones((n, n), bool))      # everybody looks back
mask[start:end, start:end] = True          # tokens of one picture see each other
```

> Run it yourself: `python code/any_to_any_lab.py mask`

Compare the rows of the picture with the rows of the text. The Transfusion authors tested both masks and report that the plain causal one hurt their pictures.

One detail matters when the row goes on after a drawing. Later tokens must not learn from a noisy picture. In BAGEL they look at the clean version of a finished picture, never at the noisy one.

### Do we need the encoders at all?

Lesson [7.42](42-comparing-vlms.md) showed models that read without an encoder. The same step exists for drawing. [Tuna-2](https://arxiv.org/abs/2604.24763) (April 2026) drops both the reading encoder and the autoencoder. Simple patch layers feed the pixels to one transformer, which reads and draws.

Its authors compared it with a version that keeps the reading encoder. The one *with* the encoder learned faster early on. After enough training, the one *without* was better at reading, above all where fine detail counts. At drawing, the one *with* the encoder stayed ahead during pretraining, and the two were almost equal only after the last fine-tuning. This is one team's result on its own models: the encoder was a head start, not a necessity.

## 5. A voice while it thinks

A sound codec already gives codes (7.24), so a model can write speech. But it should not wait until its text is finished, or the customer listens to silence.

[Qwen3-Omni](https://arxiv.org/abs/2509.17765) (September 2025) splits the work. Four parts matter here:

1. The **Thinker** is a language model that reads text, sound and pictures, with an encoder for sound and one for pictures. It writes the answer as text.
2. The **Talker** is a second, smaller transformer (3 billion parameters against 30). It writes sound codes, frame by frame: for each frame only the code from the *first* codebook.
3. A **small network** adds the codes of the remaining codebooks for this frame. As in 7.24, each codebook describes what the earlier ones left over.
4. A **ConvNet** turns the codes of the frame into a wave. It looks only at the past, so it never has to wait for later frames.

![Qwen3-Omni: sound, picture and text enter the Thinker, which writes text. The Talker gets this text and the Thinker's vectors for sound and picture, and its codes become a voice.](../images/thinker-talker.svg)

The Thinker decides what to say, the Talker decides how it sounds.

### Two roads to the Talker

Follow the two arrows between the blue boxes.

**The upper one is text.** In the version before, Qwen2.5-Omni, the Talker also got the Thinker's inner vectors for its text. Now it gets only the text tokens. The report gives the reason: for text, the tokens and the vectors say practically the same.

**The lower one is not text.** For sound and pictures, the Talker still gets vectors from inside the Thinker. Here the words are not enough. If the assistant translates a speaker, the voice and the melody of the original are in these vectors and nowhere in the text.

This split has a practical gain. All words pass through one place as plain text, before anybody hears them. A filter can check them there, a rule can replace a wrong price, a search tool can add a fact. The report names these uses. So you get back one of the places to look from section 1.

But the check has a price. A filter that needs the full sentence makes the customer wait for the full sentence.

### By hand: how fast must the Talker be?

The codec has 12.5 frames per second, so one frame is $1 / 12.5 = 0.08$ seconds, or 80 ms.

- An answer of 8 seconds needs $8 \times 12.5 = 100$ steps of the Talker.
- To speak without gaps, a step, with the small network and the ConvNet, must take less than 80 ms on average.
- The sound can start after the **first** frame, not after the hundredth.

The report states 234 ms as the theoretical time to the first piece of sound, without earlier conversation. Yours includes the network, the queue and your filter.

A small open model to look at is [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) (October 2026, 2.2 billion parameters). It takes text, pictures, video and sound, and answers in text and speech. It does not draw. So for any "omni" model, ask what goes in and what comes out.

## 6. Chain or one model?

| | Chain of four | One model |
|---|---|---|
| Tone and look | lost at each hand-over, unless you pass the photo on | can be kept inside the model |
| Delay | parts wait for each other, but each can stream | can start with the first frame |
| Cost | four models to run, each can be small | one large model, also for easy requests |
| Testing | each hand-over is text that you can score | you see only the ends, and the text in the middle if the design has it |
| Replacing a part | one at a time | all or nothing, and every old test must be repeated |
| Licences | four to read | one, but it covers every direction |

On licences: read the card of the exact model. BAGEL's card says Apache 2.0. LFM3-Omni-2B comes under a licence of its own.

"Can be kept" is not "is used". Lesson 7.24 linked two studies from 2026. One found that in most common uses, speech language models behave like an expensive chain. The other found that they mostly believe the words when the words and the voice disagree.

**So test the one thing that you would pay for.** Collect clips from people who agreed, in which the same words are said calmly and angrily. Give both systems the same clips. Let people who do not know which system answered say whether the answer fits the tone. Use the paired tests from [7.5](../beginner/05-build-the-test-first.md).

- *One model is clearly better.* The tone gets through. Now compare delay and cost.
- *Both are about equal.* Stay with the chain. You can inspect it.
- *One model is better on tone but wrong more often on facts.* Look for a design with text in the middle, and put your check there.

**For the returns desk** a mixed answer is sensible. Speech and sight can go into one model if the test says so. The label should not be drawn by a model at all. It has an address, an order number and an arrow. Let the VLM return the place of the damage as a box ([7.41](41-other-vlm-designs.md)), and let twenty lines of code draw the arrow and print the number.

## 7. Where it breaks

**Text in drawn pictures.** Letters can look right from far away and be wrong up close (section 2). Print text with code, on top of the picture.

**A part that was not in the photo.** Ask for "the same lamp from the other side", and the model draws a back that it never saw. It is a likely back, not the true one. Never use a drawn picture as evidence for a claim, and store it apart from real photos, with a mark that it was made.

**Speech that says more than the text.** The Talker is a model too. It can repeat a word, skip one, or sound cheerful about bad news. A filter on the text does not hear this. Transcribe a sample of the spoken answers and compare them with the text.

**One score for everything.** A good score for reading says nothing about drawing. They use different encoders, sometimes different weights. Test each direction that you use.

## Exercises

**1. Codes.** A tokenizer uses one code for 16 x 16 pixels and a list of 8,192 entries. How many tokens and how many bits does a picture of 256 x 256 have? (Answer: $16 \times 16 = 256$ tokens. $8{,}192 = 2^{13}$, so $256 \times 13 = 3{,}328$ bits.)

**2. A mask.** The row is a picture of two tokens, then two words. How many pairs are allowed? (Answer: $2 + 2 + 3 + 4 = 11$. A plain causal mask has 10.)

**3. The Talker.** How many steps does an answer of 20 seconds need at 12.5 frames per second? (Answer: 250.)

**4. Think.** A drawn spare part has one screw too many. Which test would have caught it? (Answer: write down for each request which parts must be there and how many. Then have the parts counted on many drawings, by a person who does not know which model drew them. A score for beauty would not have caught it.)

**5. Two pictures.** Two finished pictures follow each other in one row. May the second look at the first? And the first at the second? (Answer: the second may, because the first comes earlier. The first may not. Looking forward is allowed only inside the same picture.)

## Check yourself

<details>
<summary>Why can a language model write picture codes, but not pixels from an autoencoder's space?</summary>

It chooses from a list. Codes are a list. The numbers in an autoencoder's space are not, so the model needs another way to make them, such as removing noise in steps.
</details>

<details>
<summary>What do BAGEL's two experts share, and why is this better than passing on a sentence?</summary>

They share the attention in every layer. So a token of the drawing can look at the photo itself and not only at a description of it.
</details>

## Summary

- A chain passes text from part to part. It loses tone and look, but every hand-over can be tested.
- A codebook makes a picture a row of codes that a language model can write. Janus-Pro keeps 576 codes, about 1 kilobyte. Thin strokes and letters suffer first.
- Reading needs meaning, drawing needs edges. Janus-Pro uses two encoders, BAGEL also two sets of weights with shared attention.
- Without a list, pictures are made by removing noise. Tokens of one picture may then look at each other in both directions.
- In Qwen3-Omni the Thinker writes text and the Talker speaks it, 12.5 frames a second. Between them is a place to check the words.
- Start with the chain. Change to one model for a gain that you have tested.

**Next: [7.44 Fine-Tuning a VLM: Which Part Should Learn?](44-fine-tuning-a-vlm.md)** What if the model reads the page well enough, but keeps getting your fields wrong? We train a small VLM on receipts, and ask which part of it should learn.

## Further reading

- Chameleon Team, [*Chameleon: Mixed-Modal Early-Fusion Foundation Models*](https://arxiv.org/abs/2405.09818) (2024). One list of tokens for text and pictures.
- Zhou et al., [*Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model*](https://arxiv.org/abs/2408.11039) (2024). Figure 4 shows the mask that you worked out by hand.
- Qwen Team, [*Qwen3-Omni Technical Report*](https://arxiv.org/abs/2509.17765) (2025). Section 2 explains Thinker and Talker.
