# 7.24 Speech: Sound to Text and Back

A shop leaves a voice message for its supplier: "Send fifteen boxes to dock four." The program writes "Send fifty boxes to dock four." Five of the six words are right. No error was raised, and 35 boxes too many are on their way.

By the end of this lesson you will be able to:

- turn sound into a table that a model can read, and explain each step
- work out by hand how CTC connects sound and letters
- choose between a CTC model, an encoder-decoder and a speech language model
- score a transcript, and catch text that nobody said
- explain how a computer speaks, what an audio token is, and what you need before you copy a voice

**You need:** lessons [7.5](../beginner/05-build-the-test-first.md) and [7.23](23-inside-a-vlm.md). We explain cross-attention in section 5. **Time:** about 3 hours with the lab.

This lesson is about the models. A product that listens and answers in real time is lesson [8.30](../../08-ai-agents-security/advanced/30-voice-agents.md).

The lab is [`code/speech_lab.py`](../code/speech_lab.py). Its toy parts were checked on small inputs. The part with a real model has not been run yet, so there are no measured results here.

```bash
uv pip install numpy torch transformers
python code/speech_lab.py sound
```

## 1. Sound is a long list of numbers

Sound is air pressure that goes up and down. A microphone measures it many times per second. Each measurement is a **sample**, and the number per second is the **sampling rate**, in hertz (Hz). Speech models often use 16,000 Hz. With 2 bytes per sample, one second is 32,000 bytes.

**How many samples are enough?** You need more than two for each cycle of a wave. At 8,000 samples per second, tones above 4,000 Hz come back as something else. A tone of 5,000 Hz gives the same samples as one of $8{,}000 - 5{,}000 = 3{,}000$ Hz, turned upside down. This is called **aliasing**. So the high tones must be removed *before* sampling. And converting a recording from 8,000 Hz to 16,000 does not bring the lost tones back.

### The simple method failing

Why not store one recording for each word and compare new sound with it, sample by sample?

Take a pure tone of 500 Hz. One cycle lasts 2 milliseconds (ms). Now play the same tone 1 ms later. That is half a cycle, so every sample has the opposite sign. If you compare the two with a cosine, as in lesson 7.7, you get **-1**. The ear hears the same sound.

## 2. Which tones are in it?

We need to know which tones are present, not where in the wave we are. So multiply the piece by a wave of one tone and add up. If the two swing together, the sum is large. If not, the products cancel. We do this with a cosine and a sine, because we do not know where the wave starts. The two sums $c$ and $s$ give the strength $\sqrt{c^2 + s^2}$. For all tones together, this is the **Fourier transform**.

**By hand.** Eight samples at 8,000 Hz: `0, 1, 0, -1, 0, 1, 0, -1`. With eight samples we can ask about steps of $8{,}000 / 8 = 1{,}000$ Hz.

- **2,000 Hz.** The sine at these points is 0, 1, 0, -1, 0, 1, 0, -1. The products add up to $1 + 1 + 1 + 1 = 4$. The cosine is 1, 0, -1, 0, ... and gives 0. Strength: **4**.
- **1,000 Hz.** The sine is 0, 0.71, 1, 0.71, 0, -0.71, -1, -0.71. The products are 0.71, -0.71, -0.71 and 0.71, which add up to 0. The cosine also gives 0. Strength: **0**.

Now shift the piece by one sample: `1, 0, -1, 0, ...`. The sine gives 0 and the cosine gives 4. The strength is **4 again**. Problem solved.

> Run it yourself: `python code/speech_lab.py sound`

In real code, `np.fft.rfft` gives the same numbers much faster.

### Short pieces, one after the other

A sentence changes with every sound. So we cut it into short overlapping pieces, called **frames**, and transform each one. The table of time against tone is a **spectrogram**.

The length of a piece is a trade. $N$ samples at rate $R$ give steps of $R/N$. A piece of 5 ms (80 samples) catches the moment of a "t", but its steps are 200 Hz wide. A piece of 200 ms has steps of 5 Hz, but mixes several sounds. The usual choice is **25 ms**, 400 samples with steps of 40 Hz, and a new piece every 10 ms. Each piece is faded in and out, because a hard cut at the edges adds tones that were never there.

## 3. The mel scale

A spectrogram has the same step everywhere. But we hear the change from 500 to 1,000 Hz much more clearly than the one from 7,000 to 7,500. The **mel scale** stretches the low part and squeezes the high part. A common formula is

$$
m = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)
$$

**By hand:**

- 1,000 Hz: $2595 \times \log_{10}(2.429) = 1{,}000$ mel
- 7,000 Hz: $2595 \times \log_{10}(11) = 2{,}702$ mel
- 8,000 Hz: $2595 \times \log_{10}(12.43) = 2{,}840$ mel

So the first 1,000 Hz get 1,000 mels, and the last 1,000 Hz get only 138.

We now replace the many tone steps with a few **bands**, evenly spaced in mels. Each band is a triangle that collects the energy around its centre. Last, we take the logarithm, because loudness covers a huge range and we hear it in ratios.

```python
pieces = [x[i:i + 400] * shape for i in range(0, len(x) - 399, 160)]
power = np.abs(np.fft.rfft(pieces)) ** 2
table = np.log10(np.maximum(power @ mel_filters(80, 400).T, 1e-10))
```

> Run it yourself: `python code/speech_lab.py mel`

**The count for a real model.** [Whisper](https://arxiv.org/abs/2212.04356) takes 30 seconds: 480,000 samples. With 100 frames per second and 80 bands, the table is $3{,}000 \times 80$. A small convolution with a stride of two halves the frames, so the transformer reads **1,500 vectors**, one for every 20 ms ([source code](https://github.com/openai/whisper/blob/main/whisper/audio.py)). As in 7.23, each patch of the input becomes a vector.

## 4. CTC: which frame belongs to which letter?

"Hi" may take 40 frames. The text has two letters. Nobody has marked which frames belong to the "h".

**CTC** (connectionist temporal classification, [Graves et al., 2006](https://www.cs.toronto.edu/~graves/icml_2006.pdf)) lets the model write one symbol for *every* frame. There is one extra symbol, the **blank**, written `_`, for "nothing new here". Then a fixed rule cleans up:

1. Merge symbols that repeat.
2. Remove the blanks.

`hh_ii` becomes `hi`. For a real double letter there must be a blank between the two: `hel_lo` becomes `hello`, while `hello` becomes `helo`.

Many rows of symbols give the same text. **We add up the probabilities of all of them.** The loss is minus the logarithm of that sum.

### By hand

Three frames, and the model's probabilities for each:

| Symbol | Frame 1 | Frame 2 | Frame 3 |
|---|---|---|---|
| `_` | 0.3 | 0.4 | 0.3 |
| `h` | 0.6 | 0.3 | 0.1 |
| `i` | 0.1 | 0.3 | 0.6 |

Five rows become "hi":

| Row | Product | Probability |
|---|---|---|
| `hhi` | $0.6 \times 0.3 \times 0.6$ | 0.108 |
| `hii` | $0.6 \times 0.3 \times 0.6$ | 0.108 |
| `_hi` | $0.3 \times 0.3 \times 0.6$ | 0.054 |
| `h_i` | $0.6 \times 0.4 \times 0.6$ | 0.144 |
| `hi_` | $0.6 \times 0.3 \times 0.3$ | 0.054 |

The sum is **0.468**, and the loss is $-\ln 0.468 = 0.759$.

For a real sentence the list is far too long. But the routes through the grid below share their steps. So we go column by column and keep one number for each position: the chance of standing there. That is the **forward sum**.

![A grid with three frames and the states blank, h, blank, i, blank. Five routes spell "hi"](../images/ctc-routes.svg)

```python
for p in probs[1:]:
    for j, s in enumerate(states):                      # states: _ h _ i _
        come = row[j] + (row[j - 1] if j >= 1 else 0)   # stay, or move one down
        if j >= 2 and s != blank and s != states[j - 2]:
            come += row[j - 2]                          # skip a blank between two letters
        new[j] = come * p[s]
```

> Run it yourself: `python code/speech_lab.py ctc`

It compares this with the full list and with PyTorch's `ctc_loss`. They must agree.

### Reading out the answer, and a trap

The quick way takes the best symbol of every frame and cleans up. Here that gives `h_i`, so "hi". But take two frames, each with 0.6 for blank and 0.4 for "a". The best row is `__`, with $0.36$, and it means "". The text "a" has three rows: `aa`, `a_` and `_a`, with $0.16 + 0.24 + 0.24 = 0.64$. The quick way misses the more likely text. **Beam search** keeps several texts alive and adds up their rows.

### What CTC is good and bad at

- It can write while it listens, if its encoder does not need to hear the rest first. And it is fast, because each frame is decided without waiting for the others.
- It chooses each symbol from the sound alone, without looking at the letters it has already chosen. Nothing in the output step asks whether "fifteen" or "fifty" fits the sentence.

The **transducer** ([Graves, 2012](https://arxiv.org/abs/1211.3711)) repairs the last point. It adds a small network that reads the text written so far, and still goes through the sound from left to right.

## 5. Encoder and decoder: Whisper

We can also treat it as translation. An encoder reads all 1,500 vectors. A decoder writes text, token by token, and looks at the sound through cross-attention.

In normal attention, each token looks back at the tokens before it, in the same text. In **cross-attention**, it looks at another list. The word being written asks a question (its query), each of the 1,500 sound vectors offers a key and a value, and the word takes a weighted mix of the values. Lesson [7.40](../advanced/40-other-vlm-designs.md) does the sum for pictures.

The decoder is a language model that can hear. So it picks the word that fits the sentence. But **it can write a good sentence without any sound behind it.**

Whisper was trained on 680,000 hours of sound from the internet. It reads fixed windows of 30 seconds, so it is not made for live text.

A third design feeds the sound vectors into a large language model, often through a projector as in 7.23. [Qwen3-ASR](https://arxiv.org/abs/2601.21337) (2026) is one example. (**ASR** is automatic speech recognition.)

The three designs share the sound encoder and differ in what comes after it.

![Three rows from sound to text: CTC, an encoder with a decoder, and an encoder with a language model](../images/three-speech-designs.svg)

Look at what writes the text: a rule that must follow the frames, a small decoder, or a whole language model.

| | CTC or transducer | Encoder-decoder | Encoder plus language model |
|---|---|---|---|
| Speed | highest | lower, one token at a time | lower, and more memory |
| Uses the sentence | little (transducer: more) | yes | most |
| Can invent sentences | hardly, it must follow the frames | yes | yes |
| Take it for | many hours, live captions, small devices | recordings, many languages | hard words that need context |

This matches what the [Open ASR Leaderboard paper](https://arxiv.org/abs/2510.06961) found across 86 systems: a Conformer encoder with a transformer decoder had the best average error, and CTC and transducer types were much faster. (A [Conformer](https://arxiv.org/abs/2005.08100) is a transformer with convolutions inside.)

## 6. Scoring: word error rate

Compare the transcript with the true text and count the cheapest repair:

$$
\text{WER} = \frac{S + D + I}{N}
$$

$S$ words were substituted, $D$ deleted, $I$ inserted, and $N$ is the number of words in the *true* text.

**By hand.** True: "send fifteen boxes to dock four", 6 words.

| Transcript | S | D | I | WER |
|---|---|---|---|---|
| send **fifty** boxes to **the** dock four | 1 | 0 | 1 | $2/6 = 0.33$ |
| **please** send fifteen boxes to **the** dock four | 0 | 0 | 2 | $2/6 = 0.33$ |
| send **15** boxes to dock **4** | 2 | 0 | 0 | $2/6 = 0.33$ |

Three equal scores. The first sends the wrong number of boxes, the second is harmless, and the third is only written differently. So:

1. **Clean both texts in the same way first**: case, punctuation, "15" and "fifteen". Scores with different cleaning rules cannot be compared.
2. **Score the words that matter apart**: quantities, names, order numbers. Was the quantity exactly right? The leaderboard now also [reports a test for such exact entries](https://github.com/huggingface/open_asr_leaderboard) next to WER.
3. **Add errors over all clips, then divide.** Do not average the scores of clips. A one-word clip would weigh as much as a long one (exercise 3).
4. **Look at groups.** A [study from 2020](https://doi.org/10.1073/pnas.1915768117) tested five commercial systems and found an average WER of 0.35 for Black speakers and 0.19 for white speakers. Test the accents, ages and microphones that you will really have.

> Run it yourself: `python code/speech_lab.py wer`

At work, use [`jiwer`](https://github.com/jitsi/jiwer) in place of our function.

## 7. Text that nobody said

Give a decoder ten seconds of silence. It was trained to write text, so it may write some. In [Careless Whisper](https://arxiv.org/abs/2402.08021), with tests from 2023, about 1% of the transcripts contained whole invented phrases or sentences, and 38% of those contained something harmful. It happened more for people whose speech has long pauses.

WER cannot show it: with no true words, it divides by zero. So keep clips without speech in your test set and count something else: **how many of them produced any text?**

What helps:

- **Cut out the silence first.** A small model for **voice activity detection** (VAD) marks where somebody speaks. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) has one built in: `model.transcribe(file, vad_filter=True)`. Set too strictly, it also cuts quiet speech.
- **Use the model's own doubts.** Whisper's [code](https://github.com/openai/whisper/blob/main/whisper/transcribe.py) skips a window if the chance of "no speech" is above 0.6 *and* the average log probability is below -1. It tries again if the text compresses too well, a sign of repetition.
- **Do not pass the last window's text on.** The setting `condition_on_previous_text=False` makes endless repeats less likely.
- **Keep the sound** for important fields, so a person can listen to that second.

## 8. Text to speech

Now the other direction, **TTS**. The classic system, such as [Tacotron 2](https://arxiv.org/abs/1712.05884), works in stages:

1. **Write it as it is spoken.** "Dr. Lee, 4 St. Mark St." needs "doctor", "four", "saint" and "street".
2. **Text to mel table.** A network decides on sounds, how long each lasts, and the melody. One text has many good readings. A model that averages them sounds flat.
3. **Mel table to sound.** The table does not say where each wave starts, so a **vocoder** must invent this. [HiFi-GAN](https://arxiv.org/abs/2010.05646) is a well-known one.

### Audio tokens

A newer way is to turn sound into tokens from a fixed list. Then a language model can write speech. The tool is a **neural codec**: an encoder makes one vector for each short frame, a **codebook** replaces it with the index of the nearest entry, and a decoder turns entries back into sound.

One codebook would need far too many entries, so codecs stack several. Each describes what the earlier ones left over. This is **residual quantisation**.

**By hand**, with one number in place of a vector. We want to store 0.83.

| Codebook | Entries | Left to describe | Nearest | New rest |
|---|---|---|---|---|
| 1 | -1, 0, 1 | 0.83 | 1 | -0.17 |
| 2 | -0.3, 0, 0.3 | -0.17 | -0.3 | 0.13 |
| 3 | -0.1, 0, 0.1 | 0.13 | 0.1 | 0.03 |

The tokens are (third, first, third), and they decode to $1 - 0.3 + 0.1 = 0.8$. Nine stored entries give $3^3 = 27$ combinations.

> Run it yourself: `python code/speech_lab.py codec`

**A real one.** Mimi, the codec of [Moshi](https://arxiv.org/abs/2410.00037), makes 12.5 frames per second, with 8 codebooks of 2,048 entries. An index takes 11 bits, because $2^{11} = 2{,}048$. So:

$$
12.5 \times 8 \times 11 = 1{,}100 \text{ bits per second}
$$

The raw sound has $24{,}000 \times 16 = 384{,}000$, about 350 times more. Still, for the language model it is 100 tokens for each second of sound.

[VALL-E](https://arxiv.org/abs/2301.02111) (2023) used this idea to copy a voice from three seconds of sound. In 2026, [Qwen3-TTS](https://arxiv.org/abs/2601.15621) and [Voxtral TTS](https://arxiv.org/abs/2603.25551) both work with codec tokens and both state three seconds. Check licences: the first is Apache 2.0, the second does not allow commercial use of its weights.

### Testing a voice

- **Send it back.** Transcribe the speech and compute WER against the text. Some errors belong to the recogniser, so compare two voices with the *same* one.
- **A list of hard inputs:** prices, dates, names, "St.", an order number, a single word.
- **People listen** to pairs, without knowing which system is which. Use the paired tests of 7.5.

## 9. One model for everything

To answer a spoken question, you can build a chain: speech to text, a language model, text to speech. The text in the middle loses the tone. "Fine." can be happy or furious.

**Any-to-any** models take text, pictures and sound in and write text and sound out. In [Qwen3-Omni](https://arxiv.org/abs/2509.17765) one part, the Thinker, writes text. A second part, the Talker, reads that text and the Thinker's inner vectors for the sound and pictures it was given, and writes audio tokens. Moshi handles its own voice and the user's as two parallel streams. Lesson [7-NEW-2](../advanced/NEW-2-models-that-draw-and-speak.md) draws the parts of such a model.

Do such models really use the tone? Two studies from 2026 looked. [One](https://arxiv.org/abs/2602.17598) found that in most common uses, speech language models behave like an expensive chain, and that in strong noise they did worse than the chain. [The other](https://arxiv.org/abs/2605.27772) made clips where the words and the voice disagree, and the models mostly believed the words.

So start with the chain, which you can inspect and test in parts. Move to one model if you can show, on your own clips, that tone or speed is worth it.

## 10. Whose voice is it?

You leave more than three seconds of your voice on every voicemail. Rules for your project:

- **Ask first, in writing, for this one use.** "You may record me" does not mean "you may make me say new things". Say what for, how long, and how to withdraw.
- **Check that the person who agrees is the person in the recording.** One [provider](https://developers.openai.com/api/docs/guides/custom-voices) asks for a recording of the speaker reading a consent sentence, and it must match the sample.
- **Say that it is generated.** In the EU, [Article 50 of the AI Act](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) asks for machine-readable marks on synthetic sound and for a notice on deep fakes. Ask a lawyer what applies to you.
- **Never use a voice as a password.** What can be copied so easily proves nothing.

A **watermark** hides a pattern in the sound that a detector can find, for example [AudioSeal](https://arxiv.org/abs/2401.17264). Not finding one does not mean that a recording is real.

## 11. The lab: test a recogniser on your own clips

**The data.** Record about 40 short sentences like those your product will hear, with numbers and names, from people who agreed. Use at least two rooms and several speakers. Write the true text by hand *before* you see any transcript. Save each clip as `01.wav` (16 kHz, one channel) with `01.txt`. Then add clips without speech:

> Run it yourself: `python code/speech_lab.py silence clips`

This writes quiet, hiss and a hum. Add a recording of your empty room, too.

> Run it yourself: `python code/speech_lab.py real clips`

It downloads a small English Whisper model and scores your folder. Then try a larger one with `--model`, on the *same* clips.

**How to read it:**

- *The larger model has a lower WER.* Did the numbers and names get better too? Use a paired range from 7.5, over clips.
- *Both have the same WER.* Read ten errors of each. Your cleaning rules may cause most of them.
- *Text for clips without speech.* Add a VAD step. Then check that quiet speakers did not lose words.
- *One speaker is much worse.* Do not average it away. Collect more speakers like this one before you ship.

## 12. Where it breaks

**The wrong sampling rate.** Read a file of 8,000 Hz as if it had 16,000, and everything is twice as fast and high. Check the rate when you load a file.

**Rare names.** "Oddwell" becomes "odd well". Many tools accept a list of expected words. Test that they do not then hear them everywhere.

**Two people at once.** Finding out who spoke when is a separate task, **diarisation**.

## Exercises

**1. Aliasing.** A machine squeals at 9,000 Hz. You record at 16,000 without a filter. Which tone appears? (Answer: above 8,000 it folds back: $16{,}000 - 9{,}000 = 7{,}000$ Hz.)

**2. CTC.** How many frames does "aa" need at least? With exactly that many frames, which rows spell it? (Answer: three. Only `a_a`.)

**3. Pooled WER.** Clip A has 1 word and 1 error. Clip B has 9 words and no error. What is the average of the two scores, and what is the pooled WER? (Answer: $(1 + 0)/2 = 0.5$, and $1/10 = 0.1$.)

**4. Design.** A clinic wants notes from recorded visits. Many patients pause for a long time. Which failure do you test first? (Answer: invented sentences in the pauses. Test with long pauses, keep the sound next to each sentence, and let the clinician confirm.)

## Check yourself

<details>
<summary>Why do we take the strength of each tone and drop where the wave starts?</summary>

Because the same sound a millisecond later has quite different samples but the same strengths. The price is that a vocoder must invent the missing part later.
</details>

<details>
<summary>A transcript reads perfectly. Is that a good sign?</summary>

Not by itself. A decoder writes fluent text even when it heard nothing. Compare with the sound, above all for numbers and names.
</details>

## Summary

- Sound becomes frames, tone strengths, mel bands and a logarithm. The result is a table, much like a picture.
- CTC adds up all ways to spread letters over frames. It is fast.
- An encoder-decoder uses the sentence too, and can invent text. Test it on silence.
- WER counts all words the same. Score quantities and names apart, and look at each group of speakers.
- Codecs turn sound into tokens, so a language model can speak. Three seconds can be enough to copy a voice, so consent comes first.

**Next: [7.25 Reading Documents: OCR, a VLM, or Both?](25-reading-documents.md)** Back to paper: a VLM against plain OCR on real receipts, and how to catch made-up numbers.

## Further reading

All pages were opened on 23 December 2026.

- Hannun, [*Sequence Modeling with CTC*](https://distill.pub/2017/ctc/) (2017). The best pictures of the forward sum and beam search.
- Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://arxiv.org/abs/2212.04356) (2022). Whisper, with its rules for long recordings.
