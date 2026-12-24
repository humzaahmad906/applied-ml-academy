# 6.23 Encoders: BERT, Labels and Tags

A bank gets 100,000 messages a day, and each must go to one of 77 teams. Another team must find every company name in a pile of contracts. Neither task needs a model that writes. They need a **label** for a text, or a **tag** for each word.

You could ask a large language model. It may invent a 78th team, and you pay for every message. The other choice is a small model that reads the whole text at once and gives one score for each allowed label. That model is an **encoder**, and BERT is the famous one.

By the end you will be able to:

- turn the block of lesson 6.8 into an encoder, and train it by hiding words
- fine-tune an encoder to label texts, without the padding mistake
- tag names in a sentence when the tokenizer cuts words into pieces
- work out entity F1, BLEU and ROUGE by hand, and say what each one misses
- decide between a small encoder and a call to an LLM

**You need:** [lesson 6.8](../beginner/08-transformer-block.md), [lesson 6.10](../beginner/10-training-loop.md), and precision, recall and F1 from [lesson 4.11](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md). **Time:** about 3 hours with the labs.

The code is [`code/encoder_lab.py`](../code/encoder_lab.py). The hand sums and the toy lab were tried on a CPU. The two labs on real data have not been run, so there are no results here.

## 1. Why reading to the left is not enough

Tag the first word in each sentence as a person or a place:

> **Jordan** called me.
> **Jordan** exports oil.

Our causal model computes the vector for "Jordan" before it may see anything else. The two vectors are *identical*, so any tagger on top must give the same answer twice. If both kinds are equally common, it is right half of the time. More training cannot change that. The information is on the right.

The repair is one line. Take the block of lesson 6.8 and remove the causal mask:

| | Decoder (our model so far) | Encoder |
|---|---|---|
| Position 3 of 10 may look at | positions 1 to 3 | all 10 |
| Trained to | predict the next token | restore hidden tokens |
| Gives you | the next token | one vector per token, for labels, tags and search |
| Can keep a KV cache | yes | no, a new token changes all vectors |

### The third family: an encoder and a decoder

What if one text is complete and another must be written, as in translation? Then use both. The encoder reads the whole source once, both ways. The decoder writes the target from left to right.

The decoder looks at the source through **cross-attention**. It is the formula of [lesson 6.6](../beginner/06-attention-by-hand.md), but the queries come from the text being written, and the keys and values from the encoder. By hand: 5 source tokens and 3 written tokens give a $3 \times 5$ table of weights. It needs no causal mask, because the source is complete.

![A decoder looks left, an encoder looks both ways, and an encoder-decoder joins them through cross-attention](../images/three-families.svg)

Only the mask and one extra attention layer separate the three.

**Who uses it?** The [first transformer](https://arxiv.org/abs/1706.03762) of 2017 was one. [T5](https://arxiv.org/abs/1910.10683) (2019) kept the design: [T5-small](https://huggingface.co/google-t5/t5-small/blob/main/config.json) has 6 layers in each half and width 512. Whisper reads sound with its encoder ([lesson 7.24](../../07-llm-applications/intermediate/24-speech.md)). In 2025 Google turned finished Gemma 2 decoders into encoder-decoders, [T5Gemma](https://arxiv.org/abs/2504.06225). [Lesson 6.34](../advanced/34-recurrent-networks.md) shows where the idea came from.

**The price** is two stacks, and the source must be complete before the first word is written. In a chat the text only grows, so a decoder with a cache is simpler. That is one reason why most language models are decoders.

### The mask that stays

Back to the encoder. One mask must stay. Texts in a batch have different lengths, so short ones are filled up with **padding**. Nobody may look at padding:

```python
allowed = real[:, None, None, :].expand(-1, 1, T, T)       # real is False for padding
if self.causal:
    allowed = allowed & torch.ones(T, T, dtype=torch.bool).tril()
```

Test it: the same sentence with six extra padding tokens must give the same outputs.

## 2. Learning by filling gaps

Without the causal mask, "predict the next token" is useless as a task, because each position can see the answer. So we hide it. Lesson 6.10 introduced this as **masked language modelling** and compared the costs. Here is how it is done.

[BERT](https://arxiv.org/abs/1810.04805) chooses 15% of the tokens at random. The loss is the usual cross-entropy, but only at the chosen places. Of those tokens:

- 80% become `[MASK]`
- 10% become a random token
- 10% stay as they are

**By hand,** for 1,000 tokens: 150 are chosen. 120 turn into `[MASK]`, 15 into something random, and 15 stay. So the model is asked 150 questions, and only 1.5% of the text is spoiled by random words.

Why not mask all 150? Because of what comes later. When you label real messages, there is no `[MASK]` anywhere. A model that only ever had to work at `[MASK]` has no reason to give good vectors for visible words. With the 80/10/10 rule, any visible word may be a question, or may be wrong. So every vector must carry the meaning of its place in the sentence.

```python
chosen = torch.rand(ids.shape) < 0.15
targets = ids.masked_fill(~chosen, -100)                    # -100: no loss here
dice = torch.rand(ids.shape)
inputs = ids.masked_fill(chosen & (dice < 0.8), mask_id)
swap = chosen & (dice >= 0.8) & (dice < 0.9)
inputs = torch.where(swap, random_ids, inputs)
```

`-100` is the value that `F.cross_entropy` ignores by default. You will meet it again. In real code, also never choose special tokens or padding.

BERT had a second task: do these two sentences follow each other? [RoBERTa](https://arxiv.org/abs/1907.11692) (2019) dropped it, drew new masks each time a text came back, trained on more text, and beat BERT.

## 3. One label for a text

BERT puts a special token `[CLS]` in front of each text. Its last vector is free to collect whatever the task needs. For 77 classes, multiply this vector by a new matrix and get 77 scores. Then use softmax and cross-entropy, as always.

BERT-base has vectors of 768 numbers. The new part has $768 \times 77 + 77 = 59{,}213$ parameters. The pretrained part has 110 million. **Nearly everything the classifier knows was learned before it saw your first label.** That is why a few thousand examples, sometimes far fewer, can be enough.

We train all of it, but gently. The paper tried learning rates from $2 \times 10^{-5}$ to $5 \times 10^{-5}$, far below what we used to train from zero. A large step would destroy what the model already knows, before the new part has learned anything useful. Warm up, then go down, as in lesson 6.10.

### The padding mistake

Some models average all token vectors instead of using `[CLS]`. Take a text of two tokens, in a batch padded to four. For simplicity each vector is one number:

| Token | real | real | padding | padding |
|---|---|---|---|---|
| Value | 2 | 4 | 0 | 0 |

A plain `.mean()` gives $6/4 = 1.5$. The right answer is $6/2 = 3$. The wrong one depends on the longest text in the batch, so the same message can get another label on another day.

Two more habits, next to macro-F1 for the 77 classes (lesson 4.11):

- **Do not trust the probability yet.** If you send uncertain messages to a person, first check that "0.9" means right nine times in ten ([lesson 4.12](../../04-machine-learning/beginner/12-calibration.md)).
- **Add "none of these".** The softmax shares out 100% among your classes, so a message about the weather still gets a team.

## 4. A tag for each word

Finding names is called **named entity recognition**, NER. Now every token gets a label. A name can be longer than one word, so the labels use the **BIO** scheme: `B-` begins an entity, `I-` is inside it, and `O` is outside.

| Maria | Lopez | visited | Acme | Bank |
|---|---|---|---|---|
| B-PER | I-PER | O | B-ORG | I-ORG |

Why both B and I? Take "flights Berlin Paris". With only "LOC LOC", it could be one place or two. `B-LOC B-LOC` says two.

### Words against pieces

Labels are given per word. The tokenizer cuts words into pieces. An example cut:

![Four words become nine pieces, and only the first piece of each word gets a label](../images/labels-on-pieces.svg)

The usual rule, also used in the BERT paper, is that **the first piece speaks for the word**. All other pieces and the special tokens get `-100`, so the loss skips them:

```python
def align_labels(word_labels, word_ids):
    labels, previous = [], None
    for w in word_ids:                       # [None, 0, 1, 1, 2, 3, 3, 3, None]
        labels.append(-100 if w is None or w == previous else word_labels[w])
        previous = w
    return labels
```

`word_ids` says from which word each piece came. Tokenizers in `transformers` give you this list.

What if you copy the label to every piece? Then "Zenbanq" reads `B-ORG B-ORG B-ORG`, which means three companies. You also count long, rare words three times in the loss.

To use the model, read the prediction at the first piece of each word. One trap is left. If a text is cut at the maximum length, the last words have no prediction at all. **Count them as `O`, so that their entities count as missed.** If you drop them, your score improves by ignoring what the model never read.

### Scoring entities, not tokens

Here is a full sentence with a prediction:

| | Maria | Lopez | visited | Acme | Bank | in | Berlin | , | Munich | and | Paris | . |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | B-PER | I-PER | O | B-ORG | I-ORG | O | B-LOC | O | B-LOC | O | B-LOC | O |
| Predicted | B-PER | I-PER | O | B-ORG | **O** | O | B-LOC | O | B-LOC | O | **O** | O |

Word by word, 10 of 12 are right: 0.83. Now count entities. One is right only if its start, its end *and* its type are right.

- True entities: 5. Predicted: 4 (Maria Lopez, Acme, Berlin, Munich).
- Right: 3. "Acme" is wrong, because the company is "Acme Bank".

$$
P = \frac{3}{4} = 0.75, \qquad R = \frac{3}{5} = 0.60, \qquad F_1 = \frac{2 \times 3}{4 + 5} = 0.667
$$

Why not use word accuracy? In most text nearly every word is `O`, so a model that finds nothing gets a high accuracy and an F1 of 0.

At work, use [`seqeval`](https://github.com/chakki-works/seqeval) and know its two modes. By default, an `I-` without a `B-` before it still opens an entity. With `mode='strict'` and `scheme=IOB2` it does not. Say which one you used. Our `bio_spans` follows the default.

**A cousin: finding an answer in a text.** Give the encoder a question and a page together. Two scores per token say "the answer starts here" and "it ends here". Take the best pair with start before end. The answer is always a piece of the page, though it can be the wrong piece.

## 5. Scoring written text: BLEU and ROUGE

When a model writes a translation or a summary, there is no single right answer to compare with. Two old scores, still seen in many papers, compare the words with a human's text.

**BLEU** ([2002](https://aclanthology.org/P02-1040/)) was made for translation. It asks which share of the *candidate's* word groups appears in the reference.

> Reference: the cat sat on the mat
> Candidate: the cat sat on a mat

| Groups of | In the candidate | Found | Precision |
|---|---|---|---|
| 1 word | 6 | the, cat, sat, on, mat | 5/6 |
| 2 words | 5 | the cat, cat sat, sat on | 3/5 |
| 3 words | 4 | the cat sat, cat sat on | 2/4 |
| 4 words | 3 | the cat sat on | 1/3 |

A group counts at most as often as it occurs in the reference. Otherwise "the the the the" would score 4 out of 4. Then take the geometric mean:

$$
\left(\tfrac{5}{6} \times \tfrac{3}{5} \times \tfrac{2}{4} \times \tfrac{1}{3}\right)^{1/4} = 0.0833^{1/4} = 0.537
$$

Precision alone rewards saying little. So a candidate of length $c$ that is shorter than the reference length $r$ is multiplied by the **brevity penalty** $e^{1 - r/c}$. "the cat sat on" has four perfect precisions and the penalty $e^{1 - 6/4} = 0.607$. Its BLEU is 0.607. **It beats the full sentence, and the mat is gone.** And "a cat was sitting on the rug", a fine translation, shares no group of three words, so it gets 0.

BLEU was made for a whole test set, where counts are added up over all sentences first. Do not read it for one sentence. It also changes with how you cut words. [Post (2018)](https://aclanthology.org/W18-6319/) found differences of up to 1.8 points between common settings. Use [`sacrebleu`](https://github.com/mjpost/sacrebleu) and report the signature that it prints.

**ROUGE** ([2004](https://aclanthology.org/W04-1013/)) was made for summaries and turns the question around: which share of the *reference's* groups came back? In our example, ROUGE-1 is $5/6$ and ROUGE-2 is $3/5$. ROUGE-L uses the longest run of words in the same order, with gaps allowed. Here that is "the cat sat on mat", so $5/6$.

Now the weak spot of both:

> Reference: the company lost 4 million dollars in may
> Summary: the company made 4 million dollars in may

ROUGE-1 is $7/8$ and ROUGE-2 is $5/7$. The summary says the opposite of the truth. These scores count shared words. They do not read. Use them to notice a change between two versions, and check meaning and facts with people or a tested judge ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

## 6. ModernBERT: the same idea, six years later

After 2018, decoders got better parts year after year. [ModernBERT](https://arxiv.org/abs/2412.13663) (December 2024) brought them back to the encoder. You know nearly all of them:

| | BERT-base | ModernBERT-base |
|---|---|---|
| Parameters | 110 million | 149 million |
| Longest text | 512 tokens | 8,192 tokens |
| Positions | learned | RoPE (lesson 6.7) |
| Norm | after each part | before each part (lesson 6.8) |
| Feed-forward | GELU | a gated version, GeGLU |
| Attention | all to all | every third layer all to all, the others in a window of 128 tokens |
| Share hidden | 15% | 30% |
| Training text | about 3.3 billion words | 2 trillion tokens, mostly English and code |

The windows make long texts affordable. **By hand,** for 8,192 tokens, all-to-all attention has $8192^2 = 67.1$ million scores. A window of 128 has $8192 \times 128 = 1.05$ million. Per three layers that is $67.1 + 2 \times 1.05 = 69.2$ million instead of 201.3 million, about a third. It also computes no padding: the texts of a batch are laid end to end.

Other encoders to know in December 2026: [NeoBERT](https://arxiv.org/abs/2502.19587) (250 million parameters, 4,096 tokens) and [mmBERT](https://arxiv.org/abs/2509.06888), trained on text in more than 1,800 languages. For text that is not English, start with a multilingual one.

### Is an encoder really better at labels, or only different?

Most comparisons change data, size and recipe at once. The [Ettin](https://arxiv.org/abs/2507.11412) project trained pairs that share all three. One of each pair is an encoder, the other a decoder. After fine-tuning on MNLI (does sentence A imply sentence B?), the accuracies in their Table 9 were:

| Parameters | Encoder | Decoder |
|---|---|---|
| 17 million | 79.5 | 77.6 |
| 150 million | 89.2 | 85.6 |
| 1 billion | 91.8 | 89.9 |

The encoder won at each size, and the 150-million encoder beat the 400-million decoder (88.2). On tasks where the model writes, the decoders won.

## 7. A small encoder or an LLM call?

A [study from February 2026](https://arxiv.org/abs/2602.06370) fine-tuned small encoders and compared them with two large models that got only a prompt. Macro-F1 in percent:

| | Film reviews (IMDB) | News topics (AG News) |
|---|---|---|
| RoBERTa, fine-tuned | 94.8 | 94.6 |
| GPT-4o, prompt only | 96.1 | 87.9 |
| Claude Sonnet 4.5, prompt only | 96.5 | 91.4 |

A likely reason: everyone means the same by a good or bad film, but the border between "business" and "technology" news is this data set's own. A prompt can describe it, and 120,000 labelled examples show it. Those LLMs are older now. The lesson to take: **an encoder wins when the labels follow your own rules and you have examples of them.**

**Cost, by hand.** A message is 300 tokens with its prompt, and the answer 5. At the prices of [lesson 7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md), \$0.17 per million tokens read and \$0.25 written, a million messages cost $300 \times 0.17 + 5 \times 0.25 = 52.25$ dollars. A small GPU machine at \$0.8048 an hour ([lesson 9.28](../../09-cloud-kubernetes/advanced/28-cloud-bills.md)) costs \$587.50 for a month of 730 hours. The two are equal at $587.50 / 52.25 = 11.2$ million messages a month.

So price alone is a weaker reason than it used to be. Our bank, with 3 million a month, would pay \$157 for the calls. (An encoder may also run on a CPU that you already pay for.) Do your own sum.

| Choose the encoder if | Choose the LLM call if |
|---|---|
| the labels are fixed and you have examples | the labels change every week |
| the text may not leave your machines | you have no examples yet |
| you need a fast answer | the task needs world knowledge or several steps |
| you need a score for every label | the volume is small |
| volume is very high | you also need a written reason |

The two work well together. Use the LLM to propose labels, let people check a part of them, and train the encoder on the result. Read the terms of use first. This is a form of distillation ([lesson 6.26](26-distillation.md)), and a test set must be labelled by people, or you measure how well you copy.

## 8. The tool at work

```python
from transformers import (AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)
model = AutoModelForTokenClassification.from_pretrained("google-bert/bert-base-cased", num_labels=13)
args = TrainingArguments("out", learning_rate=5e-5, num_train_epochs=3, per_device_train_batch_size=32,
                         eval_strategy="epoch", seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=dev_rows,
                  processing_class=tokenizer, data_collator=DataCollatorForTokenClassification(tokenizer))
trainer.train()
```

(Names checked in the documentation of version 5.27 on 23 December 2026.) The collator pads the labels with `-100` for you. For one label per text, use `AutoModelForSequenceClassification` and `DataCollatorWithPadding`. Our script writes the loop out, so that you can see each step.

**Two traps before you train a tagger:**

- **Capitals.** An "uncased" model turns "Apple" into "apple" and throws away a strong hint for names. Take a "cased" one.
- **The lost space.** Byte-level tokenizers, such as ModernBERT's, treat " Berlin" and "Berlin" as different text. In running text, words come with the space. If you hand over a *list of words*, the spaces are gone, and the model sees forms it rarely met in training. No error appears. A [fix](https://huggingface.co/answerdotai/ModernBERT-base/discussions/48) was added to ModernBERT-base and [undone minutes later](https://huggingface.co/answerdotai/ModernBERT-base/commits/main). On 23 December 2026 its [tokenizer file](https://huggingface.co/answerdotai/ModernBERT-base/blob/main/tokenizer.json) still said `add_prefix_space: false`. So put the space back yourself, as `with_spaces` in our script does, and print the pieces of one sentence before you train.

## 9. The labs

**Toy: one mask apart.** A made-up language with the "Jordan" problem: names that can be a person or a place, where only later words tell. The same small network is trained with both-sided and with left-only attention, 3 seeds each.

> Run it yourself: `python code/encoder_lab.py toy`

It needs no GPU. Section 1 tells you what to expect: the left-only model cannot do better than guess at the name, so look for an entity F1 near one half. Then look at its *word accuracy* next to it. That gap is the point of section 4. If the left-only model scores far above one half, its mask leaks.

**Tags on real text.** [WNUT 17](https://huggingface.co/datasets/flaitenberger/wnut_17) has 3,394 training sentences from social media with six kinds of entities (licence CC BY 4.0). The rival is a dictionary that remembers every entity in the training set.

> Run it yourself: `python code/encoder_lab.py tags`

**Labels on real text.** [Banking77](https://huggingface.co/datasets/PolyAI/banking77) has 10,003 training messages in 77 classes (CC BY 4.0). The rival is TF-IDF with logistic regression.

> Run it yourself: `python code/encoder_lab.py labels`

Both labs download a model and data, and want a GPU. They score on validation data by default. Make all choices there, then run once with `--score-on test`. The gain comes with a range from paired resampling of the test rows.

**How to read them.**

- **The range of the gain lies above 0 for all seeds.** The encoder has earned its place. Is the gain worth a GPU?
- **The range includes 0.** Keep the simple rival. With many examples per class, TF-IDF can be hard to beat.
- **Few examples.** Repeat with `--per-class 5`, then 20. This is where knowledge from pretraining should help most. If it does not, check the learning rate and the number of steps: 385 examples make only 13 steps per pass.
- **F1 is 0 while the loss falls.** The model says `O` everywhere. Train longer, then check the alignment.

## 10. Where it breaks

**The label rules are unclear.** If two people disagree about a message, no model can settle it. Measure their agreement first ([lesson 10.15](../../10-mlops/intermediate/15-labels.md)).

**The text is too long.** With `truncation=True`, everything after the limit disappears without a word. Count how many texts are cut. For tags, use overlapping parts.

**The raw vector is not a search vector.** The `[CLS]` vector of a pretrained encoder was never trained so that similar texts lie close together. For search, use a model trained with pairs ([lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md)).

## Exercises

**1. Entity F1.** True: `B-ORG I-ORG O B-PER`. Predicted: `B-ORG I-ORG O B-LOC`. What are word accuracy and F1? (Answer: $3/4$. One of two entities is right and two were predicted, so $F_1 = 2/(2+2) = 0.5$. The place is right but the type is wrong.)

**2. BLEU.** Candidate "the cat on the mat", reference "the cat sat on the mat". Work out the four precisions and the score. (Answer: 5/5, 3/4, 1/3 and 0/2. One zero makes the whole product 0, so BLEU is 0.)

**3. Break it.** In `align_labels`, give the label to the *last* piece, but keep reading the first piece at test time. What happens? (Answer: words of one piece still work. For longer words, you read a position that was never trained. Rare names are often cut into pieces, so entity F1 suffers more than word accuracy.)

## Check yourself

<details>
<summary>Why can a causal model not tag the first word of "Jordan exports oil" reliably?</summary>

Its vector for "Jordan" is computed without seeing "exports". It is the same vector as in "Jordan called me".
</details>

<details>
<summary>A summary has a high ROUGE. What have you learned?</summary>

It shares many words with the reference. You have not learned that its facts are right.
</details>

## Summary

- An encoder is our transformer without the causal mask. It sees both sides, so it is good at labels and cannot simply write.
- It learns by restoring hidden words. The 80/10/10 rule makes the vectors of visible words useful too.
- For a tag per word, label the first piece and give `-100` to the rest. Score whole entities.
- BLEU and ROUGE count shared words. They miss good rewording and do not notice a false fact.
- ModernBERT is BERT with today's parts and room for 8,192 tokens.
- Choose the encoder for fixed labels of your own, private text, speed or very high volume. Otherwise start with an LLM call.

**Next: [6.24 Training on Many GPUs in PyTorch](24-many-gpus.md).** Encoders stay small. The models that write do not: next, the model and its optimiser no longer fit on one GPU.

## Further reading

- Devlin and others, [*BERT*](https://arxiv.org/abs/1810.04805) (2018). Appendix A shows the masking on one sentence.
- Warner and others, [*Smarter, Better, Faster, Longer*](https://arxiv.org/abs/2412.13663) (2024). ModernBERT.
- Weller and others, [*Seq vs Seq*](https://arxiv.org/abs/2507.11412) (2025). The fair comparison of encoders and decoders.
- Post, [*A Call for Clarity in Reporting BLEU Scores*](https://aclanthology.org/W18-6319/) (2018). Why a bare BLEU number says little.
