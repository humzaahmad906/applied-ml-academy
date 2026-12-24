# 6.40 Looking Inside a Model

You train a small language model, and you want to know whether it has learned word classes such as noun and verb. So you take the numbers inside the model and train a small classifier on them. It gets 97% right. The model knows grammar, it seems.

Then a colleague gives every word a random label and trains the same classifier on that. It gets 93%. The random labels are certainly not in the model. The classifier learned them by itself, and perhaps it did the same with the grammar.

Section 1 has real scores like these. It is easy to find something inside a model. It is hard to show that the model has it, and harder still that the model *uses* it.

By the end you will be able to:

- test a probe with a control task, and read the guess of a model at every depth
- find out by a swap which part of a model carries an answer
- explain superposition, sparse autoencoders and transcoders, and test them against a random baseline
- say what each of these tools can and cannot prove

**You need:** attention and heads (lessons [6.6](../beginner/06-attention-by-hand.md) and [6.7](../beginner/07-heads-and-rope.md)) and the residual stream (lesson [6.8](../beginner/08-transformer-block.md)). **Time:** about 3 hours with the lab.

The code is in [`code/probe_lab.py`](../code/probe_lab.py). It trains tiny models on made-up data, so the right answer is known.

## 1. Probes: is it in there?

In lesson 6.8 every block read from the residual stream and added something to it. So at each depth, every token has a vector of $d$ numbers, its **activations**.

A **probe** is a small classifier trained on these vectors, while the model stays frozen. You add a label to many tokens (noun, verb, and so on), train, and test on new text. If the probe does well, the label can be read from the vector.

### The control task

But the vector of a token usually still says which word it is. A strong probe can learn a list by heart: this word is a noun, that one is a verb. Then the grammar sits in the probe and not in the model.

Hewitt and Liang ([2019](https://arxiv.org/abs/1909.03368)) proposed a check, the **control task**. Give every *word* a random label, the same one each time the word appears, and train the same probe on these labels. The only way to solve this is to learn the list. Then compare:

$$
\boxed{\text{selectivity} = \text{accuracy on the real task} - \text{accuracy on the control task}}
$$

Here are two of their probes, on word classes in the first layer of a model called ELMo:

| Probe | Real task | Control task | Selectivity |
|---|---|---|---|
| Small network with a hidden layer | 97.3 | 92.8 | 4.5 |
| Linear | 97.2 | 71.2 | 26.0 |

The first column makes them nearly equal, the last one very different. The linear probe has little room for a list, so its score says more about the model.

So use the simplest probe that works, and report the control. Probe an **untrained** copy of the model too, because random layers also pass on which word it was.

### What a probe cannot say

Suppose the selectivity is high. The label is easy to read, but the later blocks may ignore it. To know whether the model uses it, we must change something and watch the output (section 4).

## 2. The logit lens: what would it say now?

At the end of the model, the final norm and the output head turn the last vector into a score for every token. The **logit lens** sends the vector after an earlier block directly through the same two. You see the guess the model would give if it stopped there.

### By hand

Let the stream have two numbers and the vocabulary three words. The numbers are invented, and we leave out the final norm. The rows of the output head are Paris $[1, 0]$, France $[0, 1]$ and "the" $[-1, -1]$.

The prompt is "The capital of France is". At its last position, the embedding and the two blocks write:

| After | Written | Stream | Paris | France | the | Best |
|---|---|---|---|---|---|---|
| Embedding | $[-0.5, -1]$ | $[-0.5, -1]$ | −0.5 | −1 | 1.5 | the |
| Block 1 | $[1, 2.5]$ | $[0.5, 1.5]$ | 0.5 | 1.5 | −2 | France |
| Block 2 | $[2.5, -1]$ | $[3, 0.5]$ | 3 | 0.5 | −3.5 | Paris |

Each score is the dot product of the stream with a row of the head. It looks as if the model first fetches the country and then finds its capital.

### Who wrote it?

The stream is a sum, so the score is a sum too. Paris minus France is the dot product with $[1, 0] - [0, 1] = [1, -1]$.

The embedding gives $-0.5 + 1 = 0.5$, block 1 gives $1 - 2.5 = -1.5$, and block 2 gives $2.5 + 1 = 3.5$.

The total is $0.5 - 1.5 + 3.5 = 2.5$, which is exactly $3 - 0.5$. This is **direct logit attribution**. It works for single heads too, because the output of an attention layer is the sum of its heads. In a real model, people usually hold the scale of the final norm fixed.

Do not conclude that block 1 did harm. Block 2 may have needed its "France" to find Paris. This method sees only what a part writes directly to the output.

### Where the lens is blind

The head was trained to read the *last* vector. Nothing forces earlier blocks to write in the same form. A strange guess in the middle can mean that there is no answer yet, or that the head cannot read it yet. Belrose et al. ([2023](https://arxiv.org/abs/2303.08112)) call the logit lens useful but often brittle. Their **tuned lens** trains a small linear map per block that translates the vector first.

## 3. Attention is not an explanation

A token looks at "France" with weight 0.9, so "France" must be the reason for the answer. This common argument has three holes.

**The weight is only half of it.** The output of a head is weight times value. Let two tokens have the weights 0.9 and 0.1 and the values 0.1 and 5. The output is $0.9 \times 0.1 + 0.1 \times 5 = 0.59$. The token with a weight of 10% gives $0.5 / 0.59 = 85\%$ of it.

**Other weights can give the same output.** Let both values be 3. Then the weights $[0.9, 0.1]$ and $[0.1, 0.9]$ both give 3. The pictures tell opposite stories, and the model does the same thing.

**The position is not the word.** In the middle of a deep model, the vector at "France" is no longer just "France". Earlier blocks have mixed other tokens into it.

Jain and Wallace ([2019](https://arxiv.org/abs/1902.10186)) studied recurrent text classifiers. Attention often did not agree with other measures of importance, and very different weights could give nearly the same prediction. Wiegreffe and Pinter ([2019](https://arxiv.org/abs/1908.04626)) answered that it depends on what you want from an explanation. The practical rule: use a picture of attention to get an idea, and then test the idea.

## 4. Activation patching: does it use this?

To learn what a part does, change that part and nothing else. **Activation patching** does it in three runs:

![Three runs. The output of head A from the clean run is put into the changed run, and the score moves most of the way back](../images/patching.svg)

1. **Clean run.** Give a prompt the model answers well. Store the output of every head.
2. **Changed run.** Change one thing in the prompt, so that the answer is different.
3. **Patched run.** Repeat the changed run, but with the stored output of one head.

If the answer comes back, this head carries the information you changed.

### By hand

The clean prompt is "When Mary and John went to the store, John gave a drink to". The answer is Mary. In the changed prompt Mary gives, so the answer is John. The score is the logit of Mary minus the logit of John. Let it be $+3$ in the clean run and $-3$ in the changed run (invented numbers). Then

$$
\boxed{\text{restored} = \frac{\text{patched} - \text{changed}}{\text{clean} - \text{changed}}}
$$

- Patch head A: the score becomes $+1.5$. Restored: $(1.5 + 3) / 6 = 75\%$.
- Patch head B: the score becomes $-2.4$. Restored: $(-2.4 + 3) / 6 = 10\%$.

### Two directions, two questions

You can also put a *changed* output into the *clean* run, and see how much breaks. That is not the same test.

Suppose two heads both find Mary, and one is enough. Restoring either brings back the answer. But breaking one changes nothing, because the other still works. If instead both are needed, restoring one does nothing and breaking one destroys everything.

So restoring asks whether a part is *enough*, and breaking asks whether it is *needed*. Do both. If you only break parts, you miss every part that has a stand-in.

### Choices that change the result

Details can change which heads look important, as Zhang and Nanda ([2023](https://arxiv.org/abs/2309.16042)) showed. Swap a name for a name. Random noise can push the model into states it never sees in normal use. And measure a logit difference. A probability near 0 or 1 hardly moves, and can hide a head that works against the answer.

The changed prompt also decides *what* you test. In our pair only the giver differs. Heads that merely notice "a name comes next" do the same in both runs, so this test cannot see them.

## 5. A circuit

A **circuit** is a set of parts that together do one job, with a claim about what each part does.

Take the text `... K7 blue ... K7`. What comes next? Probably "blue". Two heads in two layers can do this:

- A **previous-token head** in layer 1 copies into every position what the token before was. The position of "blue" now also holds "after K7".
- An **induction head** in layer 2 searches, at the second K7, for a position that holds "after K7". It finds "blue" and raises its score.

Neither works alone. The second head searches for something that the first one wrote.

Olsson et al. ([2022](https://arxiv.org/abs/2209.11895)) studied these heads and graded their own evidence: strong for small models with only attention, and only a correlation for large ones.

A larger example is the Mary and John task in GPT-2 small. Wang et al. ([2022](https://arxiv.org/abs/2211.00593)) explained it with 26 heads in 7 groups. With all other heads replaced by their average output, these reach 87% of the logit difference of the full model. Two findings should make us careful:

- Some **backup** heads do little until the main heads are removed. Then they take over.
- The circuit failed the hardest of the authors' own tests, as they say in the paper. Even for one sentence pattern in one small model, the explanation is not complete.

## 6. Superposition: why single neurons confuse us

It would be nice to say: neuron 17 stands for France. But the texts that make one neuron active often have nothing to do with each other.

One explanation is **superposition**. A **feature** is a property of the input that the model represents, such as "this is about France". The model wants to keep more features than it has dimensions. If most are off most of the time, they can share space.

### Three features in two dimensions

Put three directions at angles of 120 degrees: $f_1 = [1, 0]$, $f_2 = [-0.5, 0.866]$ and $f_3 = [-0.5, -0.866]$.

To read feature $i$, take the dot product of the stream with $f_i$ and cut negative values to 0, as a ReLU does.

- **Only feature 1 is on.** The stream is $[1, 0]$. The readings are 1, −0.5 and −0.5. After the cut: 1, 0, 0. Perfect.
- **Features 2 and 3 are on.** The stream is $[-1, 0]$. The readings are −1, 0.5 and 0.5. After the cut: 0, 0.5, 0.5. Both are read at half strength.

So sharing is free as long as one feature is on at a time. If each is on with a chance of 1%, two or more are on together in about $3 \times 0.01^2 = 0.03\%$ of the cases.

Now look at the first number of the stream alone. It is 1 for feature 1 and −0.5 for features 2 and 3. That "neuron" reacts to all three, because we look along the wrong axes.

Elhage et al. ([2022](https://arxiv.org/abs/2209.10652)) found such arrangements in tiny trained networks. They also said that it is unclear what carries over to real models.

## 7. Sparse autoencoders and transcoders

If the features are directions, and few are on at a time, we can try to find them. A **sparse autoencoder** (SAE) is a small network with one wide hidden layer. It turns an activation $x$ into a code $c$ and back:

$$
c = \text{ReLU}\big(W_e (x - b) + b_e\big), \qquad \hat{x} = W_d\, c + b
$$

The code has more entries than $x$. The loss asks for two things:

$$
\boxed{L = \lVert x - \hat{x} \rVert^2 + \lambda \sum_i c_i}
$$

The first term says: keep the information. The second says: use little of the code. Each column of $W_d$ is a direction, and we hope it is one feature. The columns are held at length 1. Otherwise the network could cheat with tiny codes and long columns.

**Why the penalty finds the right axes.** Take $x = f_2 = [-0.5, 0.866]$. With $f_2$ as a column, the code is a single 1 and the penalty is $\lambda$. With the plain axes (and their negatives) as columns, the code is 0.5 and 0.866 and the penalty is $1.366\lambda$. Both rebuild $x$. The true feature is cheaper.

**A transcoder** does a different job. It reads what goes *into* a feed-forward layer and predicts what comes *out*. So we can follow which input features lead to which output features (Dunefsky et al., [2024](https://arxiv.org/abs/2406.11944)). An **attribution graph** ([2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)) does this for a whole model on one prompt.

### The check that is often left out

An SAE always gives you directions, and people are good at finding a meaning in a list of texts. So we need baselines.

Korznikov et al. ([2026](https://arxiv.org/abs/2602.14111)) ran two checks. On made-up data with known features, three of four kinds of SAE rebuilt about 71% of the variance but found only 7 to 9% of the true features. The fourth found nearly all. On real models, they held the directions at or near *random* values, or fixed at random what switches a feature on, and trained the rest. On common scores these came close to fully trained ones: 0.87 against 0.90 for how well features can be explained. So a good score does not make the features real.

SAE codes as the input of probes did not consistently beat simple baselines either (Kantamneni et al., [2025](https://arxiv.org/abs/2502.16681)). SAEs are still good at suggesting ideas you did not have. The test of the idea must come from somewhere else, for example from patching.

You can also add a feature's direction to the stream to change what the model writes. This is **steering**. In [one benchmark](https://arxiv.org/abs/2501.17148), simply asking in the prompt worked better.

## 8. From scratch: patch one head

In PyTorch, a **hook** is a function that runs when a layer is called, and it may replace the input of that layer. In `block_lab.py` from lesson 6.8, the outputs of all heads lie side by side before the last linear layer, `attn.out`. A hook there can swap one head:

```python
def hook(module, inputs):
    z = inputs[0]                                   # [batch, tokens, heads * size]
    if keep is not None:
        keep[layer] = z.detach()                    # clean run: store
    if replace is not None and replace[0] == layer:
        _, head, source = replace
        size = model.cfg.d_head
        z = z.clone()
        z[..., head * size:(head + 1) * size] = source[layer][..., head * size:(head + 1) * size]
        return (z,)                                 # patched run: swap
```

Without `clone()` you may overwrite a stored run. And a hook that is never removed keeps patching every later run, so the script removes its hooks in a `finally` block.

> Run it yourself: `python code/probe_lab.py check`

This checks the hand sums, and that patching a head with its *own* output changes nothing. Every line should start with `ok`.

## 9. The tools used at work

For real models, [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) loads many open models and gives every activation a name:

```python
from transformer_lens.model_bridge import TransformerBridge

bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
logits, activations = bridge.run_with_cache("Hello World")
```

This follows its page for version 4. We have not run it. [nnsight](https://nnsight.net/) also reads and changes activations, [SAELens](https://github.com/decoderesearch/SAELens) trains and loads SAEs, and [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) builds attribution graphs.

[Gemma Scope 2](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/) offers trained SAEs and transcoders for every layer of the Gemma 3 models.

## 10. The lab

We tried these three parts only as short runs with one seed, so there are no scores here. Start with `--seeds 1`.

### Part 1: a probe and its control

The made-up language has 256 words in 4 hidden classes. The class of a word mostly decides the class of the next. The model sees only words.

> Run it yourself: `python code/probe_lab.py probe`

It probes every depth, before and after training, with a linear probe and with a small network. A guess gets 0.25.

- Look first at the *untrained* model. If the small network does well on the class there, that skill belongs to the probe. Its control score should give it away.
- For the trained model, compare the linear class score with the linear control. A large gap means that training put the classes into an easy form.
- If the gap is near 0 everywhere, you have shown nothing about the model, however high the first score is.

### Part 2: lens and patching

The model sees different random symbols, and then the same symbols again. In the second copy it can know the answer. The distance between the copies varies during training.

> Run it yourself: `python code/probe_lab.py patch`

The first lines are the lens. If it is right only at the last depth, the answer is not in the form of the head before that.

Then come two changes, both in the *first* copy. "Answer" changes the symbol that should be copied. "Address" changes the symbol before it, by which an induction head finds the place.

- If the circuit of section 5 is there, layer 1 heads should restore the *address* change and hardly the *answer* change. Layer 2 heads should matter for both.
- The job may be spread over several heads. The shares need not add up to 1, because the parts depend on each other.

Now keep the distance the same during training:

> Run it yourself: `python code/probe_lab.py patch --distance fixed`

This model can also learn "look 15 places back", without reading any symbol. If the address change makes no difference to the score, that is what happened, and there is no induction head. The script then prints no shares, because it would divide by almost 0. Both models copy, and only the test tells them apart.

### Part 3: an SAE with known truth

The data is a sum of a few out of 128 known directions in 32 dimensions. One SAE is trained fully. In the other, the directions stay random.

> Run it yourself: `python code/probe_lab.py sae`

- `explained` is the share of the variance that comes back. If it is close for both SAEs, it cannot tell you whether features were found.
- `found` is the share of true features that have a column with a cosine above 0.9. For random directions it should be about 0. You can compute this only because we made the data.
- Try `--penalty 0.02` and `--penalty 0.5`. Does the run that explains more also find more?

This data is friendly to SAEs: the features really are independent directions that add up. Real activations promise none of that.

## 11. What such work can and cannot prove

| Tool | Can show | Cannot show |
|---|---|---|
| Probe with control | the label is easy to read | that the model uses it |
| Logit lens | when the answer appears in the form of the head | that nothing was there before |
| Attention weights | an idea to test | a reason |
| Patching | cause, for these prompts and this change | what happens on other prompts |
| SAE, transcoder | candidates you had not thought of | that they are the true or only ones |

Two more warnings:

**Coverage.** A result for one sentence pattern is a result for that pattern. The authors of the attribution graphs report satisfying insight for [about a quarter](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) of the prompts they tried.

**A stand-in is not the model.** An attribution graph explains a replacement model built from transcoders. In that work, the replacement chose the same next token as the original on 50% of a varied set of prompts.

So do not use these tools as a safety certificate. They are good for finding bugs, for forming ideas, and for showing that an explanation is *wrong*. Before you believe a claim, ask: What was the baseline? Was something changed, or only looked at? On how many prompts?

## Exercises

**1. Selectivity.** Probe P gets 91 on the task and 88 on the control. Probe Q gets 86 and 52. Which one tells you more about the model? (Answer: Q. The selectivities are 3 and 34.)

**2. Patching.** The clean score is 4, the changed score −1. A patch gives 5. What share is restored, and how can it be more than 100%? (Answer: $6/5 = 120\%$. For example, the patched head was held back in the clean run by another part, which now has the changed input.)

**3. Harder.** Change `patch` so that it patches one head at *one position*. For the address change, at which position should the layer 1 heads matter? (Answer: at the position of the answer in the first copy. There a previous-token head writes "after this symbol".)

## Check yourself

<details>
<summary>A probe finds the sentiment of a review with 95% accuracy. Does the model use sentiment?</summary>

Unknown. First check the control and an untrained model. Even then you only know that sentiment can be read. To see whether it is used, change it inside the model and watch the output.
</details>

## Summary

- A probe shows that something can be read, not that it is used. Always run a control task.
- The logit lens and attention weights give ideas, not reasons.
- Patching changes one part and so shows cause. Restoring tests what is enough, breaking tests what is needed.
- Models can keep more features than dimensions. SAEs and transcoders look for them, and must be compared with random directions.
- Every result holds for the prompts, the change and the measure that were used.

**Next: [6.41 Final Project: The Best Model for a Fixed Budget](41-final-project.md).** You get a budget of compute, a plan to defend and a run that goes wrong. Use everything in this course to choose, train, shrink and judge one model.

## Further reading

All opened on 23 December 2026.

- Zhang and Nanda, [*Towards Best Practices of Activation Patching*](https://arxiv.org/abs/2309.16042) (2023). Read it before your first real patch.
- Cunningham et al., [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*](https://arxiv.org/abs/2309.08600) (2023). The hopeful view of SAEs.
- Sharkey et al., [*Open Problems in Mechanistic Interpretability*](https://arxiv.org/abs/2501.16496) (2025). What the field says it cannot do yet.
