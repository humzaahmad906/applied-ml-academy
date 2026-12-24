# 7.33 The Training Run: Reading a Loss Curve

You start a training run, and a line goes down. This lesson is about what that line can tell you, and what it cannot.

By the end you will be able to:

- explain what the learning rate and warm-up do, with sums on paper
- get a large batch out of a small GPU without a common averaging mistake
- decide when to stop
- name a fault from its loss curve, by reasoning about how the loss is computed
- list the faults no curve can show, and check for those in another way

**You need:** [lesson 7.30](30-training-data.md) for labels and masks, and [lesson 7.31](31-lora.md) for the training loop. **Time:** about 2 hours, plus the training runs.

The code is [`code/broken_runs_lab.py`](../code/broken_runs_lab.py). It has not been run yet. The few measured numbers here come from lesson 7.30 and say so.

```bash
uv pip install torch transformers datasets numpy matplotlib
python code/broken_runs_lab.py check    # the small sums, checked with PyTorch
python code/broken_runs_lab.py          # six training runs, the tables and the plot
```

## 1. A perfect curve and a useless model

In lesson 7.30 we trained a small model to write SQL, several times. Here are two of those runs, with the same seed:

| | Loss, first 10 steps | Loss, last 10 steps | Correct answers |
|---|---|---|---|
| Run A | 0.52 | 0.03 | 63.0% |
| Run B | 0.48 | 0.03 | 0.0% |

By the loss alone you would call them equal. But run B's training data had lost one label per row, the one for the end token. It never learned to stop, so every answer was wrong.

The simple method, "train until the loss is low, then ship", cannot tell these two apart. To see why, remember what the loss is: the average of $-\ln p$ over the tokens **that count**. A mistake in choosing those tokens is a mistake in the ruler itself. The ruler cannot measure its own error.

## 2. Two curves, not one

Every run should record two numbers:

- **Training loss**, on the batch that is being learned at that moment. It jumps around, since each batch has different rows.
- **Held-out loss**, on rows the model never trains on. We stop every 25 steps and compute it on the same rows each time, so it is much smoother.

The training loss says whether the model is *fitting the rows you gave it*. The held-out loss says whether that helps on *other* rows. The distance between the two is the **gap**.

Two values help you to read any loss:

- **Guessing evenly.** Our model knows 49,152 tokens. If it gave them all the same chance, the loss would be $\ln 49{,}152 = 10.8$. A loss above that is *worse than knowing nothing*. A pretrained model should start far below it.
- **Turn it into a chance.** A loss of 0.03 means the right token gets a typical chance of $e^{-0.03} = 0.97$. A loss of 0.5 means $e^{-0.5} = 0.61$.

## 3. The learning rate

Training moves each weight against its gradient. The **learning rate** $\eta$ (eta) says how far:

$$
w \leftarrow w - \eta\,g
$$

To see what goes wrong, take one weight and the loss $\frac{1}{2} a w^2$. It is a bowl with its lowest point at $w = 0$, and $a$ says how steep it is. The gradient is $aw$, so one step gives

$$
w \leftarrow w - \eta a w = (1 - \eta a)\,w
$$

Each step multiplies $w$ by the same number. If $1 - \eta a$ is between -1 and 1, $w$ shrinks and the loss falls. If not, $w$ grows. So training works only when

$$
\eta < \frac{2}{a}
$$

Take $a = 4$ and start at $w = 1$, where the loss is 2. The limit is $\eta = 0.5$.

| $\eta$ | Multiplies $w$ by | Loss after 0, 1, 2 and 3 steps |
|---|---|---|
| 0.1 | 0.6 | 2, 0.72, 0.26, 0.09 |
| 0.4 | -0.6 | 2, 0.72, 0.26, 0.09 |
| 0.6 | -1.4 | 2, 3.92, 7.68, 15.06 |

At 0.4 the weight jumps to the other side of the bowl at every step, and still gets closer. At 0.6 each jump lands higher than the last. The gradient was right every time. The step was too long.

A real model has many such bowls, some steep and some flat. The steepest one sets the limit, and the flat ones learn slowly. So tune the learning rate first. Try values a factor of 3 apart, such as 0.00003, 0.0001 and 0.0003, and compare them on held-out rows.

### Why warm up?

We train with Adam, which does not use the gradient directly. It keeps a running average $m$ of the gradient and $v$ of its square, corrects both for having started at zero, and steps by

$$
\eta\,\frac{\hat m}{\sqrt{\hat v}}
$$

(plus a tiny number below the line, to avoid dividing by zero). Look at the very first step. There is only one gradient so far, so after the correction $\hat m = g$ and $\hat v = g^2$:

$$
\eta\,\frac{g}{\sqrt{g^2}} = \pm\,\eta
$$

The size of the gradient has disappeared. A gradient of 100 and a gradient of 0.01 both move their weight by the full $\eta$. **In the first step, every weight in the model moves by the maximum**, on the evidence of a single batch.

**Warm-up** makes those first steps small, while the averages still rest on a few batches. After it, the rate usually falls again, so that training ends with small corrections. In our loop:

```python
group["lr"] = lr * min((step + 1) / warmup, (steps - step) / steps)
```

With 325 steps and a warm-up of 10, step 0 uses a tenth of the rate. Step 9 has the smaller of $10/10$ and $316/325$, which is 97%. From there it goes down in a straight line.

## 4. Batch size, and a mistake in the average

A batch gives an *estimate* of the gradient. If the rows are independent, the noise in it shrinks with the square root of the batch size: four times the rows, half the noise. But a pass over the same data then has a quarter of the updates. So if you change the batch size, tune the learning rate again.

What if 32 rows do not fit in memory? Use **gradient accumulation**. Run four batches of 8, add up their gradients, and update once. Memory holds 8 rows at a time, and the update sees 32.

There is a trap. Suppose two small batches have different numbers of tokens that count:

| | Tokens that count | Average loss |
|---|---|---|
| Batch 1 | 10 | 1.0 |
| Batch 2 | 90 | 0.2 |

Averaging the averages gives $(1.0 + 0.2) / 2 = 0.6$. But the true average over 100 tokens is

$$
\frac{10 \times 1.0 + 90 \times 0.2}{100} = \frac{28}{100} = 0.28
$$

With the first method, a token in batch 1 weighs nine times as much as a token in batch 2. The fix is to *sum* the loss in each small batch and divide by the number of tokens in **all** of them:

```python
total = sum((y != -100).sum() for _, y in small_batches)
for x, y in small_batches:
    loss = cross_entropy(model(x), y, reduction="sum") / total
    loss.backward()                 # gradients add up by themselves
optimizer.step()
```

`python code/broken_runs_lab.py check` compares both ways with the gradient of one large batch, and stops with an error unless the first differs and the second agrees. Transformers uses the [right count](https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py) when the trainer passes it (checked 23 December 2026). In your own loop, it is your job.

### Padding and packing

Rows in a batch must have the same length, so short ones are filled up. That is wasted work. Take four rows of 100, 40, 30 and 20 tokens. Padded to 100, they fill 400 places, and only 190 hold real tokens: 48%.

**Packing** puts several short examples into one row. The 100 fills one row, and $40 + 30 + 20 = 90$ share a second. Now 190 of 200 places are used: 95%. Two things must be right:

- **No example may look at its neighbour.** Otherwise the model answers one question with another customer's table in view. The attention needs a wall between them.
- **Positions start again at 0** for each example, as they will when the model is used.

In TRL you set `packing=True`. Its [guide](https://huggingface.co/docs/trl/reducing_memory_usage) says this is only for setups with FlashAttention or its variants (checked 23 December 2026). Follow that. Without it, the wall between examples may be missing, and the loss curve will not tell you.

**Packing changes your training plan.** The batch size now counts packed rows. In 7.30 an average row had 102 tokens, so about 10 fit in a row of 1,024. A batch of 8 then holds about 80 examples and not 8. For 1,500 examples, one pass has $1{,}500 / 80 \approx 19$ updates, where it had 188. With the old learning rate and number of passes, that model may hardly be trained. Lower the batch size, or tune the rate again, and compare runs by updates and by tokens seen.

If your rows have similar lengths, packing gains little. Sorting rows of similar length into the same batch is the simpler way.

## 5. When to stop

One pass over the training rows is an **epoch**. In the first pass every row is new. From the second on, the model has seen them all, and it can lower the training loss in two ways: learn the task better, or remember the rows. The training loss cannot tell which. The held-out loss can, because remembering does not help there.

So stop when the held-out loss stops falling. It wobbles, so do not stop at the first rise. Wait for a few looks without a new best. That number is called the **patience**. Then go *back* to the best model you saved.

By hand: the held-out losses are 1.0, 0.6, 0.5, 0.55, 0.52, 0.6, 0.4, with a patience of 3. The best is 0.5, at the third look. The next three are not better, so we stop, and keep the model from the third look. We never see the 0.4. Patience is a trade between time and that kind of miss.

### A rising loss does not always mean worse answers

Take two tokens. The loss is the average of $-\ln p$ for the right one.

| | Token 1 | Token 2 | Loss |
|---|---|---|---|
| Early | $p = 0.6$ | $p = 0.3$ | $(0.51 + 1.20)/2 = 0.86$ |
| Late | $p = 0.99$ | $p = 0.05$ | $(0.01 + 3.00)/2 = 1.50$ |

The loss nearly doubled. But suppose the model picks its most likely token. Token 1 was right and is still right. If token 2 was already wrong, it is still wrong. **The answers did not change.** The model only became more certain, also where it is wrong, and $-\ln p$ punishes confident mistakes hard.

Use held-out loss as a cheap alarm, and the score of the task to decide. If you can, generate answers at every saved model, and pick by score on held-out rows. Then report the score on *other* rows, because a winner picked on some rows looks too good on them ([lesson 7.5](../beginner/05-build-the-test-first.md)).

## 6. Five faults and their curves

For each fault we ask: which number in the average does it change? That tells you what the curve can show. This is reasoning, not measurement. Section 7 tests it.

### Rate too high

The steps are too long, as in section 3. **Training loss:** it falls less, jumps, or rises. With plain gradient descent it can grow without limit. Adam's steps have roughly a fixed size, so the usual picture is different: the weights are thrown far from their pretrained values, and the loss can get stuck at a high level. Compare it with the 10.8 of even guessing. **Held-out loss:** the same, because the model itself is damaged.

*Can the curve show it?* Yes, on both lines. A rate that is only *slightly* too high is harder. The curve looks fine and ends a little worse, and you see it only next to a run with a lower rate.

### No masking

All tokens count, also the prompt. In lesson 7.30's data, an average row had 102 tokens and 27 of them belonged to the answer (27%). So the loss is

$$
0.27 \times \text{answer loss} + 0.73 \times \text{prompt loss}
$$

The prompt part cannot go near zero on new rows. Nobody can know which question a user will ask next. **Both curves** therefore flatten at a higher level. In 7.30 the training loss ended at 0.58 without a mask and 0.03 with it.

It also hides things. Say the answer loss gets ten times worse, from 0.03 to 0.30. The total moves by only $0.27 \times 0.27 = 0.07$, for example from 0.58 to 0.65.

*Can the curve show it?* It shows a high level. It does not show *harm*. In 7.30 the difference in correct answers was 0.027, with a range that included zero. A higher loss here means a different ruler.

### Held-out rows in the training set

**Training loss:** normal. **Held-out loss:** it now measures rows the model has studied, so it is a second training loss. It follows the first one down, with little or no gap. When the model starts to memorise, the alarm of section 5 stays silent, because memorising *helps* on these rows.

*Can the curve show it?* No, and it is worse than that. It makes the run look **better** than a healthy one. A missing gap is a reason to be suspicious, but it is also what an easy task looks like. Only a check of the data can tell.

### Too many passes

The model sees the same few rows again and again. **Training loss:** it goes towards zero. If the rows are visited once per pass, it can fall in steps, with a small drop at the start of each pass, when rows come back for another time. **Held-out loss:** it falls, turns, and rises. The rise comes from confident mistakes, as in the small table above.

*Can the curve show it?* Yes, but only with the held-out line. The training line alone looks excellent.

### End token lost

The label of the end token is -100, so that token is not in the average. **Training loss:** normal, as run B in section 1 showed. **Held-out loss:** also normal, because the held-out labels come from the same code and have the same hole.

*Can the curve show it?* No. The number that would show it was removed from the sum. You can put it back: compute the held-out loss of the *end token only*, with labels you built separately. If the model is not learning to stop, that number stays high.

### The five together

| Fault | Training loss | Held-out loss | Can you name it from the curve? |
|---|---|---|---|
| Rate too high | Jumps, rises or gets stuck | The same | **Yes** |
| Too many passes | Goes to zero | Falls, then rises | **Yes**, with a held-out line |
| No masking | High and flat | High and flat | Partly. You see a level, not a harm |
| Held-out rows leaked | Normal | Too good, no gap | **No** |
| End token lost | Normal | Normal | **No** |

**The curve shows faults in the *training*. It hides faults in the *measuring*.** A wrong rate or too many passes changes the model, and an honest loss notices. A leak, a mask or a lost label changes the loss itself.

The wrong chat template from 7.30 belongs to the second group too. The model learns the wrong format, and the loss agrees that it did.

## 7. The experiment

**Runs.** One healthy run and the five faults, with the model, task and scoring of lesson 7.30:

| Run | What changes |
|---|---|
| Healthy | Rate 0.0001, two passes, prompt masked |
| Rate too high | Rate 0.01, a hundred times more |
| No masking | Every token counts |
| Leaked | The held-out rows replace as many training rows |
| Too many passes | A tenth of the rows, 20 passes, so about the same number of steps |
| End token lost | The end token's label is -100 |

**Data.** About 200 rows are held out for the curves, and 300 **fresh** rows are used only for the final score. Rows with the same column names stay in one group, as in 7.30. The leaked run breaks this rule on purpose for the 200, never for the 300. Comparing its score on both sets shows how much the leak flatters it.

**Three held-out losses.** Every 25 steps we compute the loss as this run counts it, the loss on the answers with their end token, and the loss on the end token alone. The first is what a training tool shows. The other two use one ruler for all runs.

**Score.** Correct answers on the 300 fresh rows, each run against the healthy one, with the bootstrap range.

> Run it yourself: `python code/broken_runs_lab.py | tee code/results/broken_runs_lab.txt` (it also draws all six runs in `images/16-six-runs.svg`)

### How to read what you get

Before you open the plot, write down what section 6 predicts for each run.

| You see | It means |
|---|---|
| A curve looks as predicted, and the score falls | The reasoning holds, for this model and task |
| "Too many passes" has a rising held-out loss, but the score is no lower | The case from section 5: more certain, not more wrong. Stop by score, not by loss |
| "Too many passes" scores lower, but its held-out loss never rises | It also had only a tenth of the rows. The cause may be too little data, not too many passes |
| "Rate too high" looks healthy | A hundred times was not too high here. Clipping, which limits very long gradients, and warm-up may have saved it. Raise it and look again |
| "Leaked" is no better on held-out rows than on fresh rows | The model did not memorise in two passes. The leak is still a fault, because you could not have known |
| "End token lost" has a low loss for the end token | The base model already knew how to stop, and training did not destroy it. Compare with the 0.0% of 7.30 before you believe it |

Each fault runs with one seed, so the range covers the choice of questions, not the luck of training. If two runs are close, train more seeds.

## 8. The real tool

```python
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

args = SFTConfig(
    output_dir="out",
    learning_rate=1e-4,
    warmup_steps=10,
    lr_scheduler_type="linear",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,       # 4 would mean 32 rows per update
    assistant_only_loss=True,
    logging_steps=5,
    eval_strategy="steps", eval_steps=25,
    save_strategy="steps", save_steps=25,
    load_best_model_at_end=True,         # go back to the lowest held-out loss
    seed=0,
)
trainer = SFTTrainer(model="HuggingFaceTB/SmolLM2-135M-Instruct", args=args,
                     train_dataset=train, eval_dataset=held_out,
                     callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
```

By default there is **no** held-out loss at all: `eval_strategy` is `"no"` ([Transformers settings](https://huggingface.co/docs/transformers/main_classes/trainer), checked 23 December 2026). And the `eval_loss` it reports uses the same labels as training, so it has the same blind spots as the first of our three losses.

### When the run stops halfway

A rented machine can disappear at any time. The settings above save every 25 steps, so you can go on from there:

```python
trainer.train(resume_from_checkpoint=True)      # the newest checkpoint in output_dir
```

This loads the weights, Adam's averages, the place in the learning rate schedule and the place in the data. [Lesson 5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md) shows why each one matters. Here is what happens if you load only the weights and call `train()` again. Say the run stopped at step 200 of 325. The linear schedule of Transformers falls from the end of the warm-up to zero, so the rate should be $(325 - 200)/(325 - 10) = 40\%$ of the full rate. A new schedule starts with the warm-up and climbs back to 100%. Adam's averages are empty as well, so the first step moves every weight by the full rate of that moment (section 3). The loss may jump, and the total number of steps is wrong.

Three settings can spoil it ([Transformers settings](https://huggingface.co/docs/transformers/main_classes/trainer), checked 23 December 2026):

- `save_only_model=True` makes small checkpoints from which you **cannot** resume.
- `ignore_data_skip=True` starts the data from the beginning. Some rows are then seen more often than others.
- The patience counter of early stopping is not restored, unless you set `restore_callback_states_from_checkpoint=True`.

With LoRA, a checkpoint holds the adapter and not the base model, so keep the exact name and version of the base. And copy checkpoints off the machine. A checkpoint on the disk that vanished helps nobody.

**Test it before you need it.** Run 20 steps in one go, with `max_steps=20` and `save_steps=10`. Then start the same run again, stop it by hand after step 10, and resume. Do not set `max_steps=10` for the first half, because that also changes the learning rate schedule. The two loss curves should agree closely after step 10. If there is a jump, something was not restored.

### Five checks the curve cannot do

1. **Print one batch** as a table with its labels (lesson 7.30). It catches a missing mask and a lost end token.
2. **Count shared groups** between training and held-out rows. It catches leaks.
3. **Overfit 8 rows on purpose.** Train on only those until the loss is near zero. If it will not go there, the loop, the labels or the rate is broken.
4. **Compare the first loss with 10.8**, or with $\ln$ of your own vocabulary size. A pretrained model close to that is probably loaded wrongly.
5. **Read ten complete answers**, made with the template your users will get. Look at how they *end*.

## 9. Where it breaks

**1. Smoothing hides the spike.** In a moving average, one terrible batch becomes a gentle bump. Look at the raw line too, and print the rows of any batch whose loss jumps.

**2. The loss becomes `nan`.** Some number got too large to store. Look at the learning rate, then at the number format, since float16 stops at 65,504 (lesson 7.32). A batch in which *no* token counts also does it: the average divides zero by zero.

**3. Picking the best model on the test rows.** Choose the best of 15 saved models by test score, and the test is no longer a test. Choose on held-out rows.

**4. What was never measured.** Both curves are about *your* task. A model can lose other skills while both lines look perfect. Lesson 7.37 measures that.

## Exercises

**1. By hand.** The loss is $\frac{1}{2} a w^2$ with $a = 10$. What is the largest safe learning rate? What happens to $w$ at a rate of 0.1? (Answer: 0.2. At 0.1 the factor is $1 - 1 = 0$, so $w$ lands on the lowest point in a single step.)

**2. By hand.** Three small batches have 20, 30 and 50 tokens that count, with average losses 0.9, 0.4 and 0.2. Find the true average and the average of averages. (Answer: $(18 + 12 + 10)/100 = 0.40$ and $1.5/3 = 0.50$.)

**3. Count.** You have 2,400 rows, small batches of 4, accumulation over 8, and 3 passes. How many updates is that? If warm-up should take 4% of them, how many steps? (Answer: $2{,}400 \times 3 / 32 = 225$ updates, and 9 steps.)

**4. Name the fault.** The training loss falls from 0.5 to 0.02, and the held-out loss from 0.5 to 0.02 as well. Name two explanations, and the check that separates them. (Answer: an easy task, or leaked rows. Count the groups shared by the two sets, then score on fresh rows.)

**5. Harder: a sixth fault.** Shuffle the answers in the training set, so that each question gets the answer of another row. Before you run it, write down what both curves should do in the first pass and after 20 passes. (Hint: the answers are still good SQL, and a model can memorise any pair it sees often enough.)

## Check yourself

<details>
<summary>The training loss keeps falling and the held-out loss has risen for four looks. What do you do?</summary>

Stop, and go back to the model with the best held-out result. Check the score of the task too, because the loss can rise while the answers stay the same.
</details>

<details>
<summary>Why can the held-out loss not reveal a lost end token?</summary>

Its labels come from the same code, so the end token is missing from that average as well. Measure the end token on its own, or read complete answers.
</details>

## Summary

- The learning rate has a hard limit set by the steepest direction. Above it, every step makes things worse.
- Adam's first step moves every weight by the full rate, whatever the gradient. Warm-up keeps those steps small.
- When you accumulate, divide by the tokens of all the small batches together.
- Stop by held-out results, with some patience, and prefer the score of the task to the loss.
- A curve shows faults in the training. Faults in the measuring, such as leaks and wrong labels, need a check of the data.

**Next: [7.34 Preference Tuning: DPO](34-dpo.md).** So far we showed the model one right answer. Often there is no single right answer, only one that people like better. We will train on that.

## Further reading

- [TRL: SFTTrainer](https://huggingface.co/docs/trl/sft_trainer). All the settings used above.
- Goyal and others, [*Accurate, Large Minibatch SGD*](https://arxiv.org/abs/1706.02677) (2017). Where warm-up for large batches was studied carefully.
- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014). Sections 2 and 3 cover the update and its correction.
