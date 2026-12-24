# 7.40 Project 4: A Small Model Against a Big Prompt

You have a task that works. A larger model reads a long prompt full of rules and examples, and writes JSON. Every request sends that prompt again. Someone says: "We could tune a small model for this. It would be faster and cheaper."

Maybe. The small model may also be worse, or never pay for itself. In this project you find out, with a test that could go either way.

By the end you will have:

- a small model tuned with LoRA for one narrow job
- a larger model with a long prompt that had a fair chance to win
- one table with quality, time and cost, and a decision whose rule was fixed before you saw a score

**You need:** lessons [7.3](../beginner/03-reliable-output.md), [7.30](30-training-data.md), [7.31](31-lora.md) and [7.37](37-did-it-get-better.md). **Time:** about a day, most of it reading outputs and writing the report.

The code is in [`code/project_small_model/`](../code/project_small_model/). It has not been run for this lesson, so there are no scores here. You will fill them in yourself.

## 1. The task

We stay with the tool hire shop from lesson 7.3. A customer writes a message. We return three checked fields:

```
Our garage is on Green Street, please leave the floor sander there. 9 days.

{"tool": "floor sander", "days": 9, "delivery": true}
```

- `tool` is one of six names.
- `days` is a whole number from 1 to 30, or `null` if the customer does not say.
- `delivery` is true only if we must bring the tool.

The `check` function from lesson 7.3 decides whether a reply is **valid**. We wrote the messages, so we also know how many replies are **correct**: valid, with all three fields right.

## 2. The three systems

| Name | Model | Prompt |
|---|---|---|
| `large-prompt` | Qwen2.5-1.5B-Instruct | long: fields, rules and examples |
| `small-tuned` | Qwen2.5-0.5B-Instruct, tuned with LoRA | one line |
| `small-prompt` | Qwen2.5-0.5B-Instruct, not tuned | the same long prompt |

The contest is between the first two. The third answers a different question: did the tuning do anything?

Both models come from earlier lessons. "Large" here means three times as many parameters, small enough for a laptop. At work your large model will probably be far bigger. **This result will not carry over**, so run it again with the model you would really use.

**Without a GPU.** `python code/project_small_model/data.py` and `python code/project_small_model/cost.py` need no model. Both models also run on a CPU, only slowly. Training is the slowest part: 108 steps for each of three learning rates. Do the prompts first, then leave `tune` running overnight. If your computer cannot finish it, try one learning rate: set `RATES = (3e-4,)` in `project.py`. Then give the prompt one try as well, for example `SHOTS = (8,)`, so that the contest stays fair, and say so in the report. No paid account is needed.

## 3. Rule out leaks first

A tuned model can score well by remembering. [Lesson 7.7](../beginner/07-embeddings.md) showed how a careless split flatters a trained model, and [lesson 7.30](30-training-data.md) did the same for chat data.

Each message is a **wording** with a tool and a number filled in:

```
I need a {tool} for {n} days. Can you drop it at my house?
```

Swap "water pump" for "tile cutter" and you have a new message, but not a new problem. A random split of messages would put such copies in both training and test. We split by wording:

| Split | Wordings | Messages | Used for |
|---|---|---|---|
| Training | 48 new ones | 288 | LoRA training, and the examples in the long prompt |
| Development | the 20 from lesson 7.3 | 120 | every choice we make |
| Test | 40 new ones | 240 | opened once, at the end |

Each wording appears with all six tools, so 48 wordings give $48 \times 6 = 288$ messages.

The lesson 7.3 wordings are only for development, because you may have changed a prompt after seeing one fail.

Three details matter:

1. **The examples in the long prompt come from the training wordings.** An example copied from the test set is a leak too, even though nothing was trained.
2. **The code checks the split.** `check_leaks` refuses to continue if one message is in two splits, or if two wordings in different splits share 60% or more of their words. Shared words are counted after removing the tool and turning every number into the same symbol.
3. **A word check is not enough.** "Drop it at my house" and "leave it at our place" share almost no words and ask for the same thing. Read the lists in `data.py` too.

```bash
python code/project_small_model/data.py
```

This needs no model weights. It prints the closest pair of wordings between each two splits. Decide whether you agree that they are different.

One thing is shared on purpose: the six tool names. The shop has a fixed list, and both systems will see it. So this test says nothing about a seventh tool. In the long prompt you would add a name. The tuned model has only seen six.

## 4. Fix the pass mark now

Write your rule before any score exists. Here is ours. The small model replaces the large one only if all three are true:

1. **Quality.** On correct replies, the low end of the paired 95% range is above $-0.05$. In words: we are fairly sure that we lose less than 5 points.
2. **Time.** Its slow requests are not slower. We compare **p95**, the time that 95% of requests stay under.
3. **Cost.** It pays back what it cost to build within the number of requests we expect in six months.

Why 5 points? Because in our imagined shop a person confirms each booking, so a wrong field costs a minute, not a customer. If nobody checks, choose a smaller margin. [Lesson 7.37](37-did-it-get-better.md) says more about margins.

### Can this test see a 5 point loss?

Messages from one wording are near copies, so we first average inside each wording. That leaves 40 separate pieces of evidence, not 240. For each wording we take the difference between the two systems. If those 40 differences have a mean $\bar d$ and a standard deviation $s$, the range is roughly

$$
\bar d \pm 1.96 \, \frac{s}{\sqrt{40}}
$$

Try it with made-up values, $\bar d = -0.02$ and $s = 0.15$. The square root of 40 is 6.32, so the half-width is $1.96 \times 0.15 / 6.32 = 0.046$. The range is $-0.066$ to $+0.026$.

The low end is below $-0.05$, so the small model does **not** pass, even though it seems to lose only 2 points.

If the two systems were truly equal, we would need $1.96 \, s / 6.32 < 0.05$, so $s < 0.161$, to pass. If they often disagree on whole wordings, 40 is too few. The answer is then "we cannot tell", and the cure is more test wordings, not more tools per wording.

## 5. Give both sides a fair chance

A lazy prompt makes any tuned model look good, and the other way round. So each side gets three tries, scored on the development data.

**Step 1. The long prompt.** It starts from the prompt of lesson 7.3. We add rules for the traps, such as "ignore house numbers and numbers they have corrected". Then we try 0, 8 and 24 worked examples:

> Run it yourself: `python code/project_small_model/project.py prompts`

If the prompt has an obvious hole, fix it now and run again. Count your tries and report the number. If the prompt gets ten, the small model deserves ten as well.

**Step 2. The small model.** We train on the 288 messages with a LoRA adapter of rank 16. `encode` from lesson 7.30 makes sure that only the answer and its end token count in the loss.

We train for 3 passes with 8 messages per step, so one run is $288 \times 3 / 8 = 108$ steps. We do it with the code of lesson 7.31, at three learning rates and keep the adapter with the best development score:

> Run it yourself: `python code/project_small_model/project.py tune`

If a loss looks strange, [lesson 7.33](33-the-training-run.md) shows how to read it. A very low training loss proves little: the model can learn 48 wordings by heart. The script prints the score on training and development messages, so you can compare them.

**Why a one-line prompt for the small model?** The rules are now in its weights, so it does not have to read them each time. That is where a saving would come from. But it has a price. To change a rule in the long prompt, you edit a sentence. To change it in the tuned model, you fix the labels and train again.

## 6. Open the test set once

First write down the chosen number of examples and the chosen learning rate. Then:

> Run it yourself: `python code/project_small_model/project.py test small-prompt && python code/project_small_model/project.py test large-prompt && python code/project_small_model/project.py test small-tuned && python code/project_small_model/project.py report`

The script refuses to test a system twice. If you change something after seeing a test score, write new test wordings.

What the script does for a fair result:

- **Same rows, same order.** All systems answer the same 240 messages. The comparison is paired: `compare_models` from lesson 7.37 looks at the difference on each wording, not at two separate averages.
- **Same number format.** The adapter is merged into the small model, which goes back to the format the others use.
- **One request at a time**, after a short warm-up. Each request gets its own time, so we can report the median and p95.

That last choice has a limit. A busy server answers many requests together, and [lesson 7.18](../intermediate/18-serving-and-cost.md) explains why that changes the cost per request. Do not turn these times into a monthly bill. Measure requests per second under load for that.

## 7. The cost sum

You pay the **fixed cost** once: labelling, training, and somebody's working time. You pay the **running cost** on every request.

Let $F$ be the fixed cost, $c_L$ the cost of one request with the large model, and $c_S$ the cost with the small one. After $N$ requests we have saved $N(c_L - c_S)$. We are even when that equals $F$:

$$
N = \frac{F}{c_L - c_S}
$$

If $c_S$ is not smaller than $c_L$, there is no such $N$.

### One example by hand

**These settings are examples, not measurements.** Here the large model is a hosted one, because that is the usual case at work. The prices are one row of the table in [lesson 7.18](../intermediate/18-serving-and-cost.md), read there on 23 December 2026: \$0.30 per million tokens read, \$0.006 if they come from the cache, and \$1.20 per million written.

**Large model.** Say the long prompt and message are 1,200 tokens and the answer is 25:

$$
c_L = \frac{1200 \times 0.30 + 25 \times 1.20}{1{,}000{,}000} = \frac{360 + 30}{1{,}000{,}000} = \$0.00039
$$

That is \$390 per million requests.

**Small model.** Say we rent a GPU at \$0.80 an hour, it handles 20 requests a second when busy, and it is busy 25% of the time. In one hour it answers $20 \times 3600 \times 0.25 = 18{,}000$ requests:

$$
c_S = \frac{0.80}{18{,}000} = \$0.0000444
$$

That is \$44.44 per million.

**Fixed cost.**

| Item | Sum | Cost |
|---|---|---|
| Labelling 288 training messages, 1 minute each | 4.8 hours at \$25 | \$120.00 |
| Three training runs, half an hour each | 1.5 hours at \$0.80 | \$1.20 |
| Building and testing | 8 hours at \$60 | \$480.00 |
| **Total** | | **\$601.20** |

In this example, people are the cost, not the training. We left out the labels for development and test data, because you need those to trust the large model too.

**Break-even.**

$$
N = \frac{601.20}{0.00039 - 0.0000444} \approx 1{,}740{,}000 \text{ requests}
$$

### Three things that can spoil the sum

**The prompt cache.** Most of the long prompt never changes. If 1,100 of the 1,200 tokens come from the cache, the large model costs $100 \times 0.30 + 1100 \times 0.006 + 25 \times 1.20 = 30 + 6.6 + 30 = 66.6$ dollars per million requests. The saving falls from \$345.56 to \$22.16 per million, and the break-even point moves to about 27 million requests. **Try the cache before you train anything.** It may give you most of the saving for no work.

**A quiet GPU.** We assumed 18,000 requests an hour. That is 432,000 a day. A rented GPU costs the same when it sleeps. Left on all day it costs $24 \times 0.80 = \$19.20$. The large model without a cache could answer $19.20 / 0.00039 \approx 49{,}000$ requests for that money. Below that number per day, the small model on its own GPU costs more every single day, and the break-even point does not exist.

**Keeping it alive.** Rules change, customers write in new ways, and each time somebody labels and trains again. If that happens every three months, you must reach break-even within three months.

Put your own numbers at the top of `cost.py` and run it:

```bash
python code/project_small_model/cost.py
```

Take the token counts from the `read` and `written` columns of your report. Requests per second come from a load test.

## 8. The report

Copy this and fill it in. Keep it to one page.

**Choices, made on development data**

| | Tried | Chosen | Development score |
|---|---|---|---|
| Examples in the long prompt | 0, 8, 24 | fill in | fill in |
| Learning rate | 0.0001, 0.0003, 0.001 | fill in | fill in |

**Test set, 240 messages from 40 wordings**

| | Valid | Correct | Invented days | Tokens read | Median time | p95 time |
|---|---|---|---|---|---|---|
| `large-prompt` | | | | | | |
| `small-tuned` | | | | | | |
| `small-prompt` | | | | | | |

**The decision**

| Rule | Result | Passed? |
|---|---|---|
| Quality: low end of the range above $-0.05$ | fill in the change and its range | |
| Time: p95 not slower | fill in | |
| Cost: break-even within six months | fill in the break-even and the expected requests | |

Then write what you will do, which failures worry you, and what would change your mind.

"Invented days" counts messages where the customer gave no length and the model wrote a number anyway. It passes `check`, so nothing stops it.

### How to read each outcome

`report` prints one of four verdicts for the quality rule.

**"Better".** The whole range is above zero. Now check time and cost. If it never pays back, you are buying quality, so say that.

**"No loss above the margin".** The quality rule is passed. That does not show that the two are equal. Time and cost decide.

**"Cannot tell".** The range includes both zero and a loss you would not accept. The rule is not passed. Keep the large model, or write more test wordings.

**"Worse".** The whole range is below zero. The small model lost. **Say so in the first line of the report**, and then explain why. Read the disagreements at the end of the output and sort them into piles:

- *It fails on the wordings it has never seen anything like.* Compare the training and development scores that `tune` printed. If training is much higher, it learned the wordings and not the task. It needs more varied messages.
- *It fails on the same traps in training and in the test.* Then it did not learn the task at all. Look at the learning rate and the rank, or try a bigger model.
- *It fails where the label is doubtful.* Then fix the labels, for both systems, and test on new wordings.
- *The large model is simply good at this.* Then the prompt was the right tool. That is a useful result.

One case needs care. A range such as $-0.04$ to $-0.01$ is "worse", but its low end is above $-0.05$, so it passes the quality rule. The loss is real and smaller than the one we agreed to accept. Report both facts. If the low end is below $-0.05$, the rule says no, however cheap the model is. Do not change the rule for this decision.

If the range between `small-prompt` and `small-tuned` includes zero, you cannot say that tuning improved quality. What it certainly gives you is a shorter prompt.

## 9. Where this breaks

**We wrote the messages.** Real customers make typing errors, ask for two tools, and change the subject. Our training and test wordings may also share habits that no word check can see. At work, test on real messages, labelled by hand and with personal details removed.

**One training run per setting.** Another random seed gives another adapter. Our range covers the choice of test wordings, not the luck of training. If the decision is close, train three seeds and report all three.

## 10. Going further

1. **Allow only valid JSON.** Pass `grammar=make_grammar()` from lesson 7.3 to `ask`, for all systems. Invalid replies should disappear. Does the gap in correct replies change?
2. **How much data do you need?** Train on 12, 24 and 48 wordings and compare development scores. Is it still rising at 48?
3. **Use both.** Let the small model answer first, and send a reply that fails `check` to the large one. Work out the new cost per request. A valid but wrong reply is never sent on.

## Check yourself

**The change in correct replies is −0.01, with a range from −0.08 to +0.06. The margin is 0.05. Does the small model pass?**
<details><summary>Answer</summary>
No. The low end, −0.08, is below −0.05. A loss that matters is still possible. The verdict is "cannot tell", and the cure is more test wordings.
</details>

## Summary

- Split by what makes examples alike. Here that is the wording, not the message.
- Fix the rule before you open the test set. Give both sides the same number of tries.
- A tuned model must pay back its fixed cost. A prompt cache or a quiet GPU can remove the saving.
- If the small model loses, say so first. Then explain why.

**Next: [7.41 Other Ways to Build a Vision Model](41-other-vlm-designs.md).** We go back to pictures, with three requests that the usual design cannot meet: an album of 200 photos, a box around each damaged parcel, and one moment in an hour of video.
