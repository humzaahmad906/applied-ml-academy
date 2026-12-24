# 7.18 Serving and Cost

Your assistant works. One user at a time, on your own machine, it feels fine. Then the product manager asks three questions. How long will a user wait when 200 people ask at once? What will a month cost? Should we rent our own GPU?

Most of the answer is arithmetic. We do the sums by hand, so you can rule out bad plans before you spend money.

By the end you will be able to:

- explain why reading a prompt and writing an answer are limited by different things
- work out how much memory each conversation takes, and how many fit on a GPU
- trace static and continuous batching step by step
- work out the cost of a request, and compare an API with your own GPU

**You need:** lessons 7.1 and 7.3. A model is a long list of numbers, and here each number takes 2 bytes (the format is called bfloat16). **Time:** about 2 hours.

The code is in [`code/serving_lab.py`](../code/serving_lab.py). It needs only plain Python. It has not been run for this lesson, and we give no measured speeds. The speeds below are limits on paper, for one model in one number format that writes one token per step. Real servers are slower.

## 1. Two jobs in one request

A request has two parts, and they behave very differently.

**Reading the prompt** is often called **prefill**. The whole prompt is known, so the GPU works on all its tokens at the same time.

**Writing the answer** is called **decode**. The model writes one token, adds it to the text, and runs again for the next one. Token 50 cannot start before token 49 exists. An answer of 200 tokens needs 200 steps, one after the other.

Users notice them separately:

- **Time to first token** (TTFT) is how long they look at an empty screen. It is the wait in the queue, plus the time to read the prompt, plus one writing step.
- **Time per token** is how fast the text appears after that.

## 2. The KV cache

To write a token, the model compares it with every token before it. In each layer, each earlier token offers two lists of numbers for this: a **key**, used to decide how relevant it is, and a **value**, the information it passes on.

The keys and values of old tokens do not change when a new token arrives. So we keep them. This store is the **KV cache**.

What does it save? Take a prompt of 2,000 tokens and an answer of 50. Without a cache, each step processes the whole text again:

$$
2000 + 2001 + \dots + 2049 = 101{,}225 \text{ tokens of work}
$$

With a cache, we process each token once: 2,049. That is 49 times less work. The price is memory.

### How much memory?

For each token we store a key and a value (2 lists), in each of $L$ layers, for each of $H$ key-value heads, with $d$ numbers per head, at $b$ bytes per number:

$$
\text{bytes per token} = 2 \times L \times H \times d \times b
$$

(A **head** is one of several comparisons that a layer makes side by side.)

Let us use a real model, Qwen3-8B. Its [config file](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) says 36 layers, 8 key-value heads and 128 numbers per head. In bfloat16, each number takes 2 bytes:

$$
2 \times 36 \times 8 \times 128 \times 2 = 147{,}456 \text{ bytes}
$$

So every token takes about 147 KB of GPU memory for as long as the request lives. A token is a few letters of text. Its cache is tens of thousands of times bigger.

Watch the head count when you do this for your own model. The same file lists 32 attention heads and only 8 key-value heads, because groups of heads share their keys and values. Use `num_key_value_heads`. Some newer models store less in some layers, and then this formula is only an upper limit.

### How many requests fit?

The model has 8.19 billion weights at 2 bytes each, so 16.4 GB. Take an H100 with [80 GB of memory](https://www.nvidia.com/en-us/data-center/h100/). We keep 10% free for everything else, which is our assumption:

$$
80 \times 0.9 - 16.4 = 55.6 \text{ GB for the cache}
$$

$$
\frac{55.6 \times 10^9}{147{,}456} \approx 377{,}000 \text{ tokens}
$$

So a server has a budget: **how many tokens it can hold at once, over all users.** You can spend it in different ways:

| Each request holds | Cache for each | Requests at once |
|---|---|---|
| 2,050 tokens (2,000 read, 50 written) | 0.30 GB | 183 |
| 8,192 tokens | 1.21 GB | 46 |
| 40,960 tokens, the longest this model lists | 6.04 GB | 9 |

The first two rows hide a trap. A simple server does not know how long an answer will be, so it reserves the maximum for everyone. If it reserves 8,192 tokens and the requests use 2,050, it holds 46 requests where 183 would fit. The fix is to give out memory in small blocks, only when they are needed, as an operating system does. This is **PagedAttention**, the idea behind the [vLLM](https://arxiv.org/abs/2309.06180) server.

## 3. What limits the speed?

### Writing is limited by memory speed

To write one token, the GPU must bring every weight out of its memory once, and the cache too. The H100 page lists 3.35 TB per second. So one step for one request with 2,000 tokens in its cache takes at least

$$
\frac{16.38 + 0.29 \text{ GB}}{3350 \text{ GB per second}} = 5.0 \text{ ms}
$$

That is 200 tokens a second at the very best. The calculation is small. The GPU spends its time waiting for memory.

Now put 32 requests in the same step. **The weights are read once and shared by all of them.** Only the cache grows, to $32 \times 0.295 = 9.44$ GB:

$$
\frac{16.38 + 9.44}{3350} = 7.7 \text{ ms}
$$

The step is about 1.5 times as long, and it produces 32 tokens and not 1.

| Requests in the step | Step, at least | Tokens a second for each | Tokens a second in total |
|---|---|---|---|
| 1 | 5.0 ms | 201 | 201 |
| 8 | 5.6 ms | 179 | 1,430 |
| 32 | 7.7 ms | 130 | 4,152 |
| 128 | 16.2 ms | 62 | 7,922 |

This is why serving many users together is so much cheaper. It is also a trade: each user gets slower while the total goes up. At large batches the calculation starts to matter too, so do not plan with the last row.

### Reading is limited by calculation

When it reads a prompt, the GPU uses each weight for all the tokens at once, so fetching the weights is no longer the slow part. The calculation is. Each token needs about two operations per weight, one multiplication and one addition. For 2,000 tokens:

$$
2 \times 8.19 \times 10^9 \times 2000 = 3.28 \times 10^{13} \text{ operations}
$$

The H100 page gives 1,979 trillion bfloat16 operations a second, with a note that this is "with sparsity", a trick that skips zeros. Normal models do not use it, so we take half, 990 trillion. The prompt needs at least $3.28 \times 10^{13} / 9.9 \times 10^{14} = 33$ ms.

So reading costs at least 0.017 ms a token, and writing for one user costs at least 5 ms a token. Alone on a GPU, writing a token takes about 300 times longer than reading one. Written tokens also cost more in every price list in section 5.

## 4. Batching

A **batch** is a group of requests that share each step. The question is how to form the group.

**Static batching** collects a group, runs it until everyone is finished, and then takes the next group. **Continuous batching** looks at the group after *every step*. If a request has finished, a waiting one takes its place at once. The idea was published as [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) in 2022.

### Trace it by hand

Here is a made-up example. The server has 2 slots, and four requests are waiting. A needs 2 steps, B needs 6, C needs 3 and D needs 1. We ignore reading time.

![Two slots filled by four requests, with static and with continuous batching](../images/batching.svg)

**Static.** A and B start. A is done after step 2, but its slot stays empty until B finishes at step 6. Then C and D run in steps 7 to 9. Two slots for 9 steps make 18 places, and the four requests filled $2 + 6 + 3 + 1 = 12$ of them. That is 67%.

**Continuous.** A leaves after step 2 and C takes its slot at step 3. C leaves after step 5 and D runs in step 6. Everything is done in 6 steps, and all 12 places are used.

Look at what the users see:

| Request | First token, static | First token, continuous |
|---|---|---|
| A | step 1 | step 1 |
| B | step 1 | step 1 |
| C | step 7 | step 3 |
| D | step 7 | step 6 |

With static batching, D wanted one token and waited six steps for it, because of B, a stranger with a long answer.

### When does it help?

A static batch lasts as long as its longest answer. With $n$ slots and answer lengths $w_1 \dots w_n$, the share of places used is

$$
\text{share used} = \frac{w_1 + \dots + w_n}{n \times \max(w)}
$$

If all answers have the same length, this is 1, and static batching wastes nothing. The gain comes from **uneven** lengths. Our 7.1 till, where every reply is a short value, would gain little inside a batch. A chat, where one user gets "yes" and the next gets an essay, gains a lot.

There is a cost. When a new request joins, its prompt must be read, and the others wait while that happens. By the sum in section 3, a prompt of 20,000 tokens holds everyone up for at least a third of a second. Servers reduce this by cutting long prompts into pieces and mixing them with writing steps. Servers such as vLLM do all this for you.

### With pictures there is a third job

> Read this part after lesson 7.23, which shows how a picture becomes tokens. Nothing else in this lesson needs it.

A vision model (lesson 7.23) first runs an **image encoder**, before it can read the prompt. So the first token now waits for three things: encoding, reading and one writing step. On a shared GPU, a user who sends ten pages also holds up users who only typed a line.

Large services can move this job to machines of its own. [Lesson 6.29](../../06-llms-from-scratch/intermediate/29-serving-internals.md) splits reading from writing in the same way, and there the cache that must travel is large. How much must travel here? Take [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json), whose language part has the same sizes as our Qwen3-8B, and a page of 832 tokens. The encoder hands over 4,096 numbers for each token. This model also passes on results from three earlier encoder layers, so four such vectors:

$$
832 \times 4 \times 4096 \times 2 \text{ bytes} = 27.3 \text{ MB}
$$

The KV cache for the same page is $832 \times 147{,}456 = 122.7$ MB, 4.5 times more. So this is the cheaper place to cut. Over an example link of 1.25 GB per second, it takes 22 ms.

![A page is encoded, then the prompt is read, then the answer is written; the cut lies between encoding and reading](../images/three-jobs.svg)

Text requests never pass the image encoder, and the cut lies where the least data crosses.

What you gain:

- **Each part grows alone.** *Example:* 10 requests a second with 3 pages each are 30 pages. If your test shows that one encoder GPU handles 50 pages a second, it is 60% busy, and one is enough, however many GPUs write.
- **Text requests skip the queue** for the encoder.
- **Pages can be kept.** If five questions come about one page, the encoder runs once. Prefix caching (next section) also saves this, but only if everything before the page is the same.

What you pay: another service that can fail, a second number to plan, and the transfer. vLLM [supports it](https://docs.vllm.ai/en/latest/features/disagg_encoder/) (checked 23 December 2026). The [EPD paper](https://arxiv.org/abs/2501.05460) (2025) reports up to 71% less time to first token. That is its best case, not a promise.

With one GPU, or few pictures, do not split. Send smaller pictures or crop them first (lesson 7.23). That cuts the encoding, the reading *and* the cache.

## 5. What a request costs

The formula comes from lesson 7.1. With $r$ tokens read, $w$ written, and prices $p_r$ and $p_w$ per million:

$$
c = \frac{r\,p_r + w\,p_w}{1{,}000{,}000}
$$

### Do not read the same text twice

Most requests begin with the same text: your rules, your examples, your schema. The keys and values for that text are the same each time, so the server can keep them. This is **prefix caching**. If $h$ of the $r$ tokens are found in the cache at price $p_h$:

$$
c = \frac{(r - h)\,p_r + h\,p_h + w\,p_w}{1{,}000{,}000}
$$

The word *prefix* matters. The saved text must match **from the first token**. A key depends on everything before it, so one changed token makes all later ones useless. If your prompt starts with today's date and time, nothing is ever reused. Put what never changes first, and the customer's message last.

Here are real prices. All were read on 23 December 2026, from [Together AI](https://www.together.ai/pricing) and [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), in dollars per million tokens. The last two columns are our sums for one million requests with 2,000 tokens read and 50 written. In the last column, 1,800 of the 2,000 come from the cache.

| Model | Read | Read from cache | Written | A million requests | With cache |
|---|---|---|---|---|---|
| Qwen3.5 9B (Together) | 0.17 | not listed | 0.25 | \$352.50 | |
| DeepSeek V4.1 Flash (Together) | 0.30 | 0.006 | 1.20 | \$660.00 | \$130.80 |
| Claude Haiku 5.5 (Anthropic) | 0.10 | 0.01 | 0.50 | \$225.00 | \$63.00 |
| Claude Sonnet 5.6 (Anthropic) | 2.00 | 0.10 | 10.00 | \$4,500.00 | \$1,080.00 |

Check one by hand, Sonnet with the cache: $200 \times 2.00 + 1800 \times 0.10 + 50 \times 10.00 = 400 + 180 + 500 = 1080$.

Three warnings before you compare rows:

- **The models are not equally good.** A cheap wrong answer is not cheap. Score them on your own test first (lesson 7.5).
- **They cut text differently.** Count with each model's own tokenizer.
- **The cache column is a best case.** Anthropic charges extra to *write* to the cache (\$2.50 per million for Sonnet 5.6, for a cache that lasts 5 minutes). There is also a minimum length. If your requests are far apart, you pay for writing and never read it back.

One more discount: Anthropic's page takes 50% off work that can wait, sent through its Batch API.

Prices change often. In the lab they are a small table at the top of the file. Put in your own.

### Find where the money goes

Before you change the model, split the bill. For the Sonnet row without a cache, reading costs $2000 \times 2.00 = 4000$ and writing costs $50 \times 10.00 = 500$. So 89% is the prompt. Asking for shorter answers would save almost nothing. Shortening the prompt, or caching it, saves nearly everything there is to save.

## 6. API or your own GPU?

An API charges for tokens. A GPU charges for hours, busy or not. So turn the hours into tokens. If the GPU costs $G$ dollars an hour and writes $s$ tokens a second while it is busy, and it is busy a share $u$ of the time, then

$$
\text{dollars per million tokens} = \frac{G}{3600\,s\,u} \times 1{,}000{,}000
$$

Together lists one H100 at \$5.49 an hour. Suppose your load test shows 2,000 tokens a second. (An assumption for the example. Measure your own, with your own mix of prompts.)

| Busy | Dollars per million tokens written |
|---|---|
| 100% | 0.76 |
| 50% | 1.53 |
| 20% | 3.81 |
| 5% | 15.25 |

**The share of time it is busy matters more than the price of the GPU.** An office tool used eight hours a day, five days a week, is busy at most 24% of the week, even if the queue is always full in those hours. An API provider mixes many customers, so it can keep its machines fuller.

The table leaves out a second machine, in case the first one fails, and the people who look after them.

Your own GPU can still be right:

- the volume is high and steady
- the data may not leave your building
- you need your own tuned model, and nobody serves it by the token

### Back to the 20 million requests

In lesson 7.1 we asked whether one machine can carry 20 million requests a month. Start with paper, with Qwen3-8B as a stand-in. A month has $730 \times 3600 = 2.63$ million seconds:

$$
\frac{20{,}000{,}000}{2{,}628{,}000} = 7.6 \text{ requests a second, on average}
$$

**With the long prompt** (2,000 tokens read, 50 written):

- Reading takes at least 33 ms each, so $7.6 \times 0.033 = 25\%$ of every second.
- Writing needs $7.6 \times 50 = 380$ tokens a second. The limit for a full group of 32 was 4,152, so that takes about 9%.
- Together, 34% of what the machine can do on paper.

But traffic is not flat. Say the busiest hour has three times the average. Then we need just over 100% of the limit. Larger groups write faster, but with 128 the same sum still gives about 90%, and real servers stay below their paper limits. **Do not plan on one machine**, unless prefix caching removes most of the reading.

**With the tuned model** the long prompt is gone. Say the message alone is 200 tokens. Reading drops to 2.5%. The cache is smaller too, so a group of 32 can write at most about 6,100 tokens a second, and writing takes about 6%. In the busiest hour we need about 26% of the paper limit. That *might* work.

Paper can rule a plan out. To prove that it works, you need a load test.

## 7. The experiments

### A simulation of batching

We chose those four requests to make the point clear. What happens with thousands that arrive at random times? The lab has a small **simulation**. It runs no model. It moves a clock forward by the paper limits from section 3.

- **Traffic:** 2,000 made-up requests per run, with prompts of 200 to 2,000 tokens. Most answers are short and a few are very long. They arrive at random, at 2, 5, 10 or 20 a second.
- **Compared:** static and continuous batching with 32 slots, on exactly the same requests.
- **Scores:** the share of slots in use, tokens a second, and the wait for the first token, for the middle request and for the slowest 5%.
- **Range:** each setting runs on 5 different sets of traffic, and we print the lowest and highest result.

> Run it yourself: `python code/serving_lab.py`

How to read it:

- **Look at each rate separately.** At a low rate there may be few requests to group, and the two methods may look alike. Then the traffic is too light for batching to matter.
- **If the wait keeps growing with a longer run,** requests arrive faster than they leave. No batching method fixes that. You need more machines or shorter prompts.
- **If tokens a second are the same for both,** both kept up with the traffic, so the arrivals set the number and not the server.

Its clock uses paper limits, so use it to see *how* the two methods differ. Never quote its speeds as if a GPU had produced them.

### A real load test

To answer the question from section 6, start a server on the machine you plan to rent, and send it the traffic of your busiest hour. vLLM has a [test tool](https://docs.vllm.ai/en/latest/benchmarking/cli/) for this. Three times 7.6 is about 23 a second:

```bash
vllm serve Qwen/Qwen3-8B
```

> Run it yourself: `vllm bench serve --backend vllm --model Qwen/Qwen3-8B --endpoint /v1/completions --dataset-name random --random-input-len 200 --random-output-len 50 --ignore-eos --request-rate 23 --num-prompts 5000`

`--ignore-eos` makes every answer the full 50 tokens. The tool reports requests and tokens a second, and the time to first token with its middle and slowest 1%. Decide what is acceptable **before** you run it, for example "99 of 100 users see the first token within one second". Then raise the rate until that breaks. The last rate that passed is what the machine can carry.

If it fails at 23, you need more machines, and the sum in lesson 7.1 must be done again. Random text has no shared prefix, so a test with your own prompts is better still.

## 8. Where it breaks

**The average hides the peak.** A bill uses the average. A queue forms at the peak. Do each sum with the right one.

**One user takes the server.** A single request with a very long prompt can use the memory of 20 normal ones. Set a limit on prompt length and on tokens written, for every request.

**A cache that never hits.** Somebody adds the user's name to the first line of the prompt, and the bill goes up without any error. Log the number of cached tokens (lesson 7.20) and watch it.

## Exercises

**1. Another model.** Qwen2.5-1.5B, the model from lesson 7.1, has 28 layers, 2 key-value heads, and 128 numbers per head. How many bytes of cache does a token need in bfloat16? (Answer: $2 \times 28 \times 2 \times 128 \times 2 = 28{,}672$ bytes.)

**2. How many fit?** A 24 GB card runs Qwen3-8B. The weights take 16.4 GB, and you keep 10% free. How many requests of 2,050 tokens fit? (Answer: $24 \times 0.9 - 16.4 = 5.2$ GB. Each needs 0.302 GB, so 17.)

**3. Trace it.** Two slots, and four requests with 4, 1, 1 and 4 steps, in that order. How many steps do static and continuous batching take? (Answer: static takes $4 + 4 = 8$. Continuous takes 6: the first request uses slot 1 for steps 1 to 4, slot 2 runs the two short ones in steps 1 and 2, and the last one runs there in steps 3 to 6.)

**4. Cost.** On Claude Haiku 5.5, a request reads 5,000 tokens and writes 400. What do 100,000 requests cost without a cache? And if 4,500 tokens come from the cache each time? (Answer: \$0.0007 each, so \$70. With the cache, $500 \times 0.10 + 4500 \times 0.01 + 400 \times 0.50 = 295$ dollars per million requests, so \$29.50.)

## Check yourself

<details>
<summary>The first token is slow, but after that the text appears quickly. Where do you look?</summary>

At the queue and at the length of the prompt. Writing is fine. Try prefix caching, a shorter prompt, or more machines if requests are waiting.
</details>

<details>
<summary>Why does a group of 32 not take 32 times as long as one request?</summary>

The slow part of a writing step is fetching the weights from memory, and one fetch serves the whole group. Only the cache grows with each request.
</details>

<details>
<summary>Your GPU costs less per token than the API at full load. Is it cheaper?</summary>

Only if you can keep it busy. Work out the cost with your real share of busy hours, and add the people and the spare machine.
</details>

## Summary

- Reading a prompt is limited by calculation, and writing an answer by memory speed. Users feel them as two different waits.
- The KV cache takes $2 \times L \times H \times d \times b$ bytes a token. It decides how many users fit on a GPU.
- A group shares the cost of fetching the weights. Continuous batching keeps the group full when answers differ in length.
- Split the bill into reading and writing before you try to cut it. Keep the unchanging text at the start of the prompt.
- Your own GPU pays only when it stays busy. Rule things out on paper, then load test what is left.

**Next: [7.19 Choosing a Model](19-choosing-a-model.md).** The prices in this lesson differ by a factor of twenty. Next we decide when the cheap model is good enough, and when its mistakes cost more than it saves.

## Further reading

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (2023). The paper behind vLLM.
- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (2022). Continuous batching.
