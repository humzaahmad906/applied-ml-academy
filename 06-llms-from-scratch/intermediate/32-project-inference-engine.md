# 6.32 Project 3: A Small Inference Engine

Your story model can write for one person. Now 32 people ask for a story, and they do not wait for each other: two new requests arrive at every step. The server you have, `generate` from lesson 6.12, answers one request after the other. The last person waits for 31 stories first, and during all that time almost every call of the model carries a single token.

In this project you build the server that fixes this. It runs many requests in one call, keeps their caches in a fixed number of blocks, and pushes a request out when the blocks run short. The hard condition: **every request must get exactly the text that it would get alone.**

**You need:** the KV cache ([lesson 6.12](../beginner/12-kv-cache.md)), profiling ([6.16](16-find-the-slow-part.md)), quantisation ([6.29](29-quantised-inference.md)), and above all blocks, preemption and chunked prefill ([6.30](30-serving-internals.md)). A trained model from [Project 1](../beginner/13-project-story-model.md) or [Project 2](19-project-modern-model.md) is better, but not required. **Time:** two to three days.

The code is in [`code/project_engine/`](../code/project_engine/engine.py). All given parts, and a complete engine that is not in the repository, were tried on a laptop CPU with random weights. They have not been run with a trained model or on a GPU.

## 1. The brief and the three marks

There are two workloads with the same 32 requests. Prompts have 20 to 120 tokens, answers up to 20 to 100. In `steady` the server has 448 cache blocks of 16 tokens, enough for everybody. In `tight` it has 48. One call of the model may carry at most 128 tokens. This is the **token budget**.

Decoding is greedy: always the best token. Then each request has one right answer. With free sampling, a different text could be luck or a bug.

| Mark | What must be true |
|---|---|
| **1. Same text** | in both workloads, each request gets the tokens that one-at-a-time decoding gives. One exception: a near tie, see below |
| **2. Memory** | in `tight`, all requests finish with 48 blocks, and no error escapes from the block pool |
| **3. Work** | in `steady`, the engine calls the model at most a third as often as one-at-a-time decoding |

These marks are fixed. Do not change `check.py` or the workloads after you have seen a result.

### Why a tie is allowed

A computer rounds after each addition, so the order of additions changes the last digits. A product for 30 tokens together may add in another order than a product for one token. Horace He and Thinking Machines Lab explain this in [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025): the result for your request can depend on how many other requests are in the batch.

If two tokens have almost the same score, a tiny change can swap them, and from there on the two texts differ.

So the check does this: at the first token that differs, it computes the scores again and looks at how far the engine's token is below the best one. Less than 0.001 is a **near tie**. It is counted and printed, and the rest of that request is not compared. More than 0.001 is a **fault**. A bug does not hide in this rule, because a bug has no reason to choose the second-best token by a hair.

## 2. What you get

| File | What it does | Where you know it from |
|---|---|---|
| `workload.py` | the 32 requests: the beginnings of validation stories, or random tokens if there are none | Project 1 |
| `reference.py` | serves them one by one, and counts the calls | `generate`, lesson 6.12 |
| `model_runner.py` | the cache tensors, the block pool, and one call for many requests | lessons 6.12 and 6.30 |
| `check.py` | the marks, the int8 copy, the profile | lessons 6.16, 6.20 and 6.29 |
| `engine.py` | **yours.** It starts as an engine that is right and slow | |
| `report.md` | the form for your report | |

`check.py` takes the first model that it finds: rung E of Project 2, seed 0; then Project 1, seed 0; then random weights. With random weights the text means nothing, but the marks still do: a wrong position or a wrong block changes the scores of a random model too.

### One call for many requests

`forward_batch(model, items, kv)` is the heart of the given code. An **item** is one request's share of a call: its new tokens, the position where they start, and its block table. The call returns, for each item, the scores after its last new token.

Items have different lengths. One may bring 1 token, another 90. How can they share a call without padding? Look at what each part of the model needs:

- **Norms, projections, feed-forward:** every token on its own. So all tokens of all items go into one long list, and one matrix product serves them all.
- **Attention:** a token must see its own request's cache, and nobody else's. So this part runs item by item.

```python
x = model.embed(all_new_tokens)                        # [N, d_model]
for layer, block in enumerate(model.blocks):
    q, k, v = project(block.attn_norm(x))              # all items together
    for item in items:
        kv.write(layer, item.table, item.start, item.k, item.v)
    y = torch.cat([attend(item.q, *kv.read(layer, item.table, item.end)) for item in items])
    x = x + block.attn.out(y)                          # together again
    x = x + block.ffn(block.ffn_norm(x))
```

(Shortened. The real function also adds positions.) The idea is known as **selective batching**, from the [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) (2022). The same paper schedules one *step* at a time, so that a finished request leaves at once and a new one joins at once. You will build that.

### A block may be found only when it is full of numbers

In lesson 6.30, a block could be found by other requests as soon as its tokens were listed. That was fine there, because listing and filling were the same act. In an engine they are not. `start` lists the whole prompt at once, but with chunked prefill the numbers may arrive several steps later. If a request finds a block in between, it reads zeros, or the keys of a stranger who had the block before.

So you get `FilledPool`, a small child of `BlockPool`. Its blocks can be found only after `pool.written(seq, upto)` says that the model has filled them. The given `_call_model` does this for you, right after the call.

## 3. By hand, before you write code

**Calls.** The 32 prompts have 2,251 tokens, and the answers have at most 1,942. The reference needs one call per new token, because the call that reads the prompt also gives the first one. So it needs up to **1,942 calls** (fewer if stories end early), and mark 3 allows $1{,}942 / 3 = 647$.

What is the best an engine can do? Two limits:

- **The budget.** All prompts must be read, and every new token except each request's last one must be fed back: $2{,}251 + 1{,}942 - 32 = 4{,}161$ tokens. At 128 per call that is $4{,}161 / 128 = 32.5$, so at least 33 calls.
- **The longest request.** One request writes 100 tokens, one per call, and arrives after 11 steps. So the engine cannot be done before call $11 + 100 = 111$.

The second limit decides. A good engine lands not far above 111, and the mark at 647 is generous.

**Memory.** For rung E, lesson 6.17 gave 1,536 bytes of cache per token in 16 bits. A block of 16 tokens has 24,576 bytes. Our engine computes in 32 bits, so double it: 49,152 bytes. (Project 1's model has four times as many key-value heads, so four times as much.) The longest request needs 14 blocks. All 32 together need 273 if they lie in memory at the same time, and `tight` has 48, or 2.36 MB. So five or six average requests fit at their full length. Everybody else must wait or be pushed out.

Write two predictions into the report now: your number of calls in `steady`, and your number of preemptions in `tight`.

## 4. Step by step

### Step 1: check the parts

```bash
python code/project_engine/check.py runner
```

This compares `forward_batch` with `TinyLM` on each text alone: learned positions and RoPE, hand-written and fused attention, uneven pieces, and blocks that lie anywhere. It also checks the sums of section 3. If it fails, nothing after it can be trusted.

### Step 2: run the slow engine

```bash
python code/project_engine/check.py same --workload steady
python code/project_engine/check.py same --workload tight
python code/project_engine/check.py work
```

The starting `engine.py` serves one request at a time, but already through blocks and `forward_batch`. So marks 1 and 2 should pass, and mark 3 should fail with a share of 1. Commit this state. From now on you only have to keep mark 1 while the calls go down.

Each `same` command runs twice. In the second run, a token that appears in the longest answer plays the end marker, so rule 5 below is tested even if no story ends by itself.

Read `engine.py` in full. A `Running` request has three things to keep apart:

- `tokens`: the prompt and everything written so far
- `seq.length`: how many of them have a *place* in a block
- `fed`: how many the *model has read*, so that their keys and values are really there

Most bugs in this project are a mix-up of these three.

### Step 3: decode first

Now rewrite `step`. Collect a `batch`, a list of pairs (request, number of tokens to read now), and give it to `_call_model`.

Rule 1: every running request that has read its whole text except the last token gets one token of the budget. Its newest token needs a place first, so call `pool.append`.

Writers go first for the reason of lesson 6.30: a long prompt must not freeze people who are already reading their story. [vLLM](https://docs.vllm.ai/en/latest/configuration/optimization/) uses the same order (read 24 December 2026).

### Step 4: chunked prefill

Rule 2: the rest of the budget reads prompts, oldest request first, in pieces.

**An example by hand.** 5 requests are writing. Two have just arrived with prompts of 90 and 110 tokens, and nothing was found in the cache.

| Call | Writers | First prompt | Second prompt | Sum |
|---|---|---|---|---|
| 1 | 5 | 90 | 33 | 128 |
| 2 | 6 | done, now a writer | 77 | 83 |

After call 1 the first request has its first token, so in call 2 it is a writer. The second request has read 33 of 110 tokens. The scores that come back for it predict token 34, which we already know, so `_call_model` ignores them.

### Step 5: admission

Rule 3: while budget is left, take the *oldest* waiting request and call `pool.start`. If it raises `OutOfBlocks`, stop. Leave the request first in the queue, and do not try the next one. A short request that overtakes a long one is tempting, but if short ones keep coming, the long one waits forever.

`start` returns how many tokens it found in filled blocks. Set `fed` to that number and read only the rest. This is not just a saving. A found block may belong to another running request too, and **writing into it again is a bug** even if the numbers would be the same. The check looks at every item and stops if a request writes into a block that others hold.

Run `same --workload steady` and `work`. Both should pass now.

### Step 6: preemption

In `tight`, requests are let in when their *prompt* fits. Then they all write, and sooner or later `pool.append` finds no free block.

Rule 4: the newest running request leaves. `pool.finish` gives its blocks back, and it returns to the *front* of the queue with its tokens so far. Then the writer tries again. Three cases need thought:

- **The newest is the one that needs the block.** Then it leaves itself, and gets no token in this call.
- **It is also the only one running.** Then no waiting helps. The pool is too small for the request, so raise an error that says so. Our workloads never reach this.
- **The newest has not finished its prompt.** Nothing special, if `fed` starts again from what `start` returns.

Why the newest? It has the least work to lose, and the oldest always moves forward, so somebody always finishes. So the engine cannot run in circles.

When the request comes back, its text is known. The engine reads prompt and written tokens together, as one longer prompt. Some of its own old blocks may still be there, and then `start` finds them.

### Step 7: finish

Rule 5: a request ends at `max_new` tokens or at `<|endoftext|>`, and its blocks go back in the same step. `_call_model` does this already. Check that your lists agree with it: a request that has left must not be in the next batch.

> Run it yourself: `python code/project_engine/check.py all`. It runs everything and writes `results/marks.json`.

## 5. When a check fails

| What you see | Look here first |
|---|---|
| Fault at new token 0, in `steady` | the prompt was read wrongly: `fed` is not what `start` returned, or a piece was skipped |
| Fault at a later token, in `steady` | the decode token: fed twice, never fed, or without `append` |
| `steady` passes, faults only in `tight` | preemption: the request came back without its last token, or `fed` kept its old value |
| "writes into block ..., which 2 requests hold" | reading started before the found tokens and not after them |
| "blocks are still held after the last request" | someone left without `pool.finish` |
| "step ... did nothing" | the queue waits for blocks that nobody will give back, or a waiting request was never looked at |
| "tokens in one call, the budget is 128" | the budget was not reduced after a decode token or a piece |
| Mark 3 is passed, but far above 111 calls | print the batch of each step. Is somebody waiting while budget and blocks are free? |

**Test the test.** When everything passes, break your engine on purpose: let a preempted request lose its last token. `tight` should fail, and `steady` should not notice. If `tight` still passes, look at the number of preemptions.

## 6. The int8 copy

```bash
python code/project_engine/check.py int8
```

`quantize_model` from lesson 6.29 makes a copy with 8-bit weights in groups of 64, and your engine serves `steady` with it. Two numbers come back: how many of the 32 requests write a different text, and the change in bits per byte on 200 validation stories, with a 95% range. The second needs a trained model and the TinyStories file.

This is **not** a pass mark, because an int8 model is another model. It may write another text and be just as good. Read the numbers together:

- **Many texts differ, bits per byte hardly change.** The usual hope. Greedy text parts at the first close decision, and then everything after it differs. Read three pairs of texts yourself.
- **Many texts differ, and bits per byte are clearly worse.** Rounding did harm. Find the layer, as in lesson 6.29.

Do not expect more speed. `QuantLinear` rebuilds its weights at each call, so our copy saves storage and not time.

## 7. Where does a step go?

```bash
python code/project_engine/check.py profile
```

It lets `steady` run for 15 steps, then records three. Two labels split the time: `model` is `forward_batch`, and `schedule` is the rest of the step, which is your code. Below them come the ten operators with the most self time (lesson 6.16).

- **`schedule` has a large share.** Your Python code is slow. Do you search a long list for each token?
- **`aten::mm` leads.** The batched products dominate, which is what batching is for.
- **`aten::index`, `aten::bmm` and `aten::_softmax` are high, with many calls.** That is attention, item by item: 6 layers times the running requests. For a small model, starting these operators can cost more than their arithmetic. It is the price of our simple `forward_batch`, and a good reason for the kernels of a real server.

Mark 3 counts calls, not seconds. The check prints the engine's time too. If calls fall much more than time does, this profile tells you why.

## 8. The report

Copy [`report.md`](../code/project_engine/report.md) into `code/project_engine/results/` and fill it in: the setup, the three marks with their numbers, the int8 line, the profile in two sentences, what your engine does not do, and **one thing that broke** and how you found it.

### Mark your own work

One point for each line that is true:

1. The three marks, and my two predictions, were written down before my engine was.
2. Mark 1 passes in both workloads, and the report gives the number of near ties.
3. Mark 2 passes, with at least one preemption, and the report gives the blocks and the preemptions.
4. Mark 3 passes, with both call counts, and I can say what keeps my number above 111.
5. The int8 line has both numbers, or says why one is missing.
6. The profile names the most expensive work, in two sentences.
7. The report describes one bug and how I found it.
8. A stranger can run `check.py all` from the course folder and get the same marks.

**7 or 8:** ready to show. **5 or 6:** good, now close the gaps. **Below 5:** go back to the first line you missed. Lines 1 and 2 are required.

## 9. Go further

**What did sharing save?** `tokens_found` in the stats counts prompt tokens that nobody had to read again. How many came from a shared beginning, and how many from a request that came back? Then give all prompts the same 40 tokens at the start and predict the number first. (Hint: only full blocks count, and only if they were filled before the next request started.)

**Sampling.** Give each request its own random generator with its own seed, and use `sample_next` from lesson 6.11. With one generator for all, the text of a request would depend on who else is being served. Can mark 1 still be used? (Answer: yes, with the same seed per request in the reference, and a request that keeps its generator when it is pushed out.)

**A released model.** `open_release` in `open_model_lab.py` ([lesson 6.27](27-open-a-released-model.md)) gives you SmolLM2-135M as a `TinyLM`, so `forward_batch` can run it. You must write your own requests with *its* tokenizer and give the engine its end token. A block takes $2 \times 23{,}040 \times 16 = 737{,}280$ bytes in 32 bits. It needs the download of about 270 MB and is slow on a CPU, so start with four requests. This has not been tried for this lesson.

## Exercises

**1. By hand.** The budget is 128, 20 requests are writing, and a prompt of 300 tokens arrives. How many calls until it is read? (Answer: 108 tokens per call, so 3 calls: 108, 108, 84.)

**2. By hand.** A request with a prompt of 60 tokens has written 30 when it is pushed out. All its full blocks survive. How many tokens must it read when it comes back? (Answer: it has 90 tokens. The last written token was never read, so 89 were in the cache, which fill 5 blocks, or 80 tokens. It reads $90 - 80 = 10$.)

**3. The dial.** Set `TOKEN_BUDGET` in `workload.py` to 64 and then to 256, only for this exercise, and run `work`. Predict first which of the two limits of section 3 decides. (Answer: with 64, the budget limit is $4{,}161 / 64 = 65.02$, so 66 calls. That is still below 111, so on paper the longest request decides for 64, 128 and 256.)

## Check yourself

<details>
<summary>A friend's engine passes in <code>steady</code> and reports zero preemptions in <code>tight</code>. Is it finished?</summary>

Not proved. Rule 4 never ran, so the test says nothing about it. Perhaps the engine reserves the full length of each request, which avoids preemption but serves fewer people at once.
</details>

<details>
<summary>Why may a block be found only after the call of the model, and not when its tokens are listed?</summary>

Because until then it holds zeros or somebody else's keys and values. A request that finds it would skip reading those tokens and write from wrong numbers.
</details>

<details>
<summary>The engine makes 15 times fewer calls. Is it 15 times faster?</summary>

No. Each call carries more tokens, and attention still runs once per request. Only the work that a call shares, such as reading the weights and starting the batched products, is saved.
</details>

## Summary

- An engine schedules steps, not requests: writers first, then pieces of prompts, then new requests if there is room.
- One call can mix requests of any length. Everything except attention treats each token on its own.
- Blocks are given out as texts grow. When they run short, the newest request leaves and is calculated again later, with the same text.
- The slow and simple server is the judge of the fast one. Compare tokens, explain each difference, and make sure that the hard paths really ran.

**Next: [6.33 From a Vague Goal to a Run Plan](../advanced/33-from-goal-to-run-plan.md).** You can now test a change against luck, find the slow part of a step, reason about training at scale, and serve a model with batching and a paged cache that you have proved correct. This is the end of Intermediate. You may stop here, or go on to Advanced, where you decide what to run before anybody gives you the steps.

## Further reading

- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (2022). Scheduling step by step, and selective batching.
- Agrawal et al., [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (2024). Chunked prefill, and why writers go first.
- He and Thinking Machines Lab, [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025). Where the near ties come from.
- [vLLM: optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/). Preemption and the token budget in a real server.
