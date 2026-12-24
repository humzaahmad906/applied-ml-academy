# 6.29 Serving Internals

[Lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) ends with a useful picture: a server has a budget of tokens that its KV cache can hold, and all users share it. The budget decides how many people you can serve with one GPU.

A simple server wastes most of that budget. It does not know how long an answer will be, so it reserves room for the longest one. In this lesson we build the part that fixes this, a memory manager for the cache, and then look at how a server mixes reading and writing.

By the end you will be able to:

- explain with one ratio why reading a prompt and writing an answer hit different limits
- build a block allocator with shared prefixes and copy-on-write
- say which prompts can share memory, and which only look as if they could
- plan chunked prefill, and decide on paper whether to split reading and writing over two GPUs

**You need:** [lesson 6.12](../beginner/12-kv-cache.md) (the KV cache) and [lesson 6.15](15-fast-attention.md) (FLOPs per byte). Lesson 7.18 covers batching and cost, which we do not repeat. **Time:** about 2 hours.

The code is [`code/paging_lab.py`](../code/paging_lab.py), in plain Python. No model runs in it.

## 1. One ratio explains both phases

**Prefill** reads the whole prompt in one pass. **Decode** writes the answer, one token per step. Why do they behave so differently?

Take a step that processes $n$ tokens, and look only at the weights. There are $N$ of them, at 2 bytes each. The step reads each weight from memory once, so $2N$ bytes. It uses each weight for every token, one multiplication and one addition, so $2Nn$ operations:

$$
\frac{\text{operations}}{\text{bytes}} = \frac{2Nn}{2N} = n
$$

The model size cancels. **The ratio is simply the number of tokens in the step.** In lesson 6.15 we found that an H100 can do about 295 operations in the time it needs to fetch one byte. So:

- A prompt of 2,000 tokens gives 2,000 operations per byte. The calculation is the slow part.
- One user writing gives 1. The GPU does almost nothing except wait for memory.
- 32 users writing together give 32. That is better, but still far below 295.

This is why servers batch, and the cache is what limits the batch.

### Batching does not help the cache

The weights are shared by all users. The cache is not: each user has their own. For one new token and $S$ cached ones, each of the $H_q$ query heads does a dot product with $S$ keys of $d$ numbers, and then adds up $S$ values. That is about $4SdH_q$ operations. It reads keys and values for $H_{kv}$ heads at 2 bytes, so $4SdH_{kv}$ bytes. The ratio is

$$
\frac{4 S d H_q}{4 S d H_{kv}} = \frac{H_q}{H_{kv}}
$$

It contains no batch size and no length. For [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), with 32 query heads and 8 key-value heads, it is 4. So with many users and long texts, reading the cache becomes the cost that no batching removes. Only a smaller cache does (lessons [6.17](17-smaller-attention.md) and [6.28](28-quantised-inference.md)).

## 2. First try: reserve the maximum

The simplest cache is one long strip of memory per request, as long as the longest text allowed. Say the limit is 512 tokens, and three requests really use 100, 37 and 250.

We reserve $3 \times 512 = 1{,}536$ places and use 387. That is 25%. The rest is empty but blocked.

This is not only a toy problem. The [PagedAttention paper](https://arxiv.org/abs/2309.06180) (2023) profiled existing servers and found that only 20.4% to 38.2% of the cache memory held real tokens.

Could we reserve less, and move a request when it grows? Then we copy a large cache in the middle of an answer. And as requests come and go, free memory breaks into gaps that are each too short for the next one. Operating systems met this problem long ago, and we borrow their answer.

## 3. Pages

Cut the memory into **blocks** of equal size, say 16 tokens. A request gets a block only when it needs one, and the blocks may lie anywhere. Each request keeps a **block table**, a list that says where its tokens are: tokens 1 to 16 in block 7, tokens 17 to 32 in block 2, and so on.

Our three requests again:

| Tokens | Blocks | Places |
|---|---|---|
| 100 | 7 | 112 |
| 37 | 3 | 48 |
| 250 | 16 | 256 |
| 387 | 26 | 416 |

Now 93% of the places are used, and we hold 416 where we held 1,536. No gap is ever too short, because every block fits every request.

The only waste is at the end of the last block: at most 15 places per request here.

**Why not blocks of one token?** The attention code must look up each block and gather it from another place in memory. Smaller blocks mean more lookups and shorter runs of memory to read. Larger blocks waste more at the end, and we will see that they also share less. With blocks of 64, our requests need $128 + 64 + 256 = 448$ places. The paper settled on 16 as its default.

The model does not notice any of this. Attention gives the same answer when it reads keys and values through a table.

## 4. Sharing a prefix

Three users ask different questions, but each prompt begins with the same 40 tokens of instructions. Each question has 10 tokens. Why store and calculate the instructions three times?

Keys and values depend only on the token, its position, and the tokens **before** it. So two texts with the same beginning have the same cache for that beginning. With a block table, sharing is easy: both tables point to the same block.

![Two requests whose block tables point to the same two blocks for the system prompt](../images/block-tables.svg)

We share only **full** blocks. The 40 shared tokens fill two blocks (32 tokens). The other 8 lie in a block that also holds the start of each question, so each user needs their own.

| | Blocks | Tokens to read |
|---|---|---|
| no sharing | $3 \times 4 = 12$ | $3 \times 50 = 150$ |
| sharing | $2 + 3 \times 2 = 8$ | $50 + 18 + 18 = 86$ |

We save memory and prefill work at the same time.

### How to find a shared block

Is it enough to compare the 16 tokens in a block? No. Think of two prompts that differ in the first word and have the same words in tokens 17 to 32. Those 16 tokens are equal, but their keys and values are not, because they saw another beginning.

So the name of a block must include everything before it. We use a chain of **fingerprints** (hashes):

$$
h_i = \text{hash}(h_{i-1}, \text{token}_i)
$$

The fingerprint after the last token of a block stands for the whole text up to there. We keep a dictionary from this fingerprint to the block. A new prompt walks through its own fingerprints, block by block, and stops at the first one that is missing. vLLM's [prefix cache](https://docs.vllm.ai/en/latest/design/prefix_caching/) works in this way, with one hash per block made from the hash of the block before it and the block's own tokens.

[SGLang](https://arxiv.org/abs/2312.07104) keeps a **radix tree** instead. This is a tree in which texts with the same beginning share a branch and split where they differ. The two designs find the same thing: the longest known beginning. The tree makes it easy to see which waiting requests belong together, and SGLang uses that to run them one after the other, while their shared part is still in memory.

**One token is always recalculated.** Suppose the whole prompt is in the cache. We still need the scores for the *next* token, and the cache holds keys and values, not scores. So the last token must go through the model again.

### What to forget

When a request ends, its blocks are not erased. They wait in a queue, and the next request may still find them. If the server needs room, it takes the block that has waited longest. This rule is called **LRU**, least recently used.

There is one detail. When a request ends, all its blocks become free at the same moment. Which should go first? The **last** ones. If we throw away block 1 and keep block 2, then block 2 is useless: a new prompt stops at the missing block 1. So we free a request's blocks from the end to the beginning.

## 5. One prompt, several answers

Often we want several answers to one prompt, for example to choose the best ([lesson 6.38](../advanced/38-reasoning-models.md)). The prompt has 37 tokens: two full blocks, and a third with 5 tokens.

To **fork** a request, we copy its table and not its blocks. Each block has a **counter** of how many requests use it, and all three counters go to 2. The memory used is still 3 blocks.

Now answer A writes its first token. It belongs in the third block, which B also uses. If A writes there, it damages B. So:

1. The counter of the block is 2, so A takes a new block and copies the 5 tokens.
2. A writes into its own copy. The counter of the old block drops to 1.
3. B writes its first token. The counter is 1, so nobody else is looking. B writes in place, without a copy.

This is **copy-on-write**. We have 4 blocks and not 6, and the copy was at most one block, however long the prompt is. A full block is never written again, so it never needs a copy.

## 6. Build it

A real server stores tensors in the blocks. We store the fingerprint of each token. This is more than a toy: like a real key, the fingerprint depends on the whole text before it. If the allocator ever shares a block wrongly, the fingerprint is wrong and a test can see it.

The writing step holds most of the logic:

```python
def _write(self, seq, mark):
    at = seq.length % self.size
    if at == 0:
        seq.table.append(self._take())                # a new block
    elif self.refs[seq.table[-1]] > 1:                # copy on write
        old, new = seq.table[-1], self._take()
        self.slots[new] = self.slots[old][:at]
        self._release(old)
        seq.table[-1] = new
    block = seq.table[-1]
    self.slots[block].append(mark)
    seq.length, seq.mark = seq.length + 1, mark
    if at == self.size - 1 and mark not in self.cached:
        self.cached[mark], self.key[block] = block, mark      # full: others may find it
```

A new request first collects what is known:

```python
for b in range((len(tokens) - 1) // self.size):       # - 1: never the last token
    block = self.cached.get(marks[(b + 1) * self.size - 1])
    if block is None:
        break
    self._hold(block)
    seq.table.append(block)
```

Three details are easy to get wrong:

- **`_take` can fail.** It runs before anything is changed, so a full memory never leaves a request half written.
- **`_hold` must take the block out of the waiting queue.** Otherwise a block that is in use again can be given to somebody else.
- **`_take` must delete the old name.** Otherwise the dictionary points to a block that now holds another text. The user then gets an answer based on a stranger's prompt.

### When the memory is full

Paging makes a promise it may not keep. It lets requests in without reserving their full length, and later they all grow. If no block is free, somebody has to leave. This is **preemption**.

The server can copy the cache of the victim to ordinary memory, or throw it away and calculate it again later. Throwing away sounds wasteful, but the text is known by then, so it is one prefill and not many decode steps. vLLM's [current default](https://docs.vllm.ai/en/latest/configuration/optimization/) is to calculate again. A few preemptions are normal. Many mean that the server lets in too many requests and does the same work twice.

## 7. Reading without stopping the writers

Now the clock. 32 users are writing, and a new one arrives with a prompt of 20,000 tokens. On the paper limits of lesson 7.18 (Qwen3-8B on an H100), reading costs about 0.01655 ms per token. The new prompt takes $20{,}000 \times 0.01655 = 331$ ms, and 32 answers freeze for that long.

**Chunked prefill** cuts the prompt into pieces and mixes them with the writing. The server sets a limit on the tokens in one step. Writers go first, one token each, and a piece of the prompt fills the rest.

With a limit of 2,048 tokens, each step has room for $2{,}048 - 32 = 2{,}016$ prompt tokens. The prompt needs $20{,}000 / 2{,}016 = 9.9$, so 10 steps. Each full step takes about $2{,}048 \times 0.01655 = 33.9$ ms. (At more than 295 tokens per step, calculation is the limit, by section 1.)

| | Longest wait of a writer | New user waits for reading |
|---|---|---|
| whole prompt at once | 331 ms | 331 ms |
| pieces, limit 2,048 | 34 ms | about 336 ms |

The new user pays almost nothing: only the $10 \times 32 = 320$ writing tokens that travel in the same steps, about 5 ms. The writers no longer freeze. But look closely: they are still slowed. Without a prompt, a step of 32 writers takes about 8 ms on the same paper limits. For ten steps they write at a quarter of that speed.

**The limit is a dial.** A small one keeps the writers fast, but the prompt needs more steps, and below about 295 tokens the step wastes calculation. A large one reads prompts sooner and makes each step longer. vLLM's documentation gives the same advice for its `max_num_batched_tokens`: smaller for a steady stream of text, larger for a quick first token. The method was described in [Sarathi-Serve](https://arxiv.org/abs/2403.02310) (2024).

## 8. Two groups of GPUs

Chunks soften the conflict, but reading and writing still share each step. The other way is to separate them. One group of GPUs only reads prompts. When a prompt is done, its cache is sent to a second group that only writes. This is called **split** or **disaggregated** prefill and decode.

![One group of GPUs reads prompts, and the finished cache of 2.95 GB travels over the network to a second group that writes the answers](../images/split-prefill-decode.svg)

The new cost is the arrow in the middle: the cache must travel. Both examples below are in the picture: the cache of one long prompt, and then the number of GPUs in each group.

**What does it cost?** The cache must travel. One token of Qwen3-8B has 147,456 bytes of cache, so a prompt of 20,000 tokens has 2.95 GB. Over an example link of 50 GB per second, that takes 59 ms, compared with 331 ms for reading. Over 12.5 GB per second it takes 236 ms.

When does sending take longer than reading? Both grow with the length, so it cancels:

$$
\frac{147{,}456 \text{ bytes}}{0.01655 \text{ ms}} \approx 8.9 \text{ GB per second}
$$

Below that speed, moving the cache takes longer than calculating it. For your own model, replace the two numbers.

**How many GPUs in each group?** Say 5 requests arrive per second, with 8,000 tokens to read and 500 to write.

- Reading: $5 \times 8{,}000 \times 0.01655$ ms $= 0.66$ s of work per second. One GPU, 66% busy on paper.
- Writing: $5 \times 500 = 2{,}500$ tokens per second. With 32 users of about 8,250 tokens each, a step reads 16.4 GB of weights and 38.9 GB of cache. At 3,350 GB per second that is 16.5 ms, so 32 tokens per 16.5 ms, or 1,940 per second. We need $2{,}500 / 1{,}940 = 1.3$, so two GPUs.

One reader and two writers. Tomorrow the prompts may be twice as long, and then the split is wrong. That is the real price: two numbers to plan and not one.

**What do you gain?** Not more tokens per GPU. [vLLM's page](https://docs.vllm.ai/en/latest/features/disagg_prefill/) says plainly that it does not improve throughput, and marks the feature as experimental. You gain control. No prompt ever interrupts a writer, and you can tune the two waits separately. [DistServe](https://arxiv.org/abs/2401.09670) (2024) therefore counts **goodput**: only the requests that met their time limits. If you have strict limits on both waits and enough traffic to fill several GPUs, look at it. With one GPU, chunked prefill is your tool.

## 9. The test

An allocator with a small mistake can work for days and then mix two users' texts. A few examples are not enough. So we test it in two ways.

> Run it yourself: `python code/paging_lab.py`

**Small tests** check the hand examples: 416 places, 8 blocks for three users, 4 blocks after a fork, and the order of forgetting.

**The random test** does 20,000 random actions on a pool of only 24 blocks: start, write, fork, end. The pool is too small on purpose, because mistakes hide where blocks are reused. After each action it checks four rules:

1. Each request, read through its table, gives back exactly the fingerprints of its own text.
2. Each counter equals the number of tables that contain the block.
3. A block is in the queue exactly when its counter is 0.
4. Only full blocks can be found, under the right name.

The tokens are only 0, 1 and 2, and prompts start in one of three ways, so equal blocks are common. It runs with three seeds.

How to read it: a failure names the broken rule. If all pass, look at the two counts it prints. **If no tokens were reused or no request was pushed out, the test proved little**, because the difficult paths never ran. And a pass is no proof. It says that 60,000 random actions found no mistake in these four rules.

Does the test notice a mistake? Break the code and see. Exercise 4 does this.

## 10. Where it breaks

**The prefix that is almost the same.** One changed token at the start, such as the time of day, changes every fingerprint after it. Put fixed text first. Lesson 7.18 shows what this does to the bill.

**Sharing between customers.** A prompt that is in the cache is answered faster. So somebody who measures the time can learn that another person sent the same beginning. vLLM lets you add a secret value (`cache_salt`) to the first fingerprint, so that only one group shares its blocks.

**The cache is full of answers that nobody asks for again.** Requests with nothing in common gain nothing from a prefix cache. Log the share of prompt tokens found in the cache before you count on it.

**The same text, a different model.** Keys and values belong to one set of weights. If a server runs several LoRA adapters ([lesson 7.30](../../07-llm-applications/advanced/30-lora.md)), the adapter must be part of the fingerprint. vLLM includes it.

## Exercises

**1. Pages.** Four requests use 5, 64, 65 and 200 tokens. How many places do they take with blocks of 32? (Answer: $32 + 64 + 96 + 224 = 416$. The request with 65 pays for a whole block to hold one token.)

**2. Sharing.** Two prompts share their first 100 tokens and have 120 tokens each. How many tokens must the second one read, with blocks of 16, and with blocks of 64? (Answer: 6 full blocks of 16 are shared, so $120 - 96 = 24$. With 64, only one is, so $120 - 64 = 56$.)

**3. Chunks.** 16 users are writing, the limit is 1,024 tokens, and a prompt of 6,000 arrives. How many steps does it need, and how long is a full step on the paper limits? (Answer: $1{,}024 - 16 = 1{,}008$ per step, so 6 steps, the last with 960. A step takes $1{,}024 \times 0.01655 = 16.9$ ms.)

**4. Break it.** Remove the lines in `_take` that forget the old name, and run the tests. Then put them back and remove the copy-on-write branch. What fails each time? (Answer: first rule 4 of the random test, because the dictionary still leads to a block with new content. Then already the small fork test, because both answers write into the same block.)

**5. Harder.** Write a small simulation with the pool: requests arrive, write one token per step, and leave. Compare "let a request in when its prompt fits" with "let it in only when 10% of the blocks stay free". Count finished requests and recalculated tokens, over several seeds.

## Check yourself

<details>
<summary>Why does batching speed up writing but not the reading of the cache?</summary>

One read of the weights serves every user in the batch. Each user's cache is read only for that user.
</details>

<details>
<summary>Two prompts have the same tokens 17 to 32, but different tokens 1 to 16. Can they share the second block?</summary>

No. The keys and values of tokens 17 to 32 also depend on the tokens before them.
</details>

<details>
<summary>The text of all users stutters whenever someone uploads a long document. What do you change?</summary>

Check that chunked prefill is on, and lower the limit of tokens per step. If that is not enough and you have several GPUs, consider separate groups for reading and writing.
</details>

## Summary

- For the weights, operations per byte equal the tokens in the step. Prefill has many and is limited by calculation. Decode has few and is limited by memory.
- Blocks and a table replace one long strip per request. The waste is less than one block per request.
- A prefix can be shared when *everything* from the first token on is equal. Chained fingerprints or a radix tree find it.
- Forks copy the table, and copy a block only when someone writes into a shared one.
- Chunked prefill stops long prompts from freezing other users. Split prefill and decode gives more control, but no more tokens per GPU.

**Next: [6.30 Speculative Decoding and Multi-Token Prediction](30-speculative-decoding.md).** Decode leaves most of the calculation unused. We use it to guess several tokens ahead, without changing what the model would say.

## Further reading

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (2023). Section 4 is this lesson at full scale.
- Zheng et al., [*SGLang: Efficient Execution of Structured Language Model Programs*](https://arxiv.org/abs/2312.07104) (2023). The radix tree and the order of requests.
- Qin et al., [*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*](https://arxiv.org/abs/2407.00079) (2024). A split design built around the cache.
