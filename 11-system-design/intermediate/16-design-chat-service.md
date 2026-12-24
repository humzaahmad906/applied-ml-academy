# 11.16 Design Case: a Chat Service

A team tests its chat assistant with ten colleagues. It is fast. They open it to a million people, and the answers stop.

The test answered the question "how fast is one request?" The question that matters is "how many requests are in progress at the same time?" That number decides the hardware, the bill and most of the ways a chat service can fail.

By the end you will be able to:

- go from daily users to a number of GPUs, twice: once by memory and once by speed
- choose between one shared pool, separate reading and writing pools, and a pool for long prompts
- write down what gets switched off first when too many people arrive

**You need:** lessons [11.4](../beginner/04-sums-on-paper.md), [11.5](../beginner/05-queues.md) and [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md). All model and GPU numbers come from 7.18. **Time:** about 2 hours.

The code is in [`code/llm_capacity_lab.py`](../code/llm_capacity_lab.py). It needs only plain Python and [the files of 11.4 and 11.5](../code/). We report no results from the simulation: run it and read your own.

We follow the eight parts of a design from [lesson 11.1](../beginner/01-from-request-to-design.md).

## 1. The request

This client is an example:

> We have a language learning app. We want a chat partner in it. It must feel like a person typing. Our users' messages may not leave our own cloud account.

## 2. Questions and assumed answers

| Question | Assumed answer | Why it matters |
|---|---|---|
| How many people, how often? | 1 million a day, 5 messages each | the load |
| When? | the busiest hour has three times the average | the size of the peak |
| What does "like a person" mean? | first word within 1 second for 95 of 100 messages, then at least 30 tokens a second | two promises, two different limits |
| What does the model read? | 3,000 tokens: 2,400 of rules and lesson text, the same for everyone, then 600 of recent chat | what can be cached |
| How long are the answers? | 300 tokens | the most expensive input, as we will see |
| Which model? | Qwen3-8B passed their own test (lesson 7.5) | size of weights and cache |
| Why not an API? | the rule about messages | it removes the cheapest option, so check it twice |

Ask twice about the 2,400 tokens. "The same for everyone" is very different from "the same for one conversation", as section 9 shows.

## 3. The load

$$
\frac{1{,}000{,}000 \times 5}{86{,}400} = 58 \text{ requests a second on average}, \qquad 58 \times 3 = 174 \text{ at the peak}
$$

(Unrounded, 57.87 and 173.6. We carry the exact values and show rounded ones.)

At the promised speed, an answer of 300 tokens takes $300 / 30 = 10$ seconds. Little's law from lesson 11.5 turns a rate and a duration into a crowd:

$$
173.6 \times 10 = 1{,}736 \text{ requests in progress}
$$

A web service that answers in 50 milliseconds would have 9 in progress at the same rate. A chat request is not a short visit. It moves in and stays.

## 4. The sums

### By memory

Each request in progress keeps its keys and values on the GPU. From lesson 7.18, one token of Qwen3-8B takes 147,456 bytes. A finished request holds $3{,}000 + 300 = 3{,}300$ tokens:

$$
3{,}300 \times 147{,}456 = 0.487 \text{ GB}
$$

An H100 has 80 GB. We keep 10% free and subtract the 16.4 GB of weights, which leaves 55.6 GB. So one GPU holds $55.6 / 0.487 = 114$ requests, and

$$
\frac{1{,}736}{114} = 15.2 \text{ GPUs}
$$

This sum is careful. The 2,400 shared tokens need to be stored only once on each GPU, and we counted them for every request.

### By writing speed

One writing step must bring the weights and the whole cache out of memory. With 114 full requests, on paper:

$$
\frac{16.4 + 114 \times 0.487}{3{,}350} = 21.4 \text{ ms}, \qquad \frac{114}{0.0214} = 5{,}315 \text{ tokens a second}
$$

(As in 7.18, the last figure uses the unrounded time.) We need $173.6 \times 300 = 52{,}083$ tokens a second, so

$$
\frac{52{,}083}{5{,}315} = 9.8 \text{ GPUs}
$$

### By reading speed

Only the 600 new tokens must be read. Lesson 7.18 gives 0.017 ms a token on paper, or 9.9 ms for 600. At the peak that is $173.6 \times 0.00993 = 1.7$ GPUs of work.

Both use the same GPU's time, so we add them: $9.8 + 1.7 = 11.5$ GPUs by speed.

### Which one counts?

Memory and speed are two separate limits, and both must hold. So we take the larger, **not the sum**: 15.2. Waits grow quickly when a server is nearly full (lesson 11.5), so we plan to fill 70%:

$$
\frac{15.2}{0.7} = 21.8 \rightarrow 22 \text{ GPUs}
$$

Add two spares, one for a machine that breaks and one for a machine that is being updated: **24**.

### What the 22 really promises

The memory sum used 10 seconds for each answer. That is only true if a GPU really gives every user 30 tokens a second.

Each GPU holds $1{,}736 / 22 = 79$ requests and must write $52{,}083 / 22 = 2{,}367$ tokens a second. On paper, a group of 79 can write

$$
\frac{79}{(16.4 + 79 \times 0.487)/3{,}350} = 4{,}827 \text{ tokens a second}
$$

So writing uses 49% of the paper limit and reading uses $1.7 / 22 = 8\%$. Together, **the plan holds if a real server reaches about 57% of the paper speed**. That turns "we need 22 GPUs" into a test that can fail.

If the server is faster than promised, answers finish sooner and fewer requests are in progress. If the shared 2,400 tokens are stored once, a request adds only 900 tokens. In both cases memory matters less, and speed decides: $11.5 / 0.7 = 16.5$, so 17 GPUs on paper. The answer to the client is a range: **17 if everything goes well, 22 to plan with, and a load test before we sign for a year.**

### Money and storage

Lesson 7.18 lists one H100 at \$5.49 an hour (Together AI, checked again on 23 December 2026):

$$
24 \times 5.49 \times 730 = \$96{,}185 \text{ a month}
$$

That is \$0.00063 for each of 152 million messages a month. Now the sum that the client's rule forbids. At the price of Claude Haiku 5.5 in 7.18, one message costs $600 \times 0.10 + 2{,}400 \times 0.01 + 300 \times 0.50 = 234$ dollars per million messages, or \$35,588 a month. Our own GPUs cost more than twice that, because we buy them for the peak, and the average load is a third of it.

The two models must first be compared on the client's own test. But show the number anyway: the rule about messages costs about \$60,000 a month, and the person who made it should know. Lesson [11.21](21-unit-cost.md) does this comparison properly.

Storage is small. At 2 KB for each exchange, 5 million take 10 GB a day, or 11 TB for a year in three copies.

### Which input moves the answer?

| Change one input | GPUs, before spares | What decides |
|---|---|---|
| as in the brief | 22 | memory |
| peak is 5 times the average | 37 | memory |
| nothing comes from the prefix cache | 27 | speed |
| answers of 600 tokens | 48 | memory |

Check the last row: 20 seconds each makes 3,472 in progress. Each holds 3,600 tokens, 0.531 GB, so 104 fit. $3{,}472 / 104 / 0.7 = 47.7$.

Longer answers cost twice: more requests are in progress, and each is bigger. **Measure the length of the answers first.** "Answer in two or three sentences" may be worth more than any change to the servers.

### Thinking tokens

Some models write their reasoning before the answer. The user may never see it, but the GPU writes every token. With 900 tokens of thinking, the model writes 1,200, which takes 40 seconds. Then $173.6 \times 40 = 6{,}944$ are in progress. Each holds 4,200 tokens, 0.619 GB, so 89 fit. That is 78.0 GPUs, and at 70% **112**.

Five times the hardware for the same visible answer, and the first useful word comes after 30 seconds. So thinking is a decision for each kind of question, with a limit in tokens. [vLLM](https://docs.vllm.ai/en/latest/features/reasoning_outputs/) can enforce such a limit on some models with the setting `thinking_token_budget`. Lesson [11.17](17-routing.md) is about sending only the hard questions to the expensive path.

## 5. Two options, and a third

In a **shared pool**, every GPU reads and writes. While it reads a new prompt, everybody else on it waits. For our short prompts this is mild: 600 tokens take 10 ms. But say the client later adds "discuss this article with me", with prompts of 30,000 tokens. After the shared 2,400, there are 27,600 to read. That takes 0.46 seconds on paper, and everybody else's text freezes.

![A shared pool, separate reading and writing pools, and a pool for long prompts](../images/pools.svg)

**A. Shared pool, reading in pieces.** The long prompt is cut into pieces, and each step reads one piece and writes one token for everybody. How big may a piece be? A step may take $1/30 = 33.3$ ms. Writing for a full group takes 21.4. That leaves 11.9 ms, and at 0.01655 ms a token this is about 718 tokens, on paper. On a slower real server, the pieces must be smaller.

With 512, the prompt needs $27{,}600 / 512 = 54$ steps of 29.9 ms. Its owner waits 1.6 seconds for the first word, and the others notice nothing. This idea is called **chunked prefill**, and the [Sarathi-Serve](https://arxiv.org/abs/2403.02310) paper describes it. In [vLLM](https://docs.vllm.ai/en/latest/configuration/optimization/) it is on by default, and `max_num_batched_tokens` sets how much one step may process. Smaller values give smoother writing, larger ones a faster first token.

**B. Reading pool and writing pool.** Some GPUs only read. Then the keys and values travel to a GPU that only writes. Nobody is interrupted. The price is the journey. For our 3,000 tokens, $3{,}000 \times 147{,}456 = 0.44$ GB must move for every request. At the peak that is 77 GB a second in total. On an example link of 10 GB a second, one move takes 44 ms.

Does it save machines? The reading pool needs $1.7 / 0.7 = 2.5$, so 3. The writing pool still has to hold every request in progress, so it still needs 22. The total is 25, against 22. Splitting did not remove our limit, which is memory.

**C. A pool for long prompts.** Prompts above some length go to their own GPUs. Short chats are safe from them, and the rule is easy. But a small pool is a bad queue: with one GPU, two long prompts at once already make a line (lesson 11.5).

| | A. Shared, in pieces | B. Read, then write | C. Pool for long prompts |
|---|---|---|---|
| GPUs for the brief | 22 | 25 | 22 or 23 |
| Text freezes for others | small, if the pieces are small | no | not for short chats |
| First word of a long prompt | slower | faster, if the reading pool is free | depends on the line in its pool |
| New parts that can fail | none | the transfer, and the balance between two pools | a rule and a second pool |
| When the traffic mix changes | adapts by itself | one pool full, the other idle | the same |

Read published gains with their conditions. The [DistServe](https://arxiv.org/abs/2401.09670) paper reports up to 7.4 times more requests from separating the two jobs. It counts only requests that keep limits on both waits. The [vLLM page](https://docs.vllm.ai/en/latest/features/disagg_prefill/) on the same technique calls it experimental and says plainly that it "DOES NOT improve throughput". Its reason to use it is control over the slowest pauses. Both can be true. Separation helps when a promise about pauses is what stops you from filling the GPU. Here, memory stops us.

## 6. The choice

**Option A: one shared pool of 22 GPUs plus 2 spares, reading in pieces of at most 512 tokens, with prefix caching on.** Today's prompts are short, memory is the limit, and this option has the fewest parts.

We also write down what we do not do: no separate pools, no thinking, and no prompts above 8,000 tokens until the article feature is really planned.

The door, the router and the chat store in this drawing are ordinary parts that we assume. The short line comes from section 7.

![The chosen chat service: a door, a router, a short line, one pool of 22 GPUs with 2 spares, and words that stream back to the app](../images/chat-service-parts.svg)

There is one kind of GPU in this drawing, and that is the decision: fewer parts that can fail.

On a cluster, the router can also know which GPU has read a prompt before: lesson [9.23](../../09-cloud-kubernetes/intermediate/23-serving-on-kubernetes.md) shows that door, and the version with separate pools.

## 7. The failure plan

### Too many people

Suppose a video about the app goes around and the load doubles to 347 requests a second. Our 24 GPUs hold $24 \times 114 = 2{,}736$ requests when completely full, which is 273 a second at 10 seconds each. About 74 a second cannot be served.

Without a plan, more than 4,000 are in line after a minute. They press the button again and add to the load. So decide the steps in advance, the least painful first:

1. **Shorter answers.** Limit answers to 150 tokens and add "be brief" to the prompt. Each request stays 5 seconds and not 10, so the number in progress halves. At 347 a second, 1,736 are in progress again.
2. **Stop the work nobody waits for,** such as summaries for the next lesson.
3. **A short line, then a clear no.** When a GPU is full, one place opens for each finished answer. With 114 requests of 10 seconds, about 11 finish each second. So a line of 11 for each GPU is about one second of waiting, which is our promise. Number 12 gets "We are busy, try again in a minute" at once.

A quick refusal protects everybody else. The people behind the Kimi assistant [describe](https://arxiv.org/abs/2407.00079) rejecting requests early, based on a prediction of the load, for the same reason: a request that will miss its promise wastes the work.

A limit in tokens cuts an answer in the middle of a sentence, so the instruction in the prompt must do the real work. Test the short version before you need it.

### Can we just add machines?

Yes, but late. A new machine has to be found and started, and then 16.4 GB of weights must be loaded. Say that this takes 5 minutes in all (an example; time yours).

- **The daily rise.** If traffic climbs from 58 to 174 a second over three hours, it grows by 3.2 a second in 5 minutes. One GPU filled to 70% carries $173.6 / 22 = 7.9$. Scaling is fast enough.
- **The sudden doubling.** In 5 minutes, $74 \times 300 = 22{,}000$ requests find no place. Only the three steps above help.

Scale on the number of requests in progress and in line. A GPU can look fully busy with ten requests or with a hundred.

### The table

| What fails | What users see | What happens, and who acts |
|---|---|---|
| One GPU dies | its 72 or so answers stop; a retry works | the other 23 take over, at $1{,}736 / 23 = 75$ each, 66% full. Nobody is woken up |
| Half the GPUs disappear (one zone) | short answers | 12 GPUs would need to hold 145 each, and 114 fit. With 150-token answers it is 72. The switch flips by itself, and the person on call checks it |
| Prefix caching stops working | first word later, text slower | reading needs 8.6 GPUs and not 1.7, so speed needs 18.4 of our 24 on paper. That is too close. An alarm on the share of cached tokens (lesson 7.20) goes to the team that owns the prompt |
| A new model answers badly | worse answers, no errors | the model team goes back to the old one: lesson 10.22 (A canary with a stop rule) |

The third row is the sneaky one. Somebody adds the user's name to the top of the prompt. Nothing crashes, but by our sums the machines have 60% more work.

## 8. What would change the decision

- **Answers turn out to be 600 tokens long.** Then we need 48 GPUs, and the money must be discussed again before we build.
- **Many prompts become long.** Then run the lab below with the real mix, and look at option C first.
- **Pauses are too long in the load test, although memory is free.** That is the case for option B.
- **The rule about messages goes away.** Then an API is the first option.

### The load test that decides it

vLLM's [test tool](https://docs.vllm.ai/en/latest/cli/bench/serve/) can send our exact mix. One GPU of 22 gets 7.9 requests a second:

> Run it yourself: `vllm bench serve --backend vllm --model Qwen/Qwen3-8B --endpoint /v1/completions --dataset-name random --random-prefix-len 2400 --random-input-len 600 --random-output-len 300 --ignore-eos --request-rate 7.9 --num-prompts 5000 --percentile-metrics ttft,tpot,itl --metric-percentiles 95,99 --goodput ttft:1000 tpot:33`

It needs a running server on a rented GPU, which costs money by the hour. Delete the machine afterwards.

`ttft` is the time to first token, `tpot` the average time per token of one request, and `itl` the pause between two tokens. `--goodput` counts only the requests that kept both promises. If the slowest 5% keep them at 7.9 a second, the plan holds. If not, 22 GPUs are not enough. A slow first token points to a line, and a slow `tpot` to a group that is too large.

## 9. The lab

The lab has the sums above for any brief, and a simulation that compares the pools. `plan` is the whole of section 4. Its core:

```python
running = rate * written / speed          # Little's law
by_memory = running / group
need = max(by_memory, by_writing + by_reading)
```

**Compared:** five designs on 6 GPUs: shared with whole prompts, shared with pieces of 512, one GPU kept for long prompts, and two splits into reading and writing. They get 6/22 of the peak, and 0%, 1% or 3% of the prompts are long.

**Honest test:** every design sees exactly the same requests. Each mix runs on 5 sets of random traffic, and the script gives the lowest and highest result. The clock uses paper speeds, slowed to 70%. That 70% is a guess (`REAL`), so use the result to compare designs, never as a promise of speed.

> Run it yourself: `python code/llm_capacity_lab.py`

How to read it:

- **Rows with 0% long prompts.** If all designs keep the promises, the split has nothing to repair for this brief.
- **Shared with whole prompts against pieces.** Compare the pauses. Shorter pauses with a later first token are the trade of section 5. If both get worse, the pool is overloaded.
- **One reading GPU against two.** A very long wait for the first token means that the reading pool is too small for that mix. If the best split changes with the mix, somebody has to keep changing it.

If the ranges of two designs overlap, choose the one with fewer parts. Then set `REAL` to 0.5 and run it again. A design that only works at 0.7 is a bet on a guess.

### Where the sums break

**The cache of idle conversations.** We assumed that the 2,400 cached tokens are the same for everyone. Suppose they were each user's own chat history. A user takes, say, 60 seconds to read and type. To find the history in the cache again, it must stay on the GPU all that time. At the peak that is $174 \times 60 = 10{,}440$ waiting conversations with 0.354 GB each: 3,700 GB. Our 22 GPUs have $22 \times 55.6 = 1{,}223$ GB for everything. It does not fit. You would have to move idle caches to normal memory, or read the history again. And a user's next message must reach the GPU that holds the cache.

## 10. The same model, another promise: code completion

An editor suggests the rest of a line while a developer types. It is the same model and the same GPU as our chat, but a different design, because the promise is different. The suggestion must appear, say, within 300 ms of the last key. Later it is worth nothing, because the developer has typed on.

**The cursor stands in the middle.** Our chat model continues a text at its end. Here the code *after* the cursor matters too: it may already use the variable that you are about to define. **Fill in the middle** solves this with a change to the training data only: [move a span from the middle of a file to its end](https://arxiv.org/abs/2207.14255), with marks around the parts. At work the prompt is then: code before the cursor, code after it, "now write the middle". Models use [their own marks](https://github.com/QwenLM/Qwen3-Coder) for this, so check that yours was trained for it.

**The sum.** Example values: the editor waits 75 ms for a pause in the typing, and the network takes 60 ms. The prompt has 1,500 tokens before the cursor and 500 after. Reading 2,000 takes 33 ms on paper. In a group of 32, a step takes 7.7 ms (lesson 7.18).

$$
75 + 60 + 33 + 20 \times 7.7 = 322 \text{ ms for 20 tokens}, \qquad 75 + 60 + 33 + 12 \times 7.7 = 260 \text{ ms for 12}
$$

At 70% of the paper speed, the 12 tokens take 315 ms: too late again. So completion wants a smaller model and short answers. The big model can answer the questions that people ask on purpose.

**The cache sees the order.** One new letter changes the end of the first part. The 1,500 tokens before it can come from the cache, but everything behind it is read again: the 500, in 8 ms. If the editor also drops the first line of the file each time, nothing matches any more. Cut in large blocks.

**Most of the care goes into work that nobody wants.** GitHub's team said in a talk that [about 45% to 50% of requests](https://www.zenml.io/llmops-database/building-a-low-latency-global-code-completion-service) were cancelled by further typing (a written summary, read on 23 December 2026). So:

- If the developer types exactly what the suggestion says, keep showing the rest. No request is needed.
- Pass the cancel on, from the editor to the GPU. Test it: cancel, and watch the number of running requests fall.
- Keep no line. If the pool is full, show nothing. A missing suggestion hurts nobody, and an error message would.

**What to measure.** The share of accepted suggestions is easy to raise: suggest only short, obvious things. GitHub [warns of this](https://blog.github.com/ai-and-ml/github-copilot/the-road-to-better-completions-building-a-faster-smarter-github-copilot-with-a-new-custom-model/), and also counts the characters that were accepted *and kept*.

## Exercises

**1. A smaller promise.** The client accepts 20 tokens a second. How many GPUs by memory, before spares? What does this say about promises? (Answer: 15 seconds each, so 2,604 in progress. $2{,}604 / 114 / 0.7 = 32.6$, so 33. A *slower* promise needs *more* memory, because requests stay longer. The server may write faster. The promise is the worst case that you plan for.)

**2. Your own brief.** 200,000 users a day send 10 messages each, the peak factor is 4, the model reads 1,500 tokens with 1,000 cached, and writes 200 at 25 a second. How many GPUs, by memory and by speed? (Answer: 92.6 a second, 8 seconds each, 741 in progress. 1,700 tokens take 0.2507 GB, so 221 fit: 3.35 GPUs. Writing: $92.6 \times 200 = 18{,}519$ tokens a second. A step with 221 takes 21.4 ms, so 10,314 a second: 1.8 GPUs. Reading 500 tokens takes 8.3 ms: 0.77. Speed gives 2.6, so memory decides. $3.35 / 0.7 = 4.8$: 5 GPUs, and the spares on top.)

**3. Spot the error.** A colleague writes: "By memory 15.2, by speed 11.5, so we need 26.7 GPUs." What is wrong? (Answer: the same GPU offers its memory and its speed at the same time. We need the larger one. Reading and writing both use up its time, so those two are added.)

## Check yourself

<details>
<summary>When would you separate reading from writing?</summary>

When a promise about pauses stops you from filling the GPUs, and small pieces do not solve it. Not when memory is the limit.
</details>

<details>
<summary>All charts are green, but the machines are much busier than last week, with the same traffic. What do you check?</summary>

The share of tokens that come from the prefix cache, and the length of the answers. A small change to the prompt can alter both.
</details>

## Summary

- Little's law turns requests a second into requests in progress. For a chat this number is large, because answers take seconds.
- Do the sum by memory and by speed, and take the larger. Here memory gives 22 GPUs and speed 17.
- State how fast a real server must be for the plan to hold (57% of paper), and test exactly that.
- Start with one shared pool. Separate only when a sum or a test shows what it repairs.
- Decide in advance what gets shorter, what stops, and who is refused.
- Code completion has a promise in milliseconds. It wants a small model, short answers, and a cancel that reaches the GPU.

**Next: [11.17 One Model or Several?](17-routing.md)** Every message here went to the same model. Most of them were probably easy.

## Further reading

- Agrawal et al., [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (2024). Reading in pieces.
- Zhong et al., [*DistServe*](https://arxiv.org/abs/2401.09670) (2024), and Patel et al., [*Splitwise*](https://arxiv.org/abs/2311.18677) (2023). Separate machines for reading and writing.
