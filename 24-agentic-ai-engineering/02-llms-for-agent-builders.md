# 02: LLMs for Agent Builders

Stanford slides: [Lecture 2, LLMs for Builders](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf)

## Why this matters

You will almost never train the model inside your agent. But the model's design decides things you feel every day: how much text it can read, how fast it answers, how much each step costs, and what it is good or bad at. If you understand *why* those limits exist, you can design around them instead of fighting them. This lesson gives you the parts of LLM theory that actually change how you build agents.

## 1. What a language model does

A language model does one thing: given the text so far, it gives a probability to every possible next **token**. A token is a chunk of text, often a word or part of a word. "unbelievable" might be three tokens: "un", "believ", "able". A typical English word is about 1.3 tokens. Prices and context limits are counted in tokens, so this matters for cost.

The probability of a whole sentence is the product of the next-token probabilities:

P("the cat sat") = P("the") × P("cat" | "the") × P("sat" | "the cat")

Multiplying many small numbers quickly gives a number too small for a computer to store, so in practice we add **log probabilities** instead. The model's training loss is the average negative log probability of the correct next token. Lower is better.

### Sampling: how text is produced

<p align="center"><img src="images/fig-02-temperature.svg" alt="Temperature reshapes next-token probabilities" width="100%"></p>
<p align="center"><em>Figure 2.1: The same four scores turned into probabilities at three temperatures. Low temperature makes the top token almost certain; high temperature spreads the chances out.</em></p>

Because the model outputs a probability distribution, you choose how to pick from it. This choice matters a lot for agents.

- **Greedy:** always pick the most likely token. Repeatable, but can loop or get stuck on a dull answer.
- **Temperature (T):** divides the model's scores before they become probabilities. T below 1 makes the top choice even more likely. T above 1 flattens the distribution and adds variety. T = 0 is effectively greedy.
- **Top-k:** only sample from the k most likely tokens.
- **Top-p (nucleus):** only sample from the smallest set of tokens whose probabilities add up to p (for example 0.9).

```python
import numpy as np

def sample(logits, temperature=1.0, top_p=1.0, rng=np.random.default_rng(0)):
    logits = np.asarray(logits, dtype=float)
    if temperature == 0:
        return int(np.argmax(logits))                  # greedy
    probs = np.exp((logits - logits.max()) / temperature)
    probs /= probs.sum()
    order = np.argsort(-probs)                         # most likely first
    keep = order[np.cumsum(probs[order]) - probs[order] < top_p]
    p = probs[keep] / probs[keep].sum()
    return int(rng.choice(keep, p=p))

logits = [2.0, 1.0, 0.5, -1.0]
print([sample(logits, 0.0) for _ in range(5)])        # always 0
print([sample(logits, 1.5) for _ in range(5)])        # more variety
```

**Rule of thumb for agents:** use low temperature (0 to 0.3) for tool calls, code, maths and structured output, where there is one right answer. Use higher temperature only for creative text, or on purpose when you want several different attempts (for example, sampling five candidate plans and picking the best). Many reasoning models fix the temperature for you.

## 2. The architecture, only as much as you need

Modern LLMs are **decoder-only transformers**:

1. Each token is turned into a vector (an **embedding**).
2. A stack of identical **blocks** processes the vectors. Each block has:
   - **Self-attention:** every token looks at earlier tokens and decides which ones matter for it. "It" in "The trophy didn't fit in the suitcase because it was too big" needs to look back at "trophy". The attention is **causal**: a token can only look backwards, never at future tokens.
   - **A feed-forward network:** processes each token's vector on its own. Most of the model's stored "knowledge" lives here.
3. A final layer turns the last vector into scores for every token in the vocabulary.

Two consequences matter for agents:

- **Attention cost grows with the square of the length.** Doubling the context roughly quadruples the attention work. Long contexts are slower and cost more.
- **The KV cache.** When generating, the model stores the "keys" and "values" for every earlier token so it does not recompute them. This cache uses a lot of GPU memory, which is one reason long contexts are expensive to serve.

Some newer models replace some attention layers with **linear attention** or **state-space** layers (Mamba-style). These keep a fixed-size summary instead of looking at every past token. They are much cheaper on long inputs, but worse at recalling one exact detail from far back. That is why most models still keep some full attention layers.

Finally, a model's **advertised** context window and its **useful** context window are different. A model trained mostly on 32,000-token documents may accept 1,000,000 tokens but reason poorly over most of them. Section 6 explains this.

## 3. How models are trained, and why it shapes behaviour

1. **Pretraining.** The model learns next-token prediction on trillions of tokens of cleaned web text, code and books. This is where general knowledge and language skill come from.
2. **Midtraining.** Near the end of pretraining, labs often shift the data mix toward high-quality maths, code and long documents. Small amounts of this data late in training have an outsized effect.
3. **Instruction tuning (SFT).** The model is trained on examples of prompts and good answers, so it learns to follow instructions instead of just continuing text.
4. **Preference learning (RLHF or DPO).** People compare two answers and pick the better one. The model learns to produce the preferred kind. The catch: people prefer answers that *sound* confident and agreeable, so models learn **sycophancy**, agreeing with the user even when the user is wrong.
5. **Reinforcement learning with verifiable rewards (RLVR).** Instead of asking people, a program checks the answer: did the code pass the tests, is the maths answer correct? Because the check is objective and cheap, labs can run huge amounts of this training. This is the main reason models improved so quickly at coding and maths after 2024. Agent training uses the same idea, with whole environments as the checker (lesson 11).

**Why this matters to you:** a model is strongest at things it was rewarded for. Today's models are heavily trained on coding and tool-use tasks, so they are often better at "write a bash command to find the file" than at "carefully read this 200-page contract". Design your agent to play to that strength. For example, give it a search tool and a terminal instead of pasting a huge document.

## 4. Inference: where your time and money go

Generating an answer has two phases:

- **Prefill:** the model reads your whole prompt at once, in parallel. This is fast per token.
- **Decode:** the model writes the answer one token at a time. Each new token needs a full pass through the model. Decode speed is limited by how fast the GPU can read memory, not by raw compute.

So **output tokens are slower and usually more expensive than input tokens**. An agent that writes long reasoning before every tool call pays for it in time.

### Prompt caching and the "append only" rule

<p align="center"><img src="images/fig-02-cache.svg" alt="Prompt caching rewards a stable prefix" width="100%"></p>
<p align="center"><em>Figure 2.2: Prompt caching reuses work for an identical start of the prompt. Appending keeps the cache; editing early text throws away everything after the edit.</em></p>

The KV cache can be reused across calls. If two calls start with the same exact text, the provider can skip recomputing that shared start. Most providers (OpenAI, Anthropic, Google, Azure, Bedrock) offer this as **prompt caching**, with cached input tokens billed at a large discount.

The cache only works on an **identical prefix**. If you change anything early in the prompt (for example, you put the current time at the top of the system prompt), everything after that change is recomputed and paid in full.

This leads to an important agent design rule:

> **Keep the start of the context stable, and append new information at the end.**

```text
GOOD (cache-friendly)                 BAD (cache-breaking)
[system prompt, never changes]        [system prompt + "Current time: 14:02:31"]
[tool schemas, never change]          [tool schemas, re-sorted each call]
[turn 1][turn 2][turn 3] ...          [turn 1][summary edited][turn 3] ...
[new observation]  <- only this       <- everything after the first change
                      is new             is recomputed
```

### Making inference faster

- **Speculative decoding:** a small, fast model drafts several tokens, and the big model checks them all in one pass. When the draft is right (often, for predictable text like code), you get several tokens for the price of one step.
- **Test-time compute:** spend more computation on hard problems. Reasoning models do this by "thinking" longer. You can also do it from outside: sample several answers and pick one by majority vote (self-consistency) or with a verifier, such as running the tests.

## 5. What agents need from the model

### Structured output

Agents pass data between steps, so a reply often has to be valid JSON with specific fields. Three ways to get it, from weakest to strongest:

1. **Ask nicely** in the prompt ("Reply in JSON"). Works most of the time. Breaks sometimes.
2. **JSON mode:** the API guarantees valid JSON, but not your fields.
3. **Constrained decoding / structured outputs:** you give a JSON schema, and the provider only allows tokens that keep the output valid against it. The output is guaranteed to parse and match the schema.

```python
from pydantic import BaseModel
from openai import OpenAI

class Ticket(BaseModel):
    category: str          # "billing" | "bug" | "other"
    urgent: bool
    summary: str

client = OpenAI()
resp = client.chat.completions.parse(   # older SDKs: client.beta.chat.completions.parse
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "My card was charged twice and I need it fixed today!"}],
    response_format=Ticket,
)
ticket = resp.choices[0].message.parsed
print(ticket.category, ticket.urgent)
```

DSPy (lesson 05) takes this further with **signatures**: you declare typed inputs and outputs and the framework builds and parses the prompt for you.

### Tool calling

The model returns a tool name and JSON arguments instead of text. Under the hood this is structured output too. Lesson 04 covers it in depth.

### Good context: "context engineering"

Prompt engineering was about the wording of one prompt. **Context engineering** is about everything in the window at each step: the system prompt, the tool list, the conversation so far, retrieved documents, memories, and tool results. For agents, the second matters far more than the first.

## 6. Context rot: more is not better

It is tempting to give the model everything. Research shows that is a mistake:

- **Lost in the middle** (Liu et al., 2023): models use information at the start and end of a long context well, and miss information in the middle.
- **Context rot:** as the context fills up, answer quality drops, even on simple tasks and even when the needed fact is right there. Distracting but similar text hurts most.

So, for agents:

- **Give the agent only the tools it needs** for the task. Fifty tool schemas cost tokens and confuse the choice.
- **Retrieve, do not paste.** Let the agent search for the relevant file or passage rather than loading everything.
- **Trim tool outputs.** Show the first and last 2,000 characters of a long log, and tell the model the rest was cut.
- **Append, keep the prefix stable** (section 4).
- **Compact when full:** summarise old turns into a short note. Be careful: a summary can drop the one detail that mattered later (the exact file path, the error code). Good compaction keeps such specifics.

```python
def trim(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - limit
    return f"{text[:half]}\n... [{cut} characters cut] ...\n{text[-half:]}"
```

## 7. Choosing a model for an agent

There is no single best model. Compare on what your agent does:

| Question | Why it matters |
|---|---|
| How reliable is its tool calling on *my* tools? | The core of an agent. Test it, do not trust leaderboards. |
| How does quality hold up at my typical context length? | Context rot differs a lot between models. |
| Cost per task, not per token | A cheaper model that needs twice as many steps is not cheaper. |
| Latency per step × number of steps | Users feel the total. |
| Does it support structured outputs and prompt caching? | Big reliability and cost wins. |
| Can I run it where my data must stay? | On-prem, a specific cloud region, or a private endpoint. |

A common pattern is **routing**: a small, fast model handles easy steps and a large model handles hard ones (lesson 06).

## Common mistakes

- High temperature for tool calls, then wondering why arguments are flaky.
- Putting a timestamp or random ID at the top of the system prompt, which breaks prompt caching on every call.
- Loading entire documents or full logs into the context "just in case".
- Choosing a model from a public leaderboard without testing it on your own tasks.
- Treating "the model accepts 1M tokens" as "the model reasons well over 1M tokens".

## Key takeaways

- An LLM predicts the next token. Sampling settings change how reliable its outputs are.
- Long contexts cost more, and quality drops as context fills (context rot, lost in the middle).
- Output tokens are slower than input tokens. Keep the context prefix stable to use prompt caching.
- Use structured outputs for anything your code will parse.
- Models are best at what they were rewarded for, today mostly code and tool use. Design around that.

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023)
- Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022)
- Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- OpenAI, [Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs)

## Try it

1. Take any chat model with an API. Send the same tool-calling prompt 10 times at temperature 0 and 10 times at temperature 1. Count how often it returns valid JSON with the right tool name and correct argument types.
2. Repeat with structured outputs (a JSON schema). Write down what changed.
3. Measure prompt caching: send the same long system prompt (2,000+ tokens) twice and read the `cached_tokens` field (or your provider's equivalent) in the usage data. Then add a timestamp at the top and send it twice more. What happened to the cached count?
4. Hide one fact in the middle of a 30,000-token document and ask about it. Then move it to the start. Does the answer change?
