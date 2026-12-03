# 02: LLMs for Agent Builders

Stanford slides: [Lecture 2, LLMs for Builders](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf)

## Why this matters

You will not train the model, but its design sets the limits of your agent: how much context it can use, how fast it answers, what it is good at. Knowing why those limits exist lets you design around them.

## What a language model does

A language model gives a probability to every possible next token, given the tokens so far. The probability of a whole text is the product of those next-token probabilities. In practice we add log probabilities instead, so the numbers do not shrink to zero.

Because it is a *generative* model, you can sample from it. How you sample matters:

- **Greedy:** always take the top token. Repeatable, can get stuck.
- **Temperature:** below 1 makes the model more sure, above 1 more random.
- **Top-k / top-p:** sample only from the k best tokens, or from the smallest set whose probabilities add up to p.

Rule of thumb: low temperature for code, maths and tool calls. Higher for creative text.

## The architecture in one paragraph

Modern LLMs are **decoder-only transformers**. Tokens become vectors, a stack of blocks mixes information between them with causal self-attention, and a final layer predicts the next token. Attention cost grows with the square of the sequence length, and the model keeps a **KV cache** of past keys and values. Some new models mix in *linear attention* layers, which keep a fixed-size state. They are cheaper on long inputs but recall long-range detail less well. A model's useful context length is limited by what it saw in training.

## How models are trained

1. **Pretraining:** next-token prediction on huge cleaned web, code and book data. Shifting the data mix toward maths or code near the end ("midtraining") boosts those skills.
2. **Instruction tuning:** train on prompt and answer pairs.
3. **Preference learning (RLHF):** learn from which answer people prefer. Human labels are noisy and can teach the model to flatter (sycophancy).
4. **RL with verifiable rewards (RLVR):** reward answers a program can check, like passing unit tests or a correct final number. This is why models got much better at code and maths. Agent training uses the same idea, with environments as the checker.

## Inference, and why it shapes cost

- **Prefill:** the whole prompt is processed in parallel. Fast per token.
- **Decode:** output tokens come one by one. Slow, and limited by memory speed, not compute.
- **KV cache:** stores past work so decode does not redo it. If you **edit** earlier parts of the context, the cache after that point is thrown away and you pay again. So agents should **append** to the context, not rewrite it.
- **Speculative decoding:** a small model guesses tokens and the big model checks them. Faster when output is predictable.
- **Test-time compute:** reasoning models think longer for harder tasks. Sampling many answers and picking with a verifier (or by majority vote) also helps.

## What agents need from an LLM

- **Structured output.** Agents pass data between parts, so outputs must follow a schema. *Constrained decoding* forces valid JSON. DSPy *signatures* name typed input and output fields.
- **Tool calling.** The model emits a function name and arguments.
- **Good context.** This is now called **context engineering**: choosing what goes into the window (system prompt, history, memories, tool results, files).

### Context rot

More context is not always better. Quality drops as the context fills, and models miss facts in the middle of long inputs. So:

- Give the agent only the tools it needs.
- Retrieve relevant files instead of pasting everything.
- Append in order to keep the KV cache warm.
- When the window gets full, **compact**: summarize old turns. But summaries can drop the one detail that mattered.

## Key takeaways

- Architecture sets context limits and cost. Training choices (verifiable rewards) set what the model is good at.
- Decode is the slow part. Editing early context breaks the cache.
- Agents need structured output, tool calls and careful context engineering.
- Match the model to the task and build your scaffold around its strengths.

## Try it

Take any chat model with an API. Send the same tool-calling prompt 10 times at temperature 0 and 10 times at temperature 1. Count how often it returns valid JSON with the right tool name. Then add a JSON schema (structured output mode) and repeat. Write down what changed.
