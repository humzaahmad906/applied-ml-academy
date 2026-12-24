# 7.3 Reliable Output from an LLM

In lesson 7.1 a person read the replies. Now a program reads them. You ask the model for JSON, your code loads it, and the booking goes into the database. It works all morning. Then one reply starts with "Here is the JSON you asked for:" and the program stops.

Say this happens **one time in fifty**. (An example, not a measured rate.) This lesson shows why that is a lot, and builds a decoder that *cannot* write the wrong format. Then it asks the harder question: is the reply right, or only tidy?

By the end you will be able to:

- work out by hand what temperature and top-p do to the next token
- write a schema, and check a reply against it
- say when a retry helps and when it wastes money
- explain how constrained decoding works (building it from scratch is optional)
- count valid replies and correct replies apart, and explain why they differ

**You need:** lessons 7.1 and 7.2, and basic Python. **Time:** about 2 hours, plus the lab.

The code is in [`code/structured_output_lab.py`](../code/structured_output_lab.py). The experiment has not been run yet, so this lesson gives no scores. Every number below is worked by hand, is a setting we chose, or is a labelled example.

## 1. One in fifty is a lot

Oddwell Tool Hire, our invented shop, wants to turn each customer message into a booking:

> Please bring the cement mixer to 14 Mill Lane. We want it for 4 days.

```json
{"tool": "cement mixer", "days": 4, "delivery": true}
```

**JSON** is a plain text format for data that programs can read. It is strict. Each of these replies means the right thing, and none of them loads:

| Reply | What is wrong |
|---|---|
| `Here is the JSON: {"tool": ...}` | Extra words |
| `{'tool': 'cement mixer'}` | Single quotes |
| `{"days": 4,}` | A comma before the bracket |
| `{"tool": "cement mixer", "da` | Cut off at the token limit |

With 1,000 messages a day and one failure in fifty, 20 bookings a day break. It gets worse when calls are chained. If a task needs 10 calls in a row and each works 98% of the time, all ten work $0.98^{10} = 82\%$ of the time. Almost one task in five fails.

Now look inside one reply. Say it has 40 tokens (the small pieces a model writes), each with the same small chance $q$ of breaking it. Then $(1-q)^{40} = 0.98$, so

$$
q = 1 - 0.98^{1/40} \approx 0.0005
$$

One bad token in 2,000 is enough. A better prompt lowers $q$, but cannot promise zero. To do better, we must look at how a token is chosen.

## 2. How the next token is chosen

At each step the model gives every token in its vocabulary a score, called a **logit**. Higher means more likely. **Softmax** turns the scores into chances that add up to 1. With score $z_i$ for token $i$:

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

$T$ is the **temperature**. We then pick a token using those chances. This is called **sampling**.

### Temperature by hand

Three tokens have scores 2, 1 and 0. At $T = 1$ we need $e^2 = 7.389$, $e^1 = 2.718$ and $e^0 = 1$. They add up to 11.107, so the first token gets $7.389 / 11.107 = 0.665$.

At $T = 0.5$ we divide by 0.5 first, so the scores become 4, 2 and 0. At $T = 2$ they become 1, 0.5 and 0.

| Temperature | Token A | Token B | Token C |
|---|---|---|---|
| 0.5 | 0.867 | 0.117 | 0.016 |
| 1 | 0.665 | 0.245 | 0.090 |
| 2 | 0.506 | 0.307 | 0.186 |

Low temperature stretches the gaps and favours the leader. High temperature flattens them. The order never changes.

We cannot divide by zero. "Temperature 0" means: skip the chances and always take the highest score. This is called **greedy** decoding.

### Top-p by hand

A reply has many steps, so sooner or later an unlikely token gets picked. **Top-p** cuts off this tail. Go down from the most likely token, add up the chances, and stop as soon as the total reaches $p$. Drop the rest.

With $T = 1$ and $p = 0.9$: A gives 0.665. A and B give 0.910, which passes 0.9, so we stop. C is out. Then we share the chances out again so that they add up to 1:

$$
A = \frac{0.665}{0.910} = 0.731 \qquad B = \frac{0.245}{0.910} = 0.269
$$

When the model is sure, top-p keeps one or two tokens. When it is unsure, it keeps many.

### Which settings for JSON?

For a task with one right answer, start with greedy. But it makes the model *repeatable*, not right. If the most likely token breaks the format, greedy breaks it every time. Hosted models may also differ a little between two identical calls, and not every one lets you change these settings, so read your provider's page.

## 3. Say what you want: a schema

A **schema** is a description of the data that code can check. The common standard is [JSON Schema](https://json-schema.org/understanding-json-schema/). The part for each field looks like this:

```json
"tool": {"enum": ["cement mixer", "floor sander", "tile cutter", ...]},
"days": {"type": ["integer", "null"], "minimum": 1, "maximum": 30},
"delivery": {"type": "boolean"}
```

Three choices in it do real work:

- **`enum` lists every allowed value.** Without it you get "mixer", "Cement Mixer" and "concrete mixer", and your database sees three tools.
- **`null` is a way to say "not given".** Many customers do not say how long. If the schema has no room for that, the model must invent a number.
- **All three fields are required.** A missing field could mean "not given" or "the model forgot". With `null` you can tell them apart.

Then check each reply: does it load, and does it match?

```python
def check(reply):
    """Returns (data, None) if the reply is valid, or (None, what is wrong)."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as e:
        return None, f"not JSON: {e}"
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        return None, f"wrong fields: write one object with exactly {FIELDS}"
    days = data["days"]
    if days is not None and not (type(days) is int and 1 <= days <= MAX_DAYS):
        return None, f"wrong days: must be a whole number from 1 to {MAX_DAYS}, or null"
    ...                                    # the same for tool and delivery
    return data, None
```

One trap: in Python, `isinstance(True, int)` is `True`, so with that check `"days": true` would pass as 1 day. That is why we compare the type directly.

At work, a library such as [Pydantic](https://docs.pydantic.dev/) can make both the schema and the check from one small class.

## 4. Try again: retries

If the check fails, ask again. How much does it help?

Suppose each try fails with chance $f$, and the tries have nothing to do with each other. All of $k$ tries fail with chance $f^k$. For $f = 1/50$, that is 1 in 2,500 after two tries and 1 in 125,000 after three. The cost is tiny: about one extra call for every 50 messages.

The weak point is the sentence "the tries have nothing to do with each other".

**Greedy breaks it completely.** The same prompt with greedy decoding is the same calculation, so expect the same broken reply.

**Hard messages break it too.** Failures are not spread evenly. Picture 1,000 messages. In world one, each has a 2% chance of failing. In world two, 980 never fail and 20 always do. Both show "one in fifty" on your dashboard. Three tries fix nearly all of world one and none of world two.

So a retry must *change* something. The best thing to change is what the model knows:

```python
chats[i] += [{"role": "assistant", "content": reply},
             {"role": "user", "content": f"That reply was rejected ({error}). Send only the corrected JSON."}]
```

Now the second try sees its own mistake and the reason.

1. **Set a limit.** We allow two extra tries. After that, send the message to a person.
2. **Count them.** A rising retry rate is an early sign of trouble (lesson 7.20).
3. **Remember what they check.** A retry starts only when the *format* is wrong. A tidy reply with the wrong number of days goes straight through.

## 5. Constrained decoding: block what cannot fit

Look again at section 2. The model gives scores, and *our code* picks the token. So our code can refuse.

**Constrained decoding** does this at every step:

1. Work out which tokens could come next without breaking the format.
2. Set the score of all the others to minus infinity.
3. Apply softmax and pick as usual.

Since $e^{-\infty} = 0$, a blocked token has a chance of exactly zero. No temperature can bring it back.

### One step by hand

The reply so far is `{"tool": "tile cutter", "days": `. Say the scores of the leading tokens are these (made up for the example):

| Token | Score | Chance before | Allowed? | Chance after |
|---|---|---|---|---|
| `"` | 3 | 0.644 | No | 0 |
| `4` | 2 | 0.237 | Yes | 0.731 |
| `null` | 1 | 0.087 | Yes | 0.269 |
| `four` | 0 | 0.032 | No | 0 |

After the block, only scores 2 and 1 are left: $e^2 / (e^2 + e^1) = 7.389 / 10.107 = 0.731$.

The model was about to write `"4"`, a string, which our schema rejects. Now it writes `4`. Notice also what did *not* change. `4` was 2.7 times as likely as `null` before, and it still is. **The block removes options. It adds no knowledge.**

### A small grammar (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

A **grammar** is a set of rules that says which texts are allowed. Ours is a row of slots. Each slot lists the strings that may go there:

```python
def make_grammar(allow_null=True):
    days = [str(n) for n in range(1, MAX_DAYS + 1)] + (["null"] if allow_null else [])
    return [['{"tool": "'], TOOLS, ['", "days": '], days, [', "delivery": '], ["true", "false"], ["}"]]
```

Now we need to know where we are. We can be in several places at once. After the letter `1` in the days slot, we may have finished the number 1, or be halfway through 10, 11 or 19. So we keep a **set of possible places**, and each letter narrows it down:

```python
def start(grammar, slot):
    return {(slot, word, 0) for word in grammar[slot]} if slot < len(grammar) else {(slot, "", 0)}

def advance(grammar, states, text):
    """Every place we could be after reading text. Empty means the text is not allowed."""
    for ch in text:
        new = set()
        for slot, word, pos in states:
            if word[pos:pos + 1] == ch:
                new |= {(slot, word, pos + 1)} if pos + 1 < len(word) else start(grammar, slot + 1)
        states = new
    return states
```

A place is written as (slot, string, letters used). If the next letter matches, move one letter on. At the end of the string, jump to the start of the next slot. When no places are left, the text broke the rules.

**By hand.** At the start of the days slot, all 31 strings are possible.

- Read `4`. Only the string `4` begins with it, because our numbers stop at 30. It is complete, so we are at the start of the next slot, which needs a comma.
- Read `40` instead. After `4` we need a comma and find `0`. No places are left, so the token `40` is blocked.
- Read `1`. Now there are 11 places: the start of the next slot (the number was 1), and one letter into each of 10 to 19.

### Letters are not tokens (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The model does not write letters. It writes tokens, and a token can be `4`, or `null`, or `1,` with a comma attached. One token can finish a slot and begin the next one.

![The seven slots of the grammar, with a pointer on the days slot, and five candidate tokens](../images/grammar-mask.svg)

That is why `advance` takes a whole string. A token is allowed if we can read *all* its letters and still have a place to stand.

Two details matter:

- **The end token.** A model stops by writing a special token. We allow it only when the last slot is finished. So the model cannot stop halfway, and after the final `}` it can do nothing except stop.
- **Speed.** Our model has over 150,000 tokens. The lab checks only those with a possible first letter, and remembers the answer for each set of places.

The `transformers` library calls this before it picks each token. `self.allowed` tries the tokens with `advance`:

```python
def __call__(self, input_ids, scores):
    mask = torch.full_like(scores, -math.inf)
    for row, ids in enumerate(input_ids[:, self.prompt_len:].tolist()):
        mask[row, [self.eos] if self.eos in ids else self.allowed(ids)] = 0
    return scores + mask
```

**Is the output always valid?** Every token must leave at least one place to stand, and the end token is allowed only after the last slot. So a reply that ends by itself matches the grammar. This holds for any model, however weak, because it depends only on our code.

There is one gap. If the token limit is too low, the reply is cut off, and half an object is not valid.

### The real tools

Real JSON has lists inside objects inside lists, so real tools use a fuller **grammar**, a set of rules that says which texts are allowed. [Willard and Louf (2023)](https://arxiv.org/abs/2307.09702) describe the version behind the Outlines library, and [XGrammar](https://arxiv.org/abs/2411.15100) makes it fast for nested formats.

On your own server, [vLLM accepts a schema with the request](https://docs.vllm.ai/en/latest/features/structured_outputs.html):

```python
reply = client.chat.completions.create(
    model=model, messages=messages,
    extra_body={"structured_outputs": {"json": schema}})
```

Older guides use `guided_json` here. The same page says it was removed. Hosted services offer this too, for example [OpenAI](https://developers.openai.com/api/docs/guides/structured-outputs) and [Anthropic](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). (All three pages were read on 23 December 2026.)

Read the small print:

- **JSON mode is weaker than a schema.** OpenAI's page says that both give valid JSON, but only structured outputs follow your schema.
- **A reply can still miss the schema.** Both services say that a refusal, or reaching the token limit, can end a reply early. Check why the reply stopped *before* you load it.
- **Some rules may not be enforced**, such as string lengths on Anthropic's service. Keep your own `check`.

## 6. Valid is not the same as right

A customer writes:

> Could you deliver a tile cutter? I'll tell you later when I'm done with it.

The right value for `days` is `null`. But suppose the model leans towards writing the word "unknown" in quotes. Made-up chances again:

| Token | Chance before | After the block |
|---|---|---|
| `"` (to write `"unknown"`) | 0.90 | 0 |
| `7` | 0.05 | **0.50** |
| `null` | 0.03 | 0.30 |
| `1` | 0.02 | 0.20 |

The model was 90% sure of something sensible that our format does not allow. We blocked it, and out came **7 days**. The reply loads, it matches the schema, and it is an invention.

This is the main lesson. **Constrained decoding turns loud failures into quiet ones.** A broken bracket shows up in your logs. A wrong number shows up in a complaint.

What to do about it:

1. **Give every honest answer a legal form.** Put `null`, "other" or "not sure" in the schema wherever they can be true.
2. **Tell the model about it.** The block does not explain itself. The model sees only the text so far and does not know that `"` was refused. If the prompt says "null if they do not say", then `null` has a good score *before* the block. Always describe the schema in the prompt as well.
3. **Check the meaning with code.** Is the tool free on that day? Is the number of days written in the message? A schema cannot ask these.
4. **Measure correct replies, not valid ones.**

### Order matters

A model writes from left to right, and what it has written affects what comes next. In `{"answer": ..., "reason": ...}` the answer is already fixed when the reason is written. Put `reason` first if you want the thinking to help.

Does a strict format make a model think worse? [Tam and others (2024)](https://arxiv.org/abs/2408.02442) report that reasoning scores fell under format limits, and fell more when the limits were stricter. Test it on your own task. One way out is two steps: let the model think in free text, then ask for the JSON.

## 7. The experiment

| Run | What it tests |
|---|---|
| Prompt only | The schema in words, one example, greedy |
| Prompt only, temperature 1 | What sampling does to the format |
| Prompt + up to 2 retries | The error is sent back each time |
| Constrained | Our decoder, same prompt |
| Constrained, `null` forbidden | A schema with no honest way out |

**The data.** There are 120 messages: 20 wordings, each with all 6 tools. We wrote the wordings ourselves, so we know the right answer to each. In 6 wordings (36 messages) the customer never says how long. Some contain a number that is a trap, such as "my van broke down 2 days ago". Real messages are messier, so compare the methods and do not expect the same scores at work.

**The scores.** For each run we count four things:

- replies that **load** as JSON
- replies that are **valid**, so they pass `check`
- replies that are **correct**, with all three fields right
- **invented days**: valid replies that give a number when the customer gave none

**Keeping it honest.** Messages with the same wording are near copies, so 120 messages are not 120 separate pieces of evidence. We average the score inside each wording, and work out the 95% range over the 20 wordings with `bootstrap_diff` from lesson 7.6. If you change the prompt after reading the results, write new wordings before you report a score.

> Run it yourself: `python code/structured_output_lab.py`

**How to read what you get:**

- **Constrained should be valid on all 120.** The logic in section 5 says so. If it is not, look for a bug or a reply that was cut off.
- **Valid goes up, correct does not.** The format was hiding wrong answers. You need a better prompt or model, not a stricter format.
- **Correct goes down with the constraint.** Read those replies one by one. Look for the case in section 6.
- **Prompt only is already valid every time.** Then there is nothing to fix on this data.
- **Forbidding `null` adds invented days.** That is certain, because a valid reply must then contain a number. The useful question is how many are invented when `null` *is* allowed.

If a range includes zero, you cannot tell the two methods apart.

## 8. Where it breaks

**The value is not on the list.** A customer asks for a chainsaw. Our schema has six tools and no chainsaw, so a constrained model must name one of the six. Add an "other" value, and send those messages to a person.

**The reply never ends.** In a free text field, more letters are always legal. OpenAI's guide warns of a similar case, where JSON mode can produce an endless run of spaces if you never ask for JSON in the prompt. Always set a token limit, and treat "stopped at the limit" as a failure.

**The value is safe to load, not safe to use.** A valid string can still contain something harmful, such as a command for your database. Treat it like text typed by a stranger (lesson 7.20).

## Exercises

**1. Temperature by hand.** Two tokens have scores 1 and 0. What is the chance of the first at $T = 1$ and at $T = 0.5$? (Answer: 0.731 and 0.881.)

**2. Top-p by hand.** The chances are 0.5, 0.3, 0.15 and 0.05, and $p = 0.75$. Which tokens stay, and with what chances? (Answer: the first two, because $0.5 + 0.3 = 0.8$. They become 0.625 and 0.375.)

**3. Follow the letters (optional, section 5).** You are at the start of the days slot. Is the token `30,` allowed? And `31`? And `nul`? (Answer: yes, it finishes the slot and starts the next. No, after `3` only `0` or a comma fits. Yes, because `null` can still be completed.)

**4. The block cannot see ahead.** The model picks between two first tokens, A (0.6) and B (0.4). After A, it would finish in a legal way 1% of the time. After B, 90%. Both are legal so far. If you sampled freely and kept only the legal replies, how often would they start with B? How often does constrained decoding start with B? (Answer: legal replies come from A with chance $0.6 \times 0.01 = 0.006$ and from B with $0.4 \times 0.9 = 0.36$, so B starts $0.36 / 0.366 = 98\%$ of them. Constrained decoding starts with B only 40% of the time, because the block checks what is legal now, not what is likely later.)

## Check yourself

<details>
<summary>Constrained decoding made every reply valid. Is the system reliable now?</summary>

You only know that the format is right. Count the correct replies, and look for values the model was forced to invent.
</details>

<details>
<summary>Why must the prompt describe the schema if the decoder enforces it?</summary>

The decoder only removes tokens. The model does not know the rules, so it may put nearly all its weight on something that gets blocked, and what is left can be close to a guess.
</details>

## Summary

- Small failure rates grow when calls are chained.
- Retries work when failures are random. Send the error back, set a limit and count them.
- Constrained decoding blocks every token that would break the format, so a finished reply is always valid.
- Valid is not right. Leave room for "not given", describe the schema in the prompt, and measure correct replies.

**Next: [7.4 Prompting as a Skill](04-prompting.md).** The format is now safe, and the answer inside it can still be wrong. Next we work on the instructions, and see how one good fix breaks three other messages.

## Further reading

- Willard and Louf, [*Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702) (2023). Constrained decoding as a machine with states, as we built it.
- Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2019). Why the most likely text is often dull, and where top-p comes from.

