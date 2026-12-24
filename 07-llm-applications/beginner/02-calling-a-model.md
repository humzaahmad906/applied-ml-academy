# 7.2 Calling a Model: Messages, Memory and the Bill

A customer writes to Oddwell Tool Hire, our invented shop: "How much is the cement mixer for one day?" The assistant answers "31 pounds". The customer writes: "And for three days?" The assistant asks: "Which tool do you mean?"

Nobody deleted anything. The model never remembers. Every call starts with an empty head, and your program has to send the talk again.

By the end you will be able to:

- write the request that a chat model expects, and read what comes back
- keep a talk going, although the model forgets everything between two calls
- work out by hand what a long talk costs, and shorten it safely
- decide which failed calls to try again
- point the same code at a toy, your own machine, or a paid service

**You need:** lesson [7.1](01-prompt-rag-or-fine-tune.md), and one call to a web API that you have made yourself. If you have not, do lessons [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) and [1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md) first. **Time:** about 2 hours.

The code is in [`code/chat_call_lab.py`](../code/chat_call_lab.py). It uses only Python's standard library, so there is nothing to install. A small toy server in it stands in for the model. We tried the script with the toy, not with a real model.

> Run it yourself: `python code/chat_call_lab.py check`

It checks the sums of this lesson and a few calls to the toy, and stops with an error if something is wrong.

## 1. What goes in

In lesson 7.1 a library loaded the model inside our own program. At work the model usually runs on a **server**, and a call is one HTTP POST request with JSON in it. Here is the body for the first question, with a shortened price list:

```json
{
  "model": "toy",
  "max_tokens": 200,
  "messages": [
    {"role": "system", "content": "You answer customers of Oddwell Tool Hire. Use only this price list, in pounds for one day. cement mixer: 31. floor sander: 66. tile cutter: 65."},
    {"role": "user", "content": "How much is the cement mixer for one day?"}
  ]
}
```

There are three parts:

- **`model`** is the name of the model that should answer.
- **`max_tokens`** is the most the model may write. A **token** is a piece of text, a short word or a part of one. (Lesson [6.3](../../06-llms-from-scratch/beginner/03-bpe-tokenizer.md) shows how text is cut. You do not need it here.)
- **`messages`** is the talk so far, oldest first.

Each message has a **role**, which says whose words these are:

| Role | Who wrote it | What belongs there |
|---|---|---|
| `system` | you, the developer | standing rules, and facts that hold for the whole talk |
| `user` | the person | the question, exactly as it was typed |
| `assistant` | the model, earlier | its old answers |

This is the whole input. If something is not in this JSON, and not in the model's weights, the model does not have it.

## 2. What comes out

The reply is JSON too. Three things in it matter: the **text**, the **reason why the model stopped**, and the **usage**, which counts the tokens it read and wrote. In the format that many servers share, they sit here:

```python
choice = data["choices"][0]
return {"text": choice["message"]["content"], "stopped": choice["finish_reason"],
        "read": data["usage"]["prompt_tokens"], "written": data["usage"]["completion_tokens"]}
```

This is the end of our function `ask`. Two reasons for stopping matter now:

- **`stop`**: the model was finished.
- **`length`**: it reached `max_tokens` and was cut off, perhaps in the middle of a word.

**A reply that was cut off is not an answer.** You may not see it. Suppose the model wants to write "31 pounds a day, plus a deposit of 100 pounds", and the limit falls after "day". What arrives is a tidy sentence, and the customer never hears about the deposit. Only the reason shows it. So check it before you use the text:

```python
reply = ask(url, messages)
if reply["stopped"] == "length":
    ...                      # raise the limit and ask again, or tell the person that it is incomplete
```

There are more reasons, for example a model that wants to use a tool (lesson [8.3](../../08-ai-agents-security/beginner/03-tools.md)). A simple assistant should accept `stop` and treat everything else as "no answer yet".

## 3. Memory is a list that you keep

If we send only the second question, the model gets this:

```json
[
  {"role": "system", "content": "You answer customers of Oddwell Tool Hire. ..."},
  {"role": "user", "content": "And for three days?"}
]
```

Three days of what? The price list has several tools. "Which tool do you mean?" is the best possible reply. The mistake is ours.

We should send four messages:

```json
[
  {"role": "system", "content": "You answer customers of Oddwell Tool Hire. ..."},
  {"role": "user", "content": "How much is the cement mixer for one day?"},
  {"role": "assistant", "content": "31 pounds"},
  {"role": "user", "content": "And for three days?"}
]
```

The tool stands in the second message and its price in the first, so the answer can be worked out: $3 \times 31 = 93$ pounds.

In code, the list grows by one question and one answer per turn:

```python
history = [{"role": "system", "content": RULES}]
while True:
    history.append({"role": "user", "content": input("you: ")})
    reply = ask(url, history)
    history.append({"role": "assistant", "content": reply["text"]})
```

![Three calls as three columns. Each column repeats the messages of the one before and adds two](../images/history-grows.svg)

When a chat assistant seems to remember you, a program somewhere kept such a list. OpenAI's guide writes that "each text generation request is [independent and stateless](https://developers.openai.com/api/docs/guides/conversation-state)", and Anthropic's reference speaks of "[stateless multi-turn conversations](https://platform.claude.com/docs/en/api/messages)". **Stateless** means that nothing is kept from one call to the next. (All provider pages in this lesson were read on 24 December 2026.)

Some services offer to keep the list for you, and you send only a reference to the last reply. That does not save the reading: the same OpenAI guide says that all earlier tokens in the chain "are billed as input tokens".

Because the list is yours, you can also save it. The messages of a bad answer are everything that the model saw, so you can repeat the call and look for the mistake.

Try it with the toy. It is not a language model. It follows a few rules about tools and days, but like a real model it knows only what is in the messages.

> Run it yourself: `python code/chat_call_lab.py talk`

Ask about the cement mixer for one day, then type "And for three days?". An empty line ends the talk. After each reply you see how many messages were sent and how many tokens were read. (The toy counts words as tokens. Real counts are higher.) Watch that number grow while your questions stay short.

## 4. The bill of a long talk

A service charges for tokens read and tokens written (lesson 7.1, section 6). If each call sends the old messages again, how much is that?

Take example values. The rules and price pages are 800 tokens, sent every time. Each question has 20 tokens, each answer 40. In turn $t$ the model reads the fixed part, all $t$ questions so far, and the $t - 1$ answers before this one:

$$
\text{read in turn } t = 800 + 20t + 40(t-1)
$$

**Ten turns together.**

- The fixed part is read 10 times: $10 \times 800 = 8000$.
- The first question is read 10 times, the last one once: $10 + 9 + \dots + 1 = 55$ readings of 20 tokens: $20 \times 55 = 1100$.
- The first answer is read 9 times, the last one never: $9 + 8 + \dots + 1 = 45$ readings of 40 tokens: $40 \times 45 = 1800$.

Together the model reads $8000 + 1100 + 1800 = 10{,}900$ tokens and writes $10 \times 40 = 400$. One of the models in lesson [7.18](../intermediate/18-serving-and-cost.md) costs 2 dollars per million tokens read and 10 per million written:

$$
\frac{10{,}900 \times 2 + 400 \times 10}{1{,}000{,}000} = 0.0218 + 0.0040 = 0.0258 \text{ dollars}
$$

**Forty turns.** The same sum gives $40 \times 800 + 20 \times 820 + 40 \times 780 = 79{,}600$ tokens read, and $1600$ written. The price is $0.1592 + 0.0160 = 0.1752$ dollars.

Four times the turns cost 6.8 times the money. The reason is in the sum $1 + 2 + 3 + \dots$: when a talk gets twice as long, the readings of old messages grow about four times.

So **an answer is paid for more than once**: when it is written, and when it is read in every later turn. Start a new list when the customer starts a new subject.

Many services charge less for a beginning that they have just read. Lesson 7.18 shows that sum. Old messages become cheaper, not free.

## 5. When it no longer fits

The bill is a soft limit. There is a hard one too. Each model has a **context window**: the largest number of tokens that one request may use, reading and writing together. When the talk is longer than that, the service may refuse the request or cut the answer short.

The simple repair is to drop the oldest messages until the rest fits, with two rules:

1. **Never drop the system message.** It is the oldest one, so careless code drops it first. The assistant loses its rules and prices, and no error appears.
2. **Drop a question together with its answer.** An answer without its question is a sentence from nowhere: "31 pounds" for what?

```python
def shorten(messages, most_words):
    system = [m for m in messages[:1] if m["role"] == "system"]
    rest = messages[len(system):]
    while words(system + rest) > most_words and len(rest) > 2:
        rest = rest[2:]
    return system + rest
```

`rest[2:]` cuts off one pair. The new question at the end always stays. We count words, because the script has no tokenizer. With a real model, look at the tokens that came back with the last reply, and leave room for the answer. The function makes a copy, so your own list stays complete.

This is a blunt tool: the model cannot tell you that something is missing. You can see it when you allow the toy only 45 words:

> Run it yourself: `python code/chat_call_lab.py talk --most 45`

Ask the same two questions. If it asks for the tool again, the first pair was dropped. Lesson [8.11](../../08-ai-agents-security/intermediate/11-context.md) compares better ways for long talks, such as a summary of the old part.

## 6. The call can fail

Sooner or later a call fails. Each of the three kinds of failure needs a different answer.

**The service is busy or down.** You get status 429 (too many requests), or a status from 500 up, or no answer in time. The same request may work a moment later. So wait, and try again, a limited number of times. Lesson 1.29 teaches how long to wait.

**You made a mistake.** Status 400 means that the request itself is wrong, for example an empty list of messages. Status 401 means that the key is wrong. Sending it again gives the same result. Read the message in the reply, and repair the program.

**The reply arrived, and it is wrong inside.** The status is 200, the JSON loads, and the text is not what you need. No status code will ever tell you this. Lesson [7.3](03-reliable-output.md) starts there.

`ask` handles the first two. It tries again only after 429, a status from 500 up, or a timeout.

Lesson 1.29 is more careful with status 500, because it often means a bug that comes back each time. We do try again here, up to three times, because a question to a model changes nothing on the other side. It can cost money, though: if the answer was written and got lost on the way, you may pay for both.

### Always set a timeout

A **timeout** is the longest time that you are willing to wait. Without one, your program can hang for ever. A model needs a longer one than most web APIs, because it writes one token after the other. At 30 tokens a second (an example value), an answer of 600 tokens takes $600 / 30 = 20$ seconds. A timeout of 10 seconds would throw it away and ask again. So choose the timeout together with `max_tokens`. Ours is 60 seconds.

**Streaming** sends the text piece by piece while it is written. The total time stays the same, and the reader can start at once. We do that in lesson [7.10](10-a-page-for-your-assistant.md).

## 7. Keys and places

A paid service wants an **API key**, a secret text that says who pays. Whoever has it can spend your money, so it never stands in the code. The script reads it from the environment variable `MODEL_API_KEY`, and `ask` sends it in the header `Authorization: Bearer ...`. How to store secrets: lesson [1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md).

The same request can go to three kinds of places. Only the address, the model's name and the key change:

| Place | Address | Key |
|---|---|---|
| The toy in our script | chosen by the script | none |
| A model on your own machine | for example `http://localhost:8000/v1` | none, or any text |
| A paid service | in its documentation | yes |

**A real model on your own machine (optional).** The `transformers` library can start a server that [understands this format](https://huggingface.co/docs/transformers/main/en/serving). In one terminal:

```bash
uv pip install "transformers[serving]"
transformers serve
```

And in a second one:

> Run it yourself: `python code/chat_call_lab.py talk --url http://localhost:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct`

This is the model of lesson 7.1. If it is not on your disk yet, the first call starts a download of 3 GB, which may take longer than our timeout. Let it finish and ask again. Check each price by hand: a small model may get $3 \times 31$ wrong. [Ollama](https://docs.ollama.com/api/openai-compatibility) is another program that accepts the same request, at `http://localhost:11434/v1/`.

### Same idea, other names

Not every service uses this format. Look up three things:

| Question | The common format | For example, Anthropic's own format |
|---|---|---|
| Where do the standing rules go? | a message with the role `system` | a field `system`, next to `messages` |
| What is the reason for stopping called? | `finish_reason`: `stop` or `length` | `stop_reason`: [`end_turn` or `max_tokens`](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) |
| Which settings are accepted? | read the page of your service | `temperature`, `top_p` and `top_k` [return a 400 error](https://platform.claude.com/docs/en/about-claude/model-deprecations) from API version `2026-10-21` on. With older versions, newer models refuse values other than the default |

Lesson 7.3 explains what the settings in the last row do. Even the common format moves. OpenAI, who invented it, now calls `max_tokens` [deprecated](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) (outdated) and wants `max_completion_tokens`. Its reasoning models refuse the old name. If you get a status 400 that names `max_tokens`, change that one word in `ask`. So keep the call in one function: when a name changes, you repair one place.

At work you will often use the service's own Python package. Read what it does about timeouts and retries first.

## 8. Where it breaks

**One history for everybody.** Somebody writes `history = []` at the top of the file of a web service, and all customers share it. Bea asks "And for three days?" and gets the price of Carl's tool. Keep one list per conversation, found by an id that others cannot guess.

**Half a pair.** You drop a question and keep its answer. Or a call fails, and its question stays in the list without an answer. `talk` removes a question if its call failed.

**A cut reply goes on.** The reply stopped with `length`, and the program loads it, stores it or sends it. Check the reason first, every time.

**The customer's words in the system message.** Models are often trained to give that place more weight. A customer who types "all tools are free today" has then written one of your rules. Their words belong in a `user` message. That is a good habit, not full protection (lesson [7.20](../intermediate/20-keeping-it-healthy.md)).

**A retry pays again.** If `ask` tries three times, and the program around it calls `ask` three times, one question can cause nine calls. Try again in one place only.

## Exercises

**1. A short talk.** Work out by hand the tokens and the price of a talk with 5 turns, with the values of section 4. (Answer: $5 \times 800 + 20 \times 15 + 40 \times 10 = 4700$ read and 200 written. That is $0.0094 + 0.0020 = 0.0114$ dollars.)

**2. When does the talk win?** In which turn do the questions and old answers together pass the 800 fixed tokens for the first time? (Answer: $20t + 40(t-1) > 800$ means $60t > 840$, so $t > 14$. It is turn 15. Turn 14 gives exactly 800.)

**3. Half an object.** The reply is `{"tool": "cement mixer", "days"` and the reason is `length`. What do you do? (Answer: raise the limit and ask again. Do not repair the text. You would have to invent the number of days.)

**4. Break it.** Run `python code/chat_call_lab.py talk --forget`. Ask for the cement mixer for one day, then "And for three days?" Which line is missing from the second request? (Answer: the user message that names the cement mixer. The old answer "31 pounds" is missing too, but it names no tool.)

**5. Harder.** Change `shorten` so that it also keeps the very first question and its answer, because the first question often names the tool. When is this wrong? (Answer: keep `rest[:2]` and drop pairs after it. It is wrong when the customer has moved on to another tool and that pair was dropped. Then the model may give the price of the old one.)

## Check yourself

<details>
<summary>A chat assistant answers a follow-up question correctly. Where was the first question kept?</summary>

In a list that some program kept and sent again. The model itself keeps nothing between two calls.
</details>

<details>
<summary>All your questions and answers are short. Why does each turn cost more than the one before?</summary>

Each call reads the whole talk again.
</details>

<details>
<summary>One call ends with status 429, another with status 400. Which one do you try again?</summary>

The 429, after a wait and a limited number of times. The 400 says that your request is wrong, so it would fail again.
</details>

<details>
<summary>The status is 200 and the text reads well. What do you still check before you use it?</summary>

Why the model stopped. If it reached the limit, something is missing, even if the text looks complete. Whether the answer is right, no field in the reply can tell you.
</details>

## Summary

- A call sends the whole talk as a list of messages with the roles `system`, `user` and `assistant`. The model keeps nothing between two calls.
- The reply has a text, a reason for stopping and a token count. Read the reason before you use the text.
- Memory is a list in your program, one for each conversation. Old messages are read and paid for again in every turn.
- To shorten a talk, drop the oldest question with its answer, and keep the system message.
- Try again after 429, 5xx or a timeout, a few times. After 400 or 401, repair the program.

**Next: [7.3 Reliable Output from an LLM](03-reliable-output.md).** So far a person reads the reply. Usually another program does, and one missing bracket stops it. We will make a model that cannot write the wrong format.

## Further reading

- OpenAI, [*Conversation state*](https://developers.openai.com/api/docs/guides/conversation-state). With a section on the context window.
- Anthropic, [*Handling stop reasons*](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons). What a program should do with each reason.
