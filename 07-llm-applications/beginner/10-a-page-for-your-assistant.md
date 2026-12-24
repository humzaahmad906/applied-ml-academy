# 7.10 A Page for Your Assistant

Your assistant passes its test. Then a colleague tries it. They type "Do you have express delivery?" and get a good answer. Next they type "And how much is it?" and get "I don't know".

The price is in the documents. The search works. But the second question has no word to search for, and your code sent it alone, without the first one. None of your test questions looked like that, because you wrote each of them to stand by itself.

A page and another person show you this in two minutes. In this lesson we build that page, and make it safe to share.

By the end you will be able to:

- say what a page can show you that a test set cannot, and what it cannot prove
- choose between Streamlit, Gradio and a small web page, by knowing what runs again after a click
- stream an answer, and show its sources and its failed checks
- read thumbs without fooling yourself
- put a login and a spending limit in front, before anyone gets the address

**You need:** lessons [7.2](02-calling-a-model.md) and [7.9](09-answers-you-can-check.md). For your own page (the third way in section 3, and section 4) also [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md) (routes), [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) (keys) and [1.33](../../01-python-software-engineering/intermediate/33-async-and-streaming.md) (streams). **Time:** about 3 hours.

The code is [`code/assistant_page.py`](../code/assistant_page.py). By default it uses a toy assistant that searches three short help pages and copies the best sentence. So you can test the page without a model and without cost. The Streamlit and Gradio versions follow the documentation of 23 December 2026 and have not been run.

> Run it yourself: `uv pip install "fastapi[standard]>=0.135" numpy`, then `python code/assistant_page.py check`

It checks the sums of this lesson and the web service, and stops at the first check that fails.

## 1. What a page finds

A test set can only fail on the kinds of question that somebody thought of. Suppose 3% of real questions are follow-ups like the one above (an example value). If your 50 test questions were a random sample of real ones, the chance that not one is a follow-up is

$$
0.97^{50} = 0.22
$$

But they are not a random sample. You wrote them, with the documents open. If you never write follow-ups, the chance of missing them is 1, with 50 questions or with 5,000.

A person who does not know your documents does other things too:

- types "warrenty drill??" and not a clean sentence
- asks two things in one message
- pastes a whole e-mail and asks "is this right?"
- reads the first line, and does not open the source

**What it cannot prove.** Ten friendly colleagues are not your users. So never turn a demo into a score. Use it to find *kinds* of failure. Then write test questions of that kind, and let the test set count them, as in lesson 7.5.

The follow-up needs a repair of its own. Rewrite the new question with the help of the earlier ones, so that "And how much is it?" becomes "How much is express delivery?" Then search with that. Lesson [7.14](../intermediate/14-hard-questions.md) shows rewriting, and how it can harm. Sending the history to the model, as in lesson 7.2, does not repair this. The *search* still sees only the new question.

## 2. Keep the page thin

The first decision is what does *not* belong in the page. Search, prompt, model and citation check stay in one place that knows nothing about buttons. Then the page and your tests run the same code. If the page has its own copy of the prompt, you will test one system and show another.

So the assistant is a generator. It gives out events in a fixed order:

```python
def answer(self, question):
    ...
    yield "sources", [...]                 # what the search found
    for piece in self.write(question, passages):
        yield "text", piece                # many times
    yield "end", {"answer": ..., "ok": ..., "problems": ..., "read": ..., "written": ...}
```

`ok` and `problems` come from `check_citations` in lesson 7.9. `read` and `written` are token counts, for the bill. A second small function, `run`, passes the events on and writes the log at the end. All three pages below use both. The difference is only how they draw.

## 3. Three ways to make a page

What separates the three tools is one question: **what runs again when somebody clicks?**

### Streamlit: the whole script

Streamlit's rule is short. When something on the screen has to change, it [runs your Python file again, from top to bottom](https://docs.streamlit.io/get-started/fundamentals/main-concepts). There are no events to connect. A page reads like a script:

```python
question = st.chat_input("Your question")
if question:
    st.write(answer_for(question))
```

After a click, every variable is made new. That has two results.

**Loading.** Say the model takes 8 seconds to load (an example value), and the load is a normal line in the script. Somebody opens the page, asks 3 questions and clicks 2 thumbs. The script runs $1 + 3 + 2 = 6$ times, so the person waits $6 \times 8 = 48$ seconds for loading alone. A click on a thumb costs 8 seconds.

The repair is a function marked with `st.cache_resource`. It runs once, and its result is [shared by all users, sessions and reruns](https://docs.streamlit.io/develop/concepts/architecture/caching). Several people use the same object at the same moment, so it must be safe for threads.

**Forgetting.** In the run after the thumb, `chat_input` is empty again, because nobody sent a question. The `if` is false, and the answer disappears from the screen. So each turn must be kept in `st.session_state`, a small store for each open tab, and drawn again in every run:

```python
history = st.session_state.setdefault("history", [])
for turn in history:
    st.chat_message("user").text(turn["question"])
    st.chat_message("assistant").text(turn["answer"])
```

Draw it from the store, and do not call the model again. Otherwise one click on a thumb pays for every answer in the talk a second time.

### Gradio: one function

In Gradio you connect functions to events. The file runs once, when the program starts. After that, a click runs only the function that belongs to it. For a chat, one function is enough:

```python
def reply(message, history):
    text = ""
    for piece in pieces_for(message):
        text += piece
        yield text

gr.ChatInterface(reply).launch()
```

Two details matter. Each `yield` [replaces the previous one](https://www.gradio.app/guides/creating-a-chatbot-fast), so you yield the whole text so far and not only the new piece. And names outside the function are [shared between all users](https://www.gradio.app/guides/interface-state). A model there is right. A list with somebody's questions there would show them to everyone. The talk itself comes in through `history`, which is separate for each person.

**The line.** By default, a function handles [one request at a time](https://www.gradio.app/guides/queuing), and the others wait. If four people ask together and an answer takes 6 seconds, the last one waits $3 \times 6 = 18$ seconds for a start and has the answer after 24. If your function only waits for a hosted model, raise `concurrency_limit`.

### Your own page: one route

The third way is a FastAPI service with one HTML page. A click calls one route. The text on the screen lives in the browser, so nothing has to be drawn again. You write more HTML and JavaScript, and in return you decide everything.

![What runs again after one click, in the three tools](../images/what-runs-again.svg)

### Which one?

| | Streamlit | Gradio | Your own page |
|---|---|---|---|
| After a click runs | the whole file | one function | one route |
| You must take care of | caching, keeping the talk | names outside functions are shared | everything on the screen |
| Good for | an inside tool with filters, tables and charts | showing one model quickly | a page inside a product, or many users |
| Moves into your product | no, you rebuild the page | partly, inside a FastAPI app | yes |

If the core is separate, as in section 2, changing later costs you only the page.

## 4. Streaming

Writing is slow. Say a model needs 1 second before the first word and then writes 30 tokens a second (example values). An answer of 300 tokens is complete after $1 + 300/30 = 11$ seconds. Without streaming, people look at an empty box for 11 seconds. With it, they start to read after 1. The total is the same.

An old rule of thumb from [user research](https://www.nngroup.com/articles/response-times-3-important-limits/) says why this matters: after about 1 second a person's flow of thought breaks, and after about 10 their attention goes elsewhere.

### From the server

Lesson 1.33 introduced server-sent events: small blocks of text, each ended by an empty line. FastAPI [can send them as the answer to a POST](https://fastapi.tiangolo.com/tutorial/server-sent-events/), so the question travels in the body and not in the address, where logs would keep it:

```python
@app.post("/ask", response_class=EventSourceResponse)
def ask(body: Question, key: Annotated[str, Depends(ticket)]) -> Iterable[ServerSentEvent]:
    for kind, value in run(store, assistant, key, body.question):
        yield ServerSentEvent(event=kind, data=value)
```

`ticket` checks the login and the budget. It is a dependency for a good reason. A stream sends its status first. If the check stood inside the function, the browser would already have "200 OK" when we find out that the money is gone. A dependency runs before the stream begins, so it can still answer 401 or 429.

### In the browser (optional)

> Optional, go deeper: only if you write your own page. Streamlit and Gradio do this for you.

The browser's ready-made `EventSource` can only send a GET. So we use `fetch` and read the pieces ourselves. There is one trap. The network cuts the stream wherever it likes, not between events. Two pieces may arrive like this:

```text
piece 1:   event: text\ndata: "30 da
piece 2:   ys"\n\nevent: te
```

Read piece 1 alone, and the JSON is broken. So keep what is not finished:

```javascript
function readEvents(buffer) {                 // returns [finished events, the unfinished rest]
  const blocks = buffer.split("\n\n"), rest = blocks.pop(), events = [];
  ...
  return [events, rest];
}
```

By hand: after piece 1, there is no empty line yet, so all of it is rest. After piece 2 the buffer is `event: text\ndata: "30 days"\n\nevent: te`. Splitting gives one finished event with the text "30 days", and the rest `event: te` waits for the next piece. A program that skips this may work on your own computer and fail for users far away.

### Streaming against checking

`check_citations` needs the finished sentence. With streaming, people read the answer before it has been checked. You have two choices:

1. **Stream, then mark.** The text appears at once, and a warning follows if the check fails. Some people have stopped reading by then.
2. **Hold back, then show.** Nobody sees an unchecked word, and everybody waits.

Our page does the first, which is right for a demo where the text says "it can be wrong". For prices, medicine or law, take the second. Show the found sources while people wait, because the search is finished long before the answer.

## 5. Show the sources, safely

The page shows each passage with its number and the name of its document, closed at first, open after one click. Show them for a refusal too. "I don't know", next to a passage that has the answer, tells you at once which step broke.

**Text is not HTML.** A document can contain `<b>` or `<img src=x onerror=...>`, and a model can copy it. If your page puts that text in with `innerHTML`, the browser obeys it. Whoever can edit one document could then run code on every reader's screen. [MDN advises](https://developer.mozilla.org/en-US/docs/Web/API/Node/textContent) `textContent`, which shows the characters and runs nothing. Our page uses only that.

The same holds for Markdown. If the page turns the answer into formatted text, a picture link in the answer makes each reader's browser call the address in that link. So show plain text until you need more. Streamlit and Gradio format Markdown by default in a chat. Our versions switch that off, with `st.text` and `gr.Chatbot(render_markdown=False)`.

## 6. Thumbs and the log

For each question, the script stores one row: a random id, the day, the person, the question, the answer, the names of the sources, the check, the tokens, the time to the first text, the total time, and later the thumb. With the row, you can repeat the question behind a thumb down.

A vote carries the id of its answer. Only the person who got that answer may vote on it, and a second vote replaces the first.

These rows hold what people typed. Say so on the page, keep them for a fixed time (`KEEP_DAYS`, 30 here, and old rows are removed at the next question), and never commit the file. Lesson [7.20](../intermediate/20-keeping-it-healthy.md) says what else must stay out of a log.

Gradio and Streamlit have thumbs ready. `flagging_mode="manual"` in Gradio [writes the vote and the whole talk to a CSV file](https://www.gradio.app/guides/creating-a-chatbot-fast). Streamlit has [`st.feedback`](https://docs.streamlit.io/develop/api-reference/widgets/st.feedback), which gives 1 for up and 0 for down.

### What do the votes say?

Take 200 answers with 18 thumbs up and 12 down (example values). Is the assistant wrong 40% of the time, because $12 / 30 = 0.40$?

We know nothing about the 170 who did not click. If all of them were happy, the bad share is $12 / 200 = 6\%$. If all of them were unhappy, it is $(200 - 18) / 200 = 91\%$. The truth can be anywhere between 6% and 91%. **Votes do not measure quality.**

They are still worth having, as a list of answers to read first. Read every thumb down, and about as many answers without a vote. For each bad one, look at the pages that the search found. If the right one is missing, the search broke. If it is there, the prompt or the model did. (Lesson 7.15 does this with numbers.) Then write a clean question of that kind, with the right answer from a person, and add it to your *development* questions. Do not fill the final test set with complaints, or it no longer looks like normal traffic.

## 7. Before you share the address

Once the page has a public address, programs will find it, and each question costs you money. Do the next two steps first.

### The sum that should worry you

Take a hosted model at 2 dollars per million tokens read and 10 per million written, the prices of one model in lesson [7.18](../intermediate/18-serving-and-cost.md). One question reads at most 1,500 tokens and writes at most 300:

$$
\frac{1500 \times 2 + 300 \times 10}{1{,}000{,}000} = 0.006 \text{ dollars}
$$

Now a forgotten loop asks once a second, for a day: $86{,}400 \times 0.006 = 518.40$ dollars.

### A login

One shared password will be passed on. So make one for each person. `python code/assistant_page.py invite ana` makes a random password and its hash. The server gets only the hash, in an environment variable. A plain hash is enough here *because* the password is long and random (lesson 1.31).

The page uses [HTTP Basic login](https://fastapi.tiangolo.com/advanced/security/http-basic-auth/): the browser asks for name and password, and sends them with every request. Two warnings. They are only encoded, not encrypted, so a public address must use HTTPS. And the browser sends them even when another website causes the request. Our route accepts only JSON, and a browser does not let a foreign page send JSON without asking our server first. We never say yes, so such a request stops there.

For more than a handful of people, use a login service that your company already has. Streamlit connects to one with [`st.login`](https://docs.streamlit.io/develop/api-reference/user/st.login). Gradio has `launch(auth=...)`, and its own page [says](https://www.gradio.app/guides/sharing-your-app) that this is basic: no rate limit, and no lock after many wrong tries.

The same page describes `launch(share=True)`. It gives a public link to the program on *your* computer, open to anyone who has it. It lasts a week. Never use it without `auth` and a limit.

### A spending limit

The obvious check is: "If less than 5 dollars are spent today, go on. After the answer, add its cost." Now 4.990 dollars are spent, and ten questions arrive together. All ten look, all ten see 4.990, and all ten start. You end at up to $4.990 + 10 \times 0.006 = 5.050$.

So book the money **before** the work, at the highest possible price, and correct it afterwards:

```python
def reserve(self, person, question):
    most = price(MAX_READ, MAX_WRITTEN)
    with self.lock, self.db:
        ...                                      # total and own: booked today, by all and by this person
        if own + most > self.user_limit:
            raise LimitReached("You have used your questions for today.")
        if total + most > self.day_limit:
            raise LimitReached("The demo has used its budget for today.")
        self.db.execute("INSERT INTO answers ...")
```

Again by hand. The first question books $4.990 + 0.006 = 4.996$ and may start. The second would need 5.002 and is refused. The lock lets only one question look at a time.

After the answer, `settle` replaces the booked price with the real one. If the program crashes in between, or the reader closes the page, the high price stays booked.

The code counts in whole millionths of a dollar, so there are no rounding errors: 1 dollar per million tokens is 1 millionth per token. The sums live in the same SQLite file as the log. A limit in memory would start again from zero at every restart.

**Choose the numbers.** 5 dollars a day pay for $5 / 0.006 = 833$ questions. Give each person 0.24 dollars, which is 40 questions. Then 20 people can spend at most 4.80, and one person with a loop cannot take the page away from the rest.

The limit holds only if the two maximums are true. So the code drops passages until the whole prompt, with the markers of the chat template, fits in 1,500 tokens, sets the highest number of new tokens, and refuses questions above 500 characters. If your model thinks before it writes, those tokens are billed as well and must be inside the maximum.

**Put a second wall behind it.** Your own code can have a bug. Most providers let you set a limit in their settings. Anthropic's console, for example, has a [monthly spend limit](https://platform.claude.com/docs/en/api/rate-limits) that you can set below your cap. Use a separate key for the demo, so that you can switch it off without stopping anything else.

## 8. Try it on people

First run the page alone:

> Run it yourself: `python code/assistant_page.py invite ana`, then `ASSISTANT_USERS=ana:<the hash> python code/assistant_page.py serve`, and open `http://127.0.0.1:8000`

Ask "Do you have express delivery?" and then "And how much is it?" Add `model` at the end of the serve line to use the small model from lesson 7.9.

Then find three people who have not read your documents. The test is honest only if you follow three rules:

1. Give them a goal, not a question. "You bought a drill and it broke. What can you do?" If you give them the words, you test your own words.
2. Say nothing while they type. If you explain, you are the assistant.
3. Decide before you start how long you go on, for example 10 questions each.

How to read the 30 rows:

- **A kind of failure that your test set has too.** Good. The test set knows it already.
- **A kind that it does not have.** Write 10 development questions of that kind and measure how bad it is.
- **Right answers, and people still ask again.** Look at the page.
- **No failures at all.** That proves little. A failure that hits 3% of questions stays hidden in 30 with a chance of $0.97^{30} = 0.40$.

## 9. Where it breaks

**1. The stream arrives in one piece.** A server between you and the reader collects the whole answer first. FastAPI sends headers that ask it not to, but some do it anyway. Test through the real address.

**2. Two people, one model.** A local model on one GPU answers one question at a time in our code (`one_at_a_time`). The tenth person waits for nine others. For real use, put a server from lesson 7.18 behind the page.

**3. The demo becomes the product.** Decide the last day at the start and write it on the page. If it should live, it goes through a pass mark first, like the one in Project 1.

## Exercises

**1. By hand.** A Streamlit page loads a model in 5 seconds without a cache. Somebody opens it, asks 4 questions and moves a slider 6 times. How long do they wait for loading? And with `cache_resource`? (Answer: $1 + 4 + 6 = 11$ runs, so 55 seconds. With the cache 5 seconds, and nothing for the next visitor.)

**2. By hand.** A question reads at most 4,000 tokens and writes at most 500, at 0.10 and 0.50 dollars per million. How many questions does a limit of 1 dollar allow at least? (Answer: $4000 \times 0.10 + 500 \times 0.50 = 650$ millionths, so $1{,}000{,}000 / 650 = 1{,}538$.)

**3. By hand.** Out of 500 answers, 40 got a thumb up and 10 a thumb down. Between which shares can the bad answers lie? (Answer: $10/500 = 2\%$ and $(500 - 40)/500 = 92\%$.)

**4. Break it on purpose (optional, section 4).** In `create_app`, call `store.reserve` inside `ask` and not in the dependency. Which check fails, and what does the reader see? (Answer: the check for status 429, which now stops with the error `LimitReached` itself. In a browser the stream has already begun with status 200, so the limit looks like a broken answer.)

**5. Harder.** Repair the follow-up question. Let the model rewrite it with the help of the last two, and show the rewritten question above the answer. Why show it? (Answer: if the rewrite is wrong, the reader sees at once why the answer is about something else.)

## Check yourself

<details>
<summary>Your demo had 25 thumbs up and 1 down. Can you write "96% satisfied"?</summary>

No. It is 96% of those who clicked. You must know how many did not, and then the range is wide.
</details>

<details>
<summary>Why does the limit book the highest price before the call and not the real price after it?</summary>

Several questions can be under way together. Each would see the old total and start. Booked money is visible to the next one.
</details>

## Summary

- A page finds kinds of questions that you did not think of. The test set then counts them.
- Keep the assistant out of the page, so that tests and people use the same code.
- Streamlit runs the whole file after a click, Gradio one function, your own page one route. Caching, sharing and forgetting follow from that.
- Streaming shows text before it is checked. Decide if that is acceptable for your subject.
- Put text into a page as text, never as HTML.
- Votes tell you what to read, not how good the system is.
- Before you share: one login for each person, money booked before the work, and a second limit at the provider.

**Next: [7.11 Project 1: A Small Assistant You Tested](11-project-first-assistant.md).** You have all the parts: a call, a prompt, a search, a checked answer, a test and a page. In the project you put them together for a small shop, and hold the result against a pass mark.

## Further reading

- [Streamlit: basic concepts](https://docs.streamlit.io/get-started/fundamentals/main-concepts). The part on data flow explains the reruns.
- [Gradio: sharing your app](https://www.gradio.app/guides/sharing-your-app). Links, logins and rate limits.
