<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLM Applications cover">
</p>

<h1 align="center">7. LLM Applications: Beginner</h1>

<p align="center">From your first call to a small assistant that shows its sources and has passed a test.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [7.1 Prompt, RAG or Fine-Tune?](01-prompt-rag-or-fine-tune.md) |
| Size | 11 lessons, 1 of them a project. About 22 hours for the lessons and 1 to 2 days for the project |
| Before you start | Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), and one call to a web API that you made yourself. No machine learning |
| Tools used | Transformers, NumPy, sentence-transformers, pdfplumber, FastAPI |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can program, and you have called a web API. You may use a chat assistant every day, and you have never built one. You do not know machine learning, and you do not need it here.

**Start here if you can** write a function, loop over a list of dicts, read a JSON file, send a request to an API, and find out why your program stopped with an error.

**What you need from courses 4, 5 and 6: nothing.** Words such as token, temperature, embedding and data leakage are explained where they first come up.

If you already have an assistant on your own documents, and you know the range around its score, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 7.1 | [1.18 Packages and Environments](../../01-python-software-engineering/beginner/18-packages-and-environments.md), if a virtual environment is new to you |
| 7.2 | [1.28 How a Request Travels](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) and [1.29 Calling an API that Fails](../../01-python-software-engineering/intermediate/29-calling-an-api.md), if you have not called an API |
| 7.6 | [2.6 The Chain Rule, Exp, Log and Sigmoid](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md), only the parts on exp and log |
| 7.7 | [2.3 A Matrix Is a Map](../../02-maths-for-ml/beginner/03-matrices-as-maps.md) and [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md) |
| 7.10 | Only if you write your own web page: [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md), [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) and [1.33](../../01-python-software-engineering/intermediate/33-async-and-streaming.md). With Streamlit or Gradio you can skip them |

<a id="lessons"></a>
## Lessons

**Talk to a model**

- 7.1 [Prompt, RAG or Fine-Tune?](01-prompt-rag-or-fine-tune.md): what is wrong with a bad answer, and which of three repairs fits.
- 7.2 [Calling a Model: Messages, Memory and the Bill](02-calling-a-model.md): the model forgets everything between two calls, so your program has to remember, and pay for it.
- 7.3 [Reliable Output from an LLM](03-reliable-output.md): JSON that another program can read every time, and why it can still be wrong.
- 7.4 [Prompting as a Skill](04-prompting.md): rules and examples that work, and how to compare two prompts without fooling yourself.
- 7.5 [Build the Test First](05-build-the-test-first.md): how many questions you need, and what a score of 90% really says.

**Let it answer from your documents**

- 7.6 [Keyword Search: BM25 from Scratch](06-keyword-search-bm25.md): build a search engine in plain Python, and measure it.
- 7.7 [Embeddings: Search by Meaning](07-embeddings.md): find "sound" when the customer writes "acoustic". About 3 hours, or 2 without the optional parts.
- 7.8 [Parsing and Chunking](08-parsing-and-chunking.md): get text out of a PDF, and cut it without losing the answer.
- 7.9 [Answers You Can Check](09-answers-you-can-check.md): sources that code can check, and an honest "I don't know".

**Put it in front of people**

- 7.10 [A Page for Your Assistant](10-a-page-for-your-assistant.md): a page with sources, thumbs, a login and a spending limit. About 3 hours.
- 7.11 **[Project 1: A Small Assistant You Tested](11-project-first-assistant.md)**: nine pages of a small shop, your own questions, one pass mark, three real users. 1 to 2 days.

The other lessons take about 2 hours each. Labs that run a model on a CPU can take longer, and you can leave them running.

Parts marked **optional** show how something works inside. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 7.12 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 6 matter now. Questions 7 to 9 matter from the lesson that is named.

<details>
<summary>1. What happens at <code>reply["tool"]</code> if the dict has no key <code>tool</code>?</summary>

The program stops with a `KeyError`. `reply.get("tool")` would give `None`. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>2. A text looks like JSON, but the last bracket is missing. What does <code>json.loads</code> do?</summary>

It raises `JSONDecodeError`. It does not guess. Gap: lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md).
</details>

<details>
<summary>3. What are the parts of an HTTP request that sends JSON to an API?</summary>

A method (POST), an address, headers (such as the key and the content type) and a body with the JSON. Back come a status, headers and a body. Gap: lesson [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md).
</details>

<details>
<summary>4. An API answers with status 429, and another time with 400. What should your program do in each case?</summary>

429 means too many requests: wait, then try again, a limited number of times. 400 means that the request itself is wrong: do not send it again, repair it. Gap: lesson [1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md).
</details>

<details>
<summary>5. Where do you keep the key for a paid API?</summary>

In an environment variable or a secret store, never in the code and never in Git. Gap: lesson [1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md).
</details>

<details>
<summary>6. Why does each project get its own virtual environment?</summary>

Two projects may need different versions of the same package. Gap: lesson [1.18](../../01-python-software-engineering/beginner/18-packages-and-environments.md).
</details>

<details>
<summary>7. From lesson 7.6: a word is in 10 of 1,000 pages, another one in 100. What does a logarithm do with the numbers 100 and 10 (how rare each word is)?</summary>

It turns "10 times rarer" into the same step each time. With base 10, 100 becomes 2 and 10 becomes 1. Gap: lesson [2.6](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md).
</details>

<details>
<summary>8. From lesson 7.7: a table has 5 rows and 3 columns. You multiply it by a vector with 3 numbers. How many numbers come out?</summary>

Five, one for each row. Gap: lesson [2.3](../../02-maths-for-ml/beginner/03-matrices-as-maps.md).
</details>

<details>
<summary>9. From lesson 7.10, only for your own web page: what does FastAPI do when a request has a missing field?</summary>

It checks the body against your model and answers with status 422, before your function runs. Gap: lesson [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md).
</details>

If you miss three or more of the first six, do the named lessons of course 1 first. They are worth the time in every job.

## What you can do at the end

- say whether a problem needs a better prompt, a search, a tuned model, or no model at all
- call a model from your own program, keep the talk going, and work out what it costs
- get JSON that another program can read, and count "readable" and "right" apart
- write a small test set first, and put a range on every score
- build a search over a few hundred pages, by words and by meaning
- make an assistant show its sources, check them in code, and refuse when the pages hold no answer
- put a page in front of real users with a login and a spending limit, and learn from what they do

With this you can add a small, tested assistant to a program that you already work on. If you are a developer, that is the usual first step.

You can also begin course [8, AI Agents and Security](../../08-ai-agents-security/README.md) now. Its first lessons let the model use tools. Its lessons on testing need [7.15](../intermediate/15-testing-rag.md) as well.

## What this level does not make you ready for

- **A job as an AI engineer.** We read 63 adverts on 24 December 2026, and none was for a junior. 43 gave a number of years, and the middle value was 5. You need the next level, course 8, and real work in software.
- **A large library.** With nine pages you can see by eye what the search missed. With 100,000 pages you cannot. [Intermediate](../intermediate/README.md) starts there.
- **Many users.** You know the price of one call. You do not know yet how a service behaves with 200 people at once, or how to notice that it got worse.
- **Pictures, sound and scanned paper.** They come at the next level.
- **Training a model.** That is part of [Advanced](../advanced/README.md), and it needs courses 5 and 6.
