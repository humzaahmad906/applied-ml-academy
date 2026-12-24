<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLM Applications cover">
</p>

<h1 align="center">7. LLM Applications: Intermediate</h1>

<p align="center">Run a product that people depend on: better search, a test for each part, cost, faults, pictures and sound.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [7.12 Vector Search at Scale](12-vector-search.md) |
| Size | 16 lessons, 2 of them projects. About 32 hours for the lessons and a day for each project |
| Before you start | The [Beginner](../beginner/README.md) level, or a small assistant on documents that you built and tested at work |
| Tools used | NumPy, FAISS, sentence-transformers, Transformers, PyTorch, pytesseract. The ideas of vLLM and of vector databases |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You call language models from your own programs, and you have built a small assistant that answers from documents. Now it has to work on a large library, for many people, every day.

**Start here if you can** explain why a model forgets the last message, write a search with BM25, say what range a score of 18 out of 20 has, and make an assistant refuse when its pages hold no answer.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md). People who already build with models often miss the questions on tests and ranges. Then do lesson [7.5](../beginner/05-build-the-test-first.md) first, because every lesson here uses it.

**What you need from courses 4, 5 and 6**

| Before lesson | Do this first |
| --- | --- |
| 7.12 to 7.21 | Nothing. [4.2 What a Model Has to Beat](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md) and [4.3 Splits and Leakage](../../04-machine-learning/beginner/03-splits-and-leakage.md) help |
| 7.22 | Section 3 of lesson [7.7](../beginner/07-embeddings.md), which is optional in Beginner. For the code in sections 3 and 4 also [5.5 Tensors, Shapes and Shape Errors](../../05-deep-learning-vision-rl/beginner/05-tensors-and-shapes.md) and [5.6 Modules, Data and the Training Loop](../../05-deep-learning-vision-rl/beginner/06-training-loop.md). You can leave out these two sections |
| 7.23 | [6.3 A Byte-Level BPE Tokenizer](../../06-llms-from-scratch/beginner/03-bpe-tokenizer.md) and [6.6 Attention by Hand](../../06-llms-from-scratch/beginner/06-attention-by-hand.md) |

<a id="lessons"></a>
## Lessons

**Find the right passage, and prove it**

- 7.12 [Vector Search at Scale](12-vector-search.md): search millions of vectors without comparing each one, and see what you lose. About 3 hours.
- 7.13 [Hybrid Search and Reranking](13-hybrid-and-reranking.md): join words and meaning, then let a slower model sort the best results.
- 7.14 [Hard Questions](14-hard-questions.md): rewrite, split or look twice, and know when a graph is worth its price.
- 7.15 [Testing a RAG System](15-testing-rag.md): was it the search or the model? Then a gate that stops a bad change.
- 7.16 [RAG Tools at Work](16-rag-tools.md): what frameworks and vector databases decide without telling you.
- 7.17 **[Project 2: Document Assistant](17-project-document-assistant.md)**: 35 long documents, a judge and a gate. About a day.

**Run it for many people**

- 7.18 [Serving and Cost](18-serving-and-cost.md): why people wait, what a request costs, and when your own GPU pays.
- 7.19 [Choosing a Model](19-choosing-a-model.md): the best one or the cheap one? It depends on the price of a mistake.
- 7.20 [Keeping It Healthy](20-keeping-it-healthy.md): logs, caches, an alarm for a slow drop, and text that gives orders.
- 7.21 [Find the Cause](21-find-the-cause.md): three things changed on Friday, and on Monday the answers are worse.

**Pictures, sound and paper**

- 7.22 [CLIP: Pictures and Words in One Space](22-clip.md): find a photo with a sentence, and see where that fails. About 2.5 hours.
- 7.23 [Inside a VLM: From Pixels to Tokens](23-inside-a-vlm.md): what a picture costs, and why small print gets lost. About 2.5 hours.
- 7.24 [Speech: Sound to Text and Back](24-speech.md): transcripts, words that nobody said, and voices. About 3 hours.
- 7.25 [Reading Documents: OCR, a VLM, or Both?](25-reading-documents.md): three ways to read a receipt, and how to catch invented amounts. About 3 hours.
- 7-NEW-3 [Searching Pages as Pictures](NEW-3-searching-pages-as-pictures.md): find the page that OCR read wrongly, and show where the answer stands. About 2 hours.
- 7.26 **[Project 3: Document Reader](26-project-document-reader.md)**: receipts in, checked JSON out, doubtful ones to a person. About a day.

The other lessons take about 2 hours each. For 7.15, add the time to label some answers by hand.

The three parts can be read apart. If your work has no pictures and no sound, you can stop after 7.21 and take 7.22 to 7.26 later. If your work is reading documents, do 7.15, 7.18 and then 7.22 to 7.26.

<a id="the-shop"></a>
## The shop in one page

Many examples come from one invented shop, Oddwell Tool Hire. It lends tools to people. This is one page of its handbook:

> Cement mixer, model Drumlin 120. One day costs 31 pounds. We take a deposit of 100 pounds and give it back when the tool returns clean. If it comes back late, we charge 18 pounds for each hour. Staff will find it on shelf H783. To keep it longer, the customer must ring extension 7585 before noon.

There is one such page for each tool, with other numbers. Delivery costs 15 pounds. Customers send short messages, such as "how much is the mixer for 3 days, and can you bring it?" A program turns them into JSON with the fields `tool`, `days` and `delivery`.

For tests on real text, the lessons use public sets: Cranfield (225 questions about 1,400 short papers), SQuAD 2.0 (questions on Wikipedia, some without an answer), HotpotQA (questions that need two pages) and CORD (photos of receipts).

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| token | a piece of a word; models read, write and bill in tokens | [7.1](../beginner/01-prompt-rag-or-fine-tune.md) |
| RAG | search first, then answer from what was found | [7.1](../beginner/01-prompt-rag-or-fine-tune.md) |
| range | the values that fit a score, given how few questions you asked | [7.5](../beginner/05-build-the-test-first.md) |
| paired test | two systems on the same questions; only the questions where they differ count | [7.5](../beginner/05-build-the-test-first.md) |
| recall@10, nDCG | is the right page among the first ten, and how high does it stand? | [7.6](../beginner/06-keyword-search-bm25.md) |
| embedding, cosine | a text as a list of numbers, and how much two of them point the same way | [7.7](../beginner/07-embeddings.md) |
| data leakage | the test, or a near copy of it, was in the training data | [7.7](../beginner/07-embeddings.md) |
| chunk | a piece of a document, the unit that the search returns | [7.8](../beginner/08-parsing-and-chunking.md) |
| needless refusal | "I don't know", although the pages held the answer | [7.9](../beginner/09-answers-you-can-check.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A customer asks for the price of the mixer, and then "And for three days?" The model asks which tool. What did your program forget?</summary>

To send the earlier messages again. Each call starts empty, so the program keeps the list and sends it every time. Gap: lesson [7.2](../beginner/02-calling-a-model.md).
</details>

<details>
<summary>2. All replies are now valid JSON. Are they right?</summary>

Not for that reason. The format is safe, and the tool or the number of days can still be wrong. Count valid and correct apart. Gap: lesson [7.3](../beginner/03-reliable-output.md).
</details>

<details>
<summary>3. Your assistant gets 18 of 20 questions right. What can you say about its real score?</summary>

It lies somewhere between about 70% and 97%. Twenty questions cannot say more. Gap: lesson [7.5](../beginner/05-build-the-test-first.md).
</details>

<details>
<summary>4. A new prompt repairs 6 questions and breaks 3. Is it better?</summary>

You cannot tell. With 9 differences, a split of 6 to 3 or a worse one comes up by luck about half of the time. Gap: lesson [7.5](../beginner/05-build-the-test-first.md).
</details>

<details>
<summary>5. BM25 finds the page for "H783" at once, and finds nothing useful for "machine that dries a wet room". Why?</summary>

It matches words. The code is rare and exact. The page about the dehumidifier may not contain any word of the second question. Gap: lessons [7.6](../beginner/06-keyword-search-bm25.md) and [7.7](../beginner/07-embeddings.md).
</details>

<details>
<summary>6. What does a recall@10 of 0.8 say, and what does it not say?</summary>

On average, 80% of the pages that belong to a question are among the first ten results. It does not say how high they stand, or whether the answer is right. Gap: lesson [7.6](../beginner/06-keyword-search-bm25.md).
</details>

<details>
<summary>7. What is the cosine of (3, 4) and (4, 3)?</summary>

$(12 + 12) / (5 \times 5) = 0.96$. They point almost the same way. Gap: lesson [7.7](../beginner/07-embeddings.md).
</details>

<details>
<summary>8. The assistant says that the late fee is 100 pounds. The page has it right. What may have happened when you cut the page?</summary>

The row of a table lost the names of its columns, so the deposit looks like the fee. Keep the heading and the column names with each chunk. Gap: lesson [7.8](../beginner/08-parsing-and-chunking.md).
</details>

<details>
<summary>9. Your code confirms that the cited passage holds the words of the answer. What is still not proven?</summary>

That the passage means the same thing, and that it answers the question. Gap: lesson [7.9](../beginner/09-answers-you-can-check.md).
</details>

<details>
<summary>10. 95% of the thumbs on your page point up. Is the assistant 95% right?</summary>

No. Few people click, and those who do are not a fair sample. People also like wrong answers that sound good. Gap: lesson [7.10](../beginner/10-a-page-for-your-assistant.md).
</details>

## What you can do at the end

- make a search better with numbers, and stop when it no longer pays
- say for each wrong answer whether the search, the prompt or the model failed
- build a gate that stops a change that makes the system worse
- work out what a request costs and how many people one GPU can serve
- choose a model from your own test and the price of a mistake
- notice a slow drop, and find out which change caused it
- build with pictures, sound and scanned paper, and catch invented values without labels
- send doubtful cases to a person, and say how many errors still get through

Much of the daily work in the adverts we read is on this list. Your two projects show it in one place. Agents, which most of them also ask for, are not on it.

## What this level does not make you ready for

- **Agents.** Most of the adverts we read ask for them. They are the subject of course [8, AI Agents and Security](../../08-ai-agents-security/README.md), and you are ready for it now.
- **One particular cloud or framework.** You know the ideas behind the tools, and you still need some weeks with the ones of your team. Course [9](../../09-cloud-kubernetes/README.md) helps.
- **Senior roles.** These ask you to say whether a thing should be built, to set the test that others use, and to defend both. That is [Advanced](../advanced/README.md), and it also takes years of real work.
- **Training a model.** It comes at the next level.
