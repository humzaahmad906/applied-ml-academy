# Course 7: LLM Applications (lesson plan)

**Goal:** a student who can write Python finishes with three working systems: a document assistant, a fine-tuned model, and a document reader that works from images. Each one has a score that proves it works.

**Replaces:** course 20 (`20-vlm-guide`) and course 21 (`21-fine-tuning-llms`), plus the repeated RAG, prompting and VLM lessons in 15, 19, 24 and 32.

**Size:** 28 lessons. One lesson is one video.

## Rules for every lesson

1. Start with a real problem, and show the simple method failing.
2. Explain why the method works, including the maths, with one example worked by hand.
3. Build it from scratch, then show the tool people use at work.
4. Measure it on real data, with enough examples for the number to mean something.
5. Show where it breaks, using a real failure.
6. Finish with exercises and answers.
7. Run all code before publishing. Every number comes from a run.
8. Teach each idea once. Other lessons link to it.

## Lessons

"Source" is the old material to start from. **Merge** means good material exists in several places. **Deepen** means it exists but is thin. **New** means little or nothing exists.

### Part A: Before you build

| # | Lesson | What it covers in depth | Source | Work |
|---|---|---|---|---|
| 7.1 | Prompt, RAG or fine-tune? | Missing knowledge vs wrong behaviour, cost of each, three worked decisions | 21/01, 19/08 | Merge |
| 7.2 | Reliable output from an LLM | JSON schemas, how constrained decoding works, retries, sampling settings | 19/08, 19/12 | Deepen |
| 7.3 | Build the test first | **Written.** Test sets, sample size, paired tests, picking the best of many, judging the judge | 21/06, 19/10, 24/14 | Done |

### Part B: RAG

| # | Lesson | What it covers in depth | Source | Work |
|---|---|---|---|---|
| 7.4 | Keyword search: BM25 | **Written. This is the sample.** | 19/09, 20/05 | Done |
| 7.5 | Embeddings | **Written.** LSA, contrastive loss derived, trained in NumPy, leakage | 20/05, 19/02, 19/06 | Done |
| 7.6 | Vector search at scale | **Written.** IVF, PQ and HNSW from scratch, random vectors, the filter bug | 20/05, 32/06 | Done |
| 7.7 | Parsing and chunking | PDFs, tables and headings, chunk size tested rather than guessed | 20/05, 24/03 | Deepen |
| 7.8 | Hybrid search and reranking | Rank fusion, cross-encoders, how many to fetch, cost in time | 20/05, 19/09, 19/21 | Merge |
| 7.9 | Hard questions | Query rewriting, multi-step questions, graph methods and when they are not worth it | 20/05, 32/06 | Merge |
| 7.10 | Answers you can check | Citations, saying "I don't know", conflicting sources, position in the context | 19/09, 32/06 | Deepen |
| 7.11 | Testing a RAG system | Search and answer scored apart, faithfulness, a test that blocks bad changes | 19/21, 32/06 | Merge |
| 7.12 | **Project 1: document assistant** | Everything above on your own documents | 20/14, 19/21 | Merge |

### Part C: Fine-tuning

| # | Lesson | What it covers in depth | Source | Work |
|---|---|---|---|---|
| 7.13 | Training data | Chat templates, loss masking shown token by token, synthetic data, leaks | 21/02 | Deepen |
| 7.14 | LoRA from scratch | Low rank explained, write the layer yourself, rank and alpha tests | 21/03, 20/11 | Deepen |
| 7.15 | QLoRA and memory | NF4 worked by hand, full memory sums, what fits on your GPU | 21/03 | Deepen |
| 7.16 | The training run | Reading loss curves, five broken runs and their fixes | 21/04, 19/20 | Merge |
| 7.17 | Preference tuning: DPO | The loss derived step by step, beta, length bias | 21/05, 19/07, 19/20 | Deepen |
| 7.18 | Learning from checkable rewards: GRPO | Reward design, reward hacking, a small run | 18/06, 21/05 | Deepen |
| 7.19 | Did it get better? | Compare with the base model, lost skills, merging and quantizing safely | 21/06, 21/07 | Merge |
| 7.20 | **Project 2: a small model that beats a big prompt** | Structured extraction, tested on quality and cost | 21/07 | Deepen |

### Part D: Models that see

| # | Lesson | What it covers in depth | Source | Work |
|---|---|---|---|---|
| 7.21 | CLIP | The loss from scratch, zero-shot classification, what it cannot see | 15/15, 20/13 | Merge |
| 7.22 | Inside a VLM | Image patches, projector, resolution and token cost, training stages | 20/04, 19/14 | Merge |
| 7.23 | Reading documents | OCR vs VLM, layout, tables, invented text, field-level scoring | 19/14 | New |
| 7.24 | Fine-tuning a VLM | Data format, what to freeze, LoRA on vision layers | none | New |
| 7.25 | **Project 3: document reader** | Image in, checked JSON out | `projects/` | Deepen |

### Part E: Ship it

| # | Lesson | What it covers in depth | Source | Work |
|---|---|---|---|---|
| 7.26 | Serving and cost | Batching, KV cache sums, cost per request, API vs own GPU | 32/05, 20/03 | Merge |
| 7.27 | Keeping it healthy | Logging, caching, prompt injection basics, catching quality drops | 20/06b, 32/09 | Merge |
| 7.28 | **Final project** | One product with search, a tuned model, tests and a cost report | 20/16 | Deepen |

## Where the rest of courses 20 and 21 goes

| Old lesson | New home |
|---|---|
| 20/01, 02, 02b, 02c, 03, 10, 12 (transformers, LLMs, inference) | Course 6 |
| 20/06, 06b, 06c, 15 (agents and agent safety) | Course 8 |
| 20/07, 08, 08b (papers, glossary, timeline) | Course 6, as an appendix |
| 20/08 and 08b EXPLAINED versions | Merged with the timeline into one |
| 20/09, 09b (interview questions) | Interview prep folder |
| 20/00 (roadmap) | Dropped, replaced by the course README |

## Mistakes found in the old RAG lab (20/14)

These must not be carried over:

1. **The test cannot fail.** The lab has 6 chunks and checks whether the right one is in the top 5. Picking at random passes 83% of the time.
2. **The search returns results that do not exist.** It asks for 10 results from 6 chunks. FAISS fills the other 4 with `-1`, and Python reads `chunks[-1]` as the last chunk, so that chunk is added four extra times.
3. **It says exact search is O(1) per question.** It compares the question with every vector, so it is O(N x d).

## Fixes needed across the repo

- The Colab links point to `content/...`. The notebooks are now in `20-vlm-guide/notebooks/` and `19-nlp-with-transformers/notebooks/`.
- `22/09`, `22/07` and `22/13` contain private notes ("your VisionSDK", "your M2 Max", "your day job").

## Video outline for 7.4 (use the same shape for the others)

1. **Hook:** search for "aeroelastic models" by counting words, and get a paper about a shock tunnel. Why?
2. **Three problems:** common words, repeats, long documents.
3. **Three fixes:** one at a time, drawing the curve.
4. **By hand:** the "wing flutter" example on screen.
5. **Code:** type the class live, and run question 1.
6. **Score:** the results table, then switch parts off.
7. **Break it:** "acoustic" does not find "sound".
8. **Next:** embeddings, on the same 225 questions.
