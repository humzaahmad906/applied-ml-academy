# Course 7 build plan for several agents

You are one of several Claude Code agents finishing the course **LLM Applications**. Read this whole file before you do anything. Then do only the lessons that belong to your letter.

Four lessons are finished: 7.3, 7.4, 7.5 and 7.6. Twenty-four are left.

## 1. Who does what

| Wave | Agent | Lessons | Needs first |
|---|---|---|---|
| 1 | A. Search | 7.7, 7.8, 7.9 | nothing |
| 1 | B. Answers | 7.10, 7.11 | nothing |
| 1 | C. Tuning basics | 7.13, 7.14, 7.15, 7.16 | nothing |
| 1 | D. Tuning further | 7.17, 7.18, 7.19 | nothing |
| 1 | E. Vision | 7.21, 7.22, 7.23, 7.24 | nothing |
| 1 | F. Start and ship | 7.1, 7.2, 7.26, 7.27 | nothing |
| check | R. Reviewer | all wave 1 lessons | wave 1 merged |
| 2 | G. Project 1 | 7.12 | A and B |
| 2 | H. Project 2 | 7.20 | C and D |
| 2 | I. Project 3 | 7.25 | E |
| 3 | J. Final project | 7.28 | G, H and I |
| check | R. Reviewer, then Z. Integrator | whole course | everything |

## 2. Rules for every agent

### Files

1. Read `07-llm-applications/04-keyword-search-bm25.md` and `05-embeddings.md` in full first. They are the standard for depth, tone and layout. Match them.
2. Create only the files listed for your lessons in section 5. Never edit another agent's files, the four finished lessons, their code, `README.md`, or any old course folder.
3. If you need a change in a shared file, write it in your report. Do not make it.
4. Lesson files go in `07-llm-applications/`, code in `code/`, figures in `images/`. Start each figure's name with the lesson number, for example `images/08-fusion.svg`.

### Numbers

5. **Never invent a number.** Every result in a lesson comes from a script you ran, committed in `code/`. Save the raw output as `code/results/<script name>.txt` and commit it.
6. If you cannot run something, put `> NEEDS RUN: <exact command>` where the number should go, and list it in your report. Never fill it with a guess, a typical value or a number from memory.
7. If a result is bad or surprising, publish it and explain it. A method that did not help is a good lesson. Do not change settings until the story looks nice.
8. If you tried several settings, say how many, and pick the winner on different data from the data you report.
9. Give a range for every comparison. Use `bootstrap_diff` for scores and `mcnemar` for pass or fail. If the range includes zero, say you cannot tell.
10. Before you split data, ask what makes two examples nearly the same, and keep those together. Lesson 7.5 shows why.
11. Facts from outside, such as prices, limits and library behaviour, need a link to the official page and the date you checked it. Library APIs change. Read the current docs, do not trust memory.

### Writing

12. Between 3,000 and 3,800 words. Projects can be shorter.
13. Simple English. Short sentences. Explain every term the first time. No em dashes. No hype words. It should read like a person wrote it.
14. Use this order: the problem and a simple method failing, how it works, the maths with one example worked by hand, code from scratch, the real tool, measured results, where it breaks, exercises with answers, check yourself (with `<details>`), summary, next lesson, further reading.
15. Derive formulas step by step and say what each symbol means.
16. Teach each idea once. If another lesson owns it, link to that lesson in one line. Section 3 lists the owners.
17. Look at the old lessons named as sources. Reuse what is good. Check every claim, because the old material has mistakes. `docs/course-07-plan.md` lists three in the old RAG lab.
18. No private details: no employer, customer names or personal hardware notes.

### Code

19. Plain Python with few packages. Fix the random seeds. It must run from the `code/` folder.
20. Make it work on `cuda`, `mps` and `cpu`. Prefer small models. Aim for under 20 minutes for one script on a laptop.
21. Check hand-written maths against something else: a gradient check, or a known library.
22. Run training and other heavy jobs through the lock, so agents do not fight for memory:
    `bash docs/agents/heavy.sh python your_lab.py`
    Run long jobs in the background and write lessons while you wait.
23. Some tools need an NVIDIA GPU, or may not support a Mac. Check the current docs of `bitsandbytes` and `vllm` before you plan around them. If it will not run here, write a Colab notebook in `07-llm-applications/notebooks/`, test the logic with a tiny model, and use the NEEDS RUN rule.

### Git

24. Stay on your own branch. One commit per finished lesson. Do not push, merge, or touch `main`.
25. The author is Humza Ahmad. Never mention Claude or any AI in a commit message, and add no co-author line.

### Your report

When you finish, reply with: lessons done, three most useful findings, every NEEDS RUN with its command, changes you want in shared files, and anything you are not sure about.

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| Test sets, ranges, paired tests, kappa, judge habits | 7.3 |
| BM25, recall, MRR, nDCG, stemming | 7.4 |
| Embeddings, contrastive loss, hard negatives, leakage | 7.5 |
| IVF, PQ, HNSW, filters | 7.6 |
| Rank fusion, rerankers | 7.8 |
| Citations, refusing to answer, position in context | 7.10 |
| Faithfulness, blocking bad changes | 7.11 |
| Chat templates, loss masking | 7.13 |
| Low rank, rank and alpha | 7.14 |
| Number formats, NF4, training memory | 7.15 |
| Loss curves, broken runs | 7.16 |
| Image patches, projector, image token cost | 7.22 |
| KV cache, batching, cost per request | 7.26 |
| Prompt injection basics | 7.27, with the full version in course 8 |

## 4. Shared code you can import

| From | Use |
|---|---|
| `bm25_lab` | `load(path)`, `tokenize`, `BM25(docs).search(q, k)`, `recall_at_k`, `mrr_at_k`, `ndcg_at_k`, `bootstrap_diff(old, new)` |
| `embeddings_lab` | `Vectorizer`, `unit`, `score_rows`, `show`, `compare` |
| `testing_lab` | `wilson(good, n)`, `kappa(a, b)`, `mcnemar(only_a, only_b)` |

`load` returns the documents, the 225 questions, and the relevant papers for each question. Known scores on that set (nDCG@10): BM25 0.349, BM25 with stemming 0.374, LSA 0.403, LSA tuned on questions with an honest split 0.442.

Later agents import these from you, so keep the names exactly:

| Your file | Must offer |
|---|---|
| `chunking_lab.py` (A) | `chunk(text, size, overlap) -> list[str]` |
| `hybrid_lab.py` (A) | `rrf(rankings, k=60) -> list`, `rerank(question, passages) -> list` of indexes, best first |
| `answers_lab.py` (B) | `build_prompt(question, passages) -> str`, `check_citations(answer, passages) -> dict` |
| `rag_eval_lab.py` (B) | `faithfulness(answer, passages) -> float`, `gate(old, new) -> bool` |
| `sft_data_lab.py` (C) | `encode(messages, tokenizer) -> dict` with `input_ids` and `labels` |
| `compare_models_lab.py` (D) | `compare_models(old_outputs, new_outputs, check) -> dict` |
| `documents_lab.py` (E) | `field_scores(predicted, expected) -> dict` |

Importing a file must not start its experiment. Put that under `if __name__ == "__main__":`.

## 5. The lessons

Model and dataset names below are suggestions. Check that each one exists, that its licence allows this use, and that it is still a sensible choice.

### Agent A. Search

**7.7 Parsing and chunking** · `07-parsing-and-chunking.md`, `code/chunking_lab.py` · sources 20/05, 24/03
- Open with a table cut in half, so the number loses its column name.
- Cover: what a PDF really stores (positions, not paragraphs), reading order, tables, headings; fixed, sentence and structure-based chunks; overlap; small chunks for search with the bigger parent for the model.
- Experiment: a set of long documents with known answer positions. Test at least 4 chunk sizes with 2 overlaps and 2 methods. Score whether the retrieved text contains the answer **at the same total number of tokens**, otherwise big chunks win unfairly.
- Break it: a question whose answer needs two chunks.
- Done when: the size advice comes from your table, not from habit.

**7.8 Hybrid search and reranking** · `08-hybrid-and-reranking.md`, `code/hybrid_lab.py` · sources 20/05, 19/09, 19/21
- Open with the fact from 7.5: BM25 and LSA each rescue 11 questions the other loses.
- Cover: why raw scores cannot be added, reciprocal rank fusion worked by hand, weighted fusion, cross-encoders and why they are accurate and slow, how many to fetch.
- Experiment on Cranfield: BM25, LSA, a pretrained embedding model, fusion of pairs, then a cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 20, 50 and 100. Report nDCG@10 **and** milliseconds.
- Also run `pretrained_compare.py` and give its two scores in your report, because lesson 7.5 is waiting for them.
- Break it: a relevant paper that never entered the shortlist.

**7.9 Hard questions** · `09-hard-questions.md`, `code/hard_questions_lab.py` · sources 20/05, 32/06
- Open with a question that needs two documents.
- Cover: rewriting, several versions of a question, HyDE (search with a made-up answer), splitting into steps, graph methods and what they cost to build.
- Experiment: a multi-step set such as HotpotQA (a sample of at least 200). Compare one search with split-and-search. Count model calls and time as well as quality.
- Be honest about graphs: say when plain search is enough, with numbers.

### Agent B. Answers

**7.10 Answers you can check** · `10-answers-you-can-check.md`, `code/answers_lab.py` · sources 19/09, 32/06
- Open with a confident answer that no document supports.
- Cover: prompt layout, citations that code can verify, saying "I don't know" and its two kinds of error, conflicting sources and dates, where in the context the answer sits.
- Experiment 1: questions with and without answers, such as SQuAD 2.0. Measure wrong answers against needless refusals, and draw the trade.
- Experiment 2: move the right passage through positions 1 to 10 and measure accuracy for each.
- Break it: a citation that exists but does not support the sentence.

**7.11 Testing a RAG system** · `11-testing-rag.md`, `code/rag_eval_lab.py` · sources 19/21, 32/06
- Open with one overall score that hides whether search or the model failed.
- Cover: the four cases (search right or wrong, answer right or wrong), splitting an answer into claims, faithfulness, a gate that blocks bad changes.
- Experiment: break a working system in three known ways (worse search, cut context, looser prompt). Show which measure catches which.
- Check the judge against labels you made by hand. Use kappa from 7.3. State how many you labelled and that one person labelled them.

### Agent C. Tuning basics

**7.13 Training data** · `13-training-data.md`, `code/sft_data_lab.py` · sources 21/02
- Open with a model trained with the wrong chat template that never stops talking.
- Cover: chat templates printed token by token, end tokens, masking the prompt in the loss, multi-turn, duplicates, near copies across train and test, synthetic data.
- Experiment: train a very small model such as `Qwen/Qwen2.5-0.5B-Instruct` with and without masking, and with the right and wrong template. Same data, same steps.
- Done when: a printed table shows each token, its label, and whether it counts.

**7.14 LoRA from scratch** · `14-lora.md`, `code/lora_lab.py` · sources 21/03, 20/11
- Open with the memory a full fine-tune needs.
- Cover: rank with a small matrix worked by hand, why the update can be low rank, why B starts at zero and A does not, alpha.
- Build the layer yourself in PyTorch. Check it against the `peft` library.
- Experiment: rank 1, 4, 16 and 64 with parameters, time and held-out score. Then measure the real rank of a full fine-tune's update with SVD and see whether the low-rank idea holds.

**7.15 QLoRA and memory** · `15-qlora-and-memory.md`, `code/quantization_lab.py` · sources 21/03
- Cover: float32, bf16, int8 and 4-bit; how NF4 picks its 16 values; blocks; a full memory sum including activations.
- Build 4-bit block quantization in plain code, for even steps and for NF4. Measure the error on real model weights.
- Compare your memory sum with measured memory. Explain the gap.
- `bitsandbytes` may need Colab. See rule 23.

**7.16 The training run** · `16-the-training-run.md`, `code/broken_runs_lab.py` · sources 21/04, 19/20
- Open with a loss curve that looks perfect and a model that is useless.
- Cover: learning rate, warm-up, batch size and accumulation, when to stop.
- Experiment: one healthy run and five broken ones: rate too high, no masking, test data leaked, too many passes, missing end token. Plot all six. Teach the reader to name the problem from the curve, and say which ones the curve **cannot** show.

### Agent D. Tuning further

**7.17 Preference tuning: DPO** · `17-dpo.md`, `code/dpo_lab.py` · sources 21/05, 19/07, 19/20
- Cover: preference pairs, the DPO loss derived step by step from the Bradley-Terry model, what beta does, one pair worked by hand.
- Write the loss yourself and check it against the TRL library.
- Experiment: a small model on a small preference set. Track the length of answers as well as the preference score, because longer answers often win by habit.
- Break it: beta too low.

**7.18 Checkable rewards: GRPO** · `18-grpo.md`, `code/grpo_lab.py` · sources 18/06, 21/05
- Cover: rewards that code can check, why a group of answers replaces the value model, the advantage worked by hand for 4 answers.
- Experiment: a tiny task with an exact check, such as making a target number from given numbers. Keep it small enough for a laptop or Colab.
- Then write a **bad** reward on purpose, and show the model cheating it. This is the heart of the lesson.

**7.19 Did it get better?** · `19-did-it-get-better.md`, `code/compare_models_lab.py` · sources 21/06, 21/07
- Cover: comparing with the base model **and** with the base model plus a good prompt, skills that got worse, merging an adapter, quantizing after merging.
- Experiment: score a tuned model on its own task and on two unrelated tasks. Then merge, quantize, and score again.
- Done when: the lesson shows one skill that got worse, or says clearly that none did within the range you could measure.

### Agent E. Vision

**7.21 CLIP** · `21-clip.md`, `code/clip_lab.py` · sources 15/15, 20/13
- The loss is the one from 7.5 with images on one side. Link to it, and show only what is new: both directions, and the learned temperature.
- Experiment: zero-shot labels on a small image set, with several ways to word the label. Then show what it cannot do: counting, left and right, reading small text. Use enough images for each to give a range.

**7.22 Inside a VLM** · `22-inside-a-vlm.md`, `code/vlm_parts_lab.py` · sources 20/04, 19/14
- Open with a VLM that reads a large photo and misses the small print.
- Cover: patches, vision encoder, projector, how many tokens one image costs (worked by hand), tiling, the training stages.
- Take a small open VLM such as SmolVLM apart. Print the shape at every step.
- Experiment: the same document image at 4 sizes. Report tokens, time and reading accuracy.

**7.23 Reading documents** · `23-reading-documents.md`, `code/documents_lab.py` · source 19/14, mostly new
- Cover: OCR followed by rules, OCR followed by an LLM, and a VLM alone; layout; tables; text the model invents; scoring each field.
- Experiment: a public receipt or form set such as CORD or FUNSD, at least 100 documents. Compare at least two of the three ways. Score each field, and count invented values apart from missing ones, because they hurt users differently.
- Show checks that catch errors without labels, such as items adding up to the total.

**7.24 Fine-tuning a VLM** · `24-fine-tuning-a-vlm.md`, `code/vlm_tune_lab.py` · new
- Cover: data format, image tokens and masking, what to freeze, LoRA on language layers, vision layers or both.
- Experiment: tune a small VLM on part of the 7.23 data. Compare with the untuned model on the same fields and the same test documents. Keep receipts from one shop on one side of the split.
- Likely to need Colab. See rule 23.

### Agent F. Start and ship

**7.1 Prompt, RAG or fine-tune?** · `01-prompt-rag-or-fine-tune.md`, `code/three_ways_lab.py` · sources 21/01, 19/08
- This is the first lesson of the course, so assume nothing.
- Cover: missing knowledge against wrong behaviour, the cheap test for each, costs over time, three worked decisions including one where the answer is "none of these".
- Experiment: one small task with facts the model cannot know. Compare the plain model, a better prompt, and the facts placed in the prompt.

**7.2 Reliable output** · `02-reliable-output.md`, `code/structured_output_lab.py` · sources 19/08, 19/12
- Open with JSON that breaks one time in fifty.
- Cover: temperature and top-p worked by hand, schemas, retries, and constrained decoding.
- Build constrained decoding yourself for a small grammar: at each step, block every token that would break the format.
- Experiment: valid output and **correct** output, counted apart, for prompt only, retries, and constrained decoding. Valid is not the same as right.

**7.26 Serving and cost** · `26-serving-and-cost.md`, `code/serving_lab.py` · sources 32/05, 20/03
- Cover: reading the prompt against writing the answer, KV cache memory worked by hand, batching, time to first token, API against your own GPU.
- Build a small simulation of static and continuous batching. Label it as a simulation.
- Make a cost calculator with the prices as inputs. Give today's prices with links and dates.

**7.27 Keeping it healthy** · `27-keeping-it-healthy.md`, `code/monitoring_lab.py` · sources 20/06b, 32/09
- Cover: what to log and what never to log, exact and similar-question caching, spotting a quality drop without labels, prompt injection basics.
- Experiment 1: a similar-question cache on real question pairs, such as Quora Question Pairs. Show how often it returns the wrong answer at each threshold.
- Experiment 2: slowly change the mix of questions and see how many days your alarm needs, and how often it rings for nothing.
- For injection: explain the risk and the defences on a harmless example. No attack collection.

### Wave 2 and 3. Projects

Projects build something whole. They explain choices and link back, and do not teach the theory again. Each needs a clear task, a starting point, steps, a test set with a pass mark, a sample report, and ideas to go further. Build the whole thing yourself first.

- **7.12 Document assistant (G)** · `12-project-document-assistant.md`, `code/project_assistant/`. Uses `chunk`, `rrf`, `rerank`, `build_prompt`, `check_citations`, `faithfulness`, `gate`. Must include questions with no answer.
- **7.20 Small model against big prompt (H)** · `20-project-small-model.md`, `code/project_small_model/`. Structured extraction. Compare a tuned small model with a larger model and a long prompt, on quality, time and cost. If the small one loses, say so and explain.
- **7.25 Document reader (I)** · `25-project-document-reader.md`, `code/project_reader/`. Image in, checked JSON out. Include a rule for sending doubtful documents to a person, and measure how many errors get past it.
- **7.28 Final project (J)** · `28-final-project.md`, `code/final_project/`. One product with search, a tuned model or a clear reason for not using one, tests, and a cost report.

## 6. Reviewer (R)

You did not write these lessons. Try to find what is wrong. For each lesson:

1. Run its code from a clean state. Compare **every** number in the lesson with the output.
2. Work through the hand examples and the exercise answers yourself.
3. Check the split for leakage, and check that the winner was not picked on the reported data.
4. Look for claims stronger than their range allows.
5. Open every outside link and confirm it supports the sentence.
6. Look for ideas taught twice (section 3), unexplained terms, em dashes, and private details.

Fix typing errors and wrong numbers directly. List anything bigger with the file, the line, the problem and a suggested fix. A lesson passes only when its code ran and every number matched, or is clearly marked NEEDS RUN.

## 7. Integrator (Z)

1. Write `07-llm-applications/README.md`: what the course is, who it is for, the 28 lessons with links, setup, and the Cranfield download step.
2. Write `homework.md` from the best exercises, one per lesson.
3. Check that each "Next" line matches the real next lesson, and that every link and image works.
4. Add the two scores from `pretrained_compare.py` to section 6 of lesson 7.5.
5. Put one `requirements.txt` in `code/`, and test it in a fresh environment.
6. Mark finished lessons in `docs/course-07-plan.md`.
7. List all remaining NEEDS RUN items in one place for Humza.

Do not delete or move old courses 20 and 21, and do not touch the root `README.md`. That is a separate step.
