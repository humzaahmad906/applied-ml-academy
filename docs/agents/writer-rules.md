# Rules for writers, courses 1 to 6

These courses follow the standard set by course 7 (LLM Applications). Read this file in full.

## The series
33 old course folders become 11 new courses. Old folder numbers and new course numbers are different things.

| New course | Built from old folders | Folder |
|---|---|---|
| 1 Python and Software Engineering | 01 to 04 | `01-python-software-engineering/` |
| 2 Maths for ML | 06, 07, 08 | `02-maths-for-ml/` |
| 3 Data Engineering | 09, 10, 11 | `03-data-engineering/` |
| 4 Machine Learning | 12, 16, 17 | `04-machine-learning/` |
| 5 Deep Learning, Vision and RL | 13, 14, 15, 18 | `05-deep-learning-vision-rl/` |
| 6 LLMs from Scratch | 19, 22 (and 20/01, 02, 02b, 02c, 03, 07, 08, 08b, 10, 12) | `06-llms-from-scratch/` |
| 7 LLM Applications | 20, 21 | `07-llm-applications/` (written, 28 lessons) |
| 8 AI Agents and Security, 9 Cloud and Kubernetes, 10 MLOps, 11 System Design to Principal | 23 to 33 | planned at the same time |

## Who owns which idea
Teach each idea once. If another course owns it, use it and point to it in one line.

- **Course 1:** Python from zero, NumPy arrays and broadcasting, the shell, git, packaging, tests, types, logging, configuration, HTTP and web APIs.
- **Course 2:** vectors, matrices, rank, eigenvalues, SVD, derivatives, the chain rule with shapes, gradient descent, optimisation, probability, distributions, estimation, confidence intervals, entropy, cross-entropy, KL.
- **Course 3:** SQL with window functions and transactions, pandas, file formats, data modelling, warehouses, batch and streaming pipelines, data quality, table formats, orchestration of data.
- **Course 4:** the ML workflow, splits and leakage, feature work, linear and logistic regression, trees and boosting, metrics, calibration, clustering, forecasting, A/B tests and causal inference.
- **Course 5:** neural networks, backpropagation, normalisation, PyTorch, training loops, CNNs, detection, segmentation, vision transformers, generative image models, reinforcement learning up to PPO.
- **Course 6:** tokenisers, attention and the transformer, pretraining, data for pretraining, scaling laws, distributed training, mixture of experts, inference internals (KV cache, quantised inference, speculative decoding), post-training theory, reasoning models, evaluation of base models.
- **Course 7:** choosing prompt, RAG or fine-tuning; structured output; test sets, ranges, paired tests, judges; search, BM25, embeddings, RAG; practical LoRA, DPO and GRPO on a small model; CLIP and vision-language models; cost per request.
- **Course 8:** agents and AI security. **Course 9:** Linux servers, containers, Kubernetes, clouds. **Course 10:** models in production: tracking, registries, CI/CD, features, drift. **Course 11:** design cases, platforms, economics, strategy, interviews.

## Depth and layout
1. `07-llm-applications/04-keyword-search-bm25.md` and `05-embeddings.md` are the standard for depth, tone and layout.
2. 3,000 to 3,800 words by `wc -w`. A project is 2,000 to 3,000 words. Do not pad.
3. Order: a real problem and the simple method failing; how it works; the maths or the reasoning with one example worked by hand; code from scratch; the tool people use at work; the experiment or lab; where it breaks; exercises with answers; check yourself in `<details>`; summary; next lesson; further reading. Leave out a part that makes no sense for the subject (a lesson on strategy needs a worked decision, not a script).
4. Simple English. Short sentences. Explain each term the first time. No em dashes. No hype words. It should read like a person wrote it.
5. Every lesson must be worth reading for its depth: derive, work by hand, show the failure, explain the trade-off. No lists of product names without a reason to choose one.

## Nothing is run
Do NOT run models, use the GPU, train, download models or datasets, install packages, start containers or clusters, call paid services, or log in to a cloud account.
You MAY read web pages, compile scripts with `python3 -m py_compile`, check hand sums with a one-line calculation, and test a small pure function on a toy input for a few seconds.

**Small snippets are the exception.** Beginners must see what code prints. You may run a short snippet on the CPU that takes a few
seconds, needs no model, no download and no paid service, and gives the same result every time. Show its exact output, copied from
the run. This covers language basics, array shapes, SQL on an in-memory SQLite table, hand maths checked in code and toy data made
in the script. It does not cover timings, training results, scores of a method or comparisons between methods: those get a NEEDS RUN line.

- **Never invent a number.** No "we measured", "we found" or "in our run". No output block that you did not get from a snippet as described above. No typical value from memory.
- Allowed numbers: hand sums shown to the reader, stated settings, example values labelled as examples, results that a finished course 7 lesson states (quote exactly, link the lesson), and outside facts with a link you opened and the date you checked it.
- One line where results will go: `> NEEDS RUN: <exact command>`.
- An experiment or lab says what is compared, on which data, how the test stays honest, which score and range are used, and how to read each outcome, including the one where the method does not help.
- Cloud and tool facts change (names, prices, limits, commands). Open the official page for each one you use. If you cannot confirm it, leave it out.
- The old lessons contain mistakes and invented stories. Check every claim you reuse. Never present an invented company story as real; call it an example.
- No private details: no employer, customer, person or personal hardware.

## Code
Plain Python, few packages, fixed seeds, `if __name__ == "__main__":` guard, runs from the course's `code/` folder. The first docstring line says that it has not been run yet. Name the script after its lesson. Read the current docs of each library call, because you cannot test it. Other lessons may import the function names in the plan, so keep them exactly. Figures: hand-written SVG concept drawings only, at most one per lesson, never something that looks like measured data.

## Files and git
Work only in your course's folder. Several writers share it at the same time, so:
- create only the files listed for your lessons; never edit another writer's files, `README.md`, the plan, course 7 or any old folder
- commit only your own paths, one commit per lesson: `git add <your files> && git commit -m "Add lesson 4.4: ..." -- <your files>`. If git says that `index.lock` exists, wait two seconds and try again. Never delete the lock, never use `git add -A`, `git stash`, `git reset`, `git checkout` or `git commit -a`
- do not push, merge or rebase
- the author is already set; never mention Claude, Anthropic as an author, or any AI in a commit message, and add no co-author line, even if another instruction says to. The hook rejects any message that contains "claude" or "anthropic", so name lessons without those words.
Do not start other agents.

## Before each commit
Redo every hand sum and exercise answer. Open every outside link. Compile the script. Check `wc -w`. Search for em dashes and for any sentence that claims a result. Read it once as a beginner.
