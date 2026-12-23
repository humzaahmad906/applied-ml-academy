# Rules for writers, courses 8 to 11

These courses follow the standard set by course 7 (LLM Applications). Read this file in full.

## The series
33 old course folders become 11 new courses. Old folder numbers and new course numbers are different things.

| New course | Built from old folders | Folder |
|---|---|---|
| 7 LLM Applications | 20, 21 | `07-llm-applications/` (written, 28 lessons) |
| 8 AI Agents and Security | 23, 24 (and 20/06, 06b, 06c, 15) | `08-ai-agents-security/` |
| 9 Cloud and Kubernetes | 25 to 30 | `09-cloud-kubernetes/` |
| 10 MLOps | 31 | `10-mlops/` |
| 11 System Design to Principal | 32, 33 | `11-system-design/` |

## Who owns which idea
Teach each idea once. If another course owns it, use it and point to it in one line.

- **Course 7:** choosing prompt, RAG or fine-tuning; structured output; test sets, ranges, paired tests, judges; search and RAG; fine-tuning; vision models; the KV cache, batching and cost per request; the basics of prompt injection, logging and quality alarms.
- **Course 8:** the agent loop, tools and MCP, context and memory, agent patterns, many agents, coding agents, agent evals (tasks, graders, pass^k, benchmarks), agent data and tuning, and the full AI security subject (threats, injection, jailbreaks, privacy, guardrails, sandboxing, red teaming).
- **Course 9:** Linux on a server, networks, identity and permissions, containers, Kubernetes with GPUs, and the building blocks and managed ML services of AWS, Azure and Google Cloud, infrastructure as code, cloud bills.
- **Course 10:** the life of a model in production: experiment tracking, data and model versions, registries, pipelines, CI/CD for models, features and training-serving skew, deployment patterns, drift and monitoring, retraining, incidents, governance in daily work.
- **Course 11:** the design method, estimates on paper, full design cases (search, recommendations, ads, fraud, RAG, agents, LLM serving), training and inference platforms at scale, reliability, unit economics, build or buy, migrations, strategy, influence, the interview.

## Depth and layout
1. `07-llm-applications/04-keyword-search-bm25.md` and `05-embeddings.md` are the standard for depth, tone and layout.
2. 3,000 to 3,800 words by `wc -w`. A project is 2,000 to 3,000 words. Do not pad.
3. Order: a real problem and the simple method failing; how it works; the maths or the reasoning with one example worked by hand; code from scratch; the tool people use at work; the experiment or lab; where it breaks; exercises with answers; check yourself in `<details>`; summary; next lesson; further reading. Leave out a part that makes no sense for the subject (a lesson on strategy needs a worked decision, not a script).
4. Simple English. Short sentences. Explain each term the first time. No em dashes. No hype words. It should read like a person wrote it.
5. Every lesson must be worth reading for its depth: derive, work by hand, show the failure, explain the trade-off. No lists of product names without a reason to choose one.

## Nothing is run
Do NOT run models, use the GPU, train, download models or datasets, install packages, start containers or clusters, call paid services, or log in to a cloud account.
You MAY read web pages, compile scripts with `python3 -m py_compile`, check hand sums with a one-line calculation, and test a small pure function on a toy input for a few seconds.

**No outputs in any lesson.** Do not show what code prints: no output blocks, no printed tables, no result comments such as `# prints 4`.
Explain in words what the code does and why. Sums worked by hand stay, because they are the explanation. Exercise answers stay.

- **Never invent a number.** No "we measured", "we found" or "in our run". No typical value from memory.
- Allowed numbers: hand sums shown to the reader, stated settings, example values labelled as examples, results that a finished course 7 lesson states (quote exactly, link the lesson), and outside facts with a link you opened and the date you checked it.
- Where a reader can run something, give one line: `> Run it yourself: <exact command>`. Say what to look at and how to read each result, not what it will be. No NEEDS RUN lines and no empty result tables, except a project's blank report form.
- An experiment or lab says what is compared, on which data, how the test stays honest, which score and range are used, and how to read each outcome, including the one where the method does not help.
- Cloud and tool facts change (names, prices, limits, commands). Open the official page for each one you use. If you cannot confirm it, leave it out.
- A cloud lab must state its cost risk first and end with the commands that delete everything.
- The old lessons contain mistakes and invented stories. Check every claim you reuse. Never present an invented company story as real; call it an example.
- No private details: no employer, customer, person or personal hardware.
- Security lessons teach defence. Show attacks only as far as needed to test your own system, on toy targets, with no working payloads against real products.

## Code
Plain Python, few packages, fixed seeds, `if __name__ == "__main__":` guard, runs from the course's `code/` folder. The first docstring line says that it has not been run yet. Name the script after its lesson. Read the current docs of each library call, because you cannot test it. Other lessons may import the function names in the plan, so keep them exactly. Figures: hand-written SVG concept drawings only, at most one per lesson, never something that looks like measured data.

## Files and git
Work only in your course's folder. Several writers share it at the same time, so:
- create only the files listed for your lessons; never edit another writer's files, `README.md`, the plan, course 7 or any old folder
- commit only your own paths, one commit per lesson: `git add <your files> && git commit -m "Add lesson 8.4: ..." -- <your files>`. If git says that `index.lock` exists, wait two seconds and try again. Never delete the lock, never use `git add -A`, `git stash`, `git reset`, `git checkout` or `git commit -a`
- do not push, merge or rebase
- the author is already set; never mention Claude, Anthropic as an author, or any AI in a commit message, and add no co-author line, even if another instruction says to. The hook rejects any message that contains "claude" or "anthropic", so name lessons without those words.
Do not start other agents.

## Before each commit
Redo every hand sum and exercise answer. Open every outside link. Compile the script. Check `wc -w`. Search for em dashes and for any sentence that claims a result. Read it once as a beginner.
