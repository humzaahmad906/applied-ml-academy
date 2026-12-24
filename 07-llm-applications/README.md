<p align="center">
  <img width="100%" src="images/banner.svg" alt="LLM Applications cover">
</p>

<h1 align="center">7. LLM Applications</h1>

<p align="center">Three levels, from your first call to a language model to a product that you can defend.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 45 lessons in 3 levels, 5 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python and one call to a web API. It needs no machine learning. The page of each level says what it needs |
| Tools used | Transformers, PyTorch, sentence-transformers, FAISS, FastAPI, PEFT, TRL |
| Code | [code/](code/) |

A language model can write an answer to almost anything. The job is to build a product around it that gives the *right* answer, shows where the answer came from, says "I don't know" when it should, and costs less than it brings in.

**How the job grows.** At first you build parts inside a design that others made: a call, a prompt, a search over some documents, a page, a test. Then you own a product that people use: you make its search better, choose the model, pay the bill, and find out why Monday's answers are worse than Friday's. At senior level you decide *whether* it should be built, what "good" means, and when a model of your own is worth training. Above that, other teams work with the standards that you set.

**You can start the whole series here.** If you program and have called a web API, begin with Beginner. Courses 4, 5 and 6 explain how the models work inside. You need parts of them later, and each page says which.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write Python and call a web API | build a small assistant on documents, and put a range on its score | improve, price, watch and repair such a product |
| You learn to | build a small assistant and test it | run a product that people depend on, also with pictures and sound | decide, set standards, and tune models of your own |
| Lessons | 7.1 to 7.11 | 7.12 to 7.26 | 7.27 to 7.42 |
| Time | about 22 hours and a project of 1 to 2 days | about 32 hours and 2 projects of a day each | about 38 hours, a project of a day and one of 3 to 4 days. A shorter route takes about 12 hours and the projects |
| At the end | an assistant for a small shop, held against a pass mark | an assistant on a library, and a reader for receipts | one product, one incident, one defence |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Beginner alone is not. We read 63 different adverts for people who build products with language models on 24 December 2026. None of them was for a junior. 43 gave a number of years, and the middle value was 5. Often these are years of building software, so a person who already has such a job is closer than a person who starts new. Most of the adverts also ask for agents, which are the subject of course [8](../08-ai-agents-security/README.md). Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result. Without a GPU, choose the small setting that the lesson names.
5. Build the project at the end of the level before you go on. Put it in a repository of your own.

No project needs a GPU or a paid account. Each one says what to do without them.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `07-llm-applications/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/chat_call_lab.py check
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. The labs of Beginner need these packages:

```bash
uv pip install numpy torch transformers matplotlib nltk sentence-transformers pypdf pdfplumber "fastapi[standard]>=0.135"
```

This is a large download, because of PyTorch. You can read lesson 7.1 and do all of lesson 7.2 while it runs. Some labs also load a small open model the first time, and the lesson says which one. Later lessons name what else they need. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 7.1 [Prompt, RAG or Fine-Tune?](beginner/01-prompt-rag-or-fine-tune.md)
- 7.2 [Calling a Model: Messages, Memory and the Bill](beginner/02-calling-a-model.md)
- 7.3 [Reliable Output from an LLM](beginner/03-reliable-output.md)
- 7.4 [Prompting as a Skill](beginner/04-prompting.md)
- 7.5 [Build the Test First](beginner/05-build-the-test-first.md)
- 7.6 [Keyword Search: BM25 from Scratch](beginner/06-keyword-search-bm25.md)
- 7.7 [Embeddings: Search by Meaning](beginner/07-embeddings.md)
- 7.8 [Parsing and Chunking](beginner/08-parsing-and-chunking.md)
- 7.9 [Answers You Can Check](beginner/09-answers-you-can-check.md)
- 7.10 [A Page for Your Assistant](beginner/10-a-page-for-your-assistant.md)
- 7.11 **[Project 1: A Small Assistant You Tested](beginner/11-project-first-assistant.md)**

### [Intermediate](intermediate/README.md)

- 7.12 [Vector Search at Scale](intermediate/12-vector-search.md)
- 7.13 [Hybrid Search and Reranking](intermediate/13-hybrid-and-reranking.md)
- 7.14 [Hard Questions](intermediate/14-hard-questions.md)
- 7.15 [Testing a RAG System](intermediate/15-testing-rag.md)
- 7.16 [RAG Tools at Work](intermediate/16-rag-tools.md)
- 7.17 **[Project 2: Document Assistant](intermediate/17-project-document-assistant.md)**
- 7.18 [Serving and Cost](intermediate/18-serving-and-cost.md)
- 7.19 [Choosing a Model](intermediate/19-choosing-a-model.md)
- 7.20 [Keeping It Healthy](intermediate/20-keeping-it-healthy.md)
- 7.21 [Find the Cause](intermediate/21-find-the-cause.md)
- 7.22 [CLIP: Pictures and Words in One Space](intermediate/22-clip.md)
- 7.23 [Inside a VLM: From Pixels to Tokens](intermediate/23-inside-a-vlm.md)
- 7.24 [Speech: Sound to Text and Back](intermediate/24-speech.md)
- 7.25 [Reading Documents: OCR, a VLM, or Both?](intermediate/25-reading-documents.md)
- 7-NEW-3 [Searching Pages as Pictures](intermediate/NEW-3-searching-pages-as-pictures.md)
- 7.26 **[Project 3: Document Reader](intermediate/26-project-document-reader.md)**

### [Advanced](advanced/README.md)

- 7.27 [From a Vague Request to a Decision](advanced/27-from-request-to-decision.md)
- 7.28 [An Evaluation Other Teams Can Trust](advanced/28-an-evaluation-others-trust.md)
- 7.29 [Training Data: Templates, Masks and Leaks](advanced/29-training-data.md)
- 7.30 [LoRA from Scratch](advanced/30-lora.md)
- 7.31 [QLoRA and Memory: What Fits on Your GPU](advanced/31-qlora-and-memory.md)
- 7.32 [The Training Run: Reading a Loss Curve](advanced/32-the-training-run.md)
- 7.33 [Preference Tuning: DPO](advanced/33-dpo.md)
- 7.34 [Beyond DPO: IPO, KTO and ORPO](advanced/34-beyond-dpo.md)
- 7.35 [Checkable Rewards: GRPO](advanced/35-grpo.md)
- 7.36 [Did It Get Better?](advanced/36-did-it-get-better.md)
- 7.37 [Run Your Tuned Model Yourself](advanced/37-run-it-yourself.md)
- 7.38 [Export and Small Devices](advanced/38-export-and-small-devices.md)
- 7.39 **[Project 4: A Small Model Against a Big Prompt](advanced/39-project-small-model.md)**
- 7.40 [Other Ways to Build a Vision Model](advanced/40-other-vlm-designs.md)
- 7-NEW-1 [Comparing Vision-Language Models: Open Any Config and Place It](advanced/NEW-1-comparing-vlms.md)
- 7-NEW-2 [Models That See, Draw and Speak](advanced/NEW-2-models-that-draw-and-speak.md)
- 7.41 [Fine-Tuning a VLM: Which Part Should Learn?](advanced/41-fine-tuning-a-vlm.md)
- 7.42 **[Final Project: Ship One Product](advanced/42-final-project.md)**
