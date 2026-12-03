<p align="center"><img src="images/logo.svg" alt="Applied ML Academy" width="420"></p>

# Applied ML Academy: A Free Course on ML Engineering

A structured, self-paced curriculum that takes you from Python and maths to LLMs, MLOps and principal-level ML system design. Everything is plain Markdown in this repo. Read it on GitHub, clone it, and work through it in order.

## Quick links

- [Syllabus](#syllabus)
- [Projects](projects/)
- [FAQ](docs/faq.md)
- [How to take the course](#how-to-take-the-course)

## About the course

There are 32 modules in 7 tracks. Each module is a numbered folder. Inside every module you will find:

- `README.md`: an overview picture of what the module covers, the goals, and a table of lessons
- the lessons, as numbered Markdown files (`01-...md`, `02-...md`)
- `homework.md`: the practice tasks for every lesson, in one place
- `images/overview.svg`: the module map

The focus is practical. Most lessons end with a "Try it" task, and the [projects](projects/) tie several modules together into something you can show.

## Who should join

- Software engineers moving into ML
- Data analysts and data scientists who want to ship models, not just notebooks
- ML engineers who want to go deeper into LLMs, MLOps and system design
- Anyone preparing for ML engineering interviews

## Prerequisites

- You can write basic code in any language. Module 01 teaches the Python you need.
- School-level maths. Modules 06 to 08 cover the rest.
- A laptop. Some labs use free Google Colab GPUs. The cloud modules need a free-tier account on AWS, Azure or GCP.

## How to take the course

1. Start at the module that matches your level. Beginners start at 01. If you already know Python and maths, jump to 12 (ML Foundations).
2. In each module, read the README first, then the lessons in order.
3. Do `homework.md` after each lesson. Keep your answers in your own GitHub repo.
4. After a group of modules, pick a [project](projects/) and build it.
5. Learn in public: post what you built and what you learned.

You do not need to do every module. Pick a track below and go through it in order. Each module README also lists which modules to finish first.

## Syllabus

### Programming & Tools

| Module | Lessons | Time | Level |
|---|---|---|---|
| [01. Python for Data & ML](01-python-foundations/) | 10 | ~12 h | Beginner |
| [02. Command Line & Git](02-cli-git/) | 8 | ~8 h | Beginner |
| [03. Software Engineering Practices](03-software-engineering-practices/) | 13 | ~12 h | Beginner |
| [04. APIs & Web Services](04-apis-web-services/) | 12 | ~12 h | Beginner |
| [05. DSA for ML Interviews](05-dsa-interview-prep/) | 8 | ~16 h | Beginner → Intermediate |

### Mathematics

| Module | Lessons | Time | Level |
|---|---|---|---|
| [06. Linear Algebra for ML](06-linear-algebra/) | 9 | ~10 h | Beginner |
| [07. Calculus & Gradients](07-calculus-gradients/) | 7 | ~9 h | Beginner |
| [08. Probability & Statistics for ML](08-probability-stats/) | 9 | ~11 h | Beginner |

### Data & Analytics

| Module | Lessons | Time | Level |
|---|---|---|---|
| [09. SQL & Databases](09-sql-databases/) | 10 | ~10 h | Beginner |
| [10. Data Analysis with Pandas](10-pandas-analysis/) | 9 | ~10 h | Beginner |
| [11. Data Engineer](11-data-engineering/) | 23 | ~36 h | Beginner → Advanced |

### Machine Learning

| Module | Lessons | Time | Level |
|---|---|---|---|
| [12. Machine Learning Foundations](12-ml-foundations/) | 11 | ~14 h | Beginner → Intermediate |
| [13. Deep Learning & Neural Nets](13-deep-learning-foundations/) | 10 | ~14 h | Beginner → Intermediate |
| [14. PyTorch Essentials](14-pytorch-essentials/) | 10 | ~10 h | Beginner → Intermediate |
| [15. Computer Vision: CNNs to the Frontier](15-computer-vision/) | 16 | ~26 h | Beginner → Advanced |
| [16. Time Series & Forecasting](16-time-series-forecasting/) | 7 | ~9 h | Beginner → Intermediate |
| [17. Experimentation & Causal Inference](17-experimentation-causal/) | 7 | ~9 h | Beginner → Intermediate |
| [18. Reinforcement Learning Foundations](18-reinforcement-learning/) | 7 | ~9 h | Intermediate |

### LLMs & NLP

| Module | Lessons | Time | Level |
|---|---|---|---|
| [19. NLP with Transformers](19-nlp-with-transformers/) | 27 | ~40 h | Intermediate → Advanced |
| [20. GenAI Engineer](20-vlm-guide/) | 25 | ~36 h | Foundations |
| [21. Fine-Tuning LLMs in Practice](21-fine-tuning-llms/) | 7 | ~12 h | Intermediate → Advanced |
| [22. LLM Foundation-Model Engineer](22-language-modeling/) | 24 | ~48 h | Advanced |
| [23. AI Security & Guardrails](23-ai-security/) | 7 | ~10 h | Intermediate → Advanced |

### Cloud & Infrastructure

| Module | Lessons | Time | Level |
|---|---|---|---|
| [24. Cloud & Linux Fundamentals](24-cloud-linux/) | 8 | ~10 h | Beginner |
| [25. Docker & Containers for ML](25-docker-containers/) | 8 | ~8 h | Beginner |
| [26. Kubernetes for ML](26-kubernetes-for-ml/) | 8 | ~16 h | Intermediate → Advanced |
| [27. AWS for ML Engineers](27-aws-for-ml/) | 21 | ~34 h | Beginner → Advanced |
| [28. Azure for ML Engineers](28-azure-for-ml/) | 18 | ~34 h | Beginner → Advanced |
| [29. GCP for ML Engineers](29-gcp-for-ml/) | 19 | ~34 h | Beginner → Advanced |

### ML Systems & Career

| Module | Lessons | Time | Level |
|---|---|---|---|
| [30. MLOps Engineer](30-mlops/) | 35 | ~40 h | Intermediate → Advanced |
| [31. ML Systems Architect](31-ml-system-design/) | 20 | ~40 h | Advanced |
| [32. Principal ML Engineer](32-principal-ml-engineer/) | 21 | ~50 h | Expert |

## Projects

Projects pull lessons from many modules into one build, like the midterm and capstone projects in a Zoomcamp. See [projects/](projects/) for the full list with steps, such as building your own small ChatGPT, a "chat with your PDFs" assistant, and more.

## Contributing

Found a mistake or a broken link? Open an issue or a pull request. Notes on known gaps are in [docs/course-gap-audit.md](docs/course-gap-audit.md).
