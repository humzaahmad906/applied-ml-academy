<p align="center"><img src="images/logo.svg" alt="Applied ML Academy" width="420"></p>

# Applied ML Academy: Free Courses on ML Engineering

This repo is not one course. It is a **library of 33 free, self-paced courses** with over 450 lessons, covering the whole path of an ML engineer: Python and maths, classic ML and deep learning, LLMs and agents, the cloud, MLOps and system design. Everything is plain Markdown. Read it on GitHub, clone it, and pick the courses you need.

## Quick links

- [All courses](#all-courses)
- [Learning paths](#learning-paths)
- [Projects](projects/)
- [FAQ](docs/faq.md)

## What is inside

| Track | Courses | Lessons | Highlights |
|---|---|---|---|
| **LLMs, Agents & NLP** | 6 | 110 | Transformers, RAG, fine-tuning (SFT, DPO), building an LLM from scratch, AI security, and a new **Agentic AI Engineering** course based on Stanford CS 329Z |
| **Cloud & Infrastructure** | 6 | 82 | Linux, Docker, Kubernetes, and three full cloud courses: **AWS, Azure and GCP for ML** (compute, storage, networking, IAM, serverless, managed ML, GPUs, cost, Terraform) |
| **ML Systems & Career** | 3 | 76 | MLOps from basics to architect level, ML system design, and the senior-to-principal engineer playbook |
| **Machine Learning** | 7 | 68 | ML foundations, deep learning, PyTorch, computer vision, time series, A/B testing and causal inference, reinforcement learning |
| **Programming & Tools** | 5 | 51 | Python, command line and Git, software engineering practices, APIs with FastAPI, DSA for interviews |
| **Data & Analytics** | 3 | 42 | SQL, pandas, and a full data engineering course |
| **Mathematics** | 3 | 25 | Linear algebra, calculus and gradients, probability and statistics |

## How every course is laid out

Each course is a numbered folder. Inside you will find:

- `README.md`: a picture of what the course covers, the goals, prerequisites and a table of lessons
- the lessons, as numbered Markdown files
- `homework.md`: the practice task for every lesson, in one place
- `images/overview.svg`: the course map

## Learning paths

You do not need every course. Pick the path that fits your goal and take the courses in order.

| Goal | Path |
|---|---|
| Complete beginner to ML engineer | 01 → 02 → 06 → 07 → 08 → 10 → 12 → 13 → 14 |
| LLM and GenAI engineer | 01 → 04 → 14 → 19 → 20 → 21 → 24 |
| AI agent engineer | 04 → 19 → 20 → 24 → 23 |
| Foundation-model engineer | 06 → 07 → 14 → 19 → 22 → 21 |
| Cloud ML engineer | 02 → 25 → 26 → 27 → one of 28, 29 or 30 |
| MLOps and platform | 03 → 26 → 27 → 31 → 32 |
| Senior to principal | 31 → 32 → 33 |

## How to take a course

1. Open the course folder and read its README first.
2. Read the lessons in order.
3. Do `homework.md` after each lesson. Keep your answers in your own GitHub repo.
4. After a few courses, pick a [project](projects/) and build it.
5. Learn in public: post what you built and what you learned.

## Prerequisites

- You can write basic code in any language. Course 01 teaches the Python you need.
- School-level maths. Courses 06 to 08 cover the rest.
- A laptop. Some labs use free Google Colab GPUs. The cloud courses need a free-tier account on AWS, Azure or GCP, and the agent labs need a few dollars of API credit.

## All courses

### Programming & Tools

| Course | Lessons | Time | Level |
|---|---|---|---|
| [01. Python for Data & ML](01-python-foundations/) | 10 | ~12 h | Beginner |
| [02. Command Line & Git](02-cli-git/) | 8 | ~8 h | Beginner |
| [03. Software Engineering Practices](03-software-engineering-practices/) | 13 | ~12 h | Beginner |
| [04. APIs & Web Services](04-apis-web-services/) | 12 | ~12 h | Beginner |
| [05. DSA for ML Interviews](05-dsa-interview-prep/) | 8 | ~16 h | Beginner → Intermediate |

### Mathematics

| Course | Lessons | Time | Level |
|---|---|---|---|
| [06. Linear Algebra for ML](06-linear-algebra/) | 9 | ~10 h | Beginner |
| [07. Calculus & Gradients](07-calculus-gradients/) | 7 | ~9 h | Beginner |
| [08. Probability & Statistics for ML](08-probability-stats/) | 9 | ~11 h | Beginner |

### Data & Analytics

| Course | Lessons | Time | Level |
|---|---|---|---|
| [09. SQL & Databases](09-sql-databases/) | 10 | ~10 h | Beginner |
| [10. Data Analysis with Pandas](10-pandas-analysis/) | 9 | ~10 h | Beginner |
| [11. Data Engineer](11-data-engineering/) | 23 | ~36 h | Beginner → Advanced |

### Machine Learning

| Course | Lessons | Time | Level |
|---|---|---|---|
| [12. Machine Learning Foundations](12-ml-foundations/) | 11 | ~14 h | Beginner → Intermediate |
| [13. Deep Learning & Neural Nets](13-deep-learning-foundations/) | 10 | ~14 h | Beginner → Intermediate |
| [14. PyTorch Essentials](14-pytorch-essentials/) | 10 | ~10 h | Beginner → Intermediate |
| [15. Computer Vision: CNNs to the Frontier](15-computer-vision/) | 16 | ~26 h | Beginner → Advanced |
| [16. Time Series & Forecasting](16-time-series-forecasting/) | 7 | ~9 h | Beginner → Intermediate |
| [17. Experimentation & Causal Inference](17-experimentation-causal/) | 7 | ~9 h | Beginner → Intermediate |
| [18. Reinforcement Learning Foundations](18-reinforcement-learning/) | 7 | ~9 h | Intermediate |

### LLMs, Agents & NLP

| Course | Lessons | Time | Level |
|---|---|---|---|
| [19. NLP with Transformers](19-nlp-with-transformers/) | 27 | ~40 h | Intermediate → Advanced |
| [20. GenAI Engineer](20-vlm-guide/) | 25 | ~36 h | Foundations |
| [21. Fine-Tuning LLMs in Practice](21-fine-tuning-llms/) | 7 | ~12 h | Intermediate → Advanced |
| [22. LLM Foundation-Model Engineer](22-language-modeling/) | 24 | ~48 h | Advanced |
| [23. AI Security & Guardrails](23-ai-security/) | 7 | ~10 h | Intermediate → Advanced |
| [24. Agentic AI Engineering](24-agentic-ai-engineering/) | 20 | ~45 h | Intermediate → Advanced |

### Cloud & Infrastructure

| Course | Lessons | Time | Level |
|---|---|---|---|
| [25. Cloud & Linux Fundamentals](25-cloud-linux/) | 8 | ~10 h | Beginner |
| [26. Docker & Containers for ML](26-docker-containers/) | 8 | ~8 h | Beginner |
| [27. Kubernetes for ML](27-kubernetes-for-ml/) | 8 | ~16 h | Intermediate → Advanced |
| [28. AWS for ML Engineers](28-aws-for-ml/) | 21 | ~34 h | Beginner → Advanced |
| [29. Azure for ML Engineers](29-azure-for-ml/) | 18 | ~34 h | Beginner → Advanced |
| [30. GCP for ML Engineers](30-gcp-for-ml/) | 19 | ~34 h | Beginner → Advanced |

### ML Systems & Career

| Course | Lessons | Time | Level |
|---|---|---|---|
| [31. MLOps Engineer](31-mlops/) | 35 | ~40 h | Intermediate → Advanced |
| [32. ML Systems Architect](32-ml-system-design/) | 20 | ~40 h | Advanced |
| [33. Principal ML Engineer](33-principal-ml-engineer/) | 21 | ~50 h | Expert |

## Projects

Projects pull lessons from many courses into one build, like the midterm and capstone projects in a Zoomcamp. See [projects/](projects/) for the full list with steps, such as building your own small ChatGPT or a "chat with your PDFs" assistant.

## Credits

Course 24, Agentic AI Engineering, follows the structure of Stanford CS 329Z: Engineering AI Agents (Fall 2026) by Diyi Yang, Michael Ryan and John Yang. Its lessons are written fresh for this repo and link the original slides. Its labs use Stanford's MIT-licensed starter code.

## Contributing

Found a mistake or a broken link? Open an issue or a pull request. Notes on known gaps are in [docs/course-gap-audit.md](docs/course-gap-audit.md).
