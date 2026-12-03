<p align="center">
  <img width="100%" src="images/banner.svg" alt="ML Systems Architect cover">
</p>

<h1 align="center">ML Systems Architect</h1>

<p align="center">Design ML systems the way a staff engineer does: data platforms, training and serving infra, RAG, agents, recsys, and the interview playbook. Learn to frame any &#x27;Design X&#x27; problem and defend the tradeoffs.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-32-0ea5e9?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-20-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [ML System Design, A 2026 Course for Junior ML Engineers](00_README_syllabus.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | ML Systems & Career |
| Time | About 40 hours, self-paced |
| Level | Advanced |

## About the course

Design ML systems the way a staff engineer does: data platforms, training and serving infra, RAG, agents, recsys, and the interview playbook. Learn to frame any 'Design X' problem and defend the tradeoffs.

## Who should join

- ML engineers taking models to production
- Seniors preparing for staff and principal roles
- Anyone facing an ML system design interview

## Prerequisites

It helps to finish these courses first:

- [12. Machine Learning Foundations](../12-ml-foundations/)
- [13. Deep Learning & Neural Nets](../13-deep-learning-foundations/)
- [03. Software Engineering Practices](../03-software-engineering-practices/)
- [04. APIs & Web Services](../04-apis-web-services/)
- [31. MLOps Engineer](../31-mlops/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Frame any ML system-design interview with a repeatable structure
- Design feature platforms and training/serving infrastructure
- Architect retrieval, agents, recsys, search, and fraud systems
- Handle evaluation, observability, and MLOps at scale

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 32.0 [ML System Design, A 2026 Course for Junior ML Engineers](00_README_syllabus.md) - Goal: Take you from "I can train a model in a notebook" to "I can design, defend, and operate a production ML system", the exact skill tested in FAANG-level ML system...
- 32.1 [Foundations & the Interview Framework](01_foundations_and_interview_framework.md) - Every "Design X" interview question, whether X is "YouTube recommendations" or "a customer-support copilot", is answered with the same skeleton.
- 32.2 [Data Engineering & Feature Platforms](02_data_engineering_and_feature_platforms.md) - "The model is 10% of the system" is the oldest cliché in ML engineering and it is still under-believed.
- 32.3 [Training & Post-Training Infrastructure](03_training_and_post_training_infrastructure.md) - You will probably never pretrain a frontier model, but interviews (and real jobs) constantly require you to (a) do training capacity math, (b) choose a parallelism...
- 32.4 [Inference Optimization & On-Device ML](04_inference_optimization_and_on_device.md) - Inference is where ML systems spend their money and where users feel quality.
- 32.5 [LLM Serving Systems, Part 1 of 2: Core Engine Ideas, Disaggregation, and Capacity Planning](05_llm_serving_systems.md) - "How would you serve this model to 100k concurrent users?" is now a standard interview deep-dive, and serving is where the 2023to2026 evolution has been most...
- 32.5b [LLM Serving Systems, Part 2 of 2: Tooling, Benchmarking, and Interview Prep](05b_llm_serving_systems.md) - This is part 2 of the LLM Serving Systems lesson.
- 32.6 [Retrieval & RAG Systems](06_retrieval_and_rag_systems.md) - Retrieval is the connective tissue of every 2026 LLM product: RAG assistants, agent tool-search, memory systems, code search, and the candidate-generation stage of...
- 32.7 [Agentic Systems in Production](07_agentic_systems_in_production.md) - Agents went from demos (2023) to the dominant product pattern (2025–26): coding agents, research agents, support automation, computer-use.
- 32.8 [Classic ML Systems: Recommendations, Search, Fraud](08_classic_ml_systems_recsys_search_fraud.md) - Despite the LLM era, the single most common interview question at large consumer companies is still "design the feed / recommendations / People You May Know / ads...
- 32.9 [Evaluation, Observability & MLOps](09_evaluation_observability_mlops.md) - "How do you know it works?" is the question that separates candidates who have shipped from candidates who have prototyped.
- 32.10 [Capstones & the Interview Playbook](10_capstones_and_interview_playbook.md) - Everything before this was knowledge.
- 32.11 [Economics and Cost Modeling](11_economics_and_cost_modeling.md) - The build-vs-buy argument is decided with math, not intuition, and most junior engineers lose it because they can't produce the numbers fast enough under pressure.
- 32.12 [DevOps and Deployment](12_devops_and_deployment.md) - Every earlier module in this course taught you to design and train.
- 32.13 [End-to-End Case Studies, Part 1 of 2: Feed Ranking, Code-Completion Serving, and Production RAG](13_case_studies.md) - Abstract principles become memorable when you trace one real-shaped system end to end.
- 32.13b [End-to-End Case Studies, Part 2 of 2: Agentic Systems, Post-Training, and Reconstruction Practice](13b_case_studies.md) - This is part 2 of the End-to-End Case Studies lesson.
- 32.14 [Domain Variations: Healthcare, Finance, Autonomous Systems & Manufacturing](14_domain_variations.md) - The core patterns you have built through this course, multi-stage funnels, eval-driven development, feedback loops, training-serving skew monitoring, cascade...
- 32.15 [The End-to-End Capstone](15_cumulative_capstone.md) - The per-module projects prove you understand each piece.
- 32.16 [Career, Portfolio & Interview Strategy](16_career_portfolio_and_interview_strategy.md) - Technical skill is necessary but not sufficient.
- 32.17 [Course Delivery & Roadmap](17_course_delivery_and_roadmap.md) - This is the meta-chapter.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../31-mlops/">← MLOps Engineer</a> · <a href="../README.md">All courses</a> · <a href="../33-principal-ml-engineer/">Principal ML Engineer →</a></p>
