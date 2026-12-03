<p align="center">
  <img width="100%" src="images/banner.svg" alt="Principal ML Engineer cover">
</p>

<h1 align="center">Principal ML Engineer</h1>

<p align="center">Operate at org scale with the judgment of a 15-year veteran: technical strategy, platform architecture, unit economics, migrations, governance, and influence without authority. The senior-to-principal delta, compressed.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-33-dc2626?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-21-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Syllabus: The Road to Principal](00_syllabus.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | ML Systems & Career |
| Time | About 50 hours, self-paced |
| Level | Expert |

## About the course

Operate at org scale with the judgment of a 15-year veteran: technical strategy, platform architecture, unit economics, migrations, governance, and influence without authority. The senior-to-principal delta, compressed.

## Who should join

- ML engineers taking models to production
- Seniors preparing for staff and principal roles
- Anyone facing an ML system design interview

## Prerequisites

It helps to finish these courses first:

- [32. ML Systems Architect](../32-ml-system-design/)
- [31. MLOps Engineer](../31-mlops/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Write technical strategy documents that move an entire org
- Architect ML platforms, training fleets, and serving stacks at org scale
- Make build-vs-buy and migration decisions with defensible unit economics
- Carry the production failure pattern library of a 15-year veteran
- Pass principal-level (L7+/E7+) interview loops and build the portfolio to prove it

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 33.0 [Syllabus: The Road to Principal](00_syllabus.md) - This course has one goal: to compress into roughly fifty hours of deliberate work the judgment that normally takes fifteen years to accumulate.
- 33.1 [The Principal Delta: Scope, Judgment, and Operating Model](01_the_principal_delta.md) - Most senior engineers pursue principal by doing senior work harder: more systems, more code, more heroics.
- 33.2 [Technical Strategy: Writing the Document That Moves the Org](02_technical_strategy.md) - Strategy documents are the highest-leverage artifact a principal produces: one good one redirects tens of engineer-years; the absence of one means fifty engineers...
- 33.3 [ML Platform Architecture at Org Scale](03_ml_platform_architecture.md) - At Senior, you design a system: a fraud model, a ranking service, a copilot.
- 33.4 [Training Infrastructure Mastery](04_training_infrastructure.md) - Writing DDP code, tuning NCCL flags, sharding an optimizer, those are senior skills, and the ML System Design and MLOps courses cover the mechanics.
- 33.5 [Inference & Serving Mastery](05_inference_and_serving.md) - At senior level, "serving" means making one endpoint fast and cheap.
- 33.6 [Data Strategy & Flywheels](06_data_strategy_and_flywheels.md) - Models are commoditized.
- 33.7 [Evaluation as an Org Discipline, Part 1 of 2: Foundations, Statistics & LLM Eval Infrastructure](07_evaluation_discipline.md) - Staff engineers build models; principals define what "good" means and hold the organization to it.
- 33.7b [Evaluation as an Org Discipline, Part 2 of 2: Launch Gates, Eval-Set Governance & A/B Subtleties](07b_evaluation_discipline.md) - This is part 2 of the Evaluation as an Org Discipline lesson.
- 33.8 [Migrations & System Evolution, Part 1 of 2: The Playbook, Parity Metrics & the Long Tail](08_migrations.md) - Greenfield design is the easy mode of engineering: no users, no legacy behavior, no one depending on your bugs.
- 33.8b [Migrations & System Evolution, Part 2 of 2: Economics & Org Mechanics](08b_migrations.md) - This is part 2 of the Migrations & System Evolution lesson.
- 33.9 [Build-vs-Buy & Unit Economics](09_build_vs_buy_and_unit_economics.md) - No single decision a principal makes more often, or with more compounding consequence, than build-vs-buy: the feature store, the experiment platform, the labeling...
- 33.10 [Reliability Engineering for ML Systems](10_reliability_engineering.md) - SRE gave software teams a shared vocabulary, SLOs, error budgets, blameless postmortems, and it works because software failures are mostly *loud*: the service throws...
- 33.11 [The Production Failure Pattern Library](11_failure_pattern_library.md) - Principal engineers are not smarter than senior engineers; they have seen more things die.
- 33.12 [Governance, Model Risk & Responsible AI, Part 1 of 2: Model Risk Management, Tiering, the EU AI Act & Fairness](12_governance_and_model_risk.md) - Every failure in Module 11's pattern library had a governance-shaped hole behind it: nobody could say who approved the model, what data it trained on, or what...
- 33.12b [Governance, Model Risk & Responsible AI, Part 2 of 2: Documentation, Privacy & Velocity](12b_governance_and_model_risk.md) - This is part 2 of the Governance, Model Risk & Responsible AI lesson.
- 33.13 [Influence Without Authority & Org Design](13_influence_and_org_design.md) - A principal engineer at a 300-engineer company touches the work of 10–30 teams and manages exactly zero of them.
- 33.14 [Technology Bets: Adopting the Future Without Betting the Farm](14_technology_bets.md) - Somebody in your org decides when "interesting paper" becomes "thing we run in production", and at most companies, nobody consciously owns that decision, so it gets...
- 33.14b [Operating Agent Fleets: When Your Production System Has a Mind of Its Own](14b_operating_agent_fleets.md) - An LLM endpoint is a function: request in, response out, cost bounded by output length, behavior stable enough that yesterday's load test predicts tomorrow's bill.
- 33.15 [The Principal Interview Bank](15_interview_bank.md) - Principal loops are not harder senior loops; they are a different exam.
- 33.16 [Capstone: The Principal Portfolio](16_capstone.md) - You cannot put "operates at principal level" on a résumé and expect it to land.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../32-ml-system-design/">← ML Systems Architect</a> · <a href="../README.md">All courses</a></p>
