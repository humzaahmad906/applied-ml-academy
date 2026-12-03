<p align="center">
  <img width="100%" src="images/banner.svg" alt="MLOps Engineer cover">
</p>

<h1 align="center">MLOps Engineer</h1>

<p align="center">Take models to production and keep them alive: serving, monitoring, CI/CD for models, and the failure modes nobody warns you about. Practitioner to architect track.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-31-ec4899?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-35-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Overview and Prerequisites](00-overview-and-prereqs.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | ML Systems & Career |
| Time | About 40 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Take models to production and keep them alive: serving, monitoring, CI/CD for models, and the failure modes nobody warns you about. Practitioner to architect track.

## Who should join

- ML engineers taking models to production
- Seniors preparing for staff and principal roles
- Anyone facing an ML system design interview

## Prerequisites

It helps to finish these courses first:

- [01. Python for Data & ML](../01-python-foundations/)
- [02. Command Line & Git](../02-cli-git/)
- [03. Software Engineering Practices](../03-software-engineering-practices/)
- [04. APIs & Web Services](../04-apis-web-services/)
- [26. Docker & Containers for ML](../26-docker-containers/)
- [25. Cloud & Linux Fundamentals](../25-cloud-linux/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Serve, monitor, and version models in production
- Build CI/CD pipelines for ML
- Diagnose the failure modes that break deployed models
- Grow from practitioner to ML architect

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 31.0 [Overview and Prerequisites](00-overview-and-prereqs.md) - A complete MLOps curriculum, structured the same way a strong data engineering curriculum would be, foundations, tools, projects, advanced topics, and the architect...
- 31.1 [Beginner Guide: Foundations and Your First Production Model](01-beginner-guide.md) - Topics: ML refresher (scikit-learn / PyTorch quickstart), Docker for ML, experiment tracking (MLflow), data versioning (DVC), packaging models, simple deployment with...
- 31.2 [Medium Guide: Productionizing the ML Workflow, Part 1 of 2: Feature Pipelines, Feast, Orchestration, Registry, and CI/CD/CT](02-medium-guide.md) - This is Part 1 of 2 of the 02, Medium Guide: Productionizing the ML Workflow lesson.
- 31.2b [Medium Guide: Productionizing the ML Workflow, Part 2 of 2: Monitoring, Evaluation, System Design, and the Capstone Project](02b-medium-guide.md) - This is Part 2 of 2 of the 02, Medium Guide: Productionizing the ML Workflow lesson.
- 31.3 [Advanced Guide: Scaling, Distributed Training, and Production Serving, Part 1 of 2: GPU Operations, Distributed Training, and Kubernetes](03-advanced-guide.md) - Topics: Distributed training (PyTorch DDP / FSDP, accelerator-aware setups), GPU operations, Kubernetes for ML workloads, model serving at scale (KServe, BentoML,...
- 31.3b [Advanced Guide: Scaling, Distributed Training, and Production Serving, Part 2 of 2: Serving, Streaming, and the Capstone](03b-advanced-guide.md) - This is Part 2 of 2 of the Advanced Guide: Scaling, Distributed Training, and Production Serving lesson.
- 31.4 [Next Steps: Specialization Beyond the Foundations, Part 1 of 2: Cloud ML Platforms and LLMOps](04-next-steps.md) - This is Part 1 of 2 of the Next Steps: Specialization Beyond the Foundations lesson.
- 31.4b [Next Steps: Specialization Beyond the Foundations, Part 2 of 2: Vector DBs, Monitoring, Governance, and System Design](04b-next-steps.md) - This is Part 2 of 2 of the Next Steps: Specialization Beyond the Foundations lesson.
- 31.5 [Fortune 50 Portfolio Projects](05-fortune-50-projects.md) - Seven projects engineered to demonstrate the technical depth, architectural judgment, and production thinking that Fortune 50 MLOps / ML Platform teams hire for.
- 31.6 [Advanced Topics: Everything Else Worth Knowing, Part 1 of 5: Distributed Systems, Training, and Inference Optimization](06-advanced-topics.md) - The prior files cover foundations through F50 specialization and portfolio projects.
- 31.6b [Advanced Topics: Everything Else Worth Knowing, Part 2 of 5: Alignment, Agentic Systems, and Retrieval Internals](06b-advanced-topics.md) - This is part 2 of the Advanced Topics reference catalog.
- 31.6c [Advanced Topics: Everything Else Worth Knowing, Part 3 of 5: Streaming, Kubernetes, and Observability Internals](06c-advanced-topics.md) - This is part 3 of the Advanced Topics reference catalog.
- 31.6d [Advanced Topics: Everything Else Worth Knowing, Part 4 of 5: Security, Governance, and Operational Concerns](06d-advanced-topics.md) - This is part 4 of the Advanced Topics reference catalog.
- 31.6e [Advanced Topics: Everything Else Worth Knowing, Part 5 of 5: The Bookshelf and Closing Notes](06e-advanced-topics.md) - This is part 5 of the Advanced Topics reference catalog, and the last part.
- 31.6f [Prompt Management and LLM Evaluation Pipelines](06f-prompt-management-and-llm-evals.md) - This lesson teaches the two disciplines that the rest of the catalog name-checks but never unpacks: managing prompts as versioned artifacts, and building evaluation...
- 31.6g [Shadow Deployments and Progressive Delivery](06g-shadow-and-progressive-delivery.md) - The advanced serving guide already introduced canary, A/B, blue/green, and shadow as a list of "serving patterns" you should recognize.
- 31.7 [The ML / AI Platform Architect Track, Part 1 of 2: Role, Mindset, ADRs, Reference Architectures, and Strategy](07-ml-architect-track.md) - The earlier tracks take you from "I want to learn MLOps" to "I can lead the technical implementation of a serious ML platform." The architect track takes the next...
- 31.7b [The ML / AI Platform Architect Track, Part 2 of 2: Stakeholders, Documentation, Org Design, Vendors, Career, and Interviews](07b-ml-architect-track.md) - This is part 2 of the ML / AI Platform Architect Track lesson.
- 31.8 [The ML / AI Solutions Architect Track, Part 1 of 2: Role, Mindset, Reference Architectures, Discovery, POCs, and Verticals](08-ml-solutions-architect.md) - The IC architect track covers the staff/principal/platform architect path, operating inside a single company and owning the long-term technical health of one platform.
- 31.8b [The ML / AI Solutions Architect Track, Part 2 of 2: Pre-Sales, Internal and Consultancy SA, Career Paths, and Interviews](08b-ml-solutions-architect.md) - This is part 2 of the ML / AI Solutions Architect Track lesson.
- 31.9 [Use Cases and Mental Models: How MLOps and ML SAs Actually Think, Part 1 of 3: The Bank GenAI Assistant & The Drifting Recommender](09-use-cases-and-mental-models.md) - The earlier tracks teach the *tools*.
- 31.9b [Use Cases and Mental Models: How MLOps and ML SAs Actually Think, Part 2 of 3: Healthcare CDS, AI Trailers & Predictive-Maintenance ROI](09b-use-cases-and-mental-models.md) - This is part 2 of 3 of the "Use Cases and Mental Models" lesson.
- 31.9c [Use Cases and Mental Models: How MLOps and ML SAs Actually Think, Part 3 of 3: Multi-Region LLMs, Quant Alpha Decay, Public-Sector Ethics & the Mental Models](09c-use-cases-and-mental-models.md) - This is part 3 of 3 of the "Use Cases and Mental Models" lesson.
- 31.10 [Deep Learning Track: CV and NLP Adjustments](10-deep-learning-cv-nlp-track.md) - The foundational chapters frame examples with tabular data, Bike Sharing, Adult Income, fraud transactions, because tabular is the cheapest path to learning MLOps...
- 31.11 [Theory Primers and F500 Interview Bank, Part 1 of 2: Sections 1-9, Reproducibility through Monitoring](11-theory-and-f500-interview-bank.md) - This is part 1 of 2 of the Theory Primers and F500 Interview Bank lesson.
- 31.11b [Theory Primers and F500 Interview Bank, Part 2 of 2: Sections 10-20, Distributed Training through Architect-Level Decisions, plus the Interview Sprint](11b-theory-and-f500-interview-bank.md) - This is part 2 of 2 of the Theory Primers and F500 Interview Bank lesson.
- 31.12 [Cloud from Basics to ML Expert (DL-Focused), Part 1a: Cloud Foundations I (A1–A6)](12-cloud-from-basics-to-ml-expert.md) - You're a CV / NLP engineer who knows DL but feels shaky on cloud.
- 31.12a [Cloud from Basics to ML Expert (DL-Focused), Part 1b: Cloud Foundations II (A7–A11)](12a-cloud-from-basics-to-ml-expert.md) - *This is part 1b of the Cloud Foundations material, continuing Part A from compute onward.
- 31.12b [Cloud from Basics to ML Expert (DL-Focused), Part 2 of 8: AWS Account Topology, IAM & VPC (Part B, B1–B3)](12b-cloud-from-basics-to-ml-expert.md) - This is part 2 of 8 of the "Cloud from Basics to ML Expert" lesson.
- 31.12c [Cloud from Basics to ML Expert (DL-Focused), Part 3 of 8: EC2, S3 & EKS for ML (Part B, B4–B6)](12c-cloud-from-basics-to-ml-expert.md) - This is part 3 of 8, continuing the AWS deep dive (Part B) from part 2, which covered account topology, IAM, and VPC.
- 31.12d [Cloud from Basics to ML Expert (DL-Focused), Part 4 of 8: SageMaker & Bedrock (Part B, B7–B8)](12d-cloud-from-basics-to-ml-expert.md) - This is part 4 of 8, continuing Part B (AWS in depth).
- 31.12e [Cloud from Basics to ML Expert (DL-Focused), Part 5 of 8: AWS Data Services, Observability & Cost (Part B, B9–B11)](12e-cloud-from-basics-to-ml-expert.md) - This is part 5 of 8, the last installment of Part B (AWS in depth).
- 31.12f [Cloud from Basics to ML Expert (DL-Focused), Part 6 of 8: GCP, Azure & Multi-Cloud Reality (Part C)](12f-cloud-from-basics-to-ml-expert.md) - This is part 6 of 8 of the "Cloud from Basics to ML Expert" lesson.
- 31.12g [Cloud from Basics to ML Expert (DL-Focused), Part 7 of 8: DL-Specific Cloud Patterns (Part D)](12g-cloud-from-basics-to-ml-expert.md) - This is part 7 of 8.
- 31.12h [Cloud from Basics to ML Expert (DL-Focused), Part 8 of 8: Capstone Scenarios & Interview Prep (Part E)](12h-cloud-from-basics-to-ml-expert.md) - This is the final part, 8 of 8, of the "Cloud from Basics to ML Expert" lesson.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../30-gcp-for-ml/">← GCP for ML Engineers</a> · <a href="../README.md">All courses</a> · <a href="../32-ml-system-design/">ML Systems Architect →</a></p>
