<p align="center">
  <img width="100%" src="images/banner.svg" alt="GCP for ML Engineers cover">
</p>

<h1 align="center">GCP for ML Engineers</h1>

<p align="center">Google Cloud from fundamentals to production ML, IAM, Compute Engine, Cloud Storage, BigQuery, GKE, and Vertex AI with Gemini.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-30-34a853?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-19-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [GCP Overview, Console, and gcloud](01-gcp-overview.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Cloud & Infrastructure |
| Time | About 34 hours, self-paced |
| Level | Beginner to Advanced |

## About the course

Google Cloud from fundamentals to production ML, IAM, Compute Engine, Cloud Storage, BigQuery, GKE, and Vertex AI with Gemini.

## Who should join

- ML engineers who need to deploy for real
- Data engineers working on AWS, Azure or GCP
- Anyone preparing for a cloud or platform role

## Prerequisites

It helps to finish these courses first:

- [25. Cloud & Linux Fundamentals](../25-cloud-linux/)
- [26. Docker & Containers for ML](../26-docker-containers/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Navigate GCP core services (IAM, Compute Engine, Cloud Storage)
- Use BigQuery and Vertex AI for data and training
- Deploy models and Gemini-based GenAI on Vertex AI
- Architect a production ML system on GCP end to end

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 30.1 [GCP Overview, Console, and gcloud](01-gcp-overview.md) - Google Cloud is the foundation you will build every machine learning system on in this course.
- 30.2 [IAM and Security](02-iam-and-security.md) - Identity and Access Management (IAM) is the layer that decides *who* can do *what* to *which* resource in Google Cloud.
- 30.3 [Compute: Compute Engine](03-compute-engine.md) - Compute Engine is Google Cloud's virtual machine service, raw, configurable compute you rent by the second.
- 30.4 [Storage: Cloud Storage](04-cloud-storage.md) - Cloud Storage is the object store at the center of nearly every ML system on Google Cloud.
- 30.5 [Networking: VPC Basics](05-networking-vpc.md) - Networking is the part of Google Cloud that ML engineers most love to ignore, right up until a training VM can't reach the internet to pip install, a private endpoint...
- 30.6 [Containers: Artifact Registry, Cloud Run, GKE](06-containers-cloud-run-gke.md) - Containers are how modern ML gets from a laptop to production reproducibly.
- 30.7 [Serverless: Cloud Functions](07-serverless-functions.md) - Not every piece of an ML system deserves a container, a cluster, or an always-on server.
- 30.8 [Data: BigQuery and Friends](08-data-bigquery.md) - Machine learning is only as good as the data feeding it, and on Google Cloud the center of gravity for structured data is BigQuery, a serverless, petabyte-scale data...
- 30.9 [Vertex AI: Training and Pipelines](09-vertex-ai-training.md) - Vertex AI is Google Cloud's managed machine learning platform, the place where the raw compute, storage, and data services of earlier modules come together into a...
- 30.10 [Vertex AI: Prediction and Endpoints](10-vertex-ai-prediction.md) - A trained model in the registry produces no value until it serves predictions.
- 30.11 [Vertex AI Generative AI and Gemini](11-vertex-generative-ai-gemini.md) - Generative AI is now a first-class part of the ML engineer's toolkit, and on Google Cloud the home for it is Vertex AI's generative offering, built around the Gemini...
- 30.11b [Vertex AI Vector Search](11b-vertex-vector-search.md) - Module 11 ended with retrieval-augmented generation: to ground Gemini in *your* data you first turn documents into embeddings, then find the ones nearest to a user's...
- 30.12 [Building an End-to-End ML System on GCP](12-end-to-end-ml-system.md) - Every module before this taught one instrument.
- 30.13 [Cost, Monitoring, and Best Practices](13-cost-monitoring-mastery.md) - You can build a technically excellent ML system on Google Cloud and still fail, because it costs more than it earns, or because it silently degrades in production and...
- 30.14 [Secrets and Keys: Secret Manager and Cloud KMS](14-secrets-and-keys.md) - Module 02 introduced Secret Manager as one piece of a least-privilege story; this module goes deep on it and adds the layer beneath it, Cloud Key Management Service...
- 30.15 [Observability: Cloud Monitoring, Logging, and Error Reporting](15-observability-monitoring-logging.md) - Module 13 looked at monitoring from a cost-and-drift altitude; this module treats the observability suite, Cloud Logging, Cloud Monitoring, Error Reporting, Cloud...
- 30.16 [Streaming Data for ML: Pub/Sub and Dataflow](16-streaming-pubsub-dataflow.md) - Module 08 introduced Pub/Sub and Dataflow briefly as members of the data plane; this module goes deep on both, because the streaming half of an ML system is where...
- 30.17 [Vertex AI Feature Store, Experiments, and Metadata](17-vertex-feature-store-experiments.md) - Module 09 covered training, Pipelines, and the Model Registry; module 13 covers model monitoring and drift.
- 30.17b [GPU Capacity and Resilience](17b-gpu-capacity-and-resilience.md) - Module 09 trained the fraud model and module 17 wired up features, experiments, and lineage, all of which quietly assume the accelerators you asked for actually exist...

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../29-azure-for-ml/">← Azure for ML Engineers</a> · <a href="../README.md">All courses</a> · <a href="../31-mlops/">MLOps Engineer →</a></p>
