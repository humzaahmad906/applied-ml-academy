<p align="center">
  <img width="100%" src="images/banner.svg" alt="Azure for ML Engineers cover">
</p>

<h1 align="center">Azure for ML Engineers</h1>

<p align="center">Microsoft Azure end to end for ML, Entra ID, compute, storage, AKS, Azure Machine Learning, and Azure AI Foundry / OpenAI.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-29-0078d4?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-18-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Azure Overview, Portal, and CLI](01-azure-overview.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Cloud & Infrastructure |
| Time | About 34 hours, self-paced |
| Level | Beginner to Advanced |

## About the course

Microsoft Azure end to end for ML, Entra ID, compute, storage, AKS, Azure Machine Learning, and Azure AI Foundry / OpenAI.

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

- Work with Azure core services and Entra ID securely
- Train and deploy with Azure Machine Learning
- Use Azure AI Foundry and Azure OpenAI for GenAI systems
- Architect a production ML system on Azure end to end

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 29.1 [Azure Overview, Portal, and CLI](01-azure-overview.md) - Azure is Microsoft's public cloud: a global fleet of data centers you rent compute, storage, networking, and managed services from, billed by consumption.
- 29.2 [Identity and RBAC (Entra ID)](02-identity-and-rbac.md) - Every action in Azure is an authenticated, authorized API call.
- 29.3 [Compute: VMs and Scale Sets](03-compute-vms.md) - Compute is where the model actually trains and, sometimes, where it serves.
- 29.4 [Storage: Blob and Data Lake](04-storage-blob-datalake.md) - Data is the input to every ML system, and on Azure the default home for that data is object storage.
- 29.5 [Networking: VNet Basics](05-networking-vnet.md) - Networking is the part of Azure most ML engineers skip until a security review forces them to learn it fast.
- 29.6 [Containers: ACR, ACI, AKS](06-containers-aks.md) - Containers are how modern ML environments become reproducible and portable.
- 29.7 [Serverless: Azure Functions](07-serverless-functions.md) - Not every piece of an ML system deserves an always-on server.
- 29.8 [Data Services](08-data-services.md) - The data lake holds files; a complete ML system also needs services that give data *structure, transactions, low-latency lookups, streaming, and orchestration*.
- 29.9 [Azure Machine Learning: Training](09-azure-ml-training.md) - Azure Machine Learning is the managed service that turns the raw primitives, compute, storage, identity, containers, into an ML platform.
- 29.10 [Azure Machine Learning: Deployment](10-azure-ml-deployment.md) - A registered model earns its keep only when it serves predictions.
- 29.11 [Azure AI Foundry, OpenAI, and AI Services](11-azure-openai-ai-services.md) - Not every ML problem is worth training a model for.
- 29.12 [Building an End-to-End ML System on Azure](12-end-to-end-ml-system.md) - Everything so far has been a component.
- 29.13 [Cost, Monitoring, and Governance](13-cost-governance-mastery.md) - A system that trains and serves models is not done when it works, it is done when it works *reliably, affordably, and within the rules*.
- 29.14 [Secrets: Key Vault and Managed Identities](14-secrets-key-vault.md) - The identity module established the golden rule: internal services authenticate with managed identities, so nothing sensitive lands in code.
- 29.15 [Observability: Azure Monitor, Log Analytics, Application Insights](15-observability-monitor.md) - An ML service that returns predictions is not the same as an ML service you can *operate*.
- 29.16 [Messaging and Streaming: Event Hubs, Service Bus, Event Grid](16-messaging-streaming.md) - Real ML systems are event-driven: a transaction arrives and must be scored, a file lands and must be processed, a training job finishes and the next stage must start,...
- 29.17 [Azure ML Feature Store, Registry, and Data Assets](17-azure-ml-feature-store.md) - The training module produced models; the deployment module served them.
- 29.17b [GPU Capacity and Resilience](17b-gpu-capacity-and-resilience.md) - The previous modules assumed the compute you asked for was there when you asked.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../28-aws-for-ml/">← AWS for ML Engineers</a> · <a href="../README.md">All courses</a> · <a href="../30-gcp-for-ml/">GCP for ML Engineers →</a></p>
