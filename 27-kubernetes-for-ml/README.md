<p align="center">
  <img width="100%" src="images/banner.svg" alt="Kubernetes for ML cover">
</p>

<h1 align="center">Kubernetes for ML</h1>

<p align="center">Run ML on Kubernetes end to end, GPUs and MIG, batch queues and gang scheduling, distributed training, and autoscaling GPU inference. The cloud-agnostic layer under every serious ML platform.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-27-326ce5?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-8-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Kubernetes Fundamentals for ML](01-kubernetes-fundamentals-for-ml.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Cloud & Infrastructure |
| Time | About 16 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Run ML on Kubernetes end to end, GPUs and MIG, batch queues and gang scheduling, distributed training, and autoscaling GPU inference. The cloud-agnostic layer under every serious ML platform.

## Who should join

- ML engineers who need to deploy for real
- Data engineers working on AWS, Azure or GCP
- Anyone preparing for a cloud or platform role

## Prerequisites

It helps to finish these courses first:

- [26. Docker & Containers for ML](../26-docker-containers/)
- [25. Cloud & Linux Fundamentals](../25-cloud-linux/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Schedule, share, and autoscale GPUs on Kubernetes (device plugin, MIG, time-slicing)
- Run queued, gang-scheduled batch and distributed training (Kueue, Kubeflow Trainer, KubeRay)
- Serve models with autoscaling and canary rollouts (KServe, vLLM)
- Operate a shared GPU cluster with storage, secrets, and GPU-aware observability

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 27.1 [Kubernetes Fundamentals for ML](01-kubernetes-fundamentals-for-ml.md) - You have a model in a container.
- 27.2 [GPUs on Kubernetes](02-gpus-on-kubernetes.md) - Kubernetes does not know what a GPU is out of the box.
- 27.3 [Scheduling and Autoscaling](03-scheduling-and-autoscaling.md) - A GPU cluster has two kinds of waste and two matching autoscalers.
- 27.4 [Batch Training and Queues](04-batch-training-and-queues.md) - Deployments are for services that run forever.
- 27.5 [Distributed Training](05-distributed-training.md) - When a model or its data no longer fits or trains fast enough on a single GPU, you go distributed: many GPUs, often across many nodes, working on one training run.
- 27.6 [Serving Models](06-serving-models.md) - Training produces a checkpoint; serving turns it into a product.
- 27.7 [Storage, Data, and Observability](07-storage-data-and-observability.md) - A training job is only as good as the data it can read and the checkpoints it can write, and a serving fleet is only as reliable as your ability to see what it is doing.
- 27.8 [Project: Train and Serve on Kubernetes](08-project-train-and-serve-on-k8s.md) - You now have every piece: the primitives, GPUs, scheduling and autoscaling, batch queues, distributed training, serving, and storage plus observability.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../26-docker-containers/">← Docker &amp; Containers for ML</a> · <a href="../README.md">All courses</a> · <a href="../28-aws-for-ml/">AWS for ML Engineers →</a></p>
