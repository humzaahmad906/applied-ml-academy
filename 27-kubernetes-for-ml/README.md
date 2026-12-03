# Course 27: Kubernetes for ML

![What this course covers](images/overview.svg)

Run ML on Kubernetes end to end — GPUs and MIG, batch queues and gang scheduling, distributed training, and autoscaling GPU inference. The cloud-agnostic layer under every serious ML platform.

**Track:** Cloud & Infrastructure · **Lessons:** 8 · **Time:** about 16 hours · **Level:** Intermediate → Advanced

## Before you start

It helps to finish these courses first:

- [Docker & Containers for ML](../26-docker-containers/)
- [Cloud & Linux Fundamentals](../25-cloud-linux/)

## What you will be able to do

- Schedule, share, and autoscale GPUs on Kubernetes (device plugin, MIG, time-slicing)
- Run queued, gang-scheduled batch and distributed training (Kueue, Kubeflow Trainer, KubeRay)
- Serve models with autoscaling and canary rollouts (KServe, vLLM)
- Operate a shared GPU cluster with storage, secrets, and GPU-aware observability

## Lessons

| # | Lesson |
|---|---|
| 01 | [Kubernetes Fundamentals for ML](01-kubernetes-fundamentals-for-ml.md) |
| 02 | [GPUs on Kubernetes](02-gpus-on-kubernetes.md) |
| 03 | [Scheduling and Autoscaling](03-scheduling-and-autoscaling.md) |
| 04 | [Batch Training and Queues](04-batch-training-and-queues.md) |
| 05 | [Distributed Training](05-distributed-training.md) |
| 06 | [Serving Models](06-serving-models.md) |
| 07 | [Storage, Data, and Observability](07-storage-data-and-observability.md) |
| 08 | [Project: Train and Serve on Kubernetes](08-project-train-and-serve-on-k8s.md) |

## Homework

Practice tasks for every lesson are collected in [homework.md](homework.md). Do them in order and keep your answers in your own repo. Learning in public helps: post what you built and what you learned.

## Navigation

← Previous: [Docker & Containers for ML](../26-docker-containers/) · [All courses](../README.md) · Next: [AWS for ML Engineers](../28-aws-for-ml/) →
