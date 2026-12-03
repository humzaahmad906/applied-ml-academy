<p align="center">
  <img width="100%" src="images/banner.svg" alt="AWS for ML Engineers cover">
</p>

<h1 align="center">AWS for ML Engineers</h1>

<p align="center">Amazon Web Services from first principles to building and shipping ML systems, IAM, compute, storage, containers, SageMaker AI, and Bedrock.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-28-ff9900?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-21-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [AWS Overview, Console, and CLI](01-aws-overview.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Cloud & Infrastructure |
| Time | About 34 hours, self-paced |
| Level | Beginner to Advanced |

## About the course

Amazon Web Services from first principles to building and shipping ML systems, IAM, compute, storage, containers, SageMaker AI, and Bedrock.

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

- Navigate AWS core services (IAM, EC2, S3, VPC) confidently
- Train and deploy models with Amazon SageMaker AI
- Serve models with real-time, serverless, and batch inference
- Architect a production ML system on AWS end to end

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 28.1 [AWS Overview, Console, and CLI](01-aws-overview.md) - Amazon Web Services is the substrate almost every production ML system now runs on.
- 28.2 [IAM and Security Foundations](02-iam-and-security.md) - Identity and Access Management is the service that decides who can do what in your account, and it is the single most common cause of "it works on my laptop but fails...
- 28.3 [Compute: EC2 for ML](03-compute-ec2.md) - Elastic Compute Cloud is raw virtual servers you rent by the second.
- 28.4 [Storage: S3 (and EBS)](04-storage-s3.md) - Data is the input, the output, and the memory of every ML system, and on AWS the default home for data is Amazon S3.
- 28.5 [Networking: VPC Basics](05-networking-vpc.md) - Networking is the module ML engineers most want to skip and most often get burned by.
- 28.6 [Containers: ECR, ECS, EKS, Fargate](06-containers-ecs-eks.md) - Containers are how modern ML code travels reproducibly from a laptop to training clusters to production endpoints.
- 28.7 [Serverless: Lambda and API Gateway](07-serverless-lambda.md) - Serverless compute runs your code only when something triggers it, scales automatically, and bills to the millisecond with nothing to manage in between.
- 28.8 [Data Services](08-data-services.md) - Models are only as good as the data plumbing behind them.
- 28.8b [Vector Search](08b-vector-search.md) - Retrieval-augmented generation (RAG) is only as good as its retrieval step.
- 28.9 [SageMaker AI: Training and Experiments](09-sagemaker-training.md) - Amazon SageMaker AI is the managed ML platform at the center of most AWS ML systems.
- 28.10 [SageMaker AI: Real-Time and Serverless Inference](10-sagemaker-inference.md) - Training produces an artifact; inference turns it into value.
- 28.11 [Pipelines, Batch, and Orchestration](11-pipelines-and-batch.md) - A model you trained by hand in a notebook is a liability: no one can reproduce it, retrain it on fresh data, or trust that what is in production matches what was...
- 28.12 [Building an End-to-End ML System on AWS](12-end-to-end-ml-system.md) - Every prior topic was a component.
- 28.12b [Terraform for AWS](12b-terraform-for-aws.md) - Lesson 12 built the whole ML platform as code with the CDK and CloudFormation, the AWS-native path.
- 28.13 [Cost, Monitoring, and the Well-Architected Mindset](13-cost-monitoring-mastery.md) - The difference between an ML engineer who can train a model and one who can *own* a system in production is operational maturity: seeing what the system is doing,...
- 28.14 [Bedrock: Generative AI and Foundation Models](14-bedrock-generative-ai.md) - Everything before this module served *your* models, models you trained, registered, and deployed.
- 28.15 [Secrets and Keys: Secrets Manager, KMS, Parameter Store](15-secrets-and-keys.md) - Module 02 established that credentials never belong in code and data should be encrypted at rest.
- 28.16 [Observability for ML: CloudWatch, Logs, X-Ray](16-observability-ml.md) - An ML system in production fails in ways a demo never shows: a GPU endpoint that quietly drops to 5% utilization while you pay for the whole instance, a Bedrock...
- 28.17 [Messaging and Streaming for ML Data](17-messaging-and-streaming.md) - The earlier modules mentioned queues and streams in passing, SQS buffering inference requests, EventBridge scheduling retraining, but an ML system lives or dies on...
- 28.18 [SageMaker Feature Store, Model Registry, and Model Monitor](18-feature-store-registry-monitor.md) - Three SageMaker components appeared briefly across earlier modules, the feature store in the data chapter, the registry and monitor in the pipelines chapter, because...
- 28.18b [GPU Capacity and Resilience](18b-gpu-capacity-and-resilience.md) - Two problems bite teams the moment they move ML from a demo to a business: you cannot get the GPUs, and when a Region has a bad day your model stops serving.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../27-kubernetes-for-ml/">← Kubernetes for ML</a> · <a href="../README.md">All courses</a> · <a href="../29-azure-for-ml/">Azure for ML Engineers →</a></p>
