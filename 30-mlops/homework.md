# Homework: Module 30, MLOps Engineer

One block per lesson. Read the lesson first, then do the task.

## 02. Medium Guide: Productionizing the ML Workflow — Part 1 of 2: Feature Pipelines, Feast, Orchestration, Registry, and CI/CD/CT

Lesson: [02-medium-guide.md](02-medium-guide.md)

Connect your tier-1 project into a minimal production-grade spine: wrap your feature transforms as pure functions with an explicit `as_of` timestamp parameter; generate point-in-time-correct training data via Feast; train inside a Prefect or Airflow flow with at least 3 tasks and retry logic; register the resulting model in MLflow and assign it the `@challenger` alias; and add a GitHub Actions CI job that runs unit tests, data tests, and at least two model-behavior tests on every push. Document the full flow with a Mermaid architecture diagram in your README.

## 03. Advanced Guide: Scaling, Distributed Training, and Production Serving — Part 1 of 2: GPU Operations, Distributed Training, and Kubernetes

Lesson: [03-advanced-guide.md](03-advanced-guide.md)

Train a small Transformer (~50M parameters) on the [Tiny Stories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) using DDP across two GPUs with BF16 mixed precision. Profile one training epoch with the PyTorch Profiler and identify your single biggest time sink (compute, data loading, or NCCL communication). Then containerize the training script and run it as a Kubernetes Job manifest on a local kind cluster, requesting one GPU per worker and injecting the MLflow tracking URI via a Kubernetes Secret.

## 04. Next Steps: Specialization Beyond the Foundations — Part 1 of 2: Cloud ML Platforms and LLMOps

Lesson: [04-next-steps.md](04-next-steps.md)

Port one of your existing projects to a managed cloud ML platform of your choice (SageMaker, Vertex AI, Azure ML, or Databricks). Use the platform's native training jobs, model registry, and a live endpoint — do not replicate your local setup on cloud VMs. Then, separately, build a minimal RAG application over a small document corpus (at least 10K documents): implement hybrid search combining BM25 and vector retrieval, add a reranker, and write a lightweight eval harness that measures context relevance and answer faithfulness against a 20-query labeled set using LLM-as-judge. Document the per-layer latency and cost for both the platform port and the RAG eval run.

## 04b. Next Steps: Specialization Beyond the Foundations — Part 2 of 2: Vector DBs, Monitoring, Governance, and System Design

Lesson: [04b-next-steps.md](04b-next-steps.md)

Pick a vector database you have not used before — Qdrant is a good default. Ingest 500K+ documents from a public corpus (Wikipedia abstracts or any Hugging Face text dataset work well). Implement hybrid search combining BM25 keyword retrieval with HNSW ANN retrieval, add a cross-encoder reranker (BGE-Reranker or Cohere Rerank), and measure recall@10 against a hand-labeled 50-query set. Record per-tier latency and the quality delta from adding the reranker. As a governance companion exercise, draft an EU AI Act evidence pack skeleton for any existing project in your portfolio — one-page model card, eval report summary, data provenance note, and a one-page risk assessment — even if the project does not technically qualify as high-risk under the Act.

## 06f. Prompt Management and LLM Evaluation Pipelines

Lesson: [06f-prompt-management-and-llm-evals.md](06f-prompt-management-and-llm-evals.md)

1. Move a hardcoded prompt from one of your projects into Langfuse (or MLflow 3's Prompt Registry). Fetch it at runtime by `production` label with a bundled fallback. Change it, promote the new version by moving the label, then roll back.
2. Build a 30-case promptfoo suite seeded from real traces for that prompt. Mix deterministic assertions (`is-json`, `cost`, `latency`) with `llm-rubric`. Wire `promptfoo eval` into a GitHub Action that fails the PR on a pass-rate regression.
3. Write a pointwise judge prompt with a decomposed rubric. Hand-label 50 outputs, compute Cohen's kappa between your judge and your labels, and iterate the rubric until agreement is acceptable. Then flip it to pairwise and measure position bias by running each pair in both orders.
4. Instrument your LLM calls with OpenTelemetry `gen_ai.*` attributes (or via Langfuse/LangSmith). Build a dashboard of token cost per prompt version, and confirm every trace carries the version that produced it.

---

## 06g. Shadow Deployments and Progressive Delivery

Lesson: [06g-shadow-and-progressive-delivery.md](06g-shadow-and-progressive-delivery.md)

1. Take a tier-2 model and stand up a v2 candidate in shadow using Istio `mirrorPercentage`. Confirm the shadow's response is discarded and its latency never touches the user path. Deliberately add a side effect (a DB write) to the shadow service and observe the double-execution, then fix it to read-only.
2. Build the comparison pipeline: log champion and candidate predictions keyed by correlation ID, then compute prediction agreement, confidence-gap on disagreements, and KL divergence of the score distributions. Introduce a training-serving skew (drop a feature in the online store) and confirm the pipeline flags it.
3. Configure an Argo Rollouts (or Flagger) canary with a two-step weight ladder gated on a Prometheus `AnalysisTemplate` that checks both success rate and P95 latency. Break the candidate's latency and confirm the rollout aborts and rolls back automatically.
4. Add a model-quality proxy to the SLO gate (prediction-distribution drift vs the stable version). Explain in writing why this gate still cannot certify accuracy, and sketch the delayed-label join that eventually can.

---

## 07b. The ML / AI Platform Architect Track — Part 2 of 2: Stakeholders, Documentation, Org Design, Vendors, Career, and Interviews

Lesson: [07b-ml-architect-track.md](07b-ml-architect-track.md)

Pick a real architectural decision your team has made informally in the last year — a serving stack, a feature store, an LLM provider, an experiment tracker — and write the ADR that should have existed. Use the standard structure from Phase 3: status, decision-makers, context (with the numbers you can find), the decision, at least two alternatives each with honest pros and cons, positive and negative consequences, and a phased implementation plan. Then classify the decision as Type 1 or Type 2 and note whether the process weight actually matched that classification. Keep it to 1–3 pages, commit it to your repo as `ADR-0001`, and share it with one teammate for the "would this orient a new hire six months from now?" test. This is the single highest-leverage habit on the senior-to-architect path, and doing it once before the title is exactly the kind of architecture-shaped work promotion committees look for.

## 08b. The ML / AI Solutions Architect Track — Part 2 of 2: Pre-Sales, Internal and Consultancy SA, Career Paths, and Interviews

Lesson: [08b-ml-solutions-architect.md](08b-ml-solutions-architect.md)

Pick one vertical you have a genuine edge in (or the one whose deal flow you find most attractive) and build a single reference architecture for a recurring problem in it — for example, "RAG over enterprise documents for a regulated bank." Write the full one-pager: a one-sentence problem statement, the context in which it applies (and where it doesn't), a C4 Container-level diagram, each component choice with one sentence of *why*, two variants (K8s-experienced team vs. managed-only), a rough cost model parameterized by document volume and query rate, the top three failure modes with how you'd detect each, and the vertical-specific compliance notes (e.g., SR 11-7 model documentation, data residency). Then run a mock discovery conversation against it out loud — play the customer, ask yourself the six qualification questions (pain, who decides, who controls budget, timeline, criteria for "yes," executive sponsor), and note every place your reference architecture assumes a context the customer didn't actually confirm. Those gaps are exactly what separates a template from advice.

## 09. Use Cases and Mental Models: How MLOps and ML SAs Actually Think — Part 1 of 3: The Bank GenAI Assistant & The Drifting Recommender

Lesson: [09-use-cases-and-mental-models.md](09-use-cases-and-mental-models.md)

Take Scenario 2 (the drifting recommender) and, using only the two-paragraph situation and the "What You're Not Told" list, build your own hypothesis tree from scratch before reading the chapter's version again. For each leaf node, write the single cheap diagnostic you'd run first and what result would confirm or rule it out. Then diff your tree against the chapter's five-branch version: which branches did you miss, and which diagnostic would you not have thought to run? Add those to a personal "regression debugging" checklist you can reuse on the next unexplained metric drop.

## 09b. Use Cases and Mental Models: How MLOps and ML SAs Actually Think — Part 2 of 3: Healthcare CDS, AI Trailers & Predictive-Maintenance ROI

Lesson: [09b-use-cases-and-mental-models.md](09b-use-cases-and-mental-models.md)

Pick the predictive-maintenance scenario and draw your own version of the value chain (telemetry → model → prediction → alert → dispatch → maintenance action → avoided failure → avoided cost) before rereading the chapter's version. For each arrow, write one concrete way it could leak in a real deployment you know of or can imagine, and one cheap way you'd check whether that specific arrow is intact. Then identify which single leak, if fixed, would most likely move the CFO's P&L — and justify why in two sentences you could say out loud in a meeting.

## 09c. Use Cases and Mental Models: How MLOps and ML SAs Actually Think — Part 3 of 3: Multi-Region LLMs, Quant Alpha Decay, Public-Sector Ethics & the Mental Models

Lesson: [09c-use-cases-and-mental-models.md](09c-use-cases-and-mental-models.md)

Pick one scenario from this chapter and run the discovery conversation out loud. Recruit a friend or colleague to play the executive (CTO, CMO, CFO, CDO) and give them only the two-paragraph "situation" for that scenario — nothing else. Set a 20-minute timer and conduct discovery: your only job is to ask questions, not to propose anything. Have your partner improvise answers. When the timer ends, write your own "What you're not told" list and a single scoped-pilot recommendation from what you learned, then compare against the chapter's version. Score yourself on two things: which discovery questions the chapter asked that you didn't, and whether your scoped pilot was narrower than the executive's original ask. Repeat with a second scenario a week later; the gap between your list and the chapter's should shrink each time.

## 10. Deep Learning Track: CV and NLP Adjustments

Lesson: [10-deep-learning-cv-nlp-track.md](10-deep-learning-cv-nlp-track.md)

Take one small pretrained model — `distilbert-base-uncased` for NLP or a `timm` ResNet-50 for CV — and write the preprocessing-parity test described in the "Preprocessing parity" section. Define a single tokenizer (or `transforms.Compose`) object, pick 10 fixed inputs, and assert that the exact output produced at train time is bit-identical to the output produced by whatever your serving code would call. Then deliberately introduce a realistic skew (change `max_length`, swap bilinear for bicubic interpolation, or drop the `.convert("RGB")` step) and confirm the test fails. Wire the passing version into a `pytest` file so it runs in CI. This one exercise builds the muscle that prevents the most common "works in eval, fails in prod" DL failure.

## 12. Cloud from Basics to ML Expert (DL-Focused) — Part 1a: Cloud Foundations I (A1–A6)

Lesson: [12-cloud-from-basics-to-ml-expert.md](12-cloud-from-basics-to-ml-expert.md)

Take a `/20` VPC and split it into four balanced subnets — write out the CIDR ranges, usable host counts, and which are public vs private. Then draw the packet path for a browser request reaching a database that sits in a private subnet behind a load balancer, naming every hop (DNS → ALB → target → NAT/route → DB) and the one security-group rule that, if wrong, drops the connection.

## 12a. Cloud from Basics to ML Expert (DL-Focused) — Part 1b: Cloud Foundations II (A7–A11)

Lesson: [12a-cloud-from-basics-to-ml-expert.md](12a-cloud-from-basics-to-ml-expert.md)

Pick a training workload you've actually run (or invent one: a 50B-parameter model on 64 GPUs). Write out, in a page: the VPC CIDR and subnet layout, the IAM role with its trust policy and its separate permission policy, where the training data lives at rest vs. in the hot read path, and the encryption and observability stack you'd put around it. Then pick the one "F500 Q" from this part you'd be least comfortable answering out loud in an interview, and go find the answer before moving to Part 2.

## 12b. Cloud from Basics to ML Expert (DL-Focused) — Part 2 of 8: AWS Account Topology, IAM & VPC (Part B, B1–B3)

Lesson: [12b-cloud-from-basics-to-ml-expert.md](12b-cloud-from-basics-to-ml-expert.md)

Sketch a 4-account AWS Organization for a 5-person ML team: Security, Shared Services, ML-Platform (prod), and Sandbox. Write the SCP you'd attach to the Sandbox OU, the IAM role and trust policy that lets GitHub Actions deploy to ML-Platform via OIDC, and the IRSA annotation for a training pod that needs to read from a Workload-account S3 bucket. Then find the one place in your sketch where you were tempted to reach for `*` in a policy statement, and replace it with the least-privilege version.

## 12c. Cloud from Basics to ML Expert (DL-Focused) — Part 3 of 8: EC2, S3 & EKS for ML (Part B, B4–B6)

Lesson: [12c-cloud-from-basics-to-ml-expert.md](12c-cloud-from-basics-to-ml-expert.md)

Take a training job you're familiar with, or invent one — a 13B-parameter model on 8 nodes of 8×H100. Write out the exact EC2 instance type and count, the spot/RI/savings-plan mix and why, the S3 prefix/shard layout for the training data, and the EKS node group + placement group + EFA configuration you'd request. Then identify the single most expensive line item in your design and describe the one change that would cut it the most without hurting throughput.

## 12d. Cloud from Basics to ML Expert (DL-Focused) — Part 4 of 8: SageMaker & Bedrock (Part B, B7–B8)

Lesson: [12d-cloud-from-basics-to-ml-expert.md](12d-cloud-from-basics-to-ml-expert.md)

Take one use case — serving a fine-tuned Llama-3-8B to 50 internal employees — and write three one-paragraph pitches: one for a SageMaker endpoint, one for Bedrock, one for self-hosted vLLM on EKS. Each pitch must include a real cost estimate and a real latency number, not just a qualitative trade-off. Pick a winner, then write the two conditions under which you'd switch to a different option six months later.

## 12e. Cloud from Basics to ML Expert (DL-Focused) — Part 5 of 8: AWS Data Services, Observability & Cost (Part B, B9–B11)

Lesson: [12e-cloud-from-basics-to-ml-expert.md](12e-cloud-from-basics-to-ml-expert.md)

Using the "50 TB batch + 100K events/sec streaming" data-layer question as your prompt, sketch your own AWS service map before checking the chapter's version. Then take a real or hypothetical monthly AWS bill and write the five-step diagnostic you'd run if it jumped 40% overnight — ordered cheapest-to-check first — and the one dashboard you'd build so you never have to run that diagnostic manually again.

## 12f. Cloud from Basics to ML Expert (DL-Focused) — Part 6 of 8: GCP, Azure & Multi-Cloud Reality (Part C)

Lesson: [12f-cloud-from-basics-to-ml-expert.md](12f-cloud-from-basics-to-ml-expert.md)

Take one AWS-specific decision from Part B — the SageMaker vs. Bedrock vs. self-hosted vLLM choice from part 4 — and re-derive it for GCP (Vertex vs. self-hosted on GKE) and for Azure (Azure ML vs. Azure OpenAI vs. self-hosted on AKS). Write down which parts of your AWS reasoning ported over directly and which had to change because of a real platform difference, not just a naming difference.

## 12g. Cloud from Basics to ML Expert (DL-Focused) — Part 7 of 8: DL-Specific Cloud Patterns (Part D)

Lesson: [12g-cloud-from-basics-to-ml-expert.md](12g-cloud-from-basics-to-ml-expert.md)

Take the multi-node training throughput problem (two nodes running at 50% of one-node speed) and write your own four-step diagnostic checklist before reading the chapter's answer. Then apply the same instinct to a hypothetical serving cluster idling at 30% utilization: what's the first metric you'd pull, and what would each possible reading tell you about the root cause?
