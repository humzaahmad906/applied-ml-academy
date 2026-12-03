# Projects

Each project is a full build that pulls lessons from several courses together. Pick one after you finish the courses it uses. Zoomcamp style: a midterm-sized project first, then a capstone.

| Project | Topic | Time | Level |
|---|---|---|---|
| [How to build your own ChatGPT](#build-your-own-chatgpt) | LLMs | ~22 h | Advanced |
| [How to build a “chat with your PDFs” assistant](#chat-with-your-documents) | RAG | ~12 h | Intermediate |
| [How to build an AI document reader](#ai-document-reader) | Document AI | ~14 h | Intermediate |
| [How to build an autonomous car's vision system](#self-driving-vision) | Vision | ~16 h | Advanced |
| [How to build your own AI image generator](#ai-image-generator) | Generative | ~10 h | Advanced |
| [How to fine-tune Llama on your own data](#fine-tune-your-own-llama) | LLMs | ~12 h | Intermediate |
| [How to build a semantic search engine](#semantic-search-engine) | Search | ~10 h | Intermediate |
| [How to build a fraud detection system](#fraud-detection-system) | Classic ML | ~12 h | Intermediate |
| [How to forecast demand like a retailer](#demand-forecaster) | Time Series | ~10 h | Intermediate |
| [How to build a Netflix-style recommender](#netflix-style-recommender) | RecSys | ~10 h | Intermediate |
| [How to ship a model to production](#ship-model-to-production) | MLOps | ~12 h | Intermediate |
| [How to teach an AI to play games](#game-playing-ai) | RL | ~9 h | Intermediate |
| [How to hack (and defend) an AI chatbot](#hack-and-defend-llms) | Security | ~8 h | Intermediate |
| [Build and evaluate your own AI agent](#build-your-own-agent) | Agents | ~30 h | Advanced |

<a id="build-your-own-chatgpt"></a>
## How to build your own ChatGPT

The full pipeline behind every chat assistant — tokenizer, transformer, pretraining, SFT, preference tuning, and serving — on hardware you actually have.

**What you will have at the end:** A small language model you pretrained, instruction-tuned, aligned with DPO, and serve behind a chat API.

**Steps:**

1. [01 — Tokenization](../22-language-modeling/01-tokenization.md): Every model starts here: turn text into tokens with BPE.
2. [04 — The Transformer Architecture](../19-nlp-with-transformers/04-transformer-architecture.md): The decoder architecture you are about to train, derived piece by piece.
3. [18 — Lab 2: Transformer From Scratch](../19-nlp-with-transformers/18-lab-transformer-from-scratch.md): Build and train a tiny decoder LM in a Colab — your base model.
4. [05 — Pretraining: Objectives, Data, and Compute](../19-nlp-with-transformers/05-pretraining.md): What pretraining data, objectives, and compute actually look like.
5. [07 — Post-Training: Turning a Base Model into an Assistant](../19-nlp-with-transformers/07-post-training.md): How a base model becomes an assistant: SFT, RLHF, DPO.
6. [02 — Data Preparation: The Part That Actually Decides Your Result](../21-fine-tuning-llms/02-data-preparation.md): Chat templates and instruction data — the part that decides your result.
7. [04 — The Training Run: A Real SFT Loop](../21-fine-tuning-llms/04-the-training-run.md): A real SFT run with TRL, end to end.
8. [05 — Preference Tuning: Beyond SFT with DPO](../21-fine-tuning-llms/05-preference-tuning.md): DPO: make it helpful, not just fluent.
9. [20 — Lab 4: SFT then DPO on a Small Model](../19-nlp-with-transformers/20-lab-sft-dpo.md): Do it in a Colab: SFT then DPO on a small model.
10. [09 — Inference: Serving the Model Cheaply](../22-language-modeling/09-inference.md): KV cache, batching, quantization — serve it cheaply.
11. [Lab 7 — Capstone: Serve a Local RAG Agent Behind an API](../20-vlm-guide/16_lab_capstone.md): Put the model behind an API with streaming responses.

**Capstone task:** Ship a working chat assistant: a small model you pretrained on TinyStories-scale data, SFT-tuned on instructions, DPO-aligned, quantized, and served behind a streaming chat API with a simple web UI. Deliverables: repo, eval report (before/after each stage), demo video.

<a id="chat-with-your-documents"></a>
## How to build a “chat with your PDFs” assistant

RAG is the most-shipped LLM pattern in industry. Build one that actually answers from your documents — and prove it with an eval harness.

**What you will have at the end:** A grounded question-answering assistant over your own documents, with retrieval, reranking, and an eval harness.

**Steps:**

1. [Retrieval-Augmented Generation (RAG)](../20-vlm-guide/05_rag.md): The full RAG pattern: chunking, embeddings, retrieval, and its failure modes.
2. [09 — RAG and Agents: Grounding Models in the World](../19-nlp-with-transformers/09-rag-agents.md): Sparse vs dense retrieval, reranking, and context assembly done right.
3. [Lab 5 — Build a RAG Pipeline End to End](../20-vlm-guide/14_lab_rag.md): Build the pipeline end to end in a Colab.
4. [21 — Lab 5: RAG with a Real Eval Harness](../19-nlp-with-transformers/21-lab-rag-eval.md): Add the part most people skip: golden set, hit@k, judged faithfulness, regression gate.
5. [10 — Evaluation: The Skill That Gets You Hired](../19-nlp-with-transformers/10-evaluation.md): How to measure an LLM product so improvements are real.
6. [07 — Serving an ML Model Behind an Endpoint](../04-apis-web-services/07-serving-an-ml-model.md): Wrap it in an API your app can call.
7. [Lab 7 — Capstone: Serve a Local RAG Agent Behind an API](../20-vlm-guide/16_lab_capstone.md): Serve the full RAG agent behind an endpoint.

**Capstone task:** A document assistant over a real corpus (your notes, a product's docs, or contracts): hybrid retrieval + reranker + grounded generation with citations, a 20-question golden set with regression gate, and one documented failure mode you found and fixed.

<a id="ai-document-reader"></a>
## How to build an AI document reader

Document AI runs back offices everywhere: invoices, receipts, contracts, forms. Build the extraction pipeline companies pay real money for.

**What you will have at the end:** A pipeline that turns invoices or contracts into clean, validated JSON — classification, extraction, and QA.

**Steps:**

1. [06 — Transfer Learning: The Applied-NLP Workhorse](../19-nlp-with-transformers/06-transfer-learning-tasks.md): Classification and NER with encoders — the workhorse of extraction.
2. [19 — Lab 3: Fine-Tune an Encoder (the production workhorse)](../19-nlp-with-transformers/19-lab-finetune-encoder.md): Fine-tune an encoder for classification and NER in a Colab.
3. [05 — Training and Transfer Learning](../15-computer-vision/05-training-and-transfer-learning.md): Transfer learning on images, for the scanned-document side.
4. [14 — Multimodality: When the Model Also Sees and Hears](../19-nlp-with-transformers/14-multimodality.md): OCR-free document understanding and where VLMs fit.
5. [Vision-Language Models (VLMs / Multimodal LLMs)](../20-vlm-guide/04_vlms.md): How vision-language models read documents end to end.
6. [07 — Serving an ML Model Behind an Endpoint](../04-apis-web-services/07-serving-an-ml-model.md): Serve the pipeline as an API with validation.
7. [10 — Evaluation: The Skill That Gets You Hired](../19-nlp-with-transformers/10-evaluation.md): Field-level accuracy, error escapes, and when to route to a human.

**Capstone task:** An invoice/receipt reader: document-type classifier, field extraction (vendor, date, totals, line items) via fine-tuned NER or a small VLM, schema validation with deterministic checks, and an eval report of field-level F1 plus measured error-escape rate.

<a id="self-driving-vision"></a>
## How to build an autonomous car's vision system

Perception is the eyes of every autonomous system. Build the stack that finds lanes, cars, and pedestrians — and knows how far away they are.

**What you will have at the end:** A driving-scene perception stack: detection, segmentation, depth, and motion on real dashcam data.

**Steps:**

1. [03 — Building a CNN](../15-computer-vision/03-building-a-cnn.md): The conv backbone everything else sits on.
2. [05 — Training and Transfer Learning](../15-computer-vision/05-training-and-transfer-learning.md): Train it properly: augmentation and pretrained backbones.
3. [06 — Detection and Segmentation](../15-computer-vision/06-detection-and-segmentation.md): Boxes, IoU, NMS, and per-pixel masks — the core of perception.
4. [10 — Video Understanding](../15-computer-vision/10-video-understanding.md): Video is the real input: temporal models and the compute reality.
5. [14 — 3D Vision](../15-computer-vision/14-3d-vision.md): Depth and 3D: from monocular depth to point clouds.
6. [09 — Visualizing and Attacking CNNs](../15-computer-vision/09-visualizing-and-attacking-cnns.md): Adversarial examples and why safety-critical vision must care.
7. [16 — Scale and Frontier](../15-computer-vision/16-scale-and-frontier.md): Training at scale and the world-model frontier.

**Capstone task:** A perception demo on a public driving dataset (BDD100K/KITTI subset): detect vehicles and pedestrians, segment the road, estimate monocular depth, and overlay everything on video — with a written failure analysis (night, rain, occlusion) and honest metrics per class.

<a id="ai-image-generator"></a>
## How to build your own AI image generator

From the ELBO to Stable Diffusion: understand exactly how images come out of noise, then tune a generator to your own style.

**What you will have at the end:** A custom image generator: diffusion from first principles, then a style-tuned model you can prompt.

**Steps:**

1. [12 — Generative Models: VAEs and GANs](../15-computer-vision/12-generative-models-vae-gan.md): VAEs and GANs first — the ideas diffusion builds on.
2. [13 — Diffusion Models](../15-computer-vision/13-diffusion-models.md): Denoising, latent diffusion, and classifier-free guidance.
3. [15 — Vision and Language](../15-computer-vision/15-vision-and-language.md): CLIP: how text steers image generation.
4. [07 — Vision Transformers](../15-computer-vision/07-vision-transformers.md): The backbone modern generators are moving to.
5. [03 — LoRA and QLoRA: Fine-Tuning on One GPU](../21-fine-tuning-llms/03-lora-and-qlora.md): LoRA — the same trick that fine-tunes image models cheaply.

**Capstone task:** Train a tiny diffusion model on a small dataset from scratch (MNIST/CIFAR-scale) to prove the mechanics, then LoRA-tune an open Stable Diffusion checkpoint to a consistent custom style and ship a prompt-to-image demo with a short model card.

<a id="fine-tune-your-own-llama"></a>
## How to fine-tune Llama on your own data

The most-requested LLM skill in job posts: take an open model, teach it your domain, prove it improved, and serve it.

**What you will have at the end:** An open model adapted to your domain with LoRA, honestly evaluated, and served with vLLM.

**Steps:**

1. [01 — When to Fine-Tune (and When Not To)](../21-fine-tuning-llms/01-when-to-fine-tune.md): First decide: fine-tune vs prompt vs RAG.
2. [02 — Data Preparation: The Part That Actually Decides Your Result](../21-fine-tuning-llms/02-data-preparation.md): Formats, chat templates, and data quality.
3. [03 — LoRA and QLoRA: Fine-Tuning on One GPU](../21-fine-tuning-llms/03-lora-and-qlora.md): The memory math that fits a 7B model on one GPU.
4. [04 — The Training Run: A Real SFT Loop](../21-fine-tuning-llms/04-the-training-run.md): Run real SFT with TRL and read the curves.
5. [05 — Preference Tuning: Beyond SFT with DPO](../21-fine-tuning-llms/05-preference-tuning.md): DPO when SFT is not enough.
6. [06 — Evaluation: Did It Actually Improve?](../21-fine-tuning-llms/06-evaluation.md): Prove the improvement — task evals and regression vs base.
7. [07 — Serving, Quantization, and an End-to-End Project](../21-fine-tuning-llms/07-serving-and-project.md): Merge or keep the adapter, quantize with a parity check, serve on vLLM.

**Capstone task:** Pick a real domain (support replies, legal summaries, your codebase's style), build a 1-5k example dataset, LoRA-tune an open 3-8B model, beat the base model on a task eval you designed, and serve it on vLLM with the adapter hot-swappable.

<a id="semantic-search-engine"></a>
## How to build a semantic search engine

Search that understands meaning, not just keywords. The same stack behind modern site search, e-commerce discovery, and every RAG system.

**What you will have at the end:** A hybrid search engine — embeddings + keywords + reranking — with measured relevance.

**Steps:**

1. [02 — Word Vectors: The Representation That Started It All](../19-nlp-with-transformers/02-word-vectors.md): Embeddings: how meaning becomes geometry.
2. [06 — Transfer Learning: The Applied-NLP Workhorse](../19-nlp-with-transformers/06-transfer-learning-tasks.md): Bi-encoders vs cross-encoders — retrieval vs reranking.
3. [17 — Lab 1: Embeddings and Tokenizers](../19-nlp-with-transformers/17-lab-embeddings-tokenizers.md): Train embeddings yourself to demystify them.
4. [Module 06 — Retrieval & RAG Systems](../32-ml-system-design/06_retrieval_and_rag_systems.md): Retrieval as a production system: indexes, hybrid search, latency.
5. [21 — Lab 5: RAG with a Real Eval Harness](../19-nlp-with-transformers/21-lab-rag-eval.md): Measure it: hit@k, MRR, and a regression harness.

**Capstone task:** A search engine over 10k+ real documents (Wikipedia subset, product catalog, or your docs): BM25 + dense retrieval + cross-encoder reranking, evaluated on a 50-query golden set with hit@k/MRR, plus an A/B comparison table of lexical vs hybrid vs reranked.

<a id="fraud-detection-system"></a>
## How to build a fraud detection system

Fraud is where classic ML still earns its keep: extreme class imbalance, adversaries, and real dollars on every threshold decision.

**What you will have at the end:** A transaction-fraud model with a threshold policy, cost analysis, and monitoring plan.

**Steps:**

1. [02 — Data Splits and Leakage](../12-ml-foundations/02-data-splits-and-leakage.md): Leakage is the #1 way fraud models lie to you.
2. [02b — Feature Engineering](../12-ml-foundations/02b-feature-engineering.md): Behavioral features are the model — engineer them.
3. [04 — Decision Trees and Ensembles](../12-ml-foundations/04-trees-and-ensembles.md): Gradient-boosted trees: still the fraud workhorse.
4. [05b — Regression Metrics and Class Imbalance](../12-ml-foundations/05b-regression-metrics-and-class-imbalance.md): 1-in-1000 positives changes everything about evaluation.
5. [05 — Evaluation Metrics](../12-ml-foundations/05-evaluation-metrics.md): Precision/recall tradeoffs as business decisions.
6. [Module 08 — Classic ML Systems: Recommendations, Search, Fraud](../32-ml-system-design/08_classic_ml_systems_recsys_search_fraud.md): Fraud as a production system: features, latency, feedback loops.
7. [01 — Beginner Guide: Foundations and Your First Production Model](../31-mlops/01-beginner-guide.md): Ship it: monitoring, retraining, and drift.

**Capstone task:** A fraud detector on a public transactions dataset (IEEE-CIS or PaySim): engineered behavioral features, gradient-boosted model, PR-AUC evaluation, a threshold chosen from an explicit cost matrix, and a one-page monitoring plan (drift signals, retrain triggers).

<a id="demand-forecaster"></a>
## How to forecast demand like a retailer

Every retailer, airline, and grid operator runs on forecasts. Learn the methods that win in practice — and the backtesting discipline that keeps them honest.

**What you will have at the end:** A backtested demand forecaster for thousands of products, with honest error bars.

**Steps:**

1. [01 — Time Series Fundamentals](../16-time-series-forecasting/01-time-series-fundamentals.md): Trend, seasonality, and why time breaks normal ML habits.
2. [06b — Datetime and Time Series](../10-pandas-analysis/06b-datetime-and-timeseries.md): The pandas machinery for time-indexed data.
3. [02 — Classical Methods](../16-time-series-forecasting/02-classical-methods.md): Baselines that are embarrassingly hard to beat.
4. [03 — Feature Engineering for Time Series](../16-time-series-forecasting/03-feature-engineering-for-time-series.md): Lags, windows, and calendar features.
5. [04 — Machine Learning for Forecasting](../16-time-series-forecasting/04-ml-for-forecasting.md): Gradient boosting across thousands of series.
6. [06 — Evaluation and Backtesting](../16-time-series-forecasting/06-evaluation-and-backtesting.md): Backtesting without fooling yourself.
7. [07 — Project: Forecasting Retail Demand](../16-time-series-forecasting/07-project.md): The full retail-demand project.

**Capstone task:** Forecast daily demand on a public retail dataset (M5/Favorita subset): classical baseline, feature-based GBM, rolling-origin backtest comparing both, and a short write-up on where the ML model wins, where it loses, and what that costs in stockouts.

<a id="netflix-style-recommender"></a>
## How to build a Netflix-style recommender

Recommenders drive most of what you watch, buy, and read. Build the two-stage architecture the big platforms actually use.

**What you will have at the end:** A two-stage recommender — candidate retrieval plus ranking — on real ratings data.

**Steps:**

1. [07b — Unsupervised Learning and k-NN](../12-ml-foundations/07b-unsupervised-and-knn.md): Similarity and neighbors — the seed of collaborative filtering.
2. [02 — Word Vectors: The Representation That Started It All](../19-nlp-with-transformers/02-word-vectors.md): Embeddings: items as vectors (the same math as word2vec).
3. [Module 08 — Classic ML Systems: Recommendations, Search, Fraud](../32-ml-system-design/08_classic_ml_systems_recsys_search_fraud.md): The two-stage retrieval + ranking architecture.
4. [Module 02 — Data Engineering & Feature Platforms](../32-ml-system-design/02_data_engineering_and_feature_platforms.md): Features and training data without leakage.
5. [02 — Designing an A/B Test](../17-experimentation-causal/02-designing-an-ab-test.md): The only metric that counts is the online one.

**Capstone task:** A MovieLens recommender: matrix-factorization or item2vec embeddings for candidate retrieval, a GBM ranker with user/item features on top, offline recall@k and NDCG, and a written A/B test design for how you would ship and measure it.

<a id="ship-model-to-production"></a>
## How to ship a model to production

A model in a notebook earns nothing. Learn the serving, packaging, and monitoring loop that turns models into products that survive contact with users.

**What you will have at the end:** A containerized model API with CI/CD, monitoring, and a canary rollout — the full production loop.

**Steps:**

1. [07 — Serving an ML Model Behind an Endpoint](../04-apis-web-services/07-serving-an-ml-model.md): Put the model behind a real endpoint.
2. [06 — Packaging an ML Model](../26-docker-containers/06-packaging-an-ml-model.md): Package it so it runs anywhere.
3. [11 — CI/CD with GitHub Actions](../03-software-engineering-practices/11-ci-cd-github-actions.md): Tests and deploys on every push.
4. [01 — Beginner Guide: Foundations and Your First Production Model](../31-mlops/01-beginner-guide.md): The production loop: versioning, monitoring, retraining.
5. [06 — Serving Models](../27-kubernetes-for-ml/06-serving-models.md): Scale it: autoscaling GPU inference and canary rollouts.
6. [06g — Shadow Deployments and Progressive Delivery](../31-mlops/06g-shadow-and-progressive-delivery.md): Shadow deploys and progressive delivery.

**Capstone task:** Take any model you've built in another track and ship it: FastAPI service, Docker image, GitHub Actions CI/CD, latency/error dashboards, and a documented canary rollout with an explicit rollback trigger. The repo is the certificate.

<a id="game-playing-ai"></a>
## How to teach an AI to play games

Reinforcement learning from the Bellman equation to PPO — the same algorithm family that tunes ChatGPT — taught by making an agent win games.

**What you will have at the end:** An agent trained from scratch with DQN and PPO that beats a game you gave it.

**Steps:**

1. [01 — The RL Problem](../18-reinforcement-learning/01-the-rl-problem.md): States, actions, rewards — the loop everything shares.
2. [02 — Value Functions and the Bellman Equation](../18-reinforcement-learning/02-value-functions-and-bellman.md): The equation under every RL method.
3. [03 — Q-Learning and DQN](../18-reinforcement-learning/03-q-learning-and-dqn.md): Your first deep agent.
4. [04 — Policy Gradients](../18-reinforcement-learning/04-policy-gradients.md): Learn the policy directly.
5. [05 — Actor-Critic and PPO](../18-reinforcement-learning/05-actor-critic-and-ppo.md): PPO — the industry default.
6. [07 — Project: Train an Agent from Scratch](../18-reinforcement-learning/07-project.md): Train an agent from scratch, end to end.

**Capstone task:** Train agents on two Gymnasium environments (one discrete, one continuous): DQN on the first, PPO on both, learning-curve plots with seeds, and a comparison write-up of sample efficiency and stability — plus a short section connecting PPO to how LLMs get aligned.

<a id="hack-and-defend-llms"></a>
## How to hack (and defend) an AI chatbot

Prompt injection is the new SQL injection. Learn to break LLM apps the way attackers do — then build the defenses that actually hold.

**What you will have at the end:** A red-team report on a real LLM app plus the layered guardrail stack that stops your own attacks.

**Steps:**

1. [01 — The AI Threat Landscape](../23-ai-security/01-the-ai-threat-landscape.md): The attack surface map: OWASP LLM Top 10.
2. [02 — Prompt Injection](../23-ai-security/02-prompt-injection.md): The unsolved vulnerability every LLM app has.
3. [03 — Jailbreaks and Model Abuse](../23-ai-security/03-jailbreaks-and-model-abuse.md): Jailbreaks vs injection, and the abuse taxonomy.
4. [05 — Guardrails and Defenses](../23-ai-security/05-guardrails-and-defenses.md): Layered defenses and when they fail.
5. [06 — Securing Agents and Tools](../23-ai-security/06-securing-agents-and-tools.md): Least privilege for agents and tools.
6. [07 — Red-Teaming and Governance](../23-ai-security/07-red-teaming-and-governance.md): Red-team like a professional: PyRIT, garak, and reporting.

**Capstone task:** Take an LLM app (build a tiny one or use an open example): red-team it for direct and indirect prompt injection, jailbreaks, and data leakage; then add a layered guardrail stack (input/output filters, least-privilege tools) and re-run your attacks to prove what now holds. Deliver the red-team report with reproductions and a before/after defense summary.

<a id="build-your-own-agent"></a>
## Build and evaluate your own AI agent

Build an agent for a real task you care about, then prove it works with your own benchmark. This is the final project of Stanford CS 329Z, adapted.

**What you will have at the end:** a working agent, a small benchmark of your own tasks with verifiers, and a report with honest numbers.

**Steps:**

1. [What an AI agent is](../24-agentic-ai-engineering/01-what-agents-are.md): decide if your task needs an agent or a workflow.
2. [Tool use and MCP](../24-agentic-ai-engineering/04-tool-use-and-mcp.md): design a small, well-described tool set.
3. [Retrieval for agents](../24-agentic-ai-engineering/03-rag-for-agents.md): add search over your data if the task needs it.
4. [Design patterns and context](../24-agentic-ai-engineering/06-design-patterns-and-context.md): pick your patterns and a context strategy.
5. [Lab 1: build an agent harness](../24-agentic-ai-engineering/18-lab-build-an-agent-harness.md): build the loop yourself, with limits and error handling.
6. [Memory](../24-agentic-ai-engineering/07-memory.md): add memory only if sessions need it.
7. [Lab 2: build an eval task](../24-agentic-ai-engineering/19-lab-build-an-eval-task.md): write 10 to 20 tasks with verifiers in the Harbor format.
8. [Graders and pass@k](../24-agentic-ai-engineering/14-graders-and-pass-k.md): score each version and report pass@k and pass^k.
9. [Optimization](../24-agentic-ai-engineering/09-optimization.md): improve one part (prompts or tools) and measure again.
10. [Safety](../24-agentic-ai-engineering/15-safety.md): threat-model it and test one prompt-injection attack.

**Capstone task:** Ship an agent that does one real job (for example triaging your GitHub issues, or answering questions over your team's docs). Deliverables: the repo, a benchmark of at least 10 verified tasks, results for a simple baseline and your agent with pass@k and pass^k over at least 5 trials, one prompt-injection test with the defense you added, and a 5-minute demo video.

