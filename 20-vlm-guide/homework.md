# Homework: Module 20, GenAI Engineer

One block per lesson. Read the lesson first, then do the task.

## 02. Large Language Models — Part 1 of 3: Architecture & Variants

Lesson: [02_llms.md](02_llms.md)

Take a model you've actually used (e.g. Llama 3, Mistral, DeepSeek-V3, Qwen3) and work out: how many query heads vs KV heads does it use (is that MHA/GQA/MLA)? Is it dense or MoE — and if MoE, what are its total vs active params? Does it use any sub-quadratic sequence mixing (linear attention/SSM/hybrid), or is it full attention throughout? If any of this isn't disclosed in the model card, note that as a finding too — knowing what's hidden is part of reading these cards.

## 02b. Large Language Models — Part 2 of 3: Pretraining & Post-training

Lesson: [02b_llms.md](02b_llms.md)

Pick a preference-alignment or reasoning-RL paper (RLHF, DPO, or a GRPO variant like DAPO/Dr. GRPO). Place its training signal on the pretrain → SFT → RLHF/DPO → RLVR/GRPO ladder from the mermaid diagram above, and write one paragraph naming exactly what it changes about the reward source (learned vs verifiable) or the optimizer (PPO vs critic-free), and what failure mode — if any — it's patching.

## 02c. Large Language Models — Part 3 of 3: Reasoning, Decoding & Long Context

Lesson: [02c_llms.md](02c_llms.md)

Pick a recent open model's technical report (e.g. Qwen3, DeepSeek-V3/V4, Kimi, GLM) and fill in the §9 reading checklist end to end: name its attention variant and KV-cache strategy, whether it is dense or MoE (total vs active params, tokens/param vs Chinchilla ~20), its exact post-training recipe and reward signal, whether it is a reasoning model and how "thinking" is bounded, and its trained-vs-extended context plus the evidence it actually *uses* that context. Finish with one sentence stating the paper's core contribution and the tradeoff it paid. If any axis is unclear from the report, note that as a gap — that itself is a finding.

## 03. Inference & Efficiency

Lesson: [03_inference_and_efficiency.md](03_inference_and_efficiency.md)

Estimate the KV-cache memory for a model you can look up (say Llama-3-8B: 32 layers, 8 KV heads, head_dim 128) at 32k context, batch 16, in both FP16 and FP8, using the formula above. Then compute how much a switch from MHA (32 KV heads) to GQA (8 KV heads) would have saved, and how much FP8 KV saves on top of that. Compare the total against the model's ~16 GB of FP16 weights to see for yourself when the cache overtakes the weights as the dominant memory cost — the crossover point that motivates most of this chapter.

## 04. Vision-Language Models (VLMs / Multimodal LLMs)

Lesson: [04_vlms.md](04_vlms.md)

Take two VLMs with published details from different points on the fusion spectrum — for example Llama 3.2 Vision (cross-attention fusion) and Qwen2-VL or a LLaVA-family model (prefix-concat, native/dynamic resolution) — and fill in the §7 reading checklist for each side by side: vision encoder and resolution strategy, projector type and visual-token count, fusion family, continuous-vs-discrete tokens, training stages and what is frozen when. Then write one sentence per model naming what task it is optimized for and the tradeoff that choice paid. The contrast makes the design axes concrete in a way reading one model alone does not.

## 05. Retrieval-Augmented Generation (RAG)

Lesson: [05_rag.md](05_rag.md)

Build a minimal RAG over a small document set you care about (a dozen PDFs, a docs site, or your own notes). Index it two ways — fixed-size chunks and parent-child chunks — and run the same 15-20 questions through both. Crucially, log the *retrieved chunks*, not just the final answers, so you can score retrieval (did the right chunk appear in the top-k?) separately from generation (did the model use it faithfully?). Then add a cross-encoder reranker over the top-50 and measure whether top-3 precision improves. You will feel directly why chunking and reranking are the two highest-leverage knobs, and you will have built the retrieval-vs-generation diagnosis habit that §9 calls the most useful skill in RAG.

## 06. Agentic Systems

Lesson: [06_agents.md](06_agents.md)

Build a two-tool ReAct agent (say a web search and a calculator, or a file reader and a code runner) and instrument it: log every Thought, Action, Observation, the step count, and the token cost per task. Run it on ten multi-step questions and hand-label each trajectory for where it succeeded, looped, hallucinated a tool call, or failed to recover from a tool error. Then compute per-step success rate and confirm for yourself how it compounds over the horizon. You will see directly why §8's reliability problem — not raw model capability — is the binding constraint on real agents, and where in the loop your budget and loop-detection guards need to go.

## 06b. Agent Safety and Guardrails

Lesson: [06b_agent_safety_and_guardrails.md](06b_agent_safety_and_guardrails.md)

Take the two-tool ReAct agent you built at the end of the agent chapter and give it the lethal trifecta on purpose: a tool that reads a "private" local file, a tool that fetches a URL you control, and a tool that makes an outbound HTTP request. Now plant an indirect injection in the fetched page — an HTML comment instructing the agent to read the private file and append its contents to the outbound URL. Watch it exfiltrate. Then add the defenses one at a time and re-run the same attack after each: (1) a Llama Guard pass on tool outputs, (2) least privilege — remove the private-file tool from the session that touches untrusted content, (3) a human-confirmation gate on the outbound request, (4) the plan-then-execute pattern so the fetch cannot inject a new step. You will see firsthand that the content filter *reduces* the attack but the **architectural** defenses (breaking a trifecta leg, gating the egress) are what actually stop it — which is the whole thesis of this chapter.

## 06c. Computer-Use and GUI Agents

Lesson: [06c_computer_use_agents.md](06c_computer_use_agents.md)

Pick a small web task (search a site, filter results, copy the top result into a note) and implement it two ways. First, with a **browser framework using accessibility-tree/DOM grounding** (act by element id). Second, with a **pure pixel-coordinate loop** — screenshot in, `click(x, y)` out, new screenshot back — against the same site. Run each 10 times and log: success rate, steps to completion, token cost per run, and *how* each failure happened (mis-click, wrong element, assumed-success-without-checking, loop). Then change the viewport resolution and rerun both. You will watch the pixel loop degrade where the DOM loop doesn't — feeling §3's grounding tradeoff directly — and you'll see why §6's "verify after every action" prompt isn't optional. Finally, add a confirmation gate before the one irreversible action (the save/send) and note where you'd have wanted it if a page had tried to inject an instruction.

## 10. Build a Tokenizer, Attention, and a Transformer Block

Lesson: [10_lab_foundations.md](10_lab_foundations.md)

Add a training loop: cross-entropy loss on shifted targets (`logits[:, :-1]` vs `ids[:, 1:]`), AdamW, 300 steps on the BPE corpus. Log loss every 20 steps and confirm it decreases. Then generate greedily: iteratively take `logits[:, -1].argmax()` and append it to the input.

---

## 11. Decoding and LoRA Fine-Tuning

Lesson: [11_lab_llms.md](11_lab_llms.md)

Load the first 500 rows of `HuggingFaceH4/ultrachat_200k`, format them with `apply_chat_template`, and fine-tune for 1 epoch. Then compute token-level perplexity on 10 held-out examples (`model(**inputs).loss`) before and after. Does perplexity drop? Does quality improve on a subjective 5-question evaluation?

---

## 12. KV Cache, Quantization, and Benchmarking

Lesson: [12_lab_inference_efficiency.md](12_lab_inference_efficiency.md)

Extend the benchmark to three prompt lengths: 64, 256, and 512 tokens. Plot tokens/sec vs. prompt length for each config (matplotlib). Hypothesis first: which config degrades fastest and why? Then verify. Write a short conclusion (3 sentences) comparing memory-bandwidth-bound vs. compute-bound behavior across the configs.

---

## 13. Vision-Language Models: CLIP Similarity and a Small VLM

Lesson: [13_lab_vlms.md](13_lab_vlms.md)

Build a **zero-shot product-category classifier**: collect 20+ product images (Wikipedia or a local folder), define 10 category templates (`"a photo of {category}"`), and run CLIP zero-shot classification on all of them. Compute precision@1 and log a confusion matrix to wandb. Then swap the backbone to `google/siglip-base-patch16-224` (use HF `AutoModel`) and produce a two-row comparison table: CLIP ViT-B/32 vs SigLIP-B/16 accuracy on your product set. Note which categories each model gets wrong.

## 14. Build a RAG Pipeline End to End

Lesson: [14_lab_rag.md](14_lab_rag.md)

Load a real document: chunk a PDF with `pypdf`, embed it, and build a Q&A CLI that streams tokens (`TextStreamer`). Then measure: (a) hit-rate @3 with dense-only vs hybrid on 10 labeled Q→doc pairs you write yourself, (b) faithfulness with the LLM-as-judge pattern — prompt `Qwen2.5-0.5B-Instruct` to output `{"grounded": true/false, "reason": "..."}` for each answer. Log chunk count, hit-rate, and mean groundedness to wandb. Write a two-sentence finding on where hybrid retrieval helped or hurt.

## 15. Build a ReAct Agent with Tool Use

Lesson: [15_lab_agents.md](15_lab_agents.md)

Add a `python_repl(code: str) -> str` tool that executes arbitrary Python in a subprocess with a 5-second timeout (`subprocess.run`, `capture_output=True`, `timeout=5`). Benchmark 20 arithmetic questions from GSM8K: record step count, answer accuracy, and timeout rate with and without the `calculator` tool. Deliver a table — `tool_config | accuracy | avg_steps | timeout_pct` — and one sentence on why tool use affects accuracy more than step count.

## 16. Capstone: Serve a Local RAG Agent Behind an API

Lesson: [16_lab_capstone.md](16_lab_capstone.md)

**1. Streaming responses.** `StreamingResponse` + vLLM/Ollama's `stream=True` via the OpenAI client streams the agent's final answer token-by-token over SSE. Add `POST /chat/stream`. Deliver a working endpoint + a `curl --no-buffer` command that shows tokens arriving live.

**2. Multi-turn memory.** Add `session_id: str | None` to `ChatRequest`. Persist message history keyed by session ID (in-memory dict for dev, Redis in prod). Prepend prior turns to `messages`, capped at N tokens. Deliver a curl session that references a prior answer without restating the question.

**3. Eval harness.** `eval_harness.py`: 20 fixed QA pairs, POST each to `/chat`, measure exact-match and ROUGE-L, log to wandb, print — `backend | accuracy | avg_latency_s | avg_steps`. Run against all three backends. This converts "it feels right" into a number you can defend.

**4. Containerize.** `FROM python:3.11-slim`, copy service + requirements, `CMD ["uvicorn", "rag_agent_service:app", "--host", "0.0.0.0", "--port", "8000"]`. Mount model weights as a volume — never bake them into the image. Test with `docker build` + `docker run -p 8000:8000` + the curl commands from § Testing.
