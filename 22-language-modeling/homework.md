# Homework: Course 22, LLM Foundation-Model Engineer

One block per lesson. Read the lesson first, then do the task.

## 03. The Modern Transformer, Block by Block

Lesson: [03-architecture.md](03-architecture.md)

Pick a target non-embedding parameter budget — say 1.3B — and design a decoder-only config by hand: choose `d` and `num_layers` for an aspect ratio in the low hundreds, set `d_head = 64` (which fixes `h = d/64`), take `d_ff = (8/3)d` rounded to a multiple of 64, and pick a vocabulary size. Verify your choice against `N ≈ 12·num_layers·d²` plus the embedding/head term, and iterate until you land within a few percent of the budget. Then price a single forward pass over a 2048-token sequence using the `2N` rule, and add the `4BL²d` attention-score term to see how much the quadratic part contributes at that context length.

## 03b. Hybrid and Linear Attention

Lesson: [03b-hybrid-and-linear-attention.md](03b-hybrid-and-linear-attention.md)

Take your 1.3B config from chapter 03 and convert it to a Jamba-style hybrid: keep the same `d`,
`num_layers`, and `d_head`, but make only every 8th layer full attention and the rest Mamba-2
blocks. First, estimate the KV-cache memory at a 128k context for (a) the all-attention original and
(b) the hybrid, using the chapter-09 formula with `n_layers` set to only the attention layers for
(b) — you should see roughly an 8× reduction in the length-dependent term. Then reason through
decode: for a single new token at position 128k, count the KV reads for one attention layer versus
the fixed-state update for one Mamba-2 layer, and explain in one sentence why the hybrid's decode is
nearly context-length-independent while the original's is not.

## 04. Mixture of Experts

Lesson: [04-mixture-of-experts.md](04-mixture-of-experts.md)

Instrument a small MoE layer (say `E = 8`, top-2) on a toy training run and log the per-expert token-count histogram every few hundred steps. Turn the auxiliary load-balancing loss off (`alpha = 0`) and watch routing collapse — a few experts capturing most tokens while others go dead. Then sweep `alpha` upward and find the value that flattens the load enough to keep every expert trained without driving the routing distribution all the way to uniform (which would kill specialization). Plot expert entropy and the aux-loss magnitude against `alpha`.

## 05. How GPUs Actually Execute Your Code

Lesson: [05-gpus.md](05-gpus.md)

Benchmark two operations on your GPU (or MPS device): one large square matmul and one memory-bound elementwise op such as RMSNorm, both on tensors of the same total size. For each, measure wall-clock time (with warmup and `torch.cuda.synchronize()`), then compute achieved FLOP/s and achieved bytes/s and its arithmetic intensity. Place both points on your device's roofline and confirm the matmul lands under the flat compute roof while the elementwise op sits far under the sloped bandwidth roof — the whole memory-bound-vs-compute-bound story in two measurements.

## 06. Kernels, Fusion, and FlashAttention (with Triton)

Lesson: [06-kernels-triton.md](06-kernels-triton.md)

Implement a fused softmax in Triton — max, subtract, exponentiate, sum, divide, all in one kernel — and benchmark it against the eager PyTorch chain and a `torch.compile`d version on a large `M×N` tensor. Time forward only, with warmup and `torch.cuda.synchronize()`, and also record `torch.cuda.max_memory_allocated()`. Confirm the fused kernel's speedup tracks the number of HBM round-trips it eliminated (roughly `5MN + M` element reads down to `MN`), not any change in FLOPs.

## 07. Parallelism: Training Across Many Devices

Lesson: [07-parallelism.md](07-parallelism.md)

Bring up `torch.distributed` with the `gloo` backend across a few processes on one machine and time an all-reduce against a reduce-scatter on a large tensor (warm up, then `dist.barrier()` and `torch.cuda.synchronize()` around the timed region). Confirm the roughly `2×` byte ratio the ring cost model predicts. Then implement naive data parallelism (one big all-reduce after backward) and bucketed-overlap DDP on a tiny model, and measure whether overlap actually wins on your interconnect — on a weak link you may find distributed training is *slower* than a single device, exactly as the cost model warns.

## 09. Inference: Serving the Model Cheaply

Lesson: [09-inference.md](09-inference.md)

Take a small model you can run locally and measure decode throughput (tokens/second) at batch sizes 1, 4, and 16. Confirm total throughput climbs with batch size — you are raising decode arithmetic intensity toward the compute-bound regime — while per-user inter-token latency degrades, making the throughput-versus-latency tradeoff concrete. Then quantize the weights to int4 and re-measure single-stream decode speed, and check the result against the `bandwidth / (bytes_per_weight × active_params)` prediction: if you were memory-bound, halving the bytes per weight should roughly double decode speed.

## 09b. Distillation: Training a Small Model to Imitate a Large One

Lesson: [09b-distillation.md](09b-distillation.md)

Take an open-weight teacher (say a 7–8B instruct model) and a smaller student sharing its tokenizer. First run **off-policy** logit distillation: collect a corpus, compute the teacher's logits, and train the student with the temperature-KL loss above; evaluate on a held-out reasoning or QA set. Then run **sequence-level** distillation: have the teacher generate completions, fine-tune the student on them with plain cross-entropy, and compare. Finally, if you have the compute, wire up the **on-policy** loop — student generates, teacher scores per-token reverse KL — and confirm it reaches the off-policy quality in far fewer gradient steps. Watching the same student improve fastest under on-policy training makes the exposure-bias argument concrete, and comparing sequence-level against logit-level shows you exactly what the soft distribution was buying you.

## 10. Evaluation: Measuring Whether the Model Is Any Good

Lesson: [10-evaluation.md](10-evaluation.md)

Take one open multiple-choice benchmark (a 20-question MMLU slice is enough) and two small instruction models you can run locally. Score the same questions three ways — the log-likelihood of the answer *letter*, the log-likelihood of the answer *text*, and generate-and-parse — and tabulate each model's accuracy under each protocol. Then length-normalize the option likelihoods and re-score. You will almost certainly see the *ranking* of the two models flip under at least one protocol change. Write one paragraph on which number you would report and why, and what that says about any leaderboard comparison that does not disclose its scoring rule.

## 11. Data: Building a Pretraining Corpus

Lesson: [11-data.md](11-data.md)

Take a few hundred documents from a Common Crawl WET sample (or any messy scraped-text dump) and implement the deduplication stage end to end: represent each document as its set of word 5-grams, build a `k`-MinHash signature per document, and band it into `b` bands of `r` rows. Sweep a couple of `(b, r)` settings that keep `k = b·r` fixed and plot the candidate-probability S-curve for each; then run the exact Jaccard comparison only on the candidate pairs and confirm the empirical catch rate tracks $1 - (1 - s^r)^b$. Report how the surviving document count and the false-positive rate move as you sharpen `r`. This is the tuning knob the whole dedup stage rides on.

## 12. Alignment: From Base Model to Assistant

Lesson: [12-alignment.md](12-alignment.md)

Implement the GRPO advantage-and-loss step from scratch against a tiny fixture, no RL library. Write `grpo_advantages(rewards)` that group-normalizes a vector of `G` rewards, then `grpo_loss(logp_policy, logp_old, advantages, clip)` that forms the ratio $\pi_\theta / \pi_{\theta_{\text{old}}}$, applies the clipped surrogate $\min(\text{ratio} \cdot A, \operatorname{clip}(\text{ratio}, 1 \pm \varepsilon) \cdot A)$, and averages per token. Verify three things by hand on toy tensors: (1) a group where every reward ties gives ~zero advantage and thus no gradient (advantage collapse); (2) `logp_old` is detached so no gradient leaks into the rollout policy; (3) with the ratio pinned at 1 the clipped and unclipped losses agree. Then flip one reward and confirm the sign of the update moves the right response up. Getting the `no_grad` and the `min` (not `max`) right is exactly what the graded `test_grpo` suite checks.

## 14. The 2026 Stack and Recent Techniques

Lesson: [14-modern-stack.md](14-modern-stack.md)

Pick one concept from an earlier chapter — say "how do you fit a model too big for one GPU" or "how do you attack the KV-cache bottleneck at long context" — and write the three-part answer this chapter is built to produce: the durable concept, one current 2026 tool by name, and one concrete tradeoff that tool imposes. For example: "FSDP2 in TorchTitan, because the model does not fit on one GPU; the cost is the all-gather of each layer's parameters, which overlaps with compute so it is usually hidden but dominates on a slow interconnect." Do this for five different concepts, out loud, in under a minute each. When you can reliably land concept-plus-tool-plus-tradeoff without notes, you have the pattern the interview banks in the next chapters drill.

## 16. Interview Bank II: Implementation Drills

Lesson: [16-interview-bank-implementation.md](16-interview-bank-implementation.md)

Whiteboard these from memory. Pick a question, write the signature, close the reference, and produce
the body without running it — then run it against a tiny random tensor to catch the trap you missed
(the off-by-one mask, the un-subtracted max, the un-detached reference). The point is not to memorize
the reference; it is that after a dozen reps your hand writes the causal mask with the diagonal
included, the softmax with the max pulled out, and the AdamW step with weight decay decoupled,
*without* stopping to think — because in the round you want your attention on the interviewer's
follow-up ("now make it GQA," "now add a KV cache," "now the reward ties across the group"), not on
the mechanics. Build one small `nn.Module` decoder from C1–C3 plus B2, run H1 on a few hundred steps
of a toy corpus, and watch the loss fall; a loop you have made train once is worth more than ten you
have only read.

## 17. Interview Bank III: Derivations & First Principles

Lesson: [17-interview-bank-derivations.md](17-interview-bank-derivations.md)

Reproduce each derivation on a blank page, out loud, from the first line to the last — no peeking at
the answer, because the interview *is* the blank page. The failure mode these questions punish is
knowing the *result* (`p − y`, `18N`, `N* ∝ √C`, `π* ∝ π_ref e^{r/β}`) without being able to
*generate* it, and an interviewer flushes that out in two follow-ups. For each one, be able to (1)
state the setup and assumptions before you start, (2) write every intermediate step including the
signs, and (3) say in one sentence what the result *means* and where it would change if an assumption
flipped ("now the norm has a bias," "now the reward is un-verifiable," "now I'm optimizing inference
not training loss"). When you can rederive all of these cold and narrate the meaning as you go, you
own the math instead of the vocabulary — which is the entire thing this round is built to measure.

## 18d. Interview Bank IV: Breadth & Rapid-Fire — Part 4 of 4: Rapid-fire & how to practice

Lesson: [18d-interview-bank-breadth.md](18d-interview-bank-breadth.md)

Breadth rounds reward *coverage* and *speed of retrieval*, so practice differently from the deep-dive
banks. Take one Part at a time, close the answers, and try to give the two-sentence core of each
question in under thirty seconds — the interviewer is sampling how much of the field you hold and how
fast you can reach it, then following up on whatever you fumble. For the rapid-fire round, drill until
the *why* comes out with the *what*: "top-p over top-k — because it's adaptive to the distribution's
shape" is a pass; "top-p is better" is a fail. When you can answer a Part cold, have someone (or a
model) fire the questions out of order and follow each answer with "why?" one more level down, because
the real breadth interview is not the first question — it is the third follow-up that finds the edge of
what you actually understand. Then go back to the earlier interview banks and notice how these
breadth facts are the foundation the deep questions stand on.
