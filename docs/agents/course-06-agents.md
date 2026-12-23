# Course 6 build plan: LLMs from Scratch

Read `docs/agents/writer-rules.md` (rules, **no outputs in lessons**) and `docs/agents/borders.md` (who teaches what) first. Then this file. Do only your letter.

## 1. Goal and size

**Goal.** A reader who knows Python, NumPy and PyTorch basics (courses 1, 2, 5) builds one small language model through the whole course and ends able to:

- write a byte-level BPE tokenizer, a bigram baseline, attention, a pre-norm transformer block, a training loop, a sampler and a KV cache, all by hand;
- count parameters, FLOPs, training memory and cache memory for any config on paper;
- make the model faster and better (RoPE, RMSNorm, SwiGLU, GQA, fused attention) and prove each change with a fair test;
- explain recurrent networks, pretraining data, scaling laws, training on many GPUs, mixture of experts, hybrids, quantised inference, serving internals, speculative decoding, post-training theory, distillation, reasoning models and base-model evaluation, each with the maths derived and one example worked by hand.

**Size.** 28 lessons in 6 parts, 3 projects (6.11, 6.17, 6.28; the last is the final project), plus one short appendix. Files in `06-llms-from-scratch/`, code in `06-llms-from-scratch/code/`, figures in `06-llms-from-scratch/images/NN-name.svg`.

**The running model.** Everyone uses the same numbers so lessons connect:

| Setting | Value |
|---|---|
| Data | TinyStories (`roneneldan/TinyStories`, CDLA-Sharing-1.0; `TinyStories-train.txt`, `tinystories-valid.txt`) |
| Tokenizer | own byte-level BPE, vocab 4,096, one special token `<|endoftext|>`, trained on train text only |
| Model | 6 layers, d = 256, 8 heads (d_head 32), context 256, tied embeddings |
| "GPT-2 style" (6.6, 6.11) | LayerNorm, learned positions, GELU FFN 4d = 1,024: **5,836,032** parameters |
| "Modern" (6.17) | RMSNorm, RoPE, SwiGLU d_ff 704 (8/3 x 256 rounded up to a multiple of 64): **5,868,800** parameters; with 2 KV heads (GQA): **5,278,976** |
| Hardware | CPU, Apple `mps` or `cuda`; pick the device in code |

Computed: per modern layer 262,144 + 540,672 + 512 = 803,328; x 6, + final norm 256, + embedding 1,048,576 = 5,868,800.

**Merged.** Tokenizers 19/03 + 22/01 + 20/01; transformer 19/04 + 22/03 + 20/01 + 19/18 + 20/10; accounting 22/02 + 19/04 + 19/05; inference 19/12 + 20/02c + 22/09 + 20/03 + 20/12; post-training 19/07 + 22/12 + 20/02b; reasoning 19/11 + 20/02c; evaluation 22/10 + 19/10; hybrids 22/03b + 20/02.

**Dropped.** 19/01, 19/16, 22/14 name lists (tools go into each "real tool" part). 19/02 word vectors (7.5 owns embeddings). 19/06, 19/09, 19/14 (courses 7 and 8; causal vs masked LM stays in 6.8). 19/13 interpretability (only a "go further" task in 6.11). 19/15 safety (course 8). 22/05, 22/06 as lessons: kernels cannot be run or tested here, so roofline, fusion and online softmax are taught at reading level in 6.12; a Triton FlashAttention backward is cut. Old labs and builds (19/17-22, 20/10, 20/12, 22/13): merged into lesson code, their "expected" numbers dropped. Interview banks (19/23-25, 22/15-18d, 20/09, 20/09b): course 11. 19/26 capstone: course 7 ground. EXPLAINED copies of 20/08: merged into the appendix.

**Must-cover list, where each lives.** Distillation 6.25; mixture of experts 6.16; linear attention, SSMs, hybrids 6.15; multi-token prediction 6.23; quantised inference (GPTQ, AWQ, GGUF, KV cache quantisation, outliers) 6.21; paged attention, prefix caching, split prefill/decode 6.22; speculative decoding 6.23; decoding methods (min-p, repetition penalty) 6.9 and self-consistency 6.26; reasoning models and test-time compute 6.26; process reward models 6.26; RLHF with PPO in theory 6.24; long context 6.5 (positions) and 6.13, 6.15 (memory); recurrent networks and the origin of attention 6.14; DDP, FSDP and sharded checkpoints 6.20; papers, glossary, timeline: appendix. Nothing on the list is cut.

## 2. Writers

All start at once. No lesson waits for another. Projects import only the functions in section 4, by name; write to the signature even if the file is not there yet.

| Writer | Lessons | Theme |
|---|---|---|
| A | 6.1, 6.2, 6.3 | Text to numbers |
| B | 6.4, 6.5 | Attention and positions |
| C | 6.6, 6.7 | The block and its costs |
| D | 6.8, 6.9, 6.10 | Train, sample, cache |
| E | 6.11, 6.17, 6.28 | The three projects |
| F | 6.12, 6.13 | Fast attention, smaller attention |
| G | 6.14, 6.15, 6.16 | Recurrence, hybrids, mixture of experts |
| H | 6.18, 6.19 | Scaling laws, pretraining data |
| I | 6.20, 6.22 | Many GPUs, serving internals |
| J | 6.21, 6.23 | Quantised inference, speculative decoding and MTP |
| K | 6.24, 6.25 | Post-training theory, distillation |
| L | 6.26, 6.27, appendix | Reasoning, evaluation, papers/glossary/timeline |

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| Next-token probability, bigram counts, smoothing, perplexity of a model | 6.1 |
| UTF-8 bytes, BPE training and encoding, pre-tokenisation regex, special tokens, tie-break, fertility, vocab-size trade-off | 6.2 |
| Embedding lookup, logits, cross-entropy as next-token loss, ln V starting loss, weight tying | 6.3 |
| Dot-product attention, softmax over keys, 1/sqrt(d) derived, causal mask | 6.4 (its history: 6.14) |
| Multi-head split, RoPE derived, long context (position interpolation, YaRN, lost in the middle) | 6.5 |
| Residual stream, pre-norm vs post-norm, LayerNorm vs RMSNorm, GELU vs SwiGLU, parameter count | 6.6 |
| 2mnp rule, 2N and 6N, attention 4Ld term, 6ND, model-state memory, activation memory, MFU | 6.7 (number formats: 7.15) |
| Batching a token stream, AdamW in use, warm-up + cosine, clipping, bf16 autocast, causal LM vs MLM | 6.8 (Adam by hand: lesson 2.16; optimiser comparison: course 5) |
| Greedy, beam, top-k, min-p, repetition penalty, degeneration | 6.9 (temperature and top-p by hand: 7.2) |
| KV cache mechanism, cache shape, bytes per token formula | 6.10 (capacity, batching, cost: 7.26) |
| GPU memory hierarchy, roofline, arithmetic intensity, fusion, online softmax, FlashAttention, SDPA, `torch.compile` | 6.12 |
| MQA, GQA, MLA, sliding window | 6.13 |
| RNN, backprop through time, vanishing gradients, LSTM gates, seq2seq, Bahdanau attention | 6.14 |
| Linear attention, state space models (S4, Mamba, Mamba-2), hybrids | 6.15 |
| Mixture of experts: routing, load balance, capacity, shared experts, expert parallelism | 6.16 |
| Power laws, Kaplan vs Chinchilla, IsoFLOP, fitting, over-training, muP (one paragraph) | 6.18 |
| Common Crawl pipeline, quality filters, MinHash + LSH, PII, decontamination, mixtures | 6.19 |
| Collectives, DDP, ZeRO/FSDP2 in PyTorch, tensor, pipeline, context parallelism, checkpoints of a sharded model | 6.20 (saving one model: lesson 5.9; cluster side: lesson 9.20; how often: lesson 11.15) |
| Weight-only and weight+activation quantisation, outliers, GPTQ, AWQ, GGUF, KV cache quantisation | 6.21 (formats, NF4, block quantisation: 7.15) |
| Prefill vs decode, paged attention, prefix caching, chunked prefill, split prefill/decode | 6.22 (continuous batching and cost: 7.26) |
| Speculative decoding proof, acceptance rate, multi-token prediction, self-speculation | 6.23 |
| SFT idea, reward model, PPO, KL-regularised objective and its optimum, RLAIF | 6.24 (chat templates, masking: 7.13; DPO loss: 7.17; PPO itself: course 5) |
| Distillation: soft targets, temperature, forward vs reverse KL, sequence-level, on-policy | 6.25 |
| Chain of thought, self-consistency, best-of-n, ORM vs PRM, test-time compute, RLVR theory, DAPO, R1 recipe | 6.26 (GRPO advantage by hand, reward hacking: 7.18) |
| Bits per byte, benchmark scoring protocols, contamination, eval harness | 6.27 (test sets, ranges, judges: 7.3) |
| Entropy, cross-entropy, KL | course 2 |
| LoRA, QLoRA, DPO and GRPO practice, structured output, RAG, serving cost | course 7 |

Links: follow `borders.md` (other courses in plain words, titles from `all-lessons.md`).

## 4. Shared code

Only these are imported elsewhere. Keep names exactly. Importing must not start any experiment. Project folders start with `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`.

**`code/bigram_lab.py` (A, 6.1)**
- `bigram_perplexity(train_ids: list[int], val_ids: list[int], vocab_size: int, alpha: float = 1.0) -> float`: add-alpha bigram fitted on train, perplexity on val. Example: `bigram_perplexity(tr, va, 4096)`.

**`code/tokenizer_lab.py` (A, 6.2)**
- `train_bpe(text: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[int, int]]]`: (vocab id to bytes, ordered merges).
- `encode(text: str, vocab: dict[int, bytes], merges: list[tuple[int, int]], special_tokens: list[str]) -> list[int]`
- `decode(ids: list[int], vocab: dict[int, bytes]) -> str` (`errors="replace"`)
- `save(path, vocab, merges)`, `load(path) -> (vocab, merges)`. Example: `ids = encode("Once upon a time", v, m, ["<|endoftext|>"])`.

**`code/block_lab.py` (C, 6.6)**
- `@dataclass Config`: `vocab_size=4096, n_layers=6, d_model=256, n_heads=8, n_kv_heads=8, ctx=256, d_ff=None, norm="layer"|"rms", ffn="gelu"|"swiglu", pos="learned"|"rope", rope_theta=10000.0, fused_attention=False, tie=True`. `d_ff=None` means 4d for GELU, 8/3 d rounded up to 64 for SwiGLU.
- `class TinyLM(nn.Module)`: `forward(ids: LongTensor[B,T], cache: list | None = None, start_pos: int = 0) -> tuple[Tensor[B,T,V], list | None]`. The cache is one `(k, v)` pair per layer, each `[B, n_kv_heads, T_total, d_head]`; pass `cache=[]` to start one, `None` to keep none. `fused_attention=True` calls `torch.nn.functional.scaled_dot_product_attention`, else the hand version.
- `count_params(cfg: Config) -> dict[str, int]` with keys `embedding, attention, ffn, norms, total`, from the formula, not the module. Example: `count_params(Config(norm="rms", ffn="swiglu", pos="rope"))["total"] == 5_868_800`.

**`code/train_lab.py` (D, 6.8)**
- `lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float) -> float`
- `train(model, train_ids: Tensor, val_ids: Tensor, steps: int, batch_size: int, lr: float, warmup: int, seed: int = 0, device: str | None = None, eval_every: int = 100) -> dict` with `train_loss`, `val_loss` (lists of `(step, value)`), `tokens_seen`, `seconds`.

**`code/sampling_lab.py` (D, 6.9)**
- `sample_next(logits: Tensor[V], temperature=1.0, top_k=None, top_p=None, min_p=None, repetition_penalty=1.0, history: list[int] = (), generator=None) -> int`. `temperature=0` means greedy.

**`code/kv_cache_lab.py` (D, 6.10)**
- `generate(model, prompt_ids: list[int], max_new: int, use_cache: bool = True, seed: int = 0, **sampling) -> list[int]` (new ids only).
- `kv_bytes_per_token(n_layers: int, n_kv_heads: int, d_head: int, bytes_per_value: int) -> int`. Example: `kv_bytes_per_token(6, 8, 32, 2) == 6144`.

**`code/scaling_lab.py` (H, 6.18)**
- `isoflop_minimum(sizes: list[float], losses: list[float]) -> float`: parabola in log N, returns N at the bottom.
- `chinchilla_optimum(C: float, A: float, B: float, alpha: float, beta: float) -> tuple[float, float]`: (N, D) minimising A/N^alpha + B/D^beta with C = 6ND.

**`code/quant_lab.py` (J, 6.21)**
- `quantize_weight(w: Tensor, bits: int = 8, group_size: int = 64) -> tuple[Tensor, Tensor]` (codes, scales); `dequantize_weight(q, scale) -> Tensor`; `quantize_model(model, bits, group_size) -> nn.Module` (weight-only, `nn.Linear` layers, returns a copy).

**`code/speculative_lab.py` (J, 6.23)**
- `speculative_generate(target, draft, prompt_ids: list[int], k: int, max_new: int, temperature: float = 1.0, seed: int = 0) -> tuple[list[int], dict]`; dict has `proposed`, `accepted`, `target_calls`.

**`code/eval_lab.py` (L, 6.27)**
- `bits_per_byte(model, ids: Tensor, n_bytes: int, device=None) -> float` (sum of NLL in nats / (n_bytes x ln 2)).
- `ngram_overlap(train_text: str, test_text: str, n: int = 13) -> float` (share of test n-grams seen in train).

## 5. The lessons

Each lesson: course 7 layout and depth, 3,000 to 3,800 words (projects 2,000 to 3,000), one main idea, nothing run, `> Run it yourself:` lines that say what to look at and how to read each outcome. Hand numbers were computed; redo them.

### Part A. Text to numbers

**6.1 Counting: the bigram model** · `01-bigram-model.md` · `code/bigram_lab.py` · 19/05, 22/10, 20/01 §0
- Problem: predict the next character with no model; uniform guessing ignores what we know.
- Cover: next-token probability, chain rule, bigram counts, smoothing, perplexity as exp mean NLL.
- By hand: train "ababac", add-one, V = 3, test "abac": p(b|a) 3/6, p(a|b) 3/5, p(c|a) 2/6; mean NLL 0.7675; perplexity 2.154.
- Lab: bigram perplexity on TinyStories validation, the baseline for every later model on the same tokenizer.
- Breaks: cannot use "Lily" from two sentences back. Done when the reader computes perplexity of a 4-token string by hand.

**6.2 A byte-level BPE tokenizer** · `02-bpe-tokenizer.md` · `code/tokenizer_lab.py` · 22/01, 19/03, 20/01 §1, 19/17 D, 20/10 A
- Problem: characters are long, words meet unknown names and emoji.
- Cover: UTF-8, BPE training, pre-tokenisation regex, special tokens split first, tie-break, incremental pair counts, compression, fertility, vocab vs embedding cost (1,048,576 parameters, 18% of our model).
- By hand: low x5, lower x2, newest x6, widest x3, ties to the larger pair: (s,t) [tie (e,s) at 9], (e,st), (o,w) [tie (l,o)], (l,ow), (w,est) [tie (n,e), (e,w)]; 79 tokens to 41.
- Real tool: `tiktoken` or `tokenizers`. Lab: vocab 4,096 on train; compression on validation, another language and code; round-trip on all of validation.
- Breaks: glitch tokens, uneven number splits, a tokenizer frozen before pretraining.

**6.3 From counts to a trained model** · `03-neural-next-token.md` · `code/neural_bigram_lab.py` · 19/05, 22/03, 19/18 D
- Problem: count tables do not scale to long contexts.
- Cover: embedding as row lookup, logits, cross-entropy (lesson 2.23 for the gradient), starting loss ln 4,096 = 8.318 as an init check, weight tying.
- By hand: two-token vocab, one gradient step (writer picks and checks numbers).
- Lab: neural bigram vs `bigram_perplexity` on the same ids; they should agree; say what a gap means.

### Part B. The transformer by hand

**6.4 Attention by hand** · `04-attention-by-hand.md` · `code/attention_lab.py` · 19/04, 22/03, 20/01 §4, 19/18 A, 20/10 B
- Problem: averaging the past equally blurs it. One paragraph on where attention came from, pointing to 6.14.
- Cover: query, key, value; softmax over keys; Var(q·k) = d derived, so divide by sqrt(d); causal mask; matrix form.
- By hand: Q = K = [1,0], [0,1], [1,1]; V = [1,0], [0,2], [3,1]; causal, / sqrt 2. Weights row 2 [0.3302, 0.6698], row 3 [0.2483, 0.2483, 0.5035]; outputs [1, 0], [0.3302, 1.3395], [1.7587, 1.0]. softmax [2, 0] = [0.881, 0.119]; [16, 0] is one-hot in float32.
- Code: NumPy then PyTorch; equality with `scaled_dot_product_attention(..., is_causal=True)` (boolean mask True = attend; mask and `is_causal` cannot both be set).
- Breaks: attention ignores order.

**6.5 Many heads and positions: RoPE and long context** · `05-heads-and-rope.md` · `code/rope_lab.py` · 19/04, 22/03, 20/01 §6, 19/12, 20/02c §8
- Cover: heads; learned positions; RoPE derived with a 2-D rotation so scores depend on i - j; long context: position interpolation, NTK, YaRN, lost in the middle, needle tests.
- By hand: q = [1,0], k = [0,1], pi/6 per position: (2,1) and (5,4) give 0.5, (2,2) gives 0, (1,2) gives -0.5.
- Code: `rope` on q and k only; test that a shift of all positions leaves scores unchanged. Breaks: extrapolation; memory (6.10, 6.13).

**6.6 The transformer block** · `06-transformer-block.md` · `code/block_lab.py` · 22/03, 19/04, 20/01 §3-5, 19/18 C, 20/10 C
- Problem: one layer copies but does not compute; deep stacks without residuals stop training.
- Cover: residual stream, pre- vs post-norm, LayerNorm vs RMSNorm (fp32 upcast), GELU vs SwiGLU and d_ff = 8/3 d, final norm, tied head, scaled init, full count.
- By hand: RMSNorm [3, 4]: RMS 3.5355, output [0.8485, 1.1314]; both configs of section 1 term by term.
- Code: section 4 exactly, with the cache; test `count_params` = `sum(p.numel())`.

**6.7 Counting the cost: FLOPs and memory** · `07-flops-and-memory.md` · `code/cost_lab.py` · 22/02, 19/04, 19/05, 20/02b
- Problem: will a 300M-token run finish tonight?
- Cover: 2mnp, 2N and 6N, attention 4·L·d per layer per token, 6ND, MFU, model-state and activation memory, checkpointing. Formats: link 7.15.
- By hand: modern model, N = 5,865,472 matmul parameters: 2N = 11,730,944, attention 1,572,864, forward 13,303,808, training 39,911,424 per token, x 300M = 1.197e16 (6ND alone 1.056e16); fp32 Adam state 93.9 MB. GPT-2 XL shape: per layer projections 2.097e10, FFN 4.215e10, scores 6.71e9; forward 3.52e12; attention equals the rest at L = 9,632.
- Lab: price your own config; check with `sum(p.numel())`.

### Part C. Train and sample

**6.8 Training the model** · `08-training-loop.md` · `code/train_lab.py` · 22/03, 19/18 D-E, 22/13 build 1, 19/05
- Problem: a loop that "works" can shift wrong, leak validation or blow up.
- Cover: windows of 257 tokens, separate validation file, AdamW (lesson 2.16), warm-up + cosine, clipping, bf16 autocast, accumulation, seeds, saving (lesson 5.9); causal LM vs masked LM.
- By hand: `lr_at` max 1e-3, min 1e-4, warm-up 100, total 2,000: 0, 1e-3, 5.87e-4 at 1,000, 1e-4 at 2,000.
- Lab: GPT-2-style model vs bigram on the same ids. Read: flat at 8.3 means a broken init or rate.

**6.9 Choosing the next token** · `09-decoding.md` · `code/sampling_lab.py` · 19/12, 20/02c §7, 19/22 A
- Problem: greedy output loops. Cover: greedy, beam, top-k, min-p, repetition penalty, degeneration; temperature and top-p from 7.2.
- By hand: beam: A 0.5 then 0.4 (0.20), B 0.4 then 0.9 (0.36); greedy 0.20, width 2 finds 0.36. Min-p 0.1 on [0.6439, 0.2369, 0.0871, 0.0321] keeps three.
- Lab: five decoders, same prompts and seeds; distinct-n, repetition rate, reading by eye.

**6.10 The KV cache** · `10-kv-cache.md` · `code/kv_cache_lab.py` · 19/12, 22/09, 20/03 §2, 19/22 E, 20/12 A
- Problem: 200 new tokens re-read the story 200 times. Cover: why K and V are kept, shape, `start_pos` with RoPE, work saved, bytes per token. Capacity and cost: 7.26.
- By hand: 2 x 6 x 8 x 32 x 2 = 6,144 bytes per token; full context 1,572,864; 2 KV heads 393,216.
- Code: cached and uncached `generate` give equal greedy output. Lab: time both; if the gap does not grow with length, overhead dominates at this size.

**6.11 Project 1: a story model from scratch** · `11-project-story-model.md` · `code/project_story_model/` · uses tokenizer, bigram, block, train, sampling, cache functions
- Whole pipeline with a stated token budget; pass mark: below the bigram, three seeds; blank report form. Go further: logit lens, an induction head.

### Part D. A faster and better model

**6.12 Fast attention** · `12-fast-attention.md` · `code/flash_lab.py` · 22/05, 22/06, 20/03 §3
- Problem: a 4,096² matrix per head; memory is the wall. Cover: HBM vs on-chip, roofline, intensity, fusion, online softmax derived, FlashAttention tiling, SDPA backends, `torch.compile`. Read current PyTorch docs for all performance claims.
- By hand: scores [1, 3 | 2, 0], values [10, 20 | 30, 40]: block 1 m 3, l 1.1353, o 21.3534; block 2 l 1.5530, o 34.3812; 22.1386 = exact. H100 ridge 989.5 / 3.35 ≈ 295 FLOP per byte.
- Lab: peak memory, hand attention vs SDPA, as context grows; read the curve shape.

**6.13 Smaller attention: MQA, GQA, MLA, windows** · `13-smaller-attention.md` · `code/gqa_lab.py` · 22/03, 22/09, 20/02 §3.1
- Cover: MQA, GQA, MLA latent plus RoPE key, sliding window and L·W reach.
- By hand: GQA 5,868,800 → 5,278,976 parameters, 6,144 → 1,536 bytes; DeepSeek-V3 MLA 512 + 64 vs 32,768 values per token per layer (57.9x).
- Code: GQA vs SDPA `enable_gqa=True`.

**6.14 Before attention: recurrent networks, LSTM and seq2seq** · `14-recurrent-networks.md` · `code/rnn_lab.py` · 19/01, 20/08 part 0; mostly new
- Problem: a plain RNN forgets the character's name by the next sentence.
- Cover: h_t = tanh(W h_{t-1} + U x_t), backprop through time, vanishing and exploding gradients derived for the scalar case, clipping, LSTM gates and the additive cell path, GRU briefly, seq2seq bottleneck, Bahdanau attention, why transformers dropped recurrence; linear recurrence returns in 6.15.
- By hand: factor 0.5 per step gives 0.5^10 = 0.00098; 1.5 gives 57.7; forget gate 0.9 keeps 0.9^10 = 0.349. One Bahdanau step with three encoder states (writer's numbers).
- Code: RNN and LSTM cells from scratch, checked against `nn.LSTM` with copied weights. Lab: RNN vs LSTM vs the 6.11 transformer at equal parameters; if the LSTM is close, say so.

**6.15 Linear attention, state space models and hybrids** · `15-hybrids.md` · `code/linear_attention_lab.py` · 22/03b, 20/02 §3.3, 20/08b
- Cover: kernel trick gives state S and normaliser z; SSM recurrence; S4, Mamba, Mamba-2 in words; the recall wall; hybrids (Qwen3-Next 3 DeltaNet : 1 attention, checked; others verify).
- By hand: keys 1, 2, values 10, 40, φ(x) = x, query 1: S = 90, z = 3, output 30.
- Lab: copy task at growing distance, softmax vs linear.

**6.16 Mixture of experts** · `16-mixture-of-experts.md` · `code/moe_lab.py` · 22/04, 20/02 §3.2
- Cover: router, top-k, total vs active (DeepSeek-V3 671B/37B, 1 shared + 256 routed, 8 active), collapse, aux loss, z-loss, capacity, loss-free bias, shared experts, all-to-all, why small devices stay dense.
- By hand: f = P = [0.5, 0.25, 0.25, 0], E = 4: aux 1.5; uniform 1.0.
- Lab: MoE FFN in `TinyLM` (inside `moe_lab.py`); load histogram, alpha 0 vs 0.01, three seeds.

**6.17 Project 2: faster and better** · `17-project-modern-model.md` · `code/project_modern_model/`
- One change at a time (RMSNorm, RoPE, SwiGLU, GQA, fused attention, `torch.compile`), equal tokens and parameters within 1%, three seeds; loss spread, tokens per second, memory, cache bytes; say when a change is inside the noise.

### Part E. Scale and serve

**6.18 Scaling laws** · `18-scaling-laws.md` · `code/scaling_lab.py` · 22/08, 19/05, 20/02b
- Cover: L(N, D) = E + A/N^α + B/D^β, N_opt ∝ C^(β/(α+β)) derived, Kaplan vs Chinchilla, three fitting methods, IsoFLOP, extrapolation traps, over-training for inference.
- By hand: α 0.34, β 0.28 give 0.452; at 1e21 the published constants give N ≈ 1.8e9, D ≈ 9.1e10, about 50 tokens per parameter, not 20; explain with arXiv 2404.10102.
- Lab: 3 sizes x 2 budgets, `isoflop_minimum`; a flat line means the budget is too small to tell.

**6.19 Data for pretraining** · `19-pretraining-data.md` · `code/dedup_lab.py` · 22/11, 20/02b
- Cover: WARC vs WET, extraction, language ID, heuristic and classifier filters (FineWeb-Edu), MinHash proof, LSH S-curve, PII, decontamination, mixtures, synthetic data, licences.
- By hand: b 20, r 5: s 0.8 → 0.9996, 0.5 → 0.4701, 0.3 → 0.0475; threshold 0.549.
- Lab: planted near-copies in TinyStories, caught vs missed for two (b, r).

**6.20 Training on many GPUs in PyTorch** · `20-many-gpus.md` · `code/ddp_lab.py`, `code/fsdp_lab.py` · 22/07, 22/13 build 2
- Problem: a 7B training state does not fit one 80 GB GPU, and a sharded model cannot be saved with `torch.save`.
- Cover: ranks, `torchrun`, collectives, ring all-reduce; DDP overlap, buckets, `DistributedSampler` and seed traps; ZeRO 1/2/3 (stage 3 = 1.5x DP bytes); FSDP2 `fully_shard` per block then root, optimizer after sharding, DTensor, `MixedPrecisionPolicy`, FSDP1 deprecated; sharded checkpoints with `torch.distributed.checkpoint` and `get_model_state_dict` / `set_model_state_dict`, loading onto a different GPU count, full state dict for export; tensor, pipeline, context, expert parallel; decision order. Cluster side lesson 9.20; save frequency lesson 11.15.
- By hand: 1B params x 16 bytes; 8 GPUs: ZeRO-1 5.5 GB, ZeRO-2 3.75, ZeRO-3 2. Bubble P 4, m 8: 3/11 = 0.273.
- Code: DDP on 2 CPU processes (`gloo`) with an equal-weights check; FSDP2 + DCP save and reload into one process with a parity check.

**6.21 Quantised inference** · `21-quantised-inference.md` · `code/quant_lab.py` · 22/09, 20/03 §6, 20/12 B
- Cover: W/A notation, weight-only int8/int4 with groups (formats, NF4: 7.15), why decode speeds up, outliers (LLM.int8, SmoothQuant, Hadamard rotations), GPTQ (one 2-weight example) and AWQ, GGUF, KV cache quantisation, parity check.
- By hand: absmax int8 of [0.1, -0.2, 0.15, 10] → [1, -3, 2, 127]; without 10 → [63, -127, 95]. Hadamard maps [10, 0.1] to [7.142, 7.000].
- Lab: 8 and 4 bits, groups 64 and 128; bits per byte and max logit difference.

**6.22 Serving internals** · `22-serving-internals.md` · `code/paging_lab.py` · 22/09, 20/03 §1, §4
- Cover: prefill compute-bound vs decode memory-bound, paged attention, prefix caching (radix tree), chunked prefill, split prefill/decode. Batching and cost: 7.26.
- By hand: 100, 37, 250 tokens with 512 reserved: 1,536 slots; pages of 16: 26 pages, 416 slots.
- Code: block allocator with shared prefixes and copy-on-write; tests only.

**6.23 Speculative decoding and multi-token prediction** · `23-speculative-decoding.md` · `code/speculative_lab.py` · 19/12, 20/03 §8, 20/02 §3.4, 20/12 D
- Cover: accept min(1, p/q), resample max(0, p - q); proof; expected tokens (1 - α^(k+1))/(1 - α); draft cost; MTP (DeepSeek-V3: one extra token, sequential, λ 0.3 then 0.1) and self-speculation; Medusa, EAGLE.
- By hand: p [0.6, 0.3, 0.1], q [0.4, 0.5, 0.1]: acceptance 0.8, residual picks token 1; α 0.8, k 4: 3.3616; α 0.4: 1.6496.
- Lab: 2-layer draft, 6-layer target; greedy equality; acceptance rate.

### Part F. Post-training, reasoning and evaluation

**6.24 From base model to assistant: the theory** · `24-post-training-theory.md` · `code/kl_objective_lab.py` · 19/07, 22/12, 20/02b §5
- Cover: SFT (7.13), Bradley-Terry reward model, PPO for language (PPO itself: course 5), KL-regularised objective and its optimum derived, β, reward hacking, RLAIF. DPO: link 7.17.
- By hand: π_ref [0.5, 0.3, 0.2], r [0, 1, 2]; β 1: [0.179, 0.292, 0.529], reward 1.350, KL 0.323, objective 1.027 = β ln Z; β 0.5: [0.037, 0.163, 0.801]; β 2: [0.325, 0.322, 0.353].
- Code: closed form vs gradient ascent agree.

**6.25 Distillation** · `25-distillation.md` · `code/distill_lab.py` · 22/09b, 19/06, 20/03 §7
- Cover: soft targets, T² derived, forward vs reverse KL, sequence-level, on-policy, reasoning distillation, tokenizer mismatch, capacity gap, API terms.
- By hand: teacher [0.49, 0.02, 0.49]; A [0.3, 0.4, 0.3]: forward 0.421, reverse 0.904; B [0.9, 0.05, 0.05]: 0.802, 0.479. Logits [4, 2, 0]: T 1 [0.867, 0.117, 0.016], T 2 [0.665, 0.245, 0.090].
- Lab: 2-layer student, hard vs soft vs sequence-level, bits per byte over seeds.

**6.26 Reasoning models and test-time compute** · `26-reasoning-models.md` · `code/reasoning_lab.py` · 19/11, 20/02b §5.3, 20/02c §6, 22/12, 19/22 B-D
- Cover: chain of thought, self-consistency, best-of-n, ORM vs PRM (Math-Shepherd), test-time compute vs size, RLVR as policy gradient (GRPO by hand: 7.18), DAPO's four changes and no KL, R1-Zero and R1, thinking budgets.
- By hand: majority of 5 with p 0.6 → 0.683, p 0.4 → 0.317; pass@5 0.990, 0.922. PRM: 0.9^4 = 0.656; [0.99, 0.99, 0.5, 0.99] → 0.485, min finds the bad step.
- Lab: simulated solver with correlated errors; when voting stops helping.

**6.27 Evaluating a base model** · `27-evaluating-base-models.md` · `code/eval_lab.py` · 22/10, 19/10, 20/07 §4
- Cover: bits per byte across tokenizers, multiple-choice scoring protocols, few-shot format, saturation, contamination, lm-evaluation-harness. Judges, ranges: 7.3.
- By hand: A 2.0 nats/token, 4 bytes/token = 0.721 bits per byte; B 1.6, 3 bytes = 0.769; per token B looks better (4.95 vs 7.39).
- Lab: 6.11 vs 6.17 in bits per byte; 13-gram overlap of validation with train.

**6.28 Final project** · `28-final-project.md` · `code/final_project/`
- Given a FLOP budget: IsoFLOP size choice, modern model, quantise, speculative draft, bits per byte, overlap check, hand-read samples, model card, cost sheet by formula. Pass: beats project 1 with seed spread; quantised within tolerance; greedy speculative output equals the target's.

**Appendix** · `appendix-papers-glossary-timeline.md` · 20/07, 20/08, 20/08b · at most 2,000 words
- Three-pass reading, an LLM-paper checklist, glossary linked to lessons, a checked timeline 2014 to 2025; 2026 entries only if verified.

## 6. Mistakes in the old material

1. **22/02 GPT-2 XL FLOPs**: projections per layer are 8 x 1,024 x 1,600² = 2.10e10, not 3.36e10; forward about 3.52e12, not 4.12e12.
2. **22/07**: "2 + 2 + 12 ... ~18 bytes total" adds to 16 (ZeRO uses 16 bytes per parameter). 22/02's 18N is a different layout; say which.
3. **22/08**: "Chinchilla's constants give about 20 tokens per parameter" is false; they give about 50 at 1e21 FLOPs.
4. **22/09**: FP8 E4M3 "about ±240" conflicts with 22/02's ±448; 448 is standard E4M3, 240 is the FNUZ variant. Check.
5. **22/02**: "50% MFU on one H100 (~495 TFLOP/s ... TF32-class)" mixes two numbers. Use dense bf16 989.5 TFLOPS; NVIDIA's 1,979 figure is with sparsity.
6. **22/12**: verifiable rewards called "unhackable" and "incorruptible"; 7.18 shows one cheated.
7. **20/02 §3.5**: HCA is "Heavily Compressed Attention", not "Head-wise Cross Attention"; Engram, "trained on Huawei Ascend" and "−73% vs full MHA" are not on the model card. Use only the card: 1.6T total, 49B active, CSA + HCA, mHC, Muon, 1M context, MIT.
8. **20/02 §3.4**: "+12-17% on code" and the list of MTP adopters are unsourced.
9. **19/11** "self-consistency adds 10+ points", **22/09** "2-3x speculative speedups", **22/09b** "9-30x more compute-efficient", **22/14** "EAGLE up to 3.6x": unsourced or second-hand. Drop or quote the paper.
10. **Lab "expect" numbers** in 19/17, 19/18, 19/22, 20/12 ("~25 tok/s", "~1.2-1.8x", "30-50%"): invented. None carry over.
11. **20/08, 08b**: forward-dated or unverified model names and versions (GPT-5.x, Gemini 3.0 dates, Qwen3.5, closed-model version lists). Verify or cut.
12. **Private notes**: 22/07 (two-box setup), 22/09 (M2 Max, VisionSDK), 22/13 (day job), 22/01 (shipping labels), 22/04 (on-device SDK), 22/10 (94% F1), 22/11 (conveyor belt), 22/12 (your Qwen fine-tunes), 22/14 (your specialty). Never carry over.
13. **22/14**: TGI "in maintenance mode": now archived (21 March 2026).
14. **22/03b**: hybrid ratios admitted as unverified. Check each model card.
15. **19/01**: "why RNNs lost" is a summary with no derivation; 6.14 must derive the vanishing gradient, not assert it.

## 7. Facts to check

| Fact | Where | Status |
|---|---|---|
| TinyStories licence CDLA-Sharing-1.0, files, 2.12M train rows | huggingface.co/datasets/roneneldan/TinyStories | checked 23 Dec 2026 |
| SDPA signature, boolean mask True = attend, `enable_gqa`, `sdpa_kernel` | docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html | checked |
| FSDP2 `fully_shard`, optimizer after sharding, `MixedPrecisionPolicy`, FSDP1 deprecated, DCP `get_model_state_dict` | docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html | checked; DCP API page did not load, writer I reads it |
| H100 SXM 1,979 bf16 TFLOPS with sparsity, 3.35 TB/s, 900 GB/s NVLink; dense 1,000; 256 KB L1/shared per SM | nvidia.com/en-us/data-center/h100; developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth | checked |
| ZeRO stage 3 = 1.5x DP communication | arxiv.org/abs/1910.02054 | checked |
| DAPO four techniques, KL removed | arxiv.org/abs/2503.14476 | checked |
| DeepSeek-V3 671B/37B, 1 + 256 experts, 8 active, MTP D = 1, λ 0.3/0.1, MLA latent 512, RoPE key 64 | arxiv.org/abs/2412.19437 | checked |
| DeepSeek-V4-Pro 1.6T/49B, CSA + HCA, mHC, Muon, 1M, MIT | huggingface.co/deepseek-ai/DeepSeek-V4-Pro | checked |
| Qwen3-Next-80B-A3B: 3 DeltaNet : 1 attention, 512 experts, 10 + 1 active | huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct | checked |
| Chinchilla E 1.69, A 406.4, B 410.7, α 0.34, β 0.28 | arxiv.org/abs/2203.15556 | writer H confirms |
| Chinchilla method 3 replication | arxiv.org/abs/2404.10102 | checked |
| FineWeb-Edu ODC-By, `sample-10BT`; classifier method | huggingface.co/datasets/HuggingFaceFW/fineweb-edu and paper | licence checked |
| TGI archived 21 Mar 2026 | github.com/huggingface/text-generation-inference | checked |
| lm-evaluation-harness CLI form and `[hf]` extra | github.com/EleutherAI/lm-evaluation-harness | partly; writer L confirms |
| SmolLM2-135M, Apache 2.0, base, 2T tokens (if a reference model is needed) | huggingface.co/HuggingFaceTB/SmolLM2-135M | checked |
| Mixtral total/active, Llama 3 8B tokens, Jamba and Nemotron-H ratios, Mamba and Mamba-2, YaRN, EAGLE, Medusa, GPTQ, AWQ, QuaRot, LLM.int8, SmoothQuant, Math-Shepherd, MiniLLM, Bahdanau 2014, LSTM 1997 | each paper or model card | writers check before use |
| E4M3 maximum 448 | OCP 8-bit floating point spec | writer J checks |
