# 6.18 Reading Papers, with a Glossary and a Timeline

Three tools for after the course: a way to read a paper, a list of words with the lesson that explains each, and a short history. Use it to look things up.

## 1. Read a paper in three passes

Most papers do not deserve a full reading. Decide early. The three passes come from Keshav's two-page [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf); the questions are fitted to language models.

**Pass 1, a few minutes.** Title, abstract, figures, main table, conclusion. Then finish this sentence: *They change X, so that Y gets better, and pay with Z.* If the paper hides Z, look for it in pass 2. If you do not need Y, stop here.

**Pass 2, up to an hour.** Read the method and the experiments. Skip the proofs. Mark every number you would want to quote, and find out how it was measured.

**Pass 3, only if you will build on it.** Close the paper and derive the method yourself. Where you get stuck, the paper made a choice. Ask why. Then work one small example by hand, as we did in every lesson.

### A worked pass 1: grouped-query attention

[The GQA paper](https://arxiv.org/abs/2305.13245) lets several query heads share one key head and one value head.

- **X:** fewer key and value heads.
- **Y:** a smaller KV cache, so faster decoding.
- **Z:** some quality, since the heads can store less.

Check Y on paper. Our model with 8 key-value heads stores $2 \times 6 \times 8 \times 32 \times 2 = 6{,}144$ bytes per token, and with 2 heads a quarter of that, 1,536. So the claim holds by counting. Z cannot be counted. It needs an experiment, and that is what to look for in pass 2.

## 2. Checklist for a paper about a language model

**The model**
- Total and *active* parameters? They differ for a mixture of experts (6.33).
- Which attention: full, grouped, latent, linear, or a mix (6.17, 6.35)?
- How many bytes of cache per token (6.12)?

**The training**
- How many tokens, and how many per parameter (6.21)?
- Where does the data come from, and was it checked for overlap with the tests (6.22, 6.20)?
- Is it a base model, or was it trained further, and with which reward (6.25, 6.38)?

**The comparison**
- Do both sides have the same tokens, parameters and tuning effort?
- Was one thing changed at a time (6.19)?
- How many seeds and questions, and what is the range?
- Which scoring rule, and how many examples in the prompt (6.20)?
- One answer per question, or the best of many (6.38)?
- Does a speed claim name the hardware, the batch size and the baseline?

**The claim**
- What result would have proved the authors wrong? Did they try it?
- Does it hold at your size? An effect at 100 billion parameters may be absent in a small model, and the other way round.

## 3. Glossary

| Word | Meaning | Lesson |
|---|---|---|
| Activation memory | Memory for the results that backpropagation needs again | [6.9](../beginner/09-flops-and-memory.md) |
| Aux loss | Extra loss that keeps the experts equally busy | [6.33](../advanced/33-mixture-of-experts.md) |
| Base model | A model that only continues text | [6.25](25-post-training-theory.md) |
| Beam search | Keeps the few most likely beginnings, not just one | [6.11](../beginner/11-decoding.md) |
| Bits per byte | Total surprise per byte of text; fair across tokenizers | [6.20](20-evaluating-base-models.md) |
| BPE | Builds tokens by merging the most frequent pairs | [6.3](../beginner/03-bpe-tokenizer.md) |
| Causal mask | Stops a token from looking at later ones | [6.6](../beginner/06-attention-by-hand.md) |
| Chain of thought | Written steps before the answer | [6.38](../advanced/38-reasoning-models.md) |
| Chinchilla rule | For fixed compute, grow model and data together | [6.21](21-scaling-laws.md) |
| Contamination | Test text inside the training data | [6.20](20-evaluating-base-models.md) |
| Continuous batching | New requests join a running batch | [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) |
| DDP | Every GPU has the whole model and a part of the batch | [6.24](24-many-gpus.md) |
| Distillation | A small model learns from the outputs of a larger one | [6.26](26-distillation.md) |
| FlashAttention | Exact attention without storing the full score matrix | [6.15](15-fast-attention.md) |
| FLOP | One addition or multiplication of decimal numbers | [6.9](../beginner/09-flops-and-memory.md) |
| FSDP, ZeRO | Each GPU stores only a part of the training state | [6.24](24-many-gpus.md) |
| GQA, MQA | Several query heads share key and value heads | [6.17](17-smaller-attention.md) |
| GRPO | Reinforcement learning with the group average as baseline | [7.35](../../07-llm-applications/advanced/35-grpo.md) |
| KL divergence | How far one distribution is from another | lesson 2.22 |
| KV cache | Stored keys and values of earlier tokens | [6.12](../beginner/12-kv-cache.md) |
| Logits | Raw scores before the softmax | [6.4](../beginner/04-neural-next-token.md) |
| LoRA | Trains a small low-rank change to frozen weights | [7.30](../../07-llm-applications/advanced/30-lora.md) |
| LSTM | Recurrent network with gates that protect its memory | [6.34](../advanced/34-recurrent-networks.md) |
| MFU | Share of the peak speed that training really uses | [6.9](../beginner/09-flops-and-memory.md) |
| MinHash | Short fingerprints that reveal near-copies | [6.22](22-pretraining-data.md) |
| Min-p | Drops tokens far less likely than the best one | [6.11](../beginner/11-decoding.md) |
| MLA | Stores a small compressed vector in place of keys and values | [6.17](17-smaller-attention.md) |
| Mixture of experts | Each token uses only a few of many feed-forward parts | [6.33](../advanced/33-mixture-of-experts.md) |
| Multi-token prediction | Also trains the model on tokens further ahead | [6.30](30-speculative-decoding.md) |
| ORM, PRM | Reward for the final answer, or for every step | [6.38](../advanced/38-reasoning-models.md) |
| Paged attention | Keeps the KV cache in small blocks, like computer memory | [6.29](29-serving-internals.md) |
| Perplexity | $e$ to the power of the loss per token | [6.2](../beginner/02-bigram-model.md) |
| Prefill, decode | Reading the prompt, then writing token by token | [6.29](29-serving-internals.md) |
| Residual stream | The vector that every layer reads and adds to | [6.8](../beginner/08-transformer-block.md) |
| Reward model | Predicts which answer people prefer | [6.25](25-post-training-theory.md) |
| RLVR | Reinforcement learning with rewards that code can check | [6.38](../advanced/38-reasoning-models.md) |
| RMSNorm | Divides a vector by its root mean square | [6.8](../beginner/08-transformer-block.md) |
| RoPE | Encodes positions by rotating queries and keys | [6.7](../beginner/07-heads-and-rope.md) |
| Self-consistency | Many chains, then a vote | [6.38](../advanced/38-reasoning-models.md) |
| Speculative decoding | A small model proposes tokens, the large one checks them | [6.30](30-speculative-decoding.md) |
| State space model | Carries a fixed-size state along the text | [6.35](../advanced/35-hybrids.md) |
| SwiGLU | Feed-forward layer in which one half gates the other | [6.8](../beginner/08-transformer-block.md) |
| Weight tying | One matrix for reading tokens and predicting them | [6.4](../beginner/04-neural-next-token.md) |

## 4. Timeline

Read it as a chain: each entry answers a problem that the earlier ones left open. Dates are the first arXiv version, or the month the model page was created. All links were checked on 23 December 2026.

| Date | Work | Problem it answered | Lesson |
|---|---|---|---|
| Sep 2014 | [Attention for translation](https://arxiv.org/abs/1409.0473) (Bahdanau) | One vector is too small for a long sentence | 6.34 |
| Sep 2014 | [Sequence to sequence](https://arxiv.org/abs/1409.3215) (Sutskever) | Input and output of different lengths | 6.34 |
| Mar 2015 | [Distillation](https://arxiv.org/abs/1503.02531) (Hinton) | Large models are costly to use | 6.26 |
| Aug 2015 | [BPE for text](https://arxiv.org/abs/1508.07909) (Sennrich) | Unknown words | 6.3 |
| Jan 2017 | [Sparse mixture of experts](https://arxiv.org/abs/1701.06538) (Shazeer) | More parameters without more work per token | 6.33 |
| Jun 2017 | [Transformer](https://arxiv.org/abs/1706.03762) (Vaswani) | Recurrence cannot run in parallel over the text | 6.6, 6.8 |
| Oct 2018 | [BERT](https://arxiv.org/abs/1810.04805) (Devlin) | Learning from unlabelled text, reading in both directions | 6.10 |
| Oct 2019 | [ZeRO](https://arxiv.org/abs/1910.02054) (Rajbhandari) | The training state does not fit on one GPU | 6.24 |
| Nov 2019 | [Multi-query attention](https://arxiv.org/abs/1911.02150) (Shazeer) | Reading the KV cache slows decoding | 6.17 |
| Jan 2020 | [Scaling laws](https://arxiv.org/abs/2001.08361) (Kaplan) | How large should the next model be? | 6.21 |
| May 2020 | [GPT-3](https://arxiv.org/abs/2005.14165) (Brown) | Every task needed its own training | 6.20 |
| Jun 2020 | [Linear attention](https://arxiv.org/abs/2006.16236) (Katharopoulos) | The cost of attention grows with length squared | 6.35 |
| Apr 2021 | [RoPE](https://arxiv.org/abs/2104.09864) (Su) | Scores should depend on distance | 6.7 |
| Jan 2022 | [Chain of thought](https://arxiv.org/abs/2201.11903) (Wei) | One pass is not enough for several steps | 6.38 |
| Mar 2022 | [InstructGPT](https://arxiv.org/abs/2203.02155) (Ouyang) | A base model does not follow instructions | 6.25 |
| Mar 2022 | [Chinchilla](https://arxiv.org/abs/2203.15556) (Hoffmann) | Large models had seen too little data | 6.21 |
| May 2022 | [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao) | Memory traffic, not arithmetic, limits attention | 6.15 |
| Oct 2022 | [GPTQ](https://arxiv.org/abs/2210.17323) (Frantar) | Large models do not fit in small memory | 6.28 |
| Nov 2022 | [Speculative decoding](https://arxiv.org/abs/2211.17192) (Leviathan) | Decoding makes one token at a time | 6.30 |
| Feb 2023 | [LLaMA](https://arxiv.org/abs/2302.13971) (Touvron) | A strong model from public data only | 6.8 |
| May 2023 | [DPO](https://arxiv.org/abs/2305.18290) (Rafailov) | Training on preferences needed a reward model and RL | 7.33 |
| Sep 2023 | [Paged attention](https://arxiv.org/abs/2309.06180) (Kwon) | Reserved cache memory stays empty | 6.29 |
| Dec 2023 | [Mamba](https://arxiv.org/abs/2312.00752) (Gu) | State space models could not choose what to remember | 6.35 |
| Feb 2024 | [DeepSeekMath, GRPO](https://arxiv.org/abs/2402.03300) (Shao) | PPO needs a second network | 7.35 |
| May 2024 | [DeepSeek-V2, MLA](https://arxiv.org/abs/2405.04434) | Sharing heads saves memory but can cost quality | 6.17 |
| Sep 2024 | [o1](https://openai.com/index/learning-to-reason-with-llms/) (OpenAI post) | Written steps were prompted, not trained at scale | 6.38 |
| Dec 2024 | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | Training a very large model at a lower cost | 6.33, 6.30 |
| Jan 2025 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | An open recipe for reasoning | 6.38 |
| Sep 2025 | [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (model page) | Linear attention alone recalls poorly, so mix both | 6.35 |
| Apr 2026 | [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) (model page) | The cache at a context of a million tokens | 6.17, 6.35, 6.36 |

### Four moves that come back

1. **Share or compress** something that is stored: MQA, MLA, GPTQ.
2. **Use only a part** of the model for each token: mixture of experts.
3. **Do the same maths in a better order**: FlashAttention, paged attention, speculative decoding.
4. **Change what the model is rewarded for**: InstructGPT, DPO, R1.

When a new paper appears, ask which move it makes, and what the older method did better. That is usually the price.
