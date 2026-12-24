# 6.18 Reading Papers, with a Glossary and a Timeline

Every idea in the last few lessons came from a paper that reported a gain. Papers arrive faster than anyone can read them, and the gain is often measured at a size, a budget or a baseline that is not yours. This lesson gives you a way to read one quickly, a list of questions to ask it, a glossary with the lesson that explains each word, and a short history. Then Project 2 tests five such claims on your own model.

By the end you will be able to:

- read a paper in three passes, and write "They change X, so that Y gets better, and pay with Z"
- check a claim on paper before you trust it
- ask the checklist questions of any report about a language model
- find the lesson that explains a word

**You need:** lessons [6.15](15-fast-attention.md) and [6.17](17-smaller-attention.md); the checklist names later lessons too, and you can come back to it. **Time:** about 1.5 hours.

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

### Pass 2 on the same paper

Now read the experiments with one question: what was held equal, and what was not? (Paper read on 24 December 2026.)

**Held equal.** The authors do not train GQA from scratch. They take a trained T5-XXL, average its key and value heads into groups, and train on with 5% of the original steps, on the original data. So the old and new models share their history. The lab of lesson 6.17 does the same to our model.

**Not shown.** Table 1 calls only the MQA and GQA models "5% uptrained". It names no extra steps for the MHA model. If it had none, part of the closeness could come from more training. That is why our lab trains the 8-head control for the same extra steps. The paper reports no spread over seeds, so we cannot tell whether 47.1 against 47.2 is a real difference.

**What the authors say themselves.** Read the limitations. Here they say that they did not compare with a GQA model trained from scratch, that the Rouge score they use for summaries is flawed, and that they tested only encoder-decoder models. Ours has no encoder.

So pass 2 supports a narrow claim: a large trained T5 can be converted cheaply, at a small cost on these tasks. It cannot say what GQA costs in a 6-layer model trained from scratch on stories. Only an experiment on your model can. That is rung E of [Project 2](19-project-modern-model.md).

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
| Cross-attention | Queries from one text, keys and values from another | [6.23](23-encoders.md) |
| DDP | Every GPU has the whole model and a part of the batch | [6.24](24-many-gpus.md) |
| Diffusion language model | Repairs a block of blanks in a few passes | [NEW-2](../advanced/NEW-2-diffusion-language-models.md) |
| Distillation | A small model learns from the outputs of a larger one | [6.26](26-distillation.md) |
| FlashAttention | Exact attention without storing the full score matrix | [6.15](15-fast-attention.md) |
| FLOP | One addition or multiplication of decimal numbers | [6.9](../beginner/09-flops-and-memory.md) |
| FSDP, ZeRO | Each GPU stores only a part of the training state | [6.24](24-many-gpus.md) |
| GQA, MQA | Several query heads share key and value heads | [6.17](17-smaller-attention.md) |
| GRPO | Reinforcement learning with the group average as baseline | [7.35](../../07-llm-applications/advanced/35-grpo.md) |
| Hybrid | A few attention layers among many layers with a fixed-size state | [6.35](../advanced/35-hybrids.md) |
| KL divergence | How far one distribution is from another | lesson 2.22 |
| KV cache | Stored keys and values of earlier tokens | [6.12](../beginner/12-kv-cache.md) |
| LatentMoE | Experts work on a smaller copy of the token | [6.33](../advanced/33-mixture-of-experts.md) |
| Logits | Raw scores before the softmax | [6.4](../beginner/04-neural-next-token.md) |
| Loop transformer | Runs the same middle layers more than once | [NEW-3](../advanced/NEW-3-open-models-side-by-side.md) |
| LoRA | Trains a small low-rank change to frozen weights | [7.30](../../07-llm-applications/advanced/30-lora.md) |
| LSTM | Recurrent network with gates that protect its memory | [6.34](../advanced/34-recurrent-networks.md) |
| MFU | Share of the peak speed that training really uses | [6.9](../beginner/09-flops-and-memory.md) |
| MinHash | Short fingerprints that reveal near-copies | [6.22](22-pretraining-data.md) |
| Min-p | Drops tokens far less likely than the best one | [6.11](../beginner/11-decoding.md) |
| MLA | Stores a small compressed vector in place of keys and values | [6.17](17-smaller-attention.md) |
| Mixture of experts | Each token uses only a few of many feed-forward parts | [6.33](../advanced/33-mixture-of-experts.md) |
| Multi-token prediction | Also trains the model on tokens further ahead | [6.30](30-speculative-decoding.md) |
| N-gram memory | A table looked up by the last two or three tokens | [NEW-3](../advanced/NEW-3-open-models-side-by-side.md) |
| ORM, PRM | Reward for the final answer, or for every step | [6.38](../advanced/38-reasoning-models.md) |
| Paged attention | Keeps the KV cache in small blocks, like computer memory | [6.29](29-serving-internals.md) |
| Perplexity | $e$ to the power of the loss per token | [6.2](../beginner/02-bigram-model.md) |
| Prefill, decode | Reading the prompt, then writing token by token | [6.29](29-serving-internals.md) |
| QK-norm | Normalises queries and keys before they are compared | [NEW-1](NEW-1-what-changed-since-gpt-2.md) |
| Residual stream | The vector that every layer reads and adds to | [6.8](../beginner/08-transformer-block.md) |
| Reward model | Predicts which answer people prefer | [6.25](25-post-training-theory.md) |
| RLVR | Reinforcement learning with rewards that code can check | [6.38](../advanced/38-reasoning-models.md) |
| RMSNorm | Divides a vector by its root mean square | [6.8](../beginner/08-transformer-block.md) |
| RoPE | Encodes positions by rotating queries and keys | [6.7](../beginner/07-heads-and-rope.md) |
| Sandwich norm | A norm before and after each part of the block | [NEW-1](NEW-1-what-changed-since-gpt-2.md) |
| Self-consistency | Many chains, then a vote | [6.38](../advanced/38-reasoning-models.md) |
| Speculative decoding | A small model proposes tokens, the large one checks them | [6.30](30-speculative-decoding.md) |
| State space model | Carries a fixed-size state along the text | [6.35](../advanced/35-hybrids.md) |
| SwiGLU | Feed-forward layer in which one half gates the other | [6.8](../beginner/08-transformer-block.md) |
| Weight tying | One matrix for reading tokens and predicting them | [6.4](../beginner/04-neural-next-token.md) |

## 4. Timeline

Read it as a chain: each entry answers a problem that the earlier ones left open. Dates are the first arXiv version, or the month the model page was created. All links were checked on 23 or 25 December 2026.

| Date | Work | Problem it answered | Lesson |
|---|---|---|---|
| Sep 2014 | [Attention for translation](https://arxiv.org/abs/1409.0473) (Bahdanau) | One vector is too small for a long sentence | 6.34 |
| Sep 2014 | [Sequence to sequence](https://arxiv.org/abs/1409.3215) (Sutskever) | Input and output of different lengths | 6.34 |
| Mar 2015 | [Distillation](https://arxiv.org/abs/1503.02531) (Hinton) | Large models are costly to use | 6.26 |
| Aug 2015 | [BPE for text](https://arxiv.org/abs/1508.07909) (Sennrich) | Unknown words | 6.3 |
| Jan 2017 | [Sparse mixture of experts](https://arxiv.org/abs/1701.06538) (Shazeer) | More parameters without more work per token | 6.33 |
| Jun 2017 | [Transformer](https://arxiv.org/abs/1706.03762) (Vaswani) | Recurrence cannot run in parallel over the text | 6.6, 6.8 |
| Oct 2018 | [BERT](https://arxiv.org/abs/1810.04805) (Devlin) | Learning from unlabelled text, reading in both directions | 6.23 |
| Oct 2019 | [ZeRO](https://arxiv.org/abs/1910.02054) (Rajbhandari) | The training state does not fit on one GPU | 6.24 |
| Nov 2019 | [Multi-query attention](https://arxiv.org/abs/1911.02150) (Shazeer) | Reading the KV cache slows decoding | 6.17 |
| Jan 2020 | [Scaling laws](https://arxiv.org/abs/2001.08361) (Kaplan) | How large should the next model be? | 6.21 |
| May 2020 | [GPT-3](https://arxiv.org/abs/2005.14165) (Brown) | Every task needed its own training | 6.20 |
| Jun 2020 | [Linear attention](https://arxiv.org/abs/2006.16236) (Katharopoulos) | The cost of attention grows with length squared | 6.35 |
| Oct 2020 | [QK-norm](https://arxiv.org/abs/2010.04245) (Henry) | Attention scores grow without limit | NEW-1 |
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
| Feb 2025 | [LLaDA](https://arxiv.org/abs/2502.09992) (Nie) | Writing takes one pass per token | NEW-2 |
| Mar 2025 | [RWKV-7](https://arxiv.org/abs/2503.14456) (Peng) | A state of fixed size with better writing | 6.35 |
| Aug 2025 | [gpt-oss](https://arxiv.org/abs/2508.10925) (OpenAI) | A strong open model that runs on one GPU | NEW-1 |
| Sep 2025 | [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (model page) | Linear attention alone recalls poorly, so mix both | 6.35 |
| Jan 2026 | [Engram](https://arxiv.org/abs/2601.07372) (Cheng) | Facts and phrases are computed again each time | NEW-3 |
| Apr 2026 | [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) (model page) | The cache at a context of a million tokens | 6.17, 6.35, 6.36 |
| Sep 2026 | [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) | Reading long prompts again and again | 6.17, 6.36 |
| Dec 2026 | [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (model page) | More depth without more weights | NEW-3 |

### Four moves that come back

1. **Share or compress** something that is stored: MQA, MLA, GPTQ.
2. **Use only a part** of the model for each token: mixture of experts.
3. **Do the same maths in a better order**: FlashAttention, paged attention, speculative decoding.
4. **Change what the model is rewarded for**: InstructGPT, DPO, R1.

When a new paper appears, ask which move it makes, and what the older method did better. That is usually the price.

## Exercises

**1. Pass 1.** Read the abstract and figures of the [FlashAttention paper](https://arxiv.org/abs/2205.14135). Write its X, Y and Z. (Answer: X is computing attention in tiles that stay on the chip, with an online softmax. Y is less memory traffic, so more speed, and memory that grows with the length and not with its square. Z is not exactness, because the result is the same up to rounding. The price is a more complex kernel for each kind of hardware, and scores that are computed again in the backward pass. The abstract does not name this price. You find it in the method, which is why pass 2 exists.)

**2. Check a claim on paper.** The [multi-query paper](https://arxiv.org/abs/1911.02150) says that sharing one key head and one value head makes the stored keys and values much smaller. Test this with our model: 6 layers, 8 heads of 32 numbers, 2 bytes each. What can you not test this way? (Answer: $2 \times 6 \times 1 \times 32 \times 2 = 768$ bytes per token against 6,144, so 8 times smaller. The abstract also says that quality drops only a little. Counting cannot test that.)

**3. Use the checklist.** Read only the abstract of [DeepSeek-V3](https://arxiv.org/abs/2412.19437), from the timeline. Which questions of section 2 does it answer, and which can you not answer from it? (Answer: it gives 671 billion parameters in total and 37 billion active, the kind of attention, which is MLA, and 14.8 trillion training tokens. That is about 22 tokens per parameter in total and 400 per active one. It also says that the model was trained further, with supervised fine-tuning and reinforcement learning. It does not say whether the data was checked for overlap with the tests, which scoring rule was used, how many seeds or questions there were, or whether the other models got the same tuning effort. For these you need the report itself, and it may not answer all of them.)

## Check yourself

<details>
<summary>You cannot find Z in a paper. Does the method cost nothing?</summary>

Probably not. Look at what the older method did better, at the limitations, and at what the comparison left out. If you still find nothing, write "price not reported", not "free".
</details>

<details>
<summary>Which part of the GQA claim can you check without a computer, and which not?</summary>

The size of the cache is a count, so you can check it on paper. The loss in quality depends on the model, the data and the training. It needs an experiment.
</details>

<details>
<summary>A paper shows a clear gain at 100 billion parameters. Should you add the change to a 6-million-parameter model?</summary>

Not on that evidence alone. The effect may be absent at your size, or the other way round. Test it with the same tokens, the same number of parameters and several seeds.
</details>

## Summary

- Pass 1 ends with one sentence: they change X, so that Y gets better, and pay with Z. If you do not need Y, stop.
- Count what can be counted. A claim about memory can often be checked by hand; a claim about quality needs an experiment.
- In pass 2, ask what was held equal, and read what the authors say they did not test.
- A result belongs to its size, budget and baseline. Yours are different, so test it on your model.

**Next: [6.19 Project 2: Faster and Better](19-project-modern-model.md).** You can read a claim and find what it hides. Now test the claims of five papers on your own model, one change at a time.
