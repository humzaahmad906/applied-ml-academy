<p align="center">
  <img width="100%" src="images/banner.svg" alt="LLMs from Scratch cover">
</p>

<h1 align="center">6. LLMs from Scratch</h1>

<p align="center">Build a language model piece by piece: tokenizer, attention, training, scaling, serving, reasoning, and a look inside.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [6.1 Counting: the Bigram Model](01-bigram-model.md) |
| Size | 32 lessons, 3 of them projects |
| Level | Advanced |
| Before you start | Course 2 and lessons 5.1 to 5.12. |
| Tools used | PyTorch, regex, Transformers |
| Code | [code/](code/) |

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Do the sums on paper before you read the answer.
3. Run the scripts yourself. A lesson gives the command and says how to read the result.
4. Do the exercises, then open the answers.
5. Build the projects. They put the lessons of each part together.

<a id="lessons"></a>
## Lessons

### Part 1

- 6.1 [Counting: the Bigram Model](01-bigram-model.md)
- 6.2 [A Byte-Level BPE Tokenizer](02-bpe-tokenizer.md)
- 6.3 [From Counts to a Trained Model](03-neural-next-token.md)
- 6.3b [Word Vectors](03b-word-vectors.md)
- 6.4 [Attention by Hand](04-attention-by-hand.md)
- 6.5 [Many Heads and Positions: RoPE and Long Context](05-heads-and-rope.md)
- 6.6 [The Transformer Block](06-transformer-block.md)
- 6.7 [Counting the Cost: FLOPs and Memory](07-flops-and-memory.md)
- 6.8 [Training the Model](08-training-loop.md)
- 6.8b [Encoders: BERT, Labels and Tags](08b-encoders.md)
- 6.9 [Choosing the Next Token](09-decoding.md)
- 6.10 [The KV Cache](10-kv-cache.md)
- 6.11 **[Project 1: A Story Model from Scratch](11-project-story-model.md)**

### Part 2

- 6.12 [Fast Attention](12-fast-attention.md)
- 6.13 [Smaller Attention: MQA, GQA, MLA and Windows](13-smaller-attention.md)
- 6.14 [Before Attention: Recurrent Networks, LSTM and Seq2seq](14-recurrent-networks.md)
- 6.15 [Linear Attention, State Space Models and Hybrids](15-hybrids.md)
- 6.16 [Mixture of Experts](16-mixture-of-experts.md)
- 6.16b [Sparse Attention and New Residual Paths](16b-sparse-attention-and-new-residuals.md)
- 6.17 **[Project 2: Faster and Better](17-project-modern-model.md)**

### Part 3

- 6.18 [Scaling Laws](18-scaling-laws.md)
- 6.19 [Data for Pretraining](19-pretraining-data.md)
- 6.20 [Training on Many GPUs in PyTorch](20-many-gpus.md)
- 6.21 [Quantised Inference](21-quantised-inference.md)
- 6.22 [Serving Internals](22-serving-internals.md)
- 6.23 [Speculative Decoding and Multi-Token Prediction](23-speculative-decoding.md)
- 6.24 [From Base Model to Assistant: the Theory](24-post-training-theory.md)
- 6.25 [Distillation](25-distillation.md)
- 6.26 [Reasoning Models and Test-Time Compute](26-reasoning-models.md)
- 6.27 [Evaluating a Base Model](27-evaluating-base-models.md)
- 6.27b [Looking Inside a Model](27b-looking-inside-a-model.md)
- 6.28 **[Final Project: The Best Model for a Fixed Budget](28-final-project.md)**

### Extra

- [Appendix: Papers, Glossary and Timeline](appendix-papers-glossary-timeline.md)
