# Model card: fill in

Date: fill in. Commit of the settings: fill in. Commit of the results: fill in.

## What it is

| | |
|---|---|
| Name | |
| Kind | base language model that continues short English stories; not an assistant, follows no instructions |
| Architecture | layers, width, heads, key-value heads, norm, positions, feed-forward, context |
| Parameters | total, and in the blocks' linear layers |
| Tokenizer | own byte-level BPE, 4,096 tokens, one special token, learned on training text only |
| Training data | TinyStories (`roneneldan/TinyStories`, CDLA-Sharing-1.0), tokens used |
| Training compute | FLOPs by 6ND per run, number of runs |
| Licence of the weights | fill in, and check that it is allowed by the data licence |

## How it was chosen

| | |
|---|---|
| FLOP budget C, and where it comes from | |
| Sizes tried, budgets tried | |
| Bottom of each IsoFLOP bowl, and whether it was inside the grid | |
| Exponent, predicted N at C, chosen width | |
| Rungs kept from project 2, and why | |

## Results on validation

| Model | Bits per byte, seeds 0, 1, 2 | Mean | Spread |
|---|---|---|---|
| Project 1 | | | |
| Final | | | |
| Pass mark 1: every final seed below every project 1 seed | | | |

| Copy | Bits per byte | Change | Max logit difference | Size of block weights |
|---|---|---|---|---|
| Full | | | | |
| int8, group 64 (pass mark 2) | | | | |
| int4, group 64 | | | | |
| int4, group 128 | | | | |

| Speculative decoding | |
|---|---|
| Draft: layers, width, parameters, tokens | |
| Greedy output equal to the target on every prompt (pass mark 3) | |
| Acceptance rate, tokens per target call, formula | |

## Data checks

| | |
|---|---|
| Share of validation 13-grams found in training text, and how much training text was searched | |
| Blind reading: prompts, which model was preferred how often, by whom | |
| Incidents during training, and what was done | |

## Limits

- What the model must not be used for:
- Where it fails (quote two samples):
- What these tests cannot tell you:

## Cost sheet

| Line | Sum | FLOPs | Hours on your device |
|---|---|---|---|
| Size search | | | |
| Draft | | | |
| Final, three seeds | | | |
| Total | | | |
| Project 1, for comparison | | | |
| Training memory, fp32 with AdamW | | | |
| KV cache per token, and at full context | | | |
