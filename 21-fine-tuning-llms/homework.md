# Homework: Module 21, Fine-Tuning LLMs in Practice

One block per lesson. Read the lesson first, then do the task.

## 01. When to Fine-Tune (and When Not To)

Lesson: [01-when-to-fine-tune.md](01-when-to-fine-tune.md)

Take one LLM feature you actually work on (or a realistic hypothetical) and write a one-page
fine-tune decision memo. List every failure mode you've seen, and for each, label it *knowledge*,
*behavior*, or *phrasing*, then assign the right lever (RAG / fine-tune / prompt). At the bottom,
answer the three gate questions: (1) What held-out eval would prove a fine-tune helped, and what's
the current baseline number on it? (2) How many clean demonstrations can you realistically produce,
and where do they come from? (3) Why can't prompting + RAG close this specific gap? If you can't
answer all three concretely, your conclusion is "not yet — fix prompts and retrieval first," and you
just saved yourself a wasted week. If you can, you've written the spec for the rest of this course.

## 02. Data Preparation: The Part That Actually Decides Your Result

Lesson: [02-data-preparation.md](02-data-preparation.md)

Build and validate a small SFT dataset for a task you care about. (1) Assemble ~200 examples in the
`messages` format — hand-written, converted from ShareGPT, or generated from a stronger model. (2)
Write a validator that runs on *every* row: assert the schema, that assistant content is non-empty,
and (if structured output) that it parses. Print how many rows fail — fix or drop them. (3) Render
three rows with `apply_chat_template(..., add_generation_prompt=False)` and read the raw string:
confirm the role markers and EOS token look right for your model. (4) Do a seeded 90/10 split, dedup
eval against train, and print the token-length distribution (`len(tok(text).input_ids)`) so you can
pick a sane `max_length` next lesson. You now have a training-ready, contamination-checked dataset —
the deliverable that decides everything downstream.

## 03. LoRA and QLoRA: Fine-Tuning on One GPU

Lesson: [03-lora-and-qlora.md](03-lora-and-qlora.md)

Instrument the memory difference yourself on a small model (`Qwen/Qwen2.5-0.5B-Instruct` runs
anywhere). Load it three ways and, for each, count trainable parameters and peak memory: (1) plain,
all params trainable (full FT); (2) with a `LoraConfig(r=16, target_modules="all-linear")`; (3) with
`BitsAndBytesConfig(load_in_4bit=True)` + the same LoRA. Use
`model.print_trainable_parameters()` (PEFT prints trainable / total and the percentage) and, on CUDA,
`torch.cuda.max_memory_allocated()`. Confirm LoRA trains well under ~1% of parameters, and that the
4-bit base slashes the resident weight memory. Then sweep `r ∈ {4, 16, 64}` and watch trainable-param
count scale linearly with `r` while base memory stays flat — the concrete picture of why the whole
field fine-tunes this way.

## 04. The Training Run: A Real SFT Loop

Lesson: [04-the-training-run.md](04-the-training-run.md)

Run the small-model validation loop end to end. Load `Qwen/Qwen2.5-0.5B-Instruct`, take ~100 rows of
your Lesson 02 dataset, and train 2 epochs with `lr=2e-4`, `eval_strategy="steps"`, `eval_steps=20`,
and `report_to="none"` (or wandb if you have it). Do three things: (1) capture greedy generations on 5
fixed held-out prompts *before* training and *after* — do the outputs move toward your target
behavior? (2) Plot or print train vs eval loss and identify whether you overfit — then deliberately
crank epochs to 10 and watch eval loss turn upward to *see* overfitting happen. (3) Break the run on
purpose: set `lr=5e-3` and confirm the loss spikes/diverges so you recognize the signature. You'll
finish able to read a loss curve and diagnose a run without re-reading this lesson.

## 05. Preference Tuning: Beyond SFT with DPO

Lesson: [05-preference-tuning.md](05-preference-tuning.md)

Build a tiny preference dataset and run DPO on the model you SFT'd in Lesson 04. (1) Take 50 held-out
prompts, sample two completions each from your SFT model (temperature ~0.8), and label the better one
— by hand, or with a strong LLM as judge using a fixed rubric (concise + correct + valid format).
Write them as `{prompt, chosen, rejected}`. (2) Run `DPOTrainer` for 1 epoch at `lr=5e-6`,
`beta=0.1`, logging `rewards/margins` and `rewards/accuracies`. (3) Sweep `beta ∈ {0.05, 0.1, 0.5}`
and, for each, generate on your fixed eval prompts — find the setting where the chosen-style behavior
strengthens *without* the outputs degenerating (repetition, truncation, weirdness). You'll feel
directly how `beta` trades preference-following against staying close to the reference — the single
most important thing to internalize about preference tuning.

## 06. Evaluation: Did It Actually Improve?

Lesson: [06-evaluation.md](06-evaluation.md)

Build the eval harness before you touch the model. (1) Freeze a held-out eval set of ~100+ examples
from your task and dedup it against your training data (assert zero overlap, including near-matches).
(2) Run the *base* model and record your task metric — this is the baseline; write it down. (3) Run
your Lesson 04 fine-tune on the same eval and compute the delta. (4) Add an LLM-as-judge win rate:
for 30 open-ended prompts, generate from base and fine-tune, and have a strong judge pick the winner
in *both* orders — report the win rate and check whether swapping order changes the answer (that's
position bias in action). (5) Run a 10-prompt general-capability probe on both models and confirm the
fine-tune didn't regress. If your fine-tune wins on task, holds on general capability, and the win
survives a clean, uncontaminated eval — you have a shippable result and the evidence to prove it.

## 07. Serving, Quantization, and an End-to-End Project

Lesson: [07-serving-and-project.md](07-serving-and-project.md)

Ship the project end to end at small scale. Take your Lesson 04 fine-tune and: (1) **merge** it —
`AutoPeftModelForCausalLM` → `merge_and_unload()` → `save_pretrained` — and confirm the merged model
loads and generates. (2) **Quantize** the merged model (AWQ if you have a GPU, GGUF via `llama.cpp`
locally otherwise) and run the **parity check**: re-run your Lesson 06 task metric on the quantized
model and record the drop — accept only if it's within a point or two. (3) If you have a GPU, serve
two adapters at once with `vllm serve --enable-lora --lora-modules a=... b=...` and hit each by name
to see per-request adapter selection working. Write a one-paragraph deployment note: merged or
adapter, which quantization, the parity-check numbers, and the base-vs-fine-tune eval delta. That
note is the artifact a team actually reviews before a fine-tune goes to production — and completing
it means you've run the full applied fine-tuning loop, decision to deployment.
