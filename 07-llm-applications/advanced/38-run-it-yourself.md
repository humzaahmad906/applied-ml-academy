# 7.38 Run Your Tuned Model Yourself

Training is finished and lesson 7.37 says that the model is better. On disk you have a folder with a small adapter in it. Your users need a program that answers, on a server, a laptop or a phone.

Between the two lie several file conversions, and each can undo what the training gained without an error message.

By the end you will be able to:

- say what is in each file, and why a missing chat template ruins a good model
- choose between keeping the adapter and merging it, with a memory sum
- read names such as Q4_K_M, and work out file sizes by hand
- explain, on two weights, how calibration data changes the rounding
- serve the model with vLLM, llama.cpp, Ollama or MLX
- test the converted file against the model you approved

**You need:** lessons [7.30](30-training-data.md) (templates), [7.31](31-lora.md) (LoRA), [7.32](32-qlora-and-memory.md) (quantizing) and [7.37](37-did-it-get-better.md) (comparing models). **Time:** about 2 hours, plus downloads.

The code is in [`code/run_it_yourself_lab.py`](../code/run_it_yourself_lab.py). It has not been run on a real model yet. The sums need only plain Python:

> Run it yourself: `python code/run_it_yourself_lab.py sums && python code/run_it_yourself_lab.py rounding`

All commands, flags and licences below were read in the official pages on 23 December 2026. If a command fails, open the linked page first.

## 1. A good model that answers badly

An example. You tune Qwen2.5-1.5B-Instruct to write SQL. It passes your test. You convert it, load it into a local program and type "How many users?". It chats, then invents a second question and answers that too. The weights are fine. The model is reading a different text from the one it was trained on. A chat model reads one long row of tokens, written by the **chat template** (lesson 7.30). For this model, one question becomes:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
How many users?<|im_end|>
<|im_start|>assistant
```

If the program sends only `How many users?`, nothing says that a question has ended or that an answer should begin. So the model does what it does with any loose sentence: it continues it.

Look at the first two lines as well. You sent no system message, and the template [added one by itself](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer_config.json). If your training rows had no system message, the model saw this sentence in every row. Leave it out, and the model reads a text it never saw in training.

So you must carry four things to the new machine:

| Part | File | What goes wrong without it |
|---|---|---|
| The adapter | `adapter_model.safetensors`, `adapter_config.json` | Nothing was tuned |
| The exact base model | its own weights, named in `adapter_config.json` | The adapter corrects the wrong weights (lesson 7.31) |
| The tokenizer | `tokenizer.json`, `tokenizer_config.json` | The same text becomes other tokens |
| The template and the end token | `chat_template.jinja` or `tokenizer_config.json`, and `generation_config.json` | Wrong format, or an answer that never stops |

The [PEFT library saves](https://huggingface.co/docs/peft/developer_guides/checkpoint) only the first row. The others are easy to forget, because during training they were already in memory.

## 2. Keep the adapter, or merge it?

Lesson 7.37 showed that merging, $W' = W + s\,BA$, changes nothing on paper. So the choice is about memory and tools.

Take Qwen2.5-7B-Instruct with 7,615,616,512 weights. At 2 bytes each, that is 15.23 GB.

A LoRA pair on a layer with $n$ inputs and $m$ outputs has $r(n + m)$ numbers. In one block, with width 3,584, inner width 18,944 and 512 numbers for keys and for values, the seven linear layers add up to

$$
2(3{,}584 + 3{,}584) + 2(3{,}584 + 512) + 3(3{,}584 + 18{,}944) = 90{,}112
$$

Times rank 16 and 28 blocks, that is 40,370,176 numbers, or 81 MB in 16 bits.

Suppose ten customers each have their own tuned model:

$$
\text{ten merged copies: } 10 \times 15.23 = 152.3 \text{ GB}
$$

$$
\text{one base, ten adapters: } 15.23 + 10 \times 0.081 = 16.0 \text{ GB}
$$

The second fits on one 24 GB card, with a few gigabytes left for the KV cache (lesson [7.18](../intermediate/18-serving-and-cost.md)). With one model the two are nearly equal, and merging saves the extra multiplication in every layer.

Requests for different customers can also share one batch, because they all read the same base weights.

**Merge** if you serve one model, want a quantized file, or use a program that cannot load adapters. **Keep the adapter** if several share a base, or if you want to replace one without touching the rest.

### Merging, with everything it needs

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "adapter").merge_and_unload(safe_merge=True)
model.save_pretrained("merged")
AutoTokenizer.from_pretrained("adapter").save_pretrained("merged")
```

Load the base in 16 bits, even if you trained with a 4-bit base. The last line copies the tokenizer and the template that you *trained* with. If your training script did not save them next to the adapter, take them from the base model, but only if you changed nothing.

## 3. Many adapters on one server

vLLM can load one base model and several adapters. This follows its [LoRA page](https://docs.vllm.ai/en/latest/features/lora/):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --enable-lora \
    --lora-modules sql-bot=/models/sql-adapter support-bot=/models/support-adapter \
    --max-lora-rank 16 \
    --max-loras 2 \
    --chat-template /models/chat_template.jinja
```

A request picks an adapter by using its name as the model:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "sql-bot", "temperature": 0,
         "messages": [{"role": "user", "content": "How many users?"}]}'
```

Ask for `Qwen/Qwen2.5-7B-Instruct` and you get fluent answers from the untuned base. Log the model name with every request.

Three settings need thought:

- **`--max-lora-rank`** is the largest rank you will load. Match your real maximum, because a larger value wastes memory: by our sum, room for rank 64 takes four times 81 MB, or 323 MB, for each adapter. The [allowed values](https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py) are fixed steps such as 8, 16, 32 and 64. An adapter of rank 12 needs 16.
- **`--max-loras`** is how many different adapters may share one batch. The default is 1. Leave it there and two customers cannot share a step.
- **`--chat-template`** is only needed if the base model's own template is not the one you trained with.

vLLM can also load adapters while it runs. Its page warns that this is a security risk outside a fully trusted environment, so leave it off.

## 4. Smaller files

Lesson 7.32 cut the weights into blocks, kept one scale for each block, and rounded. Here we choose a file and see how calibration changes the rounding. The full theory of quantized inference, including speed, belongs to course 6 (LLMs from Scratch).

### GGUF and its names

**GGUF** is the file format of [llama.cpp](https://github.com/ggml-org/llama.cpp), a program that runs models on ordinary processors, Macs and GPUs. Ollama reads it too. One file holds the weights, the tokenizer, the chat template and the number of the end token.

Take `Q4_K_M` apart:

- **Q4** means that most weights take 4 bits.
- **K** means the "k-quant" layout, where blocks are grouped so that the scales are themselves stored in few bits.
- **M** means a medium mix. In the [original description](https://github.com/ggml-org/llama.cpp/pull/1684), `S` uses the 4-bit type for all layers, and `M` gives a 6-bit type to half of two sensitive groups of layers.

The 4-bit K type stores 256 weights together, in 8 blocks of 32. Each block has a scale and a minimum of 6 bits each, and the group has two 16-bit numbers:

$$
\frac{256 \times 4 + 8 \times (6 + 6) + 2 \times 16}{256} = \frac{1{,}152}{256} = 4.5 \text{ bits per weight}
$$

The file comes out higher, because some layers get more bits. The [llama.cpp page](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) lists averages for Llama 3.1 8B. We use them as estimates for our two models. The sum is weights $\times$ bits $/\,8$, for example $1.544 \times 10^9 \times 4.89 / 8 = 0.94$ GB:

| Type | Bits per weight | Qwen2.5-1.5B | Qwen2.5-7B |
|---|---|---|---|
| F16 | 16.00 | 3.09 GB | 15.23 GB |
| Q8_0 | 8.50 | 1.64 GB | 8.09 GB |
| Q5_K_M | 5.70 | 1.10 GB | 5.43 GB |
| Q4_K_M | 4.89 | 0.94 GB | 4.66 GB |

The KV cache comes on top. By the formula of lesson 7.18, the 1.5B model needs 28,672 bytes per token, so a chat of 4,096 tokens adds 0.12 GB.

**Which one?** Start with Q4_K_M or Q5_K_M if memory is tight, and with Q8_0 if it is not. Section 7 decides.

### Importance: which error hurts?

Rounding makes an error in every weight, and each weight is multiplied by an input. If the inputs are near zero, the error does no harm. If they are large, it does. To know which is which, we run some text through the model and watch the inputs. That text is the **calibration data**. Nothing is trained.

A tiny example. A block has two weights, 1.0 and 0.4. The grid has two steps on each side of zero, and we must choose the step size, 0.5 or 0.4.

- **Step 0.5:** 1.0 is exact. 0.4 becomes 0.5. The errors are 0 and 0.1.
- **Step 0.4:** 1.0 would be 2.5 steps, but the grid ends at 2, so it becomes 0.8. 0.4 is exact. The errors are 0.2 and 0.

If both weights matter equally, the squared errors are 0.01 and 0.04, and step 0.5 wins. Now the calibration data show that the second weight meets inputs five times as large. Its squared error then counts $5^2 = 25$ times:

$$
\text{step 0.5: } 25 \times 0.1^2 = 0.25 \qquad \text{step 0.4: } 1 \times 0.2^2 = 0.04
$$

Step 0.4 wins. Same weights, different data, different file. This is the idea behind the **importance matrix** of llama.cpp.

### GPTQ: let the next weight repair the error

[GPTQ](https://arxiv.org/abs/2210.17323) rounds one weight, looks at the damage to the output, and adjusts the weights that are not rounded yet.

Take $w = (0.44,\ 0.34)$ and a step of 0.1. Plain rounding gives $(0.4,\ 0.3)$. GPTQ rounds the first to 0.4, an error of $e = -0.04$. For an input $(x_1, x_2)$ the output is now off by $e\,x_1$. Can a change $\delta$ in the second weight cancel it? We want the smallest

$$
\sum (e\,x_1 + \delta\,x_2)^2
$$

Set the derivative with respect to $\delta$ to zero:

$$
\delta = -e\,\frac{\sum x_1 x_2}{\sum x_2^2}
$$

**Calibration set one:** inputs $(1, 1)$ and $(2, 1)$. The sums are $1 + 2 = 3$ and $1 + 1 = 2$, so $\delta = 0.04 \times 3/2 = 0.06$. The second weight becomes $0.34 + 0.06 = 0.40$, which stays 0.4. Result: $(0.4,\ 0.4)$.

The correct outputs are 0.78 and 1.22. Plain rounding gives 0.7 and 1.1, a squared error of $0.0064 + 0.0144 = 0.0208$. GPTQ gives 0.8 and 1.2, an error of $0.0004 + 0.0004 = 0.0008$. That is 26 times less.

**Calibration set two:** inputs $(1, -1)$ and $(2, -1)$. Now $\delta = -0.06$, and the second weight becomes 0.28, which rounds to 0.3.

What if you calibrate on set one and your users send set two? The correct outputs are 0.10 and 0.54. The weights $(0.4,\ 0.4)$ give 0 and 0.4, a squared error of $0.0100 + 0.0196 = 0.0296$. Plain rounding gives 0.1 and 0.5, an error of 0.0016. **The wrong calibration text is worse here than none.**

So the vLLM page advises calibration data close to what you will serve, written with your chat template, such as a sample of your training rows. Never use your test rows.

### AWQ: a finer grid where it counts

[AWQ](https://arxiv.org/abs/2306.00978) makes the important weights larger before rounding and divides afterwards. On paper nothing changes, because $(ws)(x/s) = wx$. On the grid, it does.

Take weights $(0.22,\ 0.90)$ that meet inputs $(10,\ 1)$. The correct output is $2.2 + 0.9 = 3.1$. The grid has three steps on each side, and the largest weight sets the step: $0.90 / 3 = 0.30$.

- **Plain.** 0.22 is 0.73 steps and rounds to one, 0.30. The output is $3.0 + 0.9 = 3.9$, off by 0.8.
- **Multiply the first weight by 4.** 0.88 is 2.93 steps, so it rounds to three, 0.90. Divide by 4: 0.225. The output is $2.25 + 0.9 = 3.15$, off by 0.05.

The grid for the first weight became four times finer at no cost. Multiply by 5, and the first weight is 1.10, now the largest. The step grows to 0.367, 0.90 rounds to 0.733, and the output is off by 0.167. So AWQ *searches* for good scales, using the calibration data to see which inputs are large.

## 5. A laptop or a phone

### Convert and quantize

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
python3 -m pip install -r requirements.txt
cmake -B build && cmake --build build --config Release

python convert_hf_to_gguf.py ../merged --outfile sql-bf16.gguf --outtype bf16
./build/bin/llama-imatrix -m sql-bf16.gguf -f calibration.txt --parse-special -o imatrix.gguf
./build/bin/llama-quantize --imatrix imatrix.gguf sql-bf16.gguf sql-Q4_K_M.gguf Q4_K_M
```

`calibration.txt` holds some of your training conversations, already written out with the chat template. `--parse-special` makes the tool read `<|im_start|>` as one token and not as loose characters ([importance matrix page](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md)). Make every other size from the 16-bit file too. The quantize page warns that requantizing can severely reduce quality.

### Serve it and look at the prompt

```bash
./build/bin/llama-server -m sql-Q4_K_M.gguf -c 4096 --port 8080
```

The server takes the template from the GGUF file. Its [`/apply-template` address](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) returns the finished prompt without running the model. So we can compare it with our own tokenizer's prompt:

> Run it yourself: `python code/run_it_yourself_lab.py template merged http://localhost:8080` (use the path to your own merged folder)

It tries one chat without a system message and one with it, and shows the first place where the prompts differ. Fix that before you test anything else.

### Ollama

Ollama wraps a GGUF file in a small recipe, the [Modelfile](https://docs.ollama.com/modelfile). It [does not quantize GGUF files](https://docs.ollama.com/import), so give it the finished one:

```
FROM ./sql-Q4_K_M.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
SYSTEM """You are Qwen, created by Alibaba Cloud. You are a helpful assistant."""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0
PARAMETER num_ctx 4096
```

```bash
ollama create sql-bot -f Modelfile
ollama run sql-bot
ollama show --modelfile sql-bot
```

Ollama's [template page](https://docs.ollama.com/template) says that an imported model has the default template `{{ .Prompt }}`, which sends the user's words with no marks at all. The `SYSTEM` line repeats the sentence that the original template adds by itself. If you trained with your own system message, put that one here. `num_ctx` is the size of the conversation window. For longer chats, follow the version with `.Messages` on the template page.

### A Mac with MLX

MLX is Apple's library for its own chips. [`mlx-lm`](https://github.com/ml-explore/mlx-lm) reads the merged folder directly:

```bash
uv pip install mlx-lm
mlx_lm.convert --model merged --mlx-path sql-mlx-4bit -q --q-bits 4
mlx_lm.server --model sql-mlx-4bit --port 8080
```

Choose it if your program will only run on Apple hardware, and GGUF if the file must also run elsewhere. If you trained with `mlx_lm.lora`, merge with `mlx_lm.fuse`.

### A phone

The sums decide first. Our 1.5B model needs $0.94 + 0.12 = 1.06$ GB for weights and cache. The 7B model needs $4.66 + 0.23 = 4.89$ GB. Check how much memory one app may use on your oldest supported phone.

For Android, llama.cpp has an [example app and library](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) that load a GGUF file. For iPhones there is [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm). Test on a real phone.

## 6. A GPU server with a 4-bit model

For vLLM, use the merged folder and quantize it with [LLM Compressor](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/int4/). The older AutoAWQ library is [no longer maintained](https://github.com/casper-hansen/AutoAWQ). Use a separate Python environment, as the page advises.

The page has the full script. Load `merged` in it, use your own training rows as the dataset, and keep this recipe:

```python
recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
```

`W4A16` means 4-bit weights and 16-bit calculation. Keep `add_special_tokens=False` when you tokenize, because the template has already written every mark. For AWQ, use the recipe in their [AWQ example](https://github.com/vllm-project/llm-compressor/tree/main/examples/awq). Save the tokenizer into the output folder too, and point `vllm serve` at that folder.

GPTQ or AWQ? Make both and let your test choose. If the 16-bit model fits and is fast enough, use neither.

## 7. The release check

You approved the merged model in 16 bits, but you ship another file in another program.

**Data.** A fixed list of prompts with known answers, one JSON object per line. Take them from your validation rows while you try out settings. Keep the test rows for the final file.

**Compared.** The approved model and the candidate, each through its own server, both at temperature 0.

**Scores.** `parity` takes two *functions* that turn a prompt into an answer, so it works with any two systems. It passes the answers to `compare_models` from lesson 7.37, and adds the share of identical texts, the number of answers that ran into the length limit, and the list of examples that got worse.

All four servers offer the same kind of chat address, so one small client is enough. Serve the merged model on port 8000 with `vllm serve merged --served-model-name sql-merged`, and the candidate on 8080:

> Run it yourself: `python code/run_it_yourself_lab.py parity prompts.jsonl http://localhost:8000 sql-merged http://localhost:8080 sql-q4`

### How many prompts?

Suppose nothing changes at all. With half an example added to each cell (lesson 7.37), the range for $n$ prompts is $\pm\,1.96 / (n + 2)$. For 50 prompts that is $1.96 / 52 = 3.8$ points.

So with a margin of 3 points, **50 identical answers are not enough to pass.** Use a few hundred, and more if some answers do change.

### How to read it

- **Many answers hit the limit in the new model only.** The end token is lost. Look at section 9, not at the rounding.
- **Almost no answer is the same, and the score is far lower.** Suspect the template or the base model.
- **Some texts differ, and the verdict is "no loss above the margin".** This is a pass. Rounding changes a few close choices between tokens.
- **"Worse".** Read the examples in `broken`. Then try a larger file or better calibration rows.
- **"Cannot tell".** Add prompts. Do not ship on it.

If it fails, change one thing at a time: first the 16-bit GGUF against the merged model, then the quantized file against the 16-bit one.

## 8. Unsloth and Axolotl

So far we used TRL and PEFT directly. Two popular tools wrap the same method. Neither repairs bad data.

**[Unsloth](https://github.com/unslothai/unsloth)** replaces parts of the training code with its own faster versions. Its page claims training twice as fast with 70% less GPU memory. Measure it on your own run. It also exports: `model.save_pretrained_gguf("out", tokenizer, quantization_method="q4_k_m")` merges, converts and quantizes in one call. Its [export page](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) names a wrong chat template as the most common reason for poor results in another program.

**[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)** puts the whole run into one YAML file: base model, data, template, LoRA settings and learning rate. The commands are `axolotl train config.yml` and [`axolotl merge-lora config.yml`](https://docs.axolotl.ai/docs/inference.html). So a run is a file you can review and repeat.

Stay with TRL and PEFT while you learn, or for your own loss or mask. Try Unsloth if a run on one GPU is too slow or does not fit. Look at Axolotl if a team repeats many similar runs, or uses several GPUs. Before you switch, print one prepared row with its labels (lesson 7.30), and compare both ways on validation rows.

## 9. Where it breaks

**1. The wrong end token.** The *base* model [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/tokenizer_config.json) names `<|endoftext|>` as its end token. If you tune it on chats, it learns to finish with `<|im_end|>`. The converter copies what the files say, a program that trusts them waits for `<|endoftext|>`, and the model talks on after its answer. Set the end token in the tokenizer and in the generation settings before you save the merged model. In a GGUF file, the fields to look at are `tokenizer.ggml.eos_token_id` and `tokenizer.chat_template`; the [`gguf` package](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) has a script that prints them. A `stop` line in the Modelfile fixes Ollama only.

**2. Quantizing before merging.** Lesson 7.37 showed how a small update vanishes when it is added to rounded weights. The order is: merge in 16 bits, then quantize once.

**3. The licence of the base model.** A merged file contains the base weights, so the base model's terms travel with it. One family can have several licences. Qwen2.5-1.5B-Instruct is under [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE). Qwen2.5-3B-Instruct has a [research licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) for non-commercial use, and commercial users must ask for another one. The [Gemma terms](https://gemma.ai/resources/terms) let you share changed models, but you must pass on the use restrictions, a copy of the terms and a notice. Read the licence *before* you train.

## Exercises

**1. What fits?** A server card has 24 GB, and you keep 10% free. You want Qwen2.5-7B in 16 bits, 20 adapters of rank 16 and 4 GB of cache. Does it fit? (Answer: $15.23 + 20 \times 0.081 + 4 = 20.85$ GB, and $24 \times 0.9 = 21.6$ GB. Yes, just.)

**2. GPTQ by hand.** Take $w = (0.26,\ 0.52)$, a step of 0.1 and calibration inputs $(1, 1)$ and $(1, 2)$. What are the rounded weights? (Answer: the first becomes 0.3, so $e = 0.04$. The sums are 3 and 5, so $\delta = -0.024$. The second is 0.496, which rounds to 0.5. Plain rounding gives the same here.)

**3. Break it on purpose.** Remove `TEMPLATE` and `SYSTEM` from the Modelfile, create a second model, and run the parity check against the first. Which reading in section 7 fits?

## Check yourself

<details>
<summary>The tuned model was good in Python and rambles in Ollama. What do you check first?</summary>

The prompt it really receives: the template, the system text and the end token. Look at `ollama show --modelfile`. Quantizing comes later.
</details>

<details>
<summary>The 4-bit file gave the same answers on 50 prompts. Can you say that it lost less than 3 points?</summary>

No. Even with no change at all, the range for 50 prompts is about 3.8 points each way.
</details>

## Summary

- Ship weights, exact base, tokenizer, and the template with its end token together.
- Merge for one model. Keep adapters apart when several share a base: ten 7B models need 152 GB merged and 16 GB shared.
- Calibration data decide which errors are small. Use training rows, written with the template.
- Merge in 16 bits, quantize once, compare the prompts, then compare the answers on a few hundred fixed prompts.

**Next: [7.39 Export and Small Devices](39-export-and-small-devices.md).** The model runs on your computer. We move it to places without Python, and check that it is still the same model.

## Further reading

- Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022), and Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978) (2023). The full methods behind our two-weight examples.
- [vLLM: chat templates and the server](https://docs.vllm.ai/en/latest/serving/online_serving/).
