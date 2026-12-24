# 7.30 Training Data: Templates, Masks and Leaks

Fine-tuning code is short. What decides the result is the data, and most failures are mistakes in the data that raise no error.

By the end you will be able to:

- show exactly which tokens a chat model reads, and which ones it is graded on
- mask the prompt out of the loss, and check that the end token stays in
- build the token ids and labels for a conversation of any length
- find broken rows, copies and leaks before you train
- say what a wrong template, a missing mask and a lost end token each do, with numbers

**You need:** lesson 7.5 for test ranges, section 5 of lesson 7.7 for data leakage, and softmax with cross-entropy (lessons [2.22](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md) and [2.23](../../02-maths-for-ml/intermediate/23-softmax.md)). **Time:** about 3 hours with the lab.

Every number here comes from running [`code/sft_data_lab.py`](../code/sft_data_lab.py). The raw output is in [`code/results/sft_data_lab.txt`](../code/results/sft_data_lab.txt).

```bash
uv pip install torch transformers trl datasets numpy
python code/sft_data_lab.py tokens    # the token tables, no training
python code/sft_data_lab.py data      # the checks on the dataset
python code/sft_data_lab.py           # everything, including the training runs
```

The training runs we made are saved in `code/results/sft_runs/`, and the last command reuses them. Delete that folder to train again. One run is about 3 minutes of training on an Apple laptop.

## 1. The model that would not stop

We trained a small chat model to turn questions into SQL. The loss fell from 0.48 to 0.03. Then we asked it a question:

> How many seasons are there for the 3rd position?

The right answer is `SELECT COUNT(season) FROM table_29471472_1 WHERE position = "3rd"`. The model wrote this:

```
SELECT COUNT(season) FROM table_29471472_1 WHERE position = "3rd" AND position = "3"
AND position = "2" AND position = "1" AND position = "1" AND position = "2" AND ...
```

It went on until we cut it off at 80 tokens. The model *knows the answer*. It wrote the whole query, and then it did not stop.

This was not one unlucky question. Over three training runs and 300 test questions, its answers began with the right query 61% of the time. They were right as a whole 0.4% of the time.

A healthy run, with the same model, rows and settings, got 64% right. The only difference is how the text was laid out around the question and the answer.

## 2. What a chat model really reads

A language model reads a row of tokens and predicts the next one. It has no idea what a "user" or a "message" is. When you send a chat model a list of messages, the **chat template**, a small program stored with the tokenizer, first turns that list into one long piece of text.

Give our model this conversation:

```python
[{"role": "system",    "content": "Write SQL."},
 {"role": "user",      "content": "How many users?"},
 {"role": "assistant", "content": "SELECT COUNT(*) FROM users"}]
```

and the template produces this:

```
<|im_start|>system
Write SQL.<|im_end|>
<|im_start|>user
How many users?<|im_end|>
<|im_start|>assistant
SELECT COUNT(*) FROM users<|im_end|>
```

`<|im_start|>` and `<|im_end|>` are **special tokens**. Each one is a single entry in the vocabulary, not a row of letters. This style is called ChatML. Other model families use [other marks](https://huggingface.co/docs/transformers/chat_templating) (checked 23 December 2026).

**The generation prompt.** When you ask a question, the text must end with `<|im_start|>assistant` and a line break, so the model knows it is its turn. You ask for this with `add_generation_prompt=True`. In training data the answer is already there, so leave it off.

**The end token.** After its answer, the model must produce `<|im_end|>`. The program running the model watches for that token and stops. If it never comes, the program keeps asking for tokens until it hits a length limit.

So stopping is something the model *learns* from training data.

## 3. Which tokens should count?

In training, we show the model the whole conversation and ask it to predict every next token. The prediction at each position is graded with cross-entropy, and the grades are averaged:

$$
\mathcal{L} = -\frac{1}{|C|}\sum_{t \in C} \ln p_t
$$

- $t$ is a position in the text.
- $p_t$ is the chance the model gave to the token that really came next.
- $C$ is the set of positions that count, and $|C|$ is how many there are.

The choice of $C$ is ours. We do not need a model that invents users' questions, so we usually count only the assistant's tokens. This is called **loss masking**.

In PyTorch you do it with the **labels**. Labels are a copy of the token ids, and any position set to -100 is skipped. The model still *reads* those tokens. It is just not graded on them.

![Tokens of one conversation, with the counted ones in colour](../images/token-labels.svg)

Here are some rows of the table for that conversation. The script prints all 30.

| Position | Token | Id | Label | Counts? |
|---|---|---|---|---|
| 15 | `<\|im_end\|>` | 2 | -100 | |
| 20 | line break | 198 | -100 | |
| 21 | `SELECT` | 23428 | 23428 | yes |
| 26 | ` FROM` | 18451 | 18451 | yes |
| 27 | ` users` | 3629 | 3629 | yes |
| **28** | **`<\|im_end\|>`** | **2** | **2** | **yes** |
| 29 | line break | 198 | -100 | |

Look at position 28. The question also ends with `<|im_end|>`, at position 15, and that one must *not* count, because the user's side of the chat produced it. Same token, same id, different job.

Position 29 is a line break the template adds after the model has stopped, so we leave it out.

The model reads position 27 to predict position 28, so labels have to move one place. Transformers models do that inside, when you pass `labels`. Do not shift them yourself.

### Work one out by hand

Take a tiny example with 6 graded tokens. Three belong to the prompt, two to the answer, and the last is the end token. The model gives the right token these chances:

| | prompt | prompt | prompt | answer | answer | end |
|---|---|---|---|---|---|---|
| $p_t$ | 0.1 | 0.2 | 0.5 | 0.8 | 0.9 | 0.4 |
| $-\ln p_t$ | 2.303 | 1.609 | 0.693 | 0.223 | 0.105 | 0.916 |

**No mask.** Add all six and divide by 6: $5.850 / 6 = 0.975$.

**Prompt masked.** Only the last three count: $1.245 / 3 = 0.415$.

**End token masked too.** Only the two answer tokens count: $0.329 / 2 = 0.164$.

The broken version, without its end token, has the *best* loss. The model gives the end token only 0.4, and we have stopped telling it so. **You cannot compare losses that count different tokens.**

What does the prompt cost us? From section 3 of [lesson 7.7](../beginner/07-embeddings.md), the push on the score of the right token is $1 - p_t$ (before dividing by the count). For our six tokens the pushes are 0.9, 0.8, 0.5, 0.2, 0.1 and 0.6. 2.2 of the total 3.1, or 71%, goes into predicting the user's words.

## 4. Build it

We need the token ids, plus labels that keep only the assistant's part. The trick is to run the template on part of the conversation. Suppose message $i$ is an answer:

- Render everything *before* it, with the generation prompt. Its length is where the answer starts.
- Render everything *up to and including* it. Its length is where the answer ends.

```python
IGNORE = -100

def encode(messages, tokenizer):
    def ids(msgs, prompt=False):
        return tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=False,
                                             add_generation_prompt=prompt)
    full = ids(messages)
    labels = [IGNORE] * len(full)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before, after = ids(messages[:i], prompt=True), ids(messages[:i + 1])
        if full[:len(before)] != before or full[:len(after)] != after:
            raise ValueError("this template rewrites earlier turns, ...")
        stop = len(after)
        while stop > len(before) and not tokenizer.decode([full[stop - 1]]).strip():
            stop -= 1                # drop the line break after the end token
        labels[len(before):stop] = full[len(before):stop]
    return {"input_ids": full, "labels": labels}
```

It never mentions `<|im_end|>`, so it works with other templates too. It also handles **several turns**. With two answers, both answers and both end tokens count, and the question between them does not. For our two-turn example, 21 of 56 tokens count.

**Is it correct?** We compared it with the TRL library, whose own template for this model marks the answer. On 401 conversations the token ids were identical every time. The masks differed in one place only: TRL also counts the line break after the end token. That is harmless.

## 5. Look at the data before you train

Our task is turning a question into SQL. We use [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context), 78,577 rows built from two research datasets, WikiSQL and Spider (licence CC BY 4.0, checked 23 December 2026). Each row has a question, a table definition and the right query.

Its page says the queries were checked by a parser. We still found problems.

**Run every answer.** We created each table, empty, in SQLite and ran the query. 1,667 of the 78,577 answers fail (2.1%). Some fail only because SQLite is one dialect of SQL. But look at the largest group of errors:

> **Question:** What is the average week on November 7, 1976 with an attendance less than 46,735?
>
> **Answer in the dataset:** `SELECT AVG(week) FROM table_name_94 WHERE date = "november 7, 1976" AND attendance < 46 OFFSET 735`

The comma in 46,735 split the number in two. This happened in 568 rows. Of the 1,733 questions that contain a number written like that, one in three has a broken answer.

**Running is not enough.** Another 379 answers run without any error and are nonsense. A golf score such as 71-68-76 became a subtraction, `71 - 68 - 76`. Only reading the rows finds this kind.

**Look for two styles.** Where the question has a value with a capital letter, 61% of the answers write it in lower case and the rest keep it. A model trained on both learns to be inconsistent. We ignore case when we score. In a real project, pick one style.

**Look for copies.** There are no exact copies of a whole row. But 651 rows have a question that appears more than once, if you ignore case and punctuation. And if we ask lesson 7.7's question, *what makes two examples nearly the same?*, the answer here is the columns. These two rows came from different tables with the same columns:

> What away team played at Kardinia Park? `SELECT away_team AS score FROM table_name_63 WHERE venue = "kardinia park"`
>
> What away team played at Kardinia Park? `SELECT away_team FROM table_name_24 WHERE venue = "kardinia park"`

70% of rows share their exact column names with at least one other row. Make the usual random split, with 10% for testing, and 70% of the test rows have such a relative in the training set.

So we split by columns. All rows with the same column names stay on one side. We also keep only single-table rows whose answer runs, and drop the broken numbers. That leaves us 1,500 training rows and 300 test rows with no columns in common.

## 6. What each mistake does

We took `SmolLM2-135M-Instruct`, a small chat model ([Apache 2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), checked 23 December 2026), and trained all of its weights on the same 1,500 rows, twice over, in 375 steps. We picked the learning rate once (0.0001) and did not tune it. Only the data preparation changes:

- **Right or wrong template.** The wrong one writes `### Question:` and `### Answer:` instead of the model's own marks. It has no end token.
- **Mask or no mask.** Count only the answer, or every token.
- **End token lost.** The right template and the right mask, but the label of the end token is -100.

Then we ask the 300 test questions with the right template, as a chat server would, and cut each answer off at 80 tokens. **Correct** means the whole output is the reference query, ignoring case. **Starts right** means the output *begins* with the reference query, whatever follows.

| Training data | Runs | Correct | Starts right | Stopped by itself |
|---|---|---|---|---|
| Before training | - | 0.0% | 0.0% | 55.0% |
| **Right template, prompt masked** | 3 | **63.8%** | 63.9% | 100.0% |
| Right template, no mask | 3 | 61.1% | 61.3% | 100.0% |
| Right template, end token lost | 1 | 0.0% | 61.3% | 1.0% |
| Wrong template, prompt masked | 3 | 0.4% | 60.9% | 4.2% |
| Wrong template, no mask | 1 | 0.0% | 40.0% | 12.0% |

![Three measures for five ways of preparing the same data](../images/what-each-mistake-does.svg)

Two rows come from a single run, so we do not know how much they would move with another seed. The ranges below cover the choice of test questions, not the luck of training.

> Run it yourself: `python code/sft_data_lab.py` (trains seeds 1 and 2 for "end token lost", "wrong template, no mask" and the leaky data below)

**One token decides everything.** Look at the third row. The template is right, the mask is right, and one label per row is missing. Correct answers fall from 63.0% in the healthy run with the same seed to zero (a loss of 0.630, range 0.573 to 0.683). Yet the start is right about as often as before: the difference is 0.017, and its range, -0.017 to +0.050, includes zero. It learned the task, but not how to finish.

**Matching the wrong template does not save you.** Did it fail only because we trained with one format and asked with another? We asked those three models again with the wrong template. 63.3% of answers start right, 0.1% stop, and none is correct. The template needs an end token, whatever its marks look like.

**The mask mattered less than we expected.** With the right template, masking the prompt is 0.027 better, with a range of -0.003 to +0.057. That includes zero, so we cannot say it helped. With the wrong template the gap was large: 60.3% against 40.0% start right with the same seed (range of the gap 0.147 to 0.263). That is one pair of runs, so treat it as a hint.

We still mask by default, because it makes the loss mean something. At the end of training the loss is 0.03 with the mask and 0.58 without, for two models that we cannot tell apart on the test.

**What about the leak?** We trained once more with 300 of the 1,500 rows replaced, so that every test question had one relative with the same columns in training. The score was 64.7%, against 63.0% for the clean run with the same seed. The range of the difference is -0.030 to +0.063, so this test shows no clear effect. That does not make leaks safe: in lesson 7.7 a leak produced more than 40% of the gain. Split by group anyway.

**"Correct" is strict.** We read the first eight answers that ran and did not match. One had the same conditions in a different order. In another, the question said "before 1962", the model wrote `year < 1962`, and the reference said `year = 1962`. The model was right and the label was wrong. So the true score is somewhat higher than 63.8%.

## 7. The real tool

[TRL's SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) applies the chat template for you. But the masking depends on the *shape* of your data (TRL 1.20, checked 23 December 2026):

| Your rows look like | What counts by default |
|---|---|
| `{"prompt": [...], "completion": [...]}` | Only the completion |
| `{"messages": [...]}` | **Everything**, unless you set `assistant_only_loss=True` |

```python
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="HuggingFaceTB/SmolLM2-135M-Instruct",
    args=SFTConfig(output_dir="out", assistant_only_loss=True),
    train_dataset=dataset,          # rows with a "messages" list
)
```

This needs a template that marks the answer with `{% generation %}`. TRL swaps one in for the model families it knows. For any other model you must add the marks.

Whatever tool you use, do this before every training run: **print one finished batch as a table, token by token, with the labels.** It would have caught every broken model in this lesson.

## 8. Where it breaks

**1. The padding token is the end token.** Short rows in a batch are filled up with a **padding** token, which must not count. A common way to do that is to set the label to -100 wherever the token is the padding token. In our model, padding and `<|im_end|>` are the same token, id 2. So that rule also removes every real end token. The older [`DataCollatorForLanguageModeling`](https://huggingface.co/docs/transformers/main_classes/data_collator) in Transformers does this. We gave it our 30-token conversation, with no padding, and it wiped the labels at positions 6, 15 and 28. Position 28 is the one that teaches the model to stop. This is the "end token lost" row in section 6.

The fix is to pad the labels separately, by position and not by id. Our training loop does it that way.

**2. Templates that rewrite history.** Give Qwen3 a chat with two answers. It puts an empty `<think>` block before the last answer only. Add another turn, and the block vanishes from the answer that used to be last. So the text of an old turn depends on what comes after it, and measuring by prefix gives wrong positions. Our `encode` stops with an error. Without that check, the mask would be wrong and nothing would crash. The simple fix is one training row per answer, cut off right after it.

**3. Cut-off rows.** Trainers cut rows that are too long. In TRL the limit is `max_length`, 1,024 tokens by default, and the end of the row is what goes. That is where the answer and its end token are. Count how many of your rows are too long.

## 9. Making more data with a model

If you do not have 1,500 good examples, a common answer is **synthetic data**: ask a stronger model to write them. It is cheap, with three problems.

- **You copy its mistakes** along with its good answers.
- **It repeats itself.** Ask for 1,000 questions and you get many versions of the same few. Remove near copies, as in section 5.
- **It may not be allowed.** Read the model's licence and the provider's terms before you train on its output.

So every generated row needs a check. For SQL the obvious one is "does it run?". We can measure how good that check is, because our tuned models answered questions where we know the right query.

Our healthy models wrote 900 queries, over three runs. 889 of them run (98.8%). Of those 889, only 574 match the reference, which is 65%. Strict matching is unfair to some of the rest, but many run without error and are wrong:

- Asked about players from "notre dame", the model searched for `"nre Dame"`.
- Asked for the industry with the highest *total market value*, it sorted by the *number of companies*.

Running the answer is a filter for *form*. It cannot see that the query answers a different question. Use it, then read a sample and count the errors, with a range from lesson 7.5.

## 10. How many examples are enough?

There is no fixed number, but you can find yours. Two questions decide it.

**Is every kind of case in there?** Say 2% of your real requests are cancellations, and you draw $n$ rows at random. The chance that none of them is a cancellation is $0.98^n$. For 100 rows that is 13%. To bring it below 5% you need

$$
n > \frac{\ln 0.05}{\ln 0.98} = 148.3, \text{ so } 149 \text{ rows}
$$

That gives you *one or more*. To expect 20 of them, you need $20 / 0.02 = 1{,}000$ random rows, or you go and collect 20 cancellations on purpose. The second is much cheaper. The rare kind sets the size of a random set, so do not collect only at random.

The [LIMA paper](https://arxiv.org/abs/2305.11206) (2023) points the same way. A model of 65 billion weights was tuned on only 1,000 chosen examples, and did well in single answers. Adding just 30 longer conversations raised its share of excellent replies in a chat from 45.2% to 76.1%. In tests on a smaller model, up to 16 times more rows of the same kind did not raise the score, while more varied and cleaner rows did. That was general chat with a large pretrained model, so do not take 1,000 as your number.

**Does doubling still help?** Draw a **learning curve**. Train on 100 rows, then 200, 400 and 800. Each set contains the one before. Two passes over 800 rows are also eight times more training than two passes over 100. So let held-out rows decide when to stop, for each size (lesson 7.33). Then score every model on the same test rows, and give each step a paired range (lesson 7.5).

| You see | Do this |
|---|---|
| 400 to 800 is a clear gain | Collect more. Expect the next doubling to bring less |
| The last two steps have ranges around zero | More of the same will not help. Read the failures and collect *those* kinds |
| One tag is poor while the average is flat | That tag is short of rows, not the whole set |
| Up and down without order | The test set is too small, or one seed is not enough |

Notice the price: each step doubles the work of labelling. So start with about 100 careful rows, compare with a good prompt that contains a few of them (lesson 7.1), and grow the set only while the curve tells you to. For preference pairs, [lesson 7.35](35-beyond-dpo.md) has its own answer.

## Exercises

**1. By hand.** The model gives the right token these chances: prompt 0.25 and 0.5, answer 0.5, end token 0.25. Work out the loss with no mask, with the prompt masked, and with the end token masked as well. (Answer: 1.040, 1.040 and 0.693. The first two are equal by accident, which shows that the loss value cannot tell you whether a mask is there.)

**2. Count.** A conversation has a system message, three questions and three answers. How many `<|im_end|>` tokens does it contain, and how many should count? (Answer: seven, and three of them count.)

**3. Break the check.** Remove the `raise ValueError` from `encode` and run it on the two-turn Qwen3 chat in the script. Print the table. Which tokens have the wrong label? (Answer: the labels of the first answer run on into the next question, as far as `<|im_start|>user` and the start of "Bye". You would be training the model to write the user's message.)

**4. Fix the numbers.** Write a function that repairs the answers with `OFFSET`, using the number in the question. How many of the 568 rows run afterwards?

**5. Harder: a small weight for the prompt.** Masking is all or nothing. Change the loss so prompt tokens count with weight 0.1, and compare it with our two runs on the same test questions, with a range. One study found that small weights can help when answers are short (Huerta-Enochian and Ko, below).

## Check yourself

<details>
<summary>Your tuned model gives the right answer and then keeps writing. What do you check first?</summary>

The label of the end token at the end of an assistant turn. If it is -100, or the token is missing from the text, the model was never taught to stop.
</details>

<details>
<summary>Run A has a loss of 0.03 and run B has 0.58. Is A better?</summary>

You cannot say. They may count different tokens. Answers are easier to predict than prompts, so a masked run shows a lower loss without being better. Compare them on the same test questions.
</details>

## Summary

- A chat model reads one long text. The template writes it, and the end token is how the model says it has finished.
- Labels decide what counts. Count the assistant's tokens, **including its end token**, and set the rest to -100.
- Losing that one label took us from 63% correct to 0%, while the training loss looked perfect.
- Masking the prompt gave 0.027 more, and we cannot tell that from zero here. It does change the loss, so never compare losses that count different tokens.
- Run your answers, then read them. Our public dataset had 568 numbers cut in half, and 70% of its rows had a near relative.

**Next: [7.31 LoRA from Scratch](31-lora.md).** We trained all 135 million weights of a very small model. For a model fifty times larger, that no longer fits on a normal GPU. We will work out how much memory it needs, and build the layer that avoids it.

## Further reading

- [Transformers: chat templates](https://huggingface.co/docs/transformers/chat_templating). How templates work. Also read its warning: if you tokenize the text yourself, special tokens can be added twice.
- [TRL: chat templates](https://huggingface.co/docs/trl/chat_templates). Which model templates need a patch before training, and why.
- Huerta-Enochian and Ko, [*Instruction Fine-Tuning: Does Prompt Loss Matter?*](https://arxiv.org/abs/2401.13586) (2024).
