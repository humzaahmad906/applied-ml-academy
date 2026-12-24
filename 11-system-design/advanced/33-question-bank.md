# 11.33 Question Bank

Questions to practise lesson [11.32](32-interviews.md). Say your answer aloud, for at most three minutes, *before* you open ours. Then compare the four steps: the trade-off, a sum, the failure, and what would change your mind.

Our answers are short, so that you can check yourself quickly. They are not texts to learn by heart. An interviewer changes one word, and a learned answer no longer fits.

- Each section starts easy and gets harder. The numbers are section and question.
- "Assumed" and "example" values are inputs we chose. Prices are from the linked lessons, which give the date and the source.
- "In lesson 7.29 ..." marks a result or a sum from that lesson. In an interview, quote numbers from your *own* work, or say that they are assumed.
- "More" shows where the idea is taught. Lessons of courses 7 and 11 are linked.
- For the last section, and for all large questions, mark yourself with the guide in lesson 11.32.
- Take one section at a time. The "More" lines name the lessons behind each answer. Section 8 is the one for this course.

## Section 1. How language models work

Taught in course 6. The first number of a lesson is its course.

<details>
<summary><b>1.1</b> You remove the division by the square root of d from attention, and training becomes very slow. Why?</summary>

A score is a sum of $d$ products. If each has a variance of about 1, the sum has a variance of about $d$. With $d = 64$ the typical size is 8. After a softmax, scores of that size put nearly all weight on one token, and there the slope is almost zero, so nothing is learned. Dividing by $\sqrt{64} = 8$ brings the typical size back to 1. It matters most at the start of training, before the model has found useful directions.

*More: lesson 6.6 (Attention by hand).*
</details>

<details>
<summary><b>1.2</b> Your training loss falls to 0.02 within minutes. Good news?</summary>

No. Real text cannot be predicted that well. The model probably sees the answer. Two suspects: the causal mask is missing or upside down, or the targets were not shifted by one, so the model copies its input. Test the mask directly: change the last token and check that no earlier output moves. If both are right, look for the same short text repeated many times in the data.

*More: lesson 6.6 (Attention by hand), lesson 6.10 (Training the model).*
</details>

<details>
<summary><b>1.3</b> The model writes the same sentence again and again. Do you need a better search, such as a wider beam?</summary>

No. Search looks for the most likely text, and the most likely text really is flat and repetitive. Real text contains surprises. Sample instead, and cut off the unlikely tail with top-p or min-p. A repetition penalty is a blunt tool, because it also punishes words that must return, such as names. For short exact tasks, greedy decoding stays a good choice. Compare settings on many prompts at equal length, not on one nice example.

*More: lesson 6.11 (Choosing the next token).*
</details>

<details>
<summary><b>1.4</b> Model A has perplexity 7.4 and model B has 4.5. Which predicts text better?</summary>

You cannot tell if they cut text differently, because perplexity is per token. Say A's tokens hold 4 bytes on average and B's 2.5. A's loss is $\ln 7.4 = 2.0$ per token, so 0.50 per byte. B's is $\ln 4.5 = 1.5$, so 0.60 per byte. A is better, although its perplexity is higher. Compare total surprise per byte, on the same text and with the same context length.

*More: lesson 6.20 (Evaluating a base model).*
</details>

<details>
<summary><b>1.5</b> A colleague wants to switch our deployed model to grouped-query attention to save cache memory. What do you say?</summary>

It is not a setting. The number of key-value heads is part of the weights. Going from 32 heads to 8 makes the cache four times smaller, but somebody must convert the model, train it further and test it against an unchanged copy with the same extra training. First use what the server offers: length limits, block memory, prefix sharing. Or choose another published model that already has fewer key-value heads. Writing gets faster with grouped heads; training barely does.

*More: lesson 6.17 (Smaller attention: MQA, GQA, MLA, windows).*
</details>

<details>
<summary><b>1.6</b> A mixture-of-experts model has 100B weights, 10B of them active. What do you need to run it?</summary>

Memory for all 100B: 200 GB at 2 bytes each, before any cache. Work for only 10B, about $2 \times 10^{10}$ operations per token. So it buys capacity without the matching work, and suits large servers with big batches. On a phone it is usually a bad deal: the memory is the limit there, and a dense model that uses all of it is stronger. Expect uneven load too, since a popular expert makes the others wait.

*More: lesson 6.33 (Mixture of experts).*
</details>

<details>
<summary><b>1.7</b> Make attention linear in the text length. What do you lose?</summary>

Exact lookup. Replace the softmax by a product of features and the past fits in a running sum of fixed size. But a head with 32 features cannot return 100 arbitrary facts exactly: its map has rank 32 at most. So the model gets the gist and misses the phone number. The usual repair is a hybrid with a few full attention layers. Ask what those cost: with them the cache still grows, only more slowly.

*More: lesson 6.35 (Linear attention, state space models and hybrids).*
</details>

<details>
<summary><b>1.8</b> A model was trained at 4,096 tokens. You need 128,000. What do you do, and what still breaks?</summary>

The positions must stretch by about 31. Position interpolation slows every rotation, which also blurs near neighbours. YaRN slows mainly the slow rotations that never finished a turn in training, and leaves the fast ones alone. Then train a little on long texts. What still breaks is use: a model can accept a long text and miss what is in it. A test with one hidden sentence is not enough. Test your real task at the real length.

*More: lesson 6.7 (Many heads and positions: RoPE and long context).*
</details>

<details>
<summary><b>1.9</b> We want attention to know that certain page regions are barcodes. How would you add this without training from zero?</summary>

Add a term to the scores before the softmax: $QK^\top/\sqrt{d} + B$, where $B$ is a small learned number for "this token lies in a barcode region". Start $B$ at zero, so the model begins unchanged. It costs few weights and you can switch it off to measure its worth. The simple rival is a text marker in the input, or cropping the region. Try those first. If they do as well, do not touch the model. Risk: wrong regions now mislead it with confidence.

*More: lesson 6.6 (Attention by hand), [7.30](../../07-llm-applications/advanced/30-lora.md).*
</details>

<details>
<summary><b>1.10</b> You have a budget of 10^21 operations. How large a model do you train?</summary>

Training costs $6ND$. With the common rule of 20 tokens per weight, $C = 120N^2$, so $N = \sqrt{10^{21}/120} \approx 2.9$ billion weights and $D \approx 58$ billion tokens. The rule optimises *training* only. If the model will answer billions of requests, train a smaller one for longer: it reaches a similar loss, and each answer is cheaper. The optimum is flat, so a small miss costs little. Your data may differ, so check it with small runs.

*More: lesson 6.21 (Scaling laws).*
</details>

## Section 2. Training and tuning

Courses 6 and 7.

<details>
<summary><b>2.1</b> Your tuned model gives the right answer and then keeps writing. What do you check first?</summary>

The end token. If its label was masked out, or the template never wrote it, the model was never taught to stop. In lesson 7.29, losing that one label took a model from 63% correct to 0%, while the training loss looked perfect. Print one training example with its labels, and look at the last tokens of the assistant's turn. Held-out loss will not show the fault, because its labels come from the same code.

*More: [7.29](../../07-llm-applications/advanced/29-training-data.md), [7.32](../../07-llm-applications/advanced/32-the-training-run.md).*
</details>

<details>
<summary><b>2.2</b> Can we fine-tune a 7B model on one 24 GB GPU?</summary>

Not with full training. Adam in 32 bits keeps 16 bytes per weight, about 112 GB, before activations. With LoRA at rank 16, weights and training state come to 15.9 GB for the model in lesson 7.30. Then activations decide, and they grow with tokens per batch, so turn on checkpointing. If it is still tight, store the frozen weights in 4 bits. The price: extra rounding, slower steps, and a careful merge afterwards.

*More: [7.30](../../07-llm-applications/advanced/30-lora.md), [7.31](../../07-llm-applications/advanced/31-qlora-and-memory.md).*
</details>

<details>
<summary><b>2.3</b> "With LoRA the base is frozen, so nothing can be forgotten." Agree?</summary>

No. The frozen weights are safe, but users talk to the base *plus* the adapter, and that sum can be worse at old skills. You can switch the adapter off, which is a real advantage. While it is on, test the skills you care about. Set a margin first, say 3 points. If the range of the change runs from −1.1 to +0.7, you may claim "no loss above 3 points", and not "no loss".

*More: [7.36](../../07-llm-applications/advanced/36-did-it-get-better.md).*
</details>

<details>
<summary><b>2.4</b> The tuned model beats the base model by 12 points. What is missing?</summary>

The rival you would really use: the base model with a good prompt. Without it you do not know whether training was needed. Then ask for the range, for how many answers were fixed and how many broke, and for near-copies of test rows in the training data. Last, cost: the tuned model needs hosting, and the work returns with each new base model. If a prompt gets 10 of the 12 points, the prompt may be the better product.

*More: [7.36](../../07-llm-applications/advanced/36-did-it-get-better.md), [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md).*
</details>

<details>
<summary><b>2.5</b> The tuned model is excellent in our tests and poor in the product. Where do you look?</summary>

At differences between the two paths, cheapest first. Compare the exact token ids of one request: a different chat template or system prompt is a common cause. Then the settings (temperature, stop tokens, length limit). Then the weights: did you test 16 bits and ship 4? Then the inputs: real ones are longer and messier. The lasting repair is to run the test through the production service, on real, cleaned-up requests.

*More: [7.29](../../07-llm-applications/advanced/29-training-data.md), [7.36](../../07-llm-applications/advanced/36-did-it-get-better.md).*
</details>

<details>
<summary><b>2.6</b> SFT, DPO or GRPO: which one for a support bot, and which for a maths tutor?</summary>

Ask what signal you have. Good example answers: SFT, and always start here. Pairs where people preferred one answer: DPO, good for tone and style. Code that can check the result: GRPO, good for maths, tests and exact extraction. So the support bot gets SFT, then perhaps DPO. The tutor's final answers can be checked, so GRPO is possible. All of them can be gamed: DPO by length, GRPO by holes in the check.

*More: [7.33](../../07-llm-applications/advanced/33-dpo.md), [7.35](../../07-llm-applications/advanced/35-grpo.md), lesson 6.25 (From base model to assistant: the theory).*
</details>

<details>
<summary><b>2.7</b> In GRPO, 40% of the prompts give no learning signal. Diagnose it.</summary>

A group teaches only if its answers have different rewards. If the model solves a puzzle 2% of the time, a group of 8 is mixed in $1 - 0.98^8 = 15\%$ of cases. So first count: are the dead groups all wrong or all right? All right: drop the easy prompts. All wrong: read some answers. If they are correct, the checker is broken. If not, use easier prompts first, a round of SFT, or larger groups, which cost more answers.

*More: [7.35](../../07-llm-applications/advanced/35-grpo.md).*
</details>

<details>
<summary><b>2.8</b> The reward doubled during training. Is the model better?</summary>

You cannot tell. Training pushes that number up whether or not the answers improve. The model learns the check, not your intention: a rule in the prompt that the code does not test can be broken for free. Keep a second check outside training, read the answers with the highest reward, and watch length. This also holds for rewards written in code, which are often called safe. If the second check stays flat, repair the reward before you train on.

*More: [7.35](../../07-llm-applications/advanced/35-grpo.md), lesson 6.25 (From base model to assistant: the theory).*
</details>

<details>
<summary><b>2.9</b> After DPO, users say the answers are wordy. What do you check?</summary>

How often the longer answer won in your training pairs. In the simulation of lesson 7.33, a 56% lean towards longer answers grew into 100 extra tokens per answer. Look at agreement on the test pairs where the *shorter* one won. If it is low, balance the pairs by length and train again, or raise beta, the price for leaving the reference. DPO has no separate reward model to fool, but it still learns the habits of the raters.

*More: [7.33](../../07-llm-applications/advanced/33-dpo.md).*
</details>

<details>
<summary><b>2.10</b> We have five million unlabelled tickets and money for 5,000 human labels. How do you build a classifier?</summary>

Put 1,000 labels aside as the test, drawn at random, and touch them once. Write clear label rules, then let a large model label some tens of thousands of tickets. Spend 2,000 human labels on checking it, by class and language, and repair the prompt where it disagrees. Train a small model on the result. Use the last 2,000 on tickets where the small model is unsure. Risk: the small model copies the large one's mistakes, and only the human test shows it.

*More: lesson 6.26 (Distillation), [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).*
</details>

<details>
<summary><b>2.11</b> A model trained on generated documents fails on real photos. Why, and what now?</summary>

Generated pages are clean. Real ones are bent, blurred, dark and cut off. The score on generated pages says nothing about that, so never report it alone. Collect a small real test set first. Sort the failures: geometry, light, unknown layouts. Add exactly those damages to the generated pages, and mix in some real ones. If a few hundred real pages help more than another million generated ones, spend the money there.

*More: [7.41](../../07-llm-applications/advanced/41-fine-tuning-a-vlm.md), lesson 5.10 (Transfer learning and augmentation).*
</details>

<details>
<summary><b>2.12</b> How many GPUs do you need to tune a 13B model fully, if each has 80 GB?</summary>

The training state is about 16 bytes per weight: $13 \times 16 = 208$ GB. That is more than one GPU, so split it. Over 8 GPUs it is 26 GB each, which leaves about 50 GB for activations. Four GPUs give 52 GB each, which is tight. Then ask whether you need full tuning at all. LoRA may fit on one card. Splitting everything (ZeRO stage 3, FSDP) sends 1.5 times as much as plain data parallelism, so a slow network hurts.

*More: lesson 6.24 (Training on many GPUs in PyTorch), [7.30](../../07-llm-applications/advanced/30-lora.md).*
</details>

<details>
<summary><b>2.13</b> How often do you save a run that fails once a day, if saving takes 5 minutes?</summary>

Saving too often wastes time on saving. Saving rarely loses work. The best gap is $\sqrt{2 \times C \times M} = \sqrt{2 \times 5 \times 1440} = 120$ minutes. The loss is about $5/120 + 120/2880 = 8.3\%$. At 30 minutes, or at 480, it is 17.7%. The formula assumes random failures and leaves out restart time. If you can save in the background, $C$ shrinks and you should save more often.

*More: [11.27](27-training-run.md).*
</details>

## Section 3. Running models

Courses 6 and 7.

<details>
<summary><b>3.1</b> The first word appears after four seconds, then the text flows quickly. What do you change?</summary>

Writing is fine. The wait is the queue plus reading the prompt. So measure the two apart. If requests queue, you need more machines or a limit on long ones. If reading is slow, shorten the prompt, or put the unchanging part first so that the server can reuse it. A faster draft model or fewer bits in the weights would not help much here: they speed up writing, and reading is limited by calculation.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), lesson 6.28 (Quantised inference).*
</details>

<details>
<summary><b>3.2</b> The server runs out of memory at 100,000 tokens of context. What do you change, in which order?</summary>

Do the sum first. Qwen3-8B stores 147,456 bytes per token, so one such request holds 14.7 GB. With 55.6 GB free, 3 fit. In order: limit length and number of long requests; check that memory is given in blocks; ask whether search could send 3,000 tokens instead; store the cache in 8 bits, which doubles the room, and test quality; give long requests their own machines. A model with a smaller cache comes last, because that is a new model with new tests.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md).*
</details>

<details>
<summary><b>3.3</b> What does PagedAttention save, in numbers?</summary>

A simple server reserves the longest possible text for everyone. With 55.6 GB for the cache and 8,192 tokens reserved per request, 46 fit. If requests really use 2,050 tokens, 183 would fit. PagedAttention gives memory in small blocks when it is needed, so the waste is less than one block per request. It gains little if all requests have the same known length. And it can overbook: if everyone writes long answers, some requests must be paused.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), lesson 6.29 (Serving internals).*
</details>

<details>
<summary><b>3.4</b> Your boss wants maximum tokens per second from each GPU. What do users notice?</summary>

Slower text. On paper, one user of the model in lesson 7.18 gets 201 tokens a second. With 32 in the batch each gets 130, and the total is 4,152. The weights are read once for all, so the total grows, but every step takes longer. Fix the promise first, for example 30 tokens a second and one second to the first token. Then raise the batch until the promise nearly breaks, in a load test and not on paper.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md).*
</details>

<details>
<summary><b>3.5</b> Will 4-bit weights make our service four times faster?</summary>

Not in general. Writing for one user is limited by reading the weights, so fewer bytes help there. Reading a long prompt is limited by calculation, and that hardly changes. In a big batch the cache is a large part of what is read, and it keeps its size. So ask where the time goes. Then test quality on your own task with the exact file you ship, because an average score can hide a loss on long or rare inputs.

*More: lesson 6.28 (Quantised inference), [7.36](../../07-llm-applications/advanced/36-did-it-get-better.md).*
</details>

<details>
<summary><b>3.6</b> Does a small draft model change what the large model says? When does it make things slower?</summary>

With the right accept rule, the text follows the large model exactly, even with a bad draft. Keeping "the longest correct prefix" is only right for greedy text. For speed: with 4 guesses, 80% accepted and a draft step costing 5% of a large step, the gain is $3.36/1.2 = 2.8$. With 40% accepted and a cost of 45%, it is 0.59, so slower. It also fades in large batches, where the GPU has no spare calculation left.

*More: lesson 6.30 (Speculative decoding and multi-token prediction).*
</details>

<details>
<summary><b>3.7</b> The bill tripled and traffic did not. A developer added the user's name to the first line of the prompt. Explain.</summary>

The server can reuse saved work only if the text matches from the first token. Now every request differs at line one, so everything after it is charged in full. In lesson 7.18, one million requests cost \$1,080 with the cache and \$4,500 without. Move the name behind the rules and examples. Then log the cached tokens per request and set an alarm on their share, because this fault raises no error.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md).*
</details>

<details>
<summary><b>3.8</b> When somebody uploads a long document, everyone's text stutters. What do you do?</summary>

The long prompt occupies the GPU in one piece. On paper, 20,000 tokens take a third of a second on one H100, and all others wait. First check that the server cuts long prompts into pieces and mixes them with writing. Lower the piece size: others run more smoothly, and the document takes longer. If that fails at your volume, separate the machines for reading and writing. That adds a cache transfer and more parts that can fail, so it is not the first step.

*More: lesson 6.29 (Serving internals), [11.16](../intermediate/16-design-chat-service.md).*
</details>

<details>
<summary><b>3.9</b> An agent sends its growing history 20 times. How do you keep that affordable?</summary>

Say it starts at 2,000 tokens and grows by 1,000 per step. It reads $20 \times 2{,}000 + 1{,}000 \times 190 = 230{,}000$ tokens, but only 21,000 are new. So caching is nearly everything: keep the beginning identical, only append, put no clock time at the top, and send all steps of one run to the same machine. Shorten old text rarely and in large pieces, since each change breaks the match. Then ask whether 20 steps are needed.

*More: lesson 8.11 (What the model sees), [11.17](../intermediate/17-routing.md).*
</details>

<details>
<summary><b>3.10</b> API or our own GPU?</summary>

A GPU costs the same busy or idle, so the share of busy time decides. At \$5.49 an hour and an assumed 2,000 tokens a second, a million written tokens cost \$0.76 at full load, \$3.81 at 20% and \$15.25 at 5%. An office tool is busy at most 24% of the week. Add a spare machine and the people. Your own GPU wins with steady high volume, data that may not leave, or a tuned model nobody hosts. Start with the API and write down the volume at which you will look again.

*More: [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), [11.21](../intermediate/21-unit-cost.md).*
</details>

<details>
<summary><b>3.11</b> The dashboard says 95% GPU utilisation. Is the machine full?</summary>

You cannot tell. That number is the [share of time in which at least one program ran on the GPU](https://docs.nvidia.com/deploy/nvidia-smi/index.html), not how much of it was used. One slow request can keep it near 100%. Look at tokens per second against your load test, the free cache memory, and the waiting line. Those also make better signals for adding machines. The opposite mistake is worse: "only 60%, so we have room", while the cache is full and requests wait.

*More: lesson 9.21 (Scaling up and down), [11.5](../beginner/05-queues.md).*
</details>

<details>
<summary><b>3.12</b> A reasoning model thinks for 2,000 tokens about "What are your opening hours?" What do you do?</summary>

Treat thinking as a purchase. Measure accuracy with and without it, for each kind of question. Easy lookups usually need none, so send them to a mode without thinking, and set a limit for the rest. A router adds its own mistakes, so count hard questions that land in the cheap mode. Remember capacity: thinking tokens hold cache memory and time like any other. If you cut thinking off halfway, test what the answer looks like then.

*More: lesson 6.38 (Reasoning models and test-time compute), [11.17](../intermediate/17-routing.md).*
</details>

## Section 4. Search and RAG

Course 7.

<details>
<summary><b>4.1</b> The assistant gives a wrong price. You paste the right page into the prompt, and it is still wrong. Will RAG help?</summary>

No. RAG does automatically what you just did by hand. The fault lies in the prompt, the page or the model. Look at the page as text first: a table may have lost its column names. Then try a clearer instruction, then a better model. If the pasted page *had* fixed it, search would be the right thing to build. This test takes five minutes, and it can save weeks.

*More: [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md), [7.8](../../07-llm-applications/beginner/08-parsing-and-chunking.md).*
</details>

<details>
<summary><b>4.2</b> RAG, fine-tuning, or the whole handbook in the prompt?</summary>

Missing facts need facts in the prompt; tuning is for behaviour that a good prompt does not fix. Whether you need *search* is a sum. In lesson 7.1 the whole handbook was 2,093 tokens against 171 for one page. At 3,000 requests a month that costs \$1.07 against \$0.09, so paste it. At 30 million it is \$10,707 against \$906, so search. Long texts add waiting time, and the model may miss a line in the middle, so test that.

*More: [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md), [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md).*
</details>

<details>
<summary><b>4.3</b> The bot gave a confident wrong answer. Debug it.</summary>

Follow the chain and stop at the first break. Is the fact in the documents? Did cutting keep it whole? Was it in the results? Was it in the text the model received? Did the answer use it? Then decide where to work with numbers: if search finds the page 80% of the time, answers are right 90% with it and 10% without it, then perfect search gains $0.2 \times 0.8 = 16$ points. Add the case to the test set.

*More: [7.15](../../07-llm-applications/intermediate/15-testing-rag.md).*
</details>

<details>
<summary><b>4.4</b> Users search for "ERR-4012" and get pages about other errors. Your search uses embeddings. Fix it.</summary>

Embeddings place similar *meanings* close together, and to them two error codes look alike. Keyword search handles exact terms, so add BM25 and join the lists. Check the tokenizer: if it cuts the code into "err" and "4012", it can still match the wrong page, so keep codes whole. For a query that is only a code, a direct lookup is better still. Test codes and normal questions as two groups, or the average will hide one of them.

*More: [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md), [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md).*
</details>

<details>
<summary><b>4.5</b> Why not simply add the BM25 score to the cosine?</summary>

They have different sizes. A cosine is at most 1, and BM25 has no fixed top, so BM25 would decide alone. Use positions instead: reciprocal rank fusion gives $1/(60 + \text{position})$ for each list. A page at place 61 in both lists gets $2/121 = 0.0165$ and beats a first place in one list, $1/61 = 0.0164$. So it rewards agreement strongly. If one search is much weaker, it drags the other down. Then use a tested weight, or drop it.

*More: [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md).*
</details>

<details>
<summary><b>4.6</b> A cross-encoder is more accurate. Why not use it on all one million documents?</summary>

It reads the question and a document together, so nothing can be prepared before the question arrives. At an example 400 pairs a second, a million documents take 42 minutes. Within a budget of 100 ms you can afford 40. So a fast search makes a shortlist, and the cross-encoder sorts it. An embedding model reads documents in advance and compares only vectors. The price of that speed: the question cannot influence how the document was read.

*More: [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md).*
</details>

<details>
<summary><b>4.7</b> Recall@50 of your shortlist is 0.60. Your boss wants recall@10 of 0.75 and offers money for a better reranker.</summary>

Decline politely. A reranker can only sort what is in the list, so 0.60 is the ceiling. Spend on the shortlist: keyword plus vector search, better cutting, a longer list, or rewriting unclear questions. First find where the other 40% are. If most sit at places 51 to 200, a longer list helps, and costs reranking time. If they are nowhere, the words or the cutting are the problem.

*More: [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md), [7.14](../../07-llm-applications/intermediate/14-hard-questions.md).*
</details>

<details>
<summary><b>4.8</b> A vendor says 512 tokens is the best chunk size, tested with "is the answer in the top five?" Do you believe it?</summary>

Not yet. Five large chunks hand over more text than five small ones, so the large ones win without searching better. Compare sizes at the same total number of tokens, on your documents. In lesson 7.8, cutting by structure into 200 to 400 tokens did best with 1,000 tokens in total, on that data. Also look at cut tables. A number without its column name is worse than no number, because the model will still use it.

*More: [7.8](../../07-llm-applications/beginner/08-parsing-and-chunking.md).*
</details>

<details>
<summary><b>4.9</b> One customer says search finds almost nothing. Everyone else is happy. What is it?</summary>

Probably the permission filter runs after the search. If this customer may see 1% of the documents and you fetch 100, on average one is left. No error appears. For users with few allowed documents, compare those exactly. For the others, use a database that filters during the search. Never solve it by showing titles of forbidden documents. Then add tests with narrow access, since a test with an administrator account will never show this.

*More: [7.12](../../07-llm-applications/intermediate/12-vector-search.md), [11.19](../intermediate/19-design-company-search.md).*
</details>

<details>
<summary><b>4.10</b> How much memory do 50 million vectors of 1,024 numbers need, and what do you do if you have 64 GB?</summary>

At 4 bytes: $50 \times 10^6 \times 1{,}024 \times 4 = 205$ GB. It does not fit, and a graph index adds its links. Compressed to 64 bytes each (PQ), it is 3.2 GB. Compressed vectors alone rank poorly, so take the best few hundred and compare those again with the full vectors from disk. Shorter vectors or one byte per number are simpler and may be enough: 1 byte gives 51 GB, which is tight. Measure recall for each.

*More: [7.12](../../07-llm-applications/intermediate/12-vector-search.md).*
</details>

<details>
<summary><b>4.11</b> You want a better embedding model for a live index of 80 million pieces. Plan it.</summary>

Old and new vectors cannot be mixed, so you build a second index next to the first. At an example 2,000 pieces a second, that is 11 hours, and changes made meanwhile must go into both. Compare on marked questions, then send a small share of users to the new one. Keep the old one until a full week has passed. The cost is double storage for that time. If the gain is within the range of your test, do not move.

*More: [7.7](../../07-llm-applications/beginner/07-embeddings.md), [11.19](../intermediate/19-design-company-search.md).*
</details>

<details>
<summary><b>4.12</b> "Who directed the film that won in the year our founder was born?" fails with every reranker. Why?</summary>

The last page shares no words with the question. Its key, the name of the film, stands on another page. So the system must search, read, and search again. If all parts are known at the start ("compare A and B"), splitting the question is enough and cheaper. Count such questions first. If they are 2% of traffic, a loop for everyone slows down the other 98%. Send only the hard ones there, and limit the number of searches.

*More: [7.14](../../07-llm-applications/intermediate/14-hard-questions.md), lesson 8.13 (Agentic RAG: when to search again).*
</details>

<details>
<summary><b>4.13</b> Every answer has a citation, and every citation points to a real page. Can we tell customers the answers are checked?</summary>

No. A page can exist and not support the sentence. In lesson 7.9, the check in code passed every sentence where only the word "not" was added. Code catches missing and invented citations. For support you need a judge that compares each claim with the page, and that judge needs its own test on damaged answers. What you can say: "Each answer shows its source, so you can check it."

*More: [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md), [7.15](../../07-llm-applications/intermediate/15-testing-rag.md).*
</details>

<details>
<summary><b>4.14</b> Your bot makes up answers. After a new prompt it makes up fewer, and users are angrier. What happened?</summary>

It probably refuses questions it could answer. Refusing has two errors: answering without evidence, and refusing with evidence. Measure both, on questions with and without an answer in the library. Then set the balance by cost: for medicine doses a needless refusal is cheap, for opening hours it is not. A judge can also reward this fault, because a refusal contains no false claim. Count refusals apart from faithfulness.

*More: [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md), [7.15](../../07-llm-applications/intermediate/15-testing-rag.md).*
</details>

<details>
<summary><b>4.15</b> Your LLM judge agrees with people on 90% of answers. Can it replace them?</summary>

Not on that number. If 90% of answers are good, a judge that always says "good" agrees 90% of the time. Ask how many of the *bad* answers it catches, and for kappa, which removes agreement by luck. With 80% passes on both sides, luck alone gives 68%, so an agreement of 88% is a kappa of 0.62. Check for a taste for long answers, and swap the order in comparisons. Keep people for a sample each week.

*More: [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).*
</details>

## Section 5. Pictures and documents

Course 7, and lesson 5.22 for detectors.

<details>
<summary><b>5.1</b> The model misreads a small number on a scanned page. Do you improve the prompt?</summary>

No. First find out how high the number is, in pixels, *after* the processor has resized the page. If only a few are left, no prompt can bring them back. Crop the region and send it alone, or raise the size setting, which costs more tokens. Enlarging a blurry original does not help. If the number is clearly visible and still wrong, then it is a matter of the model, and tuning or a second reading may help.

*More: [7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md), [7.41](../../07-llm-applications/advanced/41-fine-tuning-a-vlm.md).*
</details>

<details>
<summary><b>5.2</b> CLIP says "beagle, 96%". The photo shows a cat. Explain.</summary>

The 96% compares only the labels on your list. If no label fits, one still wins. The numbers must add up to 1, so they cannot say "none of these". Add a cut-off on the raw similarity, chosen on photos of unknown things, and test it on others. Do not show the 96% to users as a certainty. A similar trap: written words in a photo can beat what the photo shows.

*More: [7.22](../../07-llm-applications/intermediate/22-clip.md).*
</details>

<details>
<summary><b>5.3</b> We must check that a warning sign hangs to the left of the door. Is CLIP enough?</summary>

No. In lesson 7.22 it scored about 50% on left against right, like a coin. It matches content and not arrangement. Use a detector that returns boxes for "sign" and "door", and compare their positions in code. Then your errors come from missed or misplaced boxes, which you can measure. Decide what counts as "left" when the boxes overlap. If photos can be mirrored, no method will save you.

*More: [7.22](../../07-llm-applications/intermediate/22-clip.md), lesson 5.22 (Scoring a detector: IoU, NMS and mAP).*
</details>

<details>
<summary><b>5.4</b> Plain OCR, a vision model, or both, for reading invoices?</summary>

OCR with rules is cheap and can only return what was read, but it breaks on new layouts. A vision model copes with layouts, and can write a number that is not on the page. Test three ways with the *same* language model: OCR text, picture, both. Then only the input differs. Score each field, and count wrong, missing and invented values apart. An invented value is usually worse than a gap, because nobody goes back to check it.

*More: [7.25](../../07-llm-applications/intermediate/25-reading-documents.md).*
</details>

<details>
<summary><b>5.5</b> OCR got every character right, and the extracted total is wrong. How?</summary>

The layout was lost. The words came in the wrong order, or a rule took the subtotal. So rebuild the rows from the positions of the words before searching. To find who is at fault, feed the reader a perfect transcript: if it still fails, better OCR will not help. Then use what invoices repeat: lines should add up to the subtotal, and tax should fit.

*More: [7.25](../../07-llm-applications/intermediate/25-reading-documents.md).*
</details>

<details>
<summary><b>5.6</b> Cut the image tokens by four, with as little damage as possible.</summary>

Merge each block of 2 x 2 neighbours into one token: 4,096 become 1,024. Reading gets cheaper and the cache smaller. The information is packed tighter, and small print suffers first, because one token now covers more letters. For photos it may be fine. For documents, rather crop the regions that matter, or send few tokens first and zoom in when needed. The merged model must be trained, so in practice you often choose another model.

*More: [7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md).*
</details>

<details>
<summary><b>5.7</b> You tuned a vision model on receipts, and the score rose a lot. How do you know that it reads the picture?</summary>

Ask it about the wrong pictures. Give each question a different receipt. If the score stays high, it answers from habit: the same shops appear in training and test, or a field nearly always has the same value. Split by shop, not by receipt. Also count what was trained: layer names such as `q_proj` exist in the vision part too, so you may have tuned more than you think.

*More: [7.41](../../07-llm-applications/advanced/41-fine-tuning-a-vlm.md).*
</details>

<details>
<summary><b>5.8</b> Run a 2-billion-weight vision model on phones, offline, for receipts. Outline it.</summary>

(1) Weights in 4 bits: about 1 GB, plus cache and picture memory. (2) Before any tuning, convert the untouched model for both phone systems and run it, since an unsupported operation can end the plan. (3) Crop and straighten the receipt first. (4) Tune, then test the converted file on real photos. (5) Measure time and heat over 20 receipts in a row, not one. (6) If the sums do not agree, ask the user. Compare with sending the photo to a server.

*More: [7.31](../../07-llm-applications/advanced/31-qlora-and-memory.md), [7.25](../../07-llm-applications/intermediate/25-reading-documents.md), [7.41](../../07-llm-applications/advanced/41-fine-tuning-a-vlm.md).*
</details>

## Section 6. Agents and security

Course 8.

<details>
<summary><b>6.1</b> Refund requests follow five known steps. Build an agent?</summary>

No, a workflow: your code picks the next step, and the model does the language parts. You get lower cost, equal runs, and a test for each step. An agent earns its price only when the next step depends on what was just found, and nobody can write the paths down, as in finding a bug. A mix is common: a fixed frame with one free step inside. If you see the workflow collecting dozens of exceptions, think again.

*More: lesson 8.5 (Workflow, plan or agent?).*
</details>

<details>
<summary><b>6.2</b> Each step of an agent is right 95% of the time. How often is a ten-step job right?</summary>

$0.95^{10} = 60\%$, if errors are independent and never repaired. Both conditions matter. Agents can notice and repair errors, which raises the number, and hard tasks fail together, which changes the pattern. So use the sum as a warning and then measure whole jobs. A check that finds errors is worth much: in lesson 8.5, one that catches 80% lifted three 90% steps from 72.9% to 91.8%. A check as blind as the writer adds little.

*More: lesson 8.5 (Workflow, plan or agent?), lesson 8.7 (Once is not enough: pass@k and pass^k).*
</details>

<details>
<summary><b>6.3</b> A supplier reports "pass@3 of 99%" for its agent. Do you buy it for customer service?</summary>

Ask for pass^3. pass@3 means that one of three tries worked. A customer gets one try. If a task passes 80% of the time, pass@3 is $1 - 0.2^3 = 99.2\%$, while all three pass only $0.8^3 = 51.2\%$ of the time. pass@k is fair when something can pick the good try, such as tests for code. Also ask for the number of tasks and the range, since runs of the same task belong together.

*More: lesson 8.7 (Once is not enough: pass@k and pass^k).*
</details>

<details>
<summary><b>6.4</b> All arguments were valid, and the refund went to another customer's booking. What must change?</summary>

Not the schema. It checks form, and the booking number had the right form. Take the customer's identity from the login and never from the model, and check in code that the booking belongs to that customer. In general, do not ask the model for something your program already knows. The same hole exists in reading: safe SQL parameters do not help if the model chooses whose rows to read.

*More: lesson 8.3 (Tools a model can use), lesson 8.20 (Filters and what they miss).*
</details>

<details>
<summary><b>6.5</b> Do we need MCP?</summary>

Count programs and tools. With 4 programs and 6 tool sources, private adapters mean up to 24 pieces, and a shared protocol 10. With one agent and functions in the same program, it saves nothing: call them directly. MCP gives connection only. Permissions, trust in the server, short tool lists and safe repeats remain your work. A tool description from a stranger is text in your prompt, so pin its version and approve changes.

*More: lesson 8.10 (MCP: one plug for many tools), lesson 8.34 (Things you download).*
</details>

<details>
<summary><b>6.6</b> The agent's history is too long. You hide one old result at every step, and the bill goes up. Why?</summary>

Each change near the start ends the saved prefix there, and everything behind it is charged as new. In lesson 8.11, 7,920 tokens cost more than 25,800 that stayed unchanged. So shorten rarely, and much at a time. Choose the method by what you lose: hiding results keeps the list of actions, a summary keeps meaning but forgets what its writer found unimportant. Copy ids, amounts and limits with code. Keep the full record outside.

*More: lesson 8.11 (What the model sees).*
</details>

<details>
<summary><b>6.7</b> A customer moved house. Next month the agent uses the old address. How should memory work?</summary>

Give each fact a key, with one current value per key: a new address closes the old one. Pure similarity search returns both, and "take the newest message" fails on "just this once, send it to my sister". So decide when *writing* whether something is lasting. Store owner, source and date. If the model's update is unclear, change nothing. Test also that the agent says "I was never told" when that is true.

*More: lesson 8.12 (Memory between sessions).*
</details>

<details>
<summary><b>6.8</b> One agent or five?</summary>

Start with one. Several help when parts are independent, mostly reading, and one history would become too long. In the example of lesson 8.28, one agent read 135,000 tokens and a team 67,500. With 5 extra steps per worker to get started, the team needed 177,500. What gets lost is everything nobody passes on. Let many read and one write. Compare at the same token budget, or you only prove that more tokens help.

*More: lesson 8.28 (One agent or many?).*
</details>

<details>
<summary><b>6.9</b> The agent crashed while paying a refund. The log says "started". What now?</summary>

You know only that the payment *may* have happened. Paying again could pay twice, and doing nothing could cheat the customer. If each payment carries a key that the payment service remembers, send it again with the same key. Otherwise look the payment up, or ask a person. Save the model's decisions as well: asked again, it might choose a different amount, and then the saved steps no longer fit.

*More: lesson 8.14 (When it crashes halfway).*
</details>

<details>
<summary><b>6.10</b> Design an agent that handles refunds for a shop.</summary>

(1) Mostly a workflow, with the model reading the request and writing the reply. (2) Tools: find order, check the rule (plain code), refund. Customer from the login. (3) Limits in code: per refund, per customer and day, total per hour. (4) Above the limit, a person sees the real values and approves that one call. (5) Test the end state in the database, run each task several times, and include attacks hidden in order notes. (6) Watch wrong refunds, not only solved cases.

*More: lesson 8.17 (Project 2: an agent you can trust with bookings), lesson 8.21 (Give it less power).*
</details>

<details>
<summary><b>6.11</b> An assistant reads our mail, our documents and the web. What worries you?</summary>

Three things together: private data, text from strangers, and a way out. A web page can contain orders, the model may follow them, and data leaves by mail or in a link. A rule in the prompt lowers the chance, not the damage. So remove one of the three: the part that browses has no access to mail, or sending needs approval of the real text and receiver. Even without private data, it can still send false messages in your name.

*More: lesson 8.19 (Prompt injection against your own agent), lesson 8.36 (Designs that hold when the model is fooled).*
</details>

<details>
<summary><b>6.12</b> A filter catches 90% of attacks with 1% false alarms. How good is it?</summary>

It depends on how rare attacks are. Of 10,000 messages a day with 50 attacks, it catches 45 and rings for 99.5 honest ones. So 31% of the alarms are real, and 5 attacks get through. Is 100 annoyed customers a day acceptable, and what can the 5 do? If one can empty an account, a filter is the wrong tool: take that power away in code. Test it on kinds of attacks it has not seen.

*More: lesson 8.20 (Filters and what they miss).*
</details>

<details>
<summary><b>6.13</b> "We ran 300 attacks, and none worked. We are safe." Your reply?</summary>

Zero in 300 still allows a success rate of about $3/300 = 1\%$, and only for attacks like those. At a true 1%, somebody who tries 100 times succeeds in 63% of cases. Ask which kinds were tried, and whether they were written before or after the defence. Let somebody who knows the defence attack it. Report normal tasks too, since an agent that refuses everything also scores 300 out of 300.

*More: lesson 8.24 (Attack it before others do).*
</details>

<details>
<summary><b>6.14</b> The agent writes "Your refund is done", and the LLM judge passes it. Good test?</summary>

No. The reply is a claim. Look in the database: was the right amount refunded, once, for the right booking, and did *nothing else* change? Compare the whole state before and after, and allow only the requested difference. Check your grader too: doing nothing must fail, and a correct solution by another route must pass. If a grader passes 10% of bad runs and most runs are bad, many of your passes are false.

*More: lesson 8.6 (Build a test for an agent).*
</details>

## Section 7. Data, cloud, delivery and monitoring

Courses 3, 4, 9 and 10.

<details>
<summary><b>7.1</b> Scores for all customers, once a day or at each request?</summary>

Ask how fast the input changes, and who waits. A list for Monday's calls needs a nightly job: cheap, easy to repeat, easy to check before use. A search query exists only at the moment of the request, so it needs a service. In between, compute the heavy part at night and a light part live. A service adds waking hours: somebody must answer when it fails at 3 a.m. Do not pay for that because it looks modern.

*More: lesson 10.20 (A list or a service?).*
</details>

<details>
<summary><b>7.2</b> The offline score is brilliant, and the live model is poor. First suspect?</summary>

A value from the future. For example, "purchases in 30 days" was joined as it stands today, not as it was on the day of the prediction. Join each row as of its own moment, and by the time when *your system knew* the value, not when it happened. A payment of 6 May that arrived on 9 May may not be used on 8 May. No random split reveals this. Then check whether live features are computed differently.

*More: lesson 10.13 (The join that must not see the future), lesson 4.3 (Splits and leakage).*
</details>

<details>
<summary><b>7.3</b> The same feature has two values: 120 in training and 200 live. How does that happen, and how do you find it?</summary>

Two programs compute "the same" thing. Say training subtracts returns, and the service, written by another team, does not. With a weight of 0.004 per pound and nothing else, the chance moves from 61.8% to 69.0%. No error appears. Log the features as served, recompute them later with the training code, and compare row by row. The lasting repair is one definition used by both. Other sources: old values, defaults for missing data, library versions.

*More: lesson 10.14 (Same name, different number).*
</details>

<details>
<summary><b>7.4</b> The nightly job died halfway. Someone starts it again, and some customers are called twice. Fix the design.</summary>

Make a second run harmless. Write the whole day to a temporary place, then replace that day in one move. Never append. Pass the date in as an input, so a rerun on Tuesday still means Monday. Then retries are safe, and they help: six steps that each fail 5% of the time break 26% of nights, and with one retry 1.5%, if faults are independent. Retry only what can heal by itself; bad data will fail again.

*More: lesson 3.23 (Pipelines that can run again), lesson 10.12 (When a run fails halfway).*
</details>

<details>
<summary><b>7.5</b> The model uses "payments in the last ten minutes". What can go wrong live?</summary>

Events arrive late and out of order. Count by the time they *happened*, wait a little for stragglers, and choose that wait from data. For training, use only what had arrived by the moment of each prediction, or the model learns from numbers it will never see live. Decide what happens if the stream stops: a count of zero looks like a quiet customer. Send "unknown" and use a rule for it.

*More: lesson 3.38 (Windows, late events and state), lesson 10.31 (Do you need a feature store?).*
</details>

<details>
<summary><b>7.6</b> Seven of our features are red on the drift dashboard. Do we retrain?</summary>

Not yet. If 7 features are tested weekly at 5%, one rings in 30% of quiet weeks. And a moved input is a reason to look, not proof of harm. First ask whether the data broke: prices in pence, a missing country. Retraining on broken data makes it worse. Then ask whether decisions changed, and whether quality fell on rows whose outcome is known. Compare also with the same weeks last year.

*More: lesson 10.24 (Did the data move?), lesson 10.26 (Alarms people still read).*
</details>

<details>
<summary><b>7.7</b> Fraud is confirmed 60 days later. How do you watch the model today?</summary>

In layers. Today: input checks, the share of flagged payments, the spread of scores. In days: what the reviewers decide, though they only see flagged cases. After 60 days: the true result, for payments of 60 days ago. Label each chart with the age of its truth. The classic mistake is to count "not reported yet" as "honest": then the newest weeks always look wrong. Let a small random share of low scores be reviewed, to see what you miss.

*More: lesson 10.25 (Is it still right?), [11.13](../intermediate/13-design-fraud.md).*
</details>

<details>
<summary><b>7.8</b> Shadow or canary?</summary>

They answer different questions. In a shadow, the new model gets copies of the requests and nobody sees its answers: you find crashes, slowness and differences at no risk to users. You cannot see how users react. A canary serves a small real share, with a rule for stopping written beforehand. To meet a 1-in-100 fault at least once with 95% chance, you need 299 requests. A shadow must not act: it may never send the mail or make the payment.

*More: lesson 10.21 (Shadow: run it, do not use it), lesson 10.22 (A canary with a stop rule).*
</details>

<details>
<summary><b>7.9</b> The ranking score is 3% better offline, and the A/B test is flat. What do you check?</summary>

In order of cost. Was the test able to see it? A small lift needs many people. Is the split healthy (sample ratio)? Is the live model the one you tested: same features, no silent fallback after a timeout? Did later rules remove what it changed? Then the score itself: it was computed on clicks made under the *old* ranking, which favour it. Last, segments, as ideas and not as proof. "Flat" with a wide range means that you do not know yet.

*More: lesson 4.29 (Reading an A/B test), lesson 4.30 (How A/B tests go wrong), [11.11](../intermediate/11-learning-from-clicks.md).*
</details>

<details>
<summary><b>7.10</b> Conversion is 10%. How many people do you need to detect 11%, and may you look every day?</summary>

About 14,749 in each group, for 5% false alarms and 80% power. Half the effect needs four times as many. Looking every day and stopping at the first good result breaks the 5%: with five looks it is 14.2%. Either wait, or plan the looks with stricter limits. Run whole weeks. If you have 2,000 visitors a week, this test takes 15 weeks, so choose a bolder change or a different measure.

*More: lesson 4.28 (Designing an A/B test), lesson 4.30 (How A/B tests go wrong).*
</details>

<details>
<summary><b>7.11</b> Alarm at night. You roll the model back, and nothing improves. What did you miss?</summary>

That the model may not be the fault. Ask what changed: data, code, model or the world. If prices suddenly arrive in pence, the old model gets the same wrong input. So limit the damage first: hold the list, use last week's, or use a simple rule. Then find the cause, and recompute what was wrong. Rollback is the right first move only if a release happened just before. Keep the bad rows out of the next training.

*More: lesson 10.28 (The bad Monday).*
</details>

<details>
<summary><b>7.12</b> The dashboard shows a p95 of 550 ms. Server A takes 100 ms and server B 1,000 ms. What is the true value?</summary>

Somebody averaged two percentiles, and that number describes nobody. If A has 900 requests and B has 100, sort all 1,000: number 950 is one of B's, so the true p95 is 1,000 ms. Collect counts per time bucket on each server, add the buckets, then read the percentile. The buckets limit the precision, so put a border at your promise.

*More: lesson 10.23 (What to write down).*
</details>

<details>
<summary><b>7.13</b> A model server on Kubernetes restarts forever. It works on your laptop. Guess.</summary>

Loading takes longer than the health check allows. If loading needs 150 seconds and the check gives up after three tries of 10 seconds, it is killed at about 30, and starts again. Add a startup check that allows, say, 300 seconds. Keep "alive" (restart me) apart from "ready" (send me traffic). And never let "alive" test the database, or one slow database restarts every server at once. Other suspects: too little memory, a missing file.

*More: lesson 9.23 (Serving on Kubernetes), lesson 9.7 (Running a model service).*
</details>

<details>
<summary><b>7.14</b> Traffic doubles, CPU stays calm, and the waiting line explodes. What is wrong with the scaling?</summary>

It watches the wrong signal. The GPU does the work, so CPU says nothing. Scale on requests in progress or in line. Then look at the delay: with an example 390 seconds to get a machine, load the image and the model, 20 requests a second too many leave 7,800 waiting. So keep spare capacity, start earlier for known peaks, and refuse or shorten work when the line is too long. Check that your quota allows the maximum.

*More: lesson 9.21 (Scaling up and down), [11.5](../beginner/05-queues.md).*
</details>

<details>
<summary><b>7.15</b> Six GPUs are free, and a job that needs four is waiting. Why?</summary>

They may be spread out: two machines with three free each. One process group on one machine cannot use both. Filling machines one by one, and not spreading, avoids it. Other causes: a quota, a missing permission for GPU nodes, too little normal memory. For jobs over several machines, start all parts or none. Otherwise two jobs can each hold half and wait for each other forever.

*More: lesson 9.20 (Scheduling and GPUs).*
</details>

<details>
<summary><b>7.16</b> CI needs to deploy to the cloud. A colleague adds an access key to the CI secrets. What do you prefer?</summary>

No stored key. CI proves who it is with a signed token and gets rights for a few minutes. The lock is the condition: exactly this repository and this branch. If it is too wide, any repository may get in, so test that a wrong one is refused. A stored key works until somebody remembers to change it, and it can leak in a log. Give the role only what this deployment needs.

*More: lesson 9.15 (Secrets and keys), lesson 9.10 (Who may do what).*
</details>

<details>
<summary><b>7.17</b> After undersampling, the fraud model says 40% for payments that are fraud 2% of the time. Is it broken?</summary>

The order may be perfect. The probabilities are not, because training saw far more fraud than there is. Undersampling multiplies the odds by a known factor, so one formula undoes it: 40% is odds of 0.667, 2% is odds of 0.0204, a factor of about 33. It matters wherever a cost decides, for example "block if the chance is above 5.9%". Check the repair on later data and for each group.

*More: lesson 4.12 (Can you trust the probability?), [11.13](../intermediate/13-design-fraud.md).*
</details>

## Section 8. System design and principal

This course.

<details>
<summary><b>8.1</b> "Design a system that detects toxic comments." What do you ask first?</summary>

What happens after detection: block before posting, or send to a person? Who wrote the definition of "toxic"? How many comments, and in which languages? What does each error cost: silencing somebody, or leaving abuse online? How many can people check in a day? With a million comments and people for 2,000 checks, you can send only 0.2% to them. That number shapes the design more than the choice of model. If nobody agrees on the definition, settle that first.

*More: [11.1](../beginner/01-from-request-to-design.md).*
</details>

<details>
<summary><b>8.2</b> 40 million requests a day. How many machines?</summary>

The average is 463 a second. Nobody lives at the average, so take three times that: 1,389. If a load test shows 200 a second per machine and you use 60%, that is 11.6, so 12, plus one spare: 13. At an example \$1 an hour, \$9,490 a month. The result depends most on the peak factor and the tested limit, so measure these two. If losing a whole site must be survived, one spare is not enough.

*More: [11.4](../beginner/04-sums-on-paper.md).*
</details>

<details>
<summary><b>8.3</b> A server is 95% busy. Efficient?</summary>

On paper, and slow for users. With random arrivals and random work of 100 ms on average, the wait is $\frac{\text{busy}}{1 - \text{busy}} \times 100$ ms: 100 ms at 50%, 900 at 90%, 1,900 at 95%. A nightly batch job may run at 95%, because nobody waits. For users, stay lower, share one line over several servers, and separate long from short work. The formula holds for one server and steady traffic. Real peaks are worse.

*More: [11.5](../beginner/05-queues.md).*
</details>

<details>
<summary><b>8.4</b> The cache answers 90% of requests, so we halved the database. Then the cache restarts. What happens?</summary>

Everything goes to the database. At 1,000 requests a second it normally sees 100, and now 1,000: ten times as much, on half the machine. It slows down, callers try again, and the cache cannot fill. So size for a cold start, or let only a limited number through. Let one request refill an expired key while others wait or get the old value. Write down which data may be old, and for how long.

*More: [11.6](../beginner/06-caches.md).*
</details>

<details>
<summary><b>8.5</b> Every service is fast 99% of the time, but the page is slow for most users. How?</summary>

The page makes many calls and waits for the slowest. With 100 calls, $1 - 0.99^{100} = 63\%$ of pages meet a slow one. Make fewer calls, send them at the same time, and set a deadline after which the page appears without the missing part. Do not simply retry: three layers with three tries each can turn one call into 27, just when the service is struggling. Give retries a budget.

*More: [11.7](../beginner/07-when-parts-fail.md).*
</details>

<details>
<summary><b>8.6</b> Why can the first stage of a recommender not use "how often did this user click this shop"?</summary>

It must search millions of items in milliseconds. That works only if item vectors are ready beforehand, and so they cannot depend on the user. A feature of the *pair* exists only at the request. So the first stage is rough and fast, and the second uses pair features on a few hundred items: at an example 20 microseconds each, 500 take 10 ms and ten million take 200 seconds. If the first stage finds 7 of 10 good items, 7 is the ceiling.

*More: [11.10](../intermediate/10-two-stage-ranking.md).*
</details>

<details>
<summary><b>8.7</b> Item A got 30 clicks from 100 views at the top. Item B got 10 from 100 in third place. Which is better?</summary>

Perhaps B. If people look at the top place always and at the third 25% of the time, the corrected rates are 0.30 and $0.10/0.25 = 0.40$. Train on raw clicks, and the model learns to repeat the old ranking. The correction needs the right looking-chances: they come from showing a small share of traffic in random order. With a tiny chance, one lucky click counts very much, so limit the weights.

*More: [11.11](../intermediate/11-learning-from-clicks.md).*
</details>

<details>
<summary><b>8.8</b> Design a chat service for one million daily users. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. Load: 5 messages each is 58 a second, 174 at the peak.
2. At 10 seconds each, 1,740 run at once.
3. Size by memory *and* by speed, and take the larger.
4. Options: one pool, or separate pools for long prompts.
5. Failures: cache memory full, a machine lost at the peak, minutes to load a model. Shorten answers or refuse, with a message.
6. What changes it: longer conversations, thinking tokens, a cheaper API.

*More: [11.16](../intermediate/16-design-chat-service.md).*
</details>

<details>
<summary><b>8.9</b> Design search for a shop with 20 million products. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. 5,000 searches a second, results within 300 ms.
2. Vectors of 384 numbers: 30.7 GB, or 7.7 GB at one byte.
3. Baseline: keyword search with a small ranking model. Rival: keywords, vectors and a reranker.
4. Reranking 50 items is 250,000 pairs a second, the expensive part, so store popular results.
5. Failures: reranker down, old prices, a typed code finds nothing.
6. Decide by sales in a test, and by searches without a result.

*More: [11.12](../intermediate/12-design-product-search.md).*
</details>

<details>
<summary><b>8.10</b> Design a system that stops payment fraud. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. 10 million payments a day, 0.1% fraud, answer in 100 ms.
2. Costs decide: if a missed fraud costs \$80 and a blocked customer \$5, block above $5/85 = 5.9\%$.
3. A manual check at \$2 opens a middle zone, limited by the number of reviewers.
4. Boosted trees with rules first; links between cards and devices later.
5. Failure: features missing, so safe rules with a limit on the amount.
6. Labels come weeks late, and attackers adapt.

*More: [11.13](../intermediate/13-design-fraud.md).*
</details>

<details>
<summary><b>8.11</b> Design search over ten million company documents. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. 80 million pieces of 768 numbers: 245.8 GB, or 61.4 GB at one byte.
2. Permissions are the hard part. If someone may see 5% at random, filtering the top 10 afterwards leaves nothing 60% of the time, so filter inside the search.
3. Options: one index with filters, or one per department.
4. A removed right must work within minutes.
5. Permission service down: show nothing. Model down: show the documents.
6. Change of embedding model: two indexes.

*More: [11.19](../intermediate/19-design-company-search.md).*
</details>

<details>
<summary><b>8.12</b> Design a system that reads ten million pages a day. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. 116 pages a second. At an example 2 per GPU and 80% use, 73 GPUs around the clock, or 218 in eight hours.
2. If 3% need a minute of checking, that is 5,000 hours a day, 715 people. This decides the design.
3. So work on trusted confidence and fewer checks.
4. A queue, where the same page twice gives one result.
5. Broken files go to a side queue.
6. A tighter deadline would need more machines.

*More: [11.20](../intermediate/20-design-document-pipeline.md).*
</details>

<details>
<summary><b>8.13</b> Design the feed of a short-video app. (Large question: talk for 30 minutes, then open the outline.)</summary>

1. Agree on the goal: minutes watched alone rewards endless scrolling, so add returns next week, and reports.
2. Several sources: similar users, followed people, new videos.
3. A second model scores a few hundred for finishing, liking, reporting.
4. Final rules: variety, safety. Measure the list *after* them.
5. New videos have no clicks, so use their content, and reserve a small random share.
6. Fallback: popular videos of the hour. Judge by a test over weeks.

*More: [11.10](../intermediate/10-two-stage-ranking.md), [11.11](../intermediate/11-learning-from-clicks.md), [11.15](../intermediate/15-project-recommender.md).*
</details>

<details>
<summary><b>8.14</b> Send easy questions to a small model and hard ones to a large one. Does it pay?</summary>

Work it out per 1,000 requests. Small costs \$1 and is right 800 times. Large costs \$10 and is right 950 times. A checker sends on 150 of the 200 wrong answers and 160 good ones. Cost: $1 + 3.10 = \$4.10$. Right: $640 + 0.95 \times 310 = 934.5$. So 59% cheaper for 1.5 points. Is that worth it? If one wrong answer costs \$1, no: you save \$5.90 and lose \$15.50. And everything hangs on the checker.

*More: [11.17](../intermediate/17-routing.md).*
</details>

<details>
<summary><b>8.15</b> Users love the feature, and it loses money. How?</summary>

Look at heavy users, not at the average. A \$10 plan with \$2 for payment and support, at \$0.02 a request, breaks even at 400 requests a month. If 90% of users make 100 and 10% make 2,000, the average user leaves \$2.20, but each heavy user loses \$32. If more heavy users come, the profit is gone. Options: a fair limit, a second price, or cheaper requests. Before you cut, ask whether the heavy users bring the others.

*More: [11.21](../intermediate/21-unit-cost.md).*
</details>

<details>
<summary><b>8.16</b> Build or buy a labelling tool? Convince the finance lead.</summary>

Three years, all costs. Build: 3 people for 6 months at \$20,000 is \$360k, upkeep with 1.5 people for 2.5 years \$900k, machines \$120k: \$1.38M. Buy: \$250k a year, \$80k to connect, \$180k for a quarter person: \$1.01M. Now say what flips it: if upkeep needs only half a person, building costs \$780k and wins. So check that number first. Ask for a price rise limit and an export of your data.

*More: [11.26](26-build-or-buy.md).*
</details>

<details>
<summary><b>8.17</b> When does a shared ML platform pay for itself?</summary>

Compare the weeks it saves with the weeks it costs. If setup takes 3 weeks per launch and the platform cuts it to 1, a team with 4 launches a year saves 8 weeks. Three platform engineers cost 138 weeks. So it needs 18 teams that really *use* it. With six teams, shared templates may be the better answer. The usual failure is a year of building without a user. Start with one team that has a real pain.

*More: [11.28](28-platforms.md).*
</details>

<details>
<summary><b>8.18</b> The new system wins on average: 180 decisions better, 90 worse. Do you switch?</summary>

Look at the groups first. In one group of 500, it was right 10 times where the old one was wrong, and wrong 45 times where the old one was right: a net loss of 35. Switch the others and leave that group on the old system, with an owner and a date. Also check the 30 cases where both are wrong. And do not aim for perfect agreement, or you copy the old mistakes.

*More: [11.22](../intermediate/22-migrations.md).*
</details>

<details>
<summary><b>8.19</b> A migration has cost \$600k of a planned \$900k. It is late. Continue?</summary>

The \$600k is gone whatever you decide. Compare only what comes. If two more months cost \$300k and then save \$75k a month, that pays back in 4 months: continue. If it needs eight more, \$1.2M pays back in 16, and other work may be better. Ask why this estimate should be right when the last one was not. A stop rule written at the start makes the talk much easier.

*More: [11.22](../intermediate/22-migrations.md).*
</details>

<details>
<summary><b>8.20</b> You inherit 40 models on 9 serving systems. Your first 90 days?</summary>

Count before you change. For each model: owner, what decision it drives, money at risk, last training, alarms. Then protect the few that matter most, on the systems where they run, and switch off what nobody uses, after asking. Listen to each team, since every system once solved a real problem. Only then propose a target, moving one painful system first. Naming the target in week one is the classic mistake: you will not yet know who depends on what.

*More: [11.22](../intermediate/22-migrations.md), [11.25](25-decisions.md), [11.34](34-final-project.md).*
</details>

<details>
<summary><b>8.21</b> Six teams should use one platform, and you are nobody's boss. How?</summary>

Assume their refusal is reasonable: moving costs them weeks. Talk to each alone, and write down their objection so well that they agree with the wording. Fix the best one. Then help one team with a real pain to move, and let *them* tell the others what it was like. Make the easy way better where it hurts: waiting, night calls. Accept that one team may have a true special case. An order from above comes last, and costs trust.

*More: [11.31](31-influence.md), [11.28](28-platforms.md).*
</details>

<details>
<summary><b>8.22</b> A model was wrong for three weeks, and nobody noticed. What do you repair?</summary>

Two things. The model: stop the damage, count the wrong decisions, tell those affected. And the three weeks, which are the larger fault. Why was there no alarm, why no owner, why did the business figures not show it? Give each important model an owner, one alarm on its *result*, and a short regular look at the numbers. Do not add a hundred charts. Measure the time to notice, and test it by planting a fault.

*More: lesson 10.28 (The bad Monday), lesson 10.26 (Alarms people still read), [11.23](../intermediate/23-reading-failures.md).*
</details>

<details>
<summary><b>8.23</b> When would you refuse to use machine learning?</summary>

When a rule does nearly as well. If a rule gets 92% of the value, and the model's extra 8% is worth \$40,000 a year, it does not pay for people, checks and night calls. Also when nobody can tell later whether it was right, when one error is terrible and nobody reviews it, or when people disagree about the right answer: a model would hide that quarrel, not settle it. Say what would change your mind, such as ten times the volume.

*More: [11.1](../beginner/01-from-request-to-design.md), [11.25](25-decisions.md).*
</details>

<details>
<summary><b>8.24</b> How do you govern models at a bank without stopping all work?</summary>

Sort by risk. A lending model gets an independent review, limits and monitoring. An internal search tool gets a short form. One heavy process for all makes teams hide models. Produce the evidence automatically from training runs. Know the current rules: in the US, the Federal Reserve's [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) replaced SR 11-7 in April 2026. A refused applicant must get [specific reasons](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/), and "low score" is not enough. Ask the lawyers early.

*More: lesson 10.32 (The model's file), [11.25](25-decisions.md).*
</details>

<details>
<summary><b>8.25</b> The director wants the launch on 1 March. You believe in May. What do you say?</summary>

Not "impossible", and not "we will try". Show what the date depends on: "Testing takes ten weeks, and seven are left." Offer choices: a smaller version on 1 March for one group, the full one in May, or 1 March without the test, with the risk written down and a name under it. Say how sure you are, and when you will know more. If the director decides against you, support it in public, and record the reason.

*More: [11.31](31-influence.md).*
</details>

## Quick fire

One sentence each. Cover the right side.

| Question | Answer |
|---|---|
| What does temperature do? | It divides the scores before the softmax: below 1 sharper, above 1 flatter. The order stays the same |
| Why cache keys and values, but not queries? | A query is used only when its own token is processed |
| Is FlashAttention an approximation? | No. It gives the same result with less memory traffic |
| When does static batching waste nothing? | When all answers have the same length |
| Does an expert model save memory? | No. It saves work per token, and all experts must be stored |
| Jailbreak or injection? | In a jailbreak the user pushes past a refusal. In an indirect injection a stranger's text gives the orders |
| Why safetensors and not pickle? | Opening a pickle file can run code. A safetensors file only holds numbers |
| "Alive" or "ready"? | Alive decides about restarts, ready about traffic |
| Reliable output format: is it also correct? | No. Forced decoding makes it valid, not right |
| Recall or precision for a shortlist? | Recall. The next stage can remove, but it cannot find |
| "Not significant": no effect? | No. Look at the range. It may just be too little data |

**Next: [11.34 Final Project: Turn a Struggling Group Around](34-final-project.md).** The last design is a whole group of teams: 25 models, a list of wishes twice as long as your time, and a third month in which the plan breaks.
