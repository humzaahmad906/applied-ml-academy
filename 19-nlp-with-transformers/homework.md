# Homework: Module 19, NLP with Transformers

One block per lesson. Read the lesson first, then do the task.

## 17. Lab 1: Embeddings and Tokenizers

Lesson: [17-lab-embeddings-tokenizers.md](17-lab-embeddings-tokenizers.md)

1. **Window and dimension sweep.** Retrain skip-gram with `W=2` and `W=10`, and with `DIM=50` vs `DIM=200`. Which analogies improve, which degrade, and how does training time scale? Report neighbors for `king` and `france` in each setting.
2. **CBOW instead of skip-gram.** Flip the objective: predict the center word from the average of its context vectors. Reuse the negative-sampling loss. Compare neighbor quality and training speed against skip-gram on the same corpus.
3. **A second WEAT test.** Build target/attribute sets for a different association (e.g. pleasant vs unpleasant words against two name groups, or flowers vs insects). Report the effect size and comment on whether the corpus supports the association.
4. **Vocab-size vs fertility curve.** Train BPE at vocab sizes {1k, 4k, 8k, 16k, 32k} and plot English and code fertility against vocab size. Where do the curves flatten, and what does that imply about picking a vocab size?
5. **Glitch-token hunt.** In the Qwen tokenizer, find tokens whose decoded string is empty, pure whitespace, or a rare fragment. Feed a few back through `encode`/`decode` and note any that behave oddly — these are candidate under-trained "glitch" tokens.

## 18. Lab 2: Transformer From Scratch

Lesson: [18-lab-transformer-from-scratch.md](18-lab-transformer-from-scratch.md)

1. **GQA.** Convert `CausalMHA` to grouped-query attention: use `n_kv_heads < n_heads` and repeat each K/V head across a group of Q heads. Report the parameter and KV-cache savings for `n_heads=8, n_kv_heads=2`, and confirm the loss curve is not materially worse.
2. **The √d ablation.** Remove the `/ math.sqrt(D)` scale and retrain. Plot the first 200 steps of loss against the scaled run and explain, in terms of softmax saturation, why the unscaled model learns slower or diverges.
3. **RoPE base sweep.** Retrain with `base` set to 500 and to 1,000,000 in `rope_tables`. Generate at a length longer than `BLOCK` and describe how the base changes length extrapolation quality.
4. **Two layers vs four.** Train a 2-layer and a 4-layer model to the same step count. Compare final val loss and the strongest induction score in each. Does the induction head strengthen with depth?
5. **min-p sampling.** Add min-p sampling (drop tokens whose probability is below `min_p * max_prob`) to `generate`, and compare its outputs at an aggressive setting against temperature 1.4. Which degrades more gracefully?

## 19. Lab 3: Fine-Tune an Encoder (the production workhorse)

Lesson: [19-lab-finetune-encoder.md](19-lab-finetune-encoder.md)

1. **Temperature scaling.** Fit a single scalar temperature $T$ on the test logits (minimize NLL by grid search over $T \in [0.5, 3]$), divide logits by $T$ before softmax, and recompute ECE. How much does calibration improve, and does accuracy change?
2. **Swap the backbone.** Rerun Part A with `distilroberta-base` and with `google/bert_uncased_L-4_H-256_A-4` (a tiny BERT). Plot accuracy vs single-example latency for the three models — where is the knee of the curve?
3. **Break the alignment on purpose.** In `align_labels`, label the *last* subword of each word instead of the first (and unmask continuations). Retrain and report the seqeval F1 drop. Explain why token accuracy barely moves while entity F1 falls.
4. **Confidence-thresholded routing.** Using the Part A calibration, pick a confidence threshold that sends the lowest-confidence 10% of predictions to "human review." Report the accuracy on the auto-handled 90% and the number of errors you caught.
5. **Fill in the cost table with real numbers.** Take current published per-token prices for one hosted small model, estimate your true prompt length, and recompute the \$/1M figure. At what monthly request volume does self-hosting a T4 break even?

## 20. Lab 4: SFT then DPO on a Small Model

Lesson: [20-lab-sft-dpo.md](20-lab-sft-dpo.md)

1. **Template ablation.** Regenerate the Part B baseline with `add_generation_prompt=False`. Describe exactly how the outputs change and explain why in terms of what the model thinks its turn is.
2. **Beta sweep.** Rerun DPO with `beta` in {0.01, 0.1, 0.5}. Plot `rewards/margins` and mean response length against beta. Which value best separates chosen from rejected without runaway length growth?
3. **Length-controlled judge.** Add a term to `judge` that neutralizes the length confound (e.g. normalize the score by a length prior, or cap the length reward). Does DPO still beat SFT under the corrected metric?
4. **Data size vs steps.** Hold `max_steps` fixed and vary the SFT subset size (200, 800, 3000 examples). Does more data help at a fixed step budget, or is step count the binding constraint here?
5. **SFT-only vs DPO.** Run DPO directly on the *base* model (skip the SFT stage). Compare against the SFT→DPO pipeline on the heuristic judge and explain why order matters.

## 21. Lab 5: RAG with a Real Eval Harness

Lesson: [21-lab-rag-eval.md](21-lab-rag-eval.md)

1. Add five adversarial questions to the golden set whose answers are *not* in the corpus (e.g., "What is the Helix phone-support number?"). Measure the abstention rate — how often does the model correctly say "I don't know"? Report it as a separate metric alongside faithfulness.
2. Sweep the retrieval pool size (5, 10, 20) feeding the reranker and plot hit@3 and MRR against it. Where does adding candidates stop helping, and what does that cost in reranker latency?
3. Replace the fusion weighting in `rrf` with a weighted sum of normalised dense and BM25 scores. Find a weight that beats plain RRF on this golden set, then argue why it may not transfer to a different corpus.
4. Swap the judge model for `Qwen2.5-1.5B-Instruct` and re-run faithfulness on the same answers. Report how many verdicts flip, and which direction they flip — this is a concrete measurement of judge reliability.
5. Add a second distractor targeting a different golden question and confirm the reranker still recovers. Then construct a distractor the reranker *cannot* fix, and explain what property made it robust to reranking.

## 22. Lab 6: Reasoning & Decoding

Lesson: [22-lab-reasoning-decoding.md](22-lab-reasoning-decoding.md)

1. Add a `repetition_penalty` sweep (1.0, 1.1, 1.3, 1.5) to the Part A loop prompt. At what value does the loop break, and what does 1.5 do to fluency?
2. In Part C, replace plain majority vote with a vote weighted by each chain's mean token log-probability (`output_scores=True` in `generate`). Does weighting beat counting at k=8?
3. The Part B extractor takes the *last* number in the output. Log the failure cases: how many CoT chains computed the right answer but got scored wrong because of extraction? Write a better extractor and re-measure.
4. Rerun Part C at temperature 0.3 and 1.0 (same k values). Which temperature gives the best k=8 accuracy, and why does too-low temperature defeat self-consistency?
5. In Part F, vary `max_new_tokens` (50, 200, 400) and prompt difficulty. When does speculative decoding's speedup grow, and can you make it *slower* than vanilla?

## 24. Interview Bank: Implementation Drills

Lesson: [24-interview-implementation.md](24-interview-implementation.md)

Do them cold. Read the prompt, cover everything below it, and write the solution in a blank editor —
then run it. The drills that matter are the ones where you reach for a hint: that hint marks the exact
edge of what you actually know versus what you recognize. Re-derive the three that hurt most a day
later. In the room, narrate the trap before you hit it ("I'll subtract the row max here so the softmax
doesn't overflow") — stating the failure mode you're avoiding is the clearest signal that you've
written this code before, not just read it.
