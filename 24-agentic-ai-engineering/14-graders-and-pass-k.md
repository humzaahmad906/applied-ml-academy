# 14: Graders, LLM-as-Judge and pass@k

Stanford slides: [Lecture 15, LLM-as-Judge and Evaluation Infrastructure](https://web.stanford.edu/class/cs329z/slides/lecture15.pdf)

## Why this matters

A benchmark is only as good as its **grader**: the thing that decides whether an attempt succeeded. Unit tests miss valid answers and accept bad ones. LLM judges have predictable biases. And because agents are random, a single run per task tells you very little. This lesson teaches you to choose and combine graders, build an LLM judge you can trust, and report results that account for randomness.

## 1. Why code checks are not enough

Code graders (tests, exact match, state checks) are ideal when there is one clearly right outcome: a bug is fixed, an order is placed, a number is correct. But many agent tasks:

- Have **many good answers** (a summary, a plan, an email).
- Care about **how** the work was done (did it follow policy? was it polite? was it safe?).
- Deserve **partial credit** (found 4 of 5 issues).

Wrong graders distort scores in both directions:

- **False negative:** an agent found a cleaner solution than the reference, and a test that expected the reference's exact output failed it.
- **False positive:** a patch passed the targeted tests but broke behaviour no test covered.

## 2. Three kinds of grader

| Grader | Cost and speed | Strengths | Weaknesses | Used by |
|---|---|---|---|---|
| **Code** | Cheap, fast | Objective, repeatable, easy to debug | Rigid. Anything untested passes | SWE-bench, Terminal-Bench, OSWorld |
| **Human** | Expensive, slow | Most nuanced, the real target | Hard to rerun, raters disagree, does not scale | Chatbot Arena, GDPval |
| **LLM judge** | Medium, fast | Flexible, scales, handles open-ended output | Random, biased, needs calibration, gameable | MT-Bench, AlpacaEval |

Any grader can look at:

- The **final state** only (the output file, the database, the final reply), or
- The **whole trajectory** (every action), which lets you check process: policy compliance, safety, efficiency.

**Combine them.** A strong setup for a support agent might be:

1. **Code:** did the refund get created with the right amount? (state check)
2. **Code:** did the agent call `verify_identity` before `issue_refund`? (trajectory check)
3. **LLM judge:** was the reply clear, polite and accurate? (rubric)
4. **Humans:** review a random 5% weekly, and every case where graders disagree.

You can require **all** checks to pass, or combine them into a weighted score with a threshold. Use "all must pass" for safety and policy, weighted scores for quality.

## 3. How LLM judges evolved

1. **Replacing text-overlap metrics.** **G-Eval** (2023) asked GPT-4 to score outputs using written criteria and step-by-step reasoning. It agreed with human ratings far better than older overlap metrics like BLEU and ROUGE. It also showed a warning sign: it preferred LLM-written text.
2. **Predicting human preference.** **Reward models** trained on human comparisons powered RLHF. **MT-Bench** and Chatbot Arena (2023) found that strong LLM judges agreed with human experts over 80% of the time, about as often as two humans agree with each other. **Prometheus** showed an open model fine-tuned for rubric grading could come close to GPT-4 as a judge.
3. **Judging agents.** Vision-language judges scored web agents from screenshots of their runs. **Agent-as-a-Judge** (2024) gave the judge its own tools to explore the workspace an agent left behind (open files, run code). On a code-generation benchmark it agreed with human experts about 90% of the time, versus about 70% for a plain LLM judge reading the output.

**Pointwise** judging scores one answer on its own ("rate 1 to 5"). **Pairwise** judging asks "which of these two is better?". Pairwise is usually more stable and closer to human preference, but needs a baseline to compare against and costs more as the number of systems grows.

## 4. Judge biases, and how to fix them

| Bias | What happens | Fix |
|---|---|---|
| **Position** | In pairwise judging, the judge favours the first (or second) answer | Judge both orders. Count a win only if it wins both, otherwise a tie |
| **Length (verbosity)** | Longer answers get higher scores | Length-controlled scoring (as in Length-Controlled AlpacaEval). Rubrics that reward concision |
| **Self-preference** | A judge favours outputs from its own model family | Use a judge from a different family than the system under test |
| **Style over substance** | Confident, well-formatted wrong answers score well | Give the judge the reference answer or the facts. Check correctness separately |
| **Randomness** | The same input gets different scores | Temperature 0, structured output, and average several judge calls if needed |

Position bias is **systematic**: running the same order 10 times will not cancel it. Only swapping the order does.

### Writing a good judge prompt

Short, checkable rubric items beat "rate the quality from 1 to 10".

```python
import json
from openai import OpenAI

client = OpenAI()

JUDGE_PROMPT = """You are grading a customer-support reply.

Policy:
{policy}

Customer message:
{message}

Agent reply:
{reply}

Score each item 0 or 1:
1. answers_question: The reply addresses what the customer actually asked.
2. follows_policy: Everything the reply says or does is allowed by the policy.
3. no_false_promises: The reply promises nothing the policy does not allow.
4. clear: A non-expert could understand the reply on first read.

Return JSON: {{"scores": {{"answers_question": 0, "follows_policy": 0, "no_false_promises": 0, "clear": 0}}, "reason": "<one sentence>"}}"""

def judge(policy: str, message: str, reply: str, model: str = "gpt-4o") -> dict:
    resp = client.chat.completions.create(
        model=model, temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            policy=policy, message=message, reply=reply)}])
    return json.loads(resp.choices[0].message.content)
```

### Calibrate before you trust

1. Hand-label 50 to 100 real items with the same rubric. Have two people label a subset to see how much humans agree.
2. Run the judge on the same items.
3. Measure agreement per rubric item (simple accuracy, or Cohen's kappa, which corrects for chance).
4. Read every disagreement. Fix the rubric wording or add examples. Repeat.

```python
def agreement(human: list[int], judge: list[int]) -> float:
    return sum(h == j for h, j in zip(human, judge)) / len(human)

def cohens_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n                   # observed agreement
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)                           # agreement by chance
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
```

A judge that agrees with your labels about as well as your labellers agree with each other is good enough to use. Re-check it whenever you change the judge model or the rubric.

## 5. Randomness: pass@k vs. pass^k

<p align="center"><img src="images/fig-14-passk.svg" alt="pass@k and pass^k move in opposite directions" width="100%"></p>
<p align="center"><em>Figure 14.1: Two agents, both 50% on average. A is consistent (always solves the same half); B is a coin flip on every task. As k grows, pass@k rewards B and pass^k punishes it.</em></p>

Agents give different results on different runs. An average success rate hides a crucial difference: is the agent **reliably** good on some tasks, or **randomly** good on all of them?

- **pass@k:** the probability that **at least one** of k attempts succeeds. Use it when you can retry and something reliable picks the winner. Example: generate 5 candidate patches, run the tests, keep one that passes.
- **pass^k** (pass-hat-k): the probability that **all** k attempts succeed. Use it when every attempt affects a real person or system. Example: a support agent talking to customers, where each customer only gets one try.

From n trials of a task with c successes, unbiased estimates are:

```python
from math import comb

def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k random attempts succeeds), estimated from n trials with c successes."""
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)

def pass_hat_k(n: int, c: int, k: int) -> float:
    """P(all k random attempts succeed)."""
    return comb(c, k) / comb(n, k)

# A task solved 5 times out of 10:
print(round(pass_at_k(10, 5, 3), 3), round(pass_hat_k(10, 5, 3), 3))   # 0.917 0.083
```

Average these over all tasks to get the benchmark score.

**An example that shows why averages are not enough.** Two agents both have a 50% average success rate on 100 tasks.

- **Agent A** solves 50 tasks every time and fails the other 50 every time.
- **Agent B** solves every task half the time, like a coin flip.

| Metric | Agent A | Agent B |
|---|---|---|
| Average success | 0.50 | 0.50 |
| pass@4 | 0.50 | 0.94 |
| pass^4 | 0.50 | 0.06 |

If you can retry and verify, B is much better. If customers get one shot and you need consistency, A is much better. **Always say which k, and how many trials n per task**, when you report these.

## 6. On the cloud: managed evaluation

### Azure: Microsoft Foundry evaluations

Foundry has built-in evaluators for agents, including **task adherence**, **intent resolution**, **tool call accuracy**, **groundedness**, **fluency**, and safety checks such as **violence** and **indirect attack** (prompt injection). You can run them in the cloud against a deployed agent version with `azure-ai-projects` 2.x, through the OpenAI-compatible **evals** API:

```python
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

project = AIProjectClient(endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=DefaultAzureCredential())
openai = project.get_openai_client()

evaluation = openai.evals.create(
    name="support-agent-eval",
    data_source_config={"type": "custom", "include_sample_schema": True,
                        "item_schema": {"type": "object", "required": ["query"],
                                        "properties": {"query": {"type": "string"}}}},
    testing_criteria=[
        {"type": "azure_ai_evaluator", "name": "task_adherence",
         "evaluator_name": "builtin.task_adherence",
         "initialization_parameters": {"deployment_name": JUDGE_MODEL},
         "data_mapping": {"query": "{{item.query}}", "response": "{{sample.output_items}}"}},
        {"type": "azure_ai_evaluator", "name": "violence",
         "evaluator_name": "builtin.violence",
         "data_mapping": {"query": "{{item.query}}", "response": "{{sample.output_text}}"}},
    ],
)

run = openai.evals.runs.create(
    eval_id=evaluation.id, name="v3 vs test set",
    data_source={
        "type": "azure_ai_target_completions",
        "source": {"type": "file_content", "content": [
            {"item": {"query": "Where is order 1042?"}},
            {"item": {"query": "Refund my last order, it arrived broken."}}]},
        "input_messages": {"type": "template", "template": [
            {"type": "message", "role": "user",
             "content": {"type": "input_text", "text": "{{item.query}}"}}]},
        "target": {"type": "azure_ai_agent", "name": "support-agent", "version": "3"},
    },
)
# poll openai.evals.runs.retrieve(...) until completed, then view run.report_url in the portal
```

### AWS: Bedrock evaluations

**Amazon Bedrock** runs **evaluation jobs** for models and for **RAG** (Knowledge Bases), with automatic metrics, **LLM-as-a-judge** metrics (correctness, completeness, faithfulness, harmfulness and others) and **human evaluation** workflows. Datasets and results live in S3. For agents, **Bedrock AgentCore** traces (OpenTelemetry in CloudWatch) record every step, and AgentCore adds evaluation features for agent quality on top of those traces. Check the current documentation, as agent evaluation on AWS is changing quickly.

**Managed or your own?** Managed evaluators are fast to set up and good for regression dashboards. But their rubrics are generic. For your core metric, write your own rubric (section 4), calibrate it against your labels, and run it either locally or as a custom evaluator in the cloud.

## Common mistakes

- Only checking that output "looks right" with an uncalibrated LLM judge.
- Pairwise judging in one order only.
- A judge from the same model family as the agent.
- Vague rubrics ("rate quality 1 to 10").
- Reporting one run per task, or an average without pass@k / pass^k.
- Using pass@k for a customer-facing agent, where pass^k is what users feel.

## Key takeaways

- Code graders where possible, LLM judges where needed, humans to calibrate and spot-check.
- Check final state and, where it matters, the trajectory.
- Fix judge biases by swapping order, controlling length, using a different model family, and calibrating against human labels.
- Choose pass@k or pass^k based on how the agent is deployed. Report both n and k.
- Foundry evaluations and Bedrock evaluation jobs make running graders at scale easy, but you still own the rubric.

## Further reading

- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023)
- Liu et al., [G-Eval](https://arxiv.org/abs/2303.16634) (2023) · Kim et al., [Prometheus](https://arxiv.org/abs/2310.08491) (2023)
- Zhuge et al., [Agent-as-a-Judge](https://arxiv.org/abs/2410.10934) (2024)
- Dubois et al., [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) (2024)
- Chen et al., [Evaluating Large Language Models Trained on Code (pass@k estimator)](https://arxiv.org/abs/2107.03374) (2021)
- [Microsoft Foundry agent evaluators](https://learn.microsoft.com/azure/foundry/) · [Amazon Bedrock evaluations](https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation.html)

## Try it

1. Take 30 outputs from any agent or chatbot you use. Write a 3 to 4 item rubric like the one above.
2. Grade them yourself. Then grade them with the LLM judge.
3. Report per-item agreement and Cohen's kappa between you and the judge. Read every disagreement and improve the rubric once.
4. For pairwise: compare two systems' outputs on 20 items in both orders. How often did swapping the order flip the verdict?
5. Run your agent 5 times on 10 tasks. Report average success, pass@3 and pass^3. Which number would you show your manager for a customer-facing launch, and why?
