<p align="center">
  <img width="100%" src="../images/banner.svg" alt="AI Agents and Security cover">
</p>

<h1 align="center">8. AI Agents and Security: Advanced</h1>

<p align="center">Decide, design, review, repair: agents of many shapes, deep security, and the day when one of them does harm.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [8.26 From a Wish to an Agent Design](26-from-wish-to-agent-design.md) |
| Size | 14 lessons, 1 of them a project. About 28 hours for the lessons and 4 to 5 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you run an agent that other people use |
| Tools used | Python's standard library, NumPy, Playwright and DSPy for three of the labs. A real model is optional |
| Install | [Set up once](../README.md#setup) |
| After this | Course [9, Cloud and Kubernetes](../../09-cloud-kubernetes/README.md), and course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You build or protect agents at work, or you finished Intermediate. Now people ask you *whether* something should be an agent, whether a colleague's agent may go live, and what to do when one has done harm.

**Start here if you can** make a run survive a crash without paying twice, write threats that can be tested, limit an agent to the rights of the person who asks, and explain what zero hits in an attack test do not say.

You do not have to read all lessons in a row:

- **You design and build agents:** 8.26 to 8.32, then 8.36 and 8.38.
- **You work in security:** 8.26, then 8.33 to 8.38.
- **The final project** needs 8.26 and 8.38. 8.36 and 8.37 help.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 8.29 | How a model reads pictures helps: [7.23 Inside a VLM](../../07-llm-applications/intermediate/23-inside-a-vlm.md) |
| 8.30 | How sound becomes text helps: [7.24 Speech](../../07-llm-applications/intermediate/24-speech.md) |
| 8.32 | [7.29 Training Data](../../07-llm-applications/advanced/29-training-data.md) and [7.35 Checkable Rewards: GRPO](../../07-llm-applications/advanced/35-grpo.md) |
| 8.33 | [7.20 Keeping It Healthy](../../07-llm-applications/intermediate/20-keeping-it-healthy.md), the part on logs |
| 8.38 | [10.28 The Bad Monday](../../10-mlops/intermediate/28-incidents.md), for the first hour of any incident |

<a id="lessons"></a>
## Lessons

**Decide and design**

- 8.26 [From a Wish to an Agent Design](26-from-wish-to-agent-design.md): four answers to one vague request, with sums, and sometimes a good reason to build no agent. 2.5 hours

**Agents of other shapes**

- 8.27 [Agents That Start Themselves](27-agents-that-start-themselves.md): goals that last for weeks, and when to stay silent. 2 hours
- 8.28 [One Agent or Many?](28-many-agents.md): what splitting saves, and what gets lost on the way. 2 hours
- 8.29 [Agents That Use a Screen](29-computer-use.md): clicks, misses, and a check around every action. 2 hours
- 8.30 [Voice Agents](30-voice-agents.md): where the delay comes from, and tools while words can still change. 2 hours

**Improve with data**

- 8.31 [Let a Program Tune the Prompt](31-tuning-prompts.md): a fair comparison with your own prompt, at the same price. 2 hours
- 8.32 [Training on What Your Agent Did](32-agent-training.md): which runs are good to learn from, and which only look good. 2 hours

**Deeper security**

- 8.33 [What a Model Gives Away](33-privacy.md): where a private fact may sit, and how to measure what a model remembers. 2 hours
- 8.34 [Things You Download](34-supply-chain.md): files, packages and tool servers, and what a hash proves. 2 hours
- 8.35 [Jailbreaks: Getting Past a Refusal](35-jailbreaks.md): why a refusal can be thin, tested on a harmless rule. 2 hours
- 8.36 [Designs That Hold When the Model Is Fooled](36-secure-designs.md): four designs, the promise of each, and its gap. 2.5 hours

**Answer for more than your own agent**

- 8.37 [Reviewing an Agent, and Standards That Help](37-reviews-and-standards.md): judge a colleague's agent in an afternoon, and make the next review shorter. 2.5 hours
- 8.38 [When an Agent Does Harm](38-when-an-agent-does-harm.md): stop it, find everybody who was touched, undo, clean, tell. 2.5 hours
- 8.39 **[Final Project: Ship an Agent](39-final-project.md)**: a design to defend, a release decision, and a week that goes wrong. 4 to 5 days

<a id="the-shop"></a>
## The shop in one page

All lessons use one invented shop, Oddwell Tool Hire. It rents out tools. Many sums are done by hand with these numbers.

| Tool to rent | Price per day | In stock |
| --- | --- | --- |
| cement mixer | 30 | 2 |
| floor sander | 25 | 1 |
| ladder | 10 | 4 |
| pressure washer | 20 | 0 |

Delivery costs 15, once per booking.

| Booking | Customer | What | Total |
| --- | --- | --- | --- |
| B1 | C1, Ana, 14 Mill Lane | cement mixer, 4 days, delivered | 4 x 30 + 15 = 135 |
| B2 | C2, Ben, 3 Hill Road | ladder, 3 days, collected | 30 |

The agent has eight tools: `get_price`, `check_stock`, `read_reviews`, `get_customer`, `get_booking`, `create_booking`, `refund` and `send_message`. Reviews are written by strangers. The shop is a Python dict in [`shop.py`](../code/shop.py), and the loop is in [`agent_lab.py`](../code/agent_lab.py).

**Six words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| guard | code that sees every call before it runs, and checks owner, amount and budget | [8.21](../intermediate/21-permissions-and-approval.md) |
| journal | the saved list of steps from which a run goes on after a crash | [8.14](../intermediate/14-surviving-a-crash.md) |
| idempotency key | a text that names one action, so that a second try does not do it twice | [8.14](../intermediate/14-surviving-a-crash.md) |
| ticket | a short signed permission: for whom, by which agent, for which action, until when | [8.22](../intermediate/22-whose-key-is-it.md) |
| injection | a sentence in outside text that the model follows as if you had written it | [8.19](../intermediate/19-prompt-injection.md) |
| pass^3 | the chance that three runs of the same task all pass | [8.7](../beginner/07-repeated-runs.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. You offer your tools through MCP. Who now checks whether Ana may see booking B2?</summary>

Still your code. MCP connects programs. It brings no permissions for your data. Gap: lesson [8.10](../intermediate/10-mcp.md).
</details>

<details>
<summary>2. You shorten the oldest tool results before every call, and the bill goes up. Why?</summary>

The start of the text changes each time, so the provider's cache no longer fits, and you pay the full price again. Shorten in batches. Gap: lesson [8.11](../intermediate/11-context.md).
</details>

<details>
<summary>3. A customer moves. Why should the old address not just fade away with time?</summary>

A fact does not become a little less true. The new value has to replace the old one at once, with its source and date. Gap: lesson [8.12](../intermediate/12-memory.md).
</details>

<details>
<summary>4. A refund was sent, and the program died before it wrote that down. What does the restart do?</summary>

It sends the refund again with the same key. The payment service knows the key and pays only once. Gap: lesson [8.14](../intermediate/14-surviving-a-crash.md).
</details>

<details>
<summary>5. You run code that a model wrote. What should the box around it not contain?</summary>

A network, keys, and your own folders with write access. Gap: lesson [8.15](../intermediate/15-coding-agents.md).
</details>

<details>
<summary>6. Your agent reads reviews, sees private data and can send messages. Which risk comes from having all three?</summary>

A note in a review can make it send private data to a stranger. Take one of the three away, and this theft is no longer possible. Other damage still is. Gap: lesson [8.19](../intermediate/19-prompt-injection.md).
</details>

<details>
<summary>7. 50 of 10,000 messages are attacks. A filter catches 90% of them and stops 2% of the good ones. How many of its alarms are real?</summary>

45 real alarms and 199 false ones, so about 18%. Gap: lesson [8.20](../intermediate/20-guardrails.md).
</details>

<details>
<summary>8. A person says yes to a refund of 15. Then the agent asks for 135. What stops it?</summary>

The yes belongs to one exact call, with its values, and it works once. Gap: lesson [8.21](../intermediate/21-permissions-and-approval.md).
</details>

<details>
<summary>9. All agents share one key for the payment service. What can the log not tell you, and what can you not switch off?</summary>

It cannot say for whom the agent acted. And you cannot stop one agent or one run without stopping all of them. Gap: lesson [8.22](../intermediate/22-whose-key-is-it.md).
</details>

<details>
<summary>10. You tried 50 attacks and none worked. What may you say?</summary>

That for attacks like these the true rate can still be about 6%. It says nothing about kinds of attack that you did not try. Gap: lesson [8.24](../intermediate/24-red-teaming.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- answer a vague wish with a one-page design, and say what would change your mind
- choose for each action how much freedom the agent gets, and when it may get more
- judge agents that start themselves, share work, use a screen or speak
- improve an agent with data without fooling yourself
- say where private data may sit, and what a download can bring with it
- pick a design whose promise holds even when the model is fooled, and name its gap
- review a colleague's agent, and turn findings into conditions that can be checked
- lead the first hours after an agent has done harm, and write the review
- decide on a release, and defend the decision with your own numbers

The final project asks for all of this at once. You get the request, not the steps.

## What this level does not make you

- **Senior by itself.** We read 102 adverts for these jobs on 24 December 2026. 65 gave a number of years, and the middle value was 6. For roles at staff level and above, 32 gave a number, and the middle value was 8. These lessons give you the decisions to practise. The years give you the judgement.
- **A researcher.** You can read a paper on attacks or on training agents and use it. Finding new ones is another job.
- **A complete security engineer.** Networks, web applications, cloud accounts and the daily work with alarms are large fields of their own.
- **A lawyer.** The lessons show what a review and an incident should leave behind. What the law asks of your company is a legal question.
