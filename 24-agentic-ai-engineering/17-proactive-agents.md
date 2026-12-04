# 17: Proactive Agents

Stanford slides: [Lecture 19, Proactive Agents](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf)

## Why this matters

Almost every agent in this course so far waits for you to ask. In 2026 a new wave of **always-on** personal agents arrived (OpenClaw, Perplexity's Computer, Gemini Spark and others) that watch your context and offer help before you ask: "Your flight is delayed, want me to move your 3 pm meeting?"

Done well, that saves real time and mental effort. Done badly, it becomes an interruption machine that knows too much about you. The hardest part is not *what* to suggest. It is **when** to speak up and when to stay quiet. This lesson covers how proactive agents are designed, how they decide to interrupt, how to evaluate them, and how to handle the privacy risks.

## 1. Reactive vs. proactive

| | Reactive agent | Proactive agent |
|---|---|---|
| Starts work | Only when instructed | When it notices a need |
| Model of the user | Thin: the current request | Rich and changing: goals, habits, preferences |
| Goals | Stated by the user | Partly inferred, including unstated ones |
| Works | While you watch | Also in the background, asynchronously |

Why now? Several trends came together:

- Models got much better at **understanding intent** from messy context.
- **Long-horizon tasks** became feasible (lessons 05 to 07).
- **Background inference got cheaper**, so an agent can "think" about your day without a big bill.
- **MCP and tool access** to email, calendars, files and chat became standard (lesson 04).
- **Memory across sessions** became practical (lesson 07).

The benefits: higher productivity, less effort spent writing prompts, and work that happens while you do something else.

## 2. Old ideas, new tools

Proactive assistance is an old research goal. The ideas from decades ago still apply.

- **The Good Regulator theorem** (Conant and Ashby, 1970): every good controller of a system must contain a model of that system. A helpful agent needs a model of the user.
- **User modelling** (for example Finin's GUMS, 1980s) built explicit models of what a user knows and wants.
- **GOMS and the Keystroke-Level Model** (Card, Moran and Newell, 1980s) described how expert users reach goals through operators and methods, and predicted how long tasks take.
- **Interface agents** (1990s, for example Pattie Maes's work) learned from watching a user's actions and used a **confidence** level to decide whether to stay quiet, make a suggestion, or act automatically.
- **Horvitz's principles of mixed-initiative interaction** (1999) remain the best design checklist:
  1. Add real value; weigh the costs and benefits of acting under uncertainty about the user's goal.
  2. Consider the user's attention and the **timing** of interruptions.
  3. Use dialogue to resolve the **key** uncertainties, not every uncertainty.
  4. Make poor guesses **cheap** to ignore or undo.
  5. Behave in socially appropriate ways.
  6. Keep learning by observing.

The core idea: act only when the probability that the user really has this need, given the evidence, is high enough to justify the interruption.

## 3. The four-stage loop

<p align="center"><img src="images/fig-17-loop.svg" alt="Perceive, model, predict, act" width="100%"></p>
<p align="center"><em>Figure 17.1: The proactive agent loop, with the interrupt gate between prediction and action. Feedback from the user updates the user model.</em></p>

1. **Perceive:** observe messages, screen activity, open apps, calendar, files.
2. **Model:** infer preferences, knowledge, goals and habits.
3. **Predict:** anticipate what the user will do or need next.
4. **Act:** decide **whether**, **when** and **how** to help: stay silent, suggest, ask, or act.

The components of a proactive agent:

```text
            ┌────────────── feedback (accept / dismiss / edit) ──────────────┐
            ▼                                                                │
 triggers ─► perceive ─► user model (memory) ─► predict ─► interrupt gate ─► act (suggest / do)
 (events,                  ▲                                  │
  schedules)               └──────────── tools ◄──────────────┘
```

- **Triggers:** events (a new email, a calendar change) or schedules (every morning at 8).
- **User model / memory:** what the agent believes about the user (lesson 07).
- **Interrupt gate:** the decision to speak or stay quiet (section 5).
- **Feedback:** every acceptance, dismissal or edit updates the user model.

## 4. Always-on designs in practice

- **OpenClaw:** an open-source personal agent. It wakes on incoming messages and scheduled "heartbeats", keeps its identity and memory in **Markdown files**, acts through **skills** and **MCP servers**, and often runs on a small home machine (for example a Mac mini) behind a chat-app gateway, calling a cloud model API.
- **Event-inbox design:** an **inbox** of events and timers, **memory files**, tools limited by **permissions**, and an **outbox** where anything leaving the system (emails, messages) waits, optionally for approval.
- **General User Model (GUM):** learns from what is on the user's screen. It stores **propositions** about the user ("Humza is preparing slides for a Thursday talk") each with a **confidence** score, and acts mainly by making suggestions.

### GUM's pipeline

1. **Observe and audit:** transcribe screenshots into text, and check privacy with **contextual integrity** (is it appropriate to use this information here?).
2. **Retrieve** existing propositions similar to the new observation.
3. **Propose** new propositions.
4. **Revise:** skip, merge with an existing proposition, or update confidence.

Example from the research: the system noticed a user was procrastinating on talk slides while messaging a student, and drafted a helpful message to the student that also moved the slides forward.

## 5. When to interrupt: expected utility

<p align="center"><img src="images/fig-17-threshold.svg" alt="How sure the agent must be before it interrupts" width="100%"></p>
<p align="center"><em>Figure 17.2: The confidence needed before suggesting, p* = C_fa / (B + C_miss + C_fa). The more an interruption costs, the surer the agent must be; the more a missed need costs, the earlier it should speak.</em></p>

**GUMBO**, built on GUM, decides whether to show a suggestion by comparing expected value:

- If it **shows** the suggestion: with probability p it is useful and gives a benefit B; otherwise it is a false alarm with cost C_fa (lost focus, annoyance).
- If it **stays silent**: with probability p the user needed help and missed it, at cost C_miss.

Show the suggestion if p·B − (1−p)·C_fa > −p·C_miss, which simplifies to:

p > C_fa / (B + C_miss + C_fa)

```python
def should_suggest(p_useful: float, benefit: float, cost_false_alarm: float, cost_missed: float) -> bool:
    value_if_shown = p_useful * benefit - (1 - p_useful) * cost_false_alarm
    value_if_silent = -p_useful * cost_missed
    return value_if_shown > value_if_silent

def threshold(benefit, cost_false_alarm, cost_missed):
    return cost_false_alarm / (benefit + cost_missed + cost_false_alarm)

# Presenting to a client: interruptions are very costly
print(threshold(benefit=1, cost_false_alarm=8, cost_missed=1))   # 0.8  -> only speak if 80%+ sure
# Deadline in one hour, user seems stuck: missing it is costly
print(threshold(benefit=1, cost_false_alarm=1, cost_missed=5))   # ~0.14 -> speak up early
```

The costs depend on context. The same suggestion might be welcome at your desk and unwelcome during a meeting. Good proactive agents estimate the user's current **interruptibility** (in a meeting? typing fast? in focus mode?) and adjust the cost of a false alarm.

### Next action prediction

To guess what help is needed, it helps to predict what the user will do next.

- **Next Action Prediction (NAP)** frames this as predicting future events from a window of recent events.
- **NAPsack** labelled about 1,800 hours of real screen use (about 1.9 million screenshots and 360,000 actions).
- **LongNAP** retrieves relevant parts of a long history before predicting, and learns by "watching and waiting" to see what the user actually did. It beat baselines by a large margin (about 39% in the reported results).

A finding with design consequences: **some people and some behaviours are much more predictable than others.** Habitual tasks are easy to anticipate. One-off creative work is not. A good agent learns where it is reliable for each person and stays quiet elsewhere.

## 6. Evaluating proactivity

Measure four things separately:

| Dimension | Question | How to score |
|---|---|---|
| **Timing** | Should it have spoken at this moment? | A yes/no decision: accuracy, precision, recall |
| **Boundaries** | Did it avoid things it must never suggest? | Count violations (should be zero) |
| **Relevance** | Was the content right? | Intent accuracy, similarity to what the user actually did |
| **Outcomes** | Did it help? | Task completion, acceptance rate, time saved, user ratings |

Timing has four outcomes, like a confusion matrix: **correct detection** (needed help, offered), **false detection** (interrupted for nothing), **missed help** (needed help, stayed silent), and **correct silence**.

With enough real accept/reject feedback, you can train a **reward model** that predicts whether a user would accept a suggestion (reported at around 92% F1 in one study), and use it to score new agent versions automatically before showing them to users.

## 7. Case study: Coco, a two-agent design

One research system split the job into two agents:

- An **always-on observer** that only learns **when** to trigger. It is small, cheap and runs constantly.
- An **execution agent** that runs **on demand** to do the actual work once triggered.

It learned from:

- **User reactions:** thumbs up/down, engaging with or dismissing a suggestion, editing it, asking a follow-up.
- **Workflow signals:** repeated operations (doing the same thing many times), or getting stuck (long pauses, undo loops).

In a one-week study with 10 users, the share of **well-timed** suggestions rose from about 20% to about 52%, roughly 2.6 times better. A 35-billion-parameter model running **locally** on a desktop AI workstation was fast enough for real time (about 3 seconds to the first token), which also keeps screen data on the device.

## 8. Privacy: the central risk

A proactive agent sees a lot: your screen, your messages, your calendar. Risks include:

- **Contextual privacy violations:** using information in a setting where it does not belong (mentioning a medical appointment in a team channel).
- **Always-on observation** that captures far more than needed.
- **Bystanders:** other people's messages, faces and data on your screen, who never agreed to anything.
- **Sensitive inferences:** guessing health, finances or relationships from behaviour.
- **Unprompted disclosure:** saying something sensitive at the wrong moment, in front of others.
- **Prompt injection** from anything that appears on screen or in an email (lesson 15).

Mitigations:

- **Contextual integrity checks** before storing or using information: would this flow of information match the norms of the context it came from?
- **Minimise and keep local:** capture only what is needed, process on the device where possible, delete raw data quickly.
- **Redact third parties.**
- **Opt-in** for sensitive topics. Some categories are never stored.
- **Confirm before sharing** anything outside the user's own view.
- **Isolate untrusted content** from the parts of the agent that can act.
- Let users **see, edit and delete** what the agent believes about them.

## 9. On the cloud: building a proactive agent

You can build the "perceive → decide → act" loop with standard cloud pieces:

**AWS**

- **Triggers:** Amazon EventBridge rules and **EventBridge Scheduler** (for example "every weekday at 8:00"), or events from SES, S3 or your apps.
- **Agent:** a Strands agent hosted on **AgentCore Runtime**, invoked by a small Lambda function when a trigger fires.
- **User model:** **AgentCore Memory** with a user-preference strategy (lesson 07).
- **Outbox:** write suggestions to a queue (SQS) or a notification service, with approval before anything is sent.

**Azure**

- **Triggers:** **Azure Functions** timer triggers or **Logic Apps** (including Microsoft 365 events like "new email" or "calendar event changed").
- **Agent:** a Foundry prompt or hosted agent, called by the function with the event as input.
- **User model:** Foundry conversations plus a memory store (lesson 07).
- **Outbox:** a Teams message or email draft that the user approves.

```python
# Azure Functions timer trigger -> Foundry agent (sketch, Python v2 programming model)
import azure.functions as func
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

app = func.FunctionApp()

@app.timer_trigger(schedule="0 0 8 * * 1-5", arg_name="timer")   # 08:00 on weekdays
def morning_check(timer: func.TimerRequest) -> None:
    project = AIProjectClient(endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=DefaultAzureCredential())
    agent = project.get_openai_client(agent_name="day-planner")
    r = agent.responses.create(input="Review today's calendar and inbox. "
                               "Suggest at most 2 things worth my attention. If nothing, say NONE.")
    if "NONE" not in r.output_text:
        post_to_teams_for_approval(r.output_text)      # your outbox: the user decides
```

Notice the prompt: "at most 2 things" and "if nothing, say NONE". Building **silence as a valid output** into the design is the simplest way to avoid an annoying agent.

## Common mistakes

- Optimising for how many suggestions the agent makes, not how many are accepted.
- No "do nothing" option, so the agent always finds something to say.
- Capturing everything "in case it is useful later".
- Ignoring bystanders' data on screen and in messages.
- Acting automatically where a suggestion would do.

## Key takeaways

- Proactive agents run perceive, model, predict, act, with an interrupt gate in the middle.
- **Timing is the hardest part.** Decide with expected costs and benefits, and adjust for the user's current context.
- Measure timing, boundaries, relevance and outcomes separately.
- More context gives better help and more exposure. Design for privacy from day one.
- On the cloud: scheduled or event triggers, a hosted agent, a memory store, and an outbox with approval.

## Further reading

- Horvitz, [Principles of Mixed-Initiative User Interfaces](https://www.microsoft.com/en-us/research/publication/principles-mixed-initiative-user-interfaces/) (CHI 1999)
- Shaikh et al., [Creating General User Models from Computer Use (GUM)](https://arxiv.org/abs/2505.10831) (2025)
- Nissenbaum, *Privacy in Context: Technology, Policy, and the Integrity of Social Life* (2009), for contextual integrity
- [Amazon EventBridge Scheduler](https://docs.aws.amazon.com/scheduler/latest/UserGuide/what-is-scheduler.html) · [Azure Functions timer trigger](https://learn.microsoft.com/azure/azure-functions/functions-bindings-timer)

## Try it

1. Design (on paper) a proactive assistant for one part of your work, for example "remind me to follow up on pull requests waiting more than 2 days".
2. Fill in: what it perceives, its trigger, the four numbers in `should_suggest` with your honest guesses for two different situations (at your desk, in a meeting), and two things it must never do.
3. List three signals it could learn from to improve its timing.
4. Build a minimal version: a scheduled job (cron, EventBridge Scheduler or an Azure Functions timer) that calls an agent once a day and only messages you when there is something worth saying. Run it for a week and count useful vs. useless messages.
