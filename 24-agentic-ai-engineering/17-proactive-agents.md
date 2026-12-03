# 17: Proactive Agents

Stanford slides: [Lecture 19, Proactive Agents](https://web.stanford.edu/class/cs329z/slides/lecture19.pdf)

## Why this matters

Most agents wait for you to ask. A new wave of always-on agents (OpenClaw, Perplexity's Computer, Gemini Spark and others in 2026) watch your context and offer help before you ask. Done well, that saves time. Done badly, it is an annoying, privacy-hungry interruption machine. The hard part is **when** to help.

## Reactive vs. proactive

| Reactive | Proactive |
|---|---|
| Waits for an instruction | Anticipates a need |
| Thin model of the user | Rich, changing model of the user |
| You start every task | It can start tasks |

What made this possible now: better intent understanding, long tasks that actually finish, cheap background inference, tool access to mail and calendars through MCP, and memory across sessions.

## Old ideas, new tools

- The **Good Regulator theorem** (1970): a good controller must contain a model of what it controls. A helpful agent needs a model of the user.
- **GOMS** (1980s) modeled how experts reach goals.
- **Interface agents** (1990s) learned from your actions and used confidence to decide whether to suggest or act.
- **Horvitz's mixed-initiative principles (1999)** still hold: weigh costs and benefits under uncertainty, respect attention and timing, ask when unsure about the key point, make bad guesses cheap, behave politely, and learn by watching.

## The four-stage loop

1. **Perceive:** observe messages, screen, apps, calendar.
2. **Model:** infer preferences, knowledge, goals and habits.
3. **Predict:** guess what the user will need next.
4. **Act:** decide whether, when and how to help.

The parts: environment, memory (the user model), planning, the LLM, tools, **triggers** (events and schedules), an **interrupt gate**, and **feedback** that updates memory.

## Always-on designs

- **OpenClaw:** wakes on messages and scheduled "heartbeats", keeps memory in Markdown files, acts through skills and MCP servers, often runs on a home machine behind a chat-app gateway.
- **Event-inbox design:** an inbox of events and timers, memory files, permission-limited tools and an outbox for anything that leaves the system.
- **General User Model (GUM):** learns from what is on screen, stores statements about the user with confidence scores, and acts by suggesting.

## When to interrupt: expected utility

GUMBO, built on GUM, decides whether to show a suggestion by comparing expected value:

```python
def should_suggest(p_useful, benefit, cost_false_alarm, cost_missed):
    value_if_shown  = p_useful * benefit - (1 - p_useful) * cost_false_alarm
    value_if_silent = -p_useful * cost_missed
    return value_if_shown > value_if_silent
```

If a wrong interruption is costly (you are presenting), stay quiet unless very sure. If missing help is costly (a deadline), speak up sooner.

**Next action prediction** helps here: predict the user's next event from recent history. A study labeled 1,800 hours of screen use. Retrieving relevant parts of long history before predicting helped a lot. Some people and habits are much more predictable than others.

## Evaluating proactivity

Four things to measure:

- **Timing:** speak or stay quiet? A yes/no decision: use accuracy, precision and recall.
- **Boundaries:** what it must never suggest.
- **Relevance:** is the content right? Intent accuracy, similarity to what the user actually did.
- **Outcomes:** did the task get done, did the user accept the help?

A learned model of "would the user accept this?" can score suggestions automatically once you have enough accept and reject labels.

## Case study: a two-agent design

One study split the job in two: an **always-on observer** that only learns *when* to trigger, and an **execution agent** that runs on demand. It learned from thumbs up and down, dismissals, edits, and signals like repeated actions or getting stuck. Over one week with 10 users, the share of well-timed suggestions rose about 2.6 times. A mid-sized model running locally was fast enough for real time, which also helps privacy.

## Privacy

Always-on observation is the biggest risk: bystanders on screen, sensitive inferences (health, money), sharing at the wrong moment, and prompt injection from anything on screen.

Mitigations: check if a flow of information fits its context (**contextual integrity**), capture as little as possible and keep it on device, redact other people, ask before using sensitive topics, confirm before sharing, isolate untrusted content.

## Key takeaways

- Proactive agents run perceive, model, predict, act.
- **Timing is the hardest part.** Decide with expected costs and benefits.
- Measure timing, boundaries, relevance and outcomes separately.
- More context means better help and more exposure. Design for privacy from the start.

## Try it

Design (on paper) a proactive assistant for one part of your work, for example "remind me to follow up on pull requests". Fill in: what it perceives, its trigger, the four numbers in `should_suggest` with your honest guesses, and two things it must never do. Then list three signals it could learn from to improve its timing.
