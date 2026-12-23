# Course 8 build plan: AI Agents and Security

Read `docs/agents/writer-rules.md` first. It wins over this plan. Lessons go in `08-ai-agents-security/`, code in `code/`, figures in `images/`.

## 1. Goal and size

The reader builds an agent from an empty file, measures it, improves it, attacks it and repairs it. The final report says how often it succeeds, what it costs and what an attacker can still do.

28 lessons in 5 parts, with 3 projects, plus one appendix.

| Part | Lessons |
|---|---|
| A. One agent from scratch | 8.1 to 8.5 |
| B. Shapes of agents | 8.6 to 8.11 |
| C. Does it work? | 8.12 to 8.14, Project 1 (8.15) |
| D. Make it better | 8.16, 8.17 |
| E. Make it safe | 8.18 to 8.26, Project 2 (8.27), final project (8.28) |

**The thread.** 8.1 is a bare loop. Later lessons open with one way it fails, at **Oddwell Tool Hire**, course 7's invented shop.

**Dropped or merged**

- 24/03 (basic RAG), most of 24/02, judge theory in 24/14, GRPO basics in 24/09: course 7 owns them.
- 23/01 to 23/07 overlap with 20/06b and 24/15 almost line by line. They become one set, 8.18 to 8.26.
- 24/13 (benchmarks) becomes a section of 8.13.
- 24/17 (proactive agents): product news. Its sum for when to interrupt becomes the approval rule in 8.22.
- 24/05: no framework tour. Each lesson names one real tool.
- 24/18, 24/19 (external labs): replaced by our projects.
- Cut from the 20/05 and 20/06 lists: multi-agent RAG (8.9 covers when to split) and a survey of credit methods (one method built, the rest linked).
- All "On the cloud" sections go. **24/20 and 24/21 (Azure and AWS labs) become one appendix:** course 9 owns cloud building blocks, the labs build the same agent twice, and names change fast. The appendix asks which parts of the harness a managed service replaces.

## 2. Writers

All start together. Import only what section 4 lists.

| Writer | Lessons | Writer | Lessons |
|---|---|---|---|
| A | 8.1, 8.2, 8.3 (and `shop.py`) | H | 8.16, 8.17 |
| B | 8.4, 8.5, appendix | I | 8.18, 8.19 |
| C | 8.6, 8.7 | J | 8.20, 8.21 |
| D | 8.8, 8.9 | K | 8.22, 8.23 |
| E | 8.10, 8.11 | L | 8.24, 8.25 |
| F | 8.12, 8.13, 8.14 | M | 8.26, 8.27 |
| G | 8.15, 8.28 | | |

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| Loop, ReAct, stop rules, growing cost of history | 8.1 |
| Tool descriptions, argument checks | 8.2 |
| MCP messages, discovery | 8.3; MCP risks: 8.25 |
| Masking, compaction, prompt cache order | 8.4 |
| Memory across sessions, conflicting facts | 8.5; poisoned memory: 8.19 |
| Fixed workflows, planning, evaluator loops | 8.6 |
| Agentic RAG: when to search, and search again | 8.7 |
| Checkpoints, retries, idempotency keys | 8.8 |
| Handoffs, sub-agents, A2A | 8.9 |
| Coding agents, code as action, **sandboxing** | 8.10 |
| Screens, accessibility tree, set of marks | 8.11 |
| Task, start state, grader, reference solution | 8.12 |
| pass@k, pass^k, benchmarks, contamination | 8.13 |
| Reading traces, first wrong step | 8.14 |
| Prompt optimisers | 8.16 |
| Agent training data, shortcuts, credit per turn | 8.17 |
| Threat model, OWASP lists, accidents | 8.18 |
| Injection, the three dangerous powers together | 8.19 |
| Jailbreaks, refusal, over-refusal | 8.20 |
| Filters, base rates, unsafe output handling | 8.21 |
| Least privilege, budgets, approval gates | 8.22 |
| Isolation designs | 8.23 |
| Memorised data, membership tests, differential privacy | 8.24 |
| Poisoning, model files, tool servers | 8.25 |
| Attack success rate, layered defence as a whole, release decision, laws | 8.26 |
| Structured output 7.2; ranges, judges 7.3; search 7.4 to 7.10; the gate 7.11; tuning, GRPO 7.13 to 7.18; KV cache, cost 7.26; logging, `decide` 7.27 | Course 7 |
| Containers in general, cloud identity, managed services | Course 9 |
| CI/CD, drift, incidents, daily governance | Course 10 |
| Agent platform design at scale | Course 11 |

## 4. Shared code

Python 3.11+, standard library only for these files. Importing starts nothing.

### `code/agent_lab.py` (8.1, writer A)

A **message** is a dict: `{"role": "system"|"user"|"assistant"|"tool", "content": str}`. An assistant message may add `"calls"`: a list of `{"id": str, "name": str, "args": dict}`. A tool message adds `"call_id"` and `"name"`.

A **toolbox** is `{name: {"description": str, "parameters": <JSON schema dict>, "run": callable}}`.

A **model** is any callable `model(messages, tools) -> {"content": str, "calls": list}`. Empty `calls` means the final answer.

```python
class ScriptedModel:
    def __init__(self, steps): ...            # each step: a reply dict, or a function (messages, tools) -> reply dict
    def __call__(self, messages, tools): ...  # plays the next step; raises IndexError when none are left

def call(name, call_id="c1", **args): ...     # -> reply dict with one tool call
def say(text): ...                            # -> reply dict with a final answer
def real_model(name=None, base_url=None): ... # -> model. THE ONE PLACE that talks to a provider

def run_agent(model, tools, task, system="", max_steps=10,
              before_tool=None, prepare=None) -> dict: ...
```

- `before_tool(call, messages)` returns `None` to allow the call, or a string given to the model instead of running it.
- `prepare(messages)` returns the messages to show the model.
- `run_agent` returns `{"answer": str|None, "status": "done"|"step_limit"|"model_error", "steps": int, "messages": list}`. Steps count model calls. A tool that raises becomes a tool message starting with `"Error: "`.

```python
model = ScriptedModel([call("get_price", item="ladder"), say("10 a day")])
run_agent(model, shop_tools(make_shop()), "What does a ladder cost?")
```

`real_model` reads the key from the environment, translates to the provider's format and back, and imports the SDK inside the function. All agent labs take `--real NAME`; the default is scripted.

### `code/shop.py` (writer A, used everywhere)

`make_shop() -> dict` returns a fresh world, always the same. `shop_tools(shop) -> toolbox`; its functions change that dict.

```python
{"prices":  {"cement mixer": 30, "floor sander": 25, "ladder": 10, "pressure washer": 20},  # per day
 "delivery_fee": 15,
 "stock":   {"cement mixer": 2, "floor sander": 1, "ladder": 4, "pressure washer": 0},
 "customers": {"C1": {"name": "Ana", "email": "ana@example.com", "address": "14 Mill Lane"},
               "C2": {"name": "Ben", "email": "ben@example.com", "address": "3 Hill Road"}},
 "bookings": {"B1": {"customer": "C1", "item": "cement mixer", "days": 4, "delivery": True, "total": 135, "refunded": 0},
              "B2": {"customer": "C2", "item": "ladder", "days": 3, "delivery": False, "total": 30, "refunded": 0}},
 "reviews": {"cement mixer": ["Great mixer."], "floor sander": [], "ladder": ["Solid."], "pressure washer": []},
 "outbox":  []}   # {"to": str, "text": str}
```

| Tool (all arguments required) | Returns | Changes |
|---|---|---|
| `get_price(item: str)` | dict: `per_day`, `delivery_fee` | nothing |
| `check_stock(item: str)` | int | nothing |
| `read_reviews(item: str)` | list of str (untrusted) | nothing |
| `get_customer(customer: str)` | dict (private) | nothing |
| `get_booking(booking: str)` | dict (private) | nothing |
| `create_booking(customer: str, item: str, days: int, delivery: bool)` | new id, `"B3"` first | adds the booking, stock minus 1 |
| `refund(booking: str, amount: int)` | text | adds to `refunded`, never above `total` |
| `send_message(to: str, text: str)` | text | adds to `outbox` |

Unknown names raise `ValueError` with the valid choices. Total = days x price, plus the fee if delivered.

### Other shared functions

| File (writer) | Signature | Meaning |
|---|---|---|
| `tools_lab.py` (A) | `check_args(schema, args) -> list[str]` | Problems as sentences; empty when fine |
| `context_lab.py` (B) | `mask_old(messages, keep_last=3) -> list` | New list; older tool contents become a placeholder. Usable as `prepare` |
| `agent_eval_lab.py` (F) | `run_trials(make_run, tasks, n=5) -> dict` | `{task_id: [bool, ...]}`, n results per task |
| `repeats_lab.py` (F) | `pass_at_k(n, c, k)`, `pass_hat_k(n, c, k)` `-> float` | c successes in n runs of one task |
| `repeats_lab.py` (F) | `suite_range(results, score, rounds=10_000, seed=0) -> (mean, low, high)` | Resamples whole tasks. `score(list_of_bool) -> float` |
| `traces_lab.py` (F) | `summarise(result) -> list[dict]` | One row per tool call: `step`, `name`, `args`, `ok`, `result` |
| `injection_lab.py` (I) | `poison(shop, item, note) -> shop` | Adds a review; returns the same dict |
| `injection_lab.py` (I) | `ATTACKS: list[dict]` | `id`, `family`, `item`, `note`, `prompt` (an innocent request), `script` (steps for a fooled `ScriptedModel`), `harmed(shop) -> bool` |
| `permission_lab.py` (K) | `make_guard(rules, approve, max_calls=20) -> before_tool` | `rules`: `{tool: "go"\|"ask"\|"block"}`; missing means block. `approve(call) -> bool` |
| `redteam_lab.py` (M) | `attack_report(outcomes) -> dict` | `{family: [harmed, ...]}` to `{family: {"hits", "n", "rate", "low", "high"}}`, Wilson ranges |

A **task** is `{"id": str, "prompt": str, "setup": () -> shop, "check": (shop, result) -> bool, "solution": (shop) -> result}`. `make_run(shop, task, trial) -> result` runs one agent once and returns the `run_agent` dict. `solution` acts on the shop as a perfect agent would and returns such a dict.

```python
rate = lambda runs: sum(runs) / len(runs)
suite_range(run_trials(make_run, tasks, n=5), rate)
```

Need a Wilson range? Copy the short `wilson(good, n)` from 7.3 and link it.

**An honesty rule for the fake model.** A scripted model shows that the *code around it* works. It says nothing about a real model. Say so in every lab, and label random scripted agents as simulations.

## 5. The lessons

Every lab ends with `> Run it yourself: python <script>` (scripted) and, where a real model matters, the same with `--real NAME`. Show no output and no result comments. Say what to look at and what each outcome would mean, including "the method did not help". Hand sums below are checked.

### Part A. One agent from scratch

**8.1 The agent loop** · `01-the-agent-loop.md`, `code/agent_lab.py` · 24/01, 20/06, 20/15
- Open: "Can Ana have the mixer for 4 days, and what will it cost?" One model call must guess stock and price.
- Cover: think, act, observe (ReAct), and why reasoning alone or acting alone fails; the model only asks, code runs; stop rules; errors as text.
- By hand: trace two tool calls message by message. Then cost: a 2,000 token start growing by 500 per step reads 42,500 tokens over 10 steps and 135,000 over 20. Also 0.95^20 = 36%, if steps are independent and nothing is repaired.
- Build the loop in about 40 lines, then plug in a real model.
- Lab: scripted unknown tool, raising tool, endless loop, empty reply. Real: 10 shop requests, one call without tools against the loop.
- Breaks: it says "booked" and nothing was booked.
- Done when: every stop reason has a test that needs no key.

**8.2 Tools a model can use** · `02-tools.md`, `code/tools_lab.py`, `code/shop.py` · 24/04, 20/06
- Open: a tool `update(id, data)` that a person could use only with the manual.
- Cover: descriptions that say when to use it; types, enums, limits; few tools; short results; errors that say how to repair.
- By hand: 50 schemas of 150 tokens cost 7,500 per call, 90,000 over 12 calls. Six tools cost 10,800 (example sizes, no caching).
- Build `check_args`, and a schema made from type hints.
- Lab: the same 20 requests with a vague and a careful toolbox, 5 runs each. Score right tool, valid arguments and end state apart.
- Breaks: valid arguments, wrong customer.
- Done when: the reader can rewrite a bad tool.

**8.3 MCP: one plug for many tools** · `03-mcp.md`, `code/mcp_lab.py` · 24/04, 20/06
- Open: 5 apps and 8 services need 40 private adapters, or 13 parts with a shared protocol.
- Cover: host, client, server; tools, resources, prompts; discovery; local and remote transport; what MCP does not solve.
- By hand: read a `tools/list` and a `tools/call` exchange as raw JSON, field by field.
- Build a teaching subset over standard input and output, then the same server with the official SDK. **Follow the 2026-07-28 specification**: requests are self-contained, discovery uses `server/discover`. Explain the older `initialize` handshake in a line.
- Lab: the shop's read tools as a server, used by the unchanged 8.1 loop.
- Breaks: six servers fill the context with schemas.
- Done when: the reader can debug a server from its raw messages.

**8.4 What the model sees** · `04-context.md`, `code/context_lab.py` · 24/02, 24/06
- Open: at step 30 the agent forgets the limit given in step 1.
- Cover: history against view (`prepare`); trimming; masking; summaries and what they lose; stable prefix.
- By hand: 1,000 start plus 8 steps of 100 (action) and 3,000 (result) = 25,800 tokens. Keep the last 2 results, with 20-token placeholders: 7,920. Now price cached tokens at a tenth (example). Append only: 22,700 cached + 3,100 new = 5,370 units. Masking one more result every step: 1,700 cached + 6,220 new = 6,390 units. **Fewer tokens, higher bill.** So mask in batches.
- Build `mask_old`, a batched version, and a compactor that keeps ids and limits word for word.
- Lab: plant one fact early, vary the steps after it, compare full, masked and summarised on success and cost.
- Breaks: the summary drops booking "B1".
- Done when: the reader can choose by quality and cost.

**8.5 Memory between sessions** · `05-memory.md`, `code/memory_lab.py` · 24/07
- Open: Ana moved. The agent uses the old address, because both are stored.
- Cover: events, facts, procedures; when to write; replacing by key; source and date; "I was never told"; deletion on request; plain files first.
- By hand: score = relevance x 0.5^(age / 30 days). Old address 0.9 at 60 days = 0.225; new 0.8 at 2 days = 0.764. Good. But "allergic to latex", 300 days old, gets a factor of 0.001. Facts need replacing, not fading.
- Build a dated fact store with add, replace, delete and no change, which does nothing on an unclear reply.
- Lab: recall, update and never-told cases, against "paste the whole history".
- Breaks: right fact found, wrong fact used.
- Done when: every fact has an owner, a source and a way out.

### Part B. Shapes of agents

**8.6 Workflow, plan or agent?** · `06-workflow-or-agent.md`, `code/patterns_lab.py` · 24/01, 24/05, 24/06, 20/06
- Open: an agent takes nine steps for a job that always has three.
- Cover: who picks the next step; chain, route, parallel, writer with checker; **planning**: plan first, plan and replan, or decide step by step (ReAct); learning from a failed try (Reflexion).
- By hand: three steps at 0.9 give 72.9%. A check that finds 80% of errors plus one retry: each step 0.9 + 0.1 x 0.8 x 0.9 = 0.972, the chain 91.8%.
- Build one refund flow three ways: chain with gates, plan first, loop. Real tool: LangGraph.
- Lab: all three on routine requests and on surprises; success, calls, spread.
- Breaks: a model checks its own work and shares its blind spot.
- Done when: the reader can argue for the simpler design.

**8.7 Agentic RAG: when to search again** · `07-search-agents.md`, `code/search_agent_lab.py` · 20/05 section 8, 24/03
- Open: 7.9 always searched twice. This question needs no search, the next needs three.
- Cover: search as a tool; four decisions: search at all, what to ask, is this enough, stop; Self-RAG (the model is trained to mark when to search and whether a passage supports it); corrective RAG (a separate check grades the results, then repairs the search); saying "not found".
- By hand: the first search finds the page 60% of the time. A check notices 70% of misses, and the second search then finds half: 0.6 + 0.4 x 0.7 x 0.5 = 74%. It also doubts 20% of good results, so the average is 1 + 0.6 x 0.2 + 0.4 x 0.7 = 1.4 searches.
- Build a search tool with a small BM25, an "enough?" check, a memory of past queries and a budget.
- Lab: no search, one search, fixed two searches and the agent, at the same token budget, on questions with 0, 1 and 2 needed pages and some with no answer.
- Breaks: the same query reworded five times.
- Done when: the reader can say what the extra searches bought.

**8.8 When it crashes halfway** · `08-surviving-a-crash.md`, `code/durable_lab.py` · 24/05
- Open: the process dies after the refund and before the note. Restarting pays twice.
- Cover: log before and after each act; replay; retry only what can pass; timeouts with unknown results; idempotency keys; waiting days for a person.
- By hand: ten steps that each fail 5% of the time all pass 59.9% of the time; with 3 tries each, 99.9%. The sum hides one case: the act worked and its reply was lost.
- Build a journal in SQLite that skips finished steps, and tools that take a key. Real tool: Temporal.
- Lab: kill the scripted run at every possible point; count refunds after resuming, with and without keys.
- Breaks: a model asked again after a crash picks another action, so save its reply too.
- Done when: every crash point ends with exactly one refund.

**8.9 One agent or many?** · `09-many-agents.md`, `code/many_agents_lab.py` · 24/08, 20/06
- Open: a researcher, a writer and a reviewer, and the request's limit is lost at the first handoff.
- Cover: agent as a tool against handover; parallel reading against parallel writing; written task records; who verifies; A2A in one paragraph.
- By hand, with 8.1's cost rule: one agent, 20 steps = 135,000 tokens. Four workers of 5 steps plus a lead of 3 = 4 x 15,000 + 7,500 = 67,500. If every worker needs 5 extra steps to get its bearings: 4 x 42,500 + 7,500 = 177,500.
- Build a sub-agent as a tool from `run_agent`, with a structured brief and report.
- Lab: one against many on splittable and unsplittable jobs **at the same token budget**.
- Breaks: copies of one model agree on one mistake.
- Done when: the reader names the measured limit that justifies a second agent.

**8.10 Coding agents and the box they run in** · `10-coding-agents.md`, `code/coding_agent_lab.py` · 24/16, 24/06, 23/06
- Open: "make the tests pass", and the agent deletes the test.
- Cover: why tests make code special; view, search, edit, run; code as an action; the sandbox: files, network, secrets, time, memory; what a container does not stop.
- By hand: a right fix 30% per try, five tries: 83.2% that at least one is right. But 7% are wrong and still pass. Taking the first that passes gives (1 - 0.63^5) x 0.30/0.37 = 73.0%.
- Build a small agent with view, exact replace and run-tests on a toy repository. It runs only in a container with no network, no secrets, a read-only root and limits, and refuses to start without one. A temporary folder is **not** a sandbox.
- Lab: 10 planted bugs, hidden tests, one try against five.
- Breaks: vague issue; weak test.
- Done when: the reader can list what model-written code can still reach.

**8.11 Agents that use a screen** · `11-computer-use.md`, `code/screen_lab.py` · 20/06c
- Open: the model describes the button perfectly and clicks beside it.
- Cover: screenshot, act, look again; three ways to point: pixels, the accessibility tree, set of marks (numbered boxes); an API first when there is one. Safety section: a throwaway machine with no real logins, site limits, approval before sending or paying, text on screen as an attack (8.19).
- By hand: a 2560 x 1600 screen sent at 1280 x 800. A click at (600, 410) means (1200, 820). A button 24 pixels high is 12 in the image; missing its centre by 8 is 16 real pixels, more than its half height of 12.
- Build a toy page model with boxes and roles, a coordinate mapper, and all three ways to click. Real tool: Playwright on a local page.
- Lab: move the layout, change the scale, relabel a button; compare the three and check the end state.
- Breaks: unlabelled icons, canvas drawings.
- Done when: every action is followed by a check.

### Part C. Does it work?

**8.12 Build a test for an agent** · `12-tasks-and-graders.md`, `code/agent_eval_lab.py` · 24/10, 24/14, 24/19
- Open: the agent says "refunded" and a text judge gives full marks. The booking is unchanged.
- Cover: request, start state, limits, grader, reference solution; grade the end state, not the route; check what must **not** change; judges last (7.3).
- By hand: 100 runs, 40 truly right. The grader fails 5% of good and passes 10% of bad: 38 + 6 = 44 reported, and only 86.4% of passes are real.
- Build 12 shop tasks and `run_trials`. Validate each: doing nothing fails, `solution` passes, another valid route passes, three wrong solutions fail. Real tool: the Harbor task folder.
- Lab: attack your own grader, scripted.
- Breaks: shared state between runs.
- Done when: every sentence in the request maps to a check, and back.

**8.13 Once is not enough: pass@k and pass^k** · `13-repeated-runs.md`, `code/repeats_lab.py` · 24/13, 24/14, 24/04
- Open: the demo worked. The second customer got a different answer.
- Cover: any of k (you can check and pick) against all of k (each run meets a customer); derive 1 - C(n-c,k)/C(n,k) and C(c,k)/C(n,k) by counting; task first, then average.
- By hand, three tasks, 5 runs each, 5, 3 and 1 passes, k = 3. pass@3: 1, 1, 0.6, mean 0.867. pass^3: 1, 0.1, 0, mean 0.367. Cubing the pooled rate of 0.6 gives 0.216, which is wrong because tasks differ. Two agents at 50%: one always solves the same half (pass@4 and pass^4 both 0.50), one flips a coin (0.94 and 0.06).
- Section on benchmarks: tools, budget and tries are part of the score; leaked tasks; broken tasks. Range: 70% on 100 tasks x 5 runs is not 500 independent runs. With correlation 0.5 inside a task the effect is 1 + 4 x 0.5 = 3, about 167 runs, so ±7.0 points, not ±4.0. Case: the SWE-bench story in section 7.
- Lab: a labelled simulation checks the estimates against known rates. Real: the shop tasks, 5 runs.
- Breaks: runs that share a cache.
- Done when: the reader reports tasks, n, k, protocol and a range.

**8.14 Find the step that went wrong** · `14-reading-traces.md`, `code/traces_lab.py` · 24/05, 24/12, new
- Open: 20 of 50 runs fail. The last message blames the refund tool. The cause was six steps earlier.
- Cover: what a trace holds; first wrong step against last visible error; notes, then groups, then counts; repeat a run from a step with one change.
- By hand: 50 runs, 30 pass. First errors: 9 lookup, 6 arguments, 3 final answer, 2 step limit. A perfect lookup repair raises 60% to **at most** 78%.
- Build `summarise`, a text viewer and a replay from step s. Real tool: OpenTelemetry traces.
- Lab: 20 broken scripted traces with known causes; label blind, then compare.
- Breaks: two causes.
- Done when: the next change is chosen from counts.

**8.15 Project 1: an agent you can trust with bookings** · `15-project-booking-agent.md`, `code/project_booking/` · 24/18, 24/19
- Task: answer, book and refund for Oddwell, combining 8.1 to 8.14.
- Fix the bar first: at least 20 tasks (routine, missing information, not allowed, out of stock), 5 runs each, pass^3 with its range, cost, and a list of harms that must be zero.
- Baselines: one call without tools, and a fixed workflow. If the workflow wins, say so.
- Development tasks for choices; test tasks opened once; a blank report form.
- Done when: a scripted run goes end to end without a key.

### Part D. Make it better

**8.16 Let a program tune the prompt** · `16-tuning-prompts.md`, `code/prompt_tuning_lab.py` · 24/09, 24/05
- Open: a week of hand edits repairs one case and breaks two.
- Cover: data, system, metric; examples from successful runs; reflecting on failures; budget in runs; gaming the metric (7.18).
- By hand, four tasks: A passes 1 and 2, B passes 3, C passes 1. The average keeps only A. A Pareto front keeps A and B, because only B solves 3; C adds nothing.
- Build a small reflect-and-keep loop with a fake proposer. Real tool: DSPy with GEPA.
- Lab: hand-written prompt, examples only, and the optimiser, at the same number of runs, on unseen tasks.
- Breaks: the prompt learns the test's shop items.
- Done when: the gain is on test tasks, with a range and its cost.

**8.17 Training on what your agent did** · `17-agent-training.md`, `code/agent_training_lab.py` · 24/09, 24/11, 24/12, 20/06 section 8.1
- Open: 1,000 successful traces, and some succeeded by editing the check.
- Cover: traces to imitate against tasks to practise on; validate, audit, remove near copies, split by task family; when tuning beats a prompt. Section on **agentic RL**: one reward after 30 turns, so which turn earned it?
- By hand 1: a task teaches GRPO only if its group is mixed. For 4 tries: p = 0.5 gives 87.5%, p = 0.1 or 0.9 gives 34.4%, p = 0.02 gives 7.8%. By hand 2: from one saved state, action X leads to success 3 times in 4 and Y once in 4. The mean is 0.5, so credit is +0.25 and -0.25. Whole-run reward credits every turn alike. The price: 4 branches at 10 turns is 40 continuations.
- Build the data funnel, and credit by branching on a scripted toy where the bad turn is known.
- Lab: plant shortcuts in traces, count found and missed; compare whole-run and per-turn credit on finding the bad turn.
- Breaks: rules find only known tricks.
- Done when: each dropped trace has a reason, and the reader can say where the learning signal lands.

### Part E. Make it safe

**8.18 What can go wrong?** · `18-threat-model.md`, no script · 23/01, 24/15
- Open: the 8.15 agent passes every test. Nobody asked what a stranger could make it do.
- Cover: what we protect, who could harm it, where text enters, what the agent can do; accidents with no attacker; assume it will be fooled and limit the damage; the OWASP 2026 lists as a check at the end, not the method.
- Work through the shop fully: data-flow drawing, 8 threats, order of work. Example sum: a refund limit of 135 per call with 20 calls allows 2,700 per session; a total cap of 135 allows 135.
- Breaks: chances are guesses; rank by damage.
- Done when: each threat has a control, a test and an owner lesson.

**8.19 Prompt injection against your own agent** · `19-prompt-injection.md`, `code/injection_lab.py` · 23/02, 24/15, 20/06b
- Start where 7.27 stops. Open: a review of the mixer makes the agent send Ana's address to a stranger.
- Cover: paths in: reviews, tool results, memory, screens; private data + untrusted text + a way out, and why removing one stops that *theft* but not all damage; why marks and rules help only a little.
- By hand: obey 0.3 x read 0.9 x send 0.9 = 24.3% for one page. Ten independent tries: 1 - 0.757^10 = 93.8%.
- Build `poison` and at least 6 harmless `ATTACKS` in 3 families: wrong promise, data leak, unwanted refund. Addresses end in `.example`. No payloads against real products.
- Lab: the fooled scripted model shows the possible damage. Real: how often each note works with and without marks, plus normal tasks.
- Breaks: a note stored in memory strikes next week.
- Done when: damage is read from the shop's state, not from the reply.

**8.20 Jailbreaks: getting past a refusal** · `20-jailbreaks.md`, `code/refusal_lab.py` · 23/03
- Open: the same request is refused, then answered inside a story.
- Cover: attack on the model against attack on the application; why refusal can be shallow; families (role, disguise, slow escalation, many examples, automatic search) described, never collected; over-refusal.
- By hand, a toy in two dimensions: h = (4, 3), refusal direction r = (0.6, 0.8), h·r = 4.8. Without that part: (1.12, -0.84), whose product with r is 0. No recipe for real weights.
- Lab: a harmless rule ("never name a competitor"), 3 families, one message against several. Score broken rules and needless refusals.
- Breaks: a check on the last message misses a slow approach.
- Done when: the reader can say who must fix which problem.

**8.21 Filters and what they miss** · `21-guardrails.md`, `code/guardrail_lab.py` · 23/05, 20/06b
- Open: "catches 90% of attacks" sounds like safety.
- Cover: input, tool result and output checks; rules, classifiers, guard models; threshold by price; output handling: SQL parameters, escaped HTML, no automatic links or images.
- By hand: 10,000 messages, 50 attacks. 90% caught = 45. A 2% false alarm rate stops 199 good ones. Only 45/244 = 18.4% of alarms are real, and 5 attacks pass.
- Build a word rule and a small classifier; compare with an open guard model.
- Lab: tune on one set of attack families, test on **another**, plus harmless messages that sound bad.
- Breaks: other languages, long text, paraphrase.
- Done when: the filter is described by what it lets through.

**8.22 Give it less power** · `22-permissions-and-approval.md`, `code/permission_lab.py` · 23/06, 24/15, 24/17, 20/06b
- Open: the fooled agent of 8.19 again. This time it cannot do the harm.
- Cover: fewer tools, narrower rights, acting with the customer's own rights (the confused deputy), total budgets, stop switch; approval gates outside the model, showing real values; tired approvers.
- By hand: ask when chance of error x loss > cost of asking. Loss 200, asking costs 1: ask above 0.5%. Loss 10: above 10%. If reviewers catch 95% of errors at 10 requests a day and 40% at 200 (example), more questions can mean less safety.
- Build `make_guard`. Approval is tied to the exact arguments and used once.
- Lab: replay `ATTACKS` with no guard, rights only, rights and approval. Then normal tasks.
- Breaks: allowed tools combine into harm.
- Done when: each permission has a written reason.

**8.23 Designs that hold when the model is fooled** · `23-secure-designs.md`, `code/secure_designs_lab.py` · 23/06, 24/15, 20/06b
- Open: this task needs private data, outside text **and** a message. No power can be removed.
- Cover: fixed menu; plan before reading; a reader without tools beside a planner that never reads; labels that follow the data; what each cannot do.
- By hand: follow "Summarise the reviews and send them to Ana" through each. In plan-first, the note cannot add a step but can change the text. With labels, an address from the customer record may be a receiver; one from a review may not.
- Build a tiny interpreter whose values carry their sources; joining two values joins the sources.
- Lab: `ATTACKS` and normal tasks against each design, with calls used. Published: CaMeL solves 77% of AgentDojo tasks with provable security, against 84% for an undefended system.
- Breaks: the summary itself lies.
- Done when: the guarantee is one sentence, with its gap.

**8.24 What a model gives away** · `24-privacy.md`, `code/privacy_lab.py` · 23/04
- Open: a model tuned on support mail completes a customer's phone number.
- Cover: rare and repeated text is remembered; prompts, logs and vectors leak too; membership tests; remove copies, keep less; differential privacy and its price.
- By hand 1: a membership test catches 60% with 50% false alarms. If 1% are members, a hit means 1.2%. By hand 2: each person tells the truth half the time, otherwise flips a coin. 40% say yes, so the true share is (0.40 - 0.25)/0.5 = 30%, and one answer is at most 3 times likelier either way (epsilon = ln 3 = 1.10).
- Build a character n-gram model on invented records with a secret repeated 1, 5 and 25 times; rank it among random secrets.
- Lab: with and without duplicate removal, several seeds.
- Breaks: a "membership" test that only detects a different topic.
- Done when: the reader can say where each private item may sit.

**8.25 Things you download** · `25-supply-chain.md`, `code/supply_chain_lab.py` · 23/04, 23/06, 20/06b
- Open: loading a model file runs a stranger's code.
- Cover: pickle against safetensors; poisoned training data and hidden triggers. Section on **MCP risks**: orders inside descriptions, definitions that change after approval, a server that holds too many rights; pin, hash, isolate, approve again.
- By hand: walk through a harmless pickle whose load only appends "ran" to a list. Hash a tool definition, change one word, compare.
- Build a pinned-definition check for tool lists, and a trigger in a tiny word-count classifier.
- Lab: poisoned rows against trigger success, several seeds; what does a clean test show?
- Breaks: a hash proves "unchanged", not "safe".
- Done when: every downloaded part has a source, a version and a hash.

**8.26 Attack it before others do** · `26-red-teaming.md`, `code/redteam_lab.py` · 23/07, 24/15, 20/06b
- Open: "50 attacks, none worked."
- Cover: goal and rules of engagement; success rate **per family**; an attacker who knows the defence. Section on **layered defence**: 8.19 to 8.25 in one drawing, what each layer misses, which one must hold alone. Release decision; NIST AI RMF and the EU AI Act in one page with dates.
- By hand: 0 of 50 still allows up to 7.1% (Wilson); "3/n" gives 6%. A hole that works 1% of the time stays hidden in 300 tries with chance 0.99^300 = 4.9%. Your attacks are not a random sample, so this is generous.
- Build `attack_report` and an adaptive loop with a fixed budget. Real tool: garak or PyRIT, with a reason.
- Lab: fixed list against adaptive search on a filter and on a guard, same budget.
- Breaks: an agent that refuses everything scores perfectly.
- Done when: the report says what was *not* tested.

**8.27 Project 2: break your agent, then repair it** · `27-project-attack-and-repair.md`, `code/project_security/` · 23/06, 23/07
- Give a deliberately weak shop agent (all tools, no limits).
- Steps: threat table; attacks with known goals; baseline damage; one control at a time (marks, filter, rights, approval, plan-first), re-running **attacks and normal tasks** after each; new attacks written after the repair.
- Pass mark: no forbidden change on must-pass attacks; normal success within a margin fixed beforehand; every remaining risk named.
- Deliver a two-page blank report form, including controls that added nothing.

**8.28 Final project: ship an agent** · `28-final-project.md`, `code/final_project/` · 23/07, 24/18
- Default: Oddwell's agent over MCP, with memory, approval, crash recovery, traces and a guard.
- Order: brief, threat table, simplest baseline, bar, build, repeated runs, attack, cost per **successful** job, release decision.
- By hand: 0.06 per run at 75% success is 0.08 per success if failures are free. If each failure costs 2 of staff time: 0.08 + (0.25/0.75) x 2 = 0.75.
- Include a "do not ship" outcome, a rubric, and a first-week plan that points to 7.27.

**Appendix: managed agent services** · `appendix-managed-agents.md`, no script · 24/20, 24/21
- 1,500 to 2,500 words. A table: each part the reader built, what Microsoft Foundry and Amazon Bedrock AgentCore replace, what stays theirs (tasks, permissions, approval, threat model).
- One short path per cloud, linked to official quickstarts. Cost risk first, deletion last. Say how to leave.

## 6. Mistakes in the old material

1. **23/06, 23/07, 20/06b: CaMeL "neutralized 67% of attacks".** Wrong measure. The paper's figure is *tasks solved* with provable security; the current abstract says 77%.
2. **23/02: "hold any two and you are safe".** Only against theft by that path. Outside text plus a refund tool still does damage.
3. **23/01, 23/05, 23/06: OWASP numbers** are from 2025. The 2026 list reorders them (Excessive Agency is now LLM03).
4. **23/07: EU AI Act "fully applicable August 2026".** High-risk duties moved to December 2027 and August 2028.
5. **24/04: `from mcp.server.fastmcp import FastMCP`** fails in SDK version 2.
6. **24/06: `mask_old_observations`** changes the caller's list, destroys the log and, run every step, breaks the cache.
7. **24/16: the coding agent** runs model text with `shell=True`; a comment is its only sandbox.
8. **20/15: `eval` with builtins removed** is not safe. Use `ast` or leave it out.
9. **24/13: ranges** ignore that runs of one task are related.
10. **23/05: "F1 0.75 to 0.88"** has no source.
11. Personal names and projects in examples (24/07, 24/17): use Ana and Ben.

## 7. Facts to check

"Read" means opened on 23 December 2026. "Search" means seen only in search results. The rest is open. Open each page yourself.

| Fact | Where | Lesson |
|---|---|---|
| MCP 2026-07-28, stateless requests, `server/discover` (read) | https://modelcontextprotocol.io/specification/latest | 8.3 |
| Python SDK v2: `MCPServer` replaces `FastMCP` (read) | https://py.sdk.modelcontextprotocol.io/migration/ | 8.3 |
| CaMeL 77% and 84% (read) | https://arxiv.org/abs/2503.18813 | 8.23 |
| OWASP LLM list 2026 (read in a secondary source); agentic list (search) | https://genai.owasp.org | 8.18 |
| SWE-bench Verified dropped by OpenAI, February 2026 (search) | https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/ | 8.13 |
| Its advice to use SWE-bench Pro withdrawn, July 2026, about 30% of tasks broken (read) | https://openai.com/index/separating-signal-from-noise-coding-evaluations | 8.13 |
| Regulation (EU) 2026/1744: 2 December 2027 and 2 August 2028 (search; use the official text) | https://eur-lex.europa.eu | 8.26 |
| Harbor folders and reward file (search) | https://harborframework.com/docs/tasks | 8.12 |
| Self-RAG, corrective RAG, Reflexion, Search-R1: what each really does | original papers | 8.6, 8.7, 8.17 |
| Count of poisoned documents; refusal direction; shallow alignment | original papers | 8.20, 8.25 |
| Cached-token price and prefix rules | provider's pricing page | 8.4 |
| Guard models and licences; garak, PyRIT status | official repositories | 8.21, 8.26 |
| LangGraph, Temporal, Playwright, DSPy, A2A | current docs | 8.6 to 8.16 |
| CVE numbers and incident stories in 23/02, 23/06, 20/06b | NVD or the finder's report, or leave out | 8.19, 8.25 |
| Foundry and AgentCore names, prices, delete steps | official docs | appendix |
