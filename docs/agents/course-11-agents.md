# Course 11 build plan: System Design to Principal

Read `docs/agents/writer-rules.md` first. It wins over this file. Folder: `11-system-design/`.

## 1. Goal and size

At the end the reader can take a vague request, turn it into a design with sums on paper, compare it with a real alternative, plan for failure, price it, and lead other people through the decision in writing.

26 lessons in 5 parts, 3 of them projects. "32/08" means file 08 in `32-ml-system-design/`; 33 is `33-principal-ml-engineer/`, 31 is `31-mlops/`, 20 is `20-vlm-guide/`.

**Merged:** five accounts of LLM serving cost into 11.11 and 11.17; all build-or-buy, platform and interview texts into 11.18, 11.19 and 11.25.

**Dropped:** 32/03 post-training, 32/04 quantization, 32/06 RAG methods (course 7); 32/07 agent building and security (8); 32/12 containers and Kubernetes (9); 32/02 feature stores, 32/09 monitoring, 33/12 daily governance, theory in 31/11 and 11b (10; their questions stay, in 11.25); 32/14 tour of industries, 32/17 course roadmap, sales work, certifications and salaries in 31/08, 08b, 32/16.

**Every design case (11.8, 11.9, 11.11, 11.13, 11.14) has these eight parts:** the request in the client's words; questions and assumed answers; load; sums (requests, storage, memory, machines, money); two options in one table; the choice; the failure plan (what fails, what users see, who acts); what would change the decision.

## 2. Writers

All start together.

- **A:** 11.1, 11.2
- **B:** 11.3, 11.4, 11.5
- **C:** 11.6, 11.7, 11.10 (project 1)
- **D:** 11.8, 11.9
- **E:** 11.11, 11.12, 11.16 (project 2)
- **F:** 11.13, 11.14
- **G:** 11.15, 11.19
- **H:** 11.17, 11.18
- **I:** 11.20, 11.21
- **J:** 11.22, 11.23, 11.24
- **K:** 11.26 (final project)
- **L:** 11.25 and its question bank

## 3. Which lesson owns which idea

- 11.1: Requirements, the eight parts of a design
- 11.2: Peak factor, storage and machine sums
- 11.3: Waiting time, Little's law, tail latency from queues
- 11.4: Hit rate, LRU, expiry, cache stampede
- 11.5: Availability sums, timeouts, retries, fallbacks, fan-out
- 11.6: Two-stage ranking, two-tower models
- 11.7: Position bias, feedback loops, exploration
- 11.9: Calibration, thresholds from costs, review capacity
- 11.11: Sizing an LLM service, memory limit against speed limit
- 11.12: Cascades, routing, cost per finished task
- 11.15: Failures and checkpoints in long training runs
- 11.17: Unit cost, break-even
- 11.18: Three-year cost, exit cost, trial with a vendor
- 11.19: Sharing GPUs, when a platform pays
- 11.20: Parity, shadow comparison, stop points
- 11.21: Failure patterns, design review questions
- 11.22: Decision records, trying new technology
- 11.23: Strategy document
- 11.24: Agreement, disagreement, difficult talks

**Owned elsewhere. Use, link in one line, do not teach:**

- Prompt, RAG or tuning; test sets, ranges, paired tests: 7.1, 7.3
- Vector indexes; rank fusion and rerankers: 7.6; 7.8
- Comparing two models, "not worse": 7.19
- KV cache, batching, prefix caching, cost per request: 7.26
- Similar-question caching, quality alarms: 7.27
- Agent loop, agent tests, all AI security: course 8
- Networks, identity, containers, Kubernetes, cloud bills: course 9
- Feature skew, registries, drift, canary releases, incident process, daily governance: course 10
- A/B tests, sample size, causes: course 4
- How training is split over GPUs: course 6

Link course 7 lessons by file (`../07-llm-applications/26-serving-and-cost.md`). Name other courses in words only.

## 4. Shared code

Standard library only.

**`sums_lab.py` (writer A)**

- `peak_rate(per_day: float, peak_factor: float) -> float`: requests a day and busiest rate divided by average rate; returns requests a second at peak.
- `machines(peak: float, per_machine: float, target_busy: float = 0.6, spare: int = 1) -> int`: peak requests a second, tested limit of one machine, share of that limit to use, extra machines; rounds up, then adds the spare.
- `monthly_cost(count: int, dollars_per_hour: float) -> float`: uses 730 hours.
- Example: `monthly_cost(machines(peak_rate(40e6, 3), 200), 1.0)`.

**`queue_lab.py` (writer B)**

- `poisson_arrivals(rate: float, seconds: float, seed: int) -> list[float]`: requests a second and length; returns sorted arrival times in seconds.
- `simulate_queue(arrivals: list[float], service: list[float], servers: int) -> list[float]`: one service time in seconds for each arrival; one line, first come first served; returns each wait before service, in arrival order.
- `percentile(values: list[float], q: float) -> float`: `q` from 0 to 100, nearest rank.
- Example: `simulate_queue([0, 1, 2], [2, 2, 2], 1)`.

**`breakeven_lab.py` (writer H)**

- `cumulative(one_time: float, monthly: list[float]) -> list[float]`: total spent by the end of each month.
- `payback_month(new: list[float], old: list[float]) -> int | None`: first month, counted from 1, after which `new` stays at or below `old` to the end of the lists; `None` if never.
- Example: `payback_month(cumulative(900, [0] * 24), cumulative(0, [75] * 24))`.

Project 1 may use its own writer's `ranking_lab.py` and `clicks_lab.py`. Project 2 may use its own writer's `llm_capacity_lab.py` and `routing_lab.py`.

## 5. The lessons

Hand sums below were checked. Redo them. In lessons, escape dollar signs as `\$`. Projects include a blank report form and a marking guide. Lessons show no output: give `> Run it yourself: python <file>.py` and how to read each possible result.

### Part A. Sums and trade-offs

**11.1 From a vague request to a design** `01-from-request-to-design.md`, no script. Sources: 32/01, 32/10, 31/07 phases 2 to 4
- Open: "We want AI to sort our support tickets." Two teams build different systems, and neither asked what happens after sorting.
- Cover: who decides what from the output; numbers a design must meet; what is out of scope; the simplest system that could work; the eight parts; doors you can walk back through and doors you cannot.
- By hand: 20,000 tickets a day, 2 minutes of manual sorting each, is 40,000 minutes or 667 hours a day. With 90% handled and 5% of those wrong, 18,000 are handled, 900 wrong, 2,000 left. If fixing a wrong one takes 10 minutes: 9,000 + 4,000 = 13,000 minutes, saving 27,000. At 25% wrong, 45,000 + 4,000 is worse than doing it by hand.
- Compare: keyword rules against a model with a "not sure" exit. Full one-page design document printed in the lesson.
- Done when: the reader can write the page for a new request, including one where the answer is "do not build".

**11.2 Sums on paper** `02-sums-on-paper.md`, `code/sums_lab.py`. Sources: 32/01 section 4, 33/05 section 8
- Open: a plan sized for the daily average that falls over every evening.
- Cover: units, powers of ten, average against peak, reads against writes, storage with copies, memory, machines, money, and which input the answer depends on most.
- By hand: 2 million users, 20 requests each: 40 million a day, 463 a second, 1,389 at three times. 200 a second per machine used to 60%: 11.6, so 12, plus one spare: 13. At an example $1 an hour: $9,490 a month. Logs of 2 KB each: 80 GB a day, 29.2 TB a year, times three copies. 50 million vectors of 256 numbers at 4 bytes: 51.2 GB.
- Code: the calculator plus a low, middle and high version of each input.
- Done when: the reader gives a range and names the one input to measure first.

**11.3 Why busy systems get slow** `03-queues.md`, `code/queue_lab.py`. Sources: mostly new, 32/09, 33/05
- Open: a service at 95% use looks efficient, and users complain.
- By hand 1: work takes 2 seconds. Arrivals at 0, 3, 6, 9, 12 wait 0 each. Arrivals at 0, 1, 2, 3, 12 wait 0, 1, 2, 3, 0.
- By hand 2: one server, random arrivals, random work averaging 100 ms. Wait = busy / (1 - busy) × 100 ms: 100, 400, 900 and 1,900 ms at 50, 80, 90 and 95%. Derive it, and state its assumptions. Little's law: 174 requests a second, 10 seconds each, is 1,740 in progress.
- Experiment: same load with 1, 2 and 10 servers; even against uneven work.
- Real tools: a load test that sends at a fixed rate. Limits on queue length and refusing work.

**11.4 Caches** `04-caches.md`, `code/cache_lab.py`. Sources: 32/01, 32/05, 33/05
- Open: a cache makes the site fast, the database is made smaller, then the cache restarts.
- By hand: 5 ms from the cache, 200 ms on a miss (total). At 80% hits 44 ms; at 90% 24.5 ms. At 1,000 requests a second the database sees 200, 100, and after a restart 1,000: ten times its normal load at 90%.
- LRU by hand: two places, A B A C A B gives 2 hits.
- Experiment: uneven popularity against flat popularity, several cache sizes, LRU against evicting at random. Honest baseline: no cache. Then many requests for one expired key, with and without letting only one refill it.
- Cover: what may be old and for how long; keys that include user and model version. Point to 7.26 and 7.27 for LLM caches.
- Breaks: a private answer served to another user because the key left the user out.

**11.5 When parts fail** `05-when-parts-fail.md`, `code/failure_lab.py`. Sources: 33/10, 32/09
- Open: one slow helper service stops the whole product. Retries make it worse.
- By hand: five services in a row at 99.9% give 99.5%. Two copies at 99% give 99.99% only if they fail independently. Three layers with three tries each make up to 27 calls. If 1% of calls are slow and a page makes 100, 63% of pages meet one.
- Code: a service with limited capacity and callers that retry at once, retry with growing random waits, or stop after a budget.
- Cover: deadlines passed along, stopping calls to a failing service, fallbacks that do not depend on the failed part.

### Part B. Ranking and decisions

**11.6 Two-stage ranking** `06-two-stage-ranking.md`, `code/ranking_lab.py`. Sources: 32/08, 32/13 case 1
- Open: a good model takes an example 20 microseconds per item. Ten million items take 200 seconds.
- By hand: 500 candidates take 10 ms. If the first stage finds 7 of the 10 items a user wants, a perfect second stage still reaches at most 7. Work one softmax loss for two users and two items, with the correction for popular items in the batch.
- Code: made-up users and items with a known truth; a cheap first stage from factorized clicks, a costlier second stage.
- Cover: why the two towers cannot see user-item pairs; several sources. Source: YouTube paper (2016).
- Breaks: rules after ranking remove most of the list. Score the list the user sees.

**11.7 Learning from clicks** `07-learning-from-clicks.md`, `code/clicks_lab.py`. Sources: 32/08, 33/06
- By hand: A at the top gets 30 clicks from 100 views, B in third place 10 from 100. If people look at those places with chance 1.0 and 0.25, the corrected rates are 0.30 and 0.40, so B is better. Derive why dividing works, and show how a small chance makes the estimate jumpy.
- Code: a simulated page with known item quality. Compare raw clicks, corrected clicks, and a small random share of traffic.
- Cover: what to log (list shown, position, chance of showing), new items, a label that is not the goal. Case: Obermeyer et al. (2019), cost used in place of illness.
- Breaks: wrong looking-chances make the correction worse than none.

**11.8 Design case: product search** `08-design-product-search.md`, `code/search_case.py` (sums only). Sources: 32/10 mock 4, 32/08
- Load: 20 million products, 5,000 searches a second at peak, first results within 300 ms, prices change all day.
- By hand: 384-number vectors at 4 bytes take 30.7 GB, at 1 byte 7.7 GB, plus the index. Reranking 50 items each is 250,000 pairs a second. At an example 5,000 pairs a second per GPU: 50 GPUs before headroom. If stored results answer 60% of searches: 20.
- Options: keyword search with a small ranking model on processors, against keyword plus vectors plus reranking.
- A time budget that adds to 300 ms.
- Failure plan: reranker down, index stale, a typed code finds nothing.

**11.9 Design case: payment fraud, and why ads need true probabilities** `09-design-fraud.md`, `code/fraud_case.py`. Sources: 32/08, 32/10 mock 5
- Load: 10 million payments a day (116 a second), 0.1% fraud, answer within 100 ms. Example costs: missed fraud $80, blocked good customer $5, manual check $2.
- By hand: block or allow turns at 5 / 85 = 5.9%. With a perfect reviewer: allow below 2 / 80 = 2.5%, check from 2.5% to 60%, block above 60%, because 5 × (1 - p) falls below 2 there. Catching 80% of fraud with 0.5% false alarms gives 8,000 right and 49,950 wrong: 13.8% right.
- Capacity: 20 reviewers, 160 checks a day each, is 3,200. When the queue is full, the limits must move.
- Ads: bid × click chance ranks a $2 bid at 1% (0.020) below a $0.50 bid at 5% (0.025). Halve every prediction: the order stays, but both fall under a floor price of 0.015. Build a reliability table and calibration step.
- Options: rules plus boosted trees, against adding a graph of shared cards and devices.
- Cover: labels that arrive weeks late; attackers who adapt.
- Failure plan: a safe rule set when features are missing, with a limit on amount.

**11.10 Project 1: design and simulate a recommender** `10-project-recommender.md`, `code/project_recommender/`. Sources: 32 project 8, 32/15
- Product: a reading app with 200,000 articles and 3 million daily readers. Hand in a design document and a working simulation.
- Build: two stages, logging with positions, a small random share, a queue in front (`simulate_queue`), sums (`machines`), a fallback to popular items.
- Baselines: popularity, and first stage only. The pass mark is set before running, on held-out simulated users and several seeds.
- Break it on purpose: 40% of candidates removed by a late rule; a cache restart; ten times the load.

### Part C. Systems built on large models

**11.11 Design case: a chat service** `11-design-chat-service.md`, `code/llm_capacity_lab.py`. Sources: 32/05, 32/10 mock 1, 33/05
- Load: 1 million daily users, 5 messages each: 58 a second, 174 at three times. Each reads 3,000 tokens (2,400 from the prefix cache) and writes 300 at a promised 30 tokens a second, so 10 seconds.
- By hand, with Qwen3-8B and the numbers of 7.26: 1,736 requests in progress at peak; 3,300 tokens hold 0.487 GB; 55.6 GB holds 114, so 15.2, 16 GPUs by memory. By paper speed: 52,083 tokens a second against 5,315 per GPU is 9.8, and reading adds 1.7. Planning to fill 70%: 22 GPUs, before spares. Ignore memory saved by sharing the prefix, and say so.
- Options: one shared pool, against separate reading and writing pools or separate pools for long prompts.
- Cover: thinking tokens, refusing or shortening work at peak, scaling delay while a model loads.

**11.12 One model or several?** `12-routing.md`, `code/routing_lab.py`. Sources: 32/01, 32/05 section 4b, 33/05 section 7, 33/14b
- Open: everything goes to the largest model, and most questions are easy.
- By hand: per 1,000 requests small costs $1, large $10, small is right 800 times. A checker sends on 150 of the 200 wrong answers and 160 of the right ones: 310. Large is right 95% of the time. Cost 1 + 3.10 = $4.10; right 640 + 294.5 = 934.5. Large alone: $10 and 950.
- Agents: 8 steps, 2,000 tokens at first, 1,000 more each step: 44,000 tokens read, not 16,000. A $0.10 task that works 80% of the time, with a $5 human for the rest, costs $1.10; at 60%, $2.10. Limits on steps and money live in code, not in the prompt.
- Simulation: checker quality from random to perfect; include the time cost of two calls. Baselines: small alone, large alone, random routing at equal cost.

**11.13 Design case: search over a company's documents** `13-design-company-search.md`, `code/company_search_case.py`. Sources: 32/06, 32/13 case 3
- Load: 10 million documents, 8 pieces each, 768 numbers, 5,000 staff, 1% of documents changed a day.
- By hand: 80 million pieces take 245.8 GB at 4 bytes, 61.4 GB at 1 byte. 100,000 changed documents are 800,000 pieces a day, 9.3 a second. Rebuilding everything at an example 2,000 a second takes 11.1 hours.
- Permissions: if a user may see 5% of pieces at random, filtering after taking 10 leaves nothing 60% of the time (0.95 to the power 10). The script simulates this for random and for clustered access, against filtering inside the search.
- Options: filter inside one index, against one index per department.
- Cover: a removed permission must take effect fast, changing the embedding model with two indexes side by side.
- Failure plan: index stale, permission service down (show nothing), model down (show the documents).

**11.14 Design case: ten million pages a day** `14-design-document-pipeline.md`, `code/pipeline_case.py`. Sources: 32/10 mock 2, 32/04 section 5
- Open: the team tunes the model bill. The people who check results cost far more.
- By hand: 116 pages a second over 24 hours, 347 in an 8-hour window. At an example 2 pages a second per GPU, 80% busy: 73 against 218 GPUs. Checking 3% at 1 minute each is 5,000 hours a day, 715 people with 7 useful hours. At 0.3%, 72 people. At example prices, 73 × 24 × $3 = $5,256 against 5,000 × $20 = $100,000 a day.
- Options: queue with a deadline on cheap machines that may be taken away, against fixed machines for steady flow.
- Cover: safe repeats (same page twice, one result), a side queue for broken files.
- Code: a pipeline with crashes, repeated messages and a deadline; count lost, doubled and late pages.

**11.15 A training run that will be interrupted** `15-training-run.md`, `code/checkpoint_lab.py`. Sources: 33/04, 32/03
- Open: Llama 3 405B was trained on 16,384 GPUs. In 54 days the paper counts 419 unexpected interruptions: one every 3.1 hours.
- Size by hand: 8 billion weights × 1 trillion tokens × 6 is 4.8e22 operations. At 40% of 990 trillion a second: 33,670 GPU-hours; on 256 GPUs 5.5 days; at $3, $101,000.
- Derive: lost share ≈ C/T + T/(2M), best T = √(2CM). With C = 5 minutes and M = 24 hours: 120 minutes and 8.3% lost. At 30 or 480 minutes: 17.7%.
- Simulate failures at random, with restart time. Compare hourly, daily and best interval.
- Cover: slow machines, silent wrong results, saving the data position, a budget with a stop rule.
- Options: fixed cluster against cheap machines that may be taken away.

**11.16 Project 2: design an LLM service** `16-project-llm-service.md`, `code/project_llm_service/`. Sources: 32 projects 5 and 11
- A support assistant with three kinds of traffic: short chat, long documents, overnight summaries. The brief states load, quality and money limits.
- Build: capacity sums, routing, a simulated day with a peak and one lost machine, a cost sheet with an API as rival, a load-test plan with a pass mark.
- Carry two options to the end.

### Part D. Money, platforms and change

**11.17 What does one more customer cost?** `17-unit-cost.md`, `code/breakeven_lab.py`. Sources: 32/11, 33/09
- Open: a feature everybody loves loses money with every heavy user.
- By hand 1: a $10 plan, $2 for payment and support, $0.02 a request. It breaks even at 400 requests a month. If 90% of users make 100 and 10% make 2,000, the average is 290 and the average user leaves $2.20, yet each heavy user loses $32.
- By hand 2: API at $0.004 a request against three GPUs at $5.49 an hour (7.26, dated) plus $20,000 of people a month: $32,023, so 8.0 million requests a month, if three machines can carry them.
- Code: costs that rise in steps, a range on each input, and the chance that the plan loses money.

**11.18 Build or buy** `18-build-or-buy.md`, `code/build_or_buy_case.py`. Sources: 33/09, 31/07 phase 6, 31/07b phase 13
- Case, labelled example: a tool for labelling and reviewing data. Written out as a full memo to a finance lead.
- By hand, three years. Build: 3 people × 6 months × $20,000 = $360k; then 1.5 people for 2.5 years = $900k; machines $48k a year = $120k. Total $1.38M. Buy: $250k a year, $80k to connect, a quarter person at $60k a year. Total $1.01M.
- Sensitivity: years 2 and 3 at 30% more, $1.16M, still buy. Fee doubles in those years, $1.51M, now build. Upkeep needs half a person, not 1.5: build is $780k and wins.
- Cover: 37signals on leaving the cloud, exit cost, a trial with pass marks set first, contract points (price rise limit, data export, use of your data).

**11.19 Shared platforms and shared GPUs** `19-platforms.md`, `code/fair_share_lab.py`. Sources: 33/03, 33/04, 31/07 phase 4, 31/08b phase 10
- Open: a platform team builds for a year. Three teams use it.
- By hand: each team spends 3 weeks of setup on each of 4 launches a year; the platform cuts it to 1, saving 8 weeks. Three platform engineers cost 138 weeks (46 each). It pays from 18 teams.
- Sharing by hand: 100 GPUs, demands 20, 50 and 60. Fair shares are 20, 40, 40.
- Simulation: fixed quotas against borrowing unused quota with take-back.
- Cover: the smallest useful platform, an easy default with a way out, a promise about breaking changes.
- Options: shared templates, central platform, bought platform.

**11.20 Moving a live system** `20-migrations.md`, `code/parity_lab.py`. Sources: 33/08, 33/08b
- Open: the new system wins on the average, and one group of customers gets worse.
- By hand, parity: 10,000 decisions, 300 differ; new right in 180, old in 90, neither in 30. Net gain 90. In one group of 500, 60 differ: new right in 10, old in 45. Net loss 35. Do not ship to that group.
- A complete plan document, labelled example: nightly scoring to live scoring. List of users of the output, order of moves, side-by-side running, small share, full move, switching off the old one. Each stage has an entry rule, an exit rule and a stop point.
- Money: 5 people at $20,000 and $50,000 of double running is $150k a month, $900k for six months. Saving $75k a month pays back in 12. Six months late: $1.8M and 24.
- Stop point: at month 4, $600k is gone and does not count. Two months more costs $300k and pays back in 4. If eight more are needed, $1.2M and 16.
- Tool: GitHub's Scientist. Breaks: the last users who never move; copying old bugs; no way back once data is written in the new form.

**11.21 Learning from other people's failures** `21-reading-failures.md`, no script. Sources: 33/11, 33/10
- Main idea: turn a story into a question to ask in a review. Read four public reports closely, not eleven quickly.
- Cloudflare, 18 November 2025: a machine learning feature file doubled in size and hit a fixed limit. Anthropic, 2025: three overlapping serving bugs hurt answers. Zillow Offers, 2021: homes bought above later price estimates. Uber test car, 2018 (NTSB HAR-19/03): repeated reclassification and disabled layers of safety.
- For each: a timeline, what the report proves, what it does not, which check would have caught it, what that check costs.
- By hand: size the damage of a bad file sent everywhere at once, against 1% for 10 minutes. With 1,000 machines and detection in 10 minutes: 10,000 machine-minutes against 100.
- Worked review: ten questions applied to one design, with written findings, an owner and a date.

### Part E. Principal

**11.22 Choosing problems and recording decisions** `22-decisions.md`, no script. Sources: 33/01, 33/14, 31/07 phase 3
- Cover: what changes from senior to principal; how to choose between three problems by cost, time limit and who else could do it; which decisions need a document.
- Main example: a complete decision record, about one page, for "use an API now, look again at 8 million requests a month" (the sum of 11.17).
- New technology: a small ladder (read, two-week trial, one real use, default), with a pass mark and a stop date at each step.
- By hand: score ten past predictions made at 80% confidence, of which 6 came true.

**11.23 Writing a strategy** `23-strategy.md`, no script. Sources: 33/02
- The full two-page document (diagnosis, guiding choices, actions, after Rumelt) for a labelled example company: 40 machine learning staff, 6 product teams, a launch takes 10 weeks: data 2, training 1, testing 5, release 2.
- By hand: training twice as fast saves half a week, 5%. Halving testing saves 2.5 weeks, 25%. Cost: 3 people for 6 months at $20,000 is $360k.
- It must include what we stop doing, who loses, the case against, first 90 days, and the result that would show we are wrong.

**11.24 Getting agreement and difficult conversations** `24-influence.md`, no script. Sources: 33/13, 31/07b phases 10 to 12
- Open: a correct proposal loses in a room full of surprised people.
- Cover: talk to each affected person first; write their objection so well that they agree with the wording; who decides; supporting a decision you argued against; helping others lead reviews.
- Three conversations with full example text: a team lead whose system will be replaced; a director who wants a date you do not believe; an engineer whose design should not go ahead. For each, a poor version, a better one, and why.
- Label the dialogue as an example.

**11.25 The interview** `25-interviews.md` and `25b-question-bank.md`, no script. Sources: 20/09, 20/09b, 31/11, 31/11b, 32/10, 32/16, 33/15, and the "Interview Q&A" sections in 32/01 to 32/14

The lesson (normal length) teaches how to answer:
- Open: a correct definition that earns nothing, because the question was "what would you do?"
- Method: state the trade-off, do the sum, name the failure. Then say what would change your answer. Show the same question answered badly and well.
- By hand 1, cache memory: 32 layers, 8 key-value heads, 128 numbers, 2 bytes is 131,072 bytes a token; 32,768 tokens take 4.29 GB.
- By hand 2, training: 7 billion weights on 2 trillion tokens in 14 days at 40% of 990 trillion operations a second needs about 175 GPUs.
- By hand 3, one million documents: 3,000 tokens read and 200 written each, at $0.10 and $0.50 per million (7.26, dated), is $400.
- Design round: one 45-minute example with times and dialogue, "Show a delivery time for food orders." 2 million orders a day, 5 estimates each: 116 a second, 347 at three times. Early and late errors cost differently, so promise a time most orders meet, not the average.
- Principal round: a story from the reader's **own** work in five parts, with an honest account of their share. Never give invented first-person achievements to learn by heart.
- Saying "I don't know" and repairing a wrong sum. Three practice sessions with a marking guide.

The bank (separate file, up to 12,000 words, no filler):
- Eight sections: LLM basics (6), training (6, 7), inference (6, 7), RAG (7), vision models (7), agents and security (8), running models: data, cloud, delivery, monitoring (3, 9, 10), system design and principal (11). Numbers are the courses that teach them.
- 90 to 120 questions, easiest first in each section. Merge repeats across banks: the KV cache, PagedAttention, speculative decoding, hybrid search, two encoder types, RAG against tuning, API against own GPU, fraud, and refund agents each appear several times. Keep one strong version.
- Keep questions that force a choice, a sum or a diagnosis ("the cache runs out of memory at 100,000 tokens", "offline score up, A/B test flat"). Drop tool trivia, product rankings and pure definitions, or put a few in a short quick-fire list.
- Each answer, 50 to 120 words in `<details>`: the trade-off, a sum if one fits, the failure, then the link. The large design questions get a six-line outline and point to 11.8 to 11.14.
- Links: courses 7 and 11 by file; others as "course 8, agent memory" in words, since their files are being written.
- Old answers are drafts. Check each against a course 7 lesson, a paper or official documentation. Section 6 lists known errors. Drop an answer you cannot confirm.

**11.26 Final project: turn a struggling group around** `26-final-project.md`, `code/final_project/`. Sources: 33/16, 32/15
- A labelled example company with a full brief: 8 product teams, 25 models, 4 ways of serving them, monthly bill, one incident report, launch times, a vendor offer. Check that its numbers add up.
- Hand in: one design case, a cost model (`cumulative`, `payback_month`, `machines`), a build-or-buy sum, a migration plan with stop points, one decision record, a two-page strategy, and notes for one hard conversation.
- Limits: a fixed budget and 6 engineers. The reader must refuse something.

## 6. Mistakes in the old material

**Invented stories and results. Do not carry them over as real:**

- 32/01 the ranking model with no A/B gain; 32/02 the time zone leak; 32/07 the looping agent; 32/08 the 20% drop in ad income: "war stories" with exact numbers and no source.
- 32/13 and 13b: "Representative numbers" for five systems, no source.
- 33/02 and 33/09 "Meridian" (a logistics firm in one, a fintech in the other); 33/08b "Cartwheel" and "Lumen"; 33/11 "AskNorth"; 33/16 "Northwind"; the fintech with named team leads in 33/13; the currency-code incident in 33/10. Write new labelled examples.
- 33/15 section 3: ready-made first-person stories with savings and dates.

**Wrong or doubtful sums:**

- 33/04 section 5: 70B at 40% on 512 H100s "consumes 4 to 5M tokens a second". By the 6 × weights × tokens rule it is about 0.48M.
- 33/09 section 4: 500,000 requests a day is called 35% use of two GPUs. By its own numbers the average is 17% (1,736 of 10,000 tokens a second), the peak 43%.
- 32/01 4(e): 5,800 tokens a second is said to fill 8 nodes to 72%. By its own 40,000 a node it is 15% of one node.
- 32/01 4(d): the cascade counts only the final model for each request. If all start at the small one, the sum is $1.40 and not $1.24.
- 32/01 4(c), 33/09: cached tokens treated as free, and in 32/01 the saving is applied to written tokens too. Use 7.26.
- 32/11: compares a written-token price with a whole machine and leaves out reading; gives processor jobs in "GPU-hours".
- 33/08b: payback counts a rise in sales value without a profit margin, so it cannot be checked.
- 32/05 and 33/05: tokens a second per GPU, savings and staff numbers without a source.

**Wrong answers in the old interview banks:**

- 20/09b: a cache out of memory is fixed first by "switching to" grouped key-value heads, "least work". That changes the model and needs training. Start with limits, shorter prompts, block memory and cache number format.
- 20/09: with LoRA the base "can't be forgotten". Skills can still get worse with the adapter on (7.19).
- 20/09: checkable rewards mean no reward hacking. 7.18 shows the opposite. 20/09b: DPO avoids it; length bias remains (7.17).
- 20/09: quadratic attention is behind "the KV-cache memory wall". The cache grows in line with length.
- 20/09: speculative decoding accepts "the longest correct prefix". With sampling, identical output needs the accept-or-reject rule.
- 20/09: vLLM "14 to 24×" without the baseline. The gain depends on what it is compared with.
- 20/09: constrained decoding makes extraction reliable. Valid is not correct (7.2).
- 20/09b: 95% a step gives 60% after 10 steps only if errors are independent and never repaired.
- 20/09: attention gives "the same result" for scrambled input. The outputs are scrambled too.
- 20/09 and 09b: advice to quote "real numbers" while offering typical ones. Readers quote only their own.

**Public cases told wrongly:**

- 33/11 Zillow: "Q3 2021: a $528M write-down". The company reported $304.4M for that quarter and $407.9M for the year.
- 33/11 Air Canada: called "precedent-setting". It is a small-claims tribunal decision. Quote the decision itself for the "separate legal entity" point.
- 32/01 says EU rules for general AI models applied "fully from 2 August 2026".

## 7. Facts to check

Open each page yourself and give the date. "Opened": loaded on 23 December 2026.

- Cloudflare outage; feature file doubled, limit of 200 features: blog.cloudflare.com/18-november-2025-outage/ (opened)
- Three serving bugs, 2025: anthropic.com/engineering/a-postmortem-of-three-recent-issues (opened)
- 466 interruptions, 419 unexpected, 54 days; GPU count: arxiv.org/abs/2407.21783, reliability section (opened; it gives 16,384 GPUs)
- Zillow write-down, staff cut of about 25%: sec.gov, 8-K of 2 November 2021 (`q32021991.htm`) and 10-K for 2021 (search result only; open them)
- Uber crash: ntsb.gov, HAR1903.pdf (loads; page numbers to find)
- *Moffatt v. Air Canada*, 2024 BCCRT 149: decisions.civilresolutionbc.ca (search result only; open it)
- Label that was not the goal: Obermeyer et al., *Science* 2019, doi 10.1126/science.aax2342 (page blocked; use an open copy)
- Two-stage recommendations: research.google, *Deep Neural Networks for YouTube Recommendations* (opened)
- Cascading failures; retries; slow tails: sre.google/sre-book/addressing-cascading-failures/; AWS Builders' Library; research.google/pubs/the-tail-at-scale/ (opened)
- Leaving the cloud: world.hey.com/dhh, 17 October 2024 (opened)
- Side-by-side comparison: github.com/github/scientist (opened)
- Decision records: adr.github.io (opened)
- Checkpoint interval: Young (1974) and Daly (2006): find a page that supports the formula
- Model names and claims in 20/09 (Qwen3.5, Kimi Linear, Nemotron 3), and any law or bank rule in the questions from 31/11b: check on the official page
- H100 speed and price, Qwen3-8B sizes: quote 7.26 exactly; recheck price if used as today's price

Salaries, vendor discounts, staffing rules of thumb and "typical" rates: leave out unless a primary source supports them.
