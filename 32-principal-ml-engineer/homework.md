# Homework: Module 32, Principal ML Engineer

One block per lesson. Read the lesson first, then do the task.

## 01. The Principal Delta: Scope, Judgment, and Operating Model

Lesson: [01_the_principal_delta.md](01_the_principal_delta.md)

Audit your own last month against the delta table, then write two documents.

**Step 1 — Data collection (90 min).** Go through your last four work weeks — calendar, merged PRs, documents authored, reviews given, decisions you influenced. Classify every significant block of time into the section 6 categories (deep work / prototyping+review / reviews / mentoring / planning / interrupts) and compute your actual percentages. Then, for each row of the delta table in section 2, write one honest sentence placing yourself: your *actual* scope (blast radius in engineer-years, not job title), horizon of the furthest-out thing you influenced, artifacts produced, coding ratio and — more important — coding *character* (features vs prototypes/critical-path), the ambiguity level of the problems as they arrived at your desk, the furthest team your influence reached, and any business number you could be held accountable for.

**Step 2 — Gap analysis (one page, strict).** Three sections: (a) the two or three rows where your gap to principal is largest, with the evidence; (b) the *root cause* per gap — distinguish "my role doesn't offer this scope" (an environment problem) from "the scope is available and I don't take it" (an operating-model problem); most people find at least one of each; (c) which anti-pattern from section 7 you are nearest to under stress — everyone has one; naming it is the point.

**Step 3 — 90-day plan (half page).** Three commitments, each mapping to a delta-table row, each with a concrete artifact and a date. Good: "By March 15, write and socialize a decision doc for the embedding-model upgrade currently being argued about in Slack" or "Take over design-review facilitation for the two teams adjacent to mine; five reviews by end of quarter." Bad: "get more strategic," "improve communication." One of the three must produce a written artifact that someone two teams away will read.

**You're done when:** the gap analysis fits on one page and every claim in it cites a specific artifact or calendar fact from the last month (no vibes); the 90-day plan's three commitments each name a deliverable, a date, and an audience beyond your own team; and you have shown the gap analysis to one person who will tell you the truth — your manager or a staff+ peer — and recorded where they disagreed with your self-assessment.

**Self-check questions:**

1. Of the decisions made around you last month, how many did you influence with a *written* artifact versus a meeting opinion? What does that ratio say about whether your influence survives your absence?
2. What fraction of your coding time was prototypes-that-de-risk-decisions or critical-path review, versus feature work a strong senior on your team could have done?
3. When did you last change your public position on a technical question because of evidence? If you can't recall one, is that calibration — or is it that you never state positions crisply enough to be wrong?
4. Which problem arrived at your desk this quarter *least* defined, and did you return a problem statement and recommendation, or a request for clearer requirements?
5. If you were promoted to principal on Monday, which specific anti-pattern from section 7 would claim you by June — and what standing structure (protected technical time, a review rotation, a writing cadence) would you install now to prevent it?

## 02. Technical Strategy: Writing the Document That Moves the Org

Lesson: [02_technical_strategy.md](02_technical_strategy.md)

Write a technical strategy for your own ML org. If you don't currently have one (or can't use real numbers publicly), use this fictional brief: *a 45-engineer ML org at a marketplace company — 3 product ML teams and a 4-person platform team; 14 production models; three serving paths (SageMaker, a homegrown gRPC stack, and a vendor LLM gateway at $85k/mo growing 12%/mo); evals exist only on the search team; last two quarters shipped one revenue-negative launch that took 5 weeks to detect; leadership is asking whether to build a fine-tuning capability or "keep renting intelligence."*

**Deliverable.** A strategy document following the section 5 template, maximum two pages plus appendices. Real (or defensibly estimated) numbers in the diagnosis — for the fictional brief, invent internally consistent ones and state assumptions. At least two guiding policies, each with an explicit forbids clause and a named tradeoff. A **"What we will NOT do"** section containing at least three items, at least one of which a real constituency in the org actively wants. Revisit triggers tied to your diagnosis's load-bearing assumptions. An asks section naming the decision-maker and the decision date.

**Then pressure-test it (this is half the exercise):** give the document to one colleague and ask them to attack the diagnosis only — is the constraint claim falsifiable, and did you bring evidence or anecdote? Separately, identify the person (real or in the fictional org) angriest about your NOT-do list and write their strongest objection in their voice, then either amend the strategy or add their dissent + a revisit trigger.

**You're done when:** the bottom line survives being read aloud in three sentences to someone with no context and they can state back what you're betting on and what it costs; every diagnosis claim is falsifiable (a skeptic could check it against a dashboard, codebase, or timeline); every policy forbids something specific; the NOT-do section would make at least one named person push back; and the asks could be approved or rejected in a single meeting without follow-up questions.

**Self-check questions:**

1. Cover your policies and show a colleague only your diagnosis: do they derive approximately your policies from it? If they derive different ones, is your diagnosis underspecified — or are your policies not actually connected to it?
2. Which sentence in your document will make a specific, named person push back? If you can't name the person, which section is fluff?
3. If your central diagnosis claim turned out to be 2× off (the toil estimate, the constraint, the growth rate), which policies survive? A strategy where everything hinges on one uncheckable number is a bet dressed as an analysis — did you state it as one?
4. What is the default outcome if nobody approves your strategy — did you write it down, and is it genuinely worse than your proposal, or is "do nothing" secretly competitive?
5. Look at your coherent actions: which existing work do they STOP? If the answer is none, where is the capacity coming from — and have you just written a wish list with a template?

## 03. ML Platform Architecture at Org Scale

Lesson: [03_ml_platform_architecture.md](03_ml_platform_architecture.md)

**Task.** Produce a platform architecture one-pager + interface contract table for this scenario:

> A 900-engineer e-commerce company. Five ML teams: Search (18 MLEs, mature, own Kubernetes cluster, half-built internal feature store they resent maintaining), Ads (10 MLEs, real-time bidding, latency-obsessed, deep-pocketed), Recommendations (8 MLEs, shares some features with Search via CSV handoffs), Trust & Safety (6 MLEs, image + text models, backlogged on GPU access), and a new GenAI team (4 MLEs, greenfield, building a shopping assistant). ML cloud spend $11M/year. Two prior platform attempts died: one from mandate-first backlash, one from building a metadata graph nobody used. The CTO wants a credible third attempt.

**Deliverable.** Max 2 pages: (1) toil inventory with your assumptions stated and quantified estimates; (2) a sequenced 4-quarter plan with a one-sentence justification per item *and* a "not building yet" list with reasons; (3) an interface contract table (≥4 interfaces, producer/consumer, contract, compat guarantee); (4) team topology choice with the failure mode you're guarding against and the guard; (5) five adoption metrics with quarterly targets.

**Acceptance criteria — you're done when:**

- Every platform component in your plan traces to a named team's quantified toil, and at least one plausible component appears on your "not building yet" list with a trigger condition for revisiting.
- Your plan explicitly handles Search's existing feature store (adopt/wrap/deprecate — any is defensible, but the reasoning and migration cost must be written down).
- The contract table would let a team adopt one interface without adopting the others.
- Your adoption metrics include at least one *health* metric (NPS, time-to-first-model) alongside coverage metrics — and none of them is "features shipped."
- A skeptical Search lead reading your one-pager could not say "this is mandate-first" or "this is attempt #2's metadata graph again."

**Self-check questions:**

1. Which interface did you make mandatory from day one, and what breaks — concretely — if a team ignores it? If nothing breaks, why is it mandatory?
2. Ads can afford to DIY everything. What does your platform offer them that DIY doesn't, and what happens to your platform if they opt out entirely?
3. Where did you place the GenAI team — paved road from day one, or deliberate off-road? What did that decision cost?
4. What in your plan would you cut if the platform team were halved? (If the answer is "migration support," reconsider — that's the piece that killed attempt #1.)
5. What evidence, two quarters in, would tell you your sequencing was wrong — and what's your cheapest reversal?

## 04. Training Infrastructure Mastery

Lesson: [04_training_infrastructure.md](04_training_infrastructure.md)

**Task.** Write a capacity plan + scheduling policy doc (max 3 pages) for this org:

> A 250-MLE company, fleet decision due next quarter. Roadmap: (a) 6 production models retraining daily (each retrain: 4 GPU-hours, must finish inside a 2-hour window between 02:00–04:00); (b) a recommendation-model program shipping quarterly (final run 8k GPU-hours on 64 GPUs, team estimates "2× overhead" but shipped 3.4× last quarter); (c) a new 30B continued-pretraining bet, one run: 2 × 10^23 FLOPs, team wants 512 H100s for a quarter, recipe is novel to them; (d) ~40 MLEs doing daily exploratory work, historically ~9k GPU-hours/month, growing ~10%/quarter. Current fleet: none — everything is on-demand cloud at $4.50/GPU-hr, last month's bill $610k. H100 quotes: reserved 1-yr $2.60/hr, spot averaging $1.90/hr with ~2 interruptions/day per 64-GPU slice.

**Deliverable:** (1) demand forecast in GPU-hours/month per workload with your experiment multipliers *stated and justified* (note the recs team's realized 3.4×, and price the pretraining bet's novelty per section 3); (2) the calendar check for the pretraining run — does it fit, and what does it displace?; (3) procurement mix (reserved/spot/on-demand split) with the utilization assumption behind each number and total $/month vs the current $610k; (4) a scheduling policy: preemption tiers with the daily-retrain SLA protected, quota/burst split, quota decay, interactive policy; (5) checkpoint cadence recommendation for the pretraining run using Young–Daly, with your assumed MTBF and checkpoint cost stated; (6) the approval mechanism — who may launch what without review, and where the threshold sits.

**Acceptance criteria — you're done when:**

- Every GPU-hour number in the forecast traces to shown arithmetic (FLOPs → hours at a stated MFU, or historical usage × stated growth), and the total demand includes an explicit experiment multiplier per program — not one blended fudge factor.
- The calendar check either fits the pretraining run into the fleet with named displacement costs, or explicitly recommends a separate short-term reservation/cloud burst for it — silence on this is a fail.
- Your procurement mix prices at least two scenarios (roadmap holds / pretraining bet cancelled) and the reserved tranche is sized to the *lower* one.
- The scheduling policy would survive this test: a Tier-2 sweep is running fleet-wide at 01:55 — walk through, step by step, how the 02:00 production retrains still make their window.
- The Young–Daly recommendation states its inputs (MTBF derivation from per-GPU failure assumptions, checkpoint write cost) so a reviewer can recompute it.

**Self-check questions:**

1. What experiment multiplier did you assign the pretraining bet, and what evidence would make you revise it upward mid-program — at what milestone, decided by whom?
2. If spot interruptions double, which workload moves off spot first, and what does that do to your blended $/month?
3. Your utilization assumption for the reserved tranche — what specific policy in your doc *causes* that number, rather than hopes for it?
4. The recs team says the approval threshold "slows them down." What data would you pull to decide whether they're right, and what would you change if they are?
5. Which single number in your plan are you least confident in, and what's the cheapest two-week experiment that would tighten it?

## 05. Inference & Serving Mastery

Lesson: [05_inference_and_serving.md](05_inference_and_serving.md)

**Task.** Produce a serving-portfolio inventory and consolidation proposal for the following org, as a 2–3 page decision doc plus a spreadsheet.

*MedScribe*, a 400-person clinical-documentation company: (a) an ASR model (custom Torch server, 4× A10G, 20 QPS peak, diurnal 6:1 peak:trough); (b) a medical-NER tagger (sklearn-era CRF on Flask, 30 QPS, CPU); (c) a note-summarization fine-tuned 13B (vLLM, 4× H100 dedicated, TTFT SLO 1.5 s, 8 QPS peak); (d) a coding-suggestion model (frontier API, $28k/month, 1 QPS, quality-critical); (e) two internal embedding services run by different teams (each 1× A10G, <5 QPS); (f) a batch re-summarization job that rents 8 H100s every night at 2 a.m. HIPAA applies: PHI cannot leave the compliance boundary, which currently rules out the frontier API for (d) — the team "scrubs" inputs with a regex script nobody has audited.

**Deliverables.**

1. The inventory table (estimate missing numbers; state every assumption with a sentence of justification).
2. A target two-tier architecture with hardware counts, utilization projections, and autoscaling signals per service.
3. A migration order with rationale per step, quality gates, and rollback story.
4. Projected $/month before/after and FTE/on-call impact.
5. One paragraph on the HIPAA question for (d): options (self-host on the GPU tier, a BAA-covered API, fix and audit the scrubber), your recommendation, and what evidence would change it.

**You're done when:** every model has a row with $/1k req computed; the proposal names the first migration and why it's first; every migration step has an explicit quality gate and rollback; the batch job (f) appears in your utilization plan (hint: it should be soaking your interactive tier's idle capacity, not renting its own fleet); and the doc's projected savings are arithmetic someone else can check, not vibes.

**Self-check questions.**

1. Which single row in your inventory has the highest $/1k requests, and is your first migration aimed at it? If not, what justifies the different order?
2. What utilization did you assume for the consolidated GPU tier, and what happens to your savings number if it comes in 20 points lower?
3. For the 13B summarizer, would FP8 quantization pass your quality gate on medical text? What slices would you check before believing the aggregate metric?
4. Your autoscaler for the ASR service — what signal does it scale on, and what is its cold-start time? Does the diurnal 6:1 ratio call for scheduled pre-scaling?
5. If the nightly batch job preempts interactive headroom and a 3 a.m. traffic spike hits, what breaks first, and does your design detect it before users do?

## 06. Data Strategy & Flywheels

Lesson: [06_data_strategy_and_flywheels.md](06_data_strategy_and_flywheels.md)

**Task.** Write the flywheel + labeling-ops design doc (3–4 pages) for the following product.

*Meetly*, a meeting-assistant product: transcribes sales calls, extracts action items, deal-risk signals, and CRM field updates (amount, stage, next step) for 40k companies; 1.2M meetings/month. Users can edit extracted action items and CRM updates in a review pane before syncing; today ~35% of CRM suggestions get edited and ~20% of action items get dismissed. Transcripts contain names, customer data, and occasionally payment details; contracts promise "your data is not used to improve the service" for the 15% of customers on the enterprise privacy tier. Extraction runs on a fine-tuned 8B model; the founders are debating whether the next $300k goes to labeling or to moving to a larger model.

**Deliverables.**

1. **Flywheel design:** the correction/outcome events you'd instrument (schemas), the outcome join (what ground truth exists for "deal-risk" and when it arrives), and safeguards against feedback poisoning and self-reinforcement.
2. **Labeling-ops plan:** sampling mix; in-house/vendor/model-assisted split with $/label math including QA overhead; golden-set construction; an IAA protocol for the genuinely ambiguous "deal-risk" label.
3. **Privacy architecture:** how the enterprise no-training tier is enforced end-to-end (not merely filtered at training time); retention and consent design for everyone else; PII tiers for transcripts.
4. **The data-vs-compute recommendation:** design the data-value-curve experiment that answers the founders' $300k question, including the specific result that would send the money to compute instead.

**You're done when:** every flywheel arrow in your diagram names the event schema or job that implements it, and its owner; your $/label math includes QA overhead and rework, not just sticker price; the deal-risk label has a written adjudication protocol (because two honest annotators will disagree); the no-training guarantee is enforced at data *capture* with the mechanism named; and the $300k recommendation is stated as a conditional on the curve experiment's outcome, with the experiment fully specified (subsets, frozen eval, cost, runtime).

**Self-check questions.**

1. Deal-risk has no immediate ground truth — the outcome arrives when the deal closes or dies, weeks later. How does your flywheel handle a 6–10 week outcome-join delay without training on stale proxies?
2. 35% of CRM suggestions get edited — but is an *unedited* suggestion a positive label, a lazy user, or an unreviewed sync? What instrumentation distinguishes the three?
3. What fraction of your proposed training set is model-labeled, and what is your verification budget as a percentage of equivalent full-human cost? If it's under 10%, defend it.
4. If the enterprise no-training tier grows from 15% to 60% of customers, what happens to your flywheel's growth rate — and does that change the moat story you'd tell the board?
5. Which slice of Meetly's data-value curve do you expect to be steep and which flat — and how does that prediction change your sampling mix before you've even run the experiment?

## 07b. Evaluation as an Org Discipline — Part 2 of 2: Launch Gates, Eval-Set Governance & A/B Subtleties

Lesson: [07b_evaluation_discipline.md](07b_evaluation_discipline.md)

**Task.** A company is about to launch **"PolicyPal"**: an LLM assistant that drafts responses to insurance-claim inquiries for human agents (2M inquiries/year, 300 agents, drafts accepted/edited/rejected by the agent; 12% of inquiries are regulated communications with legal wording requirements). The model is a fine-tuned 8B behind a RAG pipeline over policy documents. Current state: the team has a demo, a 40-example "vibes" test set, and a launch date in six weeks.

Produce two artifacts:

1. **An eval standard for this launch** (≤2 pages): the required rungs of the hierarchy and what each must show; golden-set design (size, stratification, sourcing, grading budget); judge design including human-agreement calibration plan and drift controls; the experiment design (primary metric — hint: draft-acceptance rate — MDE, power calculation with stated assumptions, duration, guardrails); the launch gate and rollback criteria; eval-set governance (versioning, sealed subset, re-sampling cadence).
2. **A completed eval card** for the launch, using the section 6 template, with plausible invented numbers — every field filled, every metric carrying an interval.

**You're done when:**
- The eval card has zero empty fields and zero numbers without a source or interval.
- Your power calculation is arithmetically checkable from stated assumptions (baseline acceptance rate, MDE, traffic) and yields the experiment duration.
- The regulated-communication slice appears explicitly in the golden set stratification, the guardrails, and the rollback triggers.
- A colleague can identify, from your standard alone, at which rung a hallucinated-policy-clause failure would be caught.

**Self-check questions:**
1. Which rung of the hierarchy catches a model that scores well on the golden set but produces subtly wrong deductible amounts on live long-tail policies — and what does that imply about your shadow-phase design?
2. Your judge agrees with humans at κ=0.55 on the "legal wording" dimension. What are your options, and which is cheapest?
3. Draft-acceptance rate can be gamed: how, and which guardrail catches it?
4. Eighteen months in, the team wants to remove 80 outdated examples from the golden set. What do you require before the number "acceptance-relevant quality +2% YoY" can appear on any dashboard afterward?
5. If agents' editing behavior feeds the next fine-tune, what feedback loop exists, and what logging do you mandate now to keep future bake-offs fair?

## 08b. Migrations & System Evolution — Part 2 of 2: Economics & Org Mechanics

Lesson: [08b_migrations.md](08b_migrations.md)

**Task.** Write the migration plan for the following system. "Lumen," a B2B SaaS company (4k enterprise customers, ~200 eng), scores **lead quality** for customers' sales teams with a 5-year-old system: a per-customer logistic-regression fleet (one model per customer, ~3 800 models) trained weekly on a cron box, scores written directly into the production Postgres of the CRM product, served by the CRM reading the column. The ML platform team has a modern stack: centralized training orchestration, a feature store, a scoring API, and a single multi-tenant gradient-boosted model that beats the per-customer fleet offline by +4.1 AUC points on 70% of customers (and *loses* on 11%, mostly the largest accounts with the most historical data). Known consumers: the CRM UI, a Zapier integration exposing the score field, customer-built reports on the Postgres column (unknown count), and the customer-success team's churn model, which uses lead-score volatility as a feature. Contractually, 40 enterprise customers have "model behavior change" notification clauses (30 days notice).

Deliverable: a migration plan document (2–4 pages) containing: (1) Phase 0 inventory approach including how you'll find customer-built consumers you cannot query-log; (2) slice sequencing with rationale — including what you do about the 11% of customers where the new model is *worse*; (3) shadow design with pre-registered parity gates (name the metrics and thresholds, per-slice); (4) canary design with automatic rollback triggers; (5) the deprecation plan for the Postgres column and the cron fleet, including the contractual-notice choreography; (6) economics — build cost, dual-running, payback, and your bankruptcy conditions; (7) the org mechanics — comms cadence, forcing functions, and what you need leadership to commit to in writing before you start.

**You're done when:**
- Every parity gate has a number, a slice, and a pre-registration rationale; none is decided "during shadow."
- The 11%-worse-off customers have an explicit disposition (hint: "migrate everyone anyway" and "keep the fleet forever" are both wrong; consider a per-customer champion gate, and price its permanent cost).
- The plan names at least one consumer class you will *deliberately break*, with the notice mechanism.
- The economics section states the dual-running monthly cost and the calendar month at which bankruptcy conditions trigger a go/no-go review.
- A reader can trace any single customer from "on the fleet" to "fleet deleted" through named phases with entry/exit criteria.

**Self-check questions:**
1. Why is "the new model wins offline by +4.1 AUC" insufficient evidence to begin canary, even with shadow parity gates green? (Two distinct reasons — one statistical, one from the consumer inventory.)
2. The churn model consumes lead-score *volatility*. The new model's scores are smoother. Is this a parity failure, an improvement, or a break — and who decides?
3. Scores are written into the product's Postgres. What does the strangler-fig "route by traffic slice" pattern mean when the interface is a database column, and what intermediate artifact do you introduce?
4. What rollback trigger protects a customer whose sales team sorts their entire pipeline by this score, and at what granularity must rollback operate?
5. If month 9 arrives with 60% of customers migrated and the two largest accounts refusing, which of your pre-written conditions fires, and what are the three options on the table?

## 09. Build-vs-Buy & Unit Economics

Lesson: [09_build_vs_buy_and_unit_economics.md](09_build_vs_buy_and_unit_economics.md)

**Task.** You are the principal at "Atlas Logistics" (900 employees, 140 engineers, 18 in ML). The support organization (120 agents, 1.4M tickets/yr, growing 25%/yr) runs an LLM ticket-drafting assistant on a frontier API: currently 60k requests/day at ~3 000 input + 400 output tokens/request, on a model priced at $2.50/1M input, $10/1M output, with prompt caching available (the 1 800-token system-prompt-plus-examples prefix is stable; observed cache hit rate 65%). The CTO asks: should Atlas keep the API, or fine-tune and self-host an 8B model for the drafting path? Constraints and facts to use: an internal PoC shows a fine-tuned 8B matches the frontier model on draft-acceptance rate for the top 6 ticket categories (74% of volume) but clearly loses on the long tail; Atlas has one strong infra engineer with GPU-serving experience and can hire (fully loaded $400k); reserved H100s available at $2.60/hr; assume a tuned 8B serves ~5 000 decode tok/s/GPU; the CISO would *prefer* ticket text stay in-VPC but has signed the current API DPA.

Produce: (1) a **full build-vs-buy analysis** using the section 5 TCO template — API-with-caching vs. self-host-the-top-6-categories-keep-API-for-the-tail (analyze the *portfolio* option, not a false binary), with 3-year math at 25%/yr volume growth, an explicit utilization calculation for the GPU fleet you'd need (peak-vs-average matters: assume peak = 2.5× average), fine-tuning program costs, and the ongoing eval/serving headcount; (2) a **sensitivity block** covering at minimum: growth 0% and 50%, API price cut of 40% (frontier prices have historically fallen — treat this as likely), acceptance-rate parity degrading on tail-shift, and the serving engineer quitting; (3) a **one-page CFO memo** per section 7, with revisit triggers.

**You're done when:**
- Every dollar figure traces to a stated assumption, and the API-side math correctly applies the cache formula (effective input cost, not list price).
- Your GPU fleet size comes from an arithmetic chain the reader can check: req/day → tok/s average → × peak factor → ÷ per-GPU throughput → utilization %, and the utilization number visibly drives the $/1M-token result.
- The portfolio option (self-host head, API tail) is costed as its own column, not described in prose.
- The memo fits one page, leads with the recommendation, and its risk section names the *strongest* argument against your recommendation honestly.
- At least three revisit triggers are wired to observable quantities.

**Self-check questions:**
1. At Atlas's current volume, what utilization does a minimum viable HA deployment (2 GPUs across zones) actually achieve, and what does that do to the $/1M-token figure versus the headline "5 000 tok/s at 80%" math?
2. A 40% API price cut arrives twelve months in. Which side of your analysis does it hit, does it flip your recommendation, and how did your revisit triggers anticipate it?
3. The 8B matches the frontier model *today*, on today's ticket mix. What Module 07 infrastructure must exist before — and after — cutover for that claim to stay trustworthy, and where did you book its cost?
4. The CISO's in-VPC preference is not a mandate. How does your framework price a preference (as opposed to a requirement), and what would convert it into a decision-flipping constraint?
5. If Atlas had 10× the ticket volume, which specific lines in your TCO change, which utilization threshold gets crossed, and at approximately what request volume is the true crossover for the drafting path?

## 10. Reliability Engineering for ML Systems

Lesson: [10_reliability_engineering.md](10_reliability_engineering.md)

**The system.** You inherit reliability for a delivery marketplace's ETA model: predicts courier arrival time for 900k orders/day across 40 cities; served real-time (p99 budget 120 ms); consumes a real-time features stream (courier GPS, restaurant prep-time estimates, traffic) and daily batch aggregates; retrained nightly on the trailing 30 days; downstream consumers include the customer app, courier dispatch, *and* the refunds system (auto-refund if delivery exceeds promise by 15+ min — an undeclared consumer discovered last quarter). Labels (actual arrival) arrive within the hour. Current monitoring: infra only.

**Deliverable.** One doc (2–3 pages) with three artifacts:

1. **SLO sheet** — all four families, with numeric targets, measurement windows, and page-vs-ticket routing for each. Freshness SLOs must cover both feature clocks and the nightly retrain. Since labels arrive fast here, decide (and defend) whether you still need canary metrics or can SLO on near-real-time accuracy directly — and what the refunds system implies for which quality metric you protect.
2. **Degradation ladder** — 4 rungs with explicit triggers, and an estimated per-hour cost of operating at each rung (state your assumptions; invented-but-consistent numbers are fine). Include the fail-open/fail-closed decision the refunds consumer forces, and who signs off on it.
3. **On-call playbook** for the top page: "ETA error (MAE, 1-hour window) breached 2× baseline." Steps must include incident-class diagnosis using the section-2 taxonomy, the retrain-vs-rollback decision rule applied to this system, and explicit stop-the-bleeding vs resolution phases.

**You're done when:** every SLO has an owner and a number; every alert in your sheet maps to a playbook or is explicitly a ticket; every ladder rung has a trigger, a quality/cost estimate, and a tested-by date; the playbook can be executed by an engineer who did not build the model; and the refunds system appears in at least two of the three artifacts.

**Self-check questions:**

1. Which of the five incident classes is your monitoring design *weakest* against, and what would that incident look like in this system? (Hint: what does nightly retraining on 30-day trailing data do when a city launches a promotions blitz?)
2. Your ETA labels arrive within an hour — so why might you still want a distribution-level canary in addition to direct accuracy monitoring? (Consider partial outages and Simpson's-paradox slicing across 40 cities.)
3. If the courier-GPS stream starts reporting stale positions that pass schema validation, which monitoring layer catches it, and how fast?
4. The nightly retrain fails silently for 6 nights. Which SLO fires, on which day, and what's the blast radius by then?
5. What error budget would you propose for this model's quality SLO, and what specifically freezes when it's exhausted?

## 11. The Production Failure Pattern Library

Lesson: [11_failure_pattern_library.md](11_failure_pattern_library.md)

**Deliverable 1 — two internal case studies.** Pick two patterns from this module. For each, write a one-page internal case study of a near-miss (or full incident) from your own experience — or, if you genuinely have none, a plausible one set in your current system. Required structure: *Context* (system, scale, stakes) → *What happened / almost happened* → *Root cause in this module's vocabulary* (name the pattern; if it spans two, say which dominates) → *Detection: what caught it, or what would have* → *The cost, estimated in dollars or user-harm, even if rough* → *The systemic prevention* (must pass Module 10's test: would it prevent at least two other plausible incidents?).

**Deliverable 2 — extend your team's design-review template.** Take your team's actual design-doc template (or the checklist above, if you have none) and add **3 questions** tailored to your domain's specific failure surface — not copies of the eleven, but instances of them made concrete. Example of the required specificity: not "consider distribution shift" but "our document-AI models: what happens when a customer onboards a template format outside the 14 in training — what routes it to review before extraction errors reach their ERP?"

**You're done when:** each case study names exactly one dominant pattern and defends the choice; each includes a cost estimate with stated assumptions; each prevention is systemic by the two-other-incidents test; your 3 template questions are specific enough that a new hire could answer them about your system with a day of investigation; and you have actually opened a PR (or the org's equivalent) adding them to the template — the exercise is not complete in a private doc.

**Self-check questions:**

1. Zillow and Tay are both "the world fought back" stories — what's the structural difference between regime change (Pattern 1) and adversarial feedback (Pattern 4), and why do they need different defenses?
2. Your team proposes removing the rule-based fraud layer because the ML model "covers it now." Which two patterns does this trigger, and what evidence would you demand?
3. Why is Pattern 6 (symptom patches) fundamentally an *organizational* failure rather than a technical one — and what standing mechanism converts patches back into roadmap items?
4. The AskNorth review found the proxy-label problem (Finding 4) in the *metric*, not the training label. Why does Pattern 2 apply to online success metrics just as much as to training targets?
5. Which of the eleven patterns is your current production system most exposed to right now — and what did answering that question just add to your on-call playbook?

## 12b. Governance, Model Risk & Responsible AI — Part 2 of 2: Documentation, Privacy & Velocity

Lesson: [12b_governance_and_model_risk.md](12b_governance_and_model_risk.md)

**Task.** You are the principal at "MedSupply", a healthcare-adjacent B2B marketplace (hospital procurement, 4,000 hospital customers, EU + US operations). Risk-tier the following portfolio and write the governance policy one-pager.

The portfolio: (1) a search-ranking model for the product catalog; (2) a dynamic pricing model that sets per-customer discounts; (3) an LLM assistant that answers clinicians' product questions, including compatibility and sterile-use questions; (4) a credit-limit model for hospital net-30 terms; (5) a demand-forecasting model for warehouse stocking; (6) a resume-screening model HR bought from a vendor for the EU sales org; (7) an anomaly detector flagging suspicious orders for manual review; (8) a fine-tuned extraction model that reads procurement contracts and feeds the pricing model.

**Deliverables.**

1. A tier assignment table: model, tier, one-sentence justification citing blast radius and (where applicable) the EU AI Act class. Note aggregation effects (which models feed which decision surfaces) and at least one case where a model's tier is raised by what it feeds.
2. A one-page governance policy: the tier definitions, what each tier requires (review, docs, monitoring, revalidation), how the process avoids becoming a bottleneck (approved-envelope rule, SLAs, self-serve tiers), and who signs what. Target: readable by your CTO in five minutes, executable by a team lead without asking you questions.

**Acceptance criteria — you're done when:**

- Every model has a tier and a justification that names the decision affected and its blast radius, not just the model type.
- At least one model is tiered higher than its "technical" riskiness suggests because of what it feeds or where it operates (hint: items 6 and 8 both have traps — one is Annex III high-risk regardless of vendor origin; one inherits the tier of the pricing decision it feeds).
- The policy one-pager fits on one page and specifies review SLAs in business days, named approver roles, and the envelope rule for retrains.
- The LLM assistant's tier discussion addresses the clinical-safety question explicitly (what happens if it answers a sterile-use question wrong?) rather than treating "it's just a chatbot" as an answer.

**Self-check questions.**

1. For the vendor resume screener: which EU AI Act class does it fall into, and does "we bought it, we didn't build it" change your obligations as the deployer?
2. The credit-limit model shows AIR of 0.77 for one demographic group (proxied via firmographics — but hospital ownership correlates with community demographics). ECOA applies to business credit too. What are your next three actions, in order?
3. Which of the eight models can share a single approved-envelope pipeline review, and which need per-change review? What property of the change, not the model, drives that line?
4. Your CEO asks: "Can't we just not collect any demographic data, so we can't be accused of using it?" Give the two-sentence answer that explains why this makes the company *less* safe.
5. A hospital exercises GDPR deletion for a departed employee whose interactions trained the LLM assistant's fine-tune. What is your effective deletion latency, and where is it documented?

## 13. Influence Without Authority & Org Design

Lesson: [13_influence_and_org_design.md](13_influence_and_org_design.md)

**The scenario.** You are the principal at a 400-engineer e-commerce company. Contentious decision on the table: consolidate three homegrown experimentation/A-B systems (owned by growth, search, and ads — each team's system built by its current tech lead) into one platform, because cross-team experiments currently take 6+ weeks of manual reconciliation and two recent launch decisions were made on statistically invalid cross-system comparisons. Ads' system is the most sophisticated but is coupled to their billing pipeline. Growth's tech lead was passed over for staff last cycle. Search's VP has publicly said "no infra projects this half." Finance wants the headline "faster experimentation" for the earnings narrative.

**Deliverable.** Two artifacts:

1. **The RFC** (2–3 pages) following Section 1's skeleton: context, problem with numbers (estimate the cost of 6-week reconciliation cycles and one bad launch decision; state your assumptions), proposal, two honestly-argued alternatives, costs, open questions, rollout with a lighthouse and a revisit trigger.
2. **The pre-wiring plan** (1 page): a stakeholder table in the worked example's format — every named party (three tech leads, search VP, finance, your own director), their want, their fear, the objection you predict verbatim, and your prepared response or concession for each; plus your socialization *sequence* with one sentence justifying the order.

**You're done when:**

- The RFC's alternatives section contains an argument for keeping three systems that its owner would recognize as fair.
- Every predicted objection in the pre-wiring plan has either a concession, a scope change, or an honest "this is the price, and here's why it's worth it" — no objection answered with adjectives.
- The rollout section names the lighthouse team and *why that team* in terms of signal value.
- There is a revisit trigger specific enough that a third party could adjudicate whether it fired.
- The passed-over tech lead appears in your plan with a role that is genuinely valuable, not a consolation title.

**Self-check questions:**

1. Whose fingerprints are on your RFC by the time it reaches the review meeting, and where exactly are they visible in the text?
2. If the search VP blocks anyway, what is your next move — and does it route through the VP's incentives or over their head? (One of these is recoverable.)
3. What did your plan pay the migrating teams, and who funds it? If the answer is "they absorb it for the org's good," which section of this module did you skip?
4. Which parts of your RFC would survive if the decision went the other way — i.e., did you write a document that informs the decision, or one that only argues for your preference?
5. Six months post-decision: what observable behavior (not sentiment) tells you the influence worked — and would your revisit trigger catch it if it didn't?

## 14. Technology Bets: Adopting the Future Without Betting the Farm

Lesson: [14_technology_bets.md](14_technology_bets.md)

**The scenario.** You are the new principal at "Lumafleet," a 250-engineer logistics-tech company: 25 MLEs across 5 teams (ETA prediction, dynamic pricing, document AI for customs paperwork, a support copilot, route optimization). Current estate: PyTorch training on a small owned A100 cluster (utilization ~45%), SageMaker serving for classic models, one team self-hosting a 8B model on vLLM, OpenAI API for the copilot, Airflow, Postgres + S3, no feature store, evals are per-team and ad hoc. Engineering leadership is simultaneously pushing "we should be agent-first" and "cut infra spend 20%."

**Deliverable.** A one-page technology radar plus one spike design:

1. **Place these 12 technologies** in adopt / trial / assess / hold *for Lumafleet specifically*, with 1–2 sentences of justification each that reference Lumafleet's actual situation (team size, workloads, the cost mandate): (1) agentic coding tools for MLEs; (2) a managed feature store; (3) long-context-instead-of-RAG for the copilot; (4) a vendor LLM-eval/observability platform; (5) fine-tuning + self-hosting small models for document AI; (6) Kubernetes for all ML serving; (7) an internal GPU scheduler/quota system; (8) LLM-as-judge eval harness (build); (9) a vector database as a new platform component; (10) speculative decoding / inference-optimization stack for the vLLM deployment; (11) multi-agent orchestration frameworks for the copilot; (12) a real-time streaming feature pipeline (Kafka/Flink) for dynamic pricing.
2. **Pick exactly one** assess-ring item and write its spike design: owner + skeptic, the claim being tested, the 2-week plan, and 3–4 pre-registered kill criteria with numbers.

**You're done when:**

- Every placement's justification names a Lumafleet fact (a team, a workload, a cost, the 20% mandate) — no placement justified by industry fashion alone.
- At least two items are in **hold** with the evidence that would reopen them stated as a measurable trigger.
- At least one placement explicitly resists a leadership push (agent-first or cost-cutting) with reasoning you could defend to that leader in their language (Module 13, Section 5).
- Your spike's kill criteria are numeric, pre-registered, and include at least one *non-quality* criterion (cost, latency, ops burden, or security).
- The radar fits on one page; the spike design on half a page. Length is not rigor.

**Self-check questions:**

1. What does your 70/20/10 split look like across the 12 placements — and if it's 40/30/30, what did the cost mandate think of that?
2. For your spike: if the enthusiast and the skeptic disagree about whether a kill criterion fired, is the criterion written precisely enough that the memo settles it?
3. Which of your adopt/trial placements carries the largest hidden exit cost, and where did you price it?
4. Which placement would you personally most enjoy being wrong about — and did that leak into where you put it?
5. A year from now, which two radar entries are most likely to have moved rings, and what evidence will have moved them?

## 14b. Operating Agent Fleets: When Your Production System Has a Mind of Its Own

Lesson: [14b_operating_agent_fleets.md](14b_operating_agent_fleets.md)

**The scenario.** You are the principal at "Lumafleet" (the same 250-engineer logistics company from Module 14): 25 MLEs, a document-AI team doing customs paperwork, a support copilot on the OpenAI API, route optimization, dynamic pricing. Leadership, fresh off "we should be agent-first," now wants three agents in production this quarter: (A) a **document-AI agent** that reads customs PDFs and *files declarations with the customs broker API*; (B) an **internal ops agent** that reads Slack/Jira and *opens, comments on, and closes engineering tickets*; (C) a **support copilot upgrade** that can *reschedule deliveries and issue shipping-credit refunds*. Finance has also flagged that LLM spend tripled last quarter with no attribution.

**Deliverable.** A one-page agent-fleet operating plan:

1. **Assign each of the three agents a per-action autonomy level** against blast radius, naming at least one action per agent that must be act-with-approval or read-only and why (reversibility × value, injection exposure).
2. **Write the unit-economics guardrails**: the cost-per-trajectory you'd measure, the step/spend ceiling per task, the per-engineer-month soft cap, and where model-tier routing and caching apply. Address the tripled-spend attribution problem directly.
3. **Pre-register kill criteria** for one of the three agents — numeric, including at least one non-quality criterion (cost, injection, unauthorized action).
4. **Name the owner and the eval gate** for promoting any of these agents to a higher autonomy tier.

**You're done when:**

- Every autonomy assignment names a concrete action and justifies it by reversibility × value or injection exposure — not by how good the demo was.
- At least one high-blast-radius action (filing a customs declaration, issuing a refund) is behind act-with-approval or a deterministic policy kernel, with a one-line reason a regulator would accept (Article 14).
- Your economics guardrails are *enforced ceilings*, not dashboards, and your answer to the attribution problem is per-agent/per-trajectory cost tracking, not "watch the bill."
- Your kill criteria are pre-registered and include a non-quality trigger.
- The plan fits on one page. Length is not rigor.

**Self-check questions:**

1. Which of your three agents reads the most untrusted content, and did its autonomy level get *narrowed* to account for injection — or did you grant it the autonomy its task convenience wanted?
2. If the ops agent enters a runaway loop closing and reopening the same ticket, what mechanically stops it — and is that mechanism a prompt instruction or a runtime cap?
3. Your cost-per-trajectory for the document-AI agent: how much of it is the quadratic step blowup, and what's your cache hit rate on the (large, stable) customs-form system prompt?
4. Finance asks "which agent caused the spend spike." Can your instrumentation answer per-agent, or only per-API-key?
5. A year from now, which of the three agents will have been *promoted* a tier and which *demoted* — and what eval evidence will have moved each?
