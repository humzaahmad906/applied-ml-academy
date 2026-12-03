# Homework: Module 11, Data Engineer

One block per lesson. Read the lesson first, then do the task.

## 06g. Advanced Topics: Data Quality and Observability — A Hands-On Lab

Lesson: [06g-data-quality-lab.md](06g-data-quality-lab.md)

1. Take a Parquet extract with a deliberately corrupted column (inject nulls, an out-of-range value, and a renamed column). Write a GX Core 1.x suite that catches all three, run it via a Checkpoint, and implement both the fail-fast and the quarantine policy.
2. Rewrite the same three checks as SodaCL and as dbt-expectations tests. Note how many lines each takes and which you'd hand to an analyst.
3. Add a blocking Dagster asset check (or an Airflow circuit-breaker task) so the corrupted batch never materializes the downstream asset. Prove the downstream asset stays stale.
4. Take an ODCS contract's `quality` block and hand-compile it into a Soda checks file. Then wire `soda scan` into a GitHub Actions job so a PR that violates the contract fails CI.

---

## 07. The Data Architect Track — Part 1 of 4: Role, Mindset, and Foundational Frameworks

Lesson: [07-data-architect-track.md](07-data-architect-track.md)

Take a technical choice your team is currently debating (warehouse, orchestrator, table format, build-vs-buy on some component). Write a one-page ADR for it using the structure in Phase 3: Context, Decision, Alternatives Considered (with honest pros/cons), Consequences (including the negatives), and an Implementation Plan. Then place the decision on the reversibility/cost matrix from Phase 2 and check whether your team is spending proportionate energy on it — too much process on a Type 2 decision, or too little on a Type 1 one, is itself a useful finding.

## 07b. The Data Architect Track — Part 2 of 4: Build vs Buy, Migration, Cost, and Data Strategy

Lesson: [07b-data-architect-track.md](07b-data-architect-track.md)

Pick one system your team currently operates (a database, an orchestrator, a BI tool — anything with a license or hosting cost). Build the true-TCO comparison from Phase 6: your current "build/self-host" cost including engineer time, ops burden, and outage risk, versus the "buy" alternative's all-in annual cost. Score both against the ten dimensions in the build-vs-buy framework. State which you'd recommend and why — and name the one dimension that would flip your answer if its weight changed.

## 07c. The Data Architect Track — Part 3 of 4: Stakeholders, Documentation, Org Design, and Vendors

Lesson: [07c-data-architect-track.md](07c-data-architect-track.md)

Pick a real (or recent) stakeholder disagreement — a request you had to push back on, or a decision that needed executive buy-in. Write the one-page executive summary you would have sent, following the "communicating up" guidance in Phase 10: lead with the conclusion, use their vocabulary, quantify the trade-off in dollars or time, and state what you don't yet know. Then write the one paragraph of honest pushback you'd give the requester directly, using one of the four productive-disagreement patterns from Phase 10.

## 07d. The Data Architect Track — Part 4 of 4: Toolkit, Career Path, Failure Modes, and Interview Prep

Lesson: [07d-data-architect-track.md](07d-data-architect-track.md)

Pick a real architectural decision you or a project you've built is facing — a warehouse choice, an orchestrator, build-vs-buy on a catalog. Write a one-to-three-page ADR in the standard structure: context, decision, alternatives considered (with honest pros and cons for each), consequences (including the negatives you're accepting), and an implementation plan. Then place the decision on the reversibility/cost matrix and check whether the energy you spent matches where it lands. If you can hand the ADR to someone unfamiliar and have them understand *why* the decision was made, you've produced the core artifact of the role.

## 08. Use Cases and Mental Models: How Data Engineers and Data Architects Actually Think — Part 1 of 4: How to Read This Section, and Scenarios 1–2

Lesson: [08-use-cases-and-mental-models.md](08-use-cases-and-mental-models.md)

Before reading further scenarios, pick a real cost or performance complaint from your own work (or a job posting's "our data platform costs too much / is too slow" framing) and write your own version of Scenario 2's Step 1–2: what per-job or per-tenant cost attribution would you build first, and what are the top 3 candidate root causes you'd check before recommending any tool or platform change? Compare your answer to the scenario's diagnosis once you've written it down — don't peek first.

## 08b. Use Cases and Mental Models: How Data Engineers and Data Architects Actually Think — Part 2 of 4: Scenarios 3–5

Lesson: [08b-use-cases-and-mental-models.md](08b-use-cases-and-mental-models.md)

Pick one of Scenarios 3, 4, or 5 and write your own "Where They Diverge" table contrasting how an internal IC architect vs. a vendor SA would approach it — but for a domain you know personally (your company's industry, or one from a past job). What's the equivalent regulatory or organizational constraint that would reshape a generic "modern data stack" recommendation into something domain-specific?

## 08c. Use Cases and Mental Models: How Data Engineers and Data Architects Actually Think — Part 3 of 4: Scenarios 6–8

Lesson: [08c-use-cases-and-mental-models.md](08c-use-cases-and-mental-models.md)

Pick Scenario 6, 7, or 8 and write the one-paragraph interview-ready summary in your own words — then compress it further to two sentences a VP would actually sit through. Notice what you have to cut, and what's non-negotiable to keep (usually: the diagnosis, the phased fix, and the realistic timeline).

## 08d. Use Cases and Mental Models: How Data Engineers and Data Architects Actually Think — Part 4 of 4: Cross-Cutting Mental Models and Takeaways

Lesson: [08d-use-cases-and-mental-models.md](08d-use-cases-and-mental-models.md)

Pick any live decision or complaint in front of you right now — at work, on a personal project, anywhere data is involved. Run it through three of the ten cross-cutting mental models from this part: first "diagnose before architecting" (what would you need to know before proposing a fix?), then "who pays, who benefits" (are those the same party here?), then "reversibility-weighted decision energy" (how much process does this decision actually deserve?). Write two or three sentences per model. If a model doesn't apply cleanly, that's useful information too — note why.
