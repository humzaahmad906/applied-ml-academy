# Homework: Module 31, ML Systems Architect

One block per lesson. Read the lesson first, then do the task.

## 05. LLM Serving Systems — Part 1 of 2: Core Engine Ideas, Disaggregation, and Capacity Planning

Lesson: [05_llm_serving_systems.md](05_llm_serving_systems.md)

Pick a product you use that's backed by an LLM (a chat app, code assistant, or AI search feature). Using the capacity-planning method from section 6, work out on paper: (1) an estimate of peak requests/sec from its user base, (2) the resulting prefill vs. decode token throughput, (3) a rough GPU replica count to serve that load, and (4) which single cost lever — quantization, prefix caching, disaggregation, or cascading — would cut its cost the most given its workload shape (short chat vs. long-context vs. agentic). Write down every assumption; the estimate is only as trustworthy as the assumptions behind it.

## 13. End-to-End Case Studies — Part 1 of 2: Feed Ranking, Code-Completion Serving, and Production RAG

Lesson: [13_case_studies.md](13_case_studies.md)

Pick one of the three case studies above. Set a 20-minute timer and, from memory, sketch its current-state architecture diagram and name the naive architecture it replaced and the pain point behind each evolution step. Then reopen the case study: which steps did you skip or misorder? Those gaps are your study targets — repeat with a different case study from this part before moving on to part 2.

## 14. Domain Variations: Healthcare, Finance, Autonomous Systems & Manufacturing

Lesson: [14_domain_variations.md](14_domain_variations.md)

Pick one domain from this module and rewrite the real-time fraud mock (Mock 5 in the interview-playbook chapter) for that domain's constraints. In one page: name the specific regulation that gates deployment, the cost asymmetry that sets your decision threshold, the one feature-freshness or latency change the domain forces relative to the fraud baseline, and the single failure mode an interviewer is most likely to probe. Then defend your threshold and cascade choice against a curveball — "what changes if scale grows 10×?" or "what breaks when the regulator locks your model version?" — and write the two-sentence answer you'd give out loud.
