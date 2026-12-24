# Run plan

> Copy this file, fill in every section before the first run, and commit it. Lines that start with > are hints; `python code/run_plan_lab.py form PATH` ignores them and names every section that is still empty. Lesson 6.32 fills in one example.

## Goal

> One sentence: what the model must do, for whom, and under which limit.

## Measure and pass marks

> The score that stands for the goal, a second score that must not get worse, and the pass mark of each, fixed now.

## What stays equal

> Everything held equal between the arms of each gate: tokens, parameters, FLOPs per token, tuning effort, evaluation tokens, code path (lesson 6.14).

## Options, and when each wins

> Every option, including doing nothing, each with one line "wins when ...".

## The choice, and why

> The option chosen, its size and tokens worked from the budget, and the reason the others lose here.

## The ladder of gates

> For each gate: size, arms, seeds, context, compute, the pass rule, and what happens if it fails.

## Budget

> Every part in units of C1 (one Project 1 run, 5.67e14 FLOPs), written like `1.0 C1`. The rows must add up to the Total.

| Part | Compute |
|---|---|
| Proxies | |
| Full run | |
| Reserve | |
| Total | |

## Risks

> Each risk with its first sign in the logs and what you will do.

## What would change the decision

> The results, from the gates or from outside, that would make you choose another option or stop.

## What this plan will not do

> What a reader might expect from it that it does not deliver.

## Five objections and answers

> The five strongest objections, each answered in two or three sentences with a number.
