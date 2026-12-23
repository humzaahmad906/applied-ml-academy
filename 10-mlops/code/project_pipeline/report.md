# Pipeline report

## Setup

| | |
|---|---|
| Commit | |
| Machine, system, Python | |
| Date of the practice | |

## The drill

Tick a line only when you saw it happen.

| Command | What must happen | What happened | Pass? |
|---|---|---|---|
| `run --date 2011-06-06` | five steps run, version 1 is registered and judged against the baseline | | |
| the same command again | five steps skipped, no new version, no new move | | |
| `run --date 2011-07-04 --fault pence` | stops in `check`, no new version | | |
| the same with `no_customer` | stops in `check`, no new version | | |
| the same with `late_day` | stops in `check`, no new version | | |
| `run --date 2011-07-04 --spoil` | registered, not promoted, with reasons | | |
| `run --date 2011-07-04` | `load`, `check` and `features` are skipped, a version is registered | | |
| `undo --who ... --why ...` | the champion before is back | | |
| `run --date 2011-07-04` again | the undone version stays out | | |
| run stopped by hand during `train`, then started again | finishes, with one new version at most | | |

## The verdicts

| Run date | Version | Judged against | Log loss: old, new | Range of the difference | Passed? | First reason if not |
|---|---|---|---|---|---|---|
| 2011-06-06 | | baseline | | | | |
| 2011-07-04, spoiled | | | | | | |
| 2011-07-04 | | | | | | |
| 2011-09-05 (once, at the end) | | | | | | |

## In words

- Which model may make the first live list, and why? One sentence.
- One thing that this pipeline would let through:
- Who may undo a promotion, and how do they learn that they should?
