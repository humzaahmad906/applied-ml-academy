# Report: one business, two speeds

Fill in every line. Write "not done" where that is the truth.

## 1. Decision
- Do we run the live board? (yes / no / a count every few minutes instead)
- The person who acts on it, what they do, and within how many minutes:
- What would change my mind:

## 2. Definitions
| Table or number | One row is / it counts | Time used | Owner |
|---|---|---|---|
| `fct_orders` | | | |
| `fct_scans` | | | |
| `dim_customer` | | | |
| delivered parcels per hour | | | |

## 3. Contract
- Columns, and what happens when they change:
- Row rules, and where broken rows go:
- Rows set aside in this run, by rule:
- Who is told, and who repairs them:

## 4. The two paths
- Wait chosen, the month used to choose it, and why:
- Late share in the month I chose on / in the month I checked:
- Hours that differ, and scans late in total:
- Unexplained differences (must be 0):

## 5. Failure tests
| Stopped at | Really killed? | Same result after a second run? |
|---|---|---|
| | | |

- Break I made on purpose, and which test caught it:

## 6. Removing a customer
- Places that held them before:
- Places after:
- Orders and money in total, before and after:
- City totals that changed, and why:
- Copies this search cannot see (backups, exports, logs):

## 7. Rows for a model
- Rows checked by `future`, rows changed:
- Columns I left out because they were not known at order time:

## 8. Cost per month
| Design | Machines | Storage | People | Total |
|---|---|---|---|---|
| Nightly only | | | | |
| Nightly and a count every few minutes | | | | |
| Nightly and a stream | | | | |

- Where each price comes from, and the date I read it:

## 9. A stranger's rebuild
- Who tried, on what date, and where they got stuck:
