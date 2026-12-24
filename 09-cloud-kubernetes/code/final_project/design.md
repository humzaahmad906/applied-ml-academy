# Design: one model, two ways

Fill this in before you build anything, and commit it. At the end, answer the objections again. Do not change the first answers.

Date: ____  Written by: ____

## 1. The promise

| Question | Answer |
|---|---|
| Who uses the service, and when? | |
| Requests a second: average in busy hours, and peak | |
| Share of requests that must succeed, counted over which time | |
| So this many may fail in that time (show the sum) | |
| 95% of the answers come within | |
| What the clinic loses in one hour without the service | |
| What people do in that hour instead | |

## 2. Capacity

| Question | Way 1, paid per request | Way 2, Kubernetes |
|---|---|---|
| Requests a second for one copy (show the sum) | | |
| Copies in a busy hour, and in a quiet one | | |
| What is left when one zone fails | | |
| The first limit, in requests a second | | |
| Last day to order more, at three guesses for growth | | |

## 3. Cost

| | Way 1 | Way 2 |
|---|---|---|
| Formula, with units | | |
| Dollars a month | | |
| Busy hours at which it flips | | |
| Hours of work a month, and their price | | |

## 4. Who may do what

| Who | May | Must be refused (this is your test) |
|---|---|---|
| Person who develops | | |
| Person on call | | |
| Person who approves releases | | |
| Service account, way 1 | | |
| Service account, way 2 | | |
| Pipeline | | |

## 5. The next upgrade

| Question | Answer |
|---|---|
| Our version today, and the end of its support | |
| Path: control plane, nodes, add-ons | |
| Who does it, and when | |
| Stop if | |
| How we go back | |

## 6. A lost region

| Question | Answer |
|---|---|
| We may lose at most this much data | |
| We may be away for at most | |
| Which of the four patterns, and what it costs a month | |
| What this pattern really gives (add up the chain) | |

If you choose "we accept the loss", write that here, with the name of the person who signs it.

## 7. Five objections

Two or three sentences each. The second answer needs a number from your own run.

**1. "Put everything on the service that is paid per request. Why own a cluster?"**

- Now:
- At the end:

**2. "We will grow. Start with Kubernetes at once."**

- Now:
- At the end:

**3. "Drop the second zone. It halves the bill."**

- Now:
- At the end:

**4. "Next year ten times the traffic. What breaks first?"**

- Now:
- At the end:

**5. "The support for our version ends in March. Who does it, and what can go wrong?"**

- Now:
- At the end:
