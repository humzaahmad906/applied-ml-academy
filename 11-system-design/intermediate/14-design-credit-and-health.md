# 11.14 Design Case: a Credit Decision, and a Model in a Clinic

A person asks a lender for \$2,000 and is refused. They call and ask why. The team opens the system and finds one number: 0.31.

In a hospital, a model warns nurses of a dangerous infection. It scored well in the test. After a month, nurses close its warnings without reading them.

Both stories are made up. What they lack is not a better model, but the part around it: a reason, a sum about people's time, and a way to find out when the model is wrong.

By the end you will be able to:

- explain why a lender's own data hides its mistakes, and what it costs to find out
- turn a score into reasons that are true, and check them
- say which fairness checks are possible when refused people have no outcome
- work out how many alerts a ward gets for each patient it helps
- test a model at a new site, and say when "a person decides" protects somebody

**You need:** [lesson 11.13](13-design-fraud.md), [lesson 4.12](../../04-machine-learning/beginner/12-calibration.md) and [lesson 4.17](../../04-machine-learning/intermediate/17-explanations-and-fairness.md), which owns Shapley values and the definitions of fairness. **Time:** about 2 hours with the lab.

The code is [`code/credit_lab.py`](../code/credit_lab.py). The lender, the ward and their numbers are examples. This is not legal or medical advice.

## 1. Credit: the request

> "Our loan officers are slow. Build a model that decides on small loans."

| Question | Assumed answer |
|---|---|
| What is a good loan worth? | \$200 |
| What does an unpaid loan cost? | \$1,200, after what we get back |
| How many applications? | 500 a day |
| When do we know the truth? | After 12 months |
| Must we explain a refusal? | Yes, in writing |
| What data do we have? | Three years of loans that our officers **accepted** |

Five hundred a day is one request every three minutes, so one small machine and a spare can do it. The last three rows are the hard ones.

Let $p$ be the chance that the loan is not paid back. Accept when the gain is larger than the loss:

$$
200(1-p) > 1200p \quad\Rightarrow\quad p < \frac{200}{1400} = 14.3\%
$$

## 2. The people who are missing

In fraud, labels arrive late. Here, for refused people, they never arrive.

![Accepted people return as training rows, refused people do not](../images/missing-outcomes.svg)

Take 100 past applicants with an irregular income. The officers met them in person and saw something that the form does not ask for: whether they had savings.

| | People | Share that does not pay back | Officers accepted |
|---|---|---|---|
| Savings | 40 | 5% | all 40 |
| No savings | 60 | 30% | 10 |

The truth for the group is $(40 \times 0.05 + 60 \times 0.30)/100 = 20\%$. But our data holds only the 50 accepted people: $2 + 3 = 5$ unpaid loans, so **10%**.

The model has a column for irregular income and none for savings. It learns 10%, which is below our limit, and accepts all 100. Of those, 80 pay and 20 do not:

$$
80 \times 200 - 20 \times 1200 = -\$8{,}000
$$

The officers made $45 \times 200 - 5 \times 1200 = +\$3{,}000$ on the same people.

Every test on our own data will praise this model, because the test rows are accepted people too. **It learned who pays back among those that somebody had already checked.** Then we removed the check.

### Three repairs

**Fill in the refused.** Predict the missing outcomes with the model and train on them too. Here it says 10% for each refused person, so the new data says 10% again. For logistic regression this is exact: rows that lie on the model's own curve do not pull it anywhere.

Credit teams call this **reject inference**. A [study that included loans given at random](https://arxiv.org/abs/2407.13009) found that the gains are modest. Correcting the *test* for the missing people was more promising.

**Weight by the chance of being accepted.** This is the trick of [lesson 11.11](11-learning-from-clicks.md). If savings had been written down, we would know that people without savings were accepted with chance $10/60$. Each of the 10 then counts 6 times:

$$
\frac{40 \times 0.05 + 10 \times 6 \times 0.30}{40 + 60} = 20\%
$$

Correct, but only because we knew the column. If the reason for a decision is not in the data, no weight can bring it back. So the first job is not a model. **Make the officers record why they decide.**

**Pay for the answer.** Accept a small random share of the people we would refuse. This needs no assumption, but it has a price. For people near the limit, say with a 20% chance, one loan loses on average $0.2 \times 1200 - 0.8 \times 200 = \$80$. With 500 such loans the bill is \$40,000. The noise in the share is $\sqrt{0.2 \times 0.8/500} = 1.8$ points, so we could tell 20% from 14.3%.

An unpaid loan also harms the person who took it. So keep this **open door** near the limit, with small amounts and an end date, and let somebody outside the team approve it.

### What the old data can still tell you

For everyone the officers accepted, you know the outcome. So you can count what the model would have changed there: the unpaid loans it would have refused, and the good customers it would have lost. For people whom **only the model** accepts, you have no outcome. Count them, and give that number to whoever signs. At the start, send those cases to an officer, not to an automatic yes.

## 3. A refusal needs a reason

In the United States, a lender must send a decision within 30 days of a completed application. A refusal must give the specific main reasons, or tell the applicant how to get them. The rule says that "you did not reach a passing score" [is not enough](https://www.ecfr.gov/current/title-12/chapter-X/part-1002/section-1002.9) (text of 1 December 2026).

So the model must give reasons, often called **reason codes**.

### By hand

Suppose the model is a table of points, higher is better, and 110 points pass. Our applicant has 65. The [official comments](https://www.ecfr.gov/current/title-12/chapter-X/part-1002/appendix-Supplement%20I%20to%20Part%201002) to the rule describe a method: compare each factor with the average of people who just passed.

| Factor | Applicant | People who just passed | Gap |
|---|---|---|---|
| Payment history | 20 | 45 | **-25** |
| Debt compared with income | 10 | 30 | **-20** |
| Time in current job | 25 | 20 | +5 |
| Recent applications for credit | 10 | 15 | -5 |
| Total | 65 | 110 | -45 |

The gaps add up to the shortfall. The main reasons are payment history and debt.

For logistic regression the gap of a factor is its weight times (your value - reference value), in log-odds. For boosted trees, use the Shapley values of lesson 4.17, with the people who just passed as the background group.

### The reference changes the answer

The same comments allow another reference, the average of all applicants. Say those averages are 28, 35, 15 and 22. The gaps are now -8, -25, +10 and -12. Now debt comes first, recent applications second, and payment history third.

Neither list is a lie. For a person who asks what stood between them and a yes, the people who just passed are the natural comparison. Choose one, write it down, and do not switch.

### Four checks before a reason is sent

1. **Is it a factor the model used?** The reasons must relate to factors that were really scored, and no main reason may be left out. If no sentence on your form fits, write a new one.
2. **Did you add up columns that mean the same thing?** Three columns about late payments may share a gap of 25 as 9, 8 and 8. Each one then ranks below "debt", and the main reason disappears. Group first, then sort.
3. **Does the direction make sense?** From noise, a flexible model can learn that more income makes a person riskier. Forbid it in training: LightGBM has [`monotone_constraints`](https://lightgbm.readthedocs.io/en/latest/Parameters.html), with 1, -1 or 0 for each column.
4. **What do people read into it?** Our applicant may think: "I will repair my payment history and pass." Check by scoring again. With 45 points there, the total is 90, still a refusal. Only payment history *and* debt together reach $65 + 25 + 20 = 110$.

In 2025 the EU's highest court ruled that a person may ask how their data was used in an automated credit assessment. Handing over the algorithm is not enough. Saying how far different data would have changed the result [may be a suitable one](https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-02/cp250022en.pdf).

And if an officer takes part? The comments to the US rule separate two cases. The score passed and the officer refused: give the *officer's* reasons. The score fell into a band in the middle, and the officer refused after looking: the reasons must come from *both*, the score and the officer. We will use such a band in section 9, so officers must write their reasons down.

## 4. Is one group treated worse?

Lesson 4.17 defines the measures. Which ones can we compute here?

The person most harmed would have paid and was refused. So we would like to compare, for each group, the share of good payers who were accepted. **We cannot.** For refused people we do not know who would have paid. Here is what is left:

| Check | Possible? | What it can hide |
|---|---|---|
| Share accepted, by group | Yes | Groups may differ in real risk |
| Unpaid share among the accepted, by group | Yes, late | See below |
| Predicted against real, near the limit, by group | Yes, late | Needs many loans |
| Good payers refused, by group | Only with the open door | Few cases |

The second row is a trap. Group A has 700 accepted people: 350 with a risk of 2%, and 350 with 10%. Group B has 220: 196 with 2%, and 24 with 10%. Everybody passed the same limit of 14.3%.

- A: $(7 + 35)/700 = 6\%$ unpaid
- B: $(3.9 + 2.4)/220 = 2.9\%$ unpaid

It looks as if B had to be twice as good. But the limit was the same, and only the mix differs. So look near the limit. Take the people to whom the model gave 10% to 14%. If 12% of them do not pay in group A and 6% in group B, then the model overstates the risk of B, and refuses good customers from B. Give each share a range, as in [lesson 10.32](../../10-mlops/advanced/32-the-model-record.md).

**Deleting the group column repairs nothing by itself.** Postcode, first name or type of phone can stand in for it. And without the column you cannot check. In the United States, lenders [may mostly not ask](https://www.ecfr.gov/current/title-12/chapter-X/part-1002/section-1002.5) for race, religion or sex, with some exceptions, such as certain mortgage data or a formal test of the lender's own fairness. Settle with a lawyer, before you build, how you can check.

## 5. Clinic: the request

> "Warn us earlier when a patient on a normal ward develops sepsis."

Sepsis is a dangerous reaction of the body to an infection, and time matters. First ask what happens after an alert. A warning without an action only costs attention. Say that a nurse goes to the bed, measures again, and calls a doctor if needed. It takes 10 minutes.

## 6. The sum that decides

The hospital has 300 patients on these wards. On a given day 2% develop sepsis: 6 people. The model catches 80% of them, and raises a false alarm for 10% of the others.

- Right alerts: $6 \times 0.8 = 4.8$
- False alarms: $294 \times 0.1 = 29.4$
- Share that is right: $4.8 / 34.2 = 14\%$

So 6 of 7 alerts are wrong, and together the alerts cost $34.2 \times 10$ minutes, almost 6 hours of nursing a day. Is that too much? One more number decides.

**How many of the 4.8 did the staff already know about?** Say that 60% were already being treated. Then the model brings $4.8 \times 0.4 = 1.9$ new cases a day, and the ward handles $34.2/1.9 = 18$ alerts for each. Show the head nurse that number.

### A real one

In 2021 a [study at a US university hospital](https://doi.org/10.1001/jamainternmed.2021.2626) tested a sepsis model that hundreds of hospitals were using. There were 38,455 stays, with sepsis in 2,552. The model raised an alert in 6,971 stays, 18% of all, and missed 1,709 of the sepsis cases. Do the same sums:

- caught: $2{,}552 - 1{,}709 = 843$, or 33%
- share of alerts that were right: $843 / 6{,}971 = 12\%$
- patients with sepsis whom it found and who had *not* been given antibiotics in time: 183, so $6{,}971/183 = 38$ alerts for each

Its AUC there was 0.63. The authors call this substantially worse than the developer's own figure.

### Why the test looked better

**The answer was among the inputs.** If "antibiotics ordered" is a column, the model learns that a doctor already suspects an infection. Even "a blood test was made" says that somebody was worried. So score each patient only with facts from *before the first sign that staff acted*, and count only alerts that came earlier than that. This is the leak of [lesson 4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md).

**Treatment hides the outcome.** A patient who was treated early may never develop sepsis, and is labelled "healthy". It is the refused applicant again: *our own action decided which outcome we could see*.

## 7. A new site is a new test

Move the same model to a clinic where only 0.5% fall ill in a day. Suppose it is exactly as good as before.

- Right alerts: $300 \times 0.005 \times 0.8 = 1.2$
- False alarms: $298.5 \times 0.1 = 29.85$
- Share that is right: $1.2 / 31.05 = 3.9\%$

It fell from 14% to under 4%, and nothing in the model got worse. In practice units, devices and habits of writing things down change too.

So a new site needs its own **silent run**. The model scores live patients, nobody sees the result, and the team compares later. Check in order:

1. **Inputs.** Range and share of missing values for each column, against the training site. Wrong units can show up on the first day.
2. **Alerts a day,** against the limit that the ward has agreed to.
3. **Calibration and share caught,** also by age, sex and ward.

How long? The share caught rests on the ill patients only. For a range of plus or minus 10 points around 80% we need $n = 4 \times 0.8 \times 0.2 / 0.1^2 = 64$ cases. At 6 a day that is 11 days. At 1.5 a day it is 43 days.

A silent run shows whether the model *predicts*. It cannot show whether patients *do better*. For that you need a comparison in which some wards get the alerts later than others, in random order.

A [trial with 60,055 patients in five hospitals](https://doi.org/10.1001/jama.2024.25982) did this for a sepsis alert. Deaths in hospital within 90 days were lower with the alert (relative risk 0.85, range 0.77 to 0.93). Some harms went up, such as emergency calls for patients in collapse. The alert was no large model. It was built on a short score that a nurse can work out by hand.

So **Design A is a simple known score with a clear action, and Design B is the learned model.** B must beat A in the silent run, at the same number of alerts a day.

## 8. "A person makes the final decision"

People tend to follow a machine, above all when they are in a hurry. This is **automation bias**. A person is a safeguard only if four things are true:

- **Time.** An officer with 200 cases in a day of 480 minutes has 2.4 minutes for each.
- **Information the model did not have.** A phone call, a document, the patient's face. Somebody who looks at the same columns adds mostly noise.
- **Power.** They can say no without asking, and nobody counts it against them.
- **A test.** Mix in cases with a known wrong recommendation, and count how many are caught. In a clinic, only in training sessions, never with a live patient.

Watch how often people disagree with the model. Zero means that they have stopped looking.

In the credit case, send people only the band where they can change the result, for example 10% to 20%, plus everybody who asks for a second look.

## 9. The choice and the failure plan

**Credit:** a boosted tree model with fixed directions, calibrated, with grouped reasons, if it clearly beats the table of points. Officers for the band near the limit. A small, capped open door. **Clinic:** the simple score first, the model in a silent run beside it, then ward by ward.

| What fails | What people notice | What the system does | Who acts |
|---|---|---|---|
| Credit data source is down | "We will answer tomorrow" | Waits. Never fills in zero | On call, same day |
| No honest reason can be built | Nothing | No automatic refusal, goes to an officer | Model owner |
| Alerts stop arriving on a ward | **Nothing, and that is the danger** | A visible "not working" sign, back to the usual rounds | Ward and on call, now |

After a year, people rely on silence. So the system must say when it is silent because it is broken.

## 10. What the law asks

A map, read on 23 December 2026. Ask a lawyer for your country and your case.

| | United States | European Union |
|---|---|---|
| **Credit** | Specific main reasons for a refusal (section 3) | Judging whether a person is creditworthy is a [high-risk use](https://artificialintelligenceact.eu/annex/3/), except to detect fraud. Duties [from 2 December 2027](https://eur-lex.europa.eu/eli/reg/2026/1744/oj) |
| | The credit rule was changed in April 2026. It now says that its law [has no "effects test"](https://www.ecfr.gov/current/title-12/chapter-X/part-1002/section-1002.6): unequal results alone make no case under it. Treating people differently because of a protected trait is still forbidden. A [lawsuit against the change](https://bankingjournal.aba.com/2026/12/aba-files-amicus-brief-supporting-cfpbs-ecoa-final-rule-on-disparate-impact/) was open in December 2026, and state laws may differ | Under [Article 22 of the GDPR](https://gdpr-info.eu/art-22-gdpr/), people can often ask for a human and contest an automated decision |
| **Clinic** | FDA guidance of 29 January 2026 counts software that detects sepsis and raises an alarm [as a medical device](https://www.fda.gov/media/109618/download) | AI in a medical device that needs an outside check is [high-risk](https://artificialintelligenceact.eu/article/6/). Duties from 2 August 2028 |

For high-risk systems, the EU law asks for [human oversight](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-14) by people who know the system's limits and automation bias, and who can overrule and stop it.

The checks of section 4 are worth doing even where no law asks for them. A group whose risk you overstate is full of customers you lose.

## 11. The lab

> Run it yourself: `cd 11-system-design/code && python credit_lab.py reasons`

Prints the reasons of section 3 with both references, and what would have passed.

> Run it yourself: `python credit_lab.py refused`

Makes up applicants whose true chance is known. Officers accept people by the form *and* by something they see in person. Five models learn from what is left: accepted people only, accepted people with weights, refused people filled in with guesses, an open door for 5% of the refused, and everybody's outcome, which nobody has in real life. The score is the expected profit on 1,000 new applicants, over 10 seeds. "The old officers" are the baseline. Everything is computed with the officer's note recorded and without.

- **"Accepted only" against "everyone's outcome".** If they are close, nothing important was hidden and no repair is needed. Expect this with the note.
- **"Accepted only" against the old officers.** If the model is worse, it has learned from people whom somebody had already checked. That is section 2. Look for it without the note.
- **"Accepted, weighted".** Without the note, the weights can only use the form. If they do not help, that is why.
- **"Filled with guesses" against "accepted only".** They must be equal, for the reason in section 2. If not, there is a mistake in the code.
- **The open door.** Compare what it gains over "accepted only" with its price in the last line, for each 1,000 past applicants. Do this with and without the note: where nothing is hidden, there is nothing to buy.

> Run it yourself: `python credit_lab.py alerts`

Four rates of illness. At which would you refuse to switch it on?

## Exercises

**1. The hidden check.** Of 200 applicants, 80 were seen as reliable by an officer (4% do not pay) and 120 were not (25%). Officers accepted all 80, and 20 of the others. What does the data say, and what is the truth? Should a model without this column accept them all? (Answer: $3.2 + 5 = 8.2$ of 100, so 8.2%. The truth is $(3.2 + 30)/200 = 16.6\%$, above 14.3%. No.)

**2. Reasons.** An applicant has 40, 15, 5 and 20 points in the order of the table in section 3. Total, main reasons, and what would have passed? (Answer: 80. The gaps are -5, -15, -15 and +5, so debt and time in the job. Either one alone gives 95. Both give 110 and pass.)

**3. Alerts.** 500 patients, 1% ill, the model catches 70% with 4% false alarms, and staff already know half of what it catches. How many alerts for each new case? (Answer: $3.5 + 495 \times 0.04 = 23.3$ alerts, 1.75 new cases, so 13.)

**4. Find the fault.** "Our model is fair: among accepted loans, the unpaid share is 5% in both groups." (Answer: an average over the accepted says little about the limit, and nothing about good payers who were refused. Ask for predicted against real near the limit, and for the open door.)

## Check yourself

<details>
<summary>Why can a credit model look excellent on past loans and still lose money?</summary>

Past loans were chosen by somebody. If they used facts that are not in the data, the risky-looking people in it are the good ones among their kind. The model then accepts the others too.
</details>

## Summary

- Your own decisions choose which outcomes you see. Record the reasons for decisions, and pay for a few honest answers.
- A reason is a gap to a reference group. Fix the reference, group columns that mean the same, and score again before you promise anything.
- Without outcomes for refused people, some fairness numbers cannot be computed. Compare predicted and real near the limit.
- Count alerts for each *new* case, not the AUC. Then test silently at each site.
- A person in the loop needs time, new information, power and a test.

**Next: [11.15 Project 2: Design and Simulate a Recommender](15-project-recommender.md).** You design and simulate a recommender for a reading app, and then break it on purpose.

## Further reading

- Kozodoi and others, [*Fighting Sampling Bias*](https://arxiv.org/abs/2407.13009) (2024).
- Wong and others, [*External Validation of a Widely Implemented Proprietary Sepsis Prediction Model*](https://doi.org/10.1001/jamainternmed.2021.2626) (2021).
- Arabi and others, [*Electronic Sepsis Screening Among Patients Admitted to Hospital Wards*](https://doi.org/10.1001/jama.2024.25982) (2025).
