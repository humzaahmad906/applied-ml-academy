# 4.1 The Job: From a Question to a Decision

A small online shop, 18:00. The parcels of today are packed and wait at the door. Most of them will arrive on time. Some will be late, and then the customer phones: "Where is my parcel?"

The owner is tired of these calls and asks: "Can we know tonight which ones will be late, and write to those people first?"

Answering that is the job. In this lesson you do it once, from the question to the decision, with ten parcels and a pencil. The rest of the course makes each step stronger.

By the end you will be able to:

- turn a request into a sentence with a moment and an action
- find a rule in ten rows by hand, and say what "learning" means
- test a rule on rows it has not seen
- choose between plans with a price
- say what a data scientist and a machine learning engineer do, and how both jobs grow

**You need:** Python with lists ([lesson 1.5](../../01-python-software-engineering/beginner/05-collections.md)) and functions ([lesson 1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md)), and the [setup of this course](../README.md#setup). No mathematics and no pandas yet. **Time:** about 1 hour.

The code is in [`code/first_model_lab.py`](../code/first_model_lab.py). The shop, its parcels and its prices are invented.

![Five boxes in a row, from the question to the decision, and the person who acts under the last one](../images/question-to-decision.svg)

## 1. A question you can answer

"Which parcels will be late?" leaves out the most important part. What will the shop *do* with the answer? After some talk with the owner, we can finish this sentence:

> Every evening at 18:00, for each packed parcel, we decide whether to send a mail that says it may be late.

Now three things are fixed: **who acts** (the shop, with a mail), **when** (at 18:00, so whatever we use must be known by then) and **on what** (one parcel, not one customer or one day).

If nobody can finish the sentence, stop there. A perfect list that changes nothing is worth nothing.

## 2. The table

Here are ten parcels of last month:

| Parcel | Sent on | Distance in km | Late? |
|---|---|---|---|
| 1 | Monday | 120 | no |
| 2 | Tuesday | 640 | yes |
| 3 | Friday | 80 | no |
| 4 | Friday | 700 | yes |
| 5 | Wednesday | 310 | no |
| 6 | Thursday | 90 | no |
| 7 | Friday | 450 | yes |
| 8 | Monday | 560 | no |
| 9 | Tuesday | 200 | no |
| 10 | Friday | 520 | yes |

Three words come back in every lesson:

- A **row** is one case that we decide about, here one parcel.
- A **feature** is something we know about the case when we decide. We have two, the day and the distance.
- The **label** is what we want to know, here the last column. For the parcels at the door it is still empty.

Both features are known at 18:00. The shop's system also stores the hour of the last scan at the delivery centre. Tonight that hour does not exist yet. A column that arrives too late is called a leak, and [lesson 4.3](03-splits-and-leakage.md) shows how to catch one.

## 3. Before any rule: the sticky note

Put a sticky note on the door that says "never late". It is right for the six parcels that came on time and wrong for the four late ones. So it is right for **6 of 10**.

That is the number to beat. A simple method that you compare with is called a **baseline**, and [lesson 4.2](02-what-a-model-has-to-beat.md) is about choosing a good one.

## 4. Find a rule by hand

Look for a better rule yourself before you read on.

**The day.** Three of the four late parcels were sent on a Friday. So try this rule: "late if sent on a Friday". It is wrong twice. Parcel 3 left on a Friday and came on time. Parcel 2 left on a Tuesday and was late. That is **8 of 10**.

**The distance.** Far parcels seem to be late more often. Sort the parcels by distance:

| km | 80 | 90 | 120 | 200 | 310 | 450 | 520 | 560 | 640 | 700 |
|---|---|---|---|---|---|---|---|---|---|---|
| Late? | no | no | no | no | no | yes | yes | no | yes | yes |

The rule will be "late if the distance is over the cut". Where do we cut? Between two neighbours every cut gives the same answers, so we try only the middle of each of the nine gaps. Two examples:

- **Cut at 380**, the middle between 310 and 450. Only parcel 8 is on the wrong side: over the cut, but on time. That is **9 of 10**.
- **Cut at 600**, the middle between 560 and 640. Now the late parcels 7 and 10 are on the wrong side. That is 8 of 10.

If you try all nine, no cut makes fewer mistakes than 380.

This is what a machine does when it "learns". **It tries many rules on old rows, counts the mistakes, and keeps the rule with the fewest.** Later the rules become richer and the counting finer. The idea stays this one.

The rule that comes out is called a **model**. Finding it from old rows is called **training**.

In Python, the search is a few lines:

```python
def over(limit):
    """Make the rule 'late if the distance is over the limit'."""
    def rule(day, km):
        return km > limit
    return rule


def wrong(rows, rule):
    return [parcel for parcel, day, km, late in rows if rule(day, km) != late]


def cuts(rows):
    places = sorted({km for parcel, day, km, late in rows})
    return [(a + b) / 2 for a, b in zip(places, places[1:])]


def best_cut(rows):
    best, fewest = None, len(rows) + 1
    for cut in cuts(rows):
        mistakes = len(wrong(rows, over(cut)))
        if mistakes < fewest:
            best, fewest = cut, mistakes
    return best
```

- `over(380)` returns a new function. It takes a day and a distance, and answers `True` for "late". It never sees the label.
- `wrong` returns the numbers of the parcels where the rule and the truth differ.
- `cuts` gives the middle of each gap, and `best_cut` tries them all, as we did with the pencil.

## 5. Test it on parcels it has not seen

Our rule is right for 9 of 10 parcels. But we chose the cut *because* it fits these ten. That is like an exam after you have seen the answers. So we take five new parcels that played no part in the search. Cover the last three columns and apply the rules yourself first.

| Parcel | Sent on | km | Late? | Never | Friday | Over 380 km |
|---|---|---|---|---|---|---|
| 11 | Friday | 90 | no | right | wrong | right |
| 12 | Monday | 480 | yes | wrong | wrong | right |
| 13 | Wednesday | 610 | no | right | right | wrong |
| 14 | Friday | 650 | yes | wrong | right | right |
| 15 | Thursday | 150 | no | right | right | right |

Never late is right for 3 of 5, Friday for 3 of 5, and over 380 km for 4 of 5.

The Friday rule fell from 80% to 60%, level with the sticky note. The distance rule fell from 90% to 80%. **The rows that found a rule flatter it.** Only new rows give an honest score.

But five rows prove little. One parcel more or less moves the score by 20 points. In the lab we test on 1,000.

## 6. From a score to a decision

The owner wants fewer minutes on the phone, and not a high score. So what does each mistake cost?

- **A needless mail**, for a parcel that comes on time, worries a customer and brings a few replies. Say **1 minute** on average.
- **A late parcel without a mail** brings a phone call. Say **6 minutes**.

A mail that was needed counts as 0. We compare four plans on the five new parcels. One of them is new: send the mail to everybody.

| Plan | Needless mails | Late without a mail | Minutes |
|---|---|---|---|
| Over 380 km | 1 (parcel 13) | 0 | 1 |
| Mail everybody | 3 (11, 13, 15) | 0 | 3 |
| Friday | 1 (parcel 11) | 1 (parcel 12) | 1 + 6 = 7 |
| Never | 0 | 2 (12, 14) | 2 x 6 = 12 |

"Mail everybody" needs no table and no rule, and it costs only 3 minutes. It is right for only 2 of 5, and still beats two other plans, because a missed parcel costs so much more than a needless mail. **The plan to beat is "mail everybody", and not "never".**

Our model saves $3 - 1 = 2$ minutes on five parcels. Is it worth building?

- With 5 parcels a day, no. Two minutes a day do not pay for the work.
- With 5,000 parcels a day, perhaps. If the same share held, it would save $2 \times 1{,}000 = 2{,}000$ minutes a day, which is more than 33 hours. But that rests on five parcels, so a larger test comes first.

Other prices can change the order of the plans (exercise 2). [Lesson 4.11](11-scores-thresholds-rare-classes.md) finds the best cut from the prices directly.

## 7. The same with a library

At work a library does the search. Most of this course uses **scikit-learn**. Our rule is a **decision tree** with one question:

```python
from sklearn.tree import DecisionTreeClassifier

X = [[int(day == "Friday"), km] for parcel, day, km, late in SEEN]
y = [late for parcel, day, km, late in SEEN]
model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
answers = model.predict([[1, 90], [0, 480]])
```

`SEEN` is the list of our ten parcels. `X` holds the features: 1 for a Friday and 0 for any other day, because the library wants numbers, and then the distance. `y` holds the labels. `max_depth=1` allows one question only ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html), checked 24 December 2026).

`fit` searches both columns for the best question. On our ten parcels it must choose the distance and the cut 380, as we did, and the script stops with an error if it does not. It counts in a slightly different way, which [lesson 4.9](09-trees-and-forests.md) shows.

`predict` applies the rule to new parcels. Here it gets the features of parcels 11 and 12.

Almost every model in this course has these two words, `fit` and `predict`.

## 8. What this table cannot say

**Why a parcel is late.** The rule says that far parcels are late more often. It does not say that the distance is the reason. Perhaps all far parcels go through one slow delivery centre. To send mails we need no reason. To *repair* the lateness we do.

**Whether the mail helps.** We assumed that a warned customer does not call. Perhaps the mail itself makes some people call. No table of old parcels can tell us, because nobody got a mail. For that you send it to some customers, chosen by chance, and compare ([lesson 4.27](../intermediate/27-predicting-is-not-changing.md)).

## 9. Two jobs

Two job titles share this work. A **data scientist** finds out what is true and what to do about it. A **machine learning engineer** (ML engineer) makes sure that the model runs every day and stays right. For our shop:

| Step | Data scientist | ML engineer | Learn it in |
|---|---|---|---|
| Finish the sentence with the owner | yes | yes | 4.1, 4.2 |
| Build the table, find a first rule, test it | yes | yes | 4.3 to 4.13 |
| Find out what a late parcel costs | yes | | 4.11, 4.13 |
| Find out whether the mail helps | yes | | 4.27 to 4.30 |
| Have the list ready at 18:00 every day, from fresh data | | yes | course [10](../../10-mlops/README.md) |
| Notice when the rule stops being right | | yes | course [10](../../10-mlops/README.md) |

In a small team one person does both, so read what an advert asks for, and not only its title.

Three neighbours: a **data analyst** explains what happened, a **data engineer** makes sure that the tables arrive complete and on time, and a **software engineer** builds the shop itself.

## 10. How the jobs grow

These role descriptions were read on 24 December 2026.

**First, you answer a question that somebody else has framed.** The [UK government's description](https://understand-digital-data-roles-skills.service.gov.uk/role/data-scientist) expects a trainee data scientist to "prepare and manipulate data". Dropbox describes its [first ML engineer level](https://dropbox.github.io/dbx-career-framework/ic1_machine_learning_engineer.html) with "I work on ML models by adapting existing tutorials/guides for new purposes." This is Beginner: you get the table and the question.

**Then you frame it yourself.** At the [third level at Dropbox](https://dropbox.github.io/dbx-career-framework/ic3_machine_learning_engineer.html) you "translate a business problem into a spec". A [data scientist at GitLab](https://handbook.gitlab.com/job-description-library/marketing/enterprise-data/data-science/) builds models and also designs and evaluates experiments. This is Intermediate.

**As a senior, you choose what counts.** The [fourth level at Dropbox](https://dropbox.github.io/dbx-career-framework/ic4_machine_learning_engineer.html) says "I critique existing metrics and define new offline and online metrics". You also answer for causes and review the work of others. This is Advanced.

### An honest word on job adverts

We read 276 adverts for data scientists, ML engineers and applied scientists on 24 December 2026. 54 had no word such as Senior or Staff in the title. 39 of those gave a number of years, and the middle value was 3. Only 13 of the 276 were for juniors, and all of them were internships or early-career programmes.

The [UK government's list](https://understand-digital-data-roles-skills.service.gov.uk/role/machine-learning-engineer) has two levels of ML engineer, and the lower one is already called senior. You need experience from another role first. So Beginner is a start, and not a ticket to a job.

## 11. The lab

> Run it yourself: `python code/first_model_lab.py`

The script first checks every sum of this lesson. Then it makes up 2,000 parcels. Up to 400 km a parcel is late with a chance of 5 in 100, and above 400 km with 65 in 100. On Fridays, 15 in 100 are added. The rule is found on the first 1,000 parcels and tested on the other 1,000. You see the mistakes and minutes of four plans on both halves.

How to read it:

- **Is the cut near 400?** The search was never told this number. If it comes close, it found the pattern in the rows.
- **First half against second half.** With 1,000 rows, the found rule should be flattered much less than with ten.
- **Minutes on the second half, against "everybody".** This line decides. If the rule costs less there, it has earned its place. If not, mail everybody.

Now change the price. In `def main(needless=1, missed=6):` set `missed=1`. Before you run it, say which plan without a model will look better than before, "never" or "everybody".

## 12. How it goes wrong

- **The question has no action behind it.** Nobody has said what will be done with the list.
- **The rule uses something that is known only later.** It shines on old rows and cannot run at 18:00.
- **The test is too small**, or the score comes from the rows that found the rule.
- **Nobody named the cheapest plan without a model.** The report says "much better than doing nothing" and stops there.

## Exercises

**1. Apply the rules.** Three new parcels: Friday 300 km, Tuesday 390 km, Friday 850 km. What do the distance rule (over 380 km) and the Friday rule say?

<details>
<summary>Answer</summary>

Distance: not late, late, late. Friday: late, not late, late. They agree only on the third parcel.
</details>

**2. Other prices.** A needless mail now costs 3 minutes and a late parcel without a mail costs 4. Work out the four plans on the five new parcels.

<details>
<summary>Answer</summary>

- Over 380 km: one needless mail, so 3.
- Friday: one needless and one missed, so 3 + 4 = 7.
- Never: two missed, so 2 x 4 = 8.
- Everybody: three needless, so 3 x 3 = 9.

"Everybody" was second and is now last, only because of the prices.
</details>

**3. No mistakes at all.** A colleague adds the column "days until delivered", and the new rule is right for every old parcel. What do you say?

<details>
<summary>Answer</summary>

That number is known only after the delivery. At 18:00 the cell is empty, so the rule cannot run. The column nearly *is* the label.
</details>

**4. Who does it?** Data scientist, ML engineer or both? (a) Decide what counts as late. (b) Make sure that the list also exists on Sunday. (c) Test the rule on new parcels. (d) Find out whether the mails reduce the calls.

<details>
<summary>Answer</summary>

(a) The data scientist, together with the owner. (b) The ML engineer. (c) Both. (d) The data scientist.
</details>

**5. Harder.** Write the sentence from section 1 for a decision in your own life or work. Then name the plan without a model that you would have to beat.

<details>
<summary>One example</summary>

"Every morning at 7:30, for the trip to work, I decide whether to take an umbrella." If carrying one hardly bothers you, "always" is hard to beat.
</details>

## Check yourself

<details>
<summary>What does "training a model" mean, in one sentence?</summary>

Searching among many rules for the one that makes the fewest or the cheapest mistakes on old rows whose labels are known.
</details>

<details>
<summary>A rule is right for 95% of the parcels it was found in. What do you ask?</summary>

How often is it right on parcels that played no part in the search? How many were there? What does the simplest rule score on them?
</details>

<details>
<summary>Why did "mail everybody" beat the Friday rule, although it was right less often?</summary>

Its three mistakes are cheap ones, 1 minute each. The Friday rule makes only two, but one of them is a late parcel without a mail, which costs 6.
</details>

<details>
<summary>Who notices that the shop has a new delivery company and the rule no longer fits?</summary>

The ML engineer, who watches the running model. Finding out what the new pattern means is again work for the data scientist.
</details>

## Summary

- Start with a sentence: at this moment, for each of these cases, we decide this.
- A table has a row per case, features that are known in time, and a label.
- Learning means trying many rules on old rows and keeping the best one. Test it on rows that played no part.
- Choose with a price, and compare with the cheapest plan that needs no model.
- A data scientist finds out what is true and what to do. An ML engineer keeps the model running and right.

**Next: [4.2 What a Model Has to Beat](02-what-a-model-has-to-beat.md).** Our rule had to beat "never late". Often a single number on a sticky note is harder to beat than that. We find out which simple method your model has to beat, and why.

## Further reading

- UK government, [Data scientist](https://understand-digital-data-roles-skills.service.gov.uk/role/data-scientist). Six levels, from trainee to head.
- Dropbox, [Machine learning engineer, first level](https://dropbox.github.io/dbx-career-framework/ic1_machine_learning_engineer.html).
