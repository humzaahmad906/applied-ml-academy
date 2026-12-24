# 5.1 The Job: Networks That See and Act

A parcel comes back to a clothes shop. Somebody opens it and puts the item on a table. A camera above the table takes a picture, a program says "ankle boot", and a small cart brings the boot to the shoe shelf.

The program is right 9 times out of 10. Is that good?

The manager of the shop asks a simpler question: does it save time? This lesson answers it with a pencil.

By the end you will be able to:

- work out how often a program must be right before it helps anybody
- say why "I am not sure" is a useful answer
- tell a task with right answers from a task with rewards
- say what three jobs in this field hand over, and how the work grows with experience
- choose your path through this course

**You need:** Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), and no maths beyond multiplication. This lesson trains nothing. **Time:** about 1 hour.

The code is in [`code/job_lab.py`](../code/job_lab.py). It needs only Python.

## 1. The sum before the program

We call this place the **returns desk**. We invented it for this course, so all its numbers are examples.

![A camera looks at a boot on a table, a program names it, and a cart brings it to the shoe shelf](../images/returns-desk.svg)

Suppose 200 items come back on a normal day. Each belongs to one of ten kinds: T-shirt, trousers, pullover, dress, coat, sandal, shirt, sneaker, bag or ankle boot.

**Without the program**, a person looks at each item and types its name. Suppose that takes 15 seconds:

200 x 15 seconds = 3000 seconds = **50 minutes a day**.

**With the program**, nobody types. But an item with a wrong name lands on the wrong shelf, and somebody has to search for it. Suppose that costs 5 minutes. The program is right on 90% of the items, so it is wrong on 10%:

200 x 0.10 = 20 wrong shelves, and 20 x 5 minutes = **100 minutes a day**.

A program that is right 9 times out of 10 costs the shop twice the time that it saves.

When does it begin to help? The person needs 50 minutes. Mistakes eat up 50 minutes when there are 50 / 5 = 10 of them. Ten mistakes in 200 items are 5%. So the program has to be right on **more than 95%** of the items. This point, where both ways cost the same, is called the **break-even**.

A shorter way to the same number: naming one item costs 15 seconds, and one mistake costs 300 seconds. 15 / 300 = 5%. The 200 items are not in this sum at all, so a larger shop needs a program that is just as good.

Nobody has written a program yet, and we already know which score it needs. The share of right answers is called the **accuracy**. It says little without the cost of a mistake.

## 2. Let it ask

Do we need a better program? Perhaps. But there is a cheaper trick: let it say "I am not sure".

Many programs of this kind also say how sure they are, as a number. So we can make a rule: if the number is high, the cart drives. If it is low, the program asks a person.

Suppose the program is sure about 80% of the items, and right on 98% of those:

- It answers 200 x 0.80 = 160 items alone. It is wrong on 160 x 0.02 = 3.2 of them, on average. That costs 3.2 x 5 = 16 minutes.
- It asks about the other 40 items. That costs 40 x 15 seconds = 10 minutes.

Together: **26 minutes a day**.

| Way of working | Minutes a day |
|---|---|
| A person names every item | 50 |
| The program names every item | 100 |
| The program names what it is sure about, and asks about the rest | 26 |

This can be the very same program as before. It is right on 156.8 of the 160 items. If it also had to answer the other 40, and got 23.2 of them right, that would make 180 out of 200, our 90%. The program did not get better. We stopped using its worst answers.

This works only if the program knows when it is unsure. How to test that is lesson [4.12](../../04-machine-learning/beginner/12-calibration.md), and how to choose the limit is lesson [4.11](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md). You build such a program in [Project 1](11-project-own-pictures.md).

## 3. What does guessing get?

Suppose somebody says: "My program is right on 30% of the items. With ten kinds, blind luck would give 10%."

Then you look at the day. 60 of the 200 items were trousers. A program that always says "trousers", without looking at any picture, is right on 60 / 200 = 30%.

The simplest method is called a **baseline**, and its score is the floor. A program that is not clearly above it has shown nothing yet. Lesson [4.2](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md) has the whole story.

So a score needs two neighbours: what guessing gets, and what the task needs. Here they are 30% and 95%.

## 4. The cart is another kind of problem

To teach the program its ten words, we collect pictures and write the right word next to each one. Such a word is called a **label**. The program guesses, we compare its guess with the label, and we correct it a little. That is learning from right answers.

The part that learns is a **neural network**: a long chain of simple sums, with numbers in it that training adjusts. You build one from nothing in the next lessons.

Now the cart. It stands at the desk, and it can move up, down, left or right. What is the label for "the cart is in the second row, first column"? Nobody can write it down with certainty. Whether a step was good often shows only many steps later, when the cart arrives or gets stuck.

So we give the cart points, not answers: one when it reaches the right shelf, nothing before. It tries, it collects points, and it does more of what led to them. This is called **reinforcement learning**. The part that chooses the moves is called the **agent**, and the points are called **rewards**. Lesson [5.12](12-values-and-bellman.md) starts with this idea.

The cart needs a sum of its own. In the picture the shoe shelf is 8 moves away. Suppose the floor is slippery, and one try in five does nothing: the wheels turn, and the cart stays where it is. How many tries does a trip take?

It changes from trip to trip. But on average 80% of the tries work. So 10 tries bring 10 x 0.8 = 8 moves on average. The other way round: 8 / 0.8 = **10 tries**.

## 5. Three jobs

To tell the three jobs of this field apart, ask what each person hands over:

| Job | Hands over | Lessons |
|---|---|---|
| **Deep learning engineer** | networks that train reliably, and the reason when one does not | 5.2 to 5.7, 5.15 to 5.21 |
| **Computer vision engineer** | decisions from pictures: what is there, where, and how sure are we | 5.8 to 5.11, 5.22 to 5.29, 5.36 to 5.41 |
| **Reinforcement learning or robot learning engineer** | agents that act, and the worlds in which they practise | 5.12 to 5.14, 5.30 to 5.34, 5.43 and 5.44 |

The borders are not fixed, and the first job is part of the other two. So in an advert, read the tasks and not only the title.

Here is an example of a week, invented like the desk, for somebody who looks after our program that names clothes:

- **Monday:** look at 50 mistakes from last week, one by one.
- **Tuesday:** repair wrong labels, and write down what the right label is when two items are in the picture.
- **Wednesday:** change one thing in the training, only one, and start it.
- **Thursday:** read the curves. Compare with the old version on the same test pictures.
- **Friday:** report what got better, what did not, and what to try next.

Most of this week is not training.

## 6. How the job grows

Two organisations describe their levels online: the software company Dropbox and the UK government (read on 24 December 2026).

**First you do defined tasks.** The [first level for machine learning engineers at Dropbox](https://dropbox.github.io/dbx-career-framework/ic1_machine_learning_engineer.html) says: "I execute on defined tasks and contribute to solving problems with defined solutions." Our **Beginner** level leads in this direction.

**Then you own a model, from the data to its use.** The [UK government's page](https://understand-digital-data-roles-skills.service.gov.uk/role/machine-learning-engineer) begins with the senior level. There you "check that models used in live products and services stay safe, secure and continue to work effectively". Our **Intermediate** level teaches the skills for this.

**Later you decide what to build, and what counts as proof.** The same UK level says "decide what model is most suitable for use in products and services". [Dropbox's staff level](https://dropbox.github.io/dbx-career-framework/ic5_staff_machine_learning_engineer.html) says "I set the multi-year, multi-team technical strategy". Our **Advanced** level practises such decisions.

## 7. Choose your path

Lessons 5.1 to 5.9 are for everybody. After that, take one path or both:

| You want to | In Beginner, read |
|---|---|
| work with pictures | 5.1 to 5.11 |
| build agents that act | 5.1 to 5.9, then 5.12 to 5.14 |
| go on to language models | 5.1 to 5.7, then [course 6](../../06-llms-from-scratch/README.md) |

Agents need lessons 5.8 and 5.9 too, because many robots see through a camera. The [course page](../README.md#paths) shows the same paths for the other two levels.

## 8. An honest word on job adverts

We read public adverts on 24 December 2026, most of them from US companies that build cars, robots or AI models. 76 had vision, perception, robots, planning or reinforcement learning in the title and no word such as Senior. 37 of these gave a number of years, and the middle value was 3. The junior titles we found were nearly all internships. Many adverts also ask for the language C++ or for a master's degree, and this course gives you neither.

This is one sample from one day. But Beginner is a start, and alone it is not enough for most of these jobs. Ways in are a software or machine learning job that has pictures in it, an internship, or a tool for the place where you already work.

We cannot promise you a job. But each path ends its level with a project that you can show and explain line by line.

## 9. The lab: your own numbers

> Run it yourself: `python code/job_lab.py` (from the folder `05-deep-learning-vision-rl/`)

All commands of this course start from that folder. If your computer does not know `python`, see [Set up once](../README.md#setup).

The script first checks the sums of this lesson, and stops with an `AssertionError` if one is wrong. This is the function behind the last row of the table in section 2:

```python
def minutes_with_questions(items, alone, right_alone, seconds, minutes_per_mistake):
    answered = items * alone
    return (minutes_with_camera(answered, right_alone, minutes_per_mistake)
            + minutes_by_hand(items - answered, seconds))
```

It puts the first two rows together: the program names a part of the items, and a person names the rest. Shares are numbers between 0 and 1, so 98% is `0.98`.

Then it prints a table. Compare it with the lesson, and try another shop:

> Run it yourself: `python code/job_lab.py --items 500 --minutes 2`

You can also change `--seconds`, `--right`, `--alone` and `--right-alone`. How to read the table:

- **The program needs more minutes than the person:** it is below the break-even. Either it gets better, or a mistake gets cheaper, or it asks more often.
- **"May ask" is the smallest number:** asking pays off with these numbers. Now lower `--right-alone` step by step, and find the point where it stops paying off.

The last lines are about the cart. The script plays 10,000 trips with random slips and counts the tries. The average should lie close to `moves / (1 - slip)`, but not exactly on it, because the slips are random.

## 10. Where it breaks

- **A score without the cost of a mistake.** "It is 90% right" sounds good, and costs our shop 50 minutes a day more than before.
- **A demo on ten chosen pictures.** They show that the program can work, not how often it does.
- **A program that may not say "I do not know".** Somebody puts a teapot on the table. It calls the teapot a bag, and the cart drives off.
- **Saved minutes without the new work.** Somebody must label pictures, clean the lens and add new kinds of items. Our sum left that out.

## Exercises

**1. By hand.** A shop gets 500 items a day. A person needs 15 seconds for each. A wrong shelf costs 2 minutes. What does the person need, and what is the break-even? (Answer: 500 x 15 = 7500 seconds = 125 minutes. That pays for 125 / 2 = 62.5 mistakes, which is 12.5% of 500. So more than 87.5% must be right.)

**2. Too brave.** Back to 200 items and 5 minutes for each mistake. A program answers alone for 90% of the items and is right on 95% of those. It asks about the rest, at 15 seconds each. Does it beat the person's 50 minutes? (Answer: no. It answers 180 items and gets 9 wrong, which is 45 minutes. It asks 20 questions, which is 5 minutes. Together 50, exactly the same.)

**3. The laziest program.** A shop gets 120 shoes, 50 bags and 30 coats back. What does a program score that never looks at the picture? (Answer: it always says "shoe" and is right on 120 / 200 = 60%.)

**4. Which job?** (a) An app that finds the edges of a paper document in a phone photo. (b) A robot arm in a warehouse that learns to pick up soft bags. (c) A training run that stops because its error is suddenly `nan`, "not a number". (Answer: (a) computer vision, (b) robot learning, (c) deep learning.)

**5. Harder.** The shop writes: "We want a program that is 99% right." Which question do you ask first? (Answer: 99% of which items, and what happens with the other 1%? On 200 items that is 2 mistakes a day. Two boots on the wrong shelf are cheap. Two lost diamond rings are not.)

## Check yourself

<details>
<summary>A program is right on 90% of the items. Which two numbers do you need before you call that good?</summary>

What guessing gets on the same items, and what the task needs. The second one comes from the cost of a mistake.
</details>

<details>
<summary>Why can the same program save more time when it answers fewer items?</summary>

It leaves out the items on which it is often wrong. A question costs far less than a mistake.
</details>

<details>
<summary>Why can you not write labels for the moves of the cart?</summary>

Whether a move was good often shows only many steps later. So the cart gets points for what it reaches, and has to find the good moves by trying.
</details>

<details>
<summary>How does the work change from a first job to a senior one?</summary>

First you do tasks that somebody else has defined. Then you own a model, from its data to its use. Later you decide what should be built and what counts as proof that it works.
</details>

## Summary

- Do the sum before you build. The cost of a mistake decides how good a program has to be.
- A program that may say "not sure" can save time where the same program without it loses time.
- Read every score between two others: what guessing gets, and what the task needs.
- Naming a picture is learning from right answers. Moving a cart is learning from rewards, which often come late.
- First you do defined tasks, then you own a model, then you decide what to build.

**Next: [5.2 One Neuron and What It Cannot Do](02-one-neuron.md).** Every camera in that shop needs a network that says "boot" or "bag". We start with the smallest one there is: a single neuron, and four examples that it can never learn.

## Further reading

- [Dropbox: IC1 Machine Learning Engineer](https://dropbox.github.io/dbx-career-framework/ic1_machine_learning_engineer.html). What one company expects at the first step.
- Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/). Its first step is to look at the data. Read it after lesson 5.7.
