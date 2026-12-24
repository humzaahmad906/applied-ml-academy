# 5.45 How Much Evidence Is Enough?

"The new version is right on 99% of 2,000 test pictures. May it run alone on Monday?"

You ask to see the pictures. They come from 40 short films of the returns desk, 50 pictures from each. In three of the films a hand lies on the table. The new version made all its 20 mistakes in two of these three.

So is it a system that is right 99 times in 100, or one that fails when a hand is in the picture? Both are true, and only one of them helps you to decide about Monday.

By the end you will be able to:

- say how many independent cases a test really holds, and give its range by drawing groups
- turn an error rate into something that people feel, such as false alarms an hour
- plan a test for rare cases, and say what "no failure" proves
- decide how much simulated tries are worth
- write a release gate, and choose the next step on the way to everybody

**You need:** the bootstrap ([2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md)) and paired ranges ([7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)). From the robot tests of lesson [5.44](44-world-models-and-robots.md) you need one fact: twenty tries without an accident still fit a true accident rate of 14%. **Time:** about 2.5 hours.

The desk is invented, and its numbers are examples. The code is in [`code/evidence_lab.py`](../code/evidence_lab.py). `python code/evidence_lab.py hand` repeats the sums below.

## 1. 2,000 pictures are not 2,000 facts

If the pictures were independent, the 95% margin around 99% would be

$$
1.96\sqrt{\frac{0.99 \times 0.01}{2000}} = 0.44 \text{ points}
$$

But two pictures of one film show the same item, the same light and the same hand. If the version is wrong on one, it is likely to be wrong on the next.

*By hand.* Work with films instead. 38 films have a score of 1.00, and two have 0.80, because 10 of their 50 pictures are wrong. The mean is 0.99. The variance of the 40 film scores is

$$
\frac{38 \times 0.01^2 + 2 \times 0.19^2}{39} = 0.00195
$$

The standard error is $\sqrt{0.00195/40} = 0.0070$, so the margin is $1.96 \times 0.70 = 1.4$ points. **That is three times as wide.** To get the same margin, about 200 independent pictures would have been enough.

There is a formula for this. Let $m$ be the size of a group, and $\rho$ the **similarity** of the results in a group: 0 if the film tells you nothing, 1 if all results of a film are equal. Statisticians call $\rho$ the intraclass correlation, and the number that you divide by the [design effect](https://en.wikipedia.org/wiki/Design_effect):

$$
n_{\text{effective}} = \frac{n}{1 + (m - 1)\rho}
$$

Our films have $\rho = 0.18$, which looks harmless. Yet $2000 / (1 + 49 \times 0.18) = 204$. With long films, even a small similarity eats most of the pictures. More pictures *per film* hardly help. More films do.

In practice, skip the formula. **Draw whole films in the bootstrap, not pictures:**

```python
names, codes = np.unique(groups, return_inverse=True)
total, count = np.bincount(codes, weights=right), np.bincount(codes)
pick = rng.integers(len(names), size=(rounds, len(names)))      # films, with replacement
means = total[pick].sum(1) / count[pick].sum(1)
low, high = np.percentile(means, [2.5, 97.5])
```

What is a group? Ask: *what would have to be new for this to be a new fact?* It may be a film, a day, a shop, a camera, or a seed for a trained agent. If two answers fit, take the larger group. 40 films from one Tuesday are 40 facts about that Tuesday, and one about the shop.

And no range repairs the main problem here. All the trouble sits in three films with a hand. Two failures in three films fit a true rate from 21% to 94% (Wilson). About hands, this test says "bad, and we do not know how bad".

## 2. Count what people feel

A second number from the same report: "Only 0.1% of the pictures of an empty table get a name." The camera takes ten pictures a second.

$$
0.001 \times 10 \times 3600 = 36 \text{ false names an hour}
$$

That is a beep every 100 seconds, and by noon the sound is switched off. So report **events per hour**, and for the other side, missed events. Say what an event is: neighbouring pictures with the same mistake are one event, and one shorter than half a second may not count at all.

**The usual cure, and its trap.** "Only speak when at least 3 of 5 pictures agree." If mistakes were independent, the chance of 3 or more in 5 at a rate of 0.001 would be about $10 \times 0.001^3 = 10^{-8}$. That is one false alarm in 2,800 hours. Wrong. Mistakes come in rows. A shadow stays for a second. If the 36 pictures are really 4 or 5 rows of about 8 pictures each, then every row passes the rule, and you still have 4 or 5 alarms an hour.

So do not calculate what a filter will do. Run it over whole recordings and count the events. The filter also has a price: at ten pictures a second, 3 of 5 answers at least 0.2 seconds later. For a cart in front of a foot that may be too much.

## 3. Rare cases need their own test

Suppose the desk is normal 95% of the time, dark for 4%, and has a hand in the picture for 1%. A random sample of 600 independent situations holds about 6 with a hand. You learn nothing about hands from six.

Test 200 of each kind instead. Say you find 1%, 5% and 15% mistakes. For the total, weigh them with the shares of the real desk:

$$
0.95 \times 1\% + 0.04 \times 5\% + 0.01 \times 15\% = 1.3\%
$$

A plain average of the three would say 7%, for a desk that does not exist.

**Now the surprise.** For the *total*, the clever test is the worse one:

| 600 situations | Margin of the total | About hands |
|---|---|---|
| at random | 0.9 points | nothing |
| 200 of each kind | 1.3 points | 15%, margin about 5 points |

The total depends mostly on the normal cases, and we spent only 200 on them. So first decide which question you ask. "How much work does it save?" needs the random sample. "Does it do harm when a hand is there?" needs the separate one. A release usually asks both, so plan two tests and report two numbers.

## 4. What no failure proves

The cart made 60 trips past the foot of the stairs, and never fell. How safe is it?

Suppose the true rate of falls is $p$. The chance of no fall in $n$ independent trips is $(1 - p)^n$. We look for the $p$ at which this is still 5%:

$$
(1 - p)^n = 0.05 \quad\Rightarrow\quad p \approx \frac{3}{n}
$$

The 3 comes from $\ln 0.05 = -3.0$, and the result is known as the [rule of three](https://en.wikipedia.org/wiki/Rule_of_three_(statistics)). It is a good approximation from about 30 tries on. For 60 trips, the true rate may still be up to 5%, one fall in 20 trips.

| You want to say "less than" | Clean, independent tries |
|---|---|
| 1 in 20 | 60 |
| 1 in 100 | 300 |
| 1 in 1,000 | 3,000 |

If you change the software after trip 40, only the last 20 trips are about the present system.

The table shows why **you cannot drive a danger away**. In 2016, a [RAND study](https://www.rand.org/pubs/research_reports/RR1478.html) worked this out for self-driving cars. To show their safety by test drives alone would take hundreds of millions of miles, and sometimes hundreds of billions.

There are three ways out, and most systems need more than one:

- **Make the harm impossible.** The cart is light, slow, and has a bumper that cuts the power. Then the claim no longer rests on the network.
- **Keep a person at the point where it hurts.** This works only if the person has the time and the means to step in.
- **Go looking for trouble.** Test the dangerous situations on purpose, many times, where nobody gets hurt. That is usually a simulator.

## 5. A simulator and forty real tries

10,000 simulated trips, 96% good. How good is the cart on the real floor?

From the simulation alone you cannot know. So take 40 situations (start, goal, load, floor) and run each one in *both* worlds. In the real one, 35 are good, which is 87.5%. By themselves these 40 trips have a margin of 10 points.

Now use the pairs. For each situation, subtract the simulated result from the real one. The mean of these differences is what the simulator gets wrong, and we correct for it:

$$
\text{corrected} = \underbrace{\text{mean of 10,000 simulated}}_{\text{96\%}} + \underbrace{\text{mean of (real} - \text{simulated) over 40 pairs}}_{\text{the correction}}
$$

**Case A.** In the simulator, 39 of the 40 went well. The one that failed there also failed in reality, together with 4 others. The mean difference is $-4/40 = -10$ points, and the corrected rate is 86%. The four differences have a variance of $0.1 - 0.1^2 = 0.09$, so the margin is $1.96\sqrt{0.09/40} = 9$ points. The real trips alone gave 10. **10,000 simulated trips bought us almost nothing.**

**Case B.** In the simulator, 36 went well. The four that failed there also failed in reality, and one more did. The mean difference is $-1/40 = -2.5$ points, the corrected rate is 93.5%, and the margin is 5 points: half as wide.

Look at the simulator in case B. On these 40 it scored only 90%, against 96% overall. So the 40 situations were harder than usual, the simulator *knew* it, and the real 87.5% was too gloomy.

**A simulator is worth what it knows about *which* cases fail, not how pretty it is, and not how high its score is.** Case A's simulator is friendlier and useless.

One warning about case B. Its margin rests on a single pair that differs. One in 40 fits a true share of up to 13% (Wilson), so 5 points is too good to be true. The lab shows how often this simple range misses. With few differences, collect more pairs before you quote it.

The method is the one that lesson [10.15](../../10-mlops/intermediate/15-labels.md) uses for labels by a language model, in its section 6. In 2025 a group applied it to robot arms, with [ranges made for small samples](https://arxiv.org/abs/2510.04354). They report saving over 20 to 25% of the real tries. Useful, and far from "we can stop testing on the robot".

## 6. Many slices, one unlucky

You also look at slices: ten kinds of items, morning and evening, two cameras, and so on, 20 in all. Each gets a test that sounds the alarm in 5% of the cases when nothing has changed. The chance that at least one of 20 independent slices sounds it by luck is

$$
1 - 0.95^{20} = 64\%
$$

So "one slice got worse" is what you should *expect* from a version that is as good as the old one. If each such alarm stops a release, people learn to explain alarms away. The real one too.

**Name the few slices that can stop a release before you look at any result.** Two to five, chosen by harm: hands, the dark evening, the ramp. All others may only start an investigation. If one of them looks bad, collect *new* pictures of it and test again.

## 7. The gate

Now we can answer the question about Monday. A **gate** is a list of limits, written before the result is known. Here is one for our desk, after three more weeks of collecting.

| Claim | Evidence | Limit | Result, 95% range | |
|---|---|---|---|---|
| Right on what it answers alone | 1,800 answers, 12 days, drawn by day | at least 98.3% | 99.1% (98.6 to 99.5) | passes |
| Not worse than the old version | the same answers, paired, by day | at most 0.5 points lost | +0.3 (-0.1 to +0.7) | passes |
| Dark: wrong answers | 200 situations | at most 5% | 3 of 200, 1.5% (0.5 to 4.3) | passes |
| Hand in the picture: wrong answers | 60 situations | at most 10% | 4 of 60, 6.7% (2.6 to 15.9) | **undecided** |
| False names, empty table | 40 hours of recordings | at most 1 an hour | 12 events, 0.3 an hour (0.2 to 0.5) | passes |
| Time for a picture, slowest 5% | on the computer at the desk | at most 100 ms | 70 ms | passes |

The 98.3% was not chosen by taste. It is the requirement of lesson [5.35](35-from-request-to-system.md), from the cost of a wrong shelf.

**The rule: the bad end of the range must be inside the limit.** For hands, 6.7% looks fine, but the range reaches 15.9%. That is no failure. It is a missing answer, and a missing answer does not open the gate. If "undecided" counted as "passes", the surest way through would be to test less.

What now? Three honest ways:

1. Collect more hands. At the same rate of mistakes, it takes about 300 situations to bring the upper end down to 10%.
2. Change the system: if a hand is in the picture, it answers "not sure". The claim becomes "it notices the hand", which needs a test of its own.
3. Release with a person who confirms each answer, and count.

I would take the second. The hand is gone in two seconds, and waiting costs nothing. **The best answer to weak evidence is often a system that needs less of it.**

Three more lines belong under the table: what the system does when it does not know, who is called when it misbehaves, and who signs. A name, not a team. That person must have the right to say no, and must have been asked. As code in a pipeline, the gate is lesson [10.16](../../10-mlops/intermediate/16-the-model-gate.md).

### The way to everybody

A gate opens one step at a time.

![Six steps of evidence, from a test set to everybody, with what each one shows and what it cannot show](../images/evidence-ladder.svg)

**Replay** runs the whole program over recordings of old days, including the queue, the filter and the dark evenings. **Shadow** means that the new version runs beside the old one on live pictures, and its answers are only stored. For an agent, shadow is weaker: you see which move it *would* have chosen, but not where it would have led, because the old cart went another way. So agents need more from simulation, and then a slow, limited start with somebody at the button.

**Each step finds a kind of fault that the step before cannot contain.** A test set has no Monday morning in it. A shadow run has no person who begins to trust the machine and stops looking.

So before each step, write down how many independent cases it needs, and what sends you back. "Two weeks of shadow" is not a plan. "Shadow until we have seen 60 hands on at least ten days" is one. How the traffic is moved step by step is in lesson [9.23](../../09-cloud-kubernetes/intermediate/23-serving-on-kubernetes.md).

## 8. Write down what you did not test

No gate covers everything. Finish with a list of open questions, each with the sign that would show it in use:

| Not tested | It would show as | Who looks |
|---|---|---|
| wet items | more "not sure" on rainy days | the desk, each evening |
| the winter light after 16:00 | lower brightness, more "not sure" | an alarm on both |
| a repaired cart wheel | moves that end one cell to the side | the log of wanted and real cells |

On the day when something goes wrong, this is the first page that anybody needs. It also protects the person who signs: they decided with open eyes.

What to do with such signs once the system runs is the subject of lessons [10.24](../../10-mlops/intermediate/24-drift.md) to [10.28](../../10-mlops/intermediate/28-incidents.md).

## 9. The lab

**First experiment: does the range hold the truth?** The script invents a camera whose true score is 97%, and draws 1,000 test sets of 10, 40 and 160 films. A 95% range should contain the 97% in about 950 of the 1,000 sets. Before you run it, write down your guess for the range that treats pictures as independent. Does it get better with more films?

> Run it yourself: `python code/evidence_lab.py films`, then with `--similarity 0.001` and `--similarity 0.6`

| You see | It means |
|---|---|
| the plain range holds the truth far too rarely, also with 160 films | more data makes it narrower, not more honest |
| the group range falls short with 10 films, and comes close with 160 | the bootstrap knows only the films that it has. Ten may hold no bad one |
| both agree at a very small similarity | then pictures are nearly independent, and the simple way is fine |

**Second experiment: when does a simulator help?** 40 pairs, and three simulators that agree with reality a lot, a little or not at all.

> Run it yourself: `python code/evidence_lab.py sim`

Compare the margins first. Is the corrected one always smaller than that of the real trips alone? If it is wider, the simulator adds noise, and you should leave it out. Then look at how often each range holds the truth. A small margin that often misses is the trap of case B.

## 10. Where it breaks

**The test set grew.** Somebody added last month's failures to it. That is good for finding faults, but the score now belongs to a harder test and cannot be compared with the old one. Keep the old set fixed, and put the new cases into a second one.

**The limit moved.** The result was 97.9%, and in the meeting 98.3% became "about 98". If a limit was wrong, change it with a reason and a date, and test the next version against it.

**The slice was defined by the model.** "Pictures that the model finds hard" is a different set for each model. Define slices by the world: dark, hand, ramp.

**Nobody can say no.** The page names a person as a safeguard who was never asked, or who has two seconds to react. That is a decoration.

For machines near people there are also laws and standards. This lesson does not replace the experts who know them.

## Exercises

**1. By hand.** A test holds 1,200 pictures from 24 films, with a similarity of 0.5. How many independent pictures is it worth? What would 1,200 pictures from 240 films be worth? (Answer: 50 per film, $1 + 49 \times 0.5 = 25.5$, so 47. With 5 per film, $1 + 4 \times 0.5 = 3$, so 400.)

**2. By hand.** A detector is wrong in 0.02% of the pictures, at 15 pictures a second, for 8 hours a day. How many false alarms a day are there at most? (Answer: $0.0002 \times 15 \times 28{,}800 = 86$. Fewer if the mistakes come in rows, because a row is one alarm.)

**3. By hand.** 300 normal, 300 dark and 300 situations with a hand give 2, 12 and 30 mistakes. The shares are those of section 3. What is the total, and what stops the release? (Answer: $0.95 \times 0.67\% + 0.04 \times 4\% + 0.01 \times 10\% = 0.89\%$. The total looks fine. The 10% with a hand stops the release, if that slice was on the list before.)

**4. Judge it.** A simulator says that 99.9% of the trips are safe. None of its failures has ever happened in reality, and none of the real failures ever happened in it. What is it worth? (Answer: As evidence of safety, nothing, because it fails in the wrong places. It may still catch plain bugs before a real trip.)

**5. Harder.** The shadow run has had three good days, and a colleague wants to stop it. Which three numbers do you ask for? (Answer: How many independent situations it saw, how many of them were critical, such as hands or darkness, and what no failure allows you to say. With days as the unit, three clean days fit a true rate of bad days of up to 63%, since $0.37^3 = 5\%$.)

## Check yourself

<details>
<summary>Your test has 5,000 pictures from 5 shops. You want to claim something about all shops. What is n?</summary>

Close to 5. The pictures tell you a lot about these five shops, and very little about the sixth.
</details>

<details>
<summary>A version passes on the total and is undecided on a critical slice. Does the gate open?</summary>

No. Collect more cases of the slice, change the system so that it does not have to answer there, or keep a person in the loop.
</details>

<details>
<summary>Which simulator helps more: one with 96% success, or one with 90% that fails on the same trips as the real cart?</summary>

The second. The pairs then differ rarely, so the correction is small and certain.
</details>

<details>
<summary>What does a shadow run not tell you about an agent?</summary>

What would have happened after its own move. The old system acted, so the world went another way.
</details>

## Summary

- Count groups, not pictures. Draw whole films, days or shops in the bootstrap.
- Report what people feel: events per hour, for whole recordings, after the filter.
- Test rare and dangerous cases apart, and weigh them for the total. No failure in $n$ tries only means below about $3/n$.
- A simulator is worth what it knows about which cases fail. Measure that with pairs.
- Write limits and the few critical slices first. The bad end of the range must pass, and "undecided" keeps the gate shut.
- Go up one step at a time, and hand over a list of what was not tested.

**Next: [5.46 Final Project: The Returns Desk](46-final-project.md).** You can turn a request into a design, and a pile of tests into a decision. The final project asks for both, and then the camera or the cart changes while the system is running.

## Further reading

- Kalra and Paddock, [*Driving to Safety*](https://www.rand.org/pubs/research_reports/RR1478.html) (2016). Section 4 of this lesson, for cars. The page also links a revised version of December 2026.
- Badithela and others, [*Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators*](https://arxiv.org/abs/2510.04354) (2025). Section 5, done with care for small samples.
- Angelopoulos and others, [*Prediction-Powered Inference*](https://arxiv.org/abs/2301.09633) (2023). The method behind both.
