# 5.34 From a Vague Request to a System That Sees or Acts

A message from the head of the returns desk:

> We lose too much time here. Can AI look at the parcels? A demo next week would be great.

You could train a classifier tonight. On Friday it would name shirts, and nobody at the desk would be faster.

Here we turn the message into one page that somebody can approve or reject. On the way the camera loses to a cheaper tool, and then finds a better job.

By the end you will be able to:

- find the decision behind a request, and turn the cost of a mistake into a needed score
- say when a scanner, a fixed route or a search is enough
- check that a task can be seen, and that people agree on the answer
- judge a new method from its paper
- write a one-page design with a pass mark and a way out

**You need:** the [Intermediate](../intermediate/README.md) level, or the same experience. If something is new to you: a model behind a camera ([5.27](../intermediate/27-vision-in-use.md)), simulators and rewards ([5.32](../intermediate/32-environments-and-rewards.md)), thresholds ([4.11](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md)). **Time:** about 2 hours.

The shop is invented, and its numbers are examples. The code is in [`code/request_lab.py`](../code/request_lab.py). `python code/request_lab.py hand` repeats the sums below.

## 1. A request is not a decision

The desk gets about 200 pieces of clothing back a day. A person names the kind of each one, and a cart brings it to a shelf. A system is worth something only when somebody *does* something different because of it. So we visit the desk and ask eight questions.

| Ask | The desk says | What it does to the design |
|---|---|---|
| What happens with the answer? | "The item goes to the shelf of its kind." | ten answers are enough |
| Who acts on it? | "The cart, at once." | nobody checks it in between |
| How often a day? | "200 times." | small numbers, no big computer |
| What does each kind of mistake cost? | "We look for the item later. Five minutes." | a price for "wrong" |
| What do people do today, and how well? | "15 seconds each. We rarely get it wrong." | the system to beat |
| What may be filmed? | "The table. Not us, please." | where the camera points, what is stored |
| What happens when the system says nothing? | "Then I name it, as now." | "not sure" is cheap |
| Who can stop it? | "I can, if you give me a button." | a button, and work without the system |

The first five belong to every design (lesson [11.1](../../11-system-design/beginner/01-from-request-to-design.md)). The last three matter more once a machine has eyes or wheels: a camera at a desk also films the people who work there, so ask them, and whoever is responsible for privacy, *before* anything is mounted.

"We rarely get it wrong" is a guess. The sums below treat people as perfect. Measure them too.

## 2. From the cost of a mistake to a needed score

By hand, 200 items at 15 seconds take 50 minutes a day. The manager would like to save 30 of them. What must the program be able to do?

*By hand.* Suppose that it answers alone for 90% of the items and says "not sure" for the rest.

- The 20 questions cost $20 \times 15$ seconds = 5 minutes.
- 20 minutes of work may remain, so 15 are left for mistakes.
- One mistake costs 5 minutes. That allows 3 mistakes a day, in 180 answers.

$$
1 - \frac{3}{180} = 98.3\% \text{ right on what it answers alone}
$$

You might have said "95%" without the sum. At 95%, the 180 answers hold 9 mistakes, which cost 45 minutes. With the questions that makes 50, and the desk has gained nothing. **98.3% is a requirement. 95% was a feeling.**

> Run it yourself: `python code/request_lab.py table --target 30`

Look for two things. Below which share answered alone is the target impossible, however good the model is? And from which share on does more coverage hardly relax the needed score? There you can stop working on coverage.

### When the two mistakes have different prices

Suppose that an item with a hole is sold again because nobody noticed. That costs £20. To check one item fully takes 4 minutes, about £1.

When does it pay to follow an alarm? Let $p$ be the share of alarms that are right. A right alarm saves £20 after the check is paid, a wrong one wastes £1:

$$
p \times 20 > (1 - p) \times 1 \quad\Rightarrow\quad p > \tfrac{1}{21} = 4.8\%
$$

An alarm that is wrong nine times out of ten is still a good one here.

## 3. Do you need to see at all?

Pick up an item from the desk. There is a label on it, with a barcode. Suppose 95% of the items still have theirs, and a scan takes 2 seconds. We scan all 200, and name 10 by hand:

$$
200 \times 2\,\text{s} + 10 \times 15\,\text{s} = 400\,\text{s} + 150\,\text{s} \approx 9 \text{ minutes a day}
$$

The target was 20. **The scanner beats it with no model, no labels and hardly any mistakes.** So the honest answer to the message is: "Buy a scanner."

With the scanner in place, a perfect classifier could save only 2.5 minutes a day more, on the 10 items without a label. Always ask what a model adds *on top of* the cheap solution.

Is anything left for a camera? Ask what nobody does today because it takes too long. At this desk nobody checks for damage. That is the job in section 8.

### The ladder

| Step | Example at the desk | Go higher when |
|---|---|---|
| 1. A rule or a sensor | barcode, scale, a light beam that an item breaks | the thing cannot be measured directly |
| 2. A ready model, used as it is | CLIP with ten typed words ([7.22](../../07-llm-applications/intermediate/22-clip.md)), or a vision-language model ([7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md)) | it fails *your* test pictures, or is too slow, too dear or not allowed to see them |
| 3. A small model on frozen features | a linear layer on a pretrained network ([5.10](../beginner/10-transfer-learning.md)) | more labels no longer help it |
| 4. A tuned model | the same network, trained further on your pictures | you have a gap that is worth months |
| 5. Your own large training | pretraining on millions of your own pictures ([5.35](35-learning-without-labels.md)) | rarely: when your pictures look like nothing on the internet |

**Climb only when the step below fails a test that you wrote before.** Each step costs more to build, and more to keep alive: labels, retraining, somebody who understands it. You may skip a step if a sum shows that it cannot reach the pass mark.

## 4. The same question for the cart

If you come from vision, this is all you need here. The cart moves on a floor of cells. An agent can *learn* to drive by trying moves and collecting rewards, which is called reinforcement learning. It needs very many tries, so it usually learns in a simulator.

Does this cart have to learn? Five shelves and a floor that never changes are five routes. Somebody draws them in an afternoon.

| Option | You need | Wins when |
|---|---|---|
| Drawn routes | a pencil | few goals, and the floor hardly ever changes |
| Search or value iteration ([5.12](../beginner/12-values-and-bellman.md)) | a correct map, and known chances of a slip | the rules are known, and the map or the goals change |
| A controller | a target that can be measured | the task is "keep this speed" or "stay on this line" |
| Copying a person ([5.41](41-recorded-data-and-planning.md)) | recordings of somebody who does it well | easy to show, hard to describe |
| Reinforcement learning | a simulator or many cheap and safe tries, and a reward that means what you want | the rules are unknown, or too many to write down |

*By hand, with example days.* Drawing the routes takes half a day, and so does each change of the floor. A search takes 5 days to build, and a tenth of a day for each change of the map. After $c$ changes in a year, the two cost $0.5 + 0.5c$ and $5 + 0.1c$. They are equal at $c = 4.5/0.4 = 11.25$. So with one change a year, draw. With one every month, the search is just ahead.

> Run it yourself: `python code/request_lab.py routes --changes 12`

Learning has nothing to discover here: on a known map, value iteration finds the best way. What would change my mind is a cart that must push a pile of soft bags aside. Nobody can write down how a bag gives way.

Real systems mix the options. A search plans the way, a controller drives the wheels, and perhaps one difficult grip is learned. **Learn the smallest part that you cannot write.**

## 5. Can it be seen, and can people do it?

Now the damage idea. Two cheap tests come before any data collection.

**Test 1: pixels on the target.** Lesson [5.27](../intermediate/27-vision-in-use.md) does this sum for a button. Suppose the smallest hole that matters is 5 mm wide, and we want at least 12 pixels across it. (A rule of thumb for a first try.) Then one pixel may cover $5/12 = 0.42$ mm.

- One camera over a table of 1.6 m would need $1600 / 0.42 \approx 3{,}800$ pixels across.
- A camera close above one item, 0.5 m wide, needs $500 / 0.42 \approx 1{,}200$.

So the first decision is about a bracket and a lamp. And shrinking the 1,200 pixels to the usual 224 would leave about 2 pixels for the hole. The picture has to be cut into tiles.

The hole may also be on the back. **No network finds what the camera is not shown.** Somebody has to turn the item over, and those seconds belong in the sums.

For an agent the same test reads: does the observation hold what a good choice needs? A cart that cannot measure its battery cannot plan for it.

**Test 2: ten pictures, two people.** Take ten real pictures from the desk, not from the catalogue. Ask two people from the desk, separately: "Would you sell this again?" If they disagree on three, a model that always agrees with one of them is wrong three times for the other.

Ten pictures cannot measure agreement, but they start the talk that you need. Is a loose thread damage? A stain that washes out? The written answers are your label guide (lesson [10.15](../../10-mlops/intermediate/15-labels.md)).

## 6. Data: cheap, dear, and the test

| | Cheap | Dear |
|---|---|---|
| Vision | catalogue photos, public sets, pictures without labels, damage that you make yourself | labelled pictures from the real camera |
| Agent | a simulator, logs of the old system | real trips |
| Its fault | differs from reality in ways that you do not know yet | there is never enough |

**The test set comes first, and only from the dear side.** Its pictures come from the real desk, and from *other weeks* than the training data. Pictures of one Tuesday share the light and the box of forty identical coats.

**How large?** For the classifier of section 2, at most 1.67% of the answers may be wrong. Suppose that your model is really at 1%. To show it, the 95% margin must fit into the gap between the two:

$$
1.96\sqrt{\frac{0.01 \times 0.99}{n}} \le 0.0167 - 0.01 \quad\Rightarrow\quad n \approx 860
$$

And with exactly 860, luck decides: such a model would pass about half of the time. A strict requirement needs a large test, or a model that is clearly better than required.

**The price.** 2,000 labels at 10 seconds each are 5.6 hours. A second person who labels a tenth of them adds about half an hour, and tells you whether the first can be trusted.

**How to spend the rest.** Train on the cheap data. If the gap to dear data is large, buy dear examples for training in small portions, and stop when the curve is flat. Where the data lives and how long it is kept is a design of its own (lesson [3.35](../../03-data-engineering/advanced/35-from-request-to-data-design.md)).

## 7. A new paper, and two days

A colleague sends a link. A new method is 1.2 points better than the one that you want to use. Should the design change? Ask seven questions.

1. **Same data?** Or did the new method see more or larger pictures, or get a better pretrained start?
2. **Same effort for the old method?** Or was its number copied from an old paper?
3. **How many seeds**, and how far apart are they?
4. **Which slices?** A gain on average can hide a loss on small objects.
5. **What does it cost** per picture, in time and memory?
6. **Can you use it?** Are the weights there, and does the licence allow your purpose?
7. **Is your problem in their range?** Photos of 1,000 kinds of things say little about holes in wool.

On question 2, [*A Metric Learning Reality Check*](https://arxiv.org/abs/2003.08505) (2020) tested four years of claimed gains in one field, found flaws in the comparisons, and called the real progress minimal.

*By hand, for question 3.* Each method was trained with three seeds, and the scores of the seeds have a spread (standard deviation) of 0.9 points. The uncertainty of the *difference* of two means is

$$
0.9 \times \sqrt{\tfrac13 + \tfrac13} = 0.73 \text{ points}
$$

The gain of 1.2 is 1.6 times that. With many runs you would ask for about 2, and with only three on each side for about 2.8. So the paper has not shown that the method is better.

**If it still looks good, give it a box of time.** Two days, your data, your baseline with equal tuning, and a pass mark that you write down before you start: "at least 1 point better on our desk pictures, with a paired range above zero, and at most 40 ms each". Then stop, or go on. Write the result down when it fails too.

## 8. The one-page design

The scanner is ordered. This is the page for the damage idea. It has ten headings. The [Final Project](44-final-project.md) uses the same ones.

---

**Request and decision.** "Can AI look at the parcels?" Kinds are read by the scanner. New: for each item, the program says "check" or nothing. The person at the desk then checks the item fully, before it goes to the shelf.

**Numbers.** 200 items a day. Suppose 2% are damaged, so 4. Today nobody checks. This share is a guess, and we measure it first.

**Cost of each mistake.** A missed one costs £20. A false alarm costs £1. An alarm pays from 4.8% right.

**Do we need a model.** Checking everything: $4 \times 20 - 196 \times 1$, a loss of £116 a day. First rule to try: check what the customer called "faulty". We go on only if this finds fewer than half of the damaged items.

**What the camera or the agent gets.** One item, front and back, 0.5 m wide, 1,200 pixels across. A 5 mm hole has 12 pixels. No hands or faces are stored.

**Data: cheap, dear, test.** Cheap: 300 unsold items that we damage ourselves. Dear: 50 real items a day, drawn at random and fully checked. Weeks 3 to 5 for training, weeks 6 to 11 for the test: 1,500 items, about 30 damaged.

**Choice, runner-up and what would change my mind.** A small model on frozen features of tiles. Runner-up: the "faulty" rule alone. Above 4.8% damaged, checking everything pays, and we need neither.

**Test and pass mark.** At least 24 of 30 damaged items found (range from 63%), and at most 90 false alarms on 1,470 good ones, which is 12 a day. Result by kind of item.

**When it does not know.** Dark picture, folded item, no answer after 2 seconds: the item goes on as today, and is counted.

**First two weeks and the way out.** Count damage by hand on 500 items, for £500, and try the rule. No camera yet. The head of the desk can switch the program off, and work goes on as today.

---

**Is it worth it?** If the program finds 3 of the 4 and gives 12 false alarms, it earns $3 \times 20 - 12 \times 1 = 48$ pounds a day. Suppose that building it takes 20 days at £400. Then £8,000 come back after 167 working days. If the first two weeks show 1% damage in place of 2%, it earns only $1.5 \times 20 - 12 = 18$ pounds, and needs 444 days. This is why the count comes before the camera.

The name of a network is *not* on the page. The choice between two backbones can be undone in an afternoon.

**How the cart's page differs.** Three headings change most:

- *What the camera or the agent gets:* the cell, the goal shelf, the battery, four moves, and when a trip ends.
- *Data:* cheap is the simulator, dear are real trips, and the test holds trips past the places where a fall hurts.
- *When it does not know:* it stops and calls. Standing still costs minutes. Guessing may cost a foot.

> Run it yourself: `python code/request_lab.py design` writes an empty form to `runs/design.md`. Fill it in for an idea of your own, then run `python code/request_lab.py check`

The check looks for ten headings with some text, and for a number under *Numbers*, *Cost of each mistake* and *Test and pass mark*. It cannot tell whether the page is any good. For that, ask somebody who works at the desk what is wrong with it.

## 9. Say it to people

Expect three objections. Answer each one with a number from the page.

**"A bigger model will fix it."** "At 224 pixels the hole is 2 pixels wide, for any model. A closer camera makes it 12. Let us move the camera first."

**"We can label later."** "Without the count we do not know if 1% or 5% of the items are damaged. At 1% the camera needs almost two years to pay back. At 5% we should check everything and build nothing. The count costs £500, and the program £8,000."

**"The demo worked."** "It found ten holes that we picked. It said nothing about the 196 good items of a normal day, and each false alarm costs a pound."

You do not say that the idea is bad. You say which number would make it good. Then store the page where people find it in a year (lesson [11.25](../../11-system-design/advanced/25-decisions.md)), and compare it with buying a finished damage camera ([11.26](../../11-system-design/advanced/26-build-or-buy.md)).

## 10. Where it breaks

**The demo uses clean items.** Ten pressed shirts from the shelf, front up, in daylight. Take the next ten from real parcels.

**The camera is there before the talk.** People who find a lens above their hands one morning may cover it, or work around it.

**The page is never opened again.** The 2% was true in one week. Put a date on the page, and name the number that you will look at again.

## Exercises

**1. By hand.** In a shop for lamps, a missed fault costs £50 and a false alarm £2. From which precision on is an alarm worth it? About 1% of the lamps are faulty. Should somebody check every lamp? (Answer: $p > 2/52 = 3.8\%$. Checking all of them is like an alarm that is right in 1% of cases. That is below 3.8%, so no.)

**2. By hand.** The manager now wants to save 40 of the 50 minutes, and the program answers alone for 95%. How many mistakes are allowed? (Answer: 10 minutes may remain. The 10 questions cost 2.5, so 7.5 are left, which is 1.5 mistakes a day in 190 answers. That is 99.2% right.)

**3. Which step of the ladder?** (a) Is there an item on the table? (b) Which of ten kinds is it, without a barcode? (c) Is this line on the lining a fault or a pattern? (Answer: (a) A scale. (b) A ready model, then a small one on frozen features. (c) First ask two people whether they agree. Then try a ready large model on 50 pictures.)

**4. Ask first.** Write four questions about this request: "We want a robot that tidies the storeroom." (For example: Tidy for whom? What may it touch? What does a broken item cost? What does it do when a person stands in the way?)

**5. Harder.** Another shop has no barcodes and 3,000 items a day. The manager wants to save the same share of the time, 60%. Which lines of the sums change, and which do not? (Answer: The scanner falls away. Naming by hand takes 12.5 hours a day, so 7.5 hours should be saved and 5 may remain. With 90% answered alone, the 300 questions cost 75 minutes, and 225 are left: 45 mistakes in 2,700, or 98.3% right. *The needed score is the same.* What changed is what it is worth: hours instead of minutes, so a tuned model may pay now. And a second table may be the runner-up now.)

## Check yourself

<details>
<summary>Somebody asks for "95% accuracy". What do you ask back?</summary>

What a mistake costs, how many cases there are, and what happens with those where the program is not sure. The needed score follows from these, and it may be 98% or 5%.
</details>

<details>
<summary>A scanner solves 95% of the cases. How do you now judge a camera?</summary>

By what it adds on top of the scanner: at most the time for the other 5%, or a job that nobody does today.
</details>

## Summary

- Start with who does what with the answer. The cost of a mistake then gives the needed score.
- Try the cheapest thing that could work: a scanner, a drawn route, a search. Judge a model by what it adds on top.
- Check that the target has enough pixels and that two people agree, before you collect data.
- The test set comes first, from the real place and from another week. A strict requirement needs a large test.
- Read a paper with seven questions, and test it in a fixed box of time against your own baseline.
- Write one page with ten headings, a pass mark, and a person who may switch it off.

**Next: [5.35 Learning Without Labels](35-learning-without-labels.md).** Every plan on that page depended on labels, and labels cost money. We let a network learn from pictures that nobody has labelled. If you follow only the reinforcement learning path, go on with lesson 5.41.

## Further reading

- Google, [*Rules of Machine Learning*](https://developers.google.com/machine-learning/guides/rules-of-ml). Rules 1 to 3 fit this lesson.
- Musgrave, Belongie and Lim, [*A Metric Learning Reality Check*](https://arxiv.org/abs/2003.08505) (2020). How comparisons go wrong.
- Henderson and others, [*Deep Reinforcement Learning that Matters*](https://arxiv.org/abs/1709.06560) (2017). The same question for agents, and how much a seed can change.
