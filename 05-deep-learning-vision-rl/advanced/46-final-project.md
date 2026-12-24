# 5.46 Final Project: The Returns Desk

The head of the returns desk writes again:

> The scanner is there and works. But since this month we also take back the clothes of a second shop, and those have no labels. What is left are the items without a label, and the way to the shelf: the old cart keeps falling off the ramp. You have a week. On Monday it has to run.

This is the last lesson of the course. You get the mail, a small budget, and a system that will change while it is running.

**You need:** [5.35](35-from-request-to-system.md) and [5.45](45-how-much-evidence.md) for everybody. For the vision door also [5.28](../intermediate/28-vision-in-use.md) and [5.36](36-learning-without-labels.md), for the agent door [5.33](../intermediate/33-environments-and-rewards.md) and [5.43](43-recorded-data-and-planning.md). **Time:** four to six days. No GPU and no paid service.

> **Status:** the code is in [`code/project_returns/`](../code/project_returns/). On 24 December 2026 the agent door was played from start to end. The vision door was played only with `--toy`, which draws simple shapes in place of clothes. With the real pictures it has not been run. The shop, the desk and all prices are invented. This lesson reports no results, because they belong in your report.

## 1. Two doors

You take **one** door. Both have the same shape: cheap data that differs from reality, a little dear data from the real desk, a decision, and a week in which something changes.

![One mail leads to a vision door and an agent door, and both lead through the same six stations](../images/two-doors.svg)

| | Vision door | Agent door |
|---|---|---|
| Job | name the items without a label, or say "not sure" | bring items to three shelves, past a ramp |
| Cheap | 55,000 catalogue pictures with names, and 4,000 pictures from the desk without names | a simulator with a dry floor, and about 2,000 logged moves of the old cart |
| Dear | 900 labels for desk pictures, for training **and** test | 60 real trips, for learning **and** test |
| In the week | up to 30 labels a day on top | up to 5 trips a day on top |
| Critical slice | shirts against T-shirts, and the evening from 16:00 | trips to shelf A, whose short way runs beside the ramp |
| Each run | a small network on a CPU. Time one epoch first | seconds |

**Which one?** Take the door of your path. With only two or three days, take the agent door, because nothing there needs training for hours. It needs no download. The vision door loads Fashion-MNIST once. Without a connection, add `--toy` to each command. That practises the decisions, not the training.

### What the desk told you

| Vision door | | Agent door | |
|---|---|---|---|
| Items without a label | 200 a day | Trips | 100 a day |
| A person names one item | 15 seconds | A person carries one load | 2 minutes |
| An item on the wrong shelf | 5 minutes to find | A cart on the ramp | 15 minutes: lift it, clean the clothes |
| "Not sure" | the person names it, 15 seconds | A cart that stops and calls | 4 minutes to fetch it |
| Staff at the desk | one person, not always there | One move | 10 seconds |

The rest you must assume. Write it down.

### The files

| File | What it is |
|---|---|
| [`desk.py`](../code/project_returns/desk.py) | all commands. You may read it |
| [`design.md`](../code/project_returns/design.md), [`report.md`](../code/project_returns/report.md), [`incident.md`](../code/project_returns/incident.md) | three forms. The first command copies them to `runs/returns/` |
| `my_system.py` | **you write it**, in the same folder as `desk.py` |
| `camera.py`, `floor.py` | the true camera and the true floor. **Do not open them before the last station** |

Nobody checks whether you look. A real desk has no such file.

`runs/returns/ledger.json` is the book of the project. Each purchase, each look at the gate and your decision go into it, with the time and your reason.

## 2. Station 1: the design

> Run it yourself: `python code/project_returns/desk.py design --door agent`, or `--door vision`

It writes two things for you to fill in. `design.md` has the ten headings of lesson 5.35. `limits.json` holds the lines of the gate, each without a number. A share is written as a part of 1, so 95% is `0.95`.

**The desk sells you nothing before both are complete.** Run the same command again to see what is missing. The first purchase, or the first look at the gate, fixes the date of the design and copies your limits. If you change the numbers in `limits.json` later, the gate still uses the old ones.

**The limits come from costs, not from taste.** Section 2 of lesson 5.35 does the sum for the classifier. For the cart, do the same with the table above. Here is the start, with numbers that are only an example: suppose 2 of 100 trips end on the ramp, and 3 stop and call. They cost $2 \times 15 + 3 \times 4 = 42$ minutes a day. Without a cart, the desk spends 200. So this cart would be worth something. How many falls may there be before you would rather carry the clothes yourself? And is time the only thing that a fall costs?

**The budget must be able to show what you promise.** Suppose you use 400 of the 900 labels for the test, the program answers 90% of the items, and 97% of these answers are right. Then the margin is

$$
1.96\sqrt{\frac{0.97 \times 0.03}{360}} = 1.8 \text{ points}
$$

if all pictures were independent, and more if they are not. A limit of 96% would stay undecided. For the cart, use the rule of three from lesson 5.45: what do 60 trips without a fall allow you to say? If your limit cannot be shown with your budget, say so on the page, and write what you will do about it.

**One route, one runner-up, one fact that would swap them.** Read section 4 first, then choose.

## 3. Station 2: the floor

Never judge a system without something to compare it with. You need **two baselines, and one of them must not learn anything**.

- *Vision.* Naming everything by hand costs a known number of minutes. That is the first. The second is a network that has seen only the catalogue.
- *Agent.* The first is the old cart. Its log is free: `old_trips.csv` and `old_moves.csv` in `runs/returns/`. How many of its trips to each shelf arrived? The second is a plan of your choice, for example a route that you draw with a pencil.

A first `my_system.py` is short. This one is the agent door, with the best plan for a dry floor:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from desk import Floor
from grid_lab import value_iteration

PLANS = {shelf: value_iteration(Floor(shelf), gamma=0.95)[1] for shelf in "ABC"}

def act(state, shelf):
    return int(PLANS[shelf][state])       # 0 up, 1 down, 2 left, 3 right, None: stop and call
```

The floor has 8 by 8 cells, and `state` is row times 8 plus column. A trip starts at cell (3, 0). It ends at the shelf, on the ramp, or after 60 moves, when somebody fetches the cart. `Floor(shelf, right=0.0, left=0.0)` is the simulator. `right` and `left` are the chances that a move ends one cell to that side, seen in the direction of travel. As given, both are 0. Look at `Floor().ramp`, `Floor().walls` and `Floor(shelf).goal` to draw a map. `act` must be a fixed rule: the same cell and shelf always give the same move.

And this is the vision door, with a network that knows only the catalogue:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, TensorDataset
from cnn_lab import SmallCNN
from desk import catalogue, folder
from training_lab import fit, set_seed

TOY = False                                        # True if you use --toy
FILE = folder(TOY) / "model.pt"

def train(epochs=5):
    set_seed(0)
    pictures, numbers, names = catalogue(TOY)
    order = torch.randperm(len(pictures))
    parts = [TensorDataset(pictures[ids], numbers[ids]) for ids in (order[1000:], order[:1000])]
    model = SmallCNN(num_classes=len(names))
    fit(model, DataLoader(parts[0], batch_size=128, shuffle=True), DataLoader(parts[1], batch_size=500),
        torch.nn.CrossEntropyLoss(), torch.optim.AdamW(model.parameters(), lr=3e-3), epochs, "cpu")
    torch.save({"weights": model.state_dict(), "names": names}, FILE)

def answer(pictures):                              # (N, 1, 28, 28), from 0 to 1
    saved = torch.load(FILE, weights_only=True)
    model = SmallCNN(num_classes=len(saved["names"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    with torch.no_grad():
        shares, best = model(pictures).softmax(dim=1).max(dim=1)
    names = [saved["names"][i] if s >= 0.8 else "not sure" for s, i in zip(shares, best)]
    return names, shares.numpy()                   # one name and one share for each picture

if __name__ == "__main__":
    train()
```

Train it with `python code/project_returns/my_system.py`. The 0.8 is a placeholder, not a recommendation. `desk_pictures()` from `desk` returns the 4,000 desk pictures without names (with `--toy`, write `desk_pictures(TOY)`), with the day (1 to 20) and the hour of each. **Before you buy a single label, lay 50 of them next to 50 from the catalogue.** What differs? Write a list.

## 4. Station 3: build, inside the budget

There are four sensible routes for each door. We do not say which one is best.

**Vision door**

| Route | What you do | Wins when |
|---|---|---|
| Imitate the desk | train on catalogue pictures that you change with `change_camera` (5.28), by random amounts | you can see what differs, and it comes from the camera |
| A small model on frozen features | keep the trained network, and fit only a new last layer on desk labels (5.10) | the features already tell the kinds apart, and labels are few |
| Learn without labels first | pretrain on desk pictures without names, then tune with some labels (5.36) | desk pictures differ in ways that you cannot imitate |
| Answer less | leave the model, raise the limit for "not sure", and spend the labels on the test | the model is good on a part of the items, and a question is cheap |

**Agent door**

| Route | What you do | Wins when |
|---|---|---|
| Repair the simulator | measure how the moves of the old cart ended, put the numbers in, plan again (5.33, section 6) | the error is a number that you can count |
| Plan for a range | plan in a floor that is worse than you believe, or in several (5.33, section 7) | the number is uncertain, or may change |
| Learn from the log | copy, or careful Q-learning on recorded moves (5.43) | there is no simulator, and the log holds more than one way of driving |
| Draw it | a fixed route that stays away from the ramp | few goals, and a floor that hardly ever changes |

They can be combined. Two warnings. A log knows only the moves that were made: look which cells the old cart ever visited. And when you count side slips, ask what a slip looks like when there is a wall or the edge on that side.

**Buying.** Every purchase needs a purpose and a reason:

```bash
python code/project_returns/desk.py buy --labels 200 --how random --for train --days 1-10 --why "first look at desk pictures"
python code/project_returns/desk.py trips --count 10 --for learn --why "does the plan survive the ramp?"
```

- For labels, `--how` is `random`, `evening`, or `unsure`, which takes the pictures with the lowest share from *your* `answer`. For a test, the desk refuses `unsure`. In `my_system.py`, `labels(TOY)` from `desk` returns everything that you bought for training. The labels for the test stay with the gate.
- `--days` picks from the 20 stored days. Pictures of one day share their light. Which days belong to training, and which to the test?
- `--shelf A` buys trips to one shelf. The default is the normal mix. Every move of a bought trip is stored in a file, and `read_moves(path)` from `desk` reads it.
- **The gate counts only trips that were made with exactly your present plan.** If you change the plan after 40 test trips, those 40 are gone. So decide when you stop building.

Buy in small portions, and write into the report what each one changed. A simulated trip costs nothing: try your plan first on floors that nobody has promised you.

## 5. Station 4: evidence and release

> Run it yourself: `python code/project_returns/desk.py gate`

The gate compares your test with your limits. Shares get a range by days or trips and a second one by Wilson's formula, and the gate takes the wider end of the two on each side. (Without a single failure, a bootstrap gives a range of width zero. That is a fault of the method, not a proof.) As in lesson 5.45, the bad end must be inside the limit, and "undecided" does not open the gate.

How to read it:

- **Everything passes at the first look.** Were your limits too soft? Would you still accept them if a stranger had written the program?
- **A line is undecided.** That is likely with these budgets. More cases, a system that needs less evidence, or a person beside it: those are your three ways.
- **A line fails.** Go back to station 3, if there is budget left. But each further look makes the test weaker. The ledger counts the looks, and your report must name the number.
- **"missing"** means that you never tested it. That is worse than "fails", because nobody knows.

Then write down what no failure allows you to say, and a list of what you did not test, with the sign that would show it in use. And decide:

```bash
python code/project_returns/desk.py gate --decide person --why "your reason in one sentence"
```

| Decision | What it means for the week |
|---|---|
| `release` | the system acts alone |
| `person` | it acts, and somebody looks at each answer or walks beside the cart |
| `no` | people do the work as before. Your system runs beside them as a trial |

You get the same logs in all three cases. **All three can be right**, and all three can be badly argued.

## 6. Station 5: the week

**Prepare first.** Before day 1, choose at most four numbers that you will look at each evening. Write each one into the report with its normal range and a limit. Where does the normal range come from? For vision, run your system over the 20 stored days. For the cart, play a few hundred normal days in your own simulator. How often would your alarms ring in a week in which nothing happens? If it is more than once, change them now.

Let somebody else choose the seed, any whole number. If you are alone, take the day of the month on which you were born.

> Run it yourself: `python code/project_returns/desk.py week --seed 7`, with your own seed

It plays **one day** and stops. The folder `runs/returns/week-7/` then holds:

| Door | File | What is in it |
|---|---|---|
| Vision | `day-1.csv` | for each item the time, the mean brightness of its picture, the answer, its share, and what a person wrote down |
| | `day-1_pictures.npy` | the pictures, in the same order, for `np.load` |
| Agent | `day-1_trips.csv` | for each trip the time, the shelf, the number of moves, and how it ended |
| | `day-1_moves.csv` | for each move the cell, the move, the wanted cell and the real cell |

**No log says whether an answer was right.** The column `person` holds a name for every "not sure", and corrections of mistakes that somebody happened to notice. It is not complete, and some kinds of mistake are noticed less often than others. See lesson 5.28, section 7.

One day something changes, and it stays. On another day something happens that looks alarming and is harmless.

**Each evening:** look at the logs. Then you may

- buy: `buy --seed 7 --day 1 --labels 20 --for train --why "..."`, up to 30 labels from that day, or `trips --seed 7 --day 1 --count 5 --for learn --why "..."`, up to 5 trips on the floor of that day. For labels you see at once what your system says about them
- change `my_system.py`, or train again
- stop the system for the next day with `--stop`. Then people do the work, and there is no log of answers or trips
- do nothing

Then write down what you saw and did. The next day is played only with this note:

```bash
python code/project_returns/desk.py week --seed 7 --note "brightness normal, 9 corrections. Changed nothing."
```

After day 5 the same command stores your last note and ends the week.

**When a number looks odd,** write down two causes that could explain it. Then ask what each one would do to a *second* number, and look there. And do not repair what you do not understand: a system that you changed and a world that changed can look the same in a log.

## 7. Station 6: the incident

> Run it yourself: `python code/project_returns/desk.py score --seed 7 --cause wax --day 3`, with your own answer

Name the cause and the first day on which it was there.

| Door | Causes |
|---|---|
| Vision | `camera`: a new camera, higher up and brighter. `lamp`: one half of the table is dark. `lens`: the picture gets less sharp, from day to day. `mix`: only the mix of items changed |
| Agent | `wheel`: after a repair the wheels pull to the other side. `wax`: the floor is waxed, and slips are more frequent. `shelf`: a box stands on a cell. `mix`: only the mix of shelves changed |

`mix` is the harmless one. You may read this table before the week.

Every try is counted. If you are right, the program shows what nobody could see during the week: how good your system really was on each day. If you are stuck, `reveal --seed 7` shows everything, after at least one try. It also tests your present system once more, before and after the change. On the agent side it compares your plan with three others, on three floors. **Look at that table for a while.** What did the other plans cost on the first floor, and what were they worth later? Now you may open `camera.py` and `floor.py`.

**Then write `incident.md`,** one page for the head of the desk. What happened, in words without machine learning. How it was seen. What was done. Which other cause you looked at, and the evidence that ruled it out. And **one** change that would have shown it earlier. Test that change on your logs: on which day would it have rung, and how often on the normal days? Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) shows how such a review is run.

## 8. Defend it

Answer these five in the report, each with a number of your own.

1. **Why did you spend the budget like this, and what would half of it have cost you?** Take half of your training labels, or half of the logged moves, and do it again. That needs no purchase.
2. **A colleague has a system that is 1 point better on the catalogue, or in the dry simulator. Do you take it?** What would they have to show you?
3. **How do you know that the critical slice is good enough?** Give the count, not only the share.
4. **What in your logs could have shown the change one day earlier?** If nothing could, what would you have to log?
5. **What does the system do on the day when you are not there?** Who sees the number, who may stop it, and what happens until then?

## 9. Mark your own work

One point for each line that you can **show**.

**Design**
1. The design is older than the first purchase, and the ledger proves it.
2. Each limit follows from a cost, with the sum.
3. The page says which limits this budget can hardly show.
4. A runner-up is named, with the fact that would swap them.

**Evidence**

5. Two baselines are in the report, and one of them learned nothing.
6. The labels or trips of the test were never used for a choice, or the report says when and how often.
7. Results have a range by days or trips, and the critical slice has its own count.
8. The report says what no failure allows you to claim.
9. The release decision names what was not tested.

**Budget**

10. Each purchase has a reason, and the report says what it changed.
11. Training and test come from different days, or, for the cart, the test trips were driven with the final plan.
12. You know what half the budget would have cost.

**The week**

13. The alarms and their limits were written down before day 1.
14. There is a note for each evening, and the wrong guesses are still there.
15. The cause and the first day are right, in at most two tries.
16. The cause has evidence that rules out the harmless change.
17. Nothing was changed in the system without a reason and a way back.

**Communication**

18. The first three sentences of the report hold the decision, the minutes a day, and the largest worry.
19. The incident note can be read by somebody who has never trained a network.
20. The incident note names one change that would have shown it earlier, tested on the logs.

**17 to 20:** ready to show. **12 to 16:** good, now close the gaps. **Below 12:** go back to the first line that you missed. Lines 1, 6, 9, 16 and 20 are required, whatever the sum.

Leave wrong guesses in the notes. They are what you learn from.

## 10. Go further

- **Do the second door.** Rename `runs/returns/` first. The stations are the same, so watch what is easier now.
- **Join them.** The answer of the camera chooses the shelf of the cart. What does "not sure" mean for the cart? Which of the two systems do you suspect first when items are on the wrong shelf?
- **Another week.** Take a new seed. Do your alarms find another cause as well?
- **Give it away.** Let a friend run your system for a week, with your notes and without your help.

## Summary

- A request, a budget and a date: the design turns them into limits that somebody can check.
- Cheap data differs from reality. Find out how, before you buy.
- The budget pays for learning and for proof. What you spend on one is missing in the other.
- "Undecided" is an honest result. Change the system, collect more, or keep a person beside it.
- After the release the world goes on changing. Know what normal looks like, and test two causes before you repair one.

This is the end of the course. You took a vague request, chose what to build, defended a release and found out why a running system went wrong. You may stop here. Course 6 takes the same networks to language, and course 11 goes on with the design of whole systems.
