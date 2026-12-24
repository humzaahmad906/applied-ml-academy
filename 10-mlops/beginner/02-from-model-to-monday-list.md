# 10.2 From a Model to a Monday List

The lead of the account team reads the result of lesson 10.1 and says: "Nice. Whom do we call?"

You have no file to send. The script trained a model, printed a score, and ended. The model was in the memory of that program, so it is gone. Nobody ever saw a name.

In this lesson you save the model, and a second program uses it to write 100 names into a file. It is the first thing that you can send to somebody.

By the end you will be able to:

- say what must be saved with a model besides its numbers
- write one program that trains, and another that uses the result
- make the list for one Monday from what was known on that Monday
- name three ways in which a saved model gives wrong answers without an error

**You need:** [lesson 10.1](01-a-notebook-is-not-a-product.md), and [lesson 1.13 (The Shell)](../../01-python-software-engineering/beginner/13-the-shell.md) to start programs with options. **Time:** about 1.5 hours with the lab.

The code is [`code/monday_list.py`](../code/monday_list.py). It imports the functions of `shop_lab.py` that you know from lesson 10.1. It was tried on the invented shop only, so this lesson reports no results.

## 1. One week in the life of a model

A model in use has a rhythm. Here is the week of ours:

| When | Who | What |
|---|---|---|
| Sunday, until midnight | the shop's system | writes down the last orders |
| Monday, 00:00 | a job (a program that starts without a person) | makes the list |
| Monday, 09:00 | the account team | calls the 100 customers |
| 30 days later | the calendar | the answers are known: who bought again? |
| Now and then | you | train a new model |

In a small team, one person looks after all of this. The UK government's [description of the job](https://understand-digital-data-roles-skills.service.gov.uk/role/machine-learning-engineer/) says that a senior machine learning engineer, the lower of its two levels, must "check that models used in live products and services stay safe, secure and continue to work effectively" (read on 24 December 2026). Training is one row of the table. The others come back every week.

This course follows that week. Today we do the Monday row by hand, for one Monday. In [lesson 10.8](08-run-it-every-monday.md) it becomes a job, and in [lesson 10.9](09-was-the-list-right.md) we look at the answers.

## 2. What is a trained model?

A trained model is **some numbers, and a recipe for its inputs**. We can see both in a tiny logistic regression ([lesson 4.5](../../04-machine-learning/beginner/05-logistic-regression.md)) with only two inputs. Its three weights are examples:

$$
z = 0.6 - 0.03 \times \text{days since the last order} + 0.4 \times \text{orders in 90 days}
$$

$$
\text{chance to buy again} = \frac{1}{1 + e^{-z}}
$$

Take customer A, with 50 days and 2 orders. Then $z = 0.6 - 1.5 + 0.8 = -0.10$, and the chance is $1/(1 + e^{0.10}) = 0.475$. The same for two more:

| Customer | Days | Orders | $z$ | Chance |
|---|---|---|---|---|
| A | 50 | 2 | -0.10 | 0.475 |
| B | 5 | 4 | 2.05 | 0.886 |
| C | 80 | 1 | -1.40 | 0.198 |

If the team can make one call, it goes to C.

The numbers are 0.6, -0.03 and 0.4. If you save them, have you saved the model?

## 3. The recipe matters

Suppose another program has the three numbers, but its table has the columns in the other order: first the orders, then the days. It multiplies the first column by -0.03 and the second by 0.4, as before.

For customer B this gives $z = 0.6 - 0.03 \times 4 + 0.4 \times 5 = 2.48$. The table now says:

| Customer | First column | Second column | Chance |
|---|---|---|---|
| A | 2 | 50 | 1.000 |
| B | 4 | 5 | 0.923 |
| C | 1 | 80 | 1.000 |

The lowest chance now belongs to B, who ordered five days ago and is the best customer of the three. B gets the call, and C gets none. The program did not crash. All three chances lie between 0 and 1, as they should.

So the names and the order of the columns belong to the model, just like the weights. The same goes for what each column *means*: 50 days, counted in full days, before Monday at 00:00.

## 4. Save both

We save a model as a folder with two files:

```text
data/weekly/models/first/
    model.joblib      the numbers
    model.json        the card
```

`model.joblib` is written by joblib, a small library that comes with scikit-learn. It stores the whole fitted pipeline: the averages for scaling and the weights.

`model.json` is a text file that you can read. We call it the **card** of the model:

| On the card | Why |
|---|---|
| `name` | what we call this model |
| `says` | "chance to buy again within 30 days". Otherwise somebody will one day take it for the chance to *leave* |
| `features` | the columns, in order |
| `trained_on` | the first and the last training Monday |
| `labels_closed` | the day on which the last training label closed. The model knows nothing after it |
| `rows` | the number of training rows |
| `packages` | the versions of Python, scikit-learn, pandas and NumPy |
| `base_rates` | the four numbers of the baseline from lesson 10.1 |

Why the four numbers? They cost nothing, and they are the rule that the model has to beat. If they travel with the model, we can ask on any Monday what the simple rule would have said.

The card is still short. It does not say which file of orders was used or which version of the code. Lessons [10.3](03-the-same-result-twice.md) to [10.5](05-data-versions.md) add these.

**A name is used once.** If you save a second model as `first`, the program refuses. Imagine that it did not. In June somebody asks which model made the list of 2 May. "The one called `first`" is no answer if there have been two.

Here is the end of `save_model`:

```python
place.mkdir(parents=True)
joblib.dump(model, place / "model.joblib")
(place / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
```

The card is written last. If the program dies halfway, there is a folder without a card, and `load_saved` treats that as "no such model".

## 5. Why two programs?

It would be shorter to train the model and make the list in one program, every Monday. Three things speak against it:

- **If training fails, there is no list.** Training reads more than a year of orders and has many ways to fail. The list needs only the last 90 days and a saved model.
- **A bad training goes straight to the phones.** Nobody looks at the new model at midnight.
- **Last week's model is gone.** If the new one is bad, there is nothing to go back to.

So we split the work where the pace changes. Training happens when a person has time to look at the score. The list happens every Monday, whether anybody has time or not.

![Training writes a folder with two files, and the Monday list reads it. No arrow leads back](../images/two-programs.svg)

The two programs meet only in the folder. Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) give this advice as rule 4: "Keep the first model simple and get the infrastructure right" (read on 24 December 2026). The infrastructure is everything around the model, and this folder is the first piece of ours. We also follow the first half of the rule. The default model is a logistic regression, because you can read its weights.

## 6. The list

The second program does five things. Before the first one, `the_monday` refuses every date that is not a Monday.

**1. Read the card, check it, then load the numbers.** `load_saved` compares the card with the running program:

```python
if card["features"] != FEATURES:
    raise ValueError(f"Model {name!r} wants the columns {card['features']}, "
                     f"but this code makes {FEATURES}.")
```

It does the same with the version of scikit-learn. Only if both fit does it open `model.joblib`. An error at this point is good news: nobody has been called yet.

**2. Take only the orders before Monday 00:00.**

```python
rows = snapshot(orders[orders["time"] < monday], monday)
```

`snapshot` already leaves out later orders. We cut them off before that as well. Whatever somebody changes in `snapshot` next year, it cannot see what is not there.

**3. Compute the features.** `snapshot` is the *same function* that made the training rows. If you write the features a second time for the list, you now have two recipes, and one day they will differ.

**4. Ask the model.** `predict` gives one chance per customer.

**5. Sort, and take the first 100.**

```python
def make_list(rows, p, size=SIZE):
    table = pd.DataFrame({"customer": rows["customer"].to_numpy(), "chance": np.asarray(p)})
    table = table.sort_values(["chance", "customer"], ignore_index=True).head(size)
    return table.assign(rank=range(1, len(table) + 1))
```

Why sort by the customer number too? Two customers can have exactly the same chance. If they stand at places 100 and 101, something must decide who gets the call. It should decide the same way every time.

Notice what is missing: a label. In training we needed to know who bought in the 30 days after each Monday. For the list we do not, and we could not. Those 30 days have not happened yet. This is the simplest way to tell the two programs apart: **training needs answers, using the model does not.**

## 7. The lab

If your computer is not ready, do [Set up once](../README.md#setup) first. The workbook lies at `data/online_retail_II.xlsx`. All commands run from the folder `10-mlops/`.

Start with the sums of sections 2 and 3:

> Run it yourself: `python code/monday_list.py hand`

Now train and save a model:

> Run it yourself: `python code/monday_list.py train --name first`

This uses the 57 training Mondays of lesson 10.1. It prints no score. You have seen the score there, and a model that did not beat the baseline would not be worth saving.

Open `data/weekly/models/first/model.json` in your editor. Compare it with the table in section 4. `labels_closed` must be 27 April 2011, the date that we worked out in lesson 10.1. The four `base_rates` belong to 0 to 6, 7 to 29, 30 to 59 and 60 to 89 days since the last order. Do they fall from left to right? If people who bought recently tend to buy again, they should.

Run the same command again. It must refuse. Then make the list:

> Run it yourself: `python code/monday_list.py list --model first --date 2011-05-02`

It writes `data/weekly/lists/2011-05-02.csv` and shows the first five names, with two of their features. Open the file. It should hold 100 customers, and the chances should rise from top to bottom.

Now look at it as the account team would. **Find one customer with many days since the last order, and check it by hand:**

```python
import sys
sys.path.append("code")
from shop_lab import load_orders

orders = load_orders()
mine = orders[(orders["customer"] == 12345) & (orders["time"] < "2011-05-02")]
print(mine.tail())
```

Put in a customer from your list. (`12345` is only an example.) Count the days from the last order that was not cancelled to 2 May. It must be the number that the program showed. How to read what you find:

| What you see | What it means |
|---|---|
| The days agree, and the customer has been silent for a long time | The list does what we want, for this person |
| The days do not agree | Stop. The feature or your count is wrong. Did you look at a cancelled line? |
| A customer near the top has ordered very recently | Not always wrong, because the model has seven inputs. Look at the others, and be ready to explain it |

This does not tell you whether the list is *good*. For that you need the answers, 30 days later.

**No workbook?** Add `--toy` to `train` and to `list`. You get an invented shop with a list of 20 names, because it has only about 220 active customers. Its files go to `data/weekly_toy/`, so they never mix with the real ones. In the code above, take `toy_orders` where it says `load_orders`.

## 8. Where it breaks

**Another order of the columns.** You saw it in section 3. scikit-learn helps, but only if you give it a table with column names: then it stops when the order differs. If you give it plain numbers without names, it takes them as they come. In version 1.8 you get a warning at most.

**The same name, another meaning.** Somebody "repairs" `spend_90d`, so that it no longer subtracts returned goods. The name is the same, and so is the order. The card has nothing to complain about. But the model learned with the old meaning. This is the hardest of the three, and [lesson 10.14](../intermediate/14-training-serving-skew.md) is about it. Until then, use one function for both programs, and train again when you change it.

**Another version of scikit-learn.** The [documentation](https://scikit-learn.org/stable/model_persistence.html) says that there are "no supported ways to load a model trained with a different version of scikit-learn" (read on 24 December 2026). It may load and answer differently, or crash. The library gives a warning when it notices. A program that runs at midnight has nobody to read warnings, so our `load_saved` makes it an error. Lesson 10.3 shows how to keep the exact versions of all packages.

These three can stay silent. One more danger is of another kind:

**A model file can run code.** joblib uses Python's pickle format. Opening such a file can start any program that somebody has hidden in it. The same page says that you should never load one from a source that you do not trust. So open only files that you or your team made. The card is JSON, which is only text, and you can read it before you open anything else.

And two limits of today's version. The file is written directly under its real name, so if the program dies in the middle, half a list is left behind. And you have to be there on Monday. Lesson 10.8 repairs both. For a team with many models, a **registry** takes the place of our folder ([lesson 10.17](../intermediate/17-the-registry.md)). If the answer is needed while the customer waits, a list is not enough, and you need a **service** ([lesson 10.20](../intermediate/20-batch-or-online.md)).

## Exercises

**1. By hand.** Customer D ordered 20 days ago and has 3 orders in 90 days. What is the chance from the tiny model, and where does D stand among the four? (Answer: $z = 0.6 - 0.6 + 1.2 = 1.2$, so the chance is 0.769. From the lowest: C, A, D, B.)

**2. The sorted card.** Make a copy of the folder `first`, call it `copy`, and sort the list `features` in its card by the alphabet. Then ask for a list with `--model copy`. What does `load_saved` do? And what could happen without a card? (Answer: it refuses, because the order is not that of `FEATURES`. Without a card, a program that passes plain numbers in the wrong order gets chances, and perhaps a warning, but no error. If it passes a table with column names, scikit-learn itself stops.)

**3. Tuesday.** Ask for the list of Tuesday 3 May 2011. What should the program say, and why? (Answer: it refuses. The model learned from Mondays at 00:00. On a Tuesday the same feature says something else: "0 days since the last order" then means a purchase on a Monday, and in training it always meant a Sunday. It may work, but nobody has tested it, and the decision says Monday.)

**4. Harder: is the model worth its folder?** Write a function `shared(list_a, list_b)` that counts the customers who are on both lists. Then make a second list for 2 May from the four numbers, with `make_list(rows, base_chance(card, rows))`, and compare. How do you read the result? (Answer: one line is enough: `len(set(list_a["customer"]) & set(list_b["customer"]))`. If nearly all names are shared, the model changes little for the team, however much better its log loss is. If few are shared, the choice between the two matters, and you want to know which list was right. But remember lesson 10.1: if many customers fall into the lowest bucket, the four numbers cannot rank them, and the customer number decides. Part of the difference is then only that.)

## Check yourself

<details>
<summary>What do you save besides the numbers of the model?</summary>

The names and the order of its columns, what its answer means, which weeks it learned from, and the versions of the packages. Ours also keeps the four numbers of the baseline.
</details>

<details>
<summary>Why does the Monday program not train?</summary>

A failed training would mean no list, a bad one would go straight to the phones, and the model of last week would be lost. Training needs a person who looks at the result.
</details>

<details>
<summary>Why does the list need no label?</summary>

The label is what happens in the next 30 days. We need it to learn and to judge. To use the model, we need only the features, which are known on Monday.
</details>

<details>
<summary>A stranger sends you a model file and says that it is better. Why do you not open it?</summary>

Opening a joblib file can run any code that is hidden in it. Ask for the data and the training program, and train it yourself.
</details>

## Summary

- A trained model is some numbers and a recipe for its inputs. Save both: `model.joblib` and a card that people can read.
- Training and using are two programs. They meet only in a folder, and a name in it is used once.
- The list uses the same `snapshot` as the training, and only orders from before Monday 00:00. It needs no label.
- Check the card before you load the model. Another column order, another meaning or another library version can give wrong names without an error.
- A model file can run code. Open only your own.

**Next: [10.3 The Same Result Twice](03-the-same-result-twice.md).** The list works on your computer. A colleague runs the same training and gets another score. We find out why.

## Further reading

- scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html). The ways to save a model, which of them can run code, and what to write down with it.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Read rule 4 now: what to decide before anyone can use your model.
