# 10.31 Do You Need a Feature Store?

The shop has a new wish. When a customer opens the website, the page should decide at once whether to show a "we miss you" offer. The model is the same one that makes the Monday list. But the Monday job may take minutes. The website waits for perhaps a tenth of a second.

The model itself is quick. The features are the problem. `snapshot` reads through all order lines of the last 90 days to answer for one customer. If a hundred customers arrive in the same minute, it does that a hundred times.

So we compute the features in advance and keep them ready. Somebody in the meeting says: "Then we need a feature store." Perhaps. This lesson builds a small one, so that you know what the words stand for. Then you can decide whether to install one, or to use a table.

By the end you will be able to:

- explain the two halves of a feature store, and why both must come from one calculation
- set a maximum age for a feature, and choose what happens when it is exceeded
- test whether your model needs fresh values at all
- say when a table and one function are enough

**You need:** lessons [10.13](../intermediate/13-point-in-time-join.md) and [10.14](../intermediate/14-training-serving-skew.md), and basic SQL. Lesson [10.20](../intermediate/20-batch-or-online.md) (A List or a Service?) shows a service that reads its features from a stored table. **Time:** about 2 hours with the lab.

The code is in [`code/feature_store_lab.py`](../code/feature_store_lab.py).

## 1. Two questions, two shapes

The same feature is asked for in two very different ways.

**Training asks:** what were the features of 5,000 customers at 57 old moments? That is many rows, long ago, and nobody minds waiting a minute.

**The service asks:** what are the features of customer 7, now? That is one row, the newest, and it must come at once.

No single table is good at both. So we keep two:

- The **offline store** holds the full history: every value ever computed, with its event time and its known time. It only grows.
- The **online store** holds one row per customer: the latest value. It is small and quick, and each new value replaces the old one.

![Raw orders are written to a history table. The online table is filled from the history. Training reads the history, the service reads the online table](../images/two-stores.svg)

The arrow in the middle is the important one. The online table is a *copy* of the newest rows of the history. It is not computed a second time from raw data by another program. Two programs would bring back the skew of lesson 10.14.

That is the core of every **feature store**: one definition, a history for training, a latest value for serving, and a controlled way from the first to the second. Large products add a catalogue, permissions and monitoring.

### How big is the online half?

Suppose the shop has 5,000 active customers (an example), and we store 7 features of 8 bytes each:

$$
5{,}000 \times 7 \times 8 = 280{,}000 \text{ bytes} = 280 \text{ kB}
$$

That is smaller than one photo. A Python dictionary, loaded when the service starts, holds it easily. Do this sum before anyone orders a database cluster. With 50 million customers and 200 features it is 80 GB, and the answer changes.

## 2. How old is a value?

A nightly job reads all orders up to midnight, computes for two hours, and publishes at 02:00. How old is the value that a customer meets on the website?

- At 02:00 it is brand new in the table, and already **2 hours old**: it knows nothing after midnight.
- It stays until the next night's job publishes. Just before that, at 02:00, it is **26 hours old**.
- If visits are spread evenly over the day, the average is $(2 + 26)/2 = 14$ hours.

People say "the features are refreshed daily" and think "at most one day old". The computing time is on top.

Notice which clock we use. The age counts from the *event time* of the value, midnight, not from when it was published. A job that publishes three-day-old data at 02:00 has made a fresh row with old content.

### Setting a maximum age

One night the job fails. Nothing breaks on the website. The table still answers, with yesterday's values, and the next day with values from the day before. So every value needs a **maximum age**, often called time to live or TTL.

What should it be?

- **24 hours** sounds natural and is wrong here. A healthy store has values between 24 and 26 hours old from midnight to 02:00. So for 2 of every 24 hours, 8% of the time, it would call a healthy value too old.
- **48 hours** is quiet, but a failed night is noticed late. The values reach 48 hours only at midnight, almost a full day after the job should have published.
- **30 hours** leaves 4 hours for a slow job. If the night fails, values become too old at 06:00.

The rule: a little more than the oldest value on a *normal* day, and well below the age after one missed run (here up to 50 hours).

### And then what?

"Too old" must lead somewhere. Four choices:

1. **Use it and mark it.** Good if the feature changes slowly. The log must say that it was old.
2. **Compute it now** from raw data. Correct, slow, and dangerous if every request does it at the same time.
3. **Use a simpler answer**, such as the buy-again rate for all customers. Safe and less exact.
4. **Give no answer.** The page shows no offer. For an optional offer this may be the best one.

This is a decision about the product, not about the database. Ask the people who own the offer: is an offer based on old data worse than no offer? And handle "too old" and "missing" separately. A missing customer is usually new, and a new customer needs no "we miss you" at all.

## 3. Values that go bad by themselves

A stored value can become wrong even though the customer does nothing.

**Clocks.** `days_since_order = 5` was right at midnight on Monday. By Thursday it should be 8. Nobody ordered, nothing happened, and the number is wrong. The cure is simple: store the *time* of the last order, and subtract at the moment of the request. In general, store facts, and compute what depends on "now" when "now" arrives. But then do the subtraction in the shared function. Otherwise you have two definitions again.

**Windows.** A tempting design updates a customer's row each time they order. It looks perfectly fresh. Now take a customer with 3 orders in the first days of May, who then stops. No event comes, so no update comes. In August the table still says `orders_30d = 3`, and the truth has been 0 since early June.

This is a cruel mistake for *our* model. The customers who go quiet are the ones we are looking for, and they are the only ones whose rows are never refreshed. So anything with a window must be recomputed on a schedule for everybody, or computed at the request from stored order times.

## 4. Build it

SQLite is enough. Two tables:

```sql
CREATE TABLE IF NOT EXISTS history (
    customer INTEGER, event_time TEXT, known_time TEXT, features TEXT,
    PRIMARY KEY (customer, event_time, known_time));
CREATE TABLE IF NOT EXISTS latest (
    customer INTEGER PRIMARY KEY, event_time TEXT, known_time TEXT, features TEXT);
```

The features are stored as one JSON text. That keeps the code short. A real table would have a typed column for each feature, so the database can check them. Times are text in one fixed format, `YYYY-MM-DD HH:MM:SS`, so that text order is time order.

**Writing** adds a batch to the history with `INSERT ... ON CONFLICT DO NOTHING`. If the job runs twice for one night, the second write changes nothing. That is the idempotence of lesson [10.12](../intermediate/12-when-a-run-fails-halfway.md). And it means that the history cannot be rewritten by accident. A corrected value needs a new known time, and then both versions stay.

**Publishing** fills the online table from the history:

```sql
INSERT INTO latest
SELECT customer, event_time, known_time, features FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY customer
                                 ORDER BY event_time DESC, known_time DESC) AS place
    FROM history WHERE known_time < :now)
WHERE place = 1
ON CONFLICT (customer) DO UPDATE SET
    event_time = excluded.event_time, known_time = excluded.known_time,
    features = excluded.features
WHERE (excluded.event_time, excluded.known_time) > (latest.event_time, latest.known_time)
```

The inner part is the as-of join of lesson 10.13: known time filters, event time orders. `excluded` is SQLite's name for the new row that met an existing one. The last line replaces a value only with a *newer* one. Think of a backfill: on Friday somebody computes last month again and writes it. With "last write wins", every customer on the website would jump back a month.

**Reading** gives the value and its state:

```python
def online(self, customer, now, max_age):
    """Return (features, status). The status is "fresh", "too old" or "missing"."""
    row = self.db.execute("SELECT event_time, features FROM latest WHERE customer = ?",
                          (int(customer),)).fetchone()
    if row is None:
        return None, "missing"
    age = pd.Timestamp(now) - pd.Timestamp(row[0])
    return json.loads(row[1]), "fresh" if age <= max_age else "too old"
```

The function does not decide what to do with an old value. It reports, and the caller has to look.

**Reading for training** is one query per row: known before the moment, newest event first, take one. For many rows, use the joins of lesson 10.13.

```python
def as_of(self, customer, moment):
    """What the store knew before this moment, for a training row."""
    row = self.db.execute(AS_OF, (int(customer), text(moment))).fetchone()
    return json.loads(row[0]) if row else None
```

The whole class is under 50 lines. `check_store` tries the awkward cases on one customer: a late backfill, a batch written twice, a value just inside and just outside the maximum age, an unknown customer.

### Which moment belongs in the training row?

Monday's values are computed up to 00:00 and known at 02:00. A customer visits on Monday at 01:00. The website had Sunday's values. So a training row for that visit must have Sunday's too, and `as_of(customer, "Monday 01:00")` returns exactly them.

This has a consequence for the model. If every training row uses features from the exact moment of prediction, the model learns with an age of zero and is used with 2 to 26 hours. Build the training rows with the moments of real visits, through the store, and the age comes out right by itself.

## 5. The lab: is fresh worth the money?

Fresher features cost more: more runs, more machines, more things that can fail. Before you pay, ask what the model loses with old values. You can measure it without building anything.

The lab takes the five validation weeks and gives the model features that are 1 day and 7 days old. All versions are compared with fresh features, on the same customers. A customer who was not in the older table cannot be scored, so the lab prints how many remain. These are new or returning customers, and leaving them out makes old features look a little better than they are.

For each age there are three versions:

- **Old values.** The model was trained on fresh features and gets old ones. This is what happens if nobody thinks about age.
- **Old values, clock corrected.** The same, but the age is added to `days_since_order`. This is close to the cure of section 3. It is still wrong for someone who ordered in between.
- **Model trained on old values.** The training rows are made equally old. Nothing is skewed. The model only knows less.

> Run it yourself: `python code/feature_store_lab.py`

It first tests the store. Then it times three ways to get one customer's features: scan all orders, look up in SQLite, look up in a dictionary. Compare them with the time that your page can wait, and note that a store on another machine adds a trip over the network to every lookup. At last it prints the harm in log loss for each version, with a range over customers. Above zero means worse than fresh.

**How to read it:**

- **All ranges include zero.** These five weeks show no harm from old values. A nightly or even weekly job may be enough for this model, and a streaming system would be money for nothing. For a customer's habits over 90 days this would not be a surprise.
- **"Old values" is worse, "trained on old values" is not.** The problem was skew, not age. Train on rows of the right age. That costs nothing at serving time.
- **The clock correction removes most of the harm.** Store the time of the last order.
- **All three are worse.** Now freshness has a value, and you know its size. Compare it with the cost of running more often.

Do not carry the result over to another model. For card fraud, the count of the last ten minutes can be the whole signal, and a value from last night knows nothing about it. Lesson 3.38 (Windows, late events and state) builds such features. The method is the same: replay with old values first, then pay.

## 6. A real tool: Feast

[Feast](https://docs.feast.dev/) is a free feature store (Apache 2.0). You describe the features in Python, and Feast manages both halves on databases that you choose. Our own store, in its words (version 0.69.0):

```python
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64

customer = Entity(name="customer", join_keys=["customer"])

shop_source = FileSource(
    path="data/shop_features.parquet",
    timestamp_field="event_time",
    created_timestamp_column="known_time",
)

shop_features = FeatureView(
    name="shop_features",
    entities=[customer],
    ttl=timedelta(hours=30),
    schema=[Field(name="orders_30d", dtype=Int64),
            Field(name="spend_90d", dtype=Float64)],
    source=shop_source,
)
```

An **entity** is the thing that features describe. A **feature view** is a group of features from one source. Our own job still writes the Parquet file. `feast apply` registers the definitions, and `feast materialize-incremental <time>` is our `publish`. Then:

```python
training = store.get_historical_features(
    entity_df=visits,                       # columns: customer, event_timestamp
    features=["shop_features:orders_30d", "shop_features:spend_90d"],
    filter_by_created_timestamp=True,
).to_df()

answer = store.get_online_features(
    features=["shop_features:orders_30d", "shop_features:spend_90d"],
    entity_rows=[{"customer": 7}],
)
```

With what you have built, you know which questions to ask. Two answers matter (docs read on 23 December 2026):

**Is the join by known time?** Not by default. The normal join looks at the event time only, and the docs say that a value corrected *after* your training moment can still be returned for it. The setting `filter_by_created_timestamp=True` adds the second clock ([docs](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)). "Point-in-time correct" on a product page does not tell you which clock is meant. Ask.

**What happens to a value that is too old?** For training, `ttl` limits how far back Feast looks from each row, and older values are not joined. Online, the old value is *still returned*, and only its status changes from `PRESENT` to `OUTSIDE_MAX_AGE` ([docs](https://docs.feast.dev/getting-started/concepts/feature-view)). The method `to_dict()` leaves the status out. If your service never reads it, you have no maximum age.

The difference between the two is skew again: training sees an empty value where the service sees an old one.

## 7. Decide: three cases

A feature store solves problems of *sharing* and of *speed*. If you have neither, it is one more system to update, watch and explain.

**Case 1: the Monday list.** One model, one weekly job, nobody waits. Read the orders, call `snapshot`, score, done. There is no online half, because there is no online request. *A function.* Save the feature rows of each run, for the skew check and for later training.

**Case 2: the offer on the website.** One model, one service, values from last night are good enough (test this as in section 5). *A table and one function.* The nightly job writes the history and publishes one table in the database that the website already uses. This is our small class with a real database under it. The work is in the maximum age and the fallback, and a product would not do that thinking for you.

**Case 3: many teams.** As an example: six teams, thirty models, some features from a stream. Three teams have their own `spend_90d`, all different. Nobody knows which models break when a column changes. *Now a feature store can earn its place.* The gain is not speed. It is that a feature has one definition, one owner and a list of users.

Questions that move you from case 2 to case 3:

- Do two or more models, owned by different people, need the same feature?
- Must some features be fresh within minutes, and others not?
- Do you write the as-of join again for each project, and get it wrong now and then?
- Is there somebody whose job it is to run the store?

If the last answer is no, wait. A shared store without an owner is a shared fault. Shared platforms for many teams are the subject of lesson 11.28 (Shared platforms and shared GPUs).

Moving later is not hard if you did three things from the start: features come from functions with the moment as an argument, the history keeps both times, and old rows are never overwritten.

## 8. Where it breaks

**Half a publish.** The job crashes after 3,000 of 5,000 customers. Part of the site runs on new values and the rest on old ones. Our `publish` runs in one transaction, so it happens completely or not at all. Many quick key-value stores do not offer that for thousands of keys. There, write the new version under a new name, then switch one pointer.

**The definition changes, the name stays.** You repair `spend_90d` to subtract cancellations and publish it. The old model was trained on the old meaning, and it now gets the new one. Give the new definition a new name, such as `spend_90d_v2`, fill its history, train on it, and remove the old one when no model reads it.

**The store is down.** The service now depends on one more system. Set a short time limit for the lookup, and use the fallback from section 2. Test it by switching the store off on purpose.

**Customers who should be gone.** The online table keeps a row until someone deletes it. A person who asked for their data to be deleted must disappear from both halves. A customer without orders for 90 days no longer gets a new row, so the last one ages and becomes "too old". Read that status as what it is, a customer who left, and remove such rows on a schedule.

## Exercises

**1. By hand.** A job runs every 6 hours, reads all data up to its start, and takes 30 minutes. How old are the values at best, at worst and on average? Choose a maximum age. (Answer: 0.5 hours, 6.5 hours, 3.5 hours. After one missed run the age reaches 12.5 hours. Something like 8 hours is quiet on a normal day and notices a missed run 1.5 hours after it was due.)

**2. Size.** 2 million customers, 40 features, 8 bytes each. Does it fit into the memory of one machine? (Answer: 640 MB, so yes. Expect a Python dictionary to need several times that, because it stores each number as an object. An array or a small database is better.)

**3. Which can be stored?** For each feature, say whether a value from last night goes wrong with no event: `is_uk`, `orders_90d`, `items_per_order`, `days_since_order`. (Answer: `is_uk` does not. `days_since_order` does, every day. The other two do as well, because orders leave the 90-day window as time passes.)

**4. The wrong clock.** Somebody changes `online` to measure the age from `known_time`. Which failure is now invisible? (Answer: a job that runs on time and reads old data, for example because the orders stopped arriving. It publishes at 02:00 every night, so the rows look fresh.)

**5. Harder.** Change the store so that it keeps the time of the last order, and computes `days_since_order` at the request. Put the subtraction into one function that `snapshot` could use too. Then test it: for ten customers, the answer on Thursday must equal `snapshot` for Thursday, if they ordered nothing in between.

## Check yourself

<details>
<summary>Why not fill the online table directly from raw data?</summary>

Then two programs compute the same feature, and sooner or later they differ. Fill the online table from the history that training reads.
</details>

<details>
<summary>The nightly job failed two nights ago and nobody noticed. What was missing?</summary>

A maximum age that somebody acts on. The table kept answering. Measure the age from the event time, and let "too old" trigger the fallback and an alarm.
</details>

<details>
<summary>Your colleague updates a customer's features each time they order. Which customers have wrong values?</summary>

Those who stopped ordering. Their windows should empty with time, but no event comes to update the row.
</details>

<details>
<summary>A product promises "point-in-time correct" training data. What do you ask?</summary>

Which clock it uses. If it filters by event time only, late and corrected values can leak into old rows.
</details>

## Summary

- A feature store is a history for training, a latest value for serving, and one calculation that feeds both.
- A nightly job that takes 2 hours serves values 2 to 26 hours old. Set the maximum age just above the normal worst case, and decide what happens beyond it.
- Clocks and windows go wrong without any event. Store times, and recompute windows for everyone.
- Test whether old values hurt your model before you pay for fresh ones.
- One model needs a function, or a table and a function. A store pays off when several teams share features and somebody runs it.

**Next: [10.32 The Model's File](32-the-model-record.md).** You can now say which parts a model needs, and defend the ones you left out. Next somebody asks who said yes to this model, and for what.

## Further reading

- Feast, [Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) and [Feature views](https://docs.feast.dev/getting-started/concepts/feature-view). Read the parts on `ttl` and created timestamps.
- SQLite, [UPSERT](https://www.sqlite.org/lang_upsert.html). How `ON CONFLICT` and `excluded` work.
