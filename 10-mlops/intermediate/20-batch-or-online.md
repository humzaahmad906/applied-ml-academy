# 10.20 A List or a Service?

Imagine that the shop's team spends two months on a prediction service. It has an address, a health page, two copies behind a router, and somebody who gets a message at night when it stops. Once a week, on Monday morning, one script sends it 5,000 requests, sorts the answers and writes a list of 100 customers to call.

For the rest of the week it waits.

A program that runs once and writes a file would have done the same job. This lesson is about choosing between the two before you build. Then we build both, because the next lessons need a service.

By the end you will be able to:

- choose between a list, a lookup table and a live service, with reasons
- work out how busy a service is, and what an old answer costs
- build a service that says which model answered
- decide what the caller gets when the model is slow, broken or out of date

**You need:** lessons [10.14](14-training-serving-skew.md) (Same Name, Different Number) and [10.17](17-the-registry.md) (The Registry). Lesson 1.30 (A web API with FastAPI) helps. **Time:** about 2.5 hours with the lab.

The code is in [`code/service_lab.py`](../code/service_lab.py). It was tried on a small invented shop only, so this lesson gives no results. The numbers are worked by hand, and marked as examples where we chose them.

## 1. Three moments to predict

A model can do its work at three moments.

**On a timer.** Score everybody at once and store the answers. This is **batch** scoring. Our Monday list is batch.

**On request.** Somebody asks about one customer, and the model runs while they wait. This is **online** scoring.

**On an event.** Something happens, for example an order, and that makes us score the customer again. The answer is stored until somebody needs it.

Four questions decide between them.

| Question | Points to batch | Points to online |
|---|---|---|
| Do you know all the inputs in advance? | Yes: every active customer | No: a new payment, a typed question |
| How fast does the right answer change? | Over days | Within minutes |
| Who waits? | Nobody | A person or a program |
| What does one hour of failure cost? | Nothing, we run it again | Every request in that hour |

The first question is the strongest one. A payment that does not exist yet cannot be scored last night. But if you can write down every input in advance, you can score them all in advance, and then nobody has to wait for a model.

### What does an old answer cost?

"Fresher is better" is not a reason. Work out what the age costs.

The list is made on Monday at 00:00. Some calls happen on Thursday. By then, a few customers on the list have already bought something, and the call is wasted. How many?

Take example values. The customers on the list have a 10% chance to buy in the next 30 days. If purchases are spread evenly, the chance to buy within the first 3 days is

$$
0.10 \times \frac{3}{30} = 0.01
$$

So out of 100 calls, about 1 is wasted. A live model would save that one call. So would one simple line in the calling program: "skip customers who ordered since Monday". The line costs an afternoon.

If the listed customers had a 60% chance to buy within 3 days, 60 of 100 calls would be wasted, and a weekly list would be useless. The numbers decide.

### Time to repair

There is a second cost, and teams forget it. The Monday job starts at 00:00 and the first call is at 09:00. If it fails at 00:20, there are more than eight hours to run it again (lesson [10.12](12-when-a-run-fails-halfway.md)). Nobody outside notices.

A service has no such time. When it fails, the next caller sees it. So a service needs copies, alarms and a person on duty. You pay for these every week, also when nobody asks anything.

## 2. The option in the middle

Suppose the account team wants more than the list. When a customer phones, their page should show the chance that this customer buys again. A person is waiting, so this sounds like a live model.

It does not have to be. Score all customers every night and put the answers in a table with the customer number as its key. The page reads one row. This is a **lookup table**. The page is fast, and the model runs where nobody waits for it.

It misses new customers and anything that happened since last night. If both are rare or harmless, stop here.

**A live model on old features is a lookup table that can crash.** This is the trap to remember. Say the service runs the model on each request but reads the features from a table filled last night (lesson [10.31](../advanced/31-feature-stores.md) builds such a table). The model has not changed. The features have not changed. So the answer is exactly the one that you could have stored last night. You pay for a live model and get yesterday's answer.

A live model earns its place only if at least one input is newer than the last batch: the contents of a basket, the text of a question, an order from ten minutes ago.

### Why not only events?

Scoring a customer again after each order sounds ideal. For our task it has a hole.

Our most important feature is `days_since_order`. For a customer who goes quiet, it grows every day. But a quiet customer sends no events. So their score stays as it was on the day of the last order, when it looked best. The customers we want to find are exactly those who are never scored again.

Whenever a feature changes because time passes, you need a timer as well.

### Three decisions

| Case | Choice | Reason |
|---|---|---|
| Monday's 100 calls | Batch | All inputs known, nobody waits, hours to repair |
| Chance on the customer's page | Nightly lookup table | A person waits, but a day of age does little harm |
| Is this payment fraud? | Online | The payment did not exist a second ago |

So for our shop, the honest answer is a list and perhaps a table. **We still build a service here**, for two reasons. It is what you need as soon as one input is fresh, and lessons 10.21 and 10.22 test new models on live requests. Read it as practice, not as advice to replace the list.

## 3. How busy is it?

Before you build a service, do one sum. Say 8 requests arrive per second, and each one needs 50 ms of computing. One worker (one process that handles requests) then has

$$
8 \times 0.05 = 0.4
$$

seconds of work in every second. It is **40% busy**. The other 60% is not waste. Requests do not arrive evenly, and that free time absorbs the busy moments. As a worker gets close to 100%, the queue grows quickly. Lesson 11.5 (Why busy systems get slow) shows why.

The same model has to do much less work in a batch. Send 5,000 customers one after the other at 50 ms each, and it takes

$$
5000 \times 0.05 = 250 \text{ seconds}
$$

But most of those 50 ms are not the model. They go to reading the request, checking it, finding the row, building a table with one line and writing the answer. In a batch you do that once, and the model gets all rows in one call. The lab lets you compare the two on your own machine.

## 4. The list

The batch side is short.

```python
def weekly_list(table, model, version, size=100):
    scored = table[["customer", "as_of"]].assign(p=shop_lab.predict(model, table), version=version)
    return scored.sort_values(["p", "customer"]).head(size).reset_index(drop=True)
```

Three details matter:

- **Ties are broken by customer number.** Two runs give the same list. Without this, two customers with equal chances could swap places at the end of the list.
- **The version is in every row.** Three weeks later you can say which model chose this customer.
- **The file name is the Monday, and the file is replaced as a whole.** `write_whole` writes to a temporary name and renames it, as in lesson 10.12. A second run cannot add a second copy of the list.

## 5. The service

![A request passes the checks, the time limit and the fallback](../images/service.svg)

### At the start

```python
@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.version, state.model = load()
    state.table = pd.read_parquet(table_path).set_index("customer", drop=False)
    state.as_of = state.table["as_of"].max()
    shop_lab.predict(state.model, state.table.head(1))
    ...
    yield
```

FastAPI runs the part before `yield` before it accepts the first request. (Newer versions can also do this with a [lifespan dependency](https://fastapi.tiangolo.com/advanced/lifespan/).)

**Load once, not on each request.** Reading a model file takes far longer than using it.

**Read the alias once.** `load` calls `load_model` from lesson 10.17. It asks the registry for the version behind `champion` a single time, then opens the file by its number. If you ask twice, once for the file and once for the version you report, the alias can move in between. Then the answer names the wrong model.

**Predict once before you open.** The last line is a test on one real row. If the model needs a column that the table does not have, the service fails now, while no customer is waiting.

There is a price for reading the alias only at the start. After a rollback in the registry, the running copies still use the bad model until you restart them. During the restart, both versions answer. This is one more reason to put the version in each answer. Write down how long a rollback takes.

### Alive and ready

`/live` says that the process works. `/ready` says that it should get requests. Lesson 9.7 (Running a model service) explains why one page cannot do both. Our service opens only when everything is loaded, so here `/ready` mostly reports the version.

One thing does *not* belong in `/ready`: the age of the feature table. All copies read the same table. If it is old, all copies would say "not ready" in the same second, and the router would have nobody left.

### Check the question

```python
class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: int = Field(gt=0, strict=True)
```

`strict=True` refuses `"12345"` in quotes. `extra="forbid"` refuses fields that we do not know. A caller who misspells a field should learn it on the first day, not after a month of ignored values.

Notice what the caller does **not** send: the features. If each caller computed `spend_90d`, we would soon have three versions of it, and the training-serving skew of lesson [10.14](14-training-serving-skew.md). The caller sends the customer number. We look up the rest.

### The answer

| Field | Why |
|---|---|
| `prediction_id` | To find this prediction in the log, and join it to the label later |
| `p` | The chance of buying again |
| `source` | `model` or `fallback` |
| `version` | Which model was loaded |
| `features_as_of` | How old the information is |

The id is new for each request, even if the same customer is asked about twice. Lesson [10.23](23-the-prediction-log.md) stores all this.

## 6. When the model does not answer

The page that shows the chance must open in 500 ms (an example). The rest of the page needs 300 ms. So our service has 200 ms, and after that its answer is worthless, however good it is.

So we need a **time limit**, and something to say when it is over.

### The fallback

A **fallback** is a simpler answer that is nearly always available. We already have one: the recency baseline of lesson [10.1](../beginner/01-a-notebook-is-not-a-product.md), the buy-again rate of the customer's group. `prepare` computes it for each customer and stores it in the feature table, next to the features. It needs no model at the time of the request.

A good fallback must not depend on the thing that failed:

| What fails | What we answer |
|---|---|
| The model is slow, crashes, or returns `NaN` | The stored baseline, marked `fallback` |
| The feature table is more than 7 days old | 503: no answer |
| The customer bought nothing in 90 days | 404: the model was never trained for this case |

Why no fallback for an old table? Because the baseline comes from the same old table. It would be a number with no information behind it, and it would look normal. An honest "I do not know" is better there. A page can handle an empty field.

**Count your fallbacks.** With a good fallback, a completely broken model produces no errors at all. Every request returns status 200. Without the `source` field you may find out weeks later. In lesson [10.22](22-canary.md), a fallback counts as a failure of the model.

### You cannot stop a thread

Here is the natural way to write the time limit:

```python
p = await asyncio.wait_for(asyncio.to_thread(predict, model, row), timeout=0.2)
```

The caller gets an answer after 0.2 seconds. But Python cannot stop a running thread. The [documentation](https://docs.python.org/3/library/asyncio-task.html) says that `wait_for` cancels the *task* (read 23 December 2026). The computation inside the thread goes on, and nobody will read its result.

Do the sum. Something makes each prediction take 10 seconds. Requests still come in at 8 per second. By Little's law (lesson 9.7), the number of threads at work heads for

$$
8 \times 10 = 80
$$

Python's shared pool of threads is smaller than that on most machines, so it fills up. From then on, everything else that needs a thread waits too. One slow model has blocked the whole process.

The repair is a second limit: **how many predictions may run at once**.

```python
if state.running >= max_running:
    return None
state.running += 1
future = loop.run_in_executor(state.pool, predict, state.model, row)
future.add_done_callback(finished)
p = float((await asyncio.wait_for(asyncio.shield(future), time_limit))[0])
```

Our model has its own pool with four threads. If all four are busy, the request goes to the fallback at once, without waiting. `finished` lowers the counter when the thread **really** ends. This is why `shield` is there: without it, `wait_for` would cancel the future at the time limit, and the counter would go down while the thread is still working.

With 10 seconds per prediction, at most four threads are stuck. All callers get the baseline, most of them immediately. When the model recovers, so does the service, without a restart.

## 7. What people use at work

**For a list:** the scheduler that you already have (lesson 10.12), a file or a database table, and nothing else.

**For a service:** FastAPI with Uvicorn, as here, is enough for a small model on ordinary processors. A ready-made model server is worth its extra setup when you have a GPU that must handle many requests together, or many models with the same needs. Cloud providers also run the server for you: lesson 9.31 (Managed endpoints).

Our service has no login, and `serve` listens only on `127.0.0.1`, so only your own machine can reach it. Before anyone else uses it, read lesson 1.31 (Protecting a service).

## 8. The lab

You need the workbook of lesson 10.1. Without it, `prepare --toy` makes an invented shop, so you can see that everything works. Numbers from the invented shop mean nothing.

```bash
uv pip install fastapi uvicorn httpx     # once
python code/service_lab.py prepare
python code/service_lab.py list
```

`prepare` trains a champion if the registry has none. We replay the past: the day is Monday 5 September 2011.

### Part one: the same numbers?

> Run it yourself: `python code/service_lab.py check`

It asks the service about every customer, one request each, and scores the same table in one call. How to read it:

- **"Largest difference" is zero, or tiny** (around 1e-15). Both sides use the same features and the same function. This is the test for skew between your list and your service, so keep it in your release checks.
- **It is larger.** Find the customer. The usual suspects are a different feature table, a different version, or a type that changed on the way.
- **Some answers are fallbacks.** They cannot match. The check allows 10 seconds per prediction, so a fallback here means a real error. Look at the log.
- **Compare the two times.** The gap is the price of handling customers one by one. It includes no network, so a real gap is wider.

### Part two: break it

> Run it yourself: `python code/service_lab.py faults`

First write down the status code and source you expect in each case. Then look at three things:

- **The slow model.** It sleeps for one second. The caller should wait about as long as the time limit, not a second.
- **The crashing model.** The status is still 200. Where in the output can you see that something is wrong? Only in the source and in the error log.
- **The old table.** The model works, and the service still refuses.

### Part three: by hand

Start it with `python code/service_lab.py serve`, and take a number from the list:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" -d '{"customer": 12345}'
```

Then move the alias in the registry while the service runs, and ask again. The version does not change. Restart, and it does.

## 9. Where it breaks

**The fallback becomes normal.** The model got slower after an update, and now half of all answers come from the baseline. No errors, no complaints. Put the share of fallbacks on your dashboard and set an alarm on it.

**The time limit does not cover everything.** Ours covers the model only. If you read features from a database, that call needs its own limit, and the sum of all limits must stay below what the caller allows.

**The table changes under a running service.** We read it once, at the start. Next Monday there is a new table, and our copies still hold the old one until they restart. After seven days they refuse to answer, on purpose. In a real service, load the new table in the background and swap it in one step.

**The caller tries again.** A caller that gives up after 200 ms and sends the request again doubles your traffic at the worst moment. Lesson 11.7 (When parts fail) covers this.

## Exercises

**1. Choose.** For each case, choose a list, a lookup table or a live model, and name the question that decided it. (a) Sort the results of a search that a user just typed. (b) Suggest a delivery day for each product, updated when the warehouse sends its daily file. (c) Decide which invoices a clerk should check by hand tomorrow.

**2. By hand.** A service gets 30 requests per second. Each needs 20 ms of computing. How busy is one worker? The team wants no worker above 50%. How many workers?

**3. By hand.** Customers on the list have a 24% chance to buy in 30 days, spread evenly. The calls take the whole week, on average 2.5 days after the list was made. How many of 100 calls are wasted?

**4. Find the mistake.** A colleague adds a fallback for an old feature table: "use the average chance of all customers". The page shows it like any other number. What goes wrong, and when would it be acceptable?

**5. Build.** Make `/predict` accept up to 100 customers in one request, with one call to the model for all of them. What should happen if one of the 100 is unknown?

<details>
<summary>Answers</summary>

1. (a) Live: the search did not exist before. (b) Lookup table: inputs are known and change once a day, but a shopper waits. (c) List: all invoices are known tonight and nobody waits.
2. $30 \times 0.02 = 0.6$, so 60%. With two workers, 30% each, if each has its own free core.
3. $0.24 \times 2.5 / 30 = 0.02$, so 2 of 100.
4. The page shows the same number for a loyal customer and a lost one, and it looks like a real prediction. It is acceptable if the caller sees `source` and shows it, or if the caller only needs any number to continue, for example to sort a queue.
5. Return an answer for each known customer and a clear mark for the unknown one. If one unknown number fails the whole request, one deleted customer blocks 99 others. Set the upper limit in the type, so nobody sends a million.
</details>

## Check yourself

<details>
<summary>Your service runs the model on each request and reads features that were computed last night. What did you gain over a table of stored answers?</summary>

Nothing in the numbers: same model, same features, same answer. You gain something only when an input is newer than last night.
</details>

<details>
<summary>Why does the service return the version, when the registry already knows the champion?</summary>

The registry knows where the alias points now. A running copy may still hold the version it loaded at its start, and two copies may hold different ones. Only the answer itself can say who gave it.
</details>

<details>
<summary>Every request has a time limit of 200 ms. Why can a slow model still block the service?</summary>

The limit ends the waiting, not the work. The threads keep running and fill the pool. You also need a limit on how many predictions run at once.
</details>

## Summary

- If you know all inputs in advance and nobody waits, write a list. If somebody waits but a day of age does no harm, store the answers in a table.
- A live model pays off only when at least one input is fresh.
- Requests per second times seconds per request tells you how busy a worker is.
- Load once, read the alias once, test one prediction before opening, and name the version in each answer.
- Give the model a time limit **and** a limit on how many predictions run at once. Mark and count the fallbacks.

**Next: [10.21 Shadow: Run It, Do Not Use It](21-shadow.md).** The gate says that a new model is good enough. How do we find out what it does on real requests, without letting anyone depend on it?

## Further reading

- FastAPI, [*Lifespan*](https://fastapi.tiangolo.com/advanced/lifespan/). How to load things before the first request and clean up after the last.
- Python documentation, [*Coroutines and tasks*](https://docs.python.org/3/library/asyncio-task.html). Read `wait_for` and `shield` together.
- Sculley et al., [*Hidden Technical Debt in Machine Learning Systems*](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (2015). Why the model is the small part of a system like this one.
