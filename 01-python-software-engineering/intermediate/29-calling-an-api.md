# 1.29 Calling an API that Fails

A job starts at two in the morning and copies the day's entries from an API. At nine it is still running. There is no error and no log line. At 02:03 the other server stopped answering, and the job has been waiting ever since, because nobody told it when to give up.

Lesson 1.28 showed where a request can fail. Now we write a client that handles it. The difficult part is not trying again. It is knowing when trying again helps, when it is useless, and when it does damage.

By the end you will be able to:

- choose timeouts, and say what each kind does **not** limit
- decide which failures deserve another try
- work out waits with backoff and jitter, and the longest time a call can take
- read a long list page by page without losing items
- repeat a POST without doing the work twice

**You need:** lesson [1.28](28-how-a-request-travels.md), exceptions from [1.7](../beginner/07-errors-and-debugging.md) and generators from [1.8](../beginner/08-files-and-iterators.md). **Time:** about 2.5 hours with the lab.

The client is in [`code/client_lab.py`](../code/client_lab.py). It talks to [`code/flaky_server.py`](../code/flaky_server.py), a server on your own computer that fails on a fixed plan. So you can repeat every failure, and you disturb nobody.

## 1. The simple client

```python
import httpx

def fetch_totals():
    return httpx.get("http://127.0.0.1:8024/totals").json()
```

**httpx** is a library that builds and reads the messages of the last lesson. This function has three faults:

1. It never looks at the status. A 503 with a JSON body comes back as if it were data. `response.raise_for_status()` turns a bad status into an exception.
2. It opens a new connection on every call. An `httpx.Client` keeps connections open and reuses them.
3. One short network problem ends the whole job.

What about the wait? httpx gives up after 5 seconds of silence unless you say otherwise ([its documentation](https://www.python-httpx.org/advanced/timeouts/), checked 23 December 2026). The older library `requests` has no limit by default, and [its documentation](https://requests.readthedocs.io/en/latest/user/quickstart/) warns that a program can hang for ever. Always write the timeout down, so that the reader does not need to know which library does what.

## 2. What a timeout limits

"Timeout" is not one number. httpx has four:

| Timeout | Limits the wait for | If it runs out, the server |
|---|---|---|
| connect | an open connection | has not seen your request |
| write | sending the next piece | may have part of it |
| read | the **next piece** of the answer | may have done all the work |
| pool | a free connection in your own client | has not seen your request |

```python
timeout = httpx.Timeout(10.0, connect=3.0)     # 10 s for the others, 3 s to connect
with httpx.Client(base_url="http://127.0.0.1:8024", timeout=timeout) as client:
    response = client.get("/entries")
```

Connecting takes a few round trips, so a short limit is fine. Reading includes the server's work, so its limit depends on what you ask for. A good source is the server's own record of how long its slowest normal answers take. A limit below that turns good answers into failures. A limit far above it lets one bad server hold up your program.

**The read timeout is not a limit on the whole answer.** It starts again with every piece that arrives. Suppose the limit is 5 seconds and the server sends one byte every 4 seconds. It is never silent for 5 seconds, so the timeout never fires. An answer of 1,000 bytes takes $1000 \times 4 = 4000$ seconds, more than an hour. For a true limit you must watch the clock yourself, as `read_within` in the lab file does: it reads piece by piece and compares the time after each one.

## 3. Which failures deserve another try

Trying again makes sense only if the same request may work a moment later.

| What happened | Try again? | Why |
|---|---|---|
| connection refused or lost, timeout | yes, if repeating is harmless | the cause may pass |
| 429 | yes, after the wait it asks for | you were too fast |
| 502, 503, 504 | yes | overload or a restart |
| 500 | usually not | often a bug that your request triggers every time |
| 400, 404, 422 | no | the same request is wrong again |
| 401, 403 | no | your key will not improve by itself |

500 is a judgement. If the API's documentation says that its 500s pass, add it. Repeating a 404 five times only makes your error message arrive later.

"If repeating is harmless" is the promise from 1.28: GET, PUT and DELETE are idempotent, POST is not. Look back at the last column of the timeout table. After a read timeout you **cannot know** whether the work was done. Section 8 deals with that.

## 4. How long to wait

Trying again at once is a poor idea. If the server is overloaded, you add to the load. So we wait, and wait longer each time. This is **exponential backoff**: the wait after try number $k$, counted from 0, is

$$
\text{wait}_k = \min(\text{cap},\ \text{base} \times 2^k)
$$

With 5 tries and a base of 0.5 seconds:

| After try | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Wait | 0.5 | 1 | 2 | 4 | none, we give up |

The waits add up to 7.5 seconds. There are four waits for five tries. The cap stops the doubling from becoming silly: without it, the wait after try 11 would be $0.5 \times 2^{10} = 512$ seconds.

### Why the wait must be random

Suppose 100 clients are connected when a server restarts. All 100 fail at the same moment. All wait exactly 0.5 seconds, and all come back together. The server gets 100 requests at once, falls over, and the group returns one second later. Backoff alone made the waves rarer, not smaller.

So we pick a random moment between 0 and the calculated wait. This is called **jitter**. Now the 100 clients spread over half a second. Cut that into ten slots of 50 ms, and each slot gets about 10 requests instead of one slot getting 100.

Choosing from the whole range, starting at 0, is called full jitter. On average it halves the waits: about 3.75 seconds in total instead of 7.5. Amazon's engineers [compared several kinds](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) in a simulation, and backoff without jitter was the clear loser.

### When the server tells you

A 429 or 503 may carry a `Retry-After` header. Believe it over your own formula. It has two forms: a number of seconds, such as `120`, or a date, such as `Fri, 31 Dec 1999 23:59:59 GMT`. A client that calls `int()` on it works for months, then crashes on the first date. `parse_retry_after` handles both, and gives `None` for anything it cannot read.

We still add a little jitter on top, because the server may have told everyone the same number.

## 5. What retries can and cannot do

Say a request fails with probability 0.2. If failures are independent, the chance that three tries all fail is

$$
0.2 \times 0.2 \times 0.2 = 0.008
$$

That is 8 in 1,000 instead of 200 in 1,000. It looks wonderful, and the word "independent" does all the work. Real failures come in groups. If the server is down for ten minutes, three tries within two seconds all fail, and the chance is 1, not 0.008. Retries repair short, separate faults. They do not repair an outage. For that, the job must be able to stop, report, and continue later from where it was.

**Retries also multiply.** The app calls service A, A calls B, B calls the database. Each of the three makes up to 3 tries. If the database is down, one click causes $3 \times 3 \times 3 = 27$ calls to it, at the worst possible moment. So retry in **one** layer, normally the one closest to the failure that can still judge whether repeating is harmless, and let the others pass the error on. What this does to a whole system is in lesson 11.7 (When parts fail).

### A limit on everything

How long can one call take? With 5 tries, a limit of 5 seconds each and the waits above: $5 \times 5 + 7.5 = 32.5$ seconds. That is easy to forget when a person is waiting, or when your own caller gave up after 10.

So we add a total limit. Before each wait we ask whether it would end too late. If so, we raise the error now. A quick, clear failure is better than a slow one.

## 6. Build it

```python
RETRY_STATUS = {429, 502, 503, 504}
RETRY_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)

def get_with_retry(client, url, *, params=None, tries=5, base=0.5, cap=8.0,
                   per_try=5.0, total=30.0,
                   sleep=time.sleep, clock=time.monotonic, jitter=random.uniform):
    stop_at = clock() + total
    for attempt in range(tries):
        hint = None
        limit = max(0.1, min(per_try, stop_at - clock()))
        try:
            response = client.get(
                url, params=params, timeout=httpx.Timeout(limit, connect=min(3.0, limit))
            )
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in RETRY_STATUS:
                raise
            failure = error
            hint = parse_retry_after(
                error.response.headers.get("Retry-After"), datetime.now(timezone.utc)
            )
        except RETRY_ERRORS as error:
            failure = error

        if hint is None:
            wait = jitter(0, min(cap, base * 2**attempt))
        else:
            wait = hint + jitter(0, base)
        if attempt == tries - 1 or clock() + wait >= stop_at:
            raise failure
        sleep(wait)
```

(The file has type hints, a progress line, and an error for `tries=0`.) Five details:

- **It is only for GET.** The name says so, and there is no `method` argument to misuse.
- **It names the errors it handles.** A plain `except Exception` would also repeat your own typing mistakes, five times, slowly.
- **The last failure is raised as it was.** The caller sees the real status. Returning `None` would only move the problem.
- **`time.monotonic`, not `time.time`.** The normal clock can be corrected while we wait, even backwards. The monotonic one only goes forward.
- **`sleep`, `clock` and `jitter` are arguments.** A test passes in its own, so it can check the waits 0.5, 1, 2, 4 without waiting 7.5 seconds. This is the idea of a fake from lesson 1.19.

Two weak points remain. `httpx.NetworkError` also covers a wrong host name and a bad certificate, which do not pass by themselves. We pay a few seconds for them. And `total` does not stop an answer that drips, as section 2 explained.

## 7. Long lists come in pages

An API does not send 50,000 entries in one answer. It sends a **page**, and you ask for the next one. There are two common ways to say where you are.

**Offset:** "skip 2, give me 2". Easy to write, and wrong when the list changes while you read. Take entries 1 to 6 and pages of 2:

| Step | List on the server | You receive |
|---|---|---|
| `offset=0` | 1 2 3 4 5 6 | 1 2 |
| someone deletes entry 1 | 2 3 4 5 6 | |
| `offset=2` | 2 3 4 5 6 | 4 5 |
| `offset=4` | 2 3 4 5 6 | 6 |

You never saw entry 3. It moved into a place you had already passed. There was no error, and the total is simply wrong. The opposite happens when somebody adds an entry at the front: everything moves back, and you see one item twice.

**Cursor:** "give me 2 after entry 2". The server's answer contains the cursor for the next page, and none on the last page. After entry 1 is deleted, "after entry 2" still means 3 and 4. Nothing is missed, because the position is tied to an item and not to a count.

```python
def items_by_cursor(client, limit):
    after = 0
    while after is not None:
        page = get_with_retry(client, "/entries", params={"after": after, "limit": limit}).json()
        yield from page["items"]
        after = page["next_cursor"]
```

It is a generator, so only one page is in memory. Treat a real cursor as a sealed ticket: pass it back unchanged, and do not build your own. If you save it after each finished page, a job that stops can continue from there.

A cursor does not freeze the list. An entry deleted or changed behind you stays as you read it. And if the server sorts by something that is not unique, such as the date, it needs a second field to break ties.

**Plan for the rate limit.** With 1,000 calls to make and 60 allowed per minute, send one per second. The last one starts after 999 seconds, which is 16 minutes and 39 seconds. If you send them as fast as you can, you get 429s, and the waits decide your speed. If 17 minutes is too long, ask for larger pages. Faster retries will not help.

## 8. The reply that was lost

You send `POST /entries` for a cinema ticket of 15.00. No answer comes. There are two stories, and from your side they look the same.

![The same silence, with nothing stored or with one entry stored](../images/lost-reply.svg)

If you do not repeat, you may lose the entry. If you do, you may store it twice, and the total for fun becomes 30.00. No timeout and no backoff can solve this, because the missing fact is on the server.

So the client gives the server a way to recognise a repeat. It makes up a random name for the **operation**, called an **idempotency key**, and sends the same key with every try:

```python
key = str(uuid.uuid4())                        # once, before the first try
headers = {"Idempotency-Key": key}
```

The server remembers what it answered for each key:

1. New key: do the work, save the reply under the key, send it.
2. Known key, same content: do nothing, send the saved reply.
3. Known key, other content: refuse. The client has a bug.

`post_entry` in the lab file repeats a POST in this way. Three mistakes undo all of it:

- **Making the key inside the loop.** Every try then looks new. The key belongs to the operation, not to the request.
- **Using the content as the key.** Two bus tickets of 3.00 on the same day are two real purchases.
- **Saving the entry and the key in two separate steps.** If the server stops between them, the entry exists but the key does not. Both must be saved together or not at all. Databases can do that, with a transaction: see lesson 3.6 (Changing data safely). Lesson [1.32](32-a-service-with-a-database.md) builds it for our service.

The key works only if the server supports it. A header that the server ignores gives you nothing but false confidence. Read the API's documentation, also for how long keys are kept. [Stripe](https://docs.stripe.com/api/idempotent_requests), for example, says that its first API version may remove keys once they are at least 24 hours old (checked 23 December 2026). The header name is common, but it is still a [draft](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/), not a finished standard.

Without such support, look before you repeat: ask for the day's entries and see whether yours is there. This is weaker, because the first request may still be on its way.

## 9. What to use at work

- **`httpx.HTTPTransport(retries=2)`** repeats only when the connection could not be opened. The server never saw the request, so this is safe even for POST. It does not react to a 503 or a read timeout.
- **`tenacity`** puts the retry rule in a decorator, for any function:

```python
@retry(
    retry=retry_if_exception_type(RETRY_ERRORS),
    wait=wait_random_exponential(multiplier=0.5, max=8),
    stop=stop_after_attempt(5) | stop_after_delay(30),
    reraise=True,
)
def fetch_totals(client): ...
```

Never use a bare `@retry`. Its documented default is to repeat for ever, without waiting. Also, this rule knows nothing about `Retry-After` or status codes. You must add that.

- **The service's own library**, if it has one. Read what it already repeats before you wrap your own retries around it. Otherwise you have built the multiplication of section 5.

Our own function is about 40 lines and does exactly what we can explain. For one API that is a fair choice.

## 10. Lab: a server that fails on plan

Start the server in one terminal: `uv run code/flaky_server.py`. Then, in a second one:

> Run it yourself: `uv run --with httpx python code/client_lab.py recovers`, then the same with `busy`, `down`, `missing`, `slow`, `drip`, `pages` and `repeat`.

Before each run, write down how many tries you expect and how it ends. The lab uses 3 tries.

| Case | The server's plan | Look at |
|---|---|---|
| `recovers` | 503, 503, then 200 | the two waits, and whether each stays under its limit |
| `busy` | 429 with `Retry-After: 2`, then 200 | whether the wait is at least 2 seconds |
| `down` | always 503 | the last error, and how long giving up took |
| `missing` | always 404 | whether there is any wait at all |
| `slow` | silent for 8 seconds | which exception ends each try, and the total time |
| `drip` | one byte every half second | the 6-second limit, although no read timeout fires |
| `pages` | entry 1 is deleted after page one | which id is missing, and in which list |
| `repeat` | stores the first POST, then drops the reply | the count without a key and with one |

How to read it. If `missing` waits, your list of statuses is too wide. If `busy` waits less than 2 seconds, the header was not read. In `pages`, compare with the table in section 7. In `repeat`, more than one stored entry means that the repeat was treated as new work.

Now change one thing at a time. Set the server's `/recovers` plan to three 503s, and see that 3 tries are no longer enough. Then set `per_try=10` for `slow`. If it now succeeds, the server was never broken, and your limit was too short. The server's terminal may show a broken pipe error when a client leaves early. That is normal here.

This lab is kind to us. One client talks to a server on the same machine, and the plan is fixed. It shows that the logic is right. It cannot tell you which timeouts suit a real API.

## Exercises

**1. Predict.** `get_with_retry` runs with `tries=4`, `base=1`, and a jitter that always returns the upper end. The server's plan is 503, 503, 404, 200. Which waits happen, and how does it end?

**2. Work out.** Base 1 second, cap 8 seconds, 6 tries. List the waits without jitter and add them up. What is the average total with full jitter? What is the longest the call can take if each try may use 5 seconds and there is no total limit?

**3. Repair.** Find four mistakes.

```python
def save(client, entry):
    while True:
        try:
            key = str(uuid.uuid4())
            return client.post("/entries", json=entry, timeout=None,
                               headers={"Idempotency-Key": key})
        except Exception:
            time.sleep(1)
```

**4. Write.** Test, without a server and without waiting, that `get_with_retry` obeys `Retry-After: 2`. Use `httpx.MockTransport`, which calls your function instead of the network.

**5. Design.** A nightly job copies 50,000 entries. Pages hold 100, and the API allows 100 calls per minute. How long does it take at least? What do you do about timeouts, a stop in the middle, and an outage of one hour?

<details>
<summary>Answers</summary>

**1.** It waits 1 second, then 2 seconds, then gets the 404 and raises at once. The 200 is never asked for.

**2.** 1, 2, 4, 8, 8, together 23 seconds. With full jitter the average is half, 11.5 seconds. The longest is $6 \times 5 + 23 = 53$ seconds.

**3.** The key is made inside the loop, so each try is a new operation. `timeout=None` can wait for ever. `while True` with `except Exception` never gives up, and also repeats programming mistakes. The status is never checked, so a 422 or 503 is returned as if the entry were saved. (The fixed wait of 1 second without jitter is a fifth.)

**4.**

```python
def test_obeys_retry_after():
    replies = [httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200)]
    transport = httpx.MockTransport(lambda request: replies.pop(0))
    waits = []
    with httpx.Client(transport=transport, base_url="http://test") as client:
        response = get_with_retry(client, "/x", sleep=waits.append, jitter=lambda low, high: 0)
    assert response.status_code == 200
    assert waits == [2.0]
```

`sleep=waits.append` writes the wait down instead of waiting. The jitter of 0 makes the result exact.

**5.** 500 pages at 100 per minute take about 5 minutes. Use a cursor and save it after each stored page, so that a restart continues there. Storing a page twice must be harmless, because the job may stop after storing and before saving the cursor. Set connect, read and total limits on each call. An hour's outage is not a case for retries inside the call: fail, report it, and let the scheduler start the job again later.
</details>

## Check yourself

<details>
<summary>A read timeout of 5 seconds is set, and a call takes ten minutes. How?</summary>

The limit is for the silence between two pieces. A server that sends a little every few seconds never breaks it.
</details>

<details>
<summary>Why is backoff without jitter not enough?</summary>

Clients that failed together also return together. Longer waits make the waves rarer, but each wave is as large as before.
</details>

<details>
<summary>After which timeout may you repeat a POST without a key?</summary>

After a connect timeout, because the server never saw the request. After a read timeout the work may be done.
</details>

## Summary

- Write every timeout down. A read timeout limits silence, not the whole answer.
- Try again only after failures that may pass, and only when repeating is harmless.
- Wait longer each time, at random, and obey `Retry-After`. Set a total limit, and retry in one layer only.
- Use a cursor when the list can change. An offset can skip items without any error.
- No reply does not mean no work. An idempotency key, made once per operation, lets the server recognise a repeat.

**Next: [1.30 A Web API with FastAPI](30-fastapi-and-validation.md).** We change sides and build the server, starting with input that nobody should trust.

## Further reading

- Marc Brooker, [*Timeouts, retries, and backoff with jitter*](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter). How Amazon chooses timeouts, and why five layers of three tries give 243 calls.
- [Google's SRE book, *Addressing Cascading Failures*](https://sre.google/sre-book/addressing-cascading-failures/). The section on retries, from the side of the overloaded server.
- [httpx: timeouts](https://www.python-httpx.org/advanced/timeouts/) and [exceptions](https://www.python-httpx.org/exceptions/). The exact meaning of each limit and error.
- [tenacity](https://tenacity.readthedocs.io/en/latest/). All ways to stop and wait.
