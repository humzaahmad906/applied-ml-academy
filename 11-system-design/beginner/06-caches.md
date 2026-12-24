# 11.6 Caches

Imagine a shop that puts a cache in front of its database. Pages get fast. The database is nearly idle now, so the team moves it to a smaller and cheaper machine. Then somebody restarts the cache for a small update, and the whole shop goes down.

The cache was added to save time. Without a decision by anyone, it became a part that the shop cannot live without. A short sum would have shown it.

By the end you will be able to:

- work out what a hit rate gives you, and what it does not
- choose a size and an expiry time
- stop a crowd from asking for the same missing value at once
- check whether your system survives an empty cache
- write a key that never gives one user the answer of another

**You need:** lesson [11.5](05-queues.md) for what happens when load passes the limit. **Time:** about 2 hours with the lab.

The code is in [`code/cache_lab.py`](../code/cache_lab.py). It needs only plain Python.

## 1. What a hit rate buys

A **cache** is a small, fast store that keeps answers we may need again. If the answer is there, that is a **hit**. If not, it is a **miss**: we ask the slow source, and keep the answer. The **hit rate** $h$ is the share of requests that are hits.

Say a hit takes 5 ms, and a miss takes 200 ms in total, including the look into the cache. The average is

$$
h \times 5 + (1 - h) \times 200
$$

| Hit rate | Average time | Requests that reach the database, of 1,000 a second |
|---|---|---|
| 0% | 200 ms | 1,000 |
| 80% | $4 + 40 = 44$ ms | 200 |
| 90% | $4.5 + 20 = 24.5$ ms | 100 |
| 95% | $4.75 + 10 = 14.75$ ms | 50 |

From 80% to 90% sounds like a small step. It halves the work of the database. **The load behind a cache depends on the misses**, so think in misses: 20%, 10%, 5%.

**The slow requests stay slow.** At a hit rate of 90%, one request in ten still takes 200 ms. So the slowest 1% take 200 ms, exactly as before. If your promise is about the slowest 1%, you must make the miss itself faster.

**A small drop is a big event.** If the hit rate falls from 95% to 90%, the dashboard shows a line that hardly moves. The database gets twice the work.

## 2. What fits, and what to throw out

When a cache is full, something must go. The usual rule is **LRU**, "least recently used": drop the key that nobody has asked for the longest.

By hand, with two places and the requests A B A C A B:

| Request | Result | In the cache afterwards, oldest first |
|---|---|---|
| A | miss | A |
| B | miss | A, B |
| A | hit | B, A |
| C | miss, drops B | A, C |
| A | hit | C, A |
| B | miss, drops C | A, B |

Two hits from six requests. In the third step, a hit changes the order. That saves A when C arrives.

LRU bets that what was used a moment ago will be used again soon. That bet can fail badly. Ask for A B C A B C with two places. Each key is dropped just before it is needed, and there are no hits at all. This happens in practice when a nightly job reads every product once. It pushes out everything that people want.

### How big should it be?

That depends on how unevenly the items are wanted. Say there are 1,000 items, and item number $r$ on the list of favourites is asked for in proportion to $1/r$. The sum $1 + 1/2 + \dots + 1/n$ is close to $\ln n + 0.577$.

A cache that holds the 100 favourites then catches

$$
\frac{\ln 100 + 0.577}{\ln 1000 + 0.577} = \frac{5.18}{7.48} = 69\%
$$

A tenth of the items brings 69% of the hits. If all 1,000 were equally popular, the same cache would catch 10%. So first find out how uneven your requests are. Take a log of one day, count each key, sort, and add up.

The 69% is a ceiling for this kind of traffic, because it assumes that the cache knows the favourites in advance. LRU must find them, and it wastes places on items that are asked for once.

Bigger caches also give less and less. In our example, 100 more places add about 9 points, and the remaining 800 add the last 22. Stop when the next gigabyte saves less than it costs.

## 3. How old may an answer be?

A cached answer is a copy. The original can change. The simplest protection is an **expiry time**: after $T$ seconds, the copy no longer counts. It is often called TTL, time to live.

Do not begin with the number of seconds. Ask first what goes wrong if the answer is old:

| Data | If it is ten minutes old | So |
|---|---|---|
| product photo | nothing | keep it for hours |
| price in a list | a small surprise | minutes, and read the real price at checkout |
| "3 left in stock" | a few disappointed buyers | seconds, and check at checkout |
| may this person see this file? | a leak | do not cache, or seconds, with a way to clear it |

The rule for the middle rows: **show from the cache, decide from the source.**

### What expiry does to the hit rate

One key is asked for $r$ times a minute, and we keep it for $T$ minutes. A cycle starts with a miss. During the next $T$ minutes there are $rT$ requests on average, all hits. The next one after that is the miss that starts a new cycle. So each cycle has 1 miss and $rT$ hits:

$$
h = \frac{rT}{1 + rT}
$$

(This assumes that the cache is large enough and that a refill takes no time.) A key wanted twice a minute and kept for 5 minutes gives $10 / 11 = 91\%$. Kept for 30 seconds, it is $1 / 2 = 50\%$.

Now add the user to the key, because the page says "Hello, Ana". With 1,000 users, each key is asked for 1,000 times less often: $r = 0.002$, so $rT = 0.01$ and $h = 1\%$. One word in the key took the cache away. Split the page: cache the shared part for everyone, and add the personal part separately.

### Clearing a value when it changes

You can also delete the copy at the moment the original changes. Then you may use a longer expiry. But it does not replace the expiry. Look at two requests that happen at the same time:

| Step | Reader | Writer | Cache |
|---|---|---|---|
| 1 | misses, reads price 10 from the database | | empty |
| 2 | | sets the price to 12 | empty |
| 3 | | deletes the key | empty |
| 4 | stores 10 | | 10, and wrong |

Every step was correct on its own. With an expiry of ten minutes, the mistake lasts ten minutes at most. Without one, it lasts until somebody complains. So **always set an expiry**, even if you also delete.

## 4. A crowd at one key

The front page is one key. It is asked for 500 times a second, and building it takes 200 ms. At noon it expires.

The first request misses and starts to build. The second arrives 2 ms later. The page is not ready, so this is a miss too, and it starts the same work. This goes on until the first one is done:

$$
500 \times 0.2 = 100 \text{ database calls for one value}
$$

If the database has 10 connections, those 100 calls keep all of them busy for $100 \times 0.2 / 10 = 2$ seconds. The rest of the shop waits. This is a **cache stampede**. And if the calls slow each other down, the page takes longer to build, and more requests join the crowd.

### Only one builds

The repair is to let one request do the work, while the others wait for its result:

```python
def get(self, key):
    entry = self.fresh(key)
    if entry:
        return entry[0]
    with self.guard:
        lock = self.locks.setdefault(key, threading.Lock())
    with lock:
        entry = self.fresh(key)                # look again: somebody may have filled it while we waited
        return entry[0] if entry else self.refill(key)
```

A **lock** lets one thread in at a time. There is one lock for each key, so a slow front page does not hold up the product pages. The line that matters is the second look. Without it, the 99 waiting threads would enter one after the other, and each would build the page again. (The script has two more lines here, which switch the lock off for the comparison.)

This works inside one program. With 20 web servers you get up to 20 builds and not 100, which is often good enough. To get down to one, the cache itself must hand out the right to build. Facebook described this in 2013 under the name **leases**. For a set of keys that suffered most from crowds, the peak rate of database queries fell from 17,000 to 1,300 a second ([Scaling Memcache at Facebook](https://www.usenix.org/system/files/conference/nsdi13/nsdi13-final170_update.pdf), section 3.2.1).

If the builder hangs, everyone waits for it. So give the build a time limit.

### Nobody waits

Or keep two times for each value: after the first it is *old*, after the second it is *gone*. When a request finds an old value, it gets that value at once, and one request in the background builds a new one. If the database is down, you can go on serving the old value for a while. Web caches know this as `stale-while-revalidate` and `stale-if-error` ([RFC 5861](https://www.rfc-editor.org/rfc/rfc5861)).

The price is that some users see an older value. For a front page that is fine. For a permission it is not.

### Many keys at once

If a job fills 50,000 keys at midnight and all live one hour, they all expire at one o'clock. Give each a random life, for example between 50 and 70 minutes.

## 5. The empty cache

Back to the shop. At its peak it gets 1,000 requests a second, and the hit rate is 90%. So the database sees 100 a second. The team bought one that can carry 300, three times what it needs.

![A normal day and the moments after a restart](../images/cache-restart.svg)

After the restart nothing is in the cache. At first, all 1,000 requests a second go to the database: **ten times its normal load**, and more than three times its limit. By lesson 11.5, a line grows by 700 every second. After one minute, 42,000 requests are waiting, and a new one would wait $42{,}000 / 300 = 140$ seconds. Users give up long before that.

Misses should fill the cache again, so why does it not recover? If the web server gives up after two seconds and drops the late answer, nothing is ever stored, and the next request misses again. The system can stay down with the same traffic that it carried an hour before.

In general, the load is multiplied by

$$
\frac{1}{1 - h}
$$

That is 5 at 80%, 10 at 90%, 20 at 95%. **The better your cache, the worse its loss.** Amazon's engineers call such a service "addicted to its cache" ([Caching challenges and strategies](https://aws.amazon.com/builders-library/caching-challenges-and-strategies/), read 23 December 2026).

### What to do about it

First decide which kind of cache you have. If the database can carry everything without it, the cache only saves time, and a restart is a slow minute. If not, the cache is part of your capacity, and you need at least the first two of these:

1. **A limit in front of the database.** Let 300 a second through and refuse the rest quickly. Each answer that gets through fills one key. If 20,000 keys make up most of the traffic, they are back after $20{,}000 / 300 = 67$ seconds at the earliest.
2. **More than one cache machine.** With ten, losing one loses a tenth of the hits: $900 / 10 = 90$ more requests, so the database sees 190. It can carry that. Restart them one at a time, and wait in between until the hit rate is back.
3. **Warm it first.** Before you send traffic to an empty cache, load the most popular keys from yesterday's log.
4. **A larger database.** Simple, but you pay for it every month.

Point 2 has a trap. How does a web server know which machine holds a key? The obvious way is a number made from the key, and the remainder after dividing by the count of machines. With key number 25: $25 \bmod 10 = 5$, so machine 5. Lose one machine and it is $25 \bmod 9 = 7$, so machine 7, which has never seen this key. In each block of 90 numbers, only 0 to 8 have the same remainder for 10 and for 9. So 9 in 90 stay, and **90% of the keys move**.

A better way gives every machine a score for each key, and the highest score wins:

```python
def by_highest(key, machines):
    return max(machines, key=lambda name: number(f"{name}|{key}"))
```

If a machine disappears, only its own keys get a new winner, so about 10% move. This is called rendezvous hashing. Consistent hashing is another method with the same aim. Check which one your cache client uses.

## 6. The key

A cache cannot know that an answer belongs to someone else. So the key must hold **everything that changes the answer**.

The dangerous case is easy to write. The key is `"recent-orders"`, and the function reads the user from the session. In testing there is one user, and all is well. In production, Ana opens the page first, and for the next five minutes everyone sees Ana's orders. Nothing crashes, and the log shows only hits.

We make this mistake hard to write:

```python
def cache_key(kind, *, who, version, **inputs):
    text = json.dumps([kind, who, version, inputs], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()
```

`who` has no default, so forgetting it stops the program. For a shared answer you must write `who="everyone"`, and a reviewer sees it. `sort_keys` makes sure that the same inputs in another order give the same key.

If access depends on a group, put the group in the key. If access can be taken away at any moment, check the permission **before** you look into the cache, every time.

### Caches in front of a model (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Predictions, features and embeddings can be cached like anything else. The key then needs the **model version** and the version of the code that prepares the input. Otherwise users keep getting last week's model, and any comparison of the two versions is spoiled.

Put this together with section 5. A new model version means new keys, and new keys mean an empty cache. **Releasing a model is a cache restart.** If 90% of the predictions came from the cache, sending all traffic to the new version multiplies the work of the model servers by ten. Move the traffic in small steps, and let the new keys fill at each one. At a 1% share, the new version misses at most 10 of 1,000 requests a second.

For language models there are two special caches. The one that saves the reading of a shared prompt start is in [lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md). The ones that store whole answers, for equal or similar questions, are in [lesson 7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md).

## 7. The tool you will use

Many teams use **Redis**, a store in memory that all web servers share. Two of its settings matter here ([its page on eviction](https://redis.io/docs/latest/develop/reference/eviction/), read 23 December 2026):

- `maxmemory-policy` says what to drop when it is full. With `noeviction` it drops nothing and answers new writes with an error. That is wrong for a cache. `allkeys-lru` is the LRU of section 2.
- Its LRU is approximate. It looks at a few random keys and drops the oldest of those, because exact order for every key costs memory.

A small cache inside your own program, such as Python's `functools.lru_cache`, needs no network. But every server then has its own copy, and `lru_cache` has no expiry time.

For each kind of key, watch the miss rate, the calls that reach the source, and the age of what you serve.

## 8. The experiments

> Run it yourself: `python code/cache_lab.py`

**1. Popularity, size and rule.** There are 10,000 items, wanted in proportion to $1/r$ or all equally, and three cache sizes. We compare LRU with a rule that drops a random key, on the same requests. No cache is the zero line, and the best fixed set is the ceiling. The first half of each run only fills the cache. The ranges come from five seeds. With flat popularity, no rule should beat the share of items that fit. If LRU leads by little on uneven traffic, then the size matters more than the rule. This traffic has no trends and real traffic does, so test on your own log too.

**2. Expiry.** One key, and the formula from section 3 beside a simulation. The third row is the key with a user in it.

**3. A crowd, on paper.** Count the calls with and without sharing the refill, and how long the database is busy with them.

**4. A crowd, for real.** Fifty threads ask for one missing key. Remove the second look in `get`, and run it again. Watch the count.

**5. The restart.** Database calls in each second before and after the cache is emptied. The simulated database never gets slow, so the real thing is worse than this. The last two lines count the keys that move when one of ten machines is lost.

## 9. Where it breaks

**Caching "not found".** Someone asks again and again for products that do not exist. Each request is a miss. Store "does not exist" too, for a short time.

**Caching an error.** The database fails for one second, and the empty answer is stored for an hour. Store only good answers.

**One key too popular.** A single key gets more requests than one cache machine can carry, and adding machines does not help, because the key lives on one of them. Keep a copy of the top few keys inside each web server for a second or two.

**Hiding a slow query.** The hit rate is good, so nobody repairs the query that takes 8 seconds. A cache adds old data and new failures, so try first to make the source faster.

## Exercises

**1. By hand.** A cache has three places and uses LRU. The requests are A B C A D B A. How many hits? What is in the cache at the end?

**2. The sums.** A service gets 400 requests a second. A hit takes 2 ms and a miss 100 ms. The hit rate is 95%. What is the average time, and what does the database see? And at 85%?

**3. Expiry.** A key is asked for 6 times a minute. You want at least 90% hits. How long must you keep it? Two minutes is the oldest the product manager accepts. Does that work?

**4. Find the faults.** A service caches a personal product list like this. Name at least three.

```python
key = f"recommendations:{user_id}"
items = cache.get(key)
if not items:
    items = model.predict(user_id)
    cache.set(key, items)
```

**5. Decide.** Your model service has a cache with a hit rate of 80%. It costs \$200 a month and saves four of five model servers at \$700 each. A colleague says the cache saves \$2,600 a month. What is missing from this sum?

<details>
<summary>Answers</summary>

**1.** A, B and C miss. A hits. D misses and drops B, the oldest. B misses and drops C. A hits. So there are 2 hits, and D, B and A are in the cache.

**2.** At 95%: $1.9 + 5 = 6.9$ ms, and the database sees 20 a second. At 85%: $1.7 + 15 = 16.7$ ms and 60 a second, three times as much.

**3.** $rT / (1 + rT) = 0.9$ gives $rT = 9$, so $T = 1.5$ minutes. Two minutes gives $12 / 13 = 92\%$, so it works.

**4.** There is no model version in the key, so a new model does not show (this one is from the optional part). There is no expiry, so the list is never renewed. An empty list counts as a miss, so for users without recommendations the model runs every time: test for `None` instead. Nothing stops several requests from one user from starting the same work.

**5.** $4 \times 700 - 200 = 2{,}600$ is right on a normal day. But with one server left, an empty cache brings five times the load. (So does each new model version, as the optional part shows.) Either you keep some spare servers, or you accept refusals while it fills. The saving shrinks by the servers you keep.
</details>

## Check yourself

<details>
<summary>The hit rate fell from 98% to 96%. Is that worth a look?</summary>

Yes. Misses went from 2% to 4%, so the source does twice the work.
</details>

<details>
<summary>You delete the key on every change. Why still set an expiry?</summary>

A reader can fetch the old value just before the change and store it just after the delete. Without an expiry, that old value stays.
</details>

## Summary

- The work behind a cache follows the misses. From 80% to 90% hits, it halves.
- Choose the expiry from the damage an old answer does. Show from the cache, decide from the source.
- Let only one request refill a key, and spread the expiry times.
- Losing a cache multiplies the load by $1 / (1 - h)$. Put a limit in front of the source, and practise the restart.
- The key holds everything that changes the answer: who is asking, and for a model, which version.

**Next: [11.7 When Parts Fail](07-when-parts-fail.md).** An empty cache was one failure. Now we plan for all of them, including the ones that our own repairs make worse.

## Further reading

- Nishtala et al., [*Scaling Memcache at Facebook*](https://www.usenix.org/system/files/conference/nsdi13/nsdi13-final170_update.pdf) (2013). Leases, stale values and cold caches.
- Amazon Builders' Library, [*Caching challenges and strategies*](https://aws.amazon.com/builders-library/caching-challenges-and-strategies/).
