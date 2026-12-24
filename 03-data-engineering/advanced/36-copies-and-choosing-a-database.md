# 3.36 Copies of Data, and Which Database to Choose

Mossgate Plants has one database on one machine. One evening the machine dies, and the shop is closed until it is repaired. So the owner buys a second machine that holds a copy.

A week later a customer changes their address, presses "save", and the next page shows the old one. Nothing is broken. The page was read from the copy, and the copy was a moment behind.

As soon as data lives in two places, you must decide what happens when they disagree. That is the first half of this lesson. The second half asks when another *kind* of database is worth having.

By the end you will be able to:

- say what a late copy can show, and let users see their own changes
- work out by hand whether a read must meet the latest write
- state CAP and PACELC correctly, and explain why a majority matters
- choose a kind of database from the questions you will ask it
- say when one query over several databases makes sense

**You need:** transactions ([3.6](../beginner/06-writing-and-transactions.md)), table design ([3.7](../beginner/07-schema-design.md)) and the write-ahead log ([3.21](../intermediate/21-write-ahead-log-and-isolation.md)). **Time:** about 2.5 hours with the lab.

The code is in [`code/quorum_lab.py`](../code/quorum_lab.py). It needs only Python.

## 1. One leader, and copies that follow

The common design has one **leader** (also called the primary). It takes all writes. Every other copy is a **follower** (a standby, or replica). It receives the leader's write-ahead log from lesson [3.21](../intermediate/21-write-ahead-log-and-isolation.md) and repeats the changes in the same order. Followers may answer reads.

![The leader takes the writes and sends its log to two followers, one of them two changes behind](../images/leader-and-followers.svg)

The two arrows back to the writer are the whole difference between asynchronous and synchronous.

When does the leader say "saved" to the user?

| | Asynchronous | Synchronous |
|---|---|---|
| The leader waits for | its own disk | its own disk and a follower |
| Cost of a write | nothing extra | at least one trip to the follower and back |
| If the leader burns down | the newest writes can be lost | a confirmed write is on two machines |
| If the follower stops | writes go on | writes wait |

Postgres is [asynchronous by default](https://www.postgresql.org/docs/current/warm-standby.html).

**How much can be lost?** The time by which a follower is behind is its **lag**. Say 50 orders arrive per second and the lag is 2 seconds (example values). If the leader dies now, $50 \times 2=100$ confirmed orders are gone.

**What does waiting cost?** Say the follower is on another continent and a round trip takes 80 ms (an example value). Each write now takes at least 80 ms longer. Different rows can wait side by side. But Postgres [keeps the locks of a transaction until the follower has confirmed](https://www.postgresql.org/docs/current/warm-standby.html). So writes to *the same* row must queue, and that row can change at most $1000 / 80=12.5$ times per second.

The last row has a trap. With one synchronous follower, two machines must work for each write, so writes stop *more* often than before. Use two followers and wait for any one of them. In Postgres: `synchronous_standby_names = 'ANY 1 (s1, s2)'`.

## 2. Reading your own writes

Our customer wrote to the leader and read from a follower. Three repairs are common.

**Always read from the leader.** Correct, but the followers no longer take any load.

**Read from the leader for 10 seconds after a write.** The 10 is a guess about the lag. When a follower is 30 seconds behind, a customer who comes back after 20 seconds sees the old address again.

**Remember a position.** After the write, the program notes the leader's place in the log, for example in the user's session. Before a read, it asks the follower: have you got this far? If not, wait a little, then go to the leader.

Postgres 19, released on 19 November 2026, has [a command for this](https://www.postgresql.org/docs/current/sql-wait.html):

```sql
-- on the leader, after the UPDATE has committed: note this value
SELECT pg_current_wal_insert_lsn();

-- on the follower, as the first statement
WAIT FOR LSN '0/0306EE20' WITH (TIMEOUT '500ms');
SELECT city FROM customers WHERE customer_id = 1;
```

The value is an example. When the time is over the command raises an error, and your program asks the leader. Without a timeout it waits for ever. (Page read on 23 December 2026.)

There is a second surprise. A user reloads a page, and the request goes to a different follower, which is further behind. The new order has vanished. Time ran backwards. Remember the position of the last *read* too, or send each user always to the same follower.

The rule for everything else: **decide from a copy only what you may decide on old data.** Whether the last fern is in stock belongs on the leader, in the transaction that sells it.

## 3. Without a leader: count the copies

Some databases have no leader. A write goes to several copies at once, and so does a read. Dynamo, [described by Amazon in 2007](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf), made this design well known, and Cassandra follows it.

Let $N$ be the number of copies, $W$ how many must confirm a write, and $R$ how many are asked in a read. Every value carries a version, and a read believes the newest one that it finds.

**When must a read meet the latest write?** Look at five copies with $W=3$ and $R=3$. Together they take 6 places. There are only 5 copies, so at least one is in both groups.

$$
W + R > N
$$

If this holds, the groups overlap, whichever copies they are. Such groups are called **quorums**.

![Five copies: a write on copies 1 to 3 and a read from copies 3 to 5 share copy 3](../images/quorum.svg)

### Count it by hand

Take $N=3$, with copies A, B and C, and $W=1$, $R=1$. The write is on one of 3 copies and the read asks one of 3: 9 combinations. In 3 of them it is the same copy. The other **6 of 9** give an old value.

Now $W=2$, $R=1$. For each write, one copy is left out. Only a read of that copy is old: **3 of 9**.

With $W=2$, $R=2$: a write on A and B leaves only C, and a read needs two copies. So **0 of 9**.

This tells you what *can* be old, not how often. Usually the other copies receive the write soon afterwards.

The numbers also decide which failures you survive. A write works while at most $N-W$ copies are down, and a read while at most $N-R$ are. So $W=3, R=1$ gives fast reads, but one dead copy stops all writes. $W=2, R=2$ survives one failure for both.

### What the rule does not promise

$W+R>N$ does not make three machines behave like one.

**A failed write can be seen.** A write needs 2 copies, reaches only A, and then the network fails. The user is told "error". But A keeps the new value. A read of A and B shows it. A later read of B and C does not. The new value appears and vanishes. The repair is to let each read write the newest value back to a quorum *before* it answers.

**Two writes at once.** Two people change the same row through different copies. Cassandra [compares timestamps and the last one wins](https://cassandra.apache.org/doc/latest/cassandra/architecture/dynamo.html). The other write is dropped without an error, and if one clock is wrong, the wrong one may be dropped. Dynamo could hand both versions to the application to merge. Its authors say openly that in merged shopping carts, deleted items could come back.

## 4. CAP, said correctly

People often say "consistency, availability, partition tolerance: pick two". That is misleading. Say the shop has a copy in London and one in Leeds. The cable between them is cut. This is a **partition**: both sides run but cannot talk. One fern is left. One customer on each side presses "buy". There are only two kinds of answer:

- **Refuse.** At least one side says "not now". A working server has turned a customer away.
- **Answer.** Both sides sell, and one fern has two buyers.

There is no third way, because neither side can know what the other did. That is the whole theorem. [Gilbert and Lynch proved it in 2002](https://www.comp.nus.edu.sg/~gilbert/pubs/BrewersConjecture-SigAct.pdf), with strict meanings:

- **Consistent** means that the copies behave like *one* copy, where every read sees all writes that finished before it. This is called **linearizable**. It is not the C of ACID, which is about valid data.
- **Available** means that *every* server that has not failed must answer every request. It is not "99.9% of the time".

**So you do not pick two of three.** You cannot choose that cables never break. You choose what to do *while* one is broken.

**"Not available" is not "down".** Cut off one of 3 copies. The two others are still a majority and serve their users correctly. Only the lonely copy must refuse. By the strict definition the system is not available, and yet most customers notice nothing.

**It is a choice for each operation.** Accept a review on both sides and merge later. Refuse the sale of the last fern. Ask what a wrong answer costs, and what no answer.

### PACELC: the other days

Cables are fine on most days. But section 1 showed a choice on every write: wait for the copy, or answer fast. [Daniel Abadi put both into one phrase](https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf) in 2012: if there is a **P**artition, choose **A**vailability or **C**onsistency, **E**lse choose **L**atency or **C**onsistency.

You can often choose per request. In DynamoDB, [reads may be old by default](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/HowItWorks.ReadConsistency.html), and a strongly consistent read costs twice as much. So be careful with labels such as "Postgres is CP". They depend on the settings.

## 5. Who is the leader now?

The leader does not answer. Is it dead, or is only the network slow? From outside the two look the same. If the follower takes over and the old leader was alive, two machines accept orders. This is called **split brain**. The Postgres manual [warns](https://www.postgresql.org/docs/current/warm-standby-failover.html) that it leads to "confusion and ultimately data loss", and says that you need a way to tell the old leader that it is no longer in charge.

The solution is a majority. **Consensus** means that machines agree on one decision, even if some fail or messages are lost. **Raft** is [an algorithm for it that was designed to be understood](https://raft.github.io/raft.pdf). Its main ideas:

1. Time is cut into numbered **terms**. In each term a server gives its vote to at most one candidate.
2. A candidate needs votes from a **majority of all servers**, not only of those that answer. Two candidates cannot both have a majority, because two majorities share a server, and that server voted once.
3. The leader sends each new log entry to the others. The entry is **committed** when a majority has stored it. Only then does the user hear "saved".
4. A server refuses its vote to a candidate whose log is *behind its own*.

Rule 4 protects the data. Take five servers, A to E. An entry on A, B and C is committed. A dies, and E, which lacks the entry, asks for votes. D and E itself say yes. B and C say no, because they have more. That is 2 of 5, and E needs 3. If B asks, it gets B, C, D and E. So the new leader has the entry.

An old leader that was only cut off cannot commit anything, because it no longer reaches a majority.

**How many servers?** The majority of 3 is 2, so 1 may fail. The majority of 4 is 3, so again only 1 may fail. The fourth server costs money and adds nothing. [etcd's page](https://etcd.io/docs/v3.6/faq/) recommends an odd number, and at most seven, since each write has to reach more machines (read on 23 December 2026).

Do not write your own. Look for it inside any database that promises to replace its leader without losing confirmed writes.

## 6. The lab

> Run it yourself: `python code/quorum_lab.py`

The script tries every case, so no range is needed.

**Quorum.** Old reads for each $W$ and $R$, with 3 and 5 copies. Mark the rows where you expect 0 first. If a row with $W+R>N$ is above 0, there is an error in the code.

**Vanish.** One write has reached a single copy. We count the pairs of reads in which the second is older than the first. Without writing back this must be above 0, *although* $W+R>N$. With it, 0.

**Lag.** Three ways to read after a write, for 20 invented pairs of waiting time and lag. Which one gives old data, which one sends many reads to the leader, and which one makes the user wait? The fixed window should fail in one pair. Find it on paper first.

**Vote.** For 1 to 5 servers with a new entry, it holds every election and counts the winners that lack the entry. With rule 4, this must be 0 from 3 servers on. With 1 or 2 it may be higher, and that breaks no promise, since nobody was told "saved". Then look at the same count without rule 4.

The lab leaves out what makes this hard: late messages, wrong clocks, servers that forget. The full Raft also has a further rule for entries from older terms.

## 7. Which kind of database?

Each kind of database was built because one sort of question was slow somewhere else. So do not begin with the products. For each question, write down:

- what you know and what you want ("know the customer, want the last 20 orders")
- how often it is asked, and how fast it must be
- how many rows are read for one answer
- what must change together
- how old the answer may be

Then ask what each kind keeps *next to each other* on the disk. That decides what is cheap.

**Relational** (Postgres, MySQL, SQLite). Rows in tables, with joins, constraints and transactions. It can answer questions that you did not plan, so it is the default.

**Key-value** (Redis, DynamoDB). You know the exact key, and you get the value. Good for sessions, baskets and caches. "All baskets that contain a fern" may mean reading everything.

**Document** (MongoDB). One nested record holds everything that is read together. ([MongoDB's page](https://www.mongodb.com/docs/manual/data-modeling/) calls this its core principle.) An order with its items is one read, and writing one document is atomic. The price is the update anomaly of lesson 3.7: a customer's name copied into each order must be changed in all of them. If only a few columns have a free form, a JSON column in a relational database is often enough (lesson [3.4](../beginner/04-groups-and-ctes.md)).

**Wide-column** (Cassandra, Bigtable). A key decides which machine holds the data, and inside that key the rows are sorted. "The scans of parcel 7, newest first" is one short read, even with billions of rows on many machines. But you [start from the queries](https://cassandra.apache.org/doc/latest/cassandra/developing/data-modeling/data-modeling_queries.html). A second question, "all scans of depot 3 today", needs a second table with another key. Take it when one machine cannot hold the writes and the questions are fixed.

**Search** (Elasticsearch, OpenSearch). For each word, a list of the documents that contain it, plus a ranking. Lesson [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md) builds one, and [7.12](../../07-llm-applications/intermediate/12-vector-search.md) does it for vectors. New documents are [searchable within about a second](https://www.elastic.co/docs/manage-data/data-store/near-real-time-search), not at once. Use it as a second copy that you can rebuild.

**Warehouses** read a few columns of very many rows. Lesson [3.29](../intermediate/29-warehouses-and-clusters.md) explains them.

### Time series

A greenhouse has 200 sensors, and each sends a value every 10 seconds. A day has 86,400 seconds, so that is

$$
200 \times 8{,}640 = 1{,}728{,}000 \text{ rows per day, about 631 million per year}
$$

Such data is added at the end, hardly ever changed, and read by time range. A time-series store uses that.

- **It packs the times.** Take the seconds 0, 10, 20, 31, 40. The steps are 10, 10, 11, 9. The *changes* of the steps are 0, 1, -2. A sensor that keeps good time gives mostly zeros, and a 0 fits in one bit. Facebook's [Gorilla paper](https://www.vldb.org/pvldb/vol8/p1816-teller.pdf) reports an average of 1.37 bytes per point instead of 16, on their own monitoring data.
- **It cuts the table by time.** Deleting last January means dropping one piece, not searching for 54 million rows.
- **It keeps summaries**, such as one average per sensor and hour.

For Postgres, the TimescaleDB extension [splits a table by time](https://www.tigerdata.com/docs/learn/hypertables/understand-hypertables).

### Graphs

"Who is connected to this customer through shared addresses?" is a question about paths. A graph database, such as Neo4j, stores the links as things of their own and follows them.

Say each customer is linked to 20 others. Two steps reach up to $20^2=400$, and four up to $20^4=160{,}000$. **This growth is in the question, not in the database.** A graph store can make each step cheaper and the query shorter to write. It does not make 160,000 into 400.

A recursive query, as in lesson 3.4, follows links in a relational database. Try it first, with an index on both ends of the link table. Move when long paths are your main work, not one report.

### The choice for Mossgate

| Need | First choice | When to move |
|---|---|---|
| Orders, stock, payments | relational | one machine cannot hold the writes, after indexes and archiving |
| Product search | the database's own text search | ranking and typing errors matter to sales |
| Sensors | a table cut by time | the sum above grows past one machine |

All of this is one database, on purpose. **Every further store is a further copy**, with its own lag, backups, access rights and place where a deleted customer can survive. If you add one, decide which store holds the truth, and fill the others from its change log (lesson [3.22](../intermediate/22-incremental-loading-and-cdc.md)). Never write to two stores from the application. If the program dies between the two, they disagree for ever.

## 8. One query over several databases

An analyst wants to join customers in Postgres with five years of clicks in Parquet files. A **federated** query engine sends one part of a query to each source and joins the results itself. [Trino](https://trino.io/docs/current/overview/use-cases.html) does this on a cluster. For one machine, DuckDB can [attach a Postgres database](https://duckdb.org/docs/current/core_extensions/postgres/overview):

```sql
ATTACH 'dbname=shop host=replica user=analyst' AS shop (TYPE postgres, READ_ONLY);

SELECT c.city, count(*) AS clicks
FROM read_parquet('clicks/*.parquet') AS k
JOIN shop.customers AS c ON c.customer_id = k.customer_id
WHERE c.city = 'Leeds'
GROUP BY c.city;
```

We checked these calls against the documentation (read on 23 December 2026) and did not run them.

The cost depends on what is filtered *before* it travels. Say there are 2 million customers with 100 bytes each, and 1% live in Leeds. If the condition runs inside Postgres, $20{,}000 \times 100$ bytes $=2$ MB travel. If not, all 200 MB do. Running part of the work at the source is called **pushdown**.

It can fail in surprising ways. Trino's page for [its Postgres connector](https://trino.io/docs/current/connector/postgresql.html) says that `name = 'Canada'` is pushed down, but by default `name > 'Canada'` is not, because the two systems may sort text differently. So read the plan (lesson [3.26](../intermediate/26-query-plans-and-joins.md)).

There are two more limits. An analyst's large scan can slow the checkout, so point it at a follower. And there is no common moment: each source is read at its own time, so a new customer may be in one and not in the other.

So federate to explore, or for a small table that must be fresh. For a daily report, copy the data into the warehouse.

## 9. Where it breaks

**A copy is not a backup.** A `DELETE` without `WHERE` reaches every follower within moments. See lesson [3.32](../intermediate/32-access-and-backups.md).

**Nobody watches the lag.** A follower that stopped two days ago still answers, with old data. Raise an alarm on lag in seconds.

## Exercises

**1. By hand.** $N=5$. Which pairs with $W=3$ never read an old value? How many copies may be down for reads and writes with the smallest such $R$? (Answer: $R$ of 3, 4 or 5. With $R=3$, two for both.)

**2. Answer or refuse?** The cable between two shops is cut. Decide for: (a) a "like" on a photo, (b) a voucher that may be used once, (c) reading the opening hours. (Answer: (a) answer, and add up later. (b) refuse, or accept and pay for a double use, if that is cheaper. (c) answer, even if it is old.)

**3. Choose.** A delivery company stores 5,000 vans' positions every 5 seconds. Questions: the last position of one van, and the route of one van on one day. Work out the rows per day, and choose. (Answer: $5{,}000 \times 17{,}280=86.4$ million. Both questions know the van, so sort by van and time. A time-series or wide-column store fits. Test Postgres with a table cut by day first. Keep the *last* position in a small table with one row per van.)

**4. Harder.** Add a method to the lag part of the lab that reads from two followers in turn. Count how often the second read is older than the first, then repair it with a remembered position.

## Check yourself

<details>
<summary>Why is "we chose CA" not a sensible answer?</summary>

A network between machines can always fail. While it is broken, you refuse some requests or accept that the copies disagree.
</details>

<details>
<summary>W + R > N holds. A user saw a new value, and then the old one again. How?</summary>

A write had failed halfway and was on too few copies. One read met it and the next did not. Reads must write the newest value back before they answer.
</details>

## Summary

- An asynchronous follower is a little behind. It can lose the newest writes and hide a user's own change.
- If $W+R>N$, each read meets the latest confirmed write. This alone does not make many copies behave like one.
- CAP speaks only about a broken network: refuse, or answer and risk disagreement. PACELC adds the daily choice between speed and fresh data.
- Majorities prevent two leaders and keep confirmed writes.
- Choose a database by the questions, and begin with a relational one. Each further store is a copy that somebody must keep right.

**Next: [3.37 The Log: Kafka from the Inside](37-the-log.md).** A follower repeats the changes of its leader in order. Next we take that list of changes out of the database, and let many programs read it, one event at a time.

## Further reading

- Ongaro and Ousterhout, [*In Search of an Understandable Consensus Algorithm*](https://raft.github.io/raft.pdf) (2014). Read sections 5.1 to 5.4.
- Martin Kleppmann, [*A Critique of the CAP Theorem*](https://arxiv.org/abs/1509.05393) (2015). Why the letters are a poor label for a real system.
