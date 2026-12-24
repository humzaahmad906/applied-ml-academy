# 3.37 The Log: Kafka from the Inside

Most pipelines in this course load their data once a day. This lesson and the next are about data that never stops arriving. At its centre is one simple structure: a file that you only add to, and that many programs read at their own speed. That is a **log**, and Apache Kafka is a well-known server built around one.

By the end you will be able to:

- explain partitions, keys, offsets and consumer groups by building them
- say exactly what a crash does to a total, for each order of saving
- store a result and its position so that a crash changes nothing
- decide when a table that you read every minute is enough

**You need:** transactions from [lesson 3.6](../beginner/06-writing-and-transactions.md) and change logs from [lesson 3.22](../intermediate/22-incremental-loading-and-cdc.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/log_lab.py`](../code/log_lab.py). It needs only Python.

## 1. The problem

Mossgate Plants scans every parcel three times: packed, shipped, delivered. The scanners send each scan to a **queue**: a program takes the first message, does its work, and says that it is finished. Then the queue deletes the message.

One program reads the queue and updates a delivery board in the warehouse. This works until two requests arrive in the same week.

**Finance wants the scans too**, to pay the courier per delivered parcel. If finance reads from the same queue, each scan goes to the board *or* to finance, so both are wrong. A second queue means sending every scan twice, and two lists that can disagree.

**The board had a bug yesterday.** It is fixed, and yesterday must be counted again. But the queue has deleted yesterday's messages.

Both problems have one cause. In a queue, *reading changes the data*.

## 2. The idea: readers keep a bookmark

Never delete on reading. Write each message at the end of a file, give it a number, and let every reader remember its own number.

- The number of a record is its **offset**. The first record has offset 0, the next 1, and so on.
- A reader stores one thing: the offset of the **next** record it wants.

Finance is a second reader with a second bookmark. Counting yesterday again means moving the bookmark back.

The write-ahead log of [lesson 3.21](../intermediate/21-write-ahead-log-and-isolation.md) is a list of changes in order, and a database can rebuild its tables from it. Here we give that list to everybody.

## 3. Partitions and keys

One file has a limit: one machine must take every write. So a **topic** (a named stream, such as `scans`) is cut into several logs called **partitions**. Each partition has its own offsets, starting at 0, and different partitions can live on different servers.

Now we have lost something. Offsets give an order *inside* a partition, and none between partitions. If order 7 is packed in one partition and delivered in another, a reader may see "delivered" first.

The solution is a **key**. The writer gives each record a key, and the key decides the partition:

$$
\text{partition} = \text{hash(key)} \bmod \text{number of partitions}
$$

A **hash** turns a text into a number, always the same for the same text. So all records with one key go to one partition, and stay in order.

By hand we leave out the hash and use the number itself. With 3 partitions, customer 7 goes to partition $7 \bmod 3 = 1$.

**Choose the key by asking: which records must stay in order with each other?** For parcel scans it is the order id. For address changes it is the customer id. A record without a key can go anywhere.

### Changing the number of partitions

Traffic grows, so someone adds a fourth partition. Customer 7 now goes to $7 \bmod 4 = 3$. The old records are in partition 1, and the new ones are in partition 3. A reader may reach the new ones first.

How many keys move? Go through the numbers 0 to 11 and compare the remainder after dividing by 3 and by 4. Only 0, 1 and 2 keep their place. The other 9 of 12 move, and then the pattern repeats. Kafka's [operations guide](https://kafka.apache.org/44/operations/basic-kafka-operations/) warns about this and says that existing data is not moved (checked 23 December 2026).

So choose the number with room to grow, or copy the data into a new topic when you change it.

## 4. Groups, and how far behind they are

One program may be too slow for all partitions. Start several copies with the same **consumer group** name. The partitions are shared among these members, and each partition belongs to one member at a time. That protects the order.

With 6 partitions and 4 members, the shares are 2, 2, 1 and 1. With 6 partitions and 8 members, two members have nothing to do. **The number of partitions is the largest number of members that can work at once.** When a member joins or dies, the partitions are shared out again. This is a **rebalance**.

Groups do not affect each other:

![Three partitions, and two groups with their own positions](../images/log-partitions.svg)

The distance between a group's position and the end of the log is its **lag**. In the figure the board has a lag of 1 and finance has 9. Watch this number: it shows a reader that is too slow, stuck or dead.

### What lag tells you

Example values: 100 scans arrive per second and one member handles 80. The lag grows by 20 per second. After one hour it is $20 \times 3{,}600 = 72{,}000$.

You add a second member, so the group handles 160 per second. New scans still arrive, so only $160 - 100 = 60$ per second go to the backlog. It needs $72{,}000 / 60 = 1{,}200$ seconds, or 20 minutes.

### Retention: the log does have an end

Disks are not free, so a log deletes by age or by size. This limit is the **retention**. In Kafka the default for a topic is [7 days](https://kafka.apache.org/44/configuration/topic-configs/) (checked 23 December 2026).

At 200 records per second of 1,000 bytes each, 7 days is

$$
200 \times 1{,}000 \times 604{,}800 = 120{,}960{,}000{,}000 \text{ bytes} \approx 121 \text{ GB}
$$

With three copies it is about 363 GB. Retention is also a deadline. If finance is stopped for 8 days, the oldest records are gone. Measure lag in *time* as well as in records, and raise an alarm well before the limit.

There is a second way to clean up. **Compaction** keeps at least the newest record for each key and removes older ones. A new reader can then build a table such as "current city of each customer" from the topic.

## 5. Copies, and when a write is safe

So that no partition is lost with its server, each has **replicas** on other servers. One is the **leader** and takes the writes. The followers copy it. When should the writer believe that its record is safe? Kafka calls the setting `acks`:

| Setting | The writer waits for | A record can be lost when |
|---|---|---|
| `acks=0` | nothing | the network drops it |
| `acks=1` | the leader | the leader dies before a follower has copied it |
| `acks=all` | every replica that is **in sync** | all of those replicas are lost |

The last row has a trap. "In sync" means the followers that are keeping up right now. If both followers fall behind, the list contains only the leader, and "all" means one. The setting `min.insync.replicas` puts a floor under it, and its default is 1. With three replicas and a floor of 2, one server can stop and writes continue. If two stop, writes are refused. An error that you can see is better than a promise that is not kept.

### When the copies live somewhere else

Three copies need three disks, and in a cloud often also paid traffic between zones. Two designs move data to shared **object storage**, the cheap storage for files that clouds rent out.

![Copies on three disks, old parts in object storage, and every batch in object storage with a coordinator](../images/log-and-object-storage.svg)

From left to right, the copies move from the servers' disks into shared storage.

**Tiered storage** moves only the old, closed parts of a partition. The newest part still has a leader and followers. Its [proposal page](https://cwiki.apache.org/confluence/display/KAFKA/KIP-405%3A+Kafka+Tiered+Storage) calls it ready for production since Kafka 3.9.

A **diskless topic** goes further. Any server (Kafka says **broker**) takes a batch and writes it to object storage (1), and a **coordinator** gives the batch its place in the order (2). The price is time: the writer waits until the object is stored.

Kafka has [accepted the idea](https://cwiki.apache.org/confluence/display/KAFKA/KIP-1150%3A+Diskless+Topics). The [page with the design](https://cwiki.apache.org/confluence/display/KAFKA/KIP-1163%3A+Diskless+Core) is still under discussion, and aims at about 500 ms for a typical write. The [topic settings of Kafka 4.4](https://kafka.apache.org/44/configuration/topic-configs/) do not mention it (all checked 25 December 2026).

## 6. What a crash does to a total

A reader does two things for each record: it **changes a result**, and it **saves its position**. A crash can come between them.

Take one partition with the values 5, 1, 4, 2, 3 at offsets 0 to 4. We want the sum, which is 15.

**Work first, save the position after.** The reader has finished offsets 0 and 1 and saved "next is 2". It adds 4 and then 2, so the total is 12. It crashes before it saves again. After the restart it reads the position, 2, and adds 4, 2 and 3:

$$
12 + 4 + 2 + 3 = 21
$$

Two values were counted twice. Nothing is lost, but something may be repeated: **at least once**.

**Save the position first, work after.** The reader now saves before each record. It has added 5, 1 and 4. It saves "next is 4", and crashes before it adds offset 3. After the restart it begins at offset 4:

$$
5 + 1 + 4 + 3 = 13
$$

The value 2 is lost for good, and no error appears. Nothing is repeated, but something may be missing: **at most once**.

### Two ways to close the gap

**One transaction.** Keep the total and the position in the same database, and change both in one transaction. A crash cancels both, and the restart does both again.

**Remember the ids.** Accept repeats, but make them harmless. Give each record an id when it is *created*. Before adding a value, insert its id into a table with a unique key, in the same transaction as the addition. If the id is already there, skip the record. This is the sale id of [lesson 3.6](../beginner/06-writing-and-transactions.md).

They solve different problems. Suppose the scanner sends offset 2 again because the network was slow to answer. The log now holds the value 4 twice, under two offsets. The transaction counts both and gives 19. Only the id shows that they are the same scan.

| | A reader that crashes | A sender that repeats | What it costs |
|---|---|---|---|
| Position in the same transaction | protected | not protected | the result must be in a database with transactions |
| Ids | protected | protected | a table of ids that grows |

If the result is "set the status of order 7 to delivered", you may need neither, because setting a value twice gives the same value. Additions, new rows and e-mails are what a repeat harms.

### About "exactly once"

Kafka can tie together the records you write and the positions you save, as long as **both are in Kafka**. For a result in an outside system, the [documentation](https://kafka.apache.org/44/design/design/) says that the system must cooperate, and advises storing the offset in the same place as the output (checked 23 December 2026). That is our first solution.

So when a product promises "exactly once", ask: *between which two points?* No transaction can take back an e-mail.

## 7. Build it

### The log

One folder is a topic. One file is a partition. One line is a record, and the line number is its offset. To jump to an offset we remember the byte where each line starts.

```python
def append(self, key, value):
    partition = partition_for(key, self.partitions)
    line = json.dumps({"key": key, "value": value}).encode() + b"\n"
    with self._path(partition).open("ab") as f:
        start = f.tell()
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    self.starts[partition].append(start)
    return partition, len(self.starts[partition]) - 1
```

`read(partition, offset, limit)` jumps to `starts[offset]` and reads forward. It changes nothing.

Three details matter in the writer:

- `fsync` asks the system to put the bytes on the disk before we answer.
- A crash can leave half a line at the end. Opening the log cuts it off. The writer never received an answer for it, so it will send the record again.
- `partition_for` uses `zlib.crc32`. Python's own `hash()` gives different numbers for the same text in each new process, so after a restart every customer would move.

### The reader

Positions live in a table with one row per group and partition. This is the version with one transaction:

```python
out.execute("BEGIN")
for r in records:
    add(out, r)
save_position(out, group, p, start, after)
out.execute("COMMIT")
```

A position is saved like this:

```python
changed = db.execute("UPDATE marks SET next = ? WHERE grp = ? AND part = ? AND next = ?",
                     (new, group, partition, old)).rowcount
if changed != 1:
    raise RuntimeError("another consumer has taken this partition")
```

Why the last condition, `next = old`? Imagine a member that freezes for a few minutes. The group gives its partition to another member. Then the first one wakes up and continues with the records it still has in memory. With the condition, the slower of the two finds that the position has moved. Its transaction is cancelled, and its additions disappear with it.

## 8. The lab: crash it everywhere

Testing one crash proves little, because we may have chosen a harmless moment. The lab crashes before **every** write.

> Run it yourself: `python code/log_lab.py`

**What is compared.** Four designs read the same 60 scans in batches of five: save first, save after, one transaction, and ids. The simplest one, save after, is the baseline.

**How it works.** The script counts the writes that a design makes, and plays the whole program once for each of them. Each time it stops just before that write, starts again on the same files, and reads the final total. The true total comes from the list of scans, not from any design. In a second round, one scan was sent twice.

**The score** is how many crash points end too low, exact, or too high. Every point is tried, so this is not a sample and needs no range.

How to read it:

- *Save first* should have totals that are too low, and *save after* totals that are too high. Change `batch` to 1 and to 20, and compare.
- *One transaction* should be exact in the first round. If it is not, look for a write outside the transaction.
- In the second round, one transaction should be too high at every crash point, even though its code is right. That is the repeat by the sender.
- *Ids* should be exact in both rounds. Its price is the number of writes. Compare it.

The lab does not test a power cut, or two members on one partition.

## 9. Where it breaks

### One busy key

A reseller sends 400 of every 1,000 scans, all under one key. The other 600 are spread evenly. With 4 partitions, the busy one holds $400 + 600/4 = 550$, and the others 150 each.

With 8 partitions, the busy one holds $400 + 600/8 = 475$. With 100 it is 406. **It never goes below 400**, because one key lives in one partition, and one partition has one reader. This is the skew of [lesson 3.29](../intermediate/29-warehouses-and-clusters.md).

A finer key, such as the order id, spreads it. The price is the order across the reseller's orders.

<details>
<summary>Go deeper: two ways to spread one busy key</summary>

First try a finer key, such as the order id. You lose the order across the reseller's orders, which usually nobody needs. Or add a number from 0 to 3 to this one key. Then its order is gone, and its totals need a second step.
</details>

The last part of the lab prints the fullest partition for several sizes. A real hash spreads the other keys a little unevenly.

### One record that always fails

A scan has the text `"n/a"` where a number should be. The reader fails, restarts, reads the same offset, and fails again. Everything behind it waits. After a few tries, write the record, its partition, its offset and the error to a separate topic or table, and move on. This is often called a **dead letter** topic, and it is the quarantine of [lesson 3.24](../intermediate/24-data-quality-and-contracts.md).

### A writer changes the format

In a log, old and new formats sit side by side for as long as the retention, and a replay meets both. A **schema registry** stores each version and refuses a change that breaks it. In Confluent's registry the default rule is **backward**: a reader with the new schema can still read data written with the last one. For that rule, [their guide](https://docs.confluent.io/platform/current/schema-registry/fundamentals/schema-evolution.html) says to upgrade all readers before anybody writes the new format (checked 23 December 2026). If you replay from the beginning, ask for the check against all versions (`BACKWARD_TRANSITIVE`).

**What a record looks like in bytes.** Take a scan with an order number and a kind. As JSON it is 30 bytes, and the names are repeated in every record:

```text
{"order_id":7,"kind":"packed"}
```

**Avro** writes only the values, in the order of the schema. By its [rules](https://avro.apache.org/docs/++version++/specification/) a small whole number $n \geq 0$ is stored as $2n$ in one byte, and a text as its length and then its letters:

| Part | Bytes (hexadecimal) |
|---|---|
| `order_id` = 7, stored as 14 | `0e` |
| length of "packed" = 6, stored as 12 | `0c` |
| p a c k e d | `70 61 63 6b 65 64` |

That is 8 bytes. But nothing in them says "order" or "kind". Without the schema of the *writer* they cannot be read. So each record begins with 5 more bytes: a zero, and [a schema number of 4 bytes](https://docs.confluent.io/platform/current/schema-registry/fundamentals/serdes-develop/index.html). The reader asks the registry for that number once and remembers the answer. (Newer versions can put the schema's id in a header of the message.) The total is 13 bytes.

The reader now has two schemas, the writer's and its own, and joins them **by name**:

| Situation | The reader gets |
|---|---|
| The record has a field that I do not know | it is ignored |
| I expect `van`, the old record has none, my schema gives a default | the default |
| The same, without a default | an error |
| `kind` was renamed to `event`, with the default `"unknown"` | `"unknown"`, for every old record |

The third row is what the registry refuses under the backward rule. The last row passes the check and is still wrong: to a machine, a rename is one field removed and one added. (Avro lets the reader's schema list old names as [aliases](https://avro.apache.org/docs/++version++/specification/), but a library may ignore them.) So never rename in a log. Give new fields a default that means "not known", and let a person read the change (lesson 3.24).

Records also cannot be edited, so a customer who asks to be removed stays in the log until the retention ends. Send the customer id, not the name and address.

## 10. The real tool

This reader for Kafka keeps its positions in our own database. It uses `confluent-kafka`. We checked the calls against the documentation and did not run them:

```python
from confluent_kafka import Consumer

expected = {}

def start_from_our_marks(consumer, partitions):
    for tp in partitions:
        tp.offset = expected[tp.partition] = position(db, "finance", tp.partition)
    consumer.assign(partitions)

consumer = Consumer({"bootstrap.servers": "localhost:9092", "group.id": "finance",
                     "enable.auto.commit": False, "auto.offset.reset": "earliest"})
consumer.subscribe(["scans"], on_assign=start_from_our_marks)
while True:
    msg = consumer.poll(1.0)
    if msg is None:
        continue
    if msg.error():
        raise RuntimeError(msg.error())
    p, after = msg.partition(), msg.offset() + 1
    db.execute("BEGIN")
    add(db, {"value": json.loads(msg.value())})
    save_position(db, "finance", p, expected[p], after)
    db.execute("COMMIT")
    expected[p] = after
```

Things that surprise people:

- **Automatic saving is on by default.** It works on a timer and knows nothing about your result. We turn it off.
- **Offsets can have gaps**, for example after compaction. So we compare with the position we expected, and never with `offset - 1`.
- **Clients in different languages can disagree about the partition.** The library behind the Python client uses a CRC32 hash by default, and the Java client uses murmur2. If both write to one topic, the same key can land in two partitions. The setting `partitioner` = `murmur2_random` makes the Python side match ([its settings page](https://github.com/confluentinc/librdkafka/blob/master/CONFIGURATION.md), checked 23 December 2026).
- **`enable.idempotence`** removes the repeats that the *client* makes when it tries again. If your own program sends a scan in two calls, it sees two scans. The default is on in the Java client and off in this one.

## 11. Do you need it?

Running Kafka means servers, disks, upgrades and alarms. Compare it with a table `scans` with an increasing id, and readers that ask every minute for rows after their last id. That is a log too. It has offsets, many readers and replay.

It has the trap of [lesson 3.22](../intermediate/22-incremental-loading-and-cdc.md): a row with a lower id can be committed *after* a row with a higher one, and the reader never sees it. Use the overlap and the upsert from that lesson.

| Question | A table is enough | A log server earns its cost |
|---|---|---|
| How old may the result be? | a minute or more | a second or less |
| How much arrives? | the database handles it easily | it disturbs the shop itself |
| How many teams read? | a few, and they can reach the database | many, who should not touch it |

**Work it out for Mossgate.** Say there are 14,000 scans a year. That is about 38 per day, for two readers, and one minute of delay on the board hurts nobody. The answer is the table. With 3,000 shops it is about 115,000 per day, and a table can still hold that. If fraud must be stopped within a second, the answer changes.

## Exercises

**1. By hand.** The values are 2, 6, 1, 3 at offsets 0 to 3. The saved position is 1. The reader has added offsets 0, 1 and 2 when it crashes. What is the total after the restart, when it works first and saves after? What if it had saved "next is 4" for the whole batch before adding offsets 1, 2 and 3, and crashed after adding offset 1? (Answers: $9 + 6 + 1 + 3 = 19$, and $2 + 6 = 8$. The truth is 12.)

**2. Lag.** 50 records arrive per second and a member handles 40. The group has one member for two hours, and then three. How long until the lag is zero? (Answer: the lag is $10 \times 7{,}200 = 72{,}000$. Three members handle 120, so 70 per second go to the backlog, which takes about 1,029 seconds.)

**3. Replay.** Write `replay(db, group, partition, offset)`, which moves a group back. Then run the four designs after a replay from 0. Which totals are right? (Answer: only the design with ids. The others add everything again. A safer way for all of them: replay with a new group name into a new table, compare, and then switch.)

**4. Harder.** The table of ids grows forever. You decide to keep ids for 7 days. Which repeats are now counted twice, and how do you choose the number? (Answer: a repeat that arrives more than 7 days after the first copy, and also a replay from further back. Keep ids at least as long as the longest delay of a sender plus the longest replay you allow. That is often the retention of the topic.)

## Check yourself

<details>
<summary>Why can a log serve a second team without any change to the writer?</summary>

Reading does not change the log. Each group stores its own position, so a new group is only a new bookmark.
</details>

<details>
<summary>The total and the position are in one transaction, and the total is still too high. Name a cause.</summary>

The sender wrote the same event twice, so the log holds it under two offsets. Give events an id where they are created, and drop known ids.
</details>

<details>
<summary>A group with 4 partitions goes from 4 members to 8. What happens?</summary>

Four members get no partition, and the speed does not change. Make the work per record faster or add partitions, which moves keys.
</details>

## Summary

- A log keeps every record in order and lets each reader hold its own bookmark. That gives you many readers and replay.
- The key decides the partition. Order exists only inside a partition, and one busy key cannot be spread.
- Saving the position after the work repeats records in a crash. Saving it before loses them. Put both in one transaction, or drop known ids.
- A table read every minute is a log too, and often the better choice.

**Next: [3.38 Windows, Late Events and State](38-windows-and-late-events.md).** The log gives us scans in order of arrival. A phone that was offline shows that this is not the order in which things happened.

## Further reading

- Jay Kreps, [The Log: What every software engineer should know about real-time data's unifying abstraction](https://www.linkedin.com/blog/engineering/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) (2013).
- [Kafka documentation: Design](https://kafka.apache.org/44/design/design/). Read "Message Delivery Semantics" and "Replication" after this lesson.
- Martin Kleppmann, *Designing Data-Intensive Applications* (2017). The chapter on stream processing.
