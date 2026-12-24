# 3.25 Indexes: Inside a B-tree

A customer writes to Mossgate Plants: "Where is my order?" The help desk types an email address, and the screen hangs. The query is correct and returns one row. To find it, the database read the whole table.

An **index** fixes this. In this lesson we open one up. Once you can draw what is inside, you can work out which queries it helps, and how much, before you create it.

By the end you will be able to:

- count the pages a lookup, a range and a full scan will read
- build a B+ tree with insert, split, lookup and range
- choose the column order of an index on two or more columns
- say when an index loses to reading the whole table
- check with `EXPLAIN QUERY PLAN` whether SQLite can use your index

**You need:** lesson [3.2](../beginner/02-tables-and-first-queries.md) for basic queries and [3.21](21-write-ahead-log-and-isolation.md) for pages and the log. Logarithms help a little. **Time:** about 2 hours with the lab.

The script is [`code/btree_lab.py`](../code/btree_lab.py). It needs only Python.

## 1. The problem

```sql
SELECT * FROM customers WHERE email = 'ada@example.com';
```

A database stores rows in **pages**, blocks of a fixed size that are read and written as a whole. In a new SQLite database a page is [4,096 bytes](https://www.sqlite.org/pragma.html#pragma_page_size) by default (checked 23 December 2026). So we measure a query by the pages it has to look at, not by the rows it returns.

Suppose the table has 10,000,000 customers and 50 rows fit on a page. These are example sizes, and we will use them all lesson:

$$
\frac{10{,}000{,}000}{50} = 200{,}000 \text{ pages}
$$

Ada could be on any page, so the database must look at all 200,000. It cannot even stop at the first match, because nothing says that emails are unique. This is a **full table scan**.

### First idea: keep a sorted list

Make a second, smaller file with just the emails, in order, each with a pointer to its row. Say that 100 entries fit on a page, because an entry is much smaller than a row. That is 100,000 pages.

A sorted file allows **binary search**: look at the middle, throw away half, repeat. $\log_2 100{,}000 \approx 16.6$, so about 17 page reads. That is far better than 200,000, but two problems are left:

1. **Each read answers only one question.** We load 100 sorted entries and only decide "left or right".
2. **Inserting is terrible.** A new email that belongs in the middle pushes everything after it along. On average that is half the file: 5,000,000 entries moved to add one.

The B-tree fixes both.

## 2. Fix 1: let each page answer a bigger question

A page of 100 sorted entries can split the search 100 ways rather than 2. Keep the sorted entries in pages at the bottom. Call these pages **leaves**. Above them, build a smaller level: for each leaf, one entry that says where that leaf starts. Those entries are also sorted, so they go in pages too. Repeat until one page is left. That page is the **root**.

For our 10,000,000 keys, with 100 entries on every page:

| Level | Pages | How |
|---|---|---|
| Leaves | 100,000 | 10,000,000 / 100 |
| Above them | 1,000 | 100,000 / 100 |
| Above them | 10 | 1,000 / 100 |
| Root | 1 | 10 / 100, rounded up |

A lookup starts at the root and reads one page on each level. That is **4 page reads**, plus 1 to fetch the row itself: 5, against 200,000. (In SQLite the table is also a B-tree, so fetching the row is a second walk down.)

The number of children of a page is called the **fan-out**. With fan-out $F$ and $N$ keys, the number of levels is about $\log_F N$, rounded up. A tree with 4 full levels has room for $100^4 = 100{,}000{,}000$ keys. The table can grow ten times and a lookup still costs the same 5 reads, while the scan grows from 200,000 pages to 2,000,000.

The three upper levels are 1,011 pages. At 4,096 bytes each, that is about 4 MB, so they normally stay in memory. In practice only the leaf and the row may need the disk.

> **B-tree or B+ tree?** In a **B+ tree**, all the data is in the leaves, inner pages only guide the search, and the leaves are linked in order. In the original B-tree, inner pages hold data too. Databases say "B-tree" for both. We build the B+ kind.

## 3. Fix 2: leave room, and split when full

A B-tree leaves space inside its pages, so an insert usually changes one leaf and nothing else.

When a leaf is full, we **split** it:

1. Move the upper half of its keys to a new page.
2. Tell the parent: "keys from here on are in the new page". This guiding key is the **separator**.
3. If the parent is now too full, split it in the same way.
4. If the root splits, make a new root above the two halves. Only this step makes the tree taller.

The tree grows at the top. That is why every leaf is always at the same depth.

### Work one out by hand

Let a page hold at most 3 keys. Insert 5, 8, 1, 7, 3, 12, 9, 6, 10, 11 in that order.

| Insert | What happens | Leaves | Above |
|---|---|---|---|
| 5, 8, 1 | They fit in one page | [1 5 8] | none |
| 7 | 4 keys: split. 7 becomes a separator | [1 5] [7 8] | [7] |
| 3, 12 | Both fit | [1 3 5] [7 8 12] | [7] |
| 9 | [7 8 9 12] splits | [1 3 5] [7 8] [9 12] | [7 9] |
| 6 | [1 3 5 6] splits | [1 3] [5 6] [7 8] [9 12] | [5 7 9] |
| 10 | Fits | [1 3] [5 6] [7 8] [9 10 12] | [5 7 9] |
| 11 | [9 10 11 12] splits, and so does the page above | [1 3] [5 6] [7 8] [9 10] [11 12] | [5 7] [11], root [9] |

In the last step, the parent gets the separator 11 and becomes [5 7 9 11], which is too many. It splits: 5 and 7 stay, 11 goes to the new page, and 9 moves up to a new root.

When a **leaf** splits, the separator is *copied* up, because the leaf must keep its data. When an **inner page** splits, the separator *moves* up, because it is only a signpost.

![A small B+ tree with three levels, and the path of a range search](../images/btree-levels.svg)

Now search for 8. It is below 9, so go left. It is not below 7, so take the last child. The leaf is [7 8]. Found, in 3 pages.

### Ranges come almost free

Find every key from 6 to 9. Go down once to the leaf that would hold 6, which takes 3 pages. Then follow the links to the right: [7 8], then [9 10], where 10 tells us to stop. That is 5 pages in total, and the answers come out already sorted.

This is why the default index is a B-tree and not a hash table. A hash table finds one exact key quickly, but it scatters neighbours. It cannot answer "between 6 and 9", "starts with ada" or "in order of date".

## 4. Build it

A page is a list of keys, plus either values (a leaf) or children (an inner page). Going down the tree is short:

```python
def _leaf_for(self, key):
    """Walk from the root to the leaf where the key belongs."""
    page, path = self.root, []
    self.visits += 1
    while page.children is not None:
        slot = bisect_right(page.keys, key)
        path.append((page, slot))
        page = page.children[slot]
        self.visits += 1
    return page, path
```

`bisect_right` is binary search inside one page. It returns how many separators are less than or equal to the key, and that is exactly the number of the child to visit. We use the *right* version because a key equal to the separator lives in the right-hand page. `path` remembers the parents for a later split.

Insert puts the key in its leaf, then repairs any page that became too full, going up:

```python
page = leaf
while len(page.keys) > self.capacity:
    separator, right = self._split(page)
    if not path:                # the root itself was split
        self.root = Page([separator], children=[page, right])
        self.height += 1
        return
    page, slot = path.pop()
    page.keys.insert(slot, separator)
    page.children.insert(slot + 1, right)
```

`_split` cuts a page in the middle and follows the rule above: a leaf copies its separator up, an inner page moves it. It also repairs the link to the next leaf. Read it in the script.

**What about repeated values?** Many orders share a `customer_id`, but our tree wants unique keys. So we index the pair `(customer_id, row id)`. Each pair is unique, and pairs with the same customer sit side by side. SQLite does this: each index entry is the indexed columns [followed by the row's key](https://www.sqlite.org/fileformat2.html#representation_of_sql_indices).

**How do we know it is right?** `check_against_sorted_list` puts the same random keys in the tree and in a plain sorted list, then compares every lookup and hundreds of ranges. It uses very small pages, because splits are where the bugs hide.

We leave out deleting, and many users at once. Also note that one split changes at least three pages: the old one, the new one and the parent. A crash between those writes would break the tree. That is one of the jobs of the write-ahead log from [lesson 3.21](21-write-ahead-log-and-isolation.md).

## 5. Indexes in SQL

```sql
CREATE INDEX orders_customer ON orders(customer_id);
```

The database builds the tree and keeps it correct. Your queries do not mention it: the database decides whether to use it.

A `PRIMARY KEY` or `UNIQUE` rule must quickly answer "is this value already here?", so the database keeps a B-tree for it without being asked. (In SQLite, an `INTEGER PRIMARY KEY` needs no extra tree, because the table itself is a B-tree ordered by that number.)

A **foreign key** column is different. SQLite does not index `orders.customer_id` for you, and its documentation says that in most real systems [you should](https://www.sqlite.org/foreignkeys.html#fk_indexes). Without it, "all orders of this customer" is a scan, and so is the check when you delete a customer.

### Two columns: order matters

```sql
CREATE INDEX orders_customer_day ON orders(customer_id, ordered_on);
```

This is a **composite index**. It is sorted by the first column, and by the second only among equal values of the first, like a phone book sorted by surname and then first name. Here are the six orders of our tiny shop as this index sees them. SQLite sorts NULL first:

| customer_id | ordered_on | order |
|---|---|---|
| NULL | 2026-01-12 | 105 |
| 1 | 2026-01-05 | 100 |
| 1 | 2026-01-07 | 101 |
| 1 | 2026-01-12 | 104 |
| 2 | 2026-01-07 | 102 |
| 3 | 2026-01-09 | 103 |

Look at where the answers to three questions are:

- **Orders of customer 1:** three rows next to each other. The index works.
- **Orders of customer 1 from 7 January on:** 101 and 104, next to each other. The index uses both columns.
- **All orders on 7 January:** 101 and 102, with 104 between them. The answers are scattered.

The rule: an index can use its columns from the left, as long as each one is compared with `=`. The first column with a range (`<`, `>`, `BETWEEN`) is the last one that narrows the search. So put the columns you compare with `=` first, and one range column after them.

So `(customer_id, ordered_on)` can also do the work of an index on `(customer_id)` alone.

### Covering indexes: skip the row

```sql
SELECT customer_id, ordered_on FROM orders WHERE customer_id = 1;
```

Everything this query needs is in the index, so the database never fetches the rows. The index **covers** the query. For a customer with 40 orders spread over the table, that saves up to 40 page reads.

The price of adding columns is wider entries, so fewer fit on a page. This is also a concrete reason to avoid `SELECT *`: one column too many brings all the row reads back.

## 6. When the index loses

Suppose a query matches many rows, and those rows are spread over the table. Each match can cost one page read. The scan reads 200,000 pages, whatever the query is.

$$
\text{index} \approx 3 + \frac{m}{100} + m
\qquad
\text{scan} = 200{,}000
$$

Here $m$ is the number of matches: 3 pages to go down, then the leaves with the matches, then one read per row. The last term is the largest, so the two are equal at about $m = 200{,}000$. Out of 10,000,000 rows, that is **2%**.

The point can be lower still, because reading neighbouring pages in order is often cheaper than jumping about. Postgres, for example, starts with a planning cost of [1.0 for a page read in order and 4.0 for one out of order](https://www.postgresql.org/docs/current/runtime-config-query.html#RUNTIME-CONFIG-QUERY-CONSTANTS) (checked 23 December 2026). With that weight, the index loses at about $200{,}000 / 4 = 50{,}000$ matches, or 0.5%.

Two things move the point the other way:

- **The index covers the query.** The $m$ row reads disappear.
- **The rows are stored in the same order as the index.** Orders are written by date, so orders of one day share pages. Then 50 matches may cost 1 page rather than 50.

So an index on `status` is usually no help for "all paid orders", because most orders are paid. The same index can be excellent for "all unpaid orders" if those are rare.

## 7. Queries that hide the column

An index on `customer_id` is sorted by `customer_id`. This query cannot use it:

```sql
SELECT * FROM orders WHERE customer_id + 0 = 7;
```

The database does not do algebra on your query. It sees an expression, and it has no tree sorted by that expression. These cases are more common:

| Slow | Why | Better |
|---|---|---|
| `substr(ordered_on, 1, 7) = '2026-06'` | The index is sorted by date, not by the result of `substr` | `ordered_on >= '2026-06-01' AND ordered_on < '2026-07-01'` |
| `lower(email) = 'ada@example.com'` | The same problem | An index on the expression: `CREATE INDEX ... ON customers(lower(email))` |
| `email LIKE '%@example.com'` | We know the end, not the start. The tree is sorted from the start | Store the domain in its own column and index that |

An [index on an expression](https://www.sqlite.org/expridx.html) works only when the query writes the expression the same way.

**A trap in SQLite.** `LIKE 'ada%'` looks fine, because the start is known. But SQLite's `LIKE` ignores the case of ASCII letters by default, and a normal index does not, so this is a scan. Use `GLOB 'ada*'`, which respects case, or create the index with `COLLATE NOCASE`. The [full conditions](https://www.sqlite.org/optoverview.html#the_like_optimization) are in the documentation. Other databases have other rules.

## 8. The lab

```bash
cd 03-data-engineering
python code/btree_lab.py
```

**Growth.** The script fills trees with 1,000, 10,000, 100,000 and 1,000,000 shuffled keys, 100 per page. For each it takes the average pages for 100 random lookups, adds 1 for the row, and compares that with a full scan at 50 rows per page. The scan must grow tenfold each time. Compare the tree's height with $\log_{100} N$. If it is one level taller, think about how full pages are after splits.

**Insert order.** The same 100,000 keys go in once sorted and once shuffled, and the script reports how full the leaves are. In the sorted case, a page with 101 keys splits into 50 and 51. All later keys are larger, so the left page never gets another one. Our simple tree leaves a trail of half-empty pages. Postgres treats this case specially and fills such leaves to [90% by default](https://www.postgresql.org/docs/current/sql-createindex.html#SQL-CREATEINDEX-STORAGE-PARAMETERS).

**Plans.** `EXPLAIN QUERY PLAN` in front of a query makes SQLite describe how it would run it. Three words matter:

- `SCAN` means it goes through all the rows.
- `SEARCH ... USING INDEX` means it goes down a tree. The brackets show which columns narrowed the search.
- `COVERING INDEX` means it never touches the table.

The script shows the plan for one customer before and after creating the index, then with `customer_id + 0`, then for the main cases of sections 5 and 7. Write down your guess for each first. It also checks that the index does not change which rows come back.

**Writes.** The script inserts 50,000 orders with 0, 1 and 4 extra indexes, five times each, and gives the median time and the size of the database in pages. If the times for 0 and 1 are close, that is a fair result: in memory, one more tree is cheap. The size still shows the cost, because every index is a second copy of its columns.

> Run it yourself: `python code/btree_lab.py`. Look first at whether every plan matches your guess.

SQLite warns that the [wording of plans can change](https://www.sqlite.org/eqp.html) between versions. No program should depend on it.

## 9. What an index costs

Every insert must add an entry to every index. With 5 indexes, one new order changes at least 6 pages: 1 in the table and 5 leaves. A delete touches them all. An update in SQLite touches only the indexes that contain the changed column. Postgres writes a new version of the row, so it often has to add an entry to [every index](https://www.postgresql.org/docs/current/storage-hot.html), even when no indexed column changed.

The place matters too. If the key always grows, like an order number, new entries go to the last leaf, which is already in memory. If the key is random, like a random UUID, inserts land on leaves all over the tree. Once the index is larger than memory, many inserts must first read a page from disk.

How to choose indexes:

1. Start with the primary key, the unique rules and the foreign keys you join or delete by.
2. Collect the queries that are slow *and* run often.
3. For each one, write down the `=` columns, then the range or sort column. See if one index can serve several queries.
4. Check the plan, then the time, on data of a realistic size. On a tiny table, a scan is the right plan.
5. Remove indexes that nothing uses.

Take care with a busy table. In Postgres, a plain `CREATE INDEX` [blocks writes until it finishes](https://www.postgresql.org/docs/current/sql-createindex.html). `CREATE INDEX CONCURRENTLY` does not.

## 10. Where B-trees break

- **Questions about most of the table.** Storing data by column helps there: lesson [3.28](28-column-files.md).
- **Very heavy writing.** Each insert changes pages in several places. Some databases use a log-structured merge tree: collect changes in memory, write them as sorted files and merge the files later. Writes get cheaper, reads may need several files.
- **Similarity.** A B-tree needs one sorted order. "Text like this one" has none. See [7.12](../../07-llm-applications/intermediate/12-vector-search.md) for vector search.
- **A bad query plan.** The right index exists, and the database does not choose it. That is the next lesson.

## Exercises

**1. By hand.** Insert 2, then 4, into the final tree of section 3. How many pages does a lookup of 4 visit?

**2. Size it.** A table has 50,000,000 rows, 50 per page. An index on it holds 200 entries per page, on every level. How many levels does it have? How many pages does a lookup read, with the row? And a scan?

**3. Choose the index.** The help desk runs this all day: `SELECT order_id FROM orders WHERE status = 'unpaid' AND ordered_on >= '2026-06-01' ORDER BY ordered_on`. Which index do you create? Make it cover the query.

**4. Harder.** Write `bulk_load(pairs)`, which builds the tree from sorted data with full leaves, then builds each level above. How many leaves should 100,000 keys need, and why leave some space in a real index?

<details>
<summary>Answers</summary>

**1.** 2 fits: [1 2 3]. Then 4 makes [1 2 3 4], which splits into [1 2] and [3 4], with 3 as the separator. The parent [5 7] becomes [3 5 7], which fits. The height stays 3, so a lookup of 4 visits 3 pages: root [9], then [3 5 7], then [3 4].

**2.** Leaves: 50,000,000 / 200 = 250,000. Then 1,250, then 7 (6.25 rounded up), then 1. Four levels. A lookup reads 4 + 1 = 5 pages. A scan reads 50,000,000 / 50 = 1,000,000.

**3.** `(status, ordered_on, order_id)`. `status` is compared with `=`, so it comes first. `ordered_on` is the range and also the sort order, so no sort is needed. `order_id` is there only so that the index covers the query.

**4.** 100,000 / 100 = 1,000 leaves. With every page full, the first insert into any leaf causes a split, so a table that still changes should start with some room.
</details>

## Check yourself

<details>
<summary>Why is every lookup in a B-tree about equally fast?</summary>

Every leaf is at the same depth, because the tree only gets taller when the root splits.
</details>

<details>
<summary>You have an index on (city, name). Can it help WHERE name = 'Ada'?</summary>

Not as a normal search. The index is sorted by city first, so rows with the name Ada are spread through it.
</details>

<details>
<summary>An index on status is ignored for "all paid orders". Is that a bug?</summary>

Probably not. If most orders are paid, fetching them one at a time through the index reads more pages than a scan.
</details>

## Summary

- Count pages, not rows. For 10,000,000 rows in our example, a scan reads 200,000 pages and an index lookup 5.
- A B+ tree is a sorted list cut into pages, with signposts above it. Full pages split, and the tree grows at the root.
- Columns with `=` go first in a composite index, then one range or sort column.
- With one page read per match, the index in our example loses at about 2% of the rows.
- A function on the column hides it from the index, and every index makes each write dearer.

**Next: [3.26 How a Query Runs: Plans and Joins](26-query-plans-and-joins.md).** How the database chooses a plan, and why it sometimes chooses badly.

## Further reading

- [SQLite: Query Planning](https://www.sqlite.org/queryplanner.html). Short, with drawings of lookups, composite and covering indexes.
- [Use The Index, Luke](https://use-the-index-luke.com/sql/where-clause/the-equals-operator/concatenated-keys) by Markus Winand. The clearest text on column order, for several databases.
- [PostgreSQL: B-Tree indexes](https://www.postgresql.org/docs/current/btree.html). How a large database organises and splits its pages.
