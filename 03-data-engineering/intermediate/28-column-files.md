# 3.28 Inside a Column File

Mossgate Plants keeps its order lines in a CSV file. Someone asks how many plants were sold in total. That is one number from one column. Yet the program must read the whole file: names, dates, prices and all.

Why can it not jump to the right column? In a CSV file rows have different lengths. To find row 500, you must read rows 1 to 499 and count the line ends.

**Parquet** is the file format most data tools use instead. In this lesson we build a small version of it. Once you know what is inside, you can also predict when it will disappoint you.

By the end you will be able to:

- explain how a column file finds one column without reading the others
- work out the size of a column after dictionary, run-length and bit-packed encoding
- say which parts of a file a filter can skip, and why the order of the rows decides it
- inspect a Parquet file, and choose the sort order and group size on purpose
- explain the difference between Parquet on disk and Arrow in memory

**You need:** lesson [3.27](27-fast-enough.md). **Time:** about 2 hours with the lab.

The code is in [`code/column_file_lab.py`](../code/column_file_lab.py). We quote no sizes from it: they are yours to find in section 8.

## 1. Two ways to lay out a table

A table has two directions, but a file is one long line of bytes. You must choose which direction goes first.

**Row by row** (CSV, and the tables of SQLite): order 100, Fern, 2; order 101, Cactus, 1; and so on. That suits a shop: "show me order 101" or "save this order".

**Column by column:** all order ids, then all products, then all quantities. That suits reports, which ask about many rows and few columns.

Take a table with 1,000,000 rows and 10 columns, and say each value takes 10 bytes. The file has 100 MB. To add up one column:

- by rows, you read 100 MB
- by columns, you read that one column: 10 MB

The second gain is less obvious. Values in one column are alike: all dates, or all city names. Like values next to each other can be stored in less space.

## 2. Encodings: saying the same in fewer bytes

An **encoding** is a way to write down values. We start with the city of eight orders, five from London and three from Leeds. As text that is

$$
5 \times 6 + 3 \times 5 = 45 \text{ bytes}
$$

To keep the sums short, we leave out the length markers that a real file needs between texts.

### Dictionary

Write each different word once, and give it a number: London is 0, Leeds is 1. That dictionary takes $6 + 5 = 11$ bytes. Each row then holds only the number, called a **code**. With one byte per code, we have $11 + 8 = 19$ bytes.

A dictionary also makes filters cheaper. To find `city = 'Leeds'`, look up the word once and get code 1. Then compare small numbers instead of texts. If the word is not in the dictionary, no row matches.

### Runs

If the rows are sorted by city, the codes are 0 0 0 0 0 1 1 1. We can write "five times 0, three times 1". This is **run-length encoding**. With one byte for the code and one for the length, each run takes 2 bytes:

$$
11 + 2 \times 2 = 15 \text{ bytes}
$$

Now the same eight orders in the order they arrived, with L for London and D for Leeds: L D L D L D L L. That is seven runs, because only the last two are equal:

$$
11 + 7 \times 2 = 25 \text{ bytes}
$$

Same data, same encoding, but 25 bytes against 15. It is worse than plain codes, which took 19. **The order of the rows decides how well runs work.**

### Bit packing

A code for two cities can only be 0 or 1. That needs one bit, not one byte. Eight codes fit into a single byte, in any order:

$$
11 + 1 = 12 \text{ bytes}
$$

A dictionary with $k$ words needs $\lceil \log_2 k \rceil$ bits per code: 2 bits for 3 or 4 words, 5 bits for 30 products.

So bit packing beats runs even on sorted rows? For eight rows, yes. Now take a million rows, half London and half Leeds:

| Codes stored as | Shuffled | Sorted |
|---|---|---|
| one byte each | 1,000,000 bytes | 1,000,000 bytes |
| bit-packed | 125,000 bytes | 125,000 bytes |
| runs | about 500,000 runs | 2 runs, about 8 bytes |

In the shuffled column, each row has a one in two chance of starting a new run. In the sorted column, each run needs its code (1 byte) and its length, 500,000, which takes 3 bytes in the variable-length form that Parquet uses. That makes 8 bytes for a million rows.

Neither method always wins. So Parquet uses both in the same column, and the writer switches between them as the data changes. The [encoding page](https://parquet.apache.org/docs/file-format/data-pages/encodings/) of the format calls it the "RLE/bit-packing hybrid".

### Differences

Order ids are all different, so a dictionary is useless. But they grow in small steps. Take the eight ids 100000 to 100007. As 8-byte numbers they take 64 bytes. Store the first number, and then only the difference to the one before: $8 + 7 \times 1 = 15$ bytes with one byte per difference. This is **delta encoding**. Parquet also packs the differences into bits.

### Compression comes after

After the encoding, a general compressor such as Snappy or Zstandard (`zstd`) may squeeze the bytes again. It knows nothing about columns and looks for byte patterns that repeat.

The trade is processor time against size. PyArrow, the library we use below, picks Snappy unless you say otherwise. The lab lets you compare `zstd` with no compression on the same rows.

## 3. Skipping rows: row groups and statistics

So far we skip columns. Can we also skip rows?

Cut the table into blocks of rows, called **row groups**. Within each group, store column by column. For every column in every group, also note the smallest and the largest value. These notes are the **statistics**.

Take 300 rows with ids 1 to 300, in three groups:

| Group | Smallest id | Largest id | Can it hold id 150? |
|---|---|---|---|
| 1 | 1 | 100 | no |
| 2 | 101 | 200 | maybe |
| 3 | 201 | 300 | no |

For `id = 150` we read one group of three. Note the word "maybe". Statistics can prove that a value is **not** there. They cannot prove that it is. A group with ids 1 and 300 has a range that includes 150, but no such row.

Now combine both ideas with the table from section 1. We need one of 10 columns, and one of 100 row groups. Instead of 100 MB we read 100 kB. (If the filter uses a second column, double that.)

![A column file with three row groups; only the footer and two pieces are read](../images/column-file.svg)

### Why shuffled rows spoil it

Shuffle the 300 ids before writing. Each group now gets 100 random ids. When could we skip a group for `id = 150`? Only if all of its ids are below 150, or all are above.

For one random id, the chance to be below 150 is a bit under one half. For 100 ids, the chance that all are on the same side is less than

$$
2 \times \left(\tfrac{1}{2}\right)^{100} \approx 1.6 \times 10^{-30}
$$

So it never happens, and we read all three groups. The statistics are correct but useless, because every group covers nearly the whole range.

Two rules follow:

- **Sort by the column people filter on most**, before writing. Often that is the date.
- **Sorting helps other columns only if they move together.** Order ids grow with time, so sorting by date also makes the id ranges narrow. Product names do not grow with time, so a filter on product still reads nearly everything.

## 4. Where the notes live: the footer

The reader needs a table of contents: where each piece starts, how long it is, which encoding it has, and its smallest and largest value. In Parquet this sits at the **end** of the file, in the **footer**.

Why at the end? While writing, you do not know yet how large the pieces will be. With the footer last, the writer can go through the data once and never has to go back.

The [format description](https://parquet.apache.org/docs/file-format/) gives this order: the four letters `PAR1`, all column pieces of group 1, those of group 2 and so on, the footer, its length in four bytes, and `PAR1` again. A reader does this:

1. Jump to the last 8 bytes. Check `PAR1` and get the footer's length.
2. Jump back by that length and read the footer.
3. Use the statistics to decide which groups may match.
4. Jump to the needed column pieces in those groups, and read only them.

If the program crashes halfway through writing, there is no footer, and the file cannot be read at all. For that reason, write to a temporary name and rename the file when it is complete.

In real Parquet, a column piece (called a **column chunk**) is cut further into **pages**, each encoded and compressed on its own.

## 5. Build it

Our file has the same shape as Parquet, with a simpler footer in JSON. First the encoding. The function keeps a dictionary with runs only if it is smaller than plain values:

```python
def encode(values):
    simple = plain(values)
    words = list(dict.fromkeys(values))              # different values, in order of appearance
    if len(words) > 256:                             # a code must fit in one byte
        return "plain", simple
    code = {word: i for i, word in enumerate(words)}
    body = struct.pack("<H", len(words)) + plain(words)
    body += b"".join(bytes(pair) for pair in runs([code[v] for v in values]))
    return ("dictionary", body) if len(body) < len(simple) else ("plain", simple)
```

`plain` writes 8 bytes per number, or a 4-byte length and the text. `struct.pack("<H", ...)` writes a number as two bytes. `runs` returns pairs of code and length. It ends a run at 255, the largest length that fits in one byte.

The writer goes through the groups and remembers where each piece landed. `f.tell()` gives the current position in the file:

```python
for column in kinds:
    values = [row[column] for row in part]
    encoding, data = encode(values)
    pieces[column] = {"offset": f.tell(), "size": len(data), "encoding": encoding,
                      "min": min(values), "max": max(values)}
    f.write(data)
```

The heart of the reader is one `if`:

```python
for group in self.footer["groups"]:
    if where:
        name, low, high = where
        piece = group["pieces"][name]
        if piece["max"] < low or piece["min"] > high:
            continue                          # no row in this group can match
```

If the group survives, we read the needed pieces with `seek`, decode them, and check each row against the filter. We must check, because "maybe" is not "yes".

Every read goes through one small method that adds to `bytes_read`. So we can count exactly what a question costs.

We left out missing values, decimals, bit packing, compression and pages.

## 6. The real tool

[PyArrow](https://arrow.apache.org/docs/python/parquet/index.html) reads and writes Parquet from Python. pandas uses it too, behind `to_parquet` and `read_parquet`.

```python
import pyarrow as pa
import pyarrow.parquet as pq

table = pa.Table.from_pylist(rows).sort_by("ordered_on")
pq.write_table(table, "items.parquet", row_group_size=100_000, compression="zstd")

sold = pq.read_table("items.parquet", columns=["qty"],
                     filters=[("ordered_on", ">=", "2026-10-01")])
```

`columns` skips columns. `filters` skips row groups by their statistics, and then removes the rows that do not match. To see what is inside a file, ask for its footer:

```python
meta = pq.ParquetFile("items.parquet").metadata
piece = meta.row_group(0).column(0)
print(meta.num_row_groups, piece.encodings, piece.total_compressed_size)
print(piece.statistics.min, piece.statistics.max)
```

Do this whenever a query on Parquet is slower than you expect. If every group covers the same range of the filter column, you have found the reason.

Unlike CSV, the file also stores the type of each column, so a code like `00417` stays text.

### How large should a row group be?

Small groups allow finer skipping. But each group adds entries to the footer, needs its own dictionaries and causes more separate reads. Large groups are compact, but the reader must take or leave a big block.

The documentation does not agree on a number, because the authors think of different systems. On 23 December 2026, the [Parquet project](https://parquet.apache.org/docs/file-format/configurations/) recommends 512 MB to 1 GB, with the Hadoop file system in mind. The [DuckDB guide](https://duckdb.org/docs/current/guides/performance/file_formats) advises 100,000 to 1,000,000 rows, because it shares out work between processor cores by row group. [PyArrow](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.write_table.html) writes at most 1,048,576 rows per group unless told otherwise.

Start with your tool's default. Look at the footer before you change it.

**ORC** is another column file, which you may meet in older Hive systems. It has the same parts under other names: groups of rows called stripes, notes at the end of the file, and [smallest and largest values for every 10,000 rows](https://orc.apache.org/specification/ORCv1/) (checked 23 December 2026).

## 7. Arrow: the same idea in memory

A Parquet file is packed tightly, so you cannot use it directly. To find row 700 in a run-length column, you must add up the runs before it. So a reader first unpacks the data into memory. **Arrow** is a standard for how columns look there.

Take four cities, one of them missing: London, Leeds, nothing, London. Arrow keeps three blocks of memory:

| Block | Content | Bytes |
|---|---|---|
| text | `LondonLeedsLondon` | 17 |
| offsets | 0, 6, 11, 11, 17 | $5 \times 4 = 20$ |
| validity | one bit per row: 1, 1, 0, 1 | 1 |

(Real blocks are padded to a round size.) Row $i$ is the text between offset $i$ and offset $i + 1$. For row 3, that is from 11 to 17: `London`. Row 2 runs from 11 to 11, and its validity bit is 0, so it is missing and not just empty. Finding any row takes two lookups, however long the column is.

That is 38 bytes for four words, larger than an encoded file would need. Arrow spends space to gain direct access.

Because many tools agree on this layout, one can hand a column to another without converting it. When both run in the same process, they can often point at the same memory. This is called **zero copy**. It has limits: PyArrow must copy a column with missing numbers to turn it into a NumPy array, because NumPy has no validity bits.

The two formats [complement each other](https://arrow.apache.org/faq/): Parquet is for storing and Arrow is for computing.

## 8. The lab

> Run it yourself: `python code/column_file_lab.py --orders 50000`

The script makes order lines for our shop, sorted by order id. It then writes the same rows twice: in order and shuffled. Every answer is checked against a plain count over the rows. If one is wrong, the script stops.

We count **bytes and row groups**, not seconds. With the same library version, these counts come out the same each time, so we need no repeated runs.

**Experiment 1: our own format.** Four questions: the total quantity, one order, one day, and one product. Compare the groups read for rows in order with those for shuffled rows.

- *One order* and *one day* should need few groups when the rows are in order, and nearly all when shuffled.
- *One product* should gain little from the order. If it does skip some groups, look at the name. A product near the start or end of the alphabet can fall outside the range of a group by chance.
- *Total quantity* must read all groups in both files.
- Look at the bytes too. If one order costs nearly as much as the total, most of it is our JSON footer. Try a larger `--group` and see what happens to both.

**Experiment 2: real Parquet**, with three group sizes. "Bytes of columns" is what remains after skipping, without the footer. In the ordered file, smaller groups should need fewer bytes for one order, while the file as a whole grows. With a single group there is nothing to skip, sorted or not.

**Experiment 3: dictionary and codec**, one column at a time. Explain each change with section 2. `category` has three values. `line_code` is a random-looking code that is different in every row. If a dictionary makes a column larger, or `zstd` helps more without one, that is a fair result and not a mistake.

**Experiment 4: one file or many.** The same rows in one file, in files of 1,000 rows, and in files of 100. Divide the total bytes by the number of rows each time. The growth is the price of many footers and dictionaries.

Use `--seed 8` for another shuffle, and see whether your conclusions hold.

## 9. Where it breaks

**Changing one row.** The pieces are packed back to back, so a new value rarely fits in the old place. The normal way is to write the file again. To fix one 8-byte price in a 512 MB file, you write 512 MB. For data that changes row by row, use a database. Lesson [3.31](31-table-formats.md) shows how table formats soften this.

**Many tiny files.** A job that saves 100 rows every minute makes 1,440 files a day. Each has its own footer, its own dictionaries and its own trip to storage. If opening a file takes 20 ms (an example), then a year of these, 525,600 files, takes 10,512 seconds one after the other. That is almost three hours. Collect rows first, or merge the small files later.

**Unique ids.** Take eight random codes of 36 characters. As text they take 288 bytes. A dictionary holds the same 288 bytes and adds a code per row on top. Parquet writers go back to plain values when a dictionary grows too large, but random text stays large. If the code is a UUID, store it as its 16 bytes: 128 instead of 288. And min and max do not help to find one random id. For that, Parquet has an optional [Bloom filter](https://parquet.apache.org/docs/file-format/bloomfilter/), a small summary that answers "definitely not here" or "probably here".

**A filter the reader cannot use.** Statistics exist for the stored column, not for what you compute from it. `ordered_on >= '2026-10-01'` can skip groups. "The last two letters of the date are 01" cannot. Put the plain column on one side.

**Files that do not agree.** Each file has its own types. If `qty` is a whole number in January and text in February, each file is fine alone, but reading them together fails or converts. Set the types when you write (lesson [3.24](24-data-quality-and-contracts.md)).

## Exercises

**1. By hand.** A column holds the status of ten orders: paid x8, then cancelled x2. Work out the size as text, with a dictionary and runs (2 bytes per run), and with a dictionary and bit packing (round up to whole bytes).

**2. Bits per code.** How many bits does a code need for 30 products? For 200 cities? How large are the bit-packed codes of 1,000,000 rows in each case?

**3. Read the statistics.** Four groups have these date ranges: 1 to 9 January, 8 to 15 January, 14 to 31 January, 1 to 28 January. Which must be read for 10 January? What does the last group tell you about how the data was written?

**4. Three rows.** The ids 1 to 300 are shuffled and written in groups of only 3 rows. Roughly what share of the groups can be skipped for `id = 150`? Is that a good size?

**5. Harder: add bit packing.** Write `pack(codes, bits)` and `unpack(data, bits, n)` and add a third encoding to `encode`. Test that every list survives the round trip, also when the number of codes is not a multiple of 8. For which columns in the lab is it chosen?

<details>
<summary>Answers</summary>

**1.** Text: $8 \times 4 + 2 \times 9 = 50$ bytes. Dictionary: $4 + 9 = 13$ bytes. With runs: $13 + 2 \times 2 = 17$. With bit packing: 10 codes of 1 bit need 2 bytes, so $13 + 2 = 15$.

**2.** 30 products: 5 bits, because $2^4 = 16$ is too few and $2^5 = 32$ is enough. That is 5,000,000 bits, or 625,000 bytes. 200 cities: 8 bits, because $2^7 = 128$ is too few. That is 1,000,000 bytes.

**3.** Groups 2 and 4. Group 1 ends on the 9th and group 3 starts on the 14th. The last group covers nearly the whole month, so its rows were probably not sorted.

**4.** All three ids must be on the same side of 150: about $2 \times (1/2)^3 = 1/4$. So about a quarter can be skipped. It is a bad choice: 100 sets of footer entries, to skip a quarter of the data. Sorting skips far more.

**5.** The unpacking needs `n`, because the last byte may be only partly used. Bit packing should win for columns with few values in mixed order, and lose against runs where equal values sit together. Compare the sizes in your footer to check.
</details>

## Check yourself

<details>
<summary>Why is the footer at the end of the file?</summary>

The writer only knows the position, size and range of each piece after writing it. With the footer last, it can write everything in one pass.
</details>

<details>
<summary>A Parquet file has correct statistics, but a filter on customer reads every row group. Why?</summary>

The rows are not sorted by customer, so each group holds customers from the whole range. No group can be ruled out.
</details>

## Summary

- A column file stores each column together, so a question reads only the columns it names.
- Dictionary, runs, bit packing and differences use the likeness of values. For eight cities, 45 bytes become 15 sorted or 25 unsorted with runs, and 12 with bits.
- Row groups with a smallest and largest value let the reader skip rows. This works only if the rows are sorted, or nearly so, by the filter column.
- The footer at the end is the table of contents. Look at it before you guess.
- Column files are good for writing once and reading often. They are bad for changing single rows and for tiny pieces.

**Next: [3.29 Warehouses and Clusters: Moving Less Data](29-warehouses-and-clusters.md).** The same idea, now over thousands of files and many machines.

## Further reading

- [Parquet file format](https://parquet.apache.org/docs/file-format/). Short, and easy to follow once you have built your own.
- [Parquet encodings](https://parquet.apache.org/docs/file-format/data-pages/encodings/). Bit packing and delta encoding with small examples.
- [Arrow columnar format](https://arrow.apache.org/docs/format/Columnar.html). The memory layout from section 7 in full.
