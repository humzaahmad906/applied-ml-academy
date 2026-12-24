# 10.5 Data Versions

In March you trained a model on the shop's orders. In June someone asks why it behaves as it does, and you want to build it again. You have the code, the settings and the seed. You start the training, and you get a different model.

The file `orders.parquet` is not the file from March. In the first days of April some late cancellations came in, and the nightly job wrote the whole file again under the same name. The March data is gone.

(The orders in this course are real. This story is an example.)

By the end you will be able to:

- give data a name that cannot stay the same when the data changes
- build a store that keeps every version without keeping every copy
- work out how much disk space a layout costs, before you choose it
- say when a changed hash means nothing, and when it means trouble
- handle the hard case: a customer asks you to delete their data

**You need:** lessons [10.3](03-the-same-result-twice.md) and [10.4](04-tracking-experiments.md), and basic Git. **Time:** about 2 hours with the lab.

The code is in [`code/data_store_lab.py`](../code/data_store_lab.py). The lab has not been run on the real orders yet, so this lesson shows how to read its results and does not predict them.

## 1. Three repairs that do not work

**"Put the date in the file name."** So we get `orders_2011-03-28.parquet`. Then somebody repairs a mistake in the file and keeps the name, because the scripts expect it. A name typed by a person is a promise, and nothing checks it.

**"Put the data into Git."** Git was built for source code. It keeps every version of a file in the history, and everyone who clones the project normally downloads that history. With a large file that changes every night, the project soon becomes too heavy to use.

**"Filter by date."** This one sounds clever. If I want the data of 28 March, I take today's table and keep the lines with `time < "2011-03-28"`. Let us try it by hand.

On 20 March customer 7 buys 3 lamps at £30. On 2 April the shop notices a typing mistake: it was 1 lamp. The system corrects the quantity in the old line.

| | Quantity in the line of 20 March | `spend_90d` on 28 March |
|---|---|---|
| What the model saw in March | 3 | £90 |
| Today's table, filtered to before 28 March | 1 | £30 |

The line passes the filter, because its date is still 20 March. Its content is new. **A date filter tells you when things happened, not what you knew then.** Lesson [10.13](../intermediate/13-point-in-time-join.md) is about this difference. Here we need something simpler: keep the exact bytes that the model was trained on.

## 2. A name from the content

A **hash function** reads any number of bytes and returns a short number of fixed length. We use SHA-256, which returns 256 bits, written as 64 characters. Three properties matter:

- The same bytes always give the same hash, on every computer.
- If one byte changes, the hash changes completely.
- You cannot find a second file with the same hash by any practical method that is known.

So the hash can be the file's name. This is called **content addressing**. Git names every stored file and every commit in this way.

**Could two different files get the same name by accident?** With $n$ files and $2^{256}$ possible names, the chance is at most about

$$
\frac{n^2}{2 \times 2^{256}}
$$

because there are about $n^2/2$ pairs, and each pair has a chance of 1 in $2^{256}$. For a million files, $n^2 = 10^{12}$ and $2 \times 2^{256} \approx 2.3 \times 10^{77}$. The chance is about $4 \times 10^{-66}$.

## 3. A store and small pointers

We split the job into two parts.

**The store** is a folder that holds files under their hash. It only grows. A file in it is never changed, because a changed file would have another name.

**The pointer file** is a small text file with a list: this file name, this hash. It is a few lines long, so it goes into Git with your code. A commit then fixes the code *and* the data.

![Two pointer files in Git. Both use the same January and February files in the store, and each has its own March file](../images/pointers-and-store.svg)

Look at January. Both versions need it, and it is stored once. The saving comes by itself: the same bytes have the same name, so the second copy lands on the first.

### Putting a file in

```python
def put(path, store="store"):
    part = temporary_name(store)
    try:
        key = copy_and_hash(path, part)
        target = object_path(key, store)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return key
```

Two details are easy to get wrong.

**We hash the bytes that we write.** The simple way is to hash the file first and copy it afterwards. If another job changes the file between the two steps, the store holds new bytes under an old name, and every later check blames the disk. `copy_and_hash` reads each block once, and gives the same block to the hash and to the copy.

**We copy to a temporary name and then rename.** If the program dies halfway, the store has a leftover file with a strange name. It never has half a file under a good name. On one disk, `os.replace` is a single step. Lesson 10.12 uses the same trick for predictions.

### Getting it back

```python
def get(key, target, store="store"):
    source = object_path(key, store)
    if not source.exists():
        raise FileNotFoundError(f"{key} is not in the store {store}")
    part = temporary_name(Path(target).parent)
    try:
        found = copy_and_hash(source, part)
        if found != key:
            raise ValueError(f"damaged object: expected {key}, found {found}")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
```

The name of the file is also its test. We compute the hash again while copying and compare. If a disk error or a helpful colleague changed the file, you learn it now, before you train on it. The damaged file never appears under the name you asked for.

### A whole folder

`save_folder` puts every file of a folder into the store, writes the pointer file, and puts the pointer into the store as well. So **one key stands for the whole data set**. That is the key to write into your run from lesson 10.4:

```python
key = save_folder("data/orders", "data/orders.json")
log_run({"kind": "boosting"}, {"valid_log_loss": score}, {"data": key})
```

Rebuilding goes the other way: `get(key, "orders.json")`, then `restore_folder("orders.json", "restored")`.

`restore_folder` refuses to write into a folder that already contains files. Imagine that `restored` still holds a file `2011-04.parquet` from another version. Your training code reads `*.parquet`. It would load all the files, and the April lines would go into the March model without any error.

**Keep the time and your name out of the pointer.** You may want to add "saved on 28 March by Sam". Then saving the same data twice gives two different keys, and the key no longer answers "is this the same data?". Such facts belong in the run, next to the key.

> Run it yourself: `python code/data_store_lab.py hand`

It stores two versions of a tiny data set, restores the first, then damages a stored file. Before you look, work out how many files the store should hold. (Answer: 5. One February file, two March files, and two pointers.)

## 4. The layout decides the cost

Our store keeps whole files. If one line changes, the whole file is new. So the question is how much data sits in the same file as the line that changed.

Take 24 monthly files of 2 MB each, 48 MB together (example values). We save a version every day for 30 days.

**A full copy each day:** $30 \times 48 = 1440$ MB.

**The store, monthly files, only the newest month changes:** the first day costs 48 MB. Each of the other 29 days adds one new 2 MB file:

$$
48 + 29 \times 2 = 106 \text{ MB}
$$

**The store, one big file:** the file changes every day, so each day adds all 48 MB. We are back at 1440 MB. The store saved nothing, because no two versions share a file.

**The store, monthly files, and late lines.** Suppose that every day one correction also arrives for some older month. Now two files change per day:

$$
48 + 29 \times 4 = 164 \text{ MB}
$$

Still cheap. If late lines hit ten older months each day, eleven files change, and the store needs $48 + 29 \times 22 = 686$ MB. Almost half of the full copies is back. **What counts is how many files a normal day touches.**

**So why not one file per day?** Small files bring their own cost. Every Parquet file carries its own description of columns and pages, and compression works better on many rows at once (lesson 3.28, Inside a column file). And two years of daily files are hundreds of files to open. A month is a sensible first choice here.

## 5. When the hash changes and the data does not

Your colleague exports the same orders, and the key is different. Has the data changed? Not always. The hash sees bytes, and the same table can be written as bytes in many ways:

- **Row order.** A database may return rows in any order unless you ask for one.
- **The writer.** A Parquet file contains the name and version of the program that wrote it. Update the library, and the bytes differ, even if every value is the same.
- **Types.** The same numbers as 32-bit instead of 64-bit. Here be careful: this *can* change a result.

This leads to two rules.

**Hash the raw file as it came.** Do not load and save it first, because then your own library version is part of the key.

**When you write files yourself, fix everything that is free.** Sort the rows by a complete key, name the columns in a fixed order, and lock the library version (lesson 10.3).

> Optional, go deeper: comparing two tables by their values. You can jump to section 6.

When you still need to know "are these two tables equal in content?", compute a second hash from the values:

```python
def table_key(table):
    table = table[sorted(table.columns)]
    rows = np.sort(pd.util.hash_pandas_object(table, index=False).to_numpy())
    names = json.dumps([[name, str(kind)] for name, kind in table.dtypes.items()])
    return hashlib.sha256(names.encode() + rows.tobytes()).hexdigest()
```

Each row becomes one number. We sort the numbers, so the row order no longer matters, and hash the sorted list.

**Why sort, and not combine the numbers with XOR?** XOR is a common trick, because it does not depend on order. But a number XOR itself is 0. Say row A hashes to 5 and row B to 3. A table with A once and B twice gives

$$
5 \oplus 3 \oplus 3 = 5
$$

which is the same as a table with only A. Both B lines have disappeared from the hash.

Use `table_key` to *compare* two tables on one machine, and not as a name in the store. pandas does not promise the same row hashes in every version.

So a new byte hash with the same table key means: same content, written differently. If both are new, the data has changed. Find out which rows before you train.

## 6. What to keep

You could store every file your pipeline makes. Ask instead: could I make it again?

| Data | Keep every version? | Why |
|---|---|---|
| Raw exports | Yes | Nobody can make them again. The source has moved on |
| Hand-made labels and corrections | Yes | They cost human time |
| Features | Usually not | Raw data plus the code of that commit gives them again |
| The training rows of a released model | Yes | You will compare new data with them (lesson [10.6](06-data-checks.md)) |
| The model | Yes | Training again may not give equal bits (lesson 10.3) |

A store is not a backup. If the laptop burns, all versions are gone. Keep a second copy somewhere else, and try to restore from it now and then.

## 7. The tool: DVC

[DVC](https://doc.dvc.org/) does what we built, and works together with Git. Its licence is Apache-2.0. Version 3.67.1 was the newest on 23 December 2026.

```bash
uv pip install dvc
dvc init
dvc remote add -d shopstore /path/to/dvcstore
dvc add data/orders
git add data/orders.dvc data/.gitignore .dvc/config
git commit -m "Orders as of 28 March"
dvc push
```

Try it in a small Git repository of your own. The repository of this course ignores `data/`, and DVC refuses to write a pointer file that Git ignores.

Line by line:

- `dvc init` belongs in the top folder of the repository. In a folder below it, type [`dvc init --subdir`](https://doc.dvc.org/command-reference/init).
- `dvc remote add -d` names a second storage place and makes it the default. A plain folder is enough.
- `dvc add` copies the files into a cache inside the project, writes the pointer `data/orders.dvc`, and tells Git to ignore the data itself.
- `dvc push` copies the cached files to the remote. **If you forget it, your colleague gets a pointer to a file that exists only on your laptop.** Git will not warn you.

To go back, take the old pointer from Git, and let DVC bring the data into line with it:

```bash
git checkout <commit> -- data/orders.dvc
dvc checkout data/orders.dvc
```

If the files are not in your cache, run `dvc pull` first. The design is the one you know. The [cache](https://doc.dvc.org/user-guide/project-structure/internal-files) holds files under their hash, with the first two characters as a folder name. For a folder, DVC stores a list with one name and one hash per file, like our pointer.

It also has the same limit. The hash belongs to a whole file. If you give DVC one big file, each version costs a full copy. **DVC does not split your data by month. That is your job.**

One difference: DVC uses the older hash MD5. People can build two different files with the same MD5 on purpose, and [RFC 6151](https://www.rfc-editor.org/rfc/rfc6151) says not to use it where that matters. An MD5 key protects you from mistakes, not from an attacker who can choose the files.

### When DVC is not the answer

| Your situation | A good choice |
|---|---|
| Files in a project, a small team | DVC, or a small store like ours |
| Large tables that many jobs read and write | A table format with versions (lesson 3.31, Table formats: files that act like a table). Check for how long old versions are kept: the clean-up may delete the one you need |
| A database that must show old values to its users | History tables (lesson 3.19, Keeping history) |
| One export a month, never changed | A folder that nobody may overwrite, plus a list of hashes |

## 8. The lab: which layout, on real orders? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

**The question.** For 30 daily versions of the shop's orders, how much space do three layouts need: one file, one file per month, one file per day?

**The data.** All orders from the shop, starting with what was known on 1 March 2011, one version per day. Each version holds the lines that had arrived before midnight.

**What is simulated.** The data set does not say when a line reached the shop's system, so we invent it. In the first case every line arrives at once. In the second, 1% of the invoices arrive between 1 and 45 days late. All layouts see the same late lines.

**The scores.** For each layout: the first version, the store after 30 days, and 30 full copies, in MB.

> Run it yourself: `python code/data_store_lab.py growth`

How to read it:

- **Compare the first versions.** All three hold the same lines. The difference is the price of small files.
- **Then the growth**, which is the store minus the first version. For the layout by day without late lines, it should be close to the pure new data. If it is not, something rewrites old files.
- **Compare the two cases.** The layout whose growth rises most is the one that late lines hurt.
- **Look for the case where the store does not help.** With one file, the store should be about as large as the full copies. If it is much smaller, ask which versions were identical, and why.
- **The winner depends on the late share.** 1% is our invention. Before you use the result at work, measure how many old files a normal day changes in your system.

There is no error range, because file sizes are counted, not estimated. The uncertain part is the assumption about late lines.

## 9. Where it breaks

### Cleaning up deletes the past

After a year, the store is large. The obvious clean-up is: delete every file that no pointer mentions. But *which* pointers?

Look at the figure again. You are on today's commit, so your folder contains only the pointer of 4 April. It does not mention the first March file. A clean-up that reads only this pointer deletes that file, and the March model can never be rebuilt.

DVC has this trap too. `dvc gc --workspace` keeps only what the current files refer to. `dvc gc --all-commits` keeps what any commit refers to. With `--cloud` it also deletes from the remote, and [the docs](https://doc.dvc.org/command-reference/gc) call that option dangerous, because it cannot be undone without another copy.

A better rule starts from the models. Keep the data of every model that was ever released, for as long as someone may ask about it.

### A key without a store

A run names its data key, and the store was on a laptop that has been returned. The hash proves what you no longer have. Try a restore on another computer before you need it. Project [10.7](07-project-rebuild.md) makes a second person do that.

### "Never change history" against "delete my data"

This one has no clean solution. A customer asks the shop to erase their data. In the EU, [Article 17 of the GDPR](https://gdpr-info.eu/art-17-gdpr/) gives people this right, with exceptions, for example where a law requires you to keep records. Our store is built so that nothing can be changed or removed.

Suppose their lines are in 5 of the 24 monthly files, and each of those exists in 3 versions. Then 15 stored files must be rewritten. Each gets a new hash. So every pointer that names one of them is wrong, the keys of those data sets change, and the runs that carry the old keys point to nothing.

You have three ways out, and each has a price:

| Way | How | Price |
|---|---|---|
| **Keep people out of the store** | Before saving, replace the customer number by a random code. Keep the table that links codes to people in one normal database, and delete the row there | The rest still describes one person's purchases. Data that can be linked back [still counts as personal data](https://gdpr-info.eu/recitals/no-26/), and rare purchases may identify someone without the table |
| **Delete old versions after a fixed time** | Keep the pointer, the hash, the scores and the date of deletion | After that day, the model cannot be rebuilt |
| **One encryption key per customer** | Encrypt each customer's fields with their own key. To erase, destroy the key | More code, slower reading, and losing the key store means losing everything |

For our shop I would start with the first two together. The model needs to know that two orders come from the same customer. It never needs to know who that is.

Whatever you choose, do it before the first file goes in. Write the erased versions down honestly: "This run cannot be rebuilt, because its data was deleted on this date". A rebuild that quietly uses different data is worse than a gap.

The model may have kept something about the customer too: see lesson 8.33 (What a model gives away). For the legal side, ask a lawyer.

## Exercises

**1. Costs by hand.** You have 12 monthly files of 5 MB. Every day the newest file and one older file change. How much does the store hold after 10 daily versions? And 10 full copies? (Answer: $60 + 9 \times 10 = 150$ MB. Full copies: 600 MB.)

**2. Same or not?** For each change, say whether the byte hash and the `table_key` change: (a) rows sorted differently, (b) one price corrected, (c) a file copied to another folder, (d) the Parquet library updated and the file written again, (e) one of two identical lines removed. (Answer: (a) byte hash only. (b) Both. (c) Neither: the name is not part of the content. (d) The byte hash, because the file names its writer. The table key stays the same as long as pandas itself did not change. (e) Both.) (If you skipped the optional part, answer for the byte hash only.)

**3. Write the clean-up.** Write `unused(pointers, store)`: it takes a list of pointer files and returns the keys in the store that none of them needs. Return them and do not delete. Which keys will it list by mistake, given that `save_folder` also stores the pointers? (Answer: the keys of the pointer files themselves. Hash each pointer you were given, and keep those keys too.)

## Check yourself

<details>
<summary>Why is filtering today's table by date not the same as keeping a version?</summary>

The filter uses the date of the event. If an old line was corrected later, it passes the filter with its new content. The model saw the old content.
</details>

<details>
<summary>You store one 2 GB file each day, and one line in it changes. What does content addressing save?</summary>

Nothing. The whole file has a new hash, so a full copy is stored. Split the data so that most files stay the same from day to day.
</details>

## Summary

- A name that a person types can stay the same while the content changes. A hash cannot.
- Store each file under its hash, and keep a small pointer file in Git. One key then names a whole data set. Write it into every run.
- The store saves space only when versions share files. In our example, monthly files need 106 MB instead of 1440, and one big file saves nothing.
- Bytes can change while the content stays the same. Hash raw files as they came, and compare values before you raise an alarm.
- Clean-up and erasure both fight against "keep everything". Decide the rules before you store the first file, and keep personal data out where you can.

**Next: [10.6 Data Checks at the Door](06-data-checks.md).** You can now prove which data a model saw. That does not mean the data was right. Next we stop a broken batch before it is stored.

## Further reading

- [Git Internals: Git Objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects). The same idea inside Git, step by step, with commands you can try.
- [DVC: internal files](https://doc.dvc.org/user-guide/project-structure/internal-files). Compare the cache with our store.
