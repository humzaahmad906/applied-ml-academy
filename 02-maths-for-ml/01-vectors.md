# 2.1 Turning Things into Vectors

A computer cannot compare two flats, two songs or two customers. It can compare numbers. So nearly every machine learning system begins by turning each thing into a list of numbers, and then asks which lists are close to each other. This lesson is about that list, and about the word "close", which hides a decision that is easy to miss.

By the end you will be able to:

- turn a thing into a vector, and picture it as a point and as an arrow
- mix vectors, and find the mix that reaches a given target
- measure length and distance in two ways, and say how they differ
- explain why changing the units changes the "nearest" answer, and choose units on purpose

**You need:** school maths, basic Python, and NumPy arrays from lesson 1.11 (NumPy arrays and speed). **Time:** about 2 hours with the lab.

The code is in [`code/vectors_lab.py`](code/vectors_lab.py). It needs only NumPy.

## 1. The problem: find the flat most like this one

A friend likes a flat of 70 square metres with 3 rooms, but it is already taken. Two others are free:

| Flat | Area (m²) | Rooms |
|---|---|---|
| The one they wanted | 70 | 3 |
| A | 74 | 3 |
| B | 71 | 1 |

Which one is more like the first? Most people say A. It has the same rooms and is a little bigger. B is a large studio.

Now let a program decide. Write each flat as a list, `[area, rooms]`, and use the ordinary straight-line distance. Section 4 derives it. For now, take the difference in each column, square, add, and take the square root.

- To A: the differences are 4 and 0, so the distance is $\sqrt{4^2 + 0^2} = 4$.
- To B: the differences are 1 and $-2$, so the distance is $\sqrt{1^2 + (-2)^2} = \sqrt{5} = 2.236$.

The program picks B, the studio.

There is no bug. The sum is right. The trouble is that the program treats one square metre and one room as the same amount of difference, so four extra square metres count for more than losing two whole rooms.

## 2. A vector is a list with a fixed order

A **vector** is an ordered list of numbers. Each number is called an **entry**. The number of entries is the vector's **dimension**. The flat `[70, 3]` has dimension 2.

The order carries the meaning. `[3, 70]` would be a cupboard with 70 rooms. Nothing in the numbers tells you which slot is which, so every vector in a table must use the same order and the same units.

In machine learning each entry is often called a **feature**: one measured fact about the thing. A grey image of 8 by 8 pixels can be a vector of 64 brightness values, row after row. A text can be a vector of word counts, with one slot for each word of a fixed list.

Each choice throws something away. Word counts do not know the order of the words. If a difference is not in the list, no later step can bring it back.

### Two pictures of the same list

Draw area to the right and rooms upwards. The vector `[70, 3]` can then be seen in two ways.

- **As a point.** It is the place you reach by going 70 to the right and 3 up. This is good for asking what is near what.
- **As an arrow.** It is the movement of 70 to the right and 3 up, wherever you start. This is good for asking what changes on the way from here to there.

Subtracting two points gives an arrow. If $a$ is where you want to be and $b$ is where you are, then $a - b$ is the step that takes you there, because $b + (a - b) = a$.

For our flats, A minus the query is $[4, 0]$: add four square metres and change no rooms. The distance between two things will be the length of the arrow between them.

With 64 entries you cannot draw the picture. But the rules below use only the entries, so they work the same in any dimension.

## 3. Mixing vectors

Both basic operations work entry by entry.

- **Add** two vectors of the same dimension: $[2, 1] + [1, 3] = [3, 4]$. Walk the first arrow, then the second from where you stopped.
- **Scale** a vector by a number: $2\,[1, 3] = [2, 6]$. The arrow becomes twice as long. A negative number turns it around.

Do both and you get a **linear combination**: scale some vectors, then add them.

$$
c_1 v_1 + c_2 v_2 + \dots + c_k v_k
$$

The numbers $c_1, \dots, c_k$ are called **weights** or **coefficients**.

### Finding the mix by hand

Which mix of $[2, 1]$ and $[1, 3]$ gives $[4, 7]$? Call the weights $c$ and $d$. Each entry gives one equation:

$$
2c + d = 4, \quad c + 3d = 7
$$

From the first, $d = 4 - 2c$. We may put that into the second, because both must hold at once:

$$
c + 3(4 - 2c) = 7
$$

$$
12 - 5c = 7, \quad \text{so } c = 1 \text{ and } d = 2
$$

Check: $1\,[2, 1] + 2\,[1, 3] = [2 + 2,\ 1 + 6] = [4, 7]$. It works.

These two arrows can reach every target in the plane, because they lie on different lines. $[1, 2]$ and $[2, 4]$ cannot. The second is twice the first, so any mix stays on one line, and $[4, 7]$ is not on it. Lesson 2.5 is about how much a set of vectors can reach.

### Why this matters for models

Suppose a model guesses the price of a flat as

$$
\text{price} = w_1 \times \text{area} + w_2 \times \text{rooms}
$$

For a whole table of flats, the list of predicted prices is $w_1$ times the area column plus $w_2$ times the rooms column. It is a linear combination of the columns, and training means searching for good weights. Lesson 2.6 finds the best ones from exactly this picture.

## 4. How long is an arrow?

The length of a vector is called its **norm**. There is more than one sensible way to measure it.

### Straight-line length (L2)

The arrow $[3, 4]$ goes 3 right and 4 up. Those two moves and the arrow form a triangle with a right angle. Pythagoras says the squares of the short sides add up to the square of the long side:

$$
\text{length}^2 = 3^2 + 4^2 = 25, \quad \text{so length} = 5
$$

For three entries, such as $[1, 2, 2]$, do it in two steps.

1. On the floor, go 1 and then 2. By Pythagoras the floor distance squared is $1^2 + 2^2 = 5$.
2. Now go up 2. Up is at a right angle to every line on the floor, so Pythagoras applies again. The short sides are the floor distance and the height:

$$
\text{length}^2 = 5 + 2^2 = 9, \quad \text{so length} = 3
$$

The square root from step 1 was never needed, because step 2 squares it again. Each further entry just adds one more square. So for any dimension $n$:

$$
\|v\|_2 = \sqrt{v_1^2 + v_2^2 + \dots + v_n^2}
$$

This is the **L2 norm**. When people write $\|v\|$ or $|v|$ with no small number, they mean this one.

### Street-grid length (L1)

In a city with a square street grid, going 3 blocks east and 4 blocks north means walking 7 blocks. Adding up the sizes and ignoring the signs gives the **L1 norm**:

$$
\|v\|_1 = |v_1| + |v_2| + \dots + |v_n|
$$

For $[3, -4]$ the L1 norm is $3 + 4 = 7$, and the L2 norm is 5. L1 is never smaller than L2, because the straight line is the short cut.

### Distance

The distance between two points is the length of the arrow between them:

$$
d(a, b) = \|a - b\|
$$

The two norms can disagree about who is nearest. Stand at $[0, 0]$ and compare two places:

- To $[3, 3]$: L2 gives $\sqrt{18} = 4.243$, L1 gives 6.
- To $[0, 5]$: both give 5.

L2 prefers the first place, and L1 the second. The reason is the squaring. L2 punishes one big difference more than several small ones, since $5^2 = 25$ is more than $3^2 + 3^2 = 18$. L1 only asks for the total.

So use **L2** when one large difference should count heavily, or when the space is physical. It is also the easiest to do algebra with, as the next lesson shows. Use **L1** when you do not want a single strange column to decide everything.

### Going via somewhere else never helps

A direct trip is never longer than a trip with a stop on the way:

$$
d(a, c) \le d(a, b) + d(b, c)
$$

This is the **triangle inequality**. For L1 it follows from ordinary numbers: $|x + y| \le |x| + |y|$, because opposite signs can only cancel. Set $x = a_i - b_i$ and $y = b_i - c_i$, so that $x + y = a_i - c_i$, and add up over all entries $i$. For L2 the proof needs the dot product, so we finish it in lesson 2.2.

It looks obvious, yet it makes searches faster. Sort the points into groups in advance. Point $x$ is 2 away from its group's centre $m$. A query $q$ is 10 away from $m$. The rule says $d(q, m) \le d(q, x) + d(x, m)$, so

$$
d(q, x) \ge d(q, m) - d(x, m) = 10 - 2 = 8
$$

If we have already found something at distance 3, we can skip $x$ without measuring it. If the whole group lies within 2 of the centre, we skip the whole group. The [scikit-learn guide to nearest neighbours](https://scikit-learn.org/stable/modules/neighbors.html) describes its ball tree in these terms (page checked 23 December 2026).

## 5. Units are a hidden decision

Back to the flats. Look at the squared distance:

$$
d^2 = (\text{area difference})^2 + (\text{rooms difference})^2
$$

The two parts are simply added. So the formula claims that *one square metre is as big a difference as one room*. Nobody decided that. It came in with the units.

Let us decide it instead. Say that 20 square metres matter about as much as one room. To make that true, divide the area by 20 before measuring. The query becomes $[3.5, 3]$, A becomes $[3.7, 3]$ and B becomes $[3.55, 1]$.

- To A: $\sqrt{0.2^2 + 0^2} = 0.2$.
- To B: $\sqrt{0.05^2 + 2^2} = \sqrt{4.0025} = 2.0006$.

Now A wins easily, as it should.

![The same three flats, raw and after dividing area by 20](images/01-units-change-nearest.svg)

Both halves are drawn at the same scale. Nothing happened to the flats. We squeezed one axis.

### Where does the answer flip?

Is 20 the right number? Divide the area by an unknown $s$ and ask when A is nearer. Distances are never negative, so we may compare squares:

$$
\left(\frac{4}{s}\right)^2 < \left(\frac{1}{s}\right)^2 + 2^2
$$

Take $1/s^2$ from both sides, then multiply by $s^2$, which is positive, and divide by 4:

$$
\frac{15}{s^2} < 4, \quad \text{so } s^2 > 3.75 \text{ and } s > 1.94
$$

So A wins whenever one room is worth more than about 2 square metres. The exact value 20 does not matter here. A good habit: when you guess a number, find out how wrong it could be before the answer changes.

### A default when you have no opinion

With 50 columns you will not have an opinion about each one. The usual default is to divide each column by its own **standard deviation**, a measure of how spread out the column is. To find it, take each value minus the column's mean, square, average, and take the square root. Lesson 2.19 explains why this is a good measure.

Take three flats with areas 50, 70 and 90, and rooms 1, 3 and 5.

- Area: the mean is 70, the differences are $-20, 0, 20$, the average square is $800/3 = 266.7$, and the spread is 16.33.
- Rooms: the mean is 3, the differences are $-2, 0, 2$, the average square is $8/3 = 2.667$, and the spread is 1.633.

The exchange rate is now $16.33/1.633 = 10$ square metres for one room. The data chose it, not the units. With this rate, A is at $4/16.33 = 0.245$ and B is at $\sqrt{(1/16.33)^2 + (2/1.633)^2} = 1.226$. A wins again.

Many libraries also subtract the mean, which is called **standardising**. For distances the mean cancels:

$$
\frac{a - m}{s} - \frac{b - m}{s} = \frac{a - b}{s}
$$

Moving all the points together does not change how far apart they are.

Dividing by the spread also cancels the units. In square feet every area is multiplied by the same constant, and so is the spread, so the ratio stays the same.

It is still only a default. It says that a typical difference matters equally in every column. A column that is useless for your question gets a full vote anyway.

## 6. Build it

First with loops, so that nothing is hidden:

```python
def l2(v):
    return math.sqrt(sum(x * x for x in v))

def nearest_loops(query, points, k=1):
    found = []
    for i, point in enumerate(points):
        difference = [q - p for q, p in zip(query, point, strict=True)]
        found.append((l2(difference), i))
    return [i for _, i in sorted(found)[:k]]
```

We sort pairs of (distance, row number), so ties are broken by row number. `strict=True` makes `zip` raise an error if the lists have different lengths. Without it, `zip` quietly stops at the shorter one, and you would measure only some of the columns.

Now the same thing in NumPy:

```python
def nearest(query, points, k=1):
    distances = np.linalg.norm(points - query, axis=1)
    return np.argsort(distances, kind="stable")[:k]
```

`points` has shape (n, d), with one flat per row, and `query` has shape (d,). The subtraction takes the query away from every row at once, which is the broadcasting of lesson 1.12. The result has shape (n, d): one arrow per flat. Then `axis=1` collapses the columns, so `distances` has shape (n,), one length per row. Without `axis=1`, [`np.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) raises no error and returns a single number for the whole table. Pass `ord=1` together with `axis=1` to get L1 lengths.

To rescale, divide both sides by the same row of scales:

```python
scale = column_spread(points)
rows = nearest(query / scale, points / scale, k=5)
```

`column_spread` is `points.std(axis=0)` plus one check. A column with the same value in every row has a spread of 0, and dividing by it gives `nan` or `inf`. Our function stops with an error instead.

The scale comes from the flats we already have, and the query must use the same one.

### The tools people use

At work you would combine two pieces of scikit-learn. [`StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) learns the mean and spread from one table and applies them to others. [`NearestNeighbors`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestNeighbors.html) does the search. Its default is the L2 distance, and `p=1` switches to L1. (Both pages checked 23 December 2026.) Our version is fine for a few thousand rows. For millions of vectors there are special indexes, built in [lesson 7.6](../07-llm-applications/06-vector-search.md). None of these tools will ask about your units.

## 7. The lab: change one unit and watch the neighbours

> Run it yourself: `python vectors_lab.py` (from the `code/` folder)

The script first checks the main hand examples, and that the loop and NumPy versions agree. If not, it stops with an error.

**The question:** how much does the choice of units matter, and does scaling find *better* neighbours, or only different ones?

**The data** is generated, not real. There are 300 known flats and 200 new ones, each with area, rooms and metres to the station. The price, in thousands, follows a rule we wrote: 3 for each square metre, 20 for each room, minus 0.02 for each metre to the station, plus random noise. Price is our judge of "similar": a good neighbour should have a similar price.

**What is compared.** For each new flat we find its nearest known flat, four times:

1. raw columns, station in metres
2. raw columns, station in kilometres
3. each column divided by its spread
4. each column weighted by the true price rule

Between 1 and 2, only a unit changed. Setting 4 is cheating, since in real life nobody gives you the rule. It is there as a reference.

**How it stays honest.** In settings 1 to 3 prices only judge a neighbour. They never help to find it. The spread is computed from the known flats, not the new ones.

**The scores** for each setting:

- *Neighbours that changed*: the share of new flats that got a different neighbour from setting 1.
- *Mean price gap*: how far the neighbour's price is from the new flat's price, on average. Lower is better.
- *Improvement over metres*, with a 95% bootstrap range: resample the new flats many times and see how much the average moves (lesson 2.25).

**How to read it.**

- For setting 1 itself, nothing changes and the improvement is exactly zero. That is a check on the code.
- For setting 2, every neighbour that changed did so because somebody wrote kilometres instead of metres. Ask which column was in charge before, and which one is now.
- If the whole range for setting 3 is above zero, dividing by the spread found better neighbours. If the range includes zero, the lab cannot tell: the neighbours may be different without being better.
- If setting 3 has a larger gap than setting 2, the code is not broken. A wrong unit can happen to favour the column that matters most, while dividing by the spread gives every column an equal vote.

The size of the improvement depends on a rule we made up. What carries over is the test: judge your scaling by something you care about.

## 8. Where it breaks

**One odd column takes over.** Two things differ by 1 in four columns and by 10 in a fifth. The squared L2 distance is $1 + 1 + 1 + 1 + 100 = 104$, so the fifth column supplies $100/104 = 96\%$ of it. With L1 the total is 14 and that column supplies $10/14 = 71\%$. L1 softens the problem but does not remove it. Look at the parts of a few distances to check.

**A typing mistake ruins the spread.** Someone enters 7,000 square metres instead of 70. With areas 50, 70, 90 and 7,000, the spread jumps from 16.33 to about 3,001. After dividing, 4 square metres become 0.0013. One bad row has made the area column vanish for every normal flat. Look at the smallest and largest value of each column before you scale.

**Numbers that are not amounts.** Suppose districts are numbered 1 (harbour), 2 (old town) and 3 (airport). As a feature, this claims that the old town is exactly the average of the other two. The numbers are only names. Give each district its own slot instead: harbour is $[1,0,0]$, old town is $[0,1,0]$, airport is $[0,0,1]$. This is called **one-hot** encoding. Now any two different districts are $\sqrt{1^2 + 1^2} = \sqrt{2}$ apart, so none is falsely closer. Customer numbers and error codes have the same problem. Lesson 4.5 (Preparing features) covers the choices.

**Useless columns.** Each column adds a square to $d^2$, and a square is never negative. So a column that has nothing to do with your question only adds noise, and enough of them drown the good ones.

## Exercises

**1. By hand.** Let $a = [2, 3]$ and $b = [5, 7]$. Find $a - b$, the L2 distance and the L1 distance. (Answer: $[-3, -4]$, 5 and 7.)

**2. Find the mix.** Which weights turn $[1, 1]$ and $[1, -1]$ into $[5, 1]$? (Answer: 3 and 2.)

**3. Skip or measure?** A query is 12 from a group's centre, and every member of the group is within 4 of the centre. Your best match so far is at distance 7. Must you look inside the group? What if the best so far is at 9? (Answer: every member is at least $12 - 4 = 8$ away. With 7, skip the group. With 9 you must look.)

**4. In code.** Add an L1 option to `nearest`. Test it on the two places in section 4, where L1 and L2 must give different answers.

**5. Explain the units.** A colleague compares runners by height in metres and weekly distance in metres. One is 1.60 m tall and runs 40,000 m a week. The other is 1.95 m and runs 40,010 m. What does the raw distance say, and what would you do? (Answer: $\sqrt{0.35^2 + 10^2} = 10.006$. Nearly all of it comes from 10 metres of running a week, and the large height difference is invisible. Divide each column by its spread, or choose the exchange rate yourself, then check some pairs you can judge by eye.)

## Check yourself

<details>
<summary>Why did the raw distance choose the studio?</summary>

It treats one square metre and one room as equal differences, so four square metres beat two rooms.
</details>

<details>
<summary>You multiply every column by the same number, 10. Do the neighbours change?</summary>

No. Every distance becomes 10 times bigger, so the order stays the same.
</details>

<details>
<summary>Is dividing by the standard deviation always right?</summary>

No. It gives each column an equal vote, including useless ones, and one extreme value can spoil it. It is a sensible default to test, not a law.
</details>

## Summary

- A vector is an ordered list of numbers: a point when you ask what is near, an arrow when you ask what changed.
- A linear combination scales vectors and adds them. A linear model's predictions are one.
- Distance is the length of the difference. L2 is the straight line. L1 adds up the sizes, and is less easily ruled by one large difference.
- Units are weights. Changing one unit can change the nearest neighbour, so choose the exchange rate on purpose or divide by the spread, and test the choice.

**Next: [2.2 Dot products, angles and projection](02-dot-products.md).** Distance has a second weakness. It thinks a long text and a short text on the same subject are far apart. To fix that we compare directions instead of positions.

## Further reading

- Margalit and Rabinoff, [*Interactive Linear Algebra*, chapter on vectors](https://textbooks.math.gatech.edu/ila/vectors.html). Free, with drawings you can move.
- 3Blue1Brown, [*Linear combinations, span, and basis vectors*](https://www.3blue1brown.com/lessons/span). On section 3.
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/). Free PDF, more formal.
