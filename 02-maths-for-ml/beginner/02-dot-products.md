# 2.2 Dot Products, Angles and Projection

A short text and a long text can be about exactly the same thing. Straight-line distance does not know that. It sees one small vector and one large vector, and calls them far apart. In this lesson we build the tool that compares directions instead: the **dot product**. The same small sum also gives us projection, which is the idea behind least squares, PCA and much more.

By the end you will be able to:

- derive why a dot product measures an angle
- use cosine similarity, and say what it ignores
- work out a projection from one idea, without remembering a formula
- write a cosine search that does not break on empty rows

**You need:** [lesson 2.1](01-vectors.md), and sine and cosine from school. **Time:** about 2 hours with the lab.

The code is in [`code/dot_products_lab.py`](../code/dot_products_lab.py). It needs only NumPy.

## 1. The problem: distance dislikes long texts

Turn each text into word counts for a list of three words: `[engine, wing, recipe]`.

| Text | Vector |
|---|---|
| Query | $q = [2, 1, 0]$ |
| Long text, same topic | $x = [6, 3, 0]$ |
| Short text, other topic | $y = [2, 0, 2]$ |

The long text uses the words in exactly the same proportions as the query. It only says everything three times. The other text is half about cooking. Now measure:

- $\|q - x\| = \sqrt{4^2 + 2^2} = \sqrt{20} = 4.472$
- $\|q - y\| = \sqrt{0^2 + 1^2 + 2^2} = \sqrt{5} = 2.236$

Distance picks the text with the recipes.

The scaling from lesson 2.1 does not help here. All three columns are already in the same unit, a word count. The trouble is in the *rows*. One row is longer than another, and distance mixes up "says more" with "says something else".

We want to ask: do these arrows point the same way?

## 2. The dot product

Multiply the matching entries and add up the results:

$$
a \cdot b = a_1 b_1 + a_2 b_2 + \dots + a_n b_n
$$

Two vectors go in, and one number comes out. For the query and the long text: $2 \times 6 + 1 \times 3 + 0 \times 0 = 15$.

We need three facts, and each comes straight from the definition.

- **Order does not matter:** $a \cdot b = b \cdot a$, because $a_i b_i = b_i a_i$.
- **It opens brackets like ordinary multiplication:** $a \cdot (b + c) = a \cdot b + a \cdot c$, because this is true for each entry. Numbers can move out in the same way: $a \cdot (t\,b) = t\,(a \cdot b)$.
- **A vector with itself gives its squared length:** $a \cdot a = a_1^2 + \dots + a_n^2 = \|a\|^2$.

You have met this sum already. The price model in lesson 2.1, $w_1 \times \text{area} + w_2 \times \text{rooms}$, is the dot product of a weight vector and a flat.

## 3. Why it measures an angle

The definition says nothing about angles. To find the angle, work out the squared distance between two arrows in two ways, and compare.

**With geometry.** Let $\theta$ be the angle between $a$ and $b$. Turn the page until $b$ lies along the horizontal axis. Turning changes no lengths and no angles. The tip of $b$ is now at $(\|b\|,\ 0)$, and the tip of $a$ is at $(\|a\|\cos\theta,\ \|a\|\sin\theta)$. By Pythagoras:

$$
\|a - b\|^2 = (\|a\|\cos\theta - \|b\|)^2 + (\|a\|\sin\theta)^2
$$

Open the bracket, and use $\cos^2\theta + \sin^2\theta = 1$:

$$
\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2\,\|a\|\,\|b\|\cos\theta
$$

This is the **law of cosines**. At 90 degrees the cosine is 0 and it becomes Pythagoras.

**With algebra.** A squared length is a dot product with itself, so open the brackets with the rules from section 2:

$$
\|a - b\|^2 = (a - b) \cdot (a - b) = \|a\|^2 + \|b\|^2 - 2\,a \cdot b
$$

Both lines describe the same number. Take away what they share, and divide by $-2$:

$$
\boxed{\ a \cdot b = \|a\|\,\|b\|\cos\theta\ }
$$

So a sum of products knows the angle. Lengths are never negative, so the sign comes from the cosine alone:

| Dot product | Angle | The arrows |
|---|---|---|
| positive | below 90° | point broadly the same way |
| zero | exactly 90° | are **perpendicular** (also called **orthogonal**) |
| negative | above 90° | point broadly opposite ways |

(If one of the vectors is zero, the dot product is zero as well, but there is no angle to speak of.)

We drew this on a page. Two arrows in 64 dimensions still lie in one flat sheet, so the same picture holds there.

## 4. Cosine similarity

The dot product mixes three things: two lengths and an angle. To keep only the angle, divide by the lengths:

$$
\cos\theta = \frac{a \cdot b}{\|a\|\,\|b\|}
$$

This is **cosine similarity**. It runs from $-1$ (opposite) through 0 (perpendicular) to 1 (same direction). Now try the texts again.

- Query and long text: $\dfrac{15}{\sqrt{5}\,\sqrt{45}} = \dfrac{15}{\sqrt{225}} = 1$.
- Query and other text: $\dfrac{2 \times 2 + 1 \times 0 + 0 \times 2}{\sqrt{5}\,\sqrt{8}} = \dfrac{4}{\sqrt{40}} = 0.632$.

The long text wins, with the highest score there is.

Could we have used the plain dot product? Here it gives 15 against 4, which is also right. But now add a very long text on the other topic, $z = [20, 0, 20]$. Its dot product with the query is 40, and it takes first place. Its cosine is still 0.632, because it points the same way as $y$. **Distance is unfair to long vectors, and the dot product is unfair to short ones.** Cosine is neither.

### On unit vectors, distance and cosine agree

A **unit vector** has length 1. To make one, divide a vector by its own length. If $u$ and $v$ are both unit vectors, the algebra line from section 3 becomes

$$
\|u - v\|^2 = 1 + 1 - 2\,u \cdot v = 2 - 2\cos\theta
$$

When the cosine goes up, the distance goes down, always. So the nearest neighbour by distance is also the best match by cosine, and the whole ranking is the same. Check it on $q$ and $y$: scale both to length 1, and their squared distance is $2 - 2 \times 0.632 = 0.735$.

This is why search systems scale every vector to length 1 once, when it is stored. After that a cosine is only a dot product, and an index built for distance can be used for cosine too. [Lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md) uses this for embeddings.

## 5. Projection: how much of a lies along b?

Here is a second question. You may only move along the line through $b$. How close can you get to the tip of $a$? The answer is called the **projection** of $a$ onto $b$. Think of it as the shadow of $a$ on that line, with the light shining straight at the line.

You do not need to remember a formula. You need one idea: **what is left over must be perpendicular to the line.** If the leftover still leaned along the line a little, you could take one more step along the line and get closer.

Every point on the line is $t\,b$ for some number $t$. The leftover is $a - t\,b$. Perpendicular means that the dot product is zero:

$$
(a - t\,b) \cdot b = 0
$$

Open the bracket:

$$
a \cdot b - t\,(b \cdot b) = 0
$$

As long as $b$ is not zero, we can divide by $b \cdot b$:

$$
t = \frac{a \cdot b}{b \cdot b}, \qquad \text{projection} = \frac{a \cdot b}{b \cdot b}\,b
$$

### Work one out by hand

Project $a = [3, 4]$ onto $b = [2, 1]$.

- $a \cdot b = 6 + 4 = 10$ and $b \cdot b = 4 + 1 = 5$, so $t = 2$.
- The projection is $2\,[2, 1] = [4, 2]$.
- The leftover is $[3, 4] - [4, 2] = [-1, 2]$.
- Check: $[-1, 2] \cdot [2, 1] = -2 + 2 = 0$. Perpendicular, as promised.

![The vector a split into a shadow along b and a leftover at a right angle](../images/02-projection.svg)

The lengths fit as well. The squared length of $a$ is 25. The shadow has $16 + 4 = 20$, the leftover has $1 + 4 = 5$, and $20 + 5 = 25$. That is Pythagoras again: the shadow and the leftover are the short sides, and $a$ is the long side.

### Is it really the nearest point?

Take any other point on the line, $s\,b$. The arrow from it to $a$ is the leftover $r$ plus a step along the line:

$$
a - s\,b = r + (t - s)\,b
$$

These two parts are perpendicular, so the squares add:

$$
\|a - s\,b\|^2 = \|r\|^2 + (t - s)^2\,\|b\|^2
$$

The last term is never negative, and it is zero only when $s = t$. So the projection is the nearest point, and the only one.

Remember this argument. In lesson 2.18 the line becomes a whole flat sheet made from the columns of a table, and "the leftover is perpendicular" gives us least squares.

### Two promises kept

**A cosine never leaves the range $-1$ to 1.** The shadow is a short side, so it is never longer than $a$ itself. Its length is $|a \cdot b| / \|b\|$. Therefore

$$
|a \cdot b| \le \|a\|\,\|b\|
$$

This is the **Cauchy-Schwarz inequality**. We used only the entries, no drawing, so it holds in any dimension.

> Optional: the next paragraph finishes the optional part of lesson 2.1.

**The triangle inequality for L2**, left open in lesson 2.1. Open the brackets, then use Cauchy-Schwarz on the middle term:

$$
\|x + y\|^2 = \|x\|^2 + 2\,x \cdot y + \|y\|^2 \le \|x\|^2 + 2\,\|x\|\,\|y\| + \|y\|^2 = (\|x\| + \|y\|)^2
$$

Both sides are squares of numbers that are not negative, so $\|x + y\| \le \|x\| + \|y\|$. Set $x = a - b$ and $y = b - c$, and you have the rule about detours.

## 6. What this says about a model

A linear model gives a flat $x$ the score $w \cdot x$. By the boxed formula, that is the length of $w$ times the signed length of the shadow of $x$ on $w$. So the weight vector is a direction, and the model asks one question: how far does this example reach in my direction?

Move $x$ at a right angle to $w$, and the score does not change at all. Whatever varies only in those directions is invisible to the model. One unit in a neural network begins with the same sum (course 5), and attention compares words with dot products too (course 6).

## 7. Build it

The two small functions follow the maths line by line:

```python
def cosine(a, b):
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    if lengths == 0:
        raise ValueError("a zero vector has no direction, so no angle")
    return float(a @ b / lengths)

def project(a, b):
    if not np.any(b):
        raise ValueError("a zero vector does not define a line")
    return (a @ b) / (b @ b) * b
```

For two one-dimensional arrays, `@` is the dot product. Now search a whole table at once:

```python
def cosine_search(query, docs, k=10):
    query_length = np.linalg.norm(query)
    if query_length == 0:
        raise ValueError("the query is a zero vector")
    lengths = np.linalg.norm(docs, axis=1)
    usable = np.flatnonzero(lengths > 0)
    scores = docs[usable] @ query / (lengths[usable] * query_length)
    order = np.argsort(-scores, kind="stable")[:k]
    return usable[order], scores[order]
```

`docs` has shape (n, d), one document per row, and `query` has shape (d,). So `docs @ query` has shape (n,): one dot product per row. Lesson 2.4 looks at such products in detail.

**Why the guard matters.** An empty document, or one with none of our words, is a row of zeros. Dividing by its length gives $0/0$. NumPy warns and stores `nan`, "not a number", and carries on. A `nan` is neither bigger nor smaller than anything, so its place in a ranking has nothing to do with relevance. With `argmax`, a single `nan` even takes first place.

A common quick fix is to add a tiny number to the length. Then the row scores exactly 0. With word counts that puts it last, which looks fine. But if vectors have negative entries, real documents can score below 0, and the empty one is ranked above them. We leave empty rows out instead, and `usable[order]` turns positions in the shorter table back into the original row numbers.

### The tools people use

- scikit-learn's [`cosine_similarity`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html) compares every row of one table with every row of another. [`normalize`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.normalize.html) scales each row to length 1. Do not confuse it with `StandardScaler` from lesson 2.1, which works on columns.
- SciPy's [`cosine`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html) returns a *distance*, 1 minus the cosine. There, 0 means the same direction. Sort it the wrong way and you get the worst matches first.

(All three pages checked 23 December 2026.)

## 8. The lab: three rules, two collections

> Run it yourself: `python code/dot_products_lab.py`

The script first checks the hand examples and stops with an error if one disagrees.

**The question:** when does cosine find the right topic more often than distance or the dot product?

**The data** is generated. There are 5 topics. Each topic has its own chance for each of 40 words. To make a document, we pick a topic and a length, then draw that many words. The topic is the correct answer, and no search rule ever sees it. The 300 queries have 10 words each. We build two collections of 400 documents:

1. every document has 100 words
2. lengths run from 10 to about 2,000 words

**The score** is the share of queries whose first result has the right topic. All three rules answer the same queries, so we also look at the difference between cosine and each other rule, query by query, with a 95% bootstrap range (lesson 2.14).

**How to read it.**

- Start with the second collection. If the range for cosine minus distance lies fully above zero, cosine was better at finding the topic, and the reason is the one from section 1.
- Compare that with the first collection. Do not expect the gain to vanish there, because equal word counts do not mean equal vector lengths. A text that repeats a few words has a longer vector than one that spreads the same 100 words widely. $[10, 0]$ has length 10, while $[5, 5]$ has length 7.071.
- The gain over distance can even be *larger* in the first collection. Every document there has ten times as many words as the query, so all of them are far away, and distance prefers the shortest vectors, whatever their topic. The second collection also has documents of about 10 words. Distance can choose among those, and there it compares like with like.
- If a range includes zero, the lab does not show a difference. Pick the simpler rule.
- If all rules are near one in five, they are only guessing between 5 topics. Then the queries say too little, and no way of comparing can repair that.

Real texts are harder, because topics overlap and common words fill every vector. [Lesson 7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md) deals with that on real papers.

## 9. Where it breaks

**When length is the message.** Describe customers by money spent on `[food, tools]`. For a customer at $[1000, 500]$, compare two others:

- $[10, 5]$ has cosine 1.
- $[900, 520]$ has cosine $1{,}160{,}000 / (1118.03 \times 1039.42) = 0.998$.

Cosine says the customer who spent 15 is a better match than the one who spent 1,420. That is fine if you ask about taste, and absurd if you ask about budget. Before you use cosine, say aloud what you are throwing away.

**Zero does not mean "unrelated".** In word counts, a text that says only "car" and a text that says only "automobile" are perpendicular. Their cosine is 0, and their meaning is the same. The angle describes the *vectors*. Whether it says anything about meaning depends on how the vectors were made. That is why learned embeddings exist.

**When everything looks similar.** Two people rate two films: $[4, 5]$ and $[5, 4]$. The cosine is $40/41 = 0.976$, close to perfect. But they disagree about which film is better. Ratings are all positive, so all the arrows point into the same corner. Subtract each person's mean, 4.5, to get $[-0.5, 0.5]$ and $[0.5, -0.5]$. Now the cosine is $-1$. Moving the points does not change distances, but it does change angles, because angles are measured from zero. Ask whether zero means something in your data.

**No universal "good" score.** In high dimensions, random arrows are nearly perpendicular. Here is why. Take a fixed unit vector and a random direction in $n$ dimensions. Turn the space so that the fixed one is the first axis. The cosine is then the first entry of the random unit vector. Its $n$ squared entries add up to 1, and no entry is special, so each square is $1/n$ on average. The typical size of the cosine is therefore about $1/\sqrt{n}$: 0.71 for $n = 2$, but 0.125 for $n = 64$. A cosine of 0.3 can be ordinary in one setting and striking in another. Choose thresholds from labelled examples, not from a feeling.

**Rounding.** A computed cosine can come out a hair above 1, and `np.arccos` then returns `nan`. If you need the angle itself, use `np.clip(c, -1, 1)` first.

## Exercises

**1. By hand.** For $a = [1, 2]$ and $b = [3, 1]$, find the dot product, both lengths, the cosine and the angle. (Answer: 5, $\sqrt{5}$, $\sqrt{10}$, $5/\sqrt{50} = 0.707$, 45 degrees.)

**2. From cosine to distance.** Two unit vectors have cosine 0.98. How far apart are they? (Answer: $\sqrt{2 - 1.96} = \sqrt{0.04} = 0.2$.)

**3. In code.** Remove the guard from `cosine_search` and add a row of zeros to `docs`. Look at where the row lands. Then write a test that would have caught it.

**4. Choose.** Distance, dot product or cosine? (a) Find flats like this one, with scaled columns. (b) Find articles on the topic of this one. (c) Rank customers by expected profit, where $w$ holds the profit per unit of each product and $x$ the units bought. (Answers: (a) distance, since size matters. (b) cosine, since length should not. (c) dot product, since it is the profit.)

**5. No formula allowed.** Close the lesson. Project $a = [1, 2, 2]$ onto $b = [2, 0, 1]$, starting only from "the leftover is perpendicular". (Answer: $([1, 2, 2] - t\,[2, 0, 1]) \cdot [2, 0, 1] = 4 - 5t = 0$, so $t = 0.8$. The projection is $[1.6, 0, 0.8]$ and the leftover is $[-0.6, 2, 1.2]$. Check: $-1.2 + 0 + 1.2 = 0$.)

## Check yourself

<details>
<summary>Where does the cosine in the dot product come from?</summary>

From writing the squared distance between the two tips in two ways: once with the angle, and once by opening the brackets of (a - b) · (a - b). The parts that differ must be equal.
</details>

<details>
<summary>Why must the leftover of a projection be perpendicular to the line?</summary>

If it were not, part of it would still point along the line, and a further step along the line would bring you closer.
</details>

<details>
<summary>All your vectors have length 1. Does it matter whether you rank by distance, dot product or cosine?</summary>

No. The dot product is the cosine, and the squared distance is 2 minus twice the cosine. All three give the same order.
</details>

<details>
<summary>You double one document vector. What happens to its dot product, cosine and distance to the query?</summary>

The dot product doubles. The cosine stays the same. The distance changes, up or down, depending on where the query is.
</details>

## Summary

- The dot product multiplies matching entries and adds. It equals length times length times the cosine of the angle.
- Cosine similarity divides the lengths away. It fixes the long text problem, and it is wrong when length matters.
- On unit vectors, distance and cosine give the same ranking.
- A projection is the nearest point on a line. Find it by asking for a perpendicular leftover.
- A cosine depends on how the vectors were made and where zero is. Zero is a right angle, not a verdict on meaning.

**Next: [2.3 A Matrix Is a Map](03-matrices-as-maps.md).** One dot product turns a vector into one number. A matrix does many at once, and turns a vector into a new vector. We will see what that does to space.

## Further reading

- Margalit and Rabinoff, [*Interactive Linear Algebra*](https://textbooks.math.gatech.edu/ila/dot-product.html), the chapters on [dot products](https://textbooks.math.gatech.edu/ila/dot-product.html) and [projection](https://textbooks.math.gatech.edu/ila/projections.html). Free, with drawings you can move.
- 3Blue1Brown, [*Dot products and duality*](https://www.3blue1brown.com/lessons/dot-products). Explains the link between the sum and the shadow in pictures.
