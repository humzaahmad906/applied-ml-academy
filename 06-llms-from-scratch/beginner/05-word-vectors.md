# 6.5 Word Vectors

In lesson 6.4 every token got a vector, and "cat" and "dog" could end up near each other because the same errors pull on them. That was a side effect of predicting the next token.

This lesson makes the vectors the goal. **How much of a word's meaning can you get only from the words around it?** The best-known method is word2vec, from 2013. Its famous trick, king minus man plus woman, shows how a test can fool you. And its limit is the reason why we need attention in the next lesson.

By the end you will be able to:

- explain why words with the same neighbours get similar vectors
- take one step of skip-gram with negative sampling by hand, and say what the vectors converge to
- say what GloVe and fastText do differently (optional)
- show why a correct analogy proves little
- measure a bias, and say what the number does not mean
- name the case that one vector per word can never handle

**You need:** [lesson 6.4](04-neural-next-token.md) for embeddings and cross-entropy. The sigmoid and log-loss are from [lesson 4.5](../../04-machine-learning/beginner/05-logistic-regression.md). **Time:** about 2 hours, plus the lab.

The code is [`code/word2vec_lab.py`](../code/word2vec_lab.py). The sums below and a tiny made-up language were checked on a CPU. The full lab has not been run yet, so there are no results from it here.

## 1. The company a word keeps

Suppose you meet a word you do not know:

> She poured the **tesk** into a cup. The tesk was too hot to drink. He takes his tesk with milk.

Tesk is a drink, much like tea or coffee. Nobody gave you a definition. You used the words around it.

This idea is called the **distributional hypothesis**: words that appear in similar surroundings have similar meanings. The linguist J. R. Firth said in 1957: "You shall know a word by the company it keeps."

The simplest way to use it is to count. Choose a **window**, for example two words to each side, and count how often every other word falls in it:

| | drinks | milk | parks | road |
|---|---|---|---|---|
| cat | 20 | 9 | 0 | 1 |
| dog | 17 | 6 | 1 | 3 |
| van | 0 | 0 | 14 | 22 |

*(Example values.)* The rows for cat and dog point in nearly the same direction.

Two things are wrong with raw counts. The rows are as long as the vocabulary. And common words win: "the" is near everything, so it fills every row and tells us nothing.

### Compare with chance

So ask not "how often?" but "how much more often than by chance?" Say we have 1,000 pairs in total. "cat" is the first word in 50 of them, and "drinks" is the second word in 100. By chance we would expect

$$
\frac{50 \times 100}{1000} = 5
$$

pairs of cat with drinks. We saw 20. That is 4 times more than chance, and the logarithm of this ratio is the **pointwise mutual information**, PMI:

$$
\text{PMI}(c, o) = \ln \frac{\text{seen}}{\text{expected}} = \ln \frac{20}{5} = \ln 4 = 1.386
$$

Zero means chance. Positive means that the words attract each other. A pair never seen has $\ln 0$, which is minus infinity, so in practice every negative value is set to 0. To shorten the rows, squeeze this table with SVD ([lesson 2.25](../../02-maths-for-ml/advanced/25-svd.md)). This is a good method, and it is the rival to beat.

## 2. Predict instead of count

**Skip-gram** ([Mikolov and others, 2013](https://arxiv.org/abs/1310.4546)) turns the table into a prediction game. At each word of the text, the **centre** word, predict the words in its window.

Each word gets two vectors: $v$ for when it stands in the centre, and $u$ for when it is a neighbour. The score of neighbour $o$ for centre $c$ is $u_o \cdot v_c$. Why two? A word is rarely its own neighbour: "cat cat" is unusual. With a single vector, the score of cat next to cat would be $v \cdot v$, which can never be negative. The directly tied model in the optional part of lesson 6.4 has the same trouble.

We could now use softmax, as before. But the sum at the bottom of a softmax needs the score of *every word in the vocabulary*, for every single pair. The paper's vocabulary had 692,000 words and its text a billion.

### Negative sampling

The way out is an easier question. Not "which of 692,000 words stands next to cat?", but "**here is a pair: is it real, or did I make it up?**"

For each real pair, draw $K$ words at random and pretend that they were neighbours. Then train a logistic regression to tell them apart. Real pairs should score high, invented ones low:

$$
\ell = -\ln \sigma(u_o \cdot v_c) - \sum_{k=1}^{K} \ln \sigma(-u_{k} \cdot v_c)
$$

Here $\sigma$ is the sigmoid, and $1 - \sigma(x) = \sigma(-x)$. We compute $K + 1$ scores instead of 692,000. The paper found 5 to 20 invented words useful for small texts, and as few as 2 to 5 for very large ones.

![The centre word is pulled towards a true neighbour and pushed away from two drawn words](../images/pull-and-push.svg)

### One step by hand

Use two numbers per word and $K = 1$. The real pair is (cat, drinks), the invented one is (cat, engine):

$$
v_{\text{cat}} = (1, 0), \quad u_{\text{drinks}} = (0.5, 0.5), \quad u_{\text{engine}} = (1, -1)
$$

**Scores.** $u_{\text{drinks}} \cdot v = 0.5$ and $u_{\text{engine}} \cdot v = 1$. The invented pair scores higher than the real one. That is wrong.

**Loss.** $\sigma(0.5) = 0.6225$ and $\sigma(1) = 0.7311$, so

$$
\ell = -\ln 0.6225 - \ln(1 - 0.7311) = 0.4741 + 1.3133 = 1.7873
$$

**Gradient.** For logistic loss, the gradient with respect to a score is prediction minus label. The label is 1 for the real pair and 0 for the invented one:

$$
\frac{\partial \ell}{\partial v} = (0.6225 - 1)\,u_{\text{drinks}} + (0.7311 - 0)\,u_{\text{engine}} = (0.5423, -0.9198)
$$

**Step.** With learning rate 0.5, $v$ becomes $(1, 0) - 0.5 \times (0.5423, -0.9198) = (0.7289, 0.4599)$.

**Again.** The real pair now scores 0.5944 and the invented one 0.2689. The loss is $0.4395 + 0.8366 = 1.2761$. It went down, and the order is right.

In words: the centre word moves *towards* its true neighbour and *away* from the invented one, each time by the size of the error. And now the main point: **"dog" also has "drinks" as a neighbour, so it is pulled towards the same place.** Cat and dog never have to meet in the text.

### What does it converge to?

Take cat and drinks from section 1: seen together 20 times. With $K = 2$, we invent $2 \times 50 = 100$ pairs for the 50 cat pairs. If we draw words by their share of all pairs, "drinks" comes up with chance $100/1000 = 0.1$, so about 10 of the invented pairs are (cat, drinks).

So the model sees this pair 20 times with the label "real" and 10 times with the label "invented". Logistic regression does best by answering $20/30 = 2/3$. The score with $\sigma(x) = 2/3$ is

$$
x = \ln \frac{20}{10} = \ln 2 = 0.693 = \ln 4 - \ln 2
$$

That is **PMI minus $\ln K$**. In general, if the vectors are long enough to give every pair its own best score,

$$
u_o \cdot v_c = \text{PMI}(c, o) - \ln K
$$

[Levy and Goldberg](https://papers.nips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) proved this in 2014. So skip-gram is counting by another road. It squeezes the PMI table into short vectors without ever writing the table down. In lesson 6.4, too, gradient descent walked to the counts.

## 3. Two details that matter

**How to draw the invented words.** By frequency, "the" is drawn all the time. With equal chances, rare words are drawn far too often. The paper took the frequency to the power 3/4:

| | Count | Share | Count$^{3/4}$ | New share |
|---|---|---|---|---|
| the | 900 | 0.90 | 164.3 | 0.825 |
| cat | 90 | 0.09 | 29.2 | 0.147 |
| zebra | 10 | 0.01 | 5.6 | 0.028 |

Zebra is drawn almost three times as often as its share. Nobody derived the 3/4. It worked best in the authors' tests. (The formula above then changes a little, because the drawing chance is no longer the plain share.)

**Thin out frequent words.** The pair (the, cat) teaches little. So each copy of a word is dropped with chance

$$
P(\text{drop}) = 1 - \sqrt{\frac{t}{f}}
$$

where $f$ is the word's share of the text and $t$ a small setting, around $10^{-5}$ in the paper. A word that makes up 5% of the text is dropped with chance $1 - \sqrt{0.00001/0.05} = 0.986$. The authors report faster training and better vectors for rare words. With a small text, use a larger $t$, or almost nothing is left. Our lab uses $10^{-3}$.

## 4. Two relatives (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

### GloVe: fit the counts directly

[GloVe](https://aclanthology.org/D14-1162/) (Pennington, Socher and Manning, 2014) goes back to the table. Its starting point is that *ratios* of chances carry meaning. This is from the paper's Table 1:

| | solid | gas | water | fashion |
|---|---|---|---|---|
| P(word near ice) / P(word near steam) | 8.9 | 0.085 | 1.36 | 0.96 |

Solid belongs to ice, gas to steam. Water belongs to both and fashion to neither, so both are near 1. A ratio of chances becomes a *difference* of logarithms, and a difference is what vectors are good at. So GloVe asks the dot product to match the log of the count $X$:

$$
\ell = \sum_{i,j} f(X_{ij}) \left( w_i \cdot \tilde{w}_j + b_i + \tilde{b}_j - \ln X_{ij} \right)^2,
\qquad f(X) = \min\left(1, (X/100)^{3/4}\right)
$$

The two $b$ terms absorb how common each word is. The weight $f$ keeps rare, noisy counts quiet: a pair seen once gets $0.01^{3/4} = 0.032$, a pair seen 100 times gets 1.

It is weighted least squares on log counts, with one row per pair of words. But both vectors are learned, so it is not plain linear regression. Pairs never seen have weight 0 and are skipped.

### fastText: words made of pieces

In both methods, a word that was not in the training text has no vector at all. And "jump", "jumped" and "jumping" are three strangers.

[fastText](https://arxiv.org/abs/1607.04606) (Bojanowski and others) builds the vector of a word from its **character n-grams**, all pieces of 3 to 6 letters. First add marks for the start and end. "where" becomes `<where>`, with the pieces of three

`<wh`, `whe`, `her`, `ere`, `re>`

then 4 pieces of four letters, 3 of five and 2 of six, plus the whole word: $5 + 4 + 3 + 2 + 1 = 15$. Because of the marks, the piece `her` is not the same as the word `<her>`. The vector of the word is the sum of its pieces, and the rest is skip-gram as before.

An unseen word now gets a vector from its pieces. BPE in lesson 6.3 has the same instinct: go below the word, so that nothing is ever unknown.

In the paper's analogy tests on *grammar* (such as singular to plural), Czech went from 52.8% with plain skip-gram to 77.8%, and English from 70.1% to 74.9%. For analogies about *meaning*, the pieces did not help: English went from 78.5% to 77.8%.

## 5. King minus man plus woman

Here is the famous result. Take the vector of king, subtract man, add woman, and look for the nearest word. The answer is queen. It looks as if the model could do sums with ideas.

Before you believe it, do one by hand, with invented vectors:

| Word | Vector |
|---|---|
| man | (3, 1, 0) |
| woman | (3, -1, 0) |
| king | (3, 1, 4) |
| queen | (1, -2, 3) |

king − man + woman = $(3, -1, 4)$. Its cosine with each word:

| man | woman | king | queen |
|---|---|---|---|
| 0.496 | 0.620 | **0.923** | 0.891 |

**The nearest word is king.** Man and woman are used in such similar ways that their difference is small. So we hardly moved.

Then why does everyone get queen? Because the standard code does not allow the three input words as an answer. In gensim, the popular Python library, `most_similar` drops them from the list without telling you. Remove king, and queen is first.

How much does this rule matter? [Nissim, van Noord and van der Goot](https://aclanthology.org/2020.cl-2.7/) switched it off and repeated the standard test set. The accuracy fell from 0.71 to 0.21. Mostly, the model just gave back an input word.

There is a second problem. In our table, which other word is nearest to king with *no* arithmetic at all? Queen, with a cosine of 0.681. The sum was not needed. [Linzen](https://arxiv.org/abs/1606.07736) made this point in 2016: the score mixes what we want to test, a steady direction, with the dull fact that queen lives near king.

> **Rule:** a test needs a baseline that cannot have the skill you are testing. For an analogy: ignore the first two words and return the nearest neighbour of the third.

The vectors may still be good. What counts is whether they help in a task you care about.

## 6. A bias test

Vectors learn from what people write. If "nurse" stands near "she" more often than near "he", the vector will show it.

Analogies were used to show this too: "man is to computer programmer as woman is to homemaker". You now know what is wrong with that. The answer "computer programmer" was not allowed. In the study above, when it was allowed, that was the answer.

A better test compares groups of words. It is called **WEAT** ([Caliskan, Bryson and Narayanan](https://arxiv.org/abs/1608.07187)). For each word $w$, compute its **leaning**: its mean cosine with a list of male words minus its mean cosine with a list of female words. Then compare two lists of target words.

**By hand,** with invented leanings:

| | |
|---|---|
| engineer, pilot | 0.10, 0.06 |
| nurse, teacher | -0.08, -0.04 |

The means are 0.08 and -0.06, a gap of 0.14. The standard deviation of all four leanings is 0.084. The **effect size** is $0.14 / 0.084 = 1.67$ standard deviations. That sounds large.

Is it luck? Use a permutation test ([lesson 2.15](../../02-maths-for-ml/beginner/15-permutation-tests.md)). Split the four words two and two in every possible way. There are 6 ways, and ours gives the largest gap of all. So the p-value is $1/6 = 0.17$. **With four words you can never do better than that.** With 8 and 8 words there are 12,870 ways, and the test can say something.

Three warnings about the number:

1. **You chose the words.** Another list can give another answer. Fix the lists before you look.
2. **It measures the text, not a decision.** A biased vector matters when something uses it, such as a search over job applicants. Test that system too ([lesson 4.17](../../04-machine-learning/intermediate/17-explanations-and-fairness.md)).
3. **Making the number small does not remove the bias.** Some methods subtract the he/she direction from every vector. [Gonen and Goldberg](https://arxiv.org/abs/1903.03862) showed that this mostly hides the bias. The words that leaned one way can still be found from their neighbours.

## 7. Build it

The loss is three lines:

```python
def negative_sampling_loss(v, u_true, u_false):
    true_score = (v * u_true).sum(-1)                          # [B]
    false_score = torch.einsum("bd,bkd->bk", v, u_false)       # [B, K]
    return -(F.logsigmoid(true_score) + F.logsigmoid(-false_score).sum(-1)).mean()
```

Pairs are drawn at random: a place in the text, then a step of 1 to 5 words left or right. Between two stories the stream holds a gap as long as the window, so that no pair crosses.

All $u$ vectors start at zero, so every score is 0 and every sigmoid 0.5. The first loss must be $(K+1) \ln 2$, which is 4.159 for $K = 5$. This is the $\ln V$ test of lesson 6.4 again.

For subwords (optional, section 4), only the lookup of $v$ changes. Each piece is hashed to one of 200,000 rows, and the word takes the mean of its rows (the paper uses the sum). Two pieces can share a row, which keeps the table small.

> Run it yourself: `python code/word2vec_lab.py check`

This needs no data and takes seconds. It repeats the sums of this lesson, then trains on a made-up language in which cat, dog and cow share neighbours, and so do car, bus and van. Each method must place every name next to its own kind.

### The tool at work

```python
from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=100, window=5, sg=1, negative=5, sample=1e-3, min_count=5, seed=0, workers=1)
model.wv.most_similar("cat", topn=5)
```

`sentences` is a list of lists of words. Watch `sg=1`. The default is 0, which is **CBOW**, the mirror image of skip-gram: it predicts the centre word from the average of its neighbours. On 23 December 2026, the newest gensim was 4.4.0. Facebook's own fastText repository has been read-only since March 2024, but gensim has a `FastText` class.

## 8. The lab: counts against prediction

**Data.** The first 50 MB of the TinyStories training file from lesson 6.2, as lower-case words. The vocabulary is the 5,000 most common words.

**Compared.** Three ways to make 100 numbers per word from the same stream: PMI plus SVD, skip-gram, and skip-gram with subwords (optional, section 4), the last two with 3 seeds.

**The score.** The script holds six short lists: animals, foods, colours, family, places and feelings. For each listed word, find the nearest other listed word. Is it from the same list? The score is the share of yes. To show luck, the script shuffles the labels 1,000 times. Do not change the lists after you see a result.

> Run it yourself: `python code/word2vec_lab.py train data/TinyStories-train.txt`

**How to read it.**

- **All three far above the shuffled range.** The company a word keeps does carry meaning. If a method is inside the range, look for a bug first, such as thinning that deleted nearly everything.
- **Counts about as good as skip-gram.** Section 2 leads you to expect this. If skip-gram is clearly worse, it may need more steps. A gap smaller than the spread over seeds is no gap.
- **Subwords (optional, section 4).** Words that share *spelling* may move up among the neighbours, also when their meaning differs. The unseen "zorblax" has no useful pieces and still gets a vector. A vector is not proof of knowledge.
- **Analogies.** The script prints the answer with the inputs banned, the answer with them allowed, and the plain nearest neighbour. Trust only a case where the first is right and the third is not.
- **The leaning test** compares toys and activities, such as truck and doll, with male and female words. GPT-3.5 and GPT-4 wrote these stories, so an effect tells you about the text of those models. A high p-value with so few words does not show that there is no bias.

## 9. Where it breaks

**Opposites are neighbours.** "The soup is hot" and "the soup is cold" have the same company. The method finds words that can *replace* each other, not words that mean the same.

**One vector per word.** This is the big one:

> She put the money in the **bank**.
> He sat on the **bank** and watched the river.

Both sentences look up the same row. Some pairs pulled that row towards money and others towards river, so it ends as a mix of the two. No amount of data repairs this, because the lookup never sees the sentence.

The repair is to let the vector *depend on the other words in the sentence*. [ELMo](https://arxiv.org/abs/1802.05365) (2018) read the sentence with recurrent networks in both directions and gave each word a new vector per sentence. The transformer does it with attention, which is the next lesson. The table of fixed vectors is still there, as the first layer.

### So why learn this in 2026?

- **Speed.** A fixed vector is a table lookup. [Model2Vec](https://github.com/MinishLab/model2vec), for example, turns a large embedding model into one fixed vector per token, for use on small CPUs.
- **Things that are not words.** Give the same loss baskets instead of sentences and products instead of words, and products bought together get similar vectors ([Item2Vec](https://arxiv.org/abs/1603.04259)).

For the meaning of whole sentences and documents, go to [lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md).

## Exercises

**1. PMI by hand.** In 10,000 pairs, "salt" is the centre 200 times and "pepper" is the neighbour 100 times. They occur together 40 times. What is the PMI, and what score does skip-gram aim for with $K = 5$? (Answer: expected $200 \times 100 / 10000 = 2$, so PMI $= \ln 20 = 2.996$. The score is $2.996 - \ln 5 = 1.386$.)

**2. One gradient.** In the worked example, what is the gradient with respect to $u_{\text{drinks}}$? (Answer: $(0.6225 - 1)\,v_{\text{cat}} = (-0.3775, 0)$. So $u_{\text{drinks}}$ moves towards cat.)

**3. Count pieces (optional, section 4).** How many pieces of 3 to 6 characters does `<cats>` give? (Answer: it has 6 characters, so $4 + 3 + 2 + 1 = 10$. The piece of six is the whole word, so nothing is added for it.)

**4. Break it.** Suppose you train with no invented words at all, $K = 0$. What do the vectors do? (Answer: nothing pushes any more. All scores can grow for ever, for example with every vector pointing the same way. The loss goes to zero and the vectors are useless. The invented pairs are what gives the vectors their shape.)

## Check yourself

<details>
<summary>Why can "cat" and "dog" get similar vectors if they never appear together?</summary>

They share neighbours, such as "drinks" and "fur". Each shared neighbour pulls both words towards the same place.
</details>

<details>
<summary>A colleague shows that Paris − France + Italy gives Rome. What two things do you ask for?</summary>

The answer when the three input words are allowed, and the nearest neighbour of Italy without any arithmetic. If that is Rome too, the sum proved nothing.
</details>

## Summary

- Words with the same company get similar vectors. PMI measures that company against chance.
- Skip-gram with negative sampling learns to tell real pairs from invented ones. Its best score is PMI minus $\ln K$, so it squeezes a count table without writing it down.
- GloVe fits log counts directly. fastText adds up character pieces. (Optional, section 4.)
- The analogy test bans its own input words. Without that rule, accuracy fell from 0.71 to 0.21 in one study.
- WEAT measures how groups of words lean. Hiding the number does not remove the bias.
- One vector per word cannot tell two meanings apart. The vector has to look at its sentence.

**Next: [6.6 Attention by Hand](06-attention-by-hand.md).** We let each word look at the other words around it and build a new vector from what it finds.

## Further reading

- Mikolov and others, [*Distributed Representations of Words and Phrases and their Compositionality*](https://arxiv.org/abs/1310.4546) (2013). Negative sampling, the 3/4 and the thinning.
- Levy and Goldberg, [*Neural Word Embedding as Implicit Matrix Factorization*](https://papers.nips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) (2014). The PMI proof.
- Nissim, van Noord and van der Goot, [*Fair Is Better than Sensational*](https://aclanthology.org/2020.cl-2.7/) (2020). The banned input words.
- Gonen and Goldberg, [*Lipstick on a Pig*](https://arxiv.org/abs/1903.03862) (2019).
