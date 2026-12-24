# 11.11 Learning from Clicks

Picture a news site that sorts its page with a model. Every night the model trains on yesterday's clicks. After three months it predicts clicks better than ever, and the team is proud.

Then somebody looks at the page. The same few articles sit at the top day after day. Good articles further down never rise. The model has become very good at predicting its own choices.

Article A is at the top because an old rule put it there. People see it, so it gets clicks. The model learns that A is good and keeps it there. Article B sits in third place. Few people get that far, so it gets few clicks, and the model learns that B is bad.

By the end you will be able to:

- correct clicks for the place on the page, and prove that the correction works
- say how unsure the corrected number is
- measure how often people look at each place
- decide what to log and how much random traffic to pay for
- notice when the click is the wrong thing to learn from

**You need:** [lesson 11.10](10-two-stage-ranking.md), and lesson 2.11 (Expectation, variance and covariance). **Time:** about 2 hours with the lab.

The code is [`code/clicks_lab.py`](../code/clicks_lab.py). It has not been run at full size, so this lesson reports no results from it.

## 1. Two articles, by hand

Both articles were on the page 100 times.

| | Place | Views | Clicks | Clicks per view |
|---|---|---|---|---|
| A | first | 100 | 30 | 0.30 |
| B | third | 100 | 10 | 0.10 |

On raw clicks, A looks three times as good. But suppose we know how often readers look at each place: always at the first, and only 1 time in 4 at the third. Then B was really seen about 25 times, and 10 of those 25 readers clicked:

$$
\text{A: } \frac{0.30}{1.0} = 0.30 \qquad \text{B: } \frac{0.10}{0.25} = 0.40
$$

B is the better article, as far as we can tell. The page has it in the wrong place, and raw clicks would never have told us.

## 2. Why dividing works

We need one assumption. A click takes two things: the reader looks at the place, and the reader likes the article. Call the chance of looking $\theta_k$ for place $k$, and the chance of liking $r$ for the article. If the two do not influence each other:

$$
P(\text{click}) = \theta_k \cdot r
$$

Let $c$ be 1 for a click and 0 for no click. We do not use $c$ itself, but $c / \theta_k$. A click in a place that is seen 1 time in 4 counts as 4 clicks. Its average is

$$
E\left[\frac{c}{\theta_k}\right] = \frac{E[c]}{\theta_k} = \frac{\theta_k\, r}{\theta_k} = r
$$

Only the article is left. This is called **inverse propensity weighting**. "Propensity" is the chance that something was observed. Here it is the chance that the place was looked at.

The same trick works inside a model. In logistic regression, the gradient is made of terms $(p - c)\,x$, where $p$ is the prediction. Put $c/\theta_k$ in place of $c$. On average the term becomes $(p - r)\,x$, which is exactly what we would get if we knew the true chance of liking. This is why `fit_logistic` in the last lesson accepts targets above 1. For a full model built on this idea, see [Joachims, Swaminathan and Schnabel (2016)](https://arxiv.org/abs/1608.04468).

One condition is easy to forget: $\theta_k$ must not be zero. If nobody ever looked, or if the article was never shown, there is nothing to divide. No correction can bring back an article that never had a chance.

## 3. The price: a jumpy number

The corrected number is right on average. That does not make it right this time.

With $n$ views, the click rate has a standard deviation of $\sqrt{p(1-p)/n}$, where $p$ is the chance of a click. Dividing by $\theta$ divides the average, and also stretches the noise by $1/\theta$.

| | Click chance | Noise of the raw rate | Noise after correction |
|---|---|---|---|
| A, first place | 0.30 | $\sqrt{0.3 \times 0.7 / 100} = 0.046$ | 0.046 |
| B, third place | 0.10 | $\sqrt{0.1 \times 0.9 / 100} = 0.030$ | $0.030 / 0.25 = 0.120$ |

The gap between B and A is 0.10. The noise of the gap is $\sqrt{0.046^2 + 0.120^2}$, about 0.13. **The gap is smaller than its own noise.** B is a weak best guess.

How many views would settle it? For $n$ views of each, the variance of the gap is

$$
\frac{0.3 \times 0.7}{n} + \frac{0.1 \times 0.9}{0.25^2\, n} = \frac{0.21 + 1.44}{n} = \frac{1.65}{n}
$$

We want the gap to be two standard deviations: $0.10 = 2\sqrt{1.65/n}$. That gives $n = 660$ views each. Almost all of the doubt comes from B.

It gets worse further down. Take an equally good article in a place that is seen 1 time in 20. Its click chance is $0.05 \times 0.40 = 0.02$. With 100 views the raw noise is 0.014, and after dividing by 0.05 it is 0.28. An estimate of 0.40, give or take 0.28, is hardly an estimate. We expect 2 clicks there. With 5 lucky ones, the corrected rate would be 1.0.

### A floor

A common remedy is to never divide by less than some floor, for example 0.2:

- the noise falls from 0.28 to $0.014 / 0.2 = 0.07$
- the average becomes $0.02 / 0.2 = 0.10$, where the truth is 0.40

So the number is calm, and always too low for articles at the bottom. With few views that can be a good deal. With many views it is not, because noise shrinks with more data and the steady error stays. Choose the floor on data that you did not train on.

## 4. Where do the looking chances come from?

So far somebody handed us 1.0 and 0.25. They must be measured, and the ordinary log cannot do it. The first place has many clicks. Is that because people look there, or because the best articles are there? The log mixes both.

The way out is to break the link between place and quality. For a small share of page views, put the articles in random order. Now every place gets a fair mix of articles, with the same average quality $\bar r$:

$$
\text{click rate at place } k = \theta_k \cdot \bar r
$$

Divide by the rate of the first place, and $\bar r$ disappears. Suppose that in 1,000 shuffled views the first place got 200 clicks and the third place got 50. Then $\theta_3 / \theta_1 = 50/200 = 0.25$.

We get only the ratio, not $\theta_1$ itself. That is enough. If every $\theta$ is too large by the same factor, every corrected rate is too small by the same factor, and the order stays. In the lab, `estimate_look` does this.

Shuffling the whole page is a rough tool, because it can put the worst article on top. The paper above uses a milder one: it swaps the result in one fixed place with the result in another place, for some of the traffic. The same result is then seen in both places, so the ratio of its click rates gives the ratio of the looking chances.

Measure separately where pages differ. A phone shows two articles at once and a large screen shows eight, so the chances cannot be the same. Measure again when the design changes.

## 5. What random traffic costs

"We cannot show users random pages" is a fair objection. Answer it with a sum.

Take a page with three places, looked at with chances 1.0, 0.5 and 0.25, and three articles with quality 0.4, 0.3 and 0.2.

- Best order: $0.4 \times 1.0 + 0.3 \times 0.5 + 0.2 \times 0.25 = 0.60$ clicks per page.
- Random order: the average quality is 0.3, so $0.3 \times (1.0 + 0.5 + 0.25) = 0.525$.

A shuffled page loses 12.5% of its clicks. If 5% of pages are shuffled, the whole site loses $0.05 \times 12.5\% = 0.6\%$.

That is the price of knowing what the articles are worth. It stays low because we shuffle a small share of pages, and only articles that the first stage already found good. Agree on the share with the owner of the product and write it down. Otherwise somebody will one day "win" 0.6% by switching it off, and nobody will see the harm for months.

Some pages must not be random at all. Do not shuffle safety notices, or results where a wrong first answer does harm.

## 6. New articles

A new article has no views. A ranker that sorts by past clicks puts it last, or nowhere, so it stays without views.

Give new articles a small budget of views, and plan it. Say that 1,000 articles arrive each day, and that we want each one to be looked at 100 times. If its chance of liking is around 0.1, the noise is then $\sqrt{0.1 \times 0.9 / 100} = 0.03$. That separates a very good article from a poor one, and not more.

In a place that is looked at half the time, 100 looks need 200 views. For 1,000 articles that is 200,000 views a day. If the site shows 12 million pages a day, one place on $200{,}000 / 12{,}000{,}000 = 1.7\%$ of the pages is enough.

## 7. What to log

You can only correct what you wrote down. If you log clicks alone, nobody knows what was shown and ignored.

| For each page view | Why |
|---|---|
| the full list, in the order shown | an ignored article is information too |
| the place of each article | needed to correct |
| device and page design | the looking chances depend on them |
| whether the view was random, and the chance that the article got this place | needed to correct, and to test new ideas on old logs |
| score, model version, source | to find out later why it was shown |
| clicks, and what happened after them | the goal, not only the click |

The chance must be written down **when the page is made**. Later the model has changed, and nobody can work it out again.

Do not mix up two chances. The chance of *looking* belongs to the reader and the place. The chance of *showing* belongs to our own system: with 5% random pages, an article may have had a chance of 0.02 to be on top. We know the second one exactly, if we log it.

It lets us ask old logs new questions. Suppose we wonder how article X would do at the top for everybody. In 10,000 page views it was put at the top by chance, with a logged probability of 0.02 each time. That gave about 200 views and 16 clicks. Each click counts $1/0.02 = 50$ times:

$$
\frac{16 \times 50}{10{,}000} = 0.08 \text{ clicks per page}
$$

This rests on only 16 clicks, so use it to choose which idea deserves a live test, not to replace the test.

## 8. The lab

The lab makes up 200 topics with 10 articles each, and gives every article a true quality. An old ranker has put them in order with some mistakes. Readers look at place $k$ with chance $1/k$, and click if they look and like. We then learn a new order from the log in different ways and ask how good the new page is.

> Run it yourself: `python code/clicks_lab.py`

The score is the expected number of clicks per page, worked out from the true qualities, as a share of the best possible page. So 1.0 means a perfect order. Each setting runs on 20 made-up sites, and you see the mean with the lowest and the highest. The number of views and the share of random pages vary.

How to read the lines:

- **Old order, nothing learned.** A method below this baseline does harm.
- **Raw clicks.** It can beat the old order, because a very bad article at the top does get few clicks. See whether it keeps improving with more views. If it stops short of 1.0, the error is in the method.
- **Corrected with the true chances.** With many views it should come close to 1.0, by the proof in section 2. With few views it may lose to raw clicks. That is the noise from section 3.
- **With a floor.** Compare it with the line above at few and at many views. The winner may change.
- **Corrected with chances that are too steep or too flat.** This shows what a wrong guess costs, and in which direction.
- **Corrected with estimated chances.** This is what you could really build. Its gap to the true chances is the price of having to measure them.
- **Random pages only.** Honest without any correction, but it throws away most of the log.
- **What a random page is worth.** One minus this number is the cost of each random view.

If the ranges of two lines overlap, compare them site by site. Each seed gives the same site to all methods.

**What the lab leaves out.** Its readers behave exactly as section 2 assumes. So the lab can show that a method fails. It cannot show that it works on your site.

## 9. Where it breaks

### The chances are wrong

This is the worst case. Say that A has quality 0.30 and sits first. B has quality 0.20 and sits third, where people look with chance 0.25. B gets 0.05 clicks per view. Raw clicks say 0.30 against 0.05, and the order is right.

Now someone copies a table of looking chances from a blog post, and it says 0.10 for the third place. The corrected rate of B becomes $0.05 / 0.10 = 0.50$. B jumps over A. **A wrong correction can be worse than none.**

The direction matters. Suppose the table had said 0.5. B would get 0.10, still below the truth, but on the way to it. Joachims and his colleagues saw the same in their simulations: chances that are too high for the low places were tolerable, and chances that are too low did harm. When in doubt, correct too little.

### The assumption is wrong

- **People trust the top.** They click the first result partly because it is first. Then a click at the top means less than our formula thinks.
- **People stop when they are satisfied.** If the first article answers the question, nobody looks at the second. The chance of looking now depends on the articles above, and not only on the place.

A test: estimate the quality of the same articles from views in two different places. If the corrected rates disagree by more than the noise allows, the model of the reader is too simple.

### The other fix, and its trap

Many teams give the place to the model as an input during training. When serving, they set it to the same fixed value for every article, for example first place. The model can then explain part of the clicks by the place.

The trap is in the serving code. If someone passes each article's current place, the model rewards what is already on top. If the field stays empty and becomes 0, the model sees a place that it never saw in training. Neither one gives an error, so write a test that all candidates get the same value. And if good articles were always at the top, the model cannot tell place from quality. Some random traffic is still needed.

### The test has the same illness

The team at the start of this lesson measured how well the model predicts clicks. The clicks came from a page that the model itself had sorted. A model that copies the old order will look excellent there. Test on random views, correct the test clicks as well, or run a live A/B test (lesson 4.28, Designing an A/B test).

### Two orders on one page

An A/B test shows order A to some readers and order B to others. Readers differ a lot: some click on everything, some on nothing. That noise hides a small gain. **Interleaving** lets the same reader judge both orders on one page.

The usual way works like choosing teams in the school yard. In each round, a coin decides who picks first. Each side then takes its best article that is still free.

By hand: A wants a, b, c, d. B wants b, d, a, e. In round 1, A goes first and takes a, then B takes b. In round 2, B goes first and takes d, then A takes c. The reader sees a, b, d, c. Team A owns a and c, and team B owns b and d. The reader clicks b and d, so B wins this page 2 to 0.

Now count pages. Say 1,000 pages had a winner, and B won 540. If both orders were equally good, we would expect 500, give or take $\sqrt{1{,}000 \times 0.25} = 16$. The gap of 40 is 2.5 times that, so it is probably not luck. The coin matters: it gives both teams the same chance of the better places, so the place cancels out.

In a [comparison on real search engines](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf), interleaving needed over ten times fewer searches than the best simple click measure, for all pairs of rankings but one.

What it cannot do:

- It says which order wins, not how much the site gains. It cannot see whether readers come back next week.
- It only compares orders of the same kind of item. A new page design needs an A/B test.
- Both rankers run for each request, so it costs time and machines.
- It counts clicks. An order that wins by loud headlines wins here too, which is the next section.

So use it to choose the best of many ideas quickly, then run one A/B test for the winner. Log the team of each article when the page is made.

## 10. When the click is not the goal

All of this makes the click honest. It does not make it the right thing to want.

| Article | Views in first place | Clicks | Read to the end |
|---|---|---|---|
| C, "You won't believe this trick" | 100 | 30 | 3 |
| D, a clear guide | 100 | 15 | 12 |

By clicks, C is twice as good. By what readers finished, D is four times as good. Both sat in the same place, so no correction helps. The YouTube paper from the last lesson makes the same point: ranking by click rate tends to promote videos that people do not finish, so its authors rank by expected watch time.

Watch time has its own trap: long is not the same as good.

### A case where it mattered

In 2019, [Obermeyer and colleagues](https://doi.org/10.1126/science.aax2342) studied an algorithm used in US health care to find patients who needed extra help. (The link leads to the journal, which may ask for a login.) It was meant to rank people by how ill they were. It was trained to predict how much their care would **cost**.

But less money was spent on Black patients than on White patients who were equally ill: \$1,801 a year less with the same number of chronic illnesses. So the model scored them as healthier. At the score where patients were picked for the program automatically, Black patients had 4.8 chronic conditions on average, and White patients 3.8.

The authors estimate that removing this gap would raise the share of Black patients picked at that point from 17.7% to 46.5%. The algorithm did not use race as an input. And it was not bad at its task: it predicted cost quite well. The task was wrong. When the authors and the maker tried a label that combined health with cost, the excess of illness among Black patients at the same score fell by 84%.

Clicks are like cost. They depend on what people want, and also on what they were given a chance to reach.

### Questions to ask about a label

1. What do we really want? Write it as a sentence without the name of a data column.
2. Who can want or need it and still not produce the label?
3. For which groups is the gap between label and goal different? Check with a small sample where the goal is measured directly.
4. What would a system do that has a perfect score on this label and is useless?

## Exercises

**1. Correct it.** An article in second place had 400 views and 36 clicks. The second place is looked at with chance 0.6. Work out the corrected rate and its noise.

<details>
<summary>Answer</summary>

36 / 400 = 0.09, and 0.09 / 0.6 = 0.15. The raw noise is √(0.09 × 0.91 / 400) = 0.0143. Divided by 0.6 it is 0.024. So 0.15, give or take about 0.05 for two standard deviations.
</details>

**2. The price of knowing.** A page has two places with looking chances 1.0 and 0.4, and two articles with quality 0.5 and 0.1. What does a shuffled page cost, in percent? What does the site lose if 2% of pages are shuffled?

<details>
<summary>Answer</summary>

Best order: 0.5 + 0.1 × 0.4 = 0.54. Shuffled: 0.3 × 1.4 = 0.42. The loss is 0.12 / 0.54 = 22%. At 2% of pages the site loses 0.44%. Shuffling costs most where the ranker is most sure.
</details>

**3. Is it safe to divide?** A log has no random pages at all. A colleague estimates looking chances from the click rate at each place. What goes wrong?

<details>
<summary>Answer</summary>

Good articles sit at the top, so the click rate falls down the page for two reasons: less looking and lower quality. The estimate gives all of it to looking. The low places get chances that are too low, and dividing by them pushes poor articles up. That is the harmful direction.
</details>

**4. Change the reader.** In the lab, let people stop: after a click, they look at nothing below it. Leave the correction as it is. Before you run it, write down which places will be corrected wrongly.

<details>
<summary>Answer</summary>

Every place except the first is now looked at less often than the correction assumes, and most of all below good articles. Those articles are divided by a chance that is too high, so they are corrected too little. That is the milder direction. Whether the page suffers depends on how often people click. If the result stays close to the old one, the simple model was good enough here.
</details>

## Check yourself

<details>
<summary>The model predicts logged clicks better every week. Why is that not good news?</summary>

The clicks come from pages that the model sorted. It can improve by copying the old order. You need random views, a corrected test or a live test.
</details>

<details>
<summary>Which field in the log can never be repaired later?</summary>

The chance that the article got its place. It depends on a model and settings that no longer exist.
</details>

## Summary

- A click means "looked at and liked". Position decides the first part, so raw clicks reward the old order.
- Dividing by the chance of looking is right on average and noisy for low places. A floor trades noise for a steady error.
- Measure the looking chances with a small share of random pages, and work out what that share costs.
- Log the full list, the places and the chances at the time of showing.
- Chances that are too low do harm. When in doubt, correct less.
- A perfectly corrected click is still only a click. Check whether it stands for what you want.

**Next: [11.12 Design Case: Product Search](12-design-product-search.md).** Two-stage ranking with 20 million products, a strict time limit and prices that change all day.

## Further reading

- Joachims, Swaminathan and Schnabel, [*Unbiased Learning-to-Rank with Biased Feedback*](https://arxiv.org/abs/1608.04468) (2016). The proof for a full ranking model, the swap experiment, and tests with wrong chances.
- Agarwal and others, [*Estimating Position Bias without Intrusive Interventions*](https://arxiv.org/abs/1812.05161) (2018). If you have logs from several rankers, you may not need to shuffle.
- Obermeyer and others, *Dissecting racial bias in an algorithm used to manage the health of populations*, Science 366 (2019), [doi 10.1126/science.aax2342](https://doi.org/10.1126/science.aax2342).
