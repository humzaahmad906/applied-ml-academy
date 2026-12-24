# 4.38 Deep Learning for Forecasts

A chain has 2,000 shops and plans offers weeks ahead. One person proposes a transformer. Another says that seasonal naive is hard to beat.

This lesson gives you a way to settle it. You will build three small networks for forecasting, understand four well-known designs, and test your networks against boosting on the same days.

By the end you will be able to:

- cut many series into training windows without a leak, and say how much evidence they hold
- explain N-BEATS, N-HiTS, PatchTST and the Temporal Fusion Transformer by the problem each one solves
- feed a network the things you know about the future, and only those
- say how a pretrained forecaster cuts a series into tokens
- test a pretrained forecaster on data that it cannot have seen
- say when boosting or a naive forecast is the better choice

**You need:** lessons [4.21](../intermediate/21-testing-a-forecast.md), [4.24](../intermediate/24-boosting-for-forecasts.md) and [4.25](../intermediate/25-forecast-ranges.md). **This lesson needs another course.** It uses neural networks in PyTorch, which are taught in lessons [5.2](../../05-deep-learning-vision-rl/beginner/02-one-neuron.md) to [5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md). If they are new to you, go on to [4.40](40-reviewing-the-work-of-others.md) and come back later. Nothing after this lesson needs it. **Time:** about 3 hours with the lab.

The code is in [`code/neural_forecast_lab.py`](../code/neural_forecast_lab.py).

## 1. What could a network add?

In lesson 4.24 we built columns by hand: lag 0, the same weekday, the mean of the last 7 days. Boosting can only use what we thought of. If sales dip on the day after an offer, and we forgot a column for that, the model cannot see it.

A network can take the raw past, for example the last 56 days, and learn its own columns. The price is data: "look at the same weekday" is one line for us, and a network has to find it.

One shop with two years of daily sales is only 730 numbers. But 2,000 shops with the same weekly rhythm and the same reaction to offers are another matter. So, as in section 5 of lesson 4.24, we train **one shared model on all series**.

## 2. Windows

A training example is a **window**: 56 known days as input and the 28 days after them as the target.

**By hand.** Take one series with 700 days. The input has length $L = 56$ and the horizon is $H = 28$. The first window ends on day 84 and the last one on day 700, so there are

$$
T - L - H + 1 = 700 - 56 - 28 + 1 = 617 \text{ windows.}
$$

That sounds like a lot. But neighbouring windows share almost every number. The targets of windows that do not overlap number only $(700 - 56)/28 = 23$. More series help. More overlapping windows hardly do.

### Scale

Shops differ in size, and a network trained on raw sales would work for the largest ones. The fix is the ratio from lesson 4.24: divide the window by a mean that ends at the origin.

```python
base = past[:, -28:].mean(axis=1, keepdims=True)
return past / base, offers, target / base, base
```

After the forecast we multiply by `base` again. This also helps with growth, because each window has its own level. PatchTST does nearly the same: it subtracts the mean of the input window, divides by its standard deviation, and puts both back at the end.

Two rules from lesson 4.21 stay. A window whose input *or target* touches the test days stays out of training. And if you choose settings, do it on the last days before the test, not on random windows. A random window shares most of its days with its neighbours in the training set.

### All days at once

The last layer has 28 outputs, one per day ahead. So the network is the direct method of lesson 4.24: no forecast is fed back. But it is *one* model, whose 28 outputs share everything below the last layer.

The other way is **DeepAR** ([Salinas and others](https://arxiv.org/abs/1704.04110)), a recurrent network ([lesson 6.35](../../06-llms-from-scratch/advanced/35-recurrent-networks.md)). It forecasts a distribution for tomorrow, draws a value from it, feeds that back and goes on. Drawing many paths avoids the trap of lesson 4.24, where an average day was fed back as if it were a real one. Whole paths also answer questions such as "will stock run out at any time this month?"

## 3. Start with a straight line

Before any deep model, build this one: a single layer from 56 inputs to 28 outputs. It has $56 \times 28 = 1{,}568$ weights and 28 constants. Each day ahead is a weighted sum of the past. It can express seasonal naive exactly: put weight 1 on the right day and 0 elsewhere.

In 2022, [Zeng and others](https://arxiv.org/abs/2205.13504) compared one-layer linear models with the transformers that were then popular for long forecasts. On nine datasets, the linear models won.

What can the line not do? It gives each input the same weight in every situation. "After an offer, trust last Tuesday less" needs an interaction, and that needs more layers.

## 4. Explain a part, pass on the rest

**N-BEATS** ([Oreshkin and others](https://arxiv.org/abs/1905.10437)) uses only ordinary fully connected layers. Its idea lies in how the blocks are joined.

Every block has two outputs. The **backcast** is the part of the *past* that the block can explain. The **forecast** is what this part means for the future. The next block gets the past minus the backcast. All the forecasts are added up:

$$
x_{k+1} = x_k - \hat{x}_k, \qquad \hat{y} = \sum_k \hat{y}_k
$$

**By hand.** The past is 12, 9, 14, 11, and we want two days.

- Block 1 finds a straight line. It explains 10, 11, 12, 13 and forecasts 14, 15.
- The rest is $12 - 10,\ 9 - 11,\ 14 - 12,\ 11 - 13$, so 2, -2, 2, -2.
- Block 2 finds the pattern. It explains all of the rest and forecasts 2, -2.
- The sum is $14 + 2 = 16$ and $15 - 2 = 13$.

![Two blocks: the first explains the line, the second gets what is left](../images/explain-and-pass-on.svg)

It looks like boosting, but note two differences. Boosting subtracts from the *target* ([lesson 4.10](../beginner/10-gradient-boosting.md)), and here we subtract from the *input*. And boosting fits one tree after the other, while all blocks are trained together.

```python
rest, forecast = past, 0
for block in self.blocks:
    out = block(torch.cat([rest, plan], dim=1))
    rest = rest - out[:, :INPUT]
    forecast = forecast + out[:, INPUT:]
```

In the general version nobody assigns such clean jobs to the blocks, and the parts mean nothing in particular. The paper also has a version that you can read. There, one group of blocks may only draw smooth curves (polynomials of low degree) and another only waves (sines and cosines). That gives a trend and a season as separate outputs.

The paper's scores come from **180 models**, combined by their median. Networks that start from different random weights end in different places. Suppose three runs forecast 90, 104 and 97. The median is 97. Our lab does this with three seeds. If you compare the median of many runs with a single run of another method, you compare the averaging, not the design.

**N-HiTS** ([Challu and others](https://arxiv.org/abs/2201.12886)) keeps this structure and changes it for long horizons. Some blocks see a coarse version of the past and forecast only a few points, with straight lines between them. Say a block gives one number for each week of a 28-day plan. That is 4 numbers and not 28, and the forecast cannot jump from day to day. Another block adds the daily detail.

## 5. Weeks as words

A transformer compares every input with every other one (lesson [6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md)). With one token per day, 56 days give $56^2 = 3{,}136$ pairs. And one day alone says little without its neighbours.

**PatchTST** ([Nie and others](https://arxiv.org/abs/2211.14730)) cuts the series into pieces, called **patches**, and makes each piece one token. [Lesson 5.26](../../05-deep-learning-vision-rl/intermediate/26-vision-transformers.md) does the same with squares of a picture.

**By hand.** With patches of 7 days that do not overlap, 56 days give $56/7 = 8$ tokens and $8^2 = 64$ pairs. That is 49 times fewer. A token is now a whole week, with its shape. (In the paper, patches overlap.)

```python
tokens = self.embed(past.unflatten(1, (-1, 7))) + self.position
return self.head(torch.cat([self.encoder(tokens).flatten(1), plan], dim=1))
```

`embed` turns 7 numbers into a vector. `position` is needed because attention itself does not know the order of its tokens.

![A series of 56 days is cut into 8 patches of 7 days, each patch becomes one token, attention compares the 8 tokens, and a head writes 28 days at once](../images/patches-to-tokens.svg)

The cut happens before the network: attention compares 8 weeks and never sees a single day.

The second idea of the paper is called **channel independence**. If you have 20 series, do not put all 20 values of a day into one token. Pass each series through the same network alone. That is the shared model again. It cannot use the fact that shop A leads shop B by a day. In return, it has fewer ways to find links that are only chance.

The authors also compared their model with the linear one of section 3, and report that it wins in general.

## 6. What you know about the future

Often the most useful input is not a better view of the past. It is the plan. Sort every column into one of three kinds:

| Kind | Example | May the network see its future values? |
|---|---|---|
| Fixed | region, type of shop | it has none |
| Known ahead | weekday, holiday, planned offer, fixed price | yes, for every day of the horizon |
| Seen only afterwards | visitors, weather, a rival's price | no, only up to the origin |

The mistake is to put a column of the third kind into the second group, because in a table of old data both look the same. Weather is the classic case: the file holds what *happened*. Ask of each cell: did we know this at the origin? If an offer was cancelled later, your table may hold the final calendar and not the plan of that day.

For a known column, give the network **the past and the future**. The future says "there is an offer on day 9". The past says "last Tuesday was high because of an offer".

**By hand.** A shop sells 100 on a normal Tuesday and 160 with an offer. Last Tuesday had an offer, next Tuesday has none. Seasonal naive says 160 and misses by 60. A model that sees both flags can divide by 1.6 and say 100.

### The Temporal Fusion Transformer

PatchTST and plain N-BEATS have no place for such columns. The **Temporal Fusion Transformer**, or TFT ([Lim and others](https://arxiv.org/abs/1912.09363)), was designed around them. Four parts matter:

1. **Separate entrances** for the three kinds of columns.
2. **Variable selection.** For each day, a small network gives every column a score. A softmax turns the scores into weights that add up to 1.
3. **A recurrent layer, then attention.** The first handles neighbouring days, and the second looks far back.
4. **Quantiles as outputs**, for example 0.1, 0.5 and 0.9, trained with the quantile loss of lesson 4.25.

**The weights by hand.** Three columns get the scores 2, 0 and 0. Then $e^2 = 7.389$ and $e^0 = 1$, the sum is 9.389, and the weights are $7.389/9.389 = 0.787$, 0.107 and 0.107. The first column does most of the work for this day.

![The Temporal Fusion Transformer: three kinds of columns enter separately, are weighted, pass a recurrent layer and attention, and leave as three quantiles](../images/tft.svg)

The column that is seen only afterwards has no arrow into the future: that is the leak which the design prevents.

These weights are handy for finding mistakes. If "visitors" gets a huge weight, look for a leak. But they are not causes. If two columns carry the same information, the weight can land on either of them. To ask what an offer *does*, you need [lesson 4.27](../intermediate/27-predicting-is-not-changing.md) and those after it.

You do not need a TFT to use a plan. Our small networks simply get the 84 flags (56 past, 28 future) as extra inputs.

### Ranges

Any of these networks can forecast quantiles. Give the last layer $28 \times 3$ outputs and add up the quantile losses:

```python
gap = target.unsqueeze(-1) - forecast
loss = torch.maximum(levels * gap, (levels - 1) * gap).mean()
```

For a truth of 50 and the forecasts 40, 46 and 60 at the levels 0.1, 0.5 and 0.9, the three losses are $0.1 \times 10 = 1$, $0.5 \times 4 = 2$ and $0.1 \times 10 = 1$. As in lesson 4.25, the loss aims at the right coverage and does not promise it. Measure it, and repair it with past errors if needed.

## 7. The lab

The lab makes up shops. Each has its own size, its own version of a common weekday pattern and a slow drift. Planned offers last three days and lift sales by 60%. On the day after, sales dip by 30%. It cannot tell you which method is best on your data.

> Run it yourself: `python code/neural_forecast_lab.py check`, then `python code/neural_forecast_lab.py`

It runs twice, with 3 shops and with 60, and compares:

- **seasonal naive**, the baseline
- **boosting**: one shared model for all days ahead, with the last four same weekdays, last week's mean and the day ahead as columns
- **linear**, **blocks** (section 4) and **patches** (section 5)
- all models again **with the plan**

**How the test stays honest.** All methods see the same windows, and train once before the first test day. The test is six origins, 28 days apart, so the test months do not overlap. The networks use fixed settings and the median of three seeds. We did not tune any method. Boosting gets the offer flags of the day *before* each day too, since we know about the dip.

The score is MASE from lesson 4.21. The ranges come from `paired_range` with the origins as groups. Six origins are few, so take these ranges as too narrow.

**How to read it**

- **With and without the plan.** Do this first. If the gap is larger than all gaps between model types, then the input mattered more than the design.
- **Linear against blocks and patches.** If the deeper networks do not beat the line, they found no interaction worth having. With the plan there is one to find: the lift is a *percentage* of each weekday's sales.
- **3 shops against 60.** Compare each network with boosting in both runs. If the gap closes with 60 shops, the network needed the data. If not, boosting's columns already say what matters.
- **A range that includes zero** means no proven difference. Take the model that is easier to look after.

### Real data

> Run it yourself: `python code/neural_forecast_lab.py --electricity data/LD2011_2014.txt`

This uses the 20 clients of lesson 4.24, up to September 2014, without a plan. The last three months belong to Project 2 ([lesson 4.26](../intermediate/26-project-load-forecast.md)), so they stay out here too. This run has not been tried, only the generated one.

## 8. The tool people use

[neuralforecast](https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/quickstart.html) has all the models of this lesson behind one interface (version 3.4.1, Apache-2.0, checked 2026-12-23). It wants the same table as `mlforecast`: `unique_id`, `ds`, `y`.

```python
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MQLoss
from neuralforecast.models import NHITS, TFT

common = dict(h=28, input_size=56, max_steps=500, scaler_type="standard",
              futr_exog_list=["offer"], loss=MQLoss(level=[80]))
nf = NeuralForecast(models=[NHITS(**common), TFT(**common)], freq="D")
nf.fit(table)                                # past sales, with the offer column
forecast = nf.predict(futr_df=next_offers)   # unique_id, ds, offer for the next 28 days
```

This snippet has not been run. The names follow the [page on extra columns](https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/exogenous_variables.html). The three kinds of section 6 are three arguments: `stat_exog_list` for fixed, `futr_exog_list` for known ahead and `hist_exog_list` for seen only afterwards. The [model overview](https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/overview.html) shows which models accept them. NHITS and TFT take all three, and PatchTST and NBEATS take none.

For a backtest there is `nf.cross_validation(...)`. Know its default: [`refit=False`](https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/cross_validation.html) trains once and uses that model for every later window. That is fair only if you will also use a model for that long.

## 9. Pretrained forecasters

Lesson 4.24 introduced Chronos. The idea: train one large model on a great number of series from many fields, then give it a new series and get a forecast at once, without training. This is called **zero-shot** forecasting.

[Chronos-3](https://github.com/amazon-science/chronos-forecasting) came out this month, December 2026 (Apache-2.0). It takes plans too, and its smaller versions are meant for a CPU:

```python
from chronos import Chronos3Pipeline            # uv pip install "chronos-forecasting>=3.0"

pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map="cpu")
forecast = pipeline.predict_df(table, future_df=next_offers, prediction_length=28,
                               quantile_levels=[0.1, 0.5, 0.9],
                               id_column="unique_id", timestamp_column="ds", target="y")
```

This follows the project's own example and has not been run. Try such a model early on a new problem, because it needs no training. It can also forecast a shop that opened last month.

### How a pretrained forecaster is built

A language model predicts the next word. A series has no words. What is the token?

**First answer: a value is a word.** [Chronos](https://arxiv.org/abs/2403.07815) (2024) divides the series by its mean and sorts each value into one of a fixed list of bins. The number of the bin is the token. A language model then writes bin after bin. *By hand:* the mean is 50 and the value 60, so the scaled value is $60/50 = 1.2$. With example bins that are 0.2 wide and start at 0, that is bin 6, counted from 0. It holds 1.2 to 1.4. The cost: 28 days are 28 steps, and every step builds on the last one, so errors can add up.

**Second answer: a patch is a word.** [TimesFM](https://arxiv.org/abs/2310.10688) (2023) turns 32 values into one token, as in section 5, and each output token becomes 128 values. *By hand:* 512 days are $512/32 = 16$ tokens, and a horizon of 28 needs one step, not 28.

In the picture, a residual block is a small network with a shortcut around it, and here it turns 32 numbers into one vector. *Causal* means that a patch sees only itself and the patches before it. "PE" is the position, "SA" is attention ([lesson 6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md)) and "FFN" is a small fully connected network.

![TimesFM: patches of 32 values pass through a residual block, get a position, go through a stack of causal attention layers, and each output token is turned into the next 128 values](../images/timesfm-figure-1.png)
<sub>Picture: [Figure 1 of "A decoder-only foundation model for time-series forecasting"](https://arxiv.org/abs/2310.10688) by Das et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). White background added.</sub>

Read it from the bottom: patches go in, and at every place the model writes the next 128 values.

**All at once.** [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting) (2024) reads patches too, and writes many days directly. In [Chronos-2](https://arxiv.org/abs/2510.15821) (2025) and Chronos-3, the future patches stand behind the past as empty places, and one pass fills them all.

**Other series and plans.** Each layer of Chronos-2 looks along the time, and then across the series of one group at the same moment. A plan is one more row in the group, and its future is known. [TimesFM-3](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) (August 2026) also has this second attention and fills the future in one pass. This is the opposite of the channel independence of section 5. It can use the fact that shop A leads shop B, but more series cost more attention. The [weights of TimesFM-3](https://huggingface.co/google/timesfm-3.0-pytorch) are for non-commercial use only (checked 2026-12-25).

![Four pretrained forecasters in the same drawing: Chronos writes one value at a time, TimesFM one patch at a time, and Chronos-2, Chronos-3 and TimesFM-3 look across series and fill the whole future at once](../images/four-forecasters.svg)

Go down the columns: tokens became patches, attention across series was added, and the loop at the end disappeared.

Read a new model with four questions: what is a token, how does it look along time, how does it look across series, and does it write step by step or at once?

**Where did the training data end?** The [model page](https://huggingface.co/amazon/chronos-3-small) answers clearly. It stops on 15 January 2025, and it includes parts of the Electricity dataset. That is the UCI file which this course uses. So **our electricity data cannot test Chronos-3 honestly.**

[A study of leakage in these models](https://arxiv.org/html/2510.13654v3) adds a second kind. Suppose the training data contains other series from the same months as your test. If a shock such as COVID-19 moved them all, the model has met your test period without seeing your series. The authors' advice is simple: test only on days *after* the training cut-off of every model you compare.

**Low error is not the same as useful.** A [benchmark from December 2026](https://arxiv.org/abs/2612.07139) tested eight pretrained models on 54 tasks from 2026, after their release. Their quantile loss was roughly half that of seasonal naive, a clear win. Could a forecast also be *used*: does it respect known rules (no negative counts, parts that add up to the total), and does it get the decision right, such as "will we cross this limit?" By that measure, five of the models passed in 15 to 21% of cases as delivered, and seasonal naive in 21%. Rounding, clipping and making the parts add up raised the five to 33 to 41%. This is one paper with its own definition, but the advice is cheap: clean up the forecast, and score the decision.

## 10. Which one?

| Your situation | Start with |
|---|---|
| One series, or a few short ones | seasonal naive, then Holt-Winters |
| Many series, useful columns, a small team | one shared boosting model |
| Many series and interactions that you cannot write down as columns | N-HiTS, or TFT if plans matter |
| New series with almost no past | a pretrained model, or the shared boosting model |

**A worked decision.** Take the chain with 2,000 shops. Suppose the backtest gives a MASE of 0.80 for boosting and 0.78 for TFT, with a range of -0.03 to -0.01 for the difference. (All numbers here are examples.) TFT wins, and the range says it is not luck. Is it worth it?

Say that each 0.01 of MASE costs the chain 5,000 a year in waste and empty shelves. Then TFT saves 10,000 a year, and between 5,000 and 15,000 with the range. Now add its costs: a GPU for training, more code, someone who can repair it. If that comes to 20,000 a year, keep boosting. If the chain were ten times larger, the saving would be 100,000 and the answer would change. The size of the business decides here, not the design of the network.

## 11. Where it breaks

**The seed is a hidden setting.** Train twice with different seeds. If the gap between the two runs is as large as the gap between two designs, you have not compared designs. Fix the number of seeds before you look.

**Mostly zeros.** For products that sell once a month, the base of the ratio is often 0 and the division fails. Forecast weekly totals, or use a model for counts.

**Unequal tuning.** A network has more dials to turn than boosting. Give each method the same number of tries, on days before the test.

## Exercises

**1. Windows.** A series has 400 days. The input is 28 days and the horizon 14. How many windows are there, and how many targets that do not overlap? (Answer: $400 - 28 - 14 + 1 = 359$ windows. $(400 - 28)/14 = 26.6$, so 26 separate targets.)

**2. Blocks by hand.** The past is 7, 5, 11, 9. Block 1 explains 6, 7, 8, 9 and forecasts 10, 11. Block 2 explains 1, -2, 3, 0 and forecasts -1, 2. What does block 2 receive, what is left after it, and what is the forecast? (Answer: it receives 1, -2, 3, 0. Nothing is left. The forecast is 9, 13.)

**3. Sort the columns.** You forecast ice cream sales 14 days ahead. Put these into the three kinds: temperature, school holidays, the shop's floor area, the number of visitors, tomorrow's *forecast* temperature. (Answer: temperature and visitors are seen only afterwards. School holidays are known ahead. Floor area is fixed. A weather forecast is known ahead only as far as it reaches, and you must train on the old *forecasts*, not on the temperatures that came true.)

**4. Harder.** Set `levels=(0.1, 0.5, 0.9)` in `fit_and_predict` for the blocks model with the plan, and measure the coverage of the 80% range on the test origins. Then split it by week ahead. (Hint: the shops share the same six test months, so do not trust a small gap to 0.8. If the coverage is clearly too low, widen the range with past errors, as in section 4 of lesson 4.25.)

## Check yourself

<details>
<summary>You have 100,000 windows from five series. Is that a large dataset?</summary>

No. The windows overlap almost completely, so there are only as many separate targets as the days allow. More series, or more years, would add information.
</details>

<details>
<summary>A pretrained model beats everything on a public dataset. What do you check?</summary>

When its training data ended, whether the dataset was in it, and whether other series from the same period were. Then test on your own data from after that date.
</details>

## Summary

- A network learns its own columns from raw windows. It needs many related series to do that, and overlapping windows are not extra evidence.
- Scale each window by something known at the origin, forecast all days at once, and use several seeds.
- N-BEATS explains a part and passes on the rest. N-HiTS forecasts slow parts coarsely. PatchTST uses pieces of the series as tokens. TFT is built around plans and fixed columns.
- Known future inputs can matter more than the design. Only give the model what you knew at the origin.
- Always include seasonal naive, a linear layer and boosting. For a pretrained model, test on days after its training data ended.
- Pretrained forecasters differ in four things: the token, attention along time, attention across series, and one step or many.

**Next: [4.39 Tables Without Training: TabPFN and Its Family](39-tables-without-training.md).** The forecasters of section 9 were trained once and then used on any series. The same idea now works for ordinary tables.

## Further reading

- Oreshkin, Carpov, Chapados and Bengio, [*N-BEATS*](https://arxiv.org/abs/1905.10437). Section 3 is short and clear on the two outputs of a block.
- Zeng, Chen, Zhang and Xu, [*Are Transformers Effective for Time Series Forecasting?*](https://arxiv.org/abs/2205.13504) Read it as a lesson on baselines.
