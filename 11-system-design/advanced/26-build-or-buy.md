# 11.26 Build or Buy

Your company needs a tool in which people label documents and check what the model did. A vendor asks \$250,000 a year. One of your engineers says: "We can build that in six months, and then it is ours." Three people for six months cost \$360,000. The vendor costs \$750,000 in three years. So building saves half.

The sum is wrong, because it stops on the day the tool is finished. That is the day on which most of its cost begins.

By the end you will be able to:

- add up three years of both choices, with the lines that people forget
- find the one guess that decides the answer, and the value at which it flips
- price the way out before you go in
- run a trial that can say no
- write the memo that a finance lead can approve or refuse

**You need:** lesson [11.21](../intermediate/21-unit-cost.md) (payback, ranges). **Time:** about 2 hours.

The sums are in [`code/build_or_buy_case.py`](../code/build_or_buy_case.py). The labelling tool, the vendor and all amounts for them are an example made up for this lesson.

## 1. Questions before the money

Four questions can end the discussion early. Ask them first, because they are cheap.

**Is this what customers choose us for?** If your product is better because of your ranking model, then a bought ranking model makes you equal to everybody else who buys it. Nobody chooses you for your labelling tool.

**Is there a hard limit?** For example, the documents may not leave your own network. Ask for the written rule. Often it is "not without a contract", which is a different thing.

**Does the thing exist?** If no vendor can do a step that you cannot live without, buying means building that step anyway, next to a system you do not control.

**Who will own it in two years?** Ask for a name. If nobody wants to be named, do not build. Buying needs an owner too, for fewer hours.

For our tool, no answer ends the discussion. So the money can decide.

There are more than two choices. You can also run **open source** software on your own machines, or **do nothing**. Doing nothing is the baseline of every business case.

## 2. Three years, by hand

Why three years? One year makes building look bad, because all the work comes first. Ten years makes it look good, but nobody knows what they will need in ten years.

We count a person at \$20,000 a month, with everything included: salary, taxes, equipment. Your finance team has the real number.

**Build**

| Line | Sum | Cost |
|---|---|---|
| Build it | 3 people × 6 months × \$20,000 | \$360,000 |
| Keep it alive | 1.5 people × 30 months × \$20,000 | \$900,000 |
| Machines | \$4,000 × 30 months | \$120,000 |
| **Total** | | **\$1,380,000** |

**Buy**

| Line | Sum | Cost |
|---|---|---|
| Fee | \$250,000 × 3 years | \$750,000 |
| Connect it to our systems | once | \$80,000 |
| An owner | 0.25 people × 36 months × \$20,000 | \$180,000 |
| **Total** | | **\$1,010,000** |

Buying is \$370,000 cheaper.

**What is "keep it alive"?** A library has a security hole. A new document type needs a new screen. A user cannot save, and it is Friday. Here it is 2.5 times the cost of building ($900 / 360$).

**What is "connect it"?** Sign-in, sending documents in, getting labels out, permissions, and a job that notices when any of this stops. This part is your own code, even when you buy.

**What about open source?** It is building with the first months removed. Say 2 people need 3 months to set it up, \$120,000. Then come 33 months of machines, \$132,000, and upkeep. With the same 1.5 people, that is \$990,000, and the total is \$1,242,000. If you use it unchanged and half a person is enough, the upkeep is \$330,000 and the total \$582,000, the cheapest of all. So the question for open source is: **can we live with it as it is?** Every change you make to it moves you back towards building.

## 3. Which guess decides?

A total from guesses is a guess. Change one at a time:

| Change | Build | Buy | Cheaper |
|---|---|---|---|
| As planned | \$1.38M | \$1.01M | Buy |
| Fee is 30% higher in years 2 and 3 | \$1.38M | \$1.16M | Buy |
| Fee doubles in years 2 and 3 | \$1.38M | \$1.51M | Build |
| Building takes 12 months, not 6 | \$1.54M | \$1.01M | Buy |
| Upkeep needs half a person, not 1.5 | \$0.78M | \$1.01M | Build |

Check two of them. A fee 30% higher adds $2 \times 75{,}000 = 150{,}000$ dollars. Half a person for 30 months costs \$300,000 in place of \$900,000, so building falls by \$600,000.

Two rows flip the answer. A better question than "what is the total?" is **"at which value does the answer change?"** Let $u$ be the people needed for upkeep. In thousands of dollars, building costs $480 + 600u$, because the first six months and the machines are fixed and each person costs $30 \times 20 = 600$. It equals buying when

$$
480 + 600u = 1010 \quad\Rightarrow\quad u = 0.88
$$

So the whole decision comes down to one sentence: *do we believe that fewer than 0.88 people can keep this tool alive?* You can check that. Look at the last three tools your company built. Count who worked on them last month.

The same for the fee. If $x$ is the rise after the first year, buying costs $1010 + 500x$, and the two are equal at $x = 370/500 = 74\%$. Below that, the vendor may raise the price and you were still right to buy.

The two guesses work together. If the fee rises by 30%, buying costs \$1,160,000, and building wins already with $680/600 = 1.13$ people or fewer. The script prints this as a map: people for upkeep down the side, the rise in the fee across the top, and the cheaper choice in each cell. If your real guess sits far from the border, stop calculating and decide. If it sits on the border, money does not decide, and you can choose by risk.

### Do not count people twice

Somebody will say: "But the three engineers could work on the product!" That is right, and it has a name, **opportunity cost**: what you give up by choosing this. Take care with the sum. Suppose the same half year would give a feature worth \$600,000. Building the tool then costs you that \$600,000. It does **not** cost \$360,000 plus \$600,000, because in both cases you pay the salaries. So replace the \$360,000 by \$600,000, or add only the difference of \$240,000.

## 4. Compare with doing nothing

So far we know which choice is cheaper. We do not know if either is worth it.

Today 30 people check documents in a spreadsheet. We believe that a proper tool saves each of them 8 hours a week. With 48 working weeks and \$40 an hour:

$$
30 \times 8 \times 48 \times 40 = 460{,}800 \text{ dollars a year, or } 38{,}400 \text{ a month}
$$

The saving starts when the tool works. Say the bought one is live after 2 months. The one we build is live after 6:

| | Months in use | Time saved | Cost | Left after three years |
|---|---|---|---|---|
| Do nothing | 0 | \$0 | \$0 | \$0 |
| Build | 30 | \$1,152,000 | \$1,380,000 | **-\$228,000** |
| Buy | 34 | \$1,305,600 | \$1,010,000 | **\$295,600** |

This changes the picture twice.

**Building is worse than the spreadsheet.** Comparing only two choices hid that.

**Four months earlier is worth money**: $4 \times 38{,}400 = 153{,}600$ dollars. So building must now be cheaper by that amount as well. In thousands, it leaves $1152 - 480 - 600u$, and this equals 295.6 at $u = 0.63$. The limit for upkeep fell from 0.88 to 0.63 people.

Look again at the row where the fee doubles. On cost, building won. But now buying leaves $1{,}305{,}600 - 1{,}510{,}000 = -204{,}400$ dollars, and building -\$228,000. If the fee doubles, the right move is not to have built. It is to leave the vendor after the first year, which is the subject of section 5.

**Be careful with saved hours.** They become money only if something changes: less overtime, fewer temporary workers, or more documents checked. Say which one it is.

And the 8 hours are a guess, like the rest. Buying breaks even at $8 \times 1{,}010{,}000 / 1{,}305{,}600 = 6.2$ hours a week. Keep this number. It becomes the pass mark of the trial.

## 5. The way out

You will leave every vendor one day, or they will leave you. The **exit cost** is what that day costs. Suppose we need 4 months of one person to move the data and rebuild the connections (\$80,000), and both tools run side by side for 2 months, so we pay $2 \times 250{,}000 / 12 = 41{,}700$ dollars twice. Together about \$122,000.

Even with the whole exit cost added, buying costs \$1.13M, below \$1.38M. So it does not change our decision. It changes something else.

**The exit cost is the vendor's power over the price.** When the contract ends after year 1, an equal tool may cost the same \$250,000. But moving there costs us \$122,000. With two years left, the vendor can ask \$61,000 more each year, 24%, and leaving would still not pay.

So lower it on the first day, while it is cheap:

- **One door.** All your code talks to the vendor through one small module of your own. Then a move changes one module and not forty scripts.
- **Your own copy.** Export all labels every night, in a plain format, to storage that you own. Do not wait for the last week.
- **Practise.** Once a year, load the export into an empty database and count the rows.

Stop there. A layer that can hide three different vendors is a small build project again.

## 6. Five points in the contract

Raise these **before** signing. Afterwards you have nothing to offer.

| Point | Ask for | Because |
|---|---|---|
| Price later | A limit on the rise at each renewal, and today's price for more users | A limit of 5% a year keeps three years of fees at \$788,000. Without one, our example of a double fee costs \$1,250,000 |
| Your data | Export of everything, at any time, in a named format, also after the end | The exit cost depends on it |
| Use of your data | A clear sentence: not for training models, not for other customers | Your documents may hold secrets of your customers |
| Changes | Notice before a feature or a model is removed, long enough for you to test and move | Their plan is not your plan |
| The end | No automatic renewal without a reminder, and a right to leave if they are sold | You want to decide, not to notice |

(Check the first row: $250 + 262.5 + 275.6 = 788.1$ thousand.)

**For a model API, read the public terms.** You will rarely negotiate there, so know what they say. Three examples, read on 23 December 2026. Anthropic's [commercial terms](https://www.anthropic.com/legal/commercial-terms) say that it may not train models on customer content from its services. They also say that new prices can take effect 30 days after they are posted, or earlier in some cases. And its [page on old models](https://platform.claude.com/docs/en/about-claude/model-deprecations) promises at least 60 days of notice before a public model is retired, after which requests to it fail. So with an API, the price can change within a month and the model within two. Your test set (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)) must be ready to run on a replacement within that time.

**In the European Union** the law helps with cloud services. From 12 January 2027, the Data Act [forbids providers to charge for switching](https://www.springlex.eu/en/packages/data-act/data-act-regulation/article-29/). [Another article](https://www.headlesslaw.com/data-act/articles/25) limits the notice period to two months and gives you at least 30 days to fetch your data. Both links are copies of the law made by others. Let a lawyer check whether your service falls under it. It does not pay for your own work of moving.

## 7. A trial that can say no

A demo shows the vendor's data on the vendor's best day. A trial uses yours. But a trial without a pass mark cannot fail. So write down **before the first day** what counts as a pass, and who decides.

| Test | Pass mark |
|---|---|
| Time saved per reviewer | At least 6.2 hours a week, against the spreadsheet |
| Nothing is lost | 300 finished tasks exported and loaded into our own database, none missing or changed |
| Permissions | A reviewer of project A cannot open anything in project B |
| Support | A real question gets a useful answer within one working day |

**Measure the time fairly.** Take six reviewers and two similar piles of documents. Half of the group does pile 1 in the spreadsheet and pile 2 in the tool, the other half the opposite. Then a pile that happens to be easy helps both sides equally. Do not count the first days, while people learn. Six people give a wide range, so report the range.

**Why 300 tasks?** Suppose 1% of all exports are damaged. The chance to see none in 300 is $0.99^{300} = 4.9\%$. So if you see none, you can be fairly sure that the true rate is below 1%. With 30 tasks, the same chance is $0.99^{30} = 74\%$.

**Is a trial worth its cost?** Say it takes one person a month, \$20,000. Without it, a wrong choice can cost the first year's fee and the connection, \$330,000. The trial pays for itself if the chance of a wrong choice is above $20 / 330 = 6\%$, and if the trial would catch it. For a tool at \$3,000 a year, the same trial would be a waste. Buy it, and stop if you do not like it.

Try two vendors if you can. Then you have a real alternative when you talk about the price. Never invent an offer.

## 8. The memo

The finance lead was not in your meetings, and has ten minutes. Here is the whole memo for our example.

> **To:** finance lead. **From:** head of data. **Date:** 4 May. **Decision needed by:** 22 May.
>
> **Request.** Approve \$1.01M over three years to buy a labelling tool from Vendor A, on condition that it passes a four-week trial. The first year costs \$390,000. The trial costs \$20,000 of our own time, and this is all we can lose before the second decision.
>
> **Why now.** Thirty people check documents in a spreadsheet. We estimate that a proper tool saves each of them 8 hours a week, worth \$460,800 a year. We would use the time to check the invoices that we now send to a temporary agency.
>
> **The choices, over three years**
>
> | | Cost | Time saved | Left | In use after |
> |---|---|---|---|---|
> | Do nothing | \$0 | \$0 | \$0 | |
> | Build | \$1.38M | \$1.15M | -\$0.23M | 6 months |
> | **Buy** | **\$1.01M** | **\$1.31M** | **\$0.30M** | 2 months |
>
> Building looks cheaper at first, because three people for six months cost \$360,000. But we expect that 1.5 people must then maintain it, for \$900,000 more. We also looked at open source software. It misses two steps that we need, and with our changes it would cost about \$1.24M.
>
> **What could make this wrong**
> - *The time saved is lower.* We break even at 6.2 hours a week. The trial measures this, and below 6.2 we do not buy.
> - *The price rises.* We ask for a limit of 5% a year, which would add at most \$38,000. Without a limit we do not sign for three years.
> - *We are wrong about maintenance.* If less than 0.63 of a person were enough, building would be better. The three tools we built before each need more than one.
>
> **If we want to leave.** About \$122,000 and four months. We keep our own copy of all labels every night.
>
> **What we do not decide here.** Whether the model that reads the documents is built or bought. That is a separate paper in the autumn.
>
> **When we look again.** At each renewal, or earlier if the fee rises by more than 5%, if the vendor is sold, or if we have more than 60 reviewers.

Look at how it is made:

- The request is in the first line, with the largest amount that can be lost before the next decision.
- Numbers are rounded, because they come from guesses.
- The other choice gets its best argument. If you hide it, the finance lead finds it and stops trusting the rest.
- Each risk has a number or an action.

## 9. A real case: leaving the cloud

The software company 37signals rented its servers from a cloud provider and then moved to its own. One of its owners published the amounts in a [post of 17 October 2024](https://world.hey.com/dhh/our-cloud-exit-savings-will-now-top-ten-million-over-five-years-c7d9b5bd) (read on 23 December 2026):

- the cloud bill fell from \$3.2 million a year to \$1.3 million
- the new machines cost about \$700,000, earned back during 2023
- the remaining \$1.3 million was all storage, under a four-year contract that ran until the summer after the post

**Check it.** $3.2 - 1.3 = 1.9$ million a year, and the post says "almost two million". At that rate \$700,000 comes back in $0.7 / 1.9 \times 12 = 4.4$ months, once everything is moved. The amounts fit together.

**What it says about people.** The post states that the team stayed the same. So the upkeep line, which decided our example, added little or nothing here.

**What it does not prove.** That it works for you. Ask what must be true to get the same result: many machines in use all the time, and people who can already run them. If your load comes in short peaks, your machines would stand idle most of the time. If you have nobody who knows servers, add the people and do the sum again.

The storage had to wait for the end of a contract. That is an exit cost with a date.

## 10. Do the sums yourself

> Run it yourself: `python code/build_or_buy_case.py`

It prints the totals, the comparison with doing nothing, the limit for upkeep, and the map of section 3. With `payback_month` from lesson 11.21 it also says after which month building stays cheaper. `None` means not within three years.

Then put in a decision from your own work.

- **The map shows one choice nearly everywhere.** Decide, and spend your time on the contract or on the plan.
- **The border runs through the middle of your guesses.** Do not search for a more exact number. Choose the option that you can undo more easily.
- **Both choices lose against doing nothing.** Say so.

## 11. Where it breaks

**The answer came first.** The team wants to build, so upkeep becomes "a few hours a week". Let somebody who does not care about the result fill in that line.

**The fee grows with success.** If you pay per document, do the sum at ten times the volume before you sign.

**Nobody looks again.** Write down what would change the decision, as the memo does. Lesson [11.25](25-decisions.md) shows how to record it.

## Exercises

**1. By hand.** Building takes 2 people 4 months, then half a person for the rest of three years. Machines cost \$2,000 a month once it runs. The vendor asks \$120,000 a year, \$30,000 to connect, and needs 0.1 of a person. Which is cheaper? (Answer: build is $160 + 320 + 64 = 544$ thousand. Buy is $360 + 30 + 72 = 462$ thousand. Buy.)

**2. The limit.** In exercise 1, how many people for upkeep make the two equal? (Answer: $160 + 64 + 640u = 462$, so $u = 0.37$.)

**3. The trial.** You test 100 exports and none is damaged. Can you say that fewer than 1% are damaged? (Answer: no. $0.99^{100} = 37\%$, so a rate of 1% would often show nothing. About $3/100 = 3\%$ is what you can say.)

**4. Harder.** Write the memo for the case in which the trial finds 5 hours saved per week, not 8. (Answer: time saved is $1{,}305{,}600 \times 5/8 = 816{,}000$ dollars, below \$1,010,000, so the request is "do not buy". A good memo then says at which fee it would work: $816 - 80 - 180 = 556$ thousand over three years, about \$185,000 a year.)

## Check yourself

<details>
<summary>Building costs 360 and the vendor 750 thousand dollars in three years. What is missing?</summary>

On the building side, upkeep and machines. On the buying side, connecting it and an owner. On both sides, when it starts to be useful, and the choice of doing nothing.
</details>

<details>
<summary>You never plan to leave the vendor. Why lower the exit cost?</summary>

Because it sets how much they can raise the price before leaving pays for you.
</details>

## Summary

- The building estimate stops when the tool is finished. Upkeep starts there, and in our example it cost 2.5 times as much.
- Find the value that flips the answer. Here it was 0.88 people for upkeep, or 0.63 once we counted the later start.
- Always compare with doing nothing. Building lost against a spreadsheet.
- The exit cost is the vendor's power over your price. Lower it on the first day.
- Set the pass marks before the trial, and take them from the break-even.
- A memo asks for one decision, shows what could make it wrong, and says when to look again.

**Next: [11.27 A Training Run That Will Be Interrupted](27-training-run.md).** A tool costs the same every month. The next bill comes from one single job, and one lost machine stops all the others.

## Further reading

- European Union, Data Act, [Article 25](https://www.headlesslaw.com/data-act/articles/25) and [Article 29](https://www.springlex.eu/en/packages/data-act/data-act-regulation/article-29/). What a fair exit contains.
