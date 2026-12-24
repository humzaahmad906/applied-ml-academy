# One possible answer

Read this after you have written your own. Larkholm Ferries is an invented company and all numbers are examples. This is an outline of the main decisions, not the full two pages.

## Request and answers

"Our website dies in every storm." Agreed aim: on a storm morning, everybody can see if their ferry runs. Selling tickets comes second. Out of scope: an app, and a new system for the harbour.

Assumed, to be confirmed: a wrong "runs as planned" sends people to an empty pier, so it is worse than "we do not know". The status may be 10 seconds old if the page shows its time. After 10 minutes without news from the harbour we stop saying that a ferry runs.

## Sums

Calm: 240,000 requests a day, 2.8 a second, 8.3 at the peak. Storm: 1,000 a second for 15 minutes, 900 of them for the status.

| | A. Ask the database each time | B. Keep the status ready |
|---|---|---|
| Machines, with a spare | 18 | 4 |
| Dollars a month | \$2,628 | \$584 |
| Age of the status | always the newest that we have | up to 10 seconds more |
| New trouble | 1,000 questions a second for the database | a store that can be empty, a text that can be old |
| Wins when | a storm brings at most 180 requests a second | the same page is asked for again and again |

**The best case for A.** It has one part less, and no copy that can be wrong. Four machines, one of them a spare, carry $3 \times 0.6 / 0.010 = 180$ requests a second. If the storm were that small, A would cost the same as B, and we would choose it.

**The best case for the plain file.** It needs 3 machines, \$146 a month less than B, and the status stays up even if all our program machines are down. We did not choose it because it is one more place to look after, for a company with few people. If they already have a file server, or rent one easily, it is the better design.

## The choice

B, with a copy of the last status in the memory of each machine. It carries the storm at 36% busy, and at 48% when one machine is lost.

A small program works the status out every 10 seconds and writes it to the store, with its time. Visitors never start this work, so an empty store cannot bring a crowd to the database.

Four machines run all year. Two would do on calm days and save \$292 a month, \$3,504 a year. But then somebody must start two more before every storm.

`my_design.json`: 4 machines, "stored", 10 seconds, own copy, a line of at most 400, payment limit 5 seconds, 25 places for payment, silent after 10 minutes.

The line: if every page came from the database, four machines would do 400 a second. In 2 seconds that is 800. We allow half.

## Failure plan

| What fails | How we notice | What happens by itself | What visitors see | Who acts |
|---|---|---|---|---|
| Store restarts empty | reads that find nothing, above 5% | each machine shows its own copy | the same page, with an older time | on call, looks the same day |
| Payment takes 30 s | time limits reached, above 5% | limit of 5 s, 25 places | "Your ticket is held for 30 minutes. Pay when you get our message." | on call, asks the payment company |
| Harbour is silent | age of the last message, above 10 minutes | text changes | "Not confirmed. Last news 06:31. Call this number." | the office phones the harbour, at once |
| The status program stops | age of the kept status, above 1 minute | nothing | the page with an old time, then "not confirmed" | on call, now |
| One machine dies | the balancer's check | the others take over | nothing | on call, next morning |
| 20 ferries are cancelled | length of the message queue | 2,000 texts leave in 200 seconds | the page at once, the text some minutes later | nobody, unless the queue stops moving |

The text "not confirmed" is made when the page is shown, from the time of the last message. So it also appears when the status program is dead.

After a time limit we do not know if the money was taken. Before we ask the buyer to pay, we ask the payment company about this request key.

## What would change it

The share of status pages. If less than half of the storm asks for the status, B loses almost half of its gain: $500 \times 0.0005 + 500 \times 0.010 = 5.25$ machines of work, so 10 machines and not 4. A still needs 18. We count it in the first storm.

## The sentence for the company

"Is it worth \$3,504 a year to you that nobody has to start extra machines on the evening before a storm?"
