# 9.25 Seeing What Runs

A model service can be slow, half broken or idle while every pod is green. You cannot log in to each machine and look. You need signals that leave the machine by themselves, and you need to know which of them can lie.

By the end you will be able to:

- say which question a log, a metric and a trace can answer, and connect all three
- combine the waiting times of many copies without inventing a number
- calculate what one extra label costs
- write an alarm that follows a promise to users, and not a processor curve
- find a fault from signals only, in a fixed order

**You need:** lessons [9.7](../beginner/07-running-a-service.md), [9.19](19-kubernetes-is-a-loop.md) and [9.20](20-scheduling-and-gpus.md). For the lab only Python with the packages of `model_service`. **Time:** about 3 hours. **Cost:** none, everything runs on your computer.

The code is [`code/metrics_lab.py`](../code/metrics_lab.py). All five cases were run on a laptop, for 24 to 90 seconds each. The optional Prometheus part was not.

## 1. The problem

A service has two copies behind a router. In one minute, copy A answers 900 requests, each in 100 ms. Copy B answers 100 requests, each in 1,000 ms, because something is wrong with it.

The dashboard shows **p95**, the waiting time that 95% of requests stay at or under. Each copy calculates its own: A says 100 ms and B says 1,000 ms. The dashboard shows the average, 550 ms.

No user waited 550 ms. Now do it right. Put all 1,000 requests in one line, fastest first. Position 950 is behind the 900 fast ones, so it is a slow one: the true p95 is **1,000 ms**.

The average of two percentiles is not a percentile of anything. It would also be 550 if B had served 5 requests, or 5,000. The number of requests is gone, and no later step can bring it back.

So the question for this lesson is: what must a copy send, so that the truth can still be calculated later?

## 2. Three kinds of signal

| Signal | What it is | Question it answers | Cost grows with |
|---|---|---|---|
| **Metric** | a number, measured again and again | how often, how bad, since when? | the number of label combinations |
| **Log** | one line per event | what exactly happened? | traffic |
| **Trace** | one request, cut into timed steps | where did the time go? | traffic |

You use them in this order. A metric wakes you up and says which part is ill. A trace shows which step is slow. A log says why.

To jump from one to the next, they need something in common: **one id per request**. The first program that sees a request makes the id. Every other program passes it on and writes it into its logs. The web has a standard header for this, [`traceparent`](https://www.w3.org/TR/trace-context/):

```text
traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01
             version, trace id, id of the calling step, flags
```

The trace id stays the same for the whole journey. The id of the step changes at each hop, and that is how the steps form a tree.

![One request as a trace, a log line and a metric](../images/trace.svg)

**OpenTelemetry** is the open standard for creating and sending all three signals. Your program uses its library, and the signals can go to any system that understands it. For Python there is a version that adds itself to known libraries [without a change in your code](https://opentelemetry.io/docs/zero-code/python/). It shows web requests and database calls. It cannot know your own steps, such as "tokenize" or "run the model". Those you add by hand.

### Write logs for a machine

`prediction done in 212ms!!` is for a person with one terminal. With 20 copies you need to filter. Write one JSON object per line, to standard output:

```json
{"time": 1766480000.1, "trace_id": "0af7...", "copy": "two", "code": "422", "seconds": 0.004}
```

Do not write the input rows. They may hold personal data, and logs are copied to many places. What to keep for every *prediction* is the subject of lesson 10.23 (What to write down).

## 3. Three kinds of metric

A **gauge** goes up and down: requests inside right now, free memory. You read its value.

A **counter** only goes up: requests since the start. Its value alone means nothing, but the difference between two readings does. If it says 12,000 now and 11,400 a minute ago, that is $600/60 = 10$ requests per second. Why not send the rate directly? Because a reading can be missed. With a counter, the next reading still contains everything in between. If the program restarts, the counter falls to zero, and Prometheus sees the fall and corrects for it.

A **histogram** is a set of counters, one per bucket: how many requests took up to 0.1 s, up to 0.25 s, and so on. It is the answer to section 1, because **counts can be added**. The bucket "up to 0.1 s" of A plus that of B is the bucket of both.

### A percentile from buckets, by hand

100 requests. 60 took up to 0.1 s, 90 up to 0.25 s, and 98 up to 0.5 s. We want p95.

1. The 95th request is above 90 and not above 98, so it is in the bucket from 0.25 to 0.5 s.
2. That bucket holds $98 - 90 = 8$ requests. Ours is number $95 - 90 = 5$ of them.
3. We do not know where they are inside the bucket, so assume that they are spread evenly:

$$
0.25 + (0.5 - 0.25) \times \tfrac{5}{8} = 0.406 \text{ s}
$$

Prometheus uses [the same assumption](https://prometheus.io/docs/prometheus/latest/querying/functions/#histogram_quantile) for histograms with fixed buckets. The result is an estimate. All eight could have taken 0.26 s, or all 0.49 s. You know only the bucket.

Two consequences:

- **Put a bucket border at your promise.** If you promise "under 0.3 s", have a border at 0.3. Then the share of requests under 0.3 is exact, not estimated.
- **The last bucket has no upper end.** If p95 falls into it, Prometheus returns the highest border that it knows. With borders up to 10 s, a wait of 60 s is shown as 10. A flat line exactly at your last border is a warning.

Prometheus now also has [native histograms](https://prometheus.io/docs/practices/histograms/), which choose fine buckets by themselves. Its documentation prefers them where your library supports them. The rule stays the same: send counts, combine, and only then calculate the percentile.

### What one label costs

A **label** splits a metric: `code="200"`, `copy="two"`. Every combination of values is its own series, stored for itself.

Take a histogram with 10 borders. It has 10 buckets, one for "everything", a sum and a count: 13 series. With 20 pods, 5 routes and 4 status codes:

$$
13 \times 20 \times 5 \times 4 = 5{,}200 \text{ series}
$$

That is fine. Now somebody adds `user_id`, with 10,000 users. If every combination appears, it is $52{,}000{,}000$. Prometheus [warns](https://prometheus.io/docs/practices/naming/) about exactly this: no user ids, no e-mail addresses, nothing without a limit.

The test for a label: *can I write down all its values today?* Status codes, yes. Model versions, yes, a few. User, request or prompt, no. Those belong in the log.

## 4. Build it

Here is the part of `metrics_lab.py` that solves section 1:

```python
class Histogram:
    def observe(self, value):
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.sum += value

    def merge(self, other):
        if self.bounds != other.bounds:
            raise ValueError("histograms with different bounds cannot be added")
        result = Histogram(self.bounds)
        result.counts = [a + b for a, b in zip(self.counts, other.counts)]
        ...

    def quantile(self, share):
        rank, below = share * sum(self.counts), 0
        for i, count in enumerate(self.counts):
            if count and below + count >= rank:
                if i == len(self.bounds):
                    return self.bounds[-1]      # all we know: above the last bound
                low = self.bounds[i - 1] if i else 0.0
                return low + (self.bounds[i] - low) * (rank - below) / count
            below += count
```

(Shortened.) `bisect_left` puts a value of exactly 0.1 into the bucket "up to 0.1". `merge` refuses different borders, because then there is no honest way to add. This happens in real life when one version of a service changes its buckets, so change them rarely.

> Run it yourself: `python code/metrics_lab.py`

It repeats the sums of sections 1 and 3 and of the next one. Compare them with yours.

## 5. An alarm for a promise

"Processor above 80%" is a bad alarm. A busy processor may be exactly what you pay for, and a service can fail with an idle one. Alarm on what users feel, the **symptom**. Prometheus gives the [same advice](https://prometheus.io/docs/practices/alerting/): errors and waiting, as close to the user as possible. Causes belong on the dashboard that you open afterwards.

First write the promise: *99.9% of requests in 30 days succeed*. Then 0.1% may fail. That is the **error budget**. With 50 requests per second:

$$
50 \times 2{,}592{,}000 \text{ s} = 129.6 \text{ million requests}, \qquad 0.1\% = 129{,}600 \text{ may fail}
$$

The **burn rate** says how fast you use the budget:

$$
\text{burn rate} = \frac{\text{share of errors}}{\text{allowed share}}
$$

At 1, the budget lasts exactly 30 days. At 2% errors, it is $2/0.1 = 20$, and it is gone in $30/20 = 1.5$ days.

When should a phone ring at night? [Google's SRE workbook](https://sre.google/workbook/alerting-on-slos/) suggests as a start: when 2% of the budget is used in one hour. A month of 30 days has 720 hours, so that is a burn rate of $0.02 \times 720 = 14.4$, or 1.44% errors.

One window is not enough. An hour remembers for an hour: the fault is repaired, and the alarm still rings. So ask for two windows at once, one hour **and** five minutes:

```python
def should_page(long_window, short_window, target, factor=14.4):
    return all(burn_rate(*window, target) > factor for window in (long_window, short_window))
```

The long one says "this matters". The short one says "it is still happening". How fast is it when everything fails? The hour must reach 1.44% errors, and $0.0144 \times 60 = 0.86$ minutes, so after about 52 seconds.

**Where it breaks:** little traffic. With 10 requests in an hour, one failure is 10% errors and a burn rate of 100. Then use longer windows, or send test requests of your own. How to keep alarms worth reading is lesson 10.26 (Alarms people still read).

## 6. The tools

**Prometheus** visits each target every few seconds, reads the page `/metrics` and stores the numbers with their time. The page is plain text:

```text
router_requests_total{copy="one",code="200"} 1027
router_request_duration_seconds_bucket{copy="one",le="0.1"} 980
```

`le` means "less or equal", so each bucket includes all smaller ones. **Grafana** draws the curves. The three questions that you will ask most, in Prometheus' language:

```text
# requests per second, per copy
sum by (copy) (rate(router_requests_total[5m]))

# share of requests that failed on our side
sum(rate(router_requests_total{code=~"5..|timeout|no_answer"}[5m])) / sum(rate(router_requests_total[5m]))

# p95 over all copies: add the buckets first, then calculate
histogram_quantile(0.95, sum by (le) (rate(router_request_duration_seconds_bucket[5m])))
```

The last line is section 1 in one expression. The wrong version calculates `histogram_quantile` per copy and averages.

### On Kubernetes: ask in this order

When a pod misbehaves, go from the outside in, and stop at the first surprise:

| Step | Command | What you look for |
|---|---|---|
| 1 | `kubectl get pods -o wide` | state, restarts, age, all on one node? |
| 2 | `kubectl describe pod NAME` | events at the bottom, `Last State`, exit code |
| 3 | `kubectl logs NAME --previous` | the last words of the container that died |
| 4 | `kubectl get endpointslices` | does the Service know this pod at all? |
| 5 | `kubectl debug -it NAME --image=busybox --target=CONTAINER` | look inside, when the image has no shell |

The state already tells you the direction. **Pending:** no machine fits (lesson 9.20). **ImagePullBackOff:** wrong name, or no right to read the registry. **CrashLoopBackOff:** the program ends, so read step 3. **Running but not ready:** the readiness probe fails (lesson 9.23).

Be quick, or be prepared. The cluster keeps events for [one hour](https://kubernetes.io/docs/reference/command-line-tools-reference/kube-apiserver/) by default. When a pod is moved off its node, its logs [go with it](https://kubernetes.io/docs/concepts/cluster-administration/logging/). So a small program on every node must send the logs away while the pod still lives. A fault at night that you look at in the morning needs this.

Lesson [9.26](26-find-the-fault.md) turns this table into a method, with nine faults to find.

### GPUs

Normal monitoring does not see inside a GPU. NVIDIA's **DCGM Exporter** offers its numbers to Prometheus. You need four:

| Question | Metric |
|---|---|
| Is anything running? | `DCGM_FI_DEV_GPU_UTIL_RATIO` |
| Is the part for matrix sums working? | `DCGM_FI_PROF_TENSOR_UTIL_RATIO` |
| Is the memory full? | `DCGM_FI_DEV_FB_USED_BYTES` |
| Did the hardware or driver report a fault? | `DCGM_FI_DEV_XID_ERROR` |

The first one misleads people. As lesson [9.3](../beginner/03-remote-work.md) showed, it counts the *time* in which something ran, not how much of the chip was used. A tiny program can hold it at 100%. The second is the better sign of real work.

These names are from the [current list](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/default-counters.csv). Version 4.9.0 [renamed many metrics](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0) and changed units, for example from percent to a ratio between 0 and 1. An old dashboard then shows nothing, or an alarm "above 90" never rings again. Check both after each update.

### Same idea, three names

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Metrics | CloudWatch | Azure Monitor | Cloud Monitoring |
| Logs | CloudWatch Logs | Log Analytics | Cloud Logging |
| Traces | X-Ray | Application Insights | Cloud Trace |
| Managed Prometheus | [Amazon Managed Service for Prometheus](https://docs.aws.amazon.com/prometheus/latest/userguide/what-is-Amazon-Managed-Service-Prometheus.html) | [Azure Monitor with Prometheus](https://learn.microsoft.com/en-us/azure/azure-monitor/metrics/prometheus-metrics-overview) | [Managed Service for Prometheus](https://docs.cloud.google.com/stackdriver/docs/managed-prometheus) |

**Where they truly differ:** what happens if you do nothing. CloudWatch keeps logs [for ever](https://docs.aws.amazon.com/AmazonCloudWatch/latest/logs/WhatIsCloudWatchLogs.html), so the bill grows each month. Log Analytics keeps most tables for [30 days](https://learn.microsoft.com/en-us/azure/azure-monitor/logs/data-retention-configure). If you use OpenTelemetry and Prometheus in your own code, a later move changes only the destination.

### Logs that cost more than the service

By hand, with example prices. 50 requests per second, 2 KB of log each:

$$
50 \times 2 \text{ KB} \times 2{,}592{,}000 \text{ s} \approx 259 \text{ GB a month}
$$

At \$0.50 per GB taken in, that is about \$130. The small machine that serves the model costs \$0.10 per hour, \$73 a month.

The repair: keep every error, and 10% of the successes. With 1% errors you keep $1\% + 0.1 \times 99\% = 10.9\%$, or 28 GB for \$14. Decide by the trace id, not by a coin in each program. Then all programs keep the *same* requests. Metrics still count everything, so your rates stay exact.

## 7. The lab: five cases, signals only

The script starts two copies of the shared service, sends them 20 requests per second through a small router, and may break something. The router counts, times and logs each request. You may read `/metrics` and `hunt.log`. You may not read the table `CASES` in the script.

```bash
uv pip install -r code/model_service/requirements.txt
MODEL_PATH=/tmp/shop-model.json python code/model_service/model.py
```

> Run it yourself: `python code/metrics_lab.py hunt --case A --model /tmp/shop-model.json`, and in a second terminal, after 20 seconds, `python code/metrics_lab.py read`

`read` is a very small Prometheus. It reads the page twice, 15 seconds apart, and calculates rates and p95 from the differences, per copy and for both together. Run it several times for each case, because one reading has no direction. Then do cases B to E.

One case is healthy. That is the control. If you find a fault in every case, you are guessing.

For each case write three things *before* you look at the answers: which copy, which signal convinced you, and what you would do. These are the possible faults, in another order:

| Fault | What to compare |
|---|---|
| One copy is slow | p95 of the two copies. Is the slow one busy, or does it wait? |
| Both have too much work | in flight and p95 of both copies, over several readings. Do both stay high? Does `ready` go on and off? |
| One copy has no model | ready, and requests per second of each copy |
| A caller sends wrong rows | the codes. Are both copies equally affected? |

How to read the results:

- **The copy without a model produces no error at all.** The router sends everything to the other one. An alarm on errors stays silent, and you have lost half of your capacity. So "ready copies" needs its own signal, on a dashboard or as a message for working hours.
- **Codes that start with 4 are usually the caller's fault.** They should not use up *your* error budget. But look in the log at `answer`, because a new version of yours that suddenly refuses good rows looks the same.
- **A slow copy hides in the average.** Compare the line "both" with the line per copy. Then take one `trace_id` of a slow request from the log. With tracing inside the service, this id would open its steps.
- **If both copies have many requests in flight and slow answers, waiting is a result, not the cause.** By Little's law (lesson 9.7), more work comes in than goes out. An overloaded copy may also miss its ready check, which has one second to answer. Then the router leaves it out for a while, and with no copy ready it refuses the request ("no ready copy"). So `ready` that goes on and off means overload, and `ready` that stays at 0 means a broken copy. Restarting helps for a minute. More copies or less work per request helps.
- **The signals do not decide between two causes.** Then say so, and name the signal that is missing. The lab has none for the processor. That is a real finding, and exercise 4 adds it.

Check yourself with `python code/metrics_lab.py answers`.

**Optional: a real Prometheus.** Save this as `prometheus.yml`:

```yaml
global: {scrape_interval: 5s}
scrape_configs:
  - job_name: router
    static_configs:
      - targets: ["host.docker.internal:9109"]
```

With Docker Desktop, start it while a case runs, open `http://127.0.0.1:9090` and try the three questions of section 6 with `[1m]`:

```bash
docker run --rm -p 127.0.0.1:9090:9090 \
  -v "$PWD/prometheus.yml:/etc/prometheus/prometheus.yml:ro" prom/prometheus
```

**Clean up:** `hunt` stops its copies when it ends or when you press Ctrl+C. Delete `hunt.log` and `/tmp/shop-model.json`.

## 8. Where it breaks

- **The monitor is ill too.** No data looks like no errors. Have one alarm for "this target did not answer", and one check from outside the cluster.
- **Counting only what arrives.** A service cannot count requests that never reached it. That is why our router measures, and not the copies.
- **Too short a window.** Prometheus needs at least two readings inside the window of `rate`. With a reading every 60 s and a window of 1 minute, the curve has holes.
- **Many workers in one container.** Each process has its own counters. A page that shows one worker at random jumps up and down. Use one process per container, or a library that joins them.
- **Healthy, fast and wrong.** All these signals can be green while the predictions are nonsense. Changes in data and quality are lessons 10.24 and 10.25.

## Exercises

**1. By hand.** 200 requests: 120 up to 0.05 s, 180 up to 0.1 s, 196 up to 0.25 s, all up to 1 s. Estimate p95 and p99.

**2. By hand.** The promise is 99.5% in 30 days. In the last hour, 9% of the requests failed, and in the last five minutes 1%. What are the two burn rates, and does the phone ring with the factor 14.4?

**3. By hand.** A histogram has 13 series. You have 30 pods, 3 routes, 5 codes and 2 model versions. How many series? Somebody wants the label `country`, with 200 values. Decide.

**4. Build.** Add a gauge with the processor time that each copy has used. (`ps -o time= -p PID` prints it, and `hunt` knows the process ids.) Which two cases can you now separate for certain?

**5. Think.** p95 on the dashboard is exactly 10.0 s for an hour. What do you suspect?

<details>
<summary>Answers</summary>

1. p95 is number 190, in the bucket from 0.1 to 0.25 with 16 requests, number 10 of them: $0.1 + 0.15 \times 10/16 = 0.194$ s. p99 is number 198, in the bucket from 0.25 to 1 with 4 requests, number 2: $0.25 + 0.75 \times 2/4 = 0.625$ s.
2. Allowed are 0.5%. One hour: $9/0.5 = 18$. Five minutes: $1/0.5 = 2$. No. It was bad, but it is nearly over. Look at it in the morning.
3. $13 \times 30 \times 3 \times 5 \times 2 = 11{,}700$. With country, up to $2{,}340{,}000$. Put the country in the log. If you need it as a curve, make one plain counter with only that label: 200 series per pod.
4. "One copy waits" and "a copy computes too much". A copy that waits is slow and uses almost no processor time.
5. The real value is above the last border, perhaps far above. The estimate cannot go higher than that border. Look at the slowest requests in the log.
</details>

## Check yourself

<details>
<summary>Why may you add histograms, but not average percentiles?</summary>

Buckets are counts, and counts of two groups can be added. A percentile has lost the number of requests behind it.
</details>

<details>
<summary>Where does the user id belong?</summary>

In the log, if you may store it at all. As a label, it creates a new series for each user.
</details>

<details>
<summary>Why does the alarm need two windows?</summary>

The long one shows that the damage is large. The short one shows that it is still going on, and it stops the alarm soon after the repair.
</details>

## Summary

- Metrics say that something is wrong and where, traces say in which step, logs say why. One id connects them.
- Never average percentiles. Add the buckets, then calculate.
- A percentile from buckets is an estimate. Put a border at the value that you promised.
- Each label multiplies the series. No label without a short list of values.
- Alarm on the error budget, with a long and a short window. Keep causes for the dashboard.
- A lost copy can be silent: watch how many are ready.

**Next: [9.26 Find the Fault in a Cluster](26-find-the-fault.md).** The signals say that something is wrong. Next you find out what, in an order that works at three in the morning.

## Further reading

All pages opened on 2026-12-23.

- [Prometheus: histograms and summaries](https://prometheus.io/docs/practices/histograms/).
- [The SRE workbook: alerting on SLOs](https://sre.google/workbook/alerting-on-slos/), which builds this alarm in six steps and shows what is wrong with each earlier one.
- [Kubernetes: debug running pods](https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/).
- [W3C Trace Context](https://www.w3.org/TR/trace-context/).
