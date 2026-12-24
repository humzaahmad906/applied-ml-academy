<p align="center">
  <img width="100%" src="images/banner.svg" alt="MLOps cover">
</p>

<h1 align="center">10. MLOps</h1>

<p align="center">Three levels, from one saved model to a shared way in for all of them.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 36 lessons in 3 levels, 5 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs pandas and one simple model that you have trained yourself. The page of each level says what it needs |
| Tools used | scikit-learn, pandas, uv, FastAPI, DuckDB. Short looks at MLflow, DVC, Pandera, Prefect, Feast, Evidently and Prometheus |
| Code | [code/](code/) |

A model in a notebook helps nobody. MLOps is the work that comes after: the model gives its answer on the right day, from the right data, somebody can make it again, and somebody notices when it is wrong.

The work grows in three steps. First you look after **one model of your own**, often as a data scientist, a data engineer or a developer. Then you run **models that a team depends on**: releases, checks, drift, alarms, retraining, bad Mondays. At senior level and beyond you decide **what should be built and how all models are run**: a design from a vague request, what to leave out, who approves, what it costs, when to stop.

The whole course follows one shop and one decision. Every Monday, a list of 100 customers who will probably not come back goes to the people who call them.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | clean a table in pandas and train one model with a fair test | repeat a training exactly, check new data, and run a model every week | release, watch, retrain and roll back a model that others use |
| You learn to | put one small model to work, and say if it helps | build, judge, release, watch and repair | design, decide, approve, price, and set one way for all models |
| Lessons | 10.1 to 10.10 | 10.11 to 10.29 | 10.30 to 10.36 |
| Time | about 15 hours, and about 2 days of projects | about 37 hours, and 2 days of projects | about 13 hours, and a project of 3 to 4 days |
| At the end | a model that a stranger can rebuild, and six weeks of lists | a dated run that refuses bad models, and a bad month on duty | a second model, from the request to a stranger who runs it without you |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Few people start their working life in MLOps. We read 65 adverts from 37 companies for engineers who run or build machine learning systems, on 24 December 2026. Only 1 had a junior word in the title, and 14 had no level word. The other 50 said senior, staff or higher. 40 of those gave a number of years, and the middle value was 6. Most people come from data science, data engineering or software. So Beginner makes you better at one of those jobs. Intermediate covers the daily work of an MLOps engineer, but most adverts also ask for a cloud and for Kubernetes, which are in course [9, Cloud and Kubernetes](../09-cloud-kubernetes/README.md).

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the projects. Put them in a repository of your own.

<a id="setup"></a>
### Set up once

Make one environment for the whole course. In a terminal, go to the folder `10-mlops/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install numpy pandas scikit-learn pyarrow openpyxl
python code/shop_lab.py --toy
```

The last line uses an invented shop, so it needs no download. Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. Only project 1 has a folder and an environment of its own, and its lesson says `cd` first.

**The real orders.** Download [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from UCI (free, licence CC BY 4.0). Unpack it, and put the file `online_retail_II.xlsx` into the folder `data/` in `10-mlops/`. Make the folder if it is not there. It is not stored in git.

**Later.** Before lesson 10.20 add the packages for a small web service:

```bash
uv pip install fastapi uvicorn httpx
```

MLflow, DVC and Pandera are shown in a part of a Beginner lesson, which says what to install. The tools of the later levels, such as Prefect, Feast and Evidently, are only shown. Their own pages say how to install them, and no lab needs them. Nothing in the course needs a GPU or a paid account. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 10.1 [A Notebook Is Not a Product](beginner/01-a-notebook-is-not-a-product.md)
- 10.2 [From a Model to a Monday List](beginner/02-from-model-to-monday-list.md)
- 10.3 [The Same Result Twice](beginner/03-the-same-result-twice.md)
- 10.4 [Tracking Experiments](beginner/04-tracking-experiments.md)
- 10.5 [Data Versions](beginner/05-data-versions.md)
- 10.6 [Data Checks at the Door](beginner/06-data-checks.md)
- 10.7 **[Project 1: A Model Anyone Can Rebuild](beginner/07-project-rebuild.md)**
- 10.8 [Run It Every Monday](beginner/08-run-it-every-monday.md)
- 10.9 [Was the List Right?](beginner/09-was-the-list-right.md)
- 10.10 **[Project 2: Six Mondays](beginner/10-project-six-mondays.md)**

### [Intermediate](intermediate/README.md)

- 10.11 [A Pipeline That Skips Work](intermediate/11-a-pipeline-that-skips-work.md)
- 10.12 [When a Run Fails Halfway](intermediate/12-when-a-run-fails-halfway.md)
- 10.13 [The Join That Must Not See the Future](intermediate/13-point-in-time-join.md)
- 10.14 [Same Name, Different Number](intermediate/14-training-serving-skew.md)
- 10.15 [Labels: Guides, Agreement and Active Learning](intermediate/15-labels.md)
- 10.16 [Is the New Model Good Enough?](intermediate/16-the-model-gate.md)
- 10.17 [The Registry](intermediate/17-the-registry.md)
- 10.18 [What Runs on Every Change](intermediate/18-ci-cd-for-models.md)
- 10.19 **[Project 3: From New Data to a Registered Model](intermediate/19-project-pipeline.md)**
- 10.20 [A List or a Service?](intermediate/20-batch-or-online.md)
- 10.21 [Shadow: Run It, Do Not Use It](intermediate/21-shadow.md)
- 10.22 [A Canary with a Stop Rule](intermediate/22-canary.md)
- 10.23 [What to Write Down](intermediate/23-the-prediction-log.md)
- 10.24 [Did the Data Move?](intermediate/24-drift.md)
- 10.25 [Is It Still Right?](intermediate/25-late-labels.md)
- 10.26 [Alarms People Still Read](intermediate/26-alarms.md)
- 10.27 [When to Retrain](intermediate/27-when-to-retrain.md)
- 10.28 [The Bad Monday](intermediate/28-incidents.md)
- 10.29 **[Project 4: Replay the Bad Month](intermediate/29-project-bad-month.md)**

### [Advanced](advanced/README.md)

- 10.30 [From a Request to a Model in Use](advanced/30-from-request-to-model-design.md)
- 10.31 [Do You Need a Feature Store?](advanced/31-feature-stores.md)
- 10.32 [The Model's File](advanced/32-the-model-record.md)
- 10.33 [What a Model Costs, and When to Switch It Off](advanced/33-cost-and-switching-off.md)
- 10.34 [One Way In for Every Model](advanced/34-one-way-in.md)
- 10.35 [Releasing a Prompt](advanced/35-releasing-a-prompt.md)
- 10.36 **[Final Project: Ready for Monday](advanced/36-final-project.md)**
