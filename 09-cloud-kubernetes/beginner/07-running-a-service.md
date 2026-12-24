# 9.7 Running a Model Service

You have an image. Now it must answer requests all day, survive a new version, and not lose a request while it does. Most lost requests in a deploy have one cause: two programs disagree for a second about whether a container is open.

By the end you will be able to:

- publish a port to exactly the people who should reach it
- choose between a volume, a bind mount and the container's own files
- say what "alive" and "ready" mean, and why one check cannot do both jobs
- work out how many workers fit in the processor and in the memory
- stop a container without losing a request, and explain every request that you do lose

**You need:** lessons 9.2 (signals), 9.4 (ports) and 9.6 (images). Docker with Compose for the lab, and about four free CPU cores. If you have never written a web service in Python, read lesson [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md) first. **Time:** about 3 hours with the lab.

The code is in [`code/model_service/`](../code/model_service/). Later lessons use the same service. Only small parts were checked, on toy input. The image has not been built.

## 1. The problem

A shop runs two copies of its model service behind a **router**, a program that spreads requests over the copies. A new version is ready. The deploy stops copy one, starts the new one, then does the same with copy two.

Every health check is green before, during and after. Still, some customers get errors.

Look at one second of it:

1. The router asks copy one, "Are you well?" It says yes.
2. Docker tells copy one to stop. It closes its port at once.
3. The router will ask again in one second. Until then it keeps sending requests to a closed port.

The router has **old news**. If copy one got 5 requests per second and the news is up to one second old, each stop loses up to 5 requests.

The fix is an order of events: say "send me nothing new" first, close the door later. We need several pieces before we can build that.

## 2. A port that people can reach

A container has its own network, as you saw in lesson 9.5. A request from outside must pass two doors.

**Door one: the address that the program listens on.** Uvicorn, the server that runs our Python app, listens on `127.0.0.1` [by default](https://uvicorn.dev/settings/). Inside a container, that address means "this container only". So we listen on `0.0.0.0`, which means every network card that the container has:

```python
uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
```

**Door two: the published port.** `-p HOST:CONTAINER` connects a port of the machine to a port of the container. `EXPOSE` in a Dockerfile [does not publish anything](https://docs.docker.com/reference/dockerfile/). It is a note to the reader.

| You write | Who can connect |
|---|---|
| nothing | other containers on the same Docker network |
| `-p 127.0.0.1:8081:8080` | programs on this machine |
| `-p 8081:8080` | everybody who can reach this machine |

The last line surprises people twice. The short form publishes on [all addresses of the host](https://docs.docker.com/engine/network/port-publishing/). And on Ubuntu, a published port goes around the `ufw` firewall: Docker redirects the traffic [before ufw sees it](https://docs.docker.com/engine/network/packet-filtering-firewalls/). For a test, write `127.0.0.1` in front.

Containers in one Compose file find each other by service name: `http://one:8080`, with the container's port, not the published one.

## 3. Files that must outlive the container

A container's own files disappear with it. So decide for every file where it lives:

| Kind | What it is | Use it for |
|---|---|---|
| Container layer | files written on top of the image | nothing that you want to keep |
| Named volume | a folder that Docker manages | data shared by containers, databases |
| Bind mount | a folder of the host that you choose | files that you edit or inspect on the host |
| `tmpfs` | memory that looks like a folder | short-lived temporary files |

Should the model be inside the image or mounted? Both work.

- **Inside**: one version number names code and model together. But every new model needs a new image, and large weights make each pull slow.
- **Mounted**: the same image serves any model. But now you have two versions to keep track of, and a container can start before its model file is there.

We mount it, because the infrastructure lessons need one image for many jobs. That choice creates the second problem, and `/ready` will solve it.

**Permissions.** Our image runs as user 10001, not as root. When an *empty named volume* is first mounted over a folder of the image, Docker [copies the folder's content into it](https://docs.docker.com/engine/storage/volumes/). The image prepares `/model` for user 10001, so training can write there. A *bind mount* copies nothing. It shows the host folder with the host's owner numbers, and on Linux user 10001 may be refused. Lesson 9.2 explains why.

**Half a file.** A service that reads `model.json` while training still writes it gets broken JSON. So `model.py` writes to a temporary name in the same folder and then renames:

```python
with open(temporary, "w", encoding="utf-8") as file:
    yield file
os.replace(temporary, path)
```

A rename within one file system replaces the name in a single step. A reader sees the old file or the new one, never a mixture.

## 4. The service, file by file

| File | Job |
|---|---|
| `model.py` | `train`, `load`, `predict`: logistic regression in NumPy |
| `app.py` | the HTTP service |
| `batch.py` | `score_file`: one file of JSON lines in, one out |
| `Dockerfile` | one image for all three |
| `compose.yaml` | training, and two copies of the service |
| `load_test.py` | a small router that sends traffic and counts losses |

**The model** is tiny on purpose. It learns from the breast cancer data inside scikit-learn: 569 rows and 30 numbers per row. A prediction is the probability of class 1, and in this data class 1 means *benign*, the harmless kind. `train` also returns the accuracy of always guessing the more common class. Without that baseline an accuracy means little.

**The file is JSON, not pickle.** Python's own documentation says that pickle [is not secure](https://docs.python.org/3/library/pickle.html): a prepared pickle file can run code while it loads. A JSON file can only hold data.

**Bad input is refused early.** The request type says "1 to 1,000 rows of exactly 30 numbers". Anything else gets status 422 before it reaches the model. The upper limit matters too, because one request with ten million rows could fill the memory. `NaN` passes the type check, since it is a float, so `predict` checks for it and the app turns that error into 422 as well.

### Alive is not ready

One `/health` page would have to answer two different questions:

| Question | Page | If the answer is no |
|---|---|---|
| Is this process broken for good? | `/live` | restart it |
| Should it get traffic now? | `/ready` | send traffic elsewhere, and wait |

A service that is still loading a model is alive and not ready. With one page, "healthy" during loading brings errors to customers, and "unhealthy" may bring a restart in the middle of loading, again and again.

So loading runs in the background while the server already answers:

```python
async def load_when_possible(state):
    await asyncio.sleep(setting("LOAD_SECONDS"))
    while state.model is None:
        try:
            state.model = await asyncio.to_thread(load, path)
        except (OSError, ValueError, TypeError) as error:
            log.warning("model not loaded, trying again: %s", error)
            await asyncio.sleep(1)
```

(Shortened: the real one also sets the version.) If the file is missing, the service stays alive, says "not ready" and tries again each second. That covers the container that starts before its model.

`/ready` checks only things that belong to this container. If it also checked a shared database, one slow database would make *every* copy unready in the same second.

In Compose, `healthcheck` runs `/ready` inside the container, and `docker compose up --wait` returns when it passes. Plain Docker only *shows* the result. Restart policies [act when a container exits](https://docs.docker.com/engine/containers/start-containers-automatically/), not when it is unhealthy. Kubernetes acts on both answers, in lesson 9.23.

## 5. How a container is told to stop

`docker stop` sends the signal SIGTERM to process 1 in the container, waits, then sends SIGKILL. The wait is [10 seconds by default](https://docs.docker.com/reference/cli/docker/container/stop/) for Linux containers. SIGTERM is a request. SIGKILL cannot be caught, and whatever was running is gone.

### First trap: who is process 1?

```dockerfile
# exec form: Python is process 1
CMD ["python", "app.py"]

# shell form: a shell starts first
CMD python app.py
```

With the shell form, the signal goes to the shell. Docker's reference warns that the program then [does not receive SIGTERM](https://docs.docker.com/reference/dockerfile/). Some shells replace themselves with the last command, so a simple case may work by luck. Look:

```bash
docker compose exec one cat /proc/1/cmdline
```

Process 1 has a second rule. The kernel delivers to it only signals [for which it has a handler](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html), except a SIGKILL or SIGSTOP from outside. A plain Python script has no handler for SIGTERM. As process 1 it therefore ignores `docker stop` for ten seconds and is then killed. `model.py` sets a handler for this reason.

### Second trap: closing the door too early

On SIGTERM, Uvicorn stops accepting connections, waits for the running requests, and ends. That saves the requests **inside**. It does nothing for those that the router sends in the next second. This is the problem from section 1.

![Without draining, the port closes while the router still sends](../images/stopping.svg)

**Draining** means: stop asking for new work, finish the old work, then leave. In our app:

```python
def start():
    if not state.draining:
        state.draining = True
        loop.call_later(setting("DRAIN_SECONDS"), stop_uvicorn, signal.SIGTERM, None)

loop.add_signal_handler(signal.SIGTERM, start)
```

`state.draining` makes `/ready` answer 503 at once. `/predict` keeps working. After `DRAIN_SECONDS`, we call the handler that Uvicorn had installed, and it does its normal clean stop.

Newer Uvicorn versions have the waiting part built in as `--timeout-lame-duck`. [Its documentation](https://uvicorn.dev/server-behavior/) adds the same warning: Uvicorn does not know which page your router asks, so your app must fail that page itself.

### The sum that must fit

The waiting times have to fit into each other:

$$
\text{grace} > \text{drain} + \text{longest request}
\qquad\text{and}\qquad
\text{drain} > \text{time until the router notices}
$$

Our router asks once per second and waits at most one second for the answer. It can need about 2 seconds to notice, so we drain for 3. The longest request takes 2 seconds. That makes $3 + 2 = 5$ seconds, and the default grace of 10 is enough.

A model that writes a long answer for 60 seconds needs $3 + 60 = 63$. Then set `stop_grace_period` in Compose.

### How many requests are inside?

**Little's law** says:

$$
\text{requests inside} = \text{arrivals per second} \times \text{seconds each one stays}
$$

At 10 requests per second and 2 seconds each, that is $10 \times 2 = 20$ requests inside at any moment, on average. Kill the only copy without warning and you lose about 20. So the stop has to give all 20 the time to finish.

## 6. How many workers?

A **worker** is a separate process with its own copy of the app. Uvicorn reads the number from `WEB_CONCURRENCY`. Two limits decide it.

**The processor.** Our `/predict` is a normal `def` function, so FastAPI runs it [in a pool of threads](https://fastapi.tiangolo.com/async/). Threads help when a request *waits*, for a GPU or for another service. They do not help when Python itself *computes*, because in standard Python only one thread at a time runs Python code. Suppose each request needs 50 ms of computing:

| Workers | Requests per second they can do | Busy at 30 per second |
|---|---|---|
| 1 | $1 / 0.05 = 20$ | $30/20 = 150\%$ |
| 2 | 40 | 75% |
| 4 | 80 | 37.5% |

With one worker, 30 come and 20 go, so the queue grows by 10 every second. After 20 seconds, 200 requests wait. A new one stands behind 10 seconds of work.

The table assumes a free core for each worker. Four workers on two cores do not give 80.

**The memory.** Workers do not share the model. Uvicorn starts each one as a fresh process, and each loads its own copy. Say that a worker needs 1.5 GB and the parts used by all need 0.5 GB:

- 4 workers: $4 \times 1.5 + 0.5 = 6.5$ GB
- 3 workers: $3 \times 1.5 + 0.5 = 5$ GB

With a limit of 6 GB, four workers do not fit. The kernel kills a process when the limit is passed. Usually it is a worker, not process 1. Uvicorn notices and starts a new worker, that one loads the model, and the memory fills again. From outside, the container never stopped. It only drops requests now and then. Read the counter of such kills:

```bash
docker compose exec one cat /sys/fs/cgroup/memory.events
```

The line `oom_kill` must be 0. (This path is for cgroups v2, lesson 9.5.)

Set a limit in any case. Without one, a container [has no limit at all](https://docs.docker.com/engine/containers/resource_constraints/), and one leak can take the machine down. We set `memswap_limit` to the same value, because otherwise the container may use as much swap again.

**One worker or many?** On one machine with Compose, several workers in one container are fine. On Kubernetes, the [FastAPI guide](https://fastapi.tiangolo.com/deployment/docker/) advises one process per container and more containers.

## 7. Compose: the whole setup in one file

`compose.yaml` holds what you would otherwise type as long `docker run` lines. The parts to notice:

```yaml
x-common: &common
  read_only: true
  tmpfs: [/tmp]
  cap_drop: [ALL]
  security_opt: ["no-new-privileges:true"]
  mem_limit: 1g
  memswap_limit: 1g
```

`&common` gives the block a name, and `<<: *common` copies it into a service. `read_only` blocks every write to the container's own files. So a program that depends on writing there fails today, and not after the first restart. `cap_drop` removes the special rights of root that Docker leaves in by default.

The service `train` has a profile, so `docker compose up` skips it. The two copies of the service mount the model read-only (`:ro`), because a service has no reason to change its model.

To make one service wait for another, use `depends_on` with [`condition: service_healthy`](https://docs.docker.com/reference/compose-file/services/). `service_started` waits only for the start, not until the other one can answer.

## 8. The lab

Your own router, `load_test.py`, makes every loss visible. It asks each copy for `/ready` once per second, sends each request to the next ready copy, and **never retries**. Real routers often retry a refused connection on another copy. That hides the problem from users, and also from you.

It also sends on a fixed schedule, whether or not earlier answers came back, and measures each wait from the *planned* time. A test that waits for each answer slows down together with a slow server, and then reports nice waiting times.

```bash
cd code/model_service
docker build -t model-service:dev .
docker compose run --rm train
```

### Part one: workers

`WORK_MS=50` makes every prediction burn 50 ms of processor time. Our baseline is one worker.

> Run it yourself: `WORK_MS=50 WEB_CONCURRENCY=1 docker compose up -d --wait one && python load_test.py --rate 30 --seconds 20 --targets one=8081`

Repeat with 2 and with 4 workers. Write down your prediction first, from the table in section 6. Then read p95, the waiting time that 95% of the answers stay at or under.

- **One worker should fall behind.** If p95 grows when you test for 40 seconds and not 20, the queue has no end.
- **Two workers better than one, four about like two:** as predicted, because two were enough.
- **Four worse than two:** you have too few free cores.
- **"no ready target" appears:** the copy was so busy that it did not answer `/ready` within a second. Overload looks like illness.

### Part two: a stop in the middle

Now each request waits for 2 seconds without computing (`WAIT_MS=2000`), as if a GPU did the work. Ten requests per second go to two copies, so each copy gets 5 per second and has $5 \times 2 = 10$ inside. After 15 seconds the script stops copy one.

Let $u$ be the time until the router notices. It asks once per second, so $u$ is somewhere between 0 and about 1 second when the copy answers fast. Predict the losses for four settings:

| Setting | What happens | Lost |
|---|---|---|
| A. No drain | port closes at once, those inside finish | $5u$: 0 to 5 |
| B. Drain 3 s, grace 10 s | the router leaves first, then the port closes | 0 |
| C. Drain 3 s, grace 2 s | killed at 2 s, so those that came after SIGTERM are cut | $5u$: 0 to 5 |
| D. A shell hides SIGTERM, grace 10 s | works normally for 10 s, then killed with 10 inside, then a closed port | $10 + 5u$: 10 to 15 |

> Run it yourself: `DRAIN_SECONDS=0 WAIT_MS=2000 docker compose up -d --wait && python load_test.py --rate 10 --seconds 30 --stop one`

For B, set `DRAIN_SECONDS=3`. For C, also add `--grace 2` to the script. For D, use the mistake on purpose:

```bash
WAIT_MS=2000 docker compose -f compose.yaml -f compose.shell.yaml up -d --wait
```

Run each setting five times. One stop is one random $u$, so a single run of A can lose nothing.

How to read it:

- **"refused"** means that the port was closed. **"connection cut"** means that a connection existed and broke. Docker's own port forwarding can accept a connection for a container that is already closed, so losses in A may show up as "connection cut". Use the planned times to tell them apart.
- **B loses requests:** check that `/ready` really turns 503 (`docker compose logs one` shows the word "draining"), then whether `DRAIN_SECONDS` is longer than your router needs.
- **D loses as little as A:** process 1 is not the shell after all. Check `/proc/1/cmdline`.

You are done when you can put every lost request into one row of the table. Clean up with `docker compose down -v`. The `-v` also deletes the volume with the model.

## 9. Where it breaks

- **Kept connections.** Our script opens a new connection for each request. Real routers reuse them. A request that is sent on a kept connection just as the server closes it is lost, although nothing "refused" it. The router's idle time should be shorter than the server's (Uvicorn: 5 seconds by default).
- **No warning.** A power cut or the memory killer sends no SIGTERM. Clients still need a timeout and careful retries.
- **A label can lie.** If `MODEL_VERSION` is set, the service reports it in place of the version in the file. Change the file and forget the setting, and the answer names the wrong model.
- **A worker that computes too long.** Uvicorn asks its workers for a sign of life and kills one that stays silent for [5 seconds](https://uvicorn.dev/settings/). Library code that blocks Python for longer looks like a hang.

## Exercises

**1. By hand.** A service gets 40 requests per second, and each takes 0.5 s, all of it waiting. The router asks every 5 seconds with a timeout of 1 second. How many requests are inside? How long must the drain be, and what is the smallest grace?

**2. By hand.** Each worker needs 2.2 GB, the shared part 0.6 GB, and the limit is 8 GB. Each request computes for 80 ms. How many workers fit, and is that enough for 30 requests per second?

**3. Read a table.** A deploy with three copies loses about 4 requests every time, all "refused", within one second after SIGTERM. Which setting is it, and what do you change?

**4. Build.** Set `LOAD_SECONDS=20` for copy two (add it under `environment`). Start both, and send traffic from the first second. Which copy answers? What would change if `/ready` always said 200?

**5. Think.** Somebody proposes: "Let `/live` return 503 while draining as well, so that it is consistent." What could go wrong?

<details>
<summary>Answers</summary>

1. Inside: $40 \times 0.5 = 20$. The router may need $5 + 1 = 6$ seconds to notice, so drain a little longer, for example 7. The grace must be above $7 + 0.5 = 7.5$ seconds. The default of 10 is enough.
2. $3 \times 2.2 + 0.6 = 7.2$ GB fits, $4 \times 2.2 + 0.6 = 9.4$ does not. One worker does $1/0.08 = 12.5$ per second, three do 37.5. Enough for 30, at 80% busy.
3. Setting A. The port closes before the router knows. Drain for longer than the router needs to notice.
4. Copy one answers everything until copy two has loaded. If `/ready` always said 200, half of the requests would go to copy two and get 503 for 20 seconds.
5. "Not alive" means "restart me". A supervisor could kill the container in the middle of its drain, and the requests inside would be lost.
</details>

## Check yourself

<details>
<summary>Why does a clean stop in Uvicorn not save all requests?</summary>

It finishes those inside. New ones, sent by a router with old news, meet a closed port.
</details>

<details>
<summary>Two workers were killed for memory, but the container never restarted. How do you find out?</summary>

Read `oom_kill` in `memory.events`. Process 1 survived and replaced the workers, so the container looks fine.
</details>

<details>
<summary>When do more threads help, and when only more processes?</summary>

Threads help when requests wait for something. When Python computes, only more processes (with free cores) add capacity.
</details>

## Summary

- Listen on `0.0.0.0` inside, publish on `127.0.0.1` unless others need the port.
- "Alive" decides about restarts. "Ready" decides about traffic.
- Requests inside = arrivals per second x seconds each.
- Workers are limited by cores and by memory. Each one loads its own model.
- To stop without loss: fail `/ready`, keep serving until the router knows, finish, exit. Grace must be longer than drain plus the longest request.

**Next: [9.8 Project 1: Ship One Model as an Image](08-project-model-image.md).** You build this image from a clean copy of the code, prove with tests that it behaves, and give it a name that can never point to something else.

## Further reading

All pages opened on 2026-12-23.

- [Uvicorn: server behavior](https://uvicorn.dev/server-behavior/), with the full order of a graceful shutdown.
- [Compose file reference: services](https://docs.docker.com/reference/compose-file/services/).
- [Docker: resource constraints](https://docs.docker.com/engine/containers/resource_constraints/).
- [`pid_namespaces(7)`](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html), the part on signals and process 1.
