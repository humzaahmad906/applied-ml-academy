# 1.33 Async and Streaming

A service has two ways to be slow. It can wait, for example for another service to answer. Or it can compute. They feel the same to a user, but they need opposite treatment. If you mix them up, one slow line can stop a service that has almost nothing to do.

By the end you will be able to:

- explain what an event loop does, and build a small one
- work out how long several waits take, in turn and together
- choose between an `async` route, a plain `def` route and another process
- find shared data that breaks around an `await`
- stream a large file or live progress in pieces

**You need:** lessons [1.8](../beginner/08-files-and-iterators.md) (generators) and [1.30](30-fastapi-and-validation.md) (routes). **Time:** about 3 hours with the lab.

The code is [`code/async_lab.py`](../code/async_lab.py).

## 1. One line stops everything

A service has a health check, a route that only answers "ok". A monitoring program asks it every few seconds, and restarts the service if no answer comes. Now someone adds a report that needs two seconds:

```python
@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/report")
async def report():
    time.sleep(2)          # stands for slow work
    return {"report": "done"}
```

Four people open the report together. The health check does not answer for up to eight seconds. The monitor restarts the service, and four people lose their reports.

The computer was not busy: `time.sleep` uses no processor. The problem is where it sleeps.

## 2. Waiting and computing

A slow step does one of two things:

- **Waiting.** The program has asked for something and cannot go on until it comes: an answer from the network, a query, a timer. The processor is free.
- **Computing.** The processor works the whole time: adding numbers, reading a large JSON text, resizing a picture.

Take three waits of 100, 200 and 300 milliseconds. In turn they need 100 + 200 + 300 = **600 ms**. If all start at once, they are over after the longest, **300 ms**. Three computations of the same lengths on one processor core need 600 ms in any order.

## 3. The event loop

An `async` service runs many requests in **one thread**. A thread is one line of execution: one call stack, doing one thing at a time. The **event loop** is the program that decides what this thread does next.

```python
async def report():
    data = await fetch_data()
    return shape(data)
```

`async def` makes a **coroutine function**: a function that can pause. `await` marks the only places where it may pause. It means "until this result comes, use the thread for others".

When a coroutine pauses, its local names stay in memory, like those of a generator at `yield`. Later it continues from the same line. The loop never interrupts. **A task keeps the thread until it reaches an `await` that has to wait, or ends.** That rule explains the whole lesson.

### Build one

A generator can already pause, so we can build a toy loop from generators. Each task yields what it does next: `("wait", 100)` or `("compute", 100)`. The clock is pretended, so we can check every number by hand.

```python
def run_loop(tasks):
    now, finished = 0, {}
    line = [(0, number, name) for number, name in enumerate(tasks)]
    heapq.heapify(line)
    number = len(line)
    while line:
        due, _, name = heapq.heappop(line)
        now = max(now, due)
        for kind, length in tasks[name]:
            if kind == "compute":
                now += length
            else:
                heapq.heappush(line, (now + length, number, name))
                number += 1
                break
        else:
            finished[name] = now
    return finished
```

`line` holds the tasks with the time when each may continue. `heapq` always gives us the smallest item, so the earliest task comes first. If its time is still ahead, the clock jumps there.

The two branches are the heart of it. For a wait, the task goes back into the line and `break` gives the thread to the next one. For a computation, the clock moves and the task simply goes on. Nobody else gets a turn. (The `else` of a `for` runs when the loop ends without `break`, here when the task has no more steps.)

**Three waits.** All three start at 0, and go into the line for 100, 200 and 300. They finish at 100, 200 and 300. The total is 300, as we worked out.

**Four computations of 2,000, and a health check** that is due at 500:

| Task | Gets the thread at | Finishes at |
|---|---|---|
| compute 1 | 0 | 2,000 |
| compute 2 | 2,000 | 4,000 |
| compute 3 | 4,000 | 6,000 |
| compute 4 | 6,000 | 8,000 |
| health | 8,000, though it was due at 500 | 8,000 |

This is section 1. A real loop may choose another order, so the health check may get its turn after one, two or three reports. It can never get one *during* a report.

![Waits overlap, but a blocking call holds the thread](../images/event-loop-timeline.svg)

> Run it yourself: `uv run --with "fastapi[standard]" code/async_lab.py loop`

It shows the finishing times of both examples.

## 4. Real async code

Python's event loop is in the module `asyncio`. To start several waits together, use `gather`:

```python
async def load_page(client):
    user, entries, totals = await asyncio.gather(
        client.get("/user"),
        client.get("/entries"),
        client.get("/totals"),
    )
```

The results come back in the order of the arguments. Compare the slow form:

```python
user = await client.get("/user")
entries = await client.get("/entries")
```

The second call starts only when the first has ended. `await` alone does not make things run together.

If one call in `gather` fails, you get its exception at once, but the others keep running. A `TaskGroup` is stricter. When one task fails, it cancels the rest and waits for them, so nothing is left behind:

```python
async with asyncio.TaskGroup() as group:
    first = group.create_task(client.get("/user"))
    second = group.create_task(client.get("/entries"))
```

**Limit how many run together.** A thousand calls at once can bring down the service you are calling. A semaphore is a counter with a fixed number of places:

```python
places = asyncio.Semaphore(3)

async def one(path):
    async with places:
        return await client.get(path)
```

Ten calls of one second with three places run as 3, 3, 3 and 1. That takes 4 seconds, against 1 without a limit and 10 in turn.

**Limit how long you wait:**

```python
async with asyncio.timeout(2):
    answer = await client.get("/slow")
```

After two seconds the loop cancels the task: an exception is raised inside it, at the `await` where it is paused. Code that never reaches an `await`, such as `time.sleep(10)`, cannot be cancelled this way.

> Run it yourself: `uv run --with "fastapi[standard]" code/async_lab.py waits`

The time in turn should be a little above the sum of the waits, and the time together a little above the longest. The same command shows the two totals of section 7.

## 5. Plain `def` routes run in threads

What if a library has no async version, and simply blocks? Then write a plain `def` route. FastAPI does not run it on the event loop. It hands it to a **thread pool**, a group of extra threads, and the loop stays free.

| You write | It runs | A blocking call there |
|---|---|---|
| `async def` | on the event loop | stops every request |
| `def` | in a thread of the pool | stops only its own request |

So the fix for section 1 is to delete one word: `async`. An `async` route is a promise: "I will never hold the thread for long". If you cannot keep the promise, do not make it.

From inside an `async` route, you can send one blocking call to a thread with `await asyncio.to_thread(function, argument)`.

**The pool has a size.** [Starlette](https://starlette.dev/threadpool/), the library under FastAPI, uses 40 threads by default. Let 100 requests arrive together, each blocking for 2 seconds. The first 40 end at 2 s, the next 40 at 4 s and the last 20 at 6 s. A health check written with `def` would stand in the same line. Written with `async def`, it needs no thread and answers at once.

## 6. Threads do not make computing faster

Now the slow step is a real computation in Python code. Can the pool help?

Standard Python has the **GIL**, the global interpreter lock. Only the thread that holds it may run Python code. The threads pass it around many times a second, so all of them make progress, but only one at any moment.

A thread that *waits* gives the lock away, which is why threads are fine for section 5. Many NumPy operations give it away too. A plain Python loop does not.

Take four computations of 2 seconds each, on a machine with at least four free cores. These are sums, not measurements, and they leave out all overhead:

| Where | They finish at | Health check meanwhile |
|---|---|---|
| `async def` | 2, 4, 6, 8 s | silent for up to 8 s |
| `def`, in threads | all near 8 s | answers, a little slowly |
| four processes | all near 2 s | answers |

Threads keep the service alive but do not save time. In fact three of the four users wait longer than in the first row, because the work is cut into small slices. The health check is slower than usual, because the event loop needs the GIL too.

To use several cores, use several **processes**. Each has its own Python, its own memory and its own GIL. A `ProcessPoolExecutor` sends single computations to other processes. Arguments and results are copied between them, so it pays only for longer work. For work of minutes, accept the job, answer 202 ("accepted"), and let the client ask later.

There is also a build of Python without the GIL, called [free-threaded](https://docs.python.org/3/howto/free-threading-python.html). On 23 December 2026 it was still a separate build. Packages with compiled parts must support it, or the GIL comes back.

Here is the choice in one table:

| The slow step | Write |
|---|---|
| waits, and the library has `await` | `async def` |
| waits, and the library blocks | `def` |
| computes for a moment | `def` |
| computes for long, and often | another process |
| you are not sure | `def` |

## 7. Shared data around an `await`

With one thread, shared data is safe between two `await`s, but not across one.

```python
async def add(box, cents):
    old = box["cents"]
    await save_log()
    box["cents"] = old + cents
```

The food total is 4500. Two requests add 300 and 480 at the same time:

| Step | Task A | Task B | `box["cents"]` |
|---|---|---|---|
| 1 | reads 4500, then waits | | 4500 |
| 2 | | reads 4500, then waits | 4500 |
| 3 | writes 4500 + 300 | | 4800 |
| 4 | | writes 4500 + 480 | **4980** |

The right total is 5280. A's 300 is lost, and no error appears. This is called a **lost update**.

There are two repairs. Read and write with no `await` between them: `box["cents"] += cents` after the save. Or hold a lock around the whole:

```python
async with lock:           # lock = asyncio.Lock()
    old = box["cents"]
    await save_log()
    box["cents"] = old + cents
```

Which lock? `asyncio.Lock` is for tasks on the event loop. `threading.Lock` is for threads, so our `def` routes in lessons 1.30 and 1.31 use that one. Do not wait for a `threading.Lock` on the event loop: that blocks the thread, and everything stops. Neither lock reaches into another process.

## 8. Streaming: send it in pieces

A user wants to export all entries. The simple route reads the whole file and returns it. Say it has a million lines of 25 bytes: 25 MB in memory for each request, and 2.5 GB for 100 users at once.

A **stream** sends the answer in pieces. We need something that produces one piece at a time, and that is a generator:

```python
def export_blocks(path, size=65_536):
    with open(path, "rb") as file:
        left = os.fstat(file.fileno()).st_size
        while left > 0:
            block = file.read(min(left, size))
            if not block:
                return
            left -= len(block)
            yield block

@app.get("/export")
def export():
    return StreamingResponse(export_blocks(data_file), media_type="text/csv")
```

Now each user needs one block of 65,536 bytes at a time. For 100 users that is about 6.6 MB instead of 2.5 GB, however long the file is. The 25 MB go out in 382 blocks.

Three decisions are hidden in this short code:

- **The size is taken once, at the start.** Entries that are added during the export are left out. Our file only grows at the end, so the first `left` bytes never change. The user gets the file as it was at one moment.
- **No lock is held.** A user on a slow phone may need minutes. If the export held the file lock, nobody could add an entry until then.
- **It is a plain generator.** FastAPI fetches each block in a thread, so a slow disk does not stop the loop. For the same reason, do not yield single lines: a million lines would mean a million trips to a thread.

**The status goes first.** The line `200 OK` leaves before the first block. If reading fails halfway, you cannot change it to 500. The server can only cut the connection. A good client notices that the answer is incomplete, but some programs keep the half file and say nothing. If the length is known, send it as `Content-Length`. If not, end with a line the client can check, such as the number of entries.

## 9. Server-sent events

Sometimes the pieces are messages: "20% done", "40% done". **Server-sent events** (SSE) is a small text format for this, and browsers can read it without extra libraries. Two events on the wire look like this:

```text
event: progress
id: 1
data: {"done": 1, "of": 5}

event: progress
id: 2
data: {"done": 2, "of": 5}

```

Each line is a field with a name and a value. An **empty line** ends the event. Forget it, and the browser waits for ever. The response has the type `text/event-stream`, and the connection stays open.

FastAPI has [built-in support](https://fastapi.tiangolo.com/tutorial/server-sent-events/) since version 0.135. The route yields events, and the library writes the format:

```python
@app.get("/progress", response_class=EventSourceResponse)
async def progress() -> AsyncIterable[ServerSentEvent]:
    for done in range(1, 6):
        await asyncio.sleep(0.5)
        yield ServerSentEvent(data={"done": done, "of": 5}, event="progress", id=str(done))
    yield ServerSentEvent(data={"ok": True}, event="finished", id="6")
```

It also sends a small comment every 15 seconds when nothing happens, so that servers in between do not close a quiet connection. If the user closes the page, the task is cancelled at its next `await`.

In a browser, `new EventSource("/progress")` reads the stream. Know three things about it. It **connects again by itself** when the connection ends, even after a normal end, so the page must call `close()` when it sees `finished`. It then sends the last `id` it saw, in the header `Last-Event-ID`, so a server can continue from there. And it cannot send your own headers, so our `X-API-Key` does not work with it.

**When is a WebSocket right?** SSE goes one way, from server to client. A WebSocket is one connection on which both sides may send at any time. Use it when the client also sends all the time, as in a shared editor or a game. You must then build your own message types, errors and reconnecting. For progress or logs, SSE is enough.

### Read a stream in Python

Not every client is a browser. A service that passes on the words of a language model, piece by piece, reads one stream and writes another. With httpx, `client.get` would wait for the whole answer. `client.stream` gives you the pieces.

The pieces are **not** your messages. The network may cut anywhere, so one event can arrive as `event: pro` and then `gress`. `iter_lines` repairs this: it keeps an unfinished line until the rest is there. Then we only follow the format:

```python
def read_events(lines):
    name, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield name, "\n".join(data)
            name, data = "message", []
        elif not line.startswith(":"):
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)

timeout = httpx.Timeout(5, read=30)
with httpx.stream("GET", f"{ADDRESS}/progress", timeout=timeout) as response:
    response.raise_for_status()
    for name, data in read_events(response.iter_lines()):
        print(name, json.loads(data))
```

An empty line ends an event. A line that starts with `:` is a comment, which is how the sign of life every 15 seconds looks. That is why the read timeout is 30 seconds: it limits the silence between two pieces, as in [lesson 1.29](29-calling-an-api.md), and must be longer than 15. If the connection ends in the middle of an event, nothing is yielded for it. So wait for `finished`. A loop that simply ends may mean success or a cut line.

### A small WebSocket

Here the client sends amounts, and the server answers each with the new total:

```python
@app.websocket("/live-total")
async def live_total(socket: WebSocket):
    await socket.accept()
    total = 0
    try:
        while True:
            total += (await socket.receive_json())["cents"]
            await socket.send_json({"total": total})
    except WebSocketDisconnect:
        pass
```

The loop is the conversation. `total` is an ordinary local name, one for each connection. When the client leaves, `receive_json` raises `WebSocketDisconnect`, and that is a normal end. The test client can play the other side:

```python
with TestClient(app).websocket_connect("/live-total") as socket:
    socket.send_json({"cents": 1250})
    assert socket.receive_json() == {"total": 1250}
    socket.send_json({"cents": 480})
    assert socket.receive_json() == {"total": 1730}
```

Three warnings. A message is not checked against a model unless you do it: `EntryIn.model_validate(...)`. A list of all open connections, for a chat, lives in one process only. And CORS does not protect a WebSocket. Any web page can open one to your service, so if users log in with cookies, [compare the `Origin` header](https://cheatsheetseries.owasp.org/cheatsheets/WebSocket_Security_Cheat_Sheet.html) with your own list before `accept`.

## 10. The lab

The lab starts a real server on your computer, in its own process. A client sends one slow request, then four together, to each of four routes. The whole time, it also asks `/health` again and again, and keeps the longest wait.

| Route | Written as | Slow step |
|---|---|---|
| `/waiting` | `async def` | `await asyncio.sleep(1)` |
| `/blocking` | `async def` | `time.sleep(1)` |
| `/thread` | `def` | `time.sleep(1)` |
| `/compute-thread` | `def` | a plain Python loop |

First write down what you expect for each route.

> Run it yourself: `uv run --with "fastapi[standard]" code/async_lab.py server`

How to read it:

- **`/waiting` and `/thread`**: four requests should take about as long as one, and `/health` should answer quickly.
- **`/blocking`**: four should take about four times one. The wait for `/health` depends on when it gets its turn between the slow requests, so it can be anything up to all four.
- **`/compute-thread`**: compare four with one. Close to four times means that the GIL lets only one thread compute. Close to one means that your Python has no GIL. Then compare its `/health` with that of `/thread`. A clear difference comes from sharing the GIL.

The test is honest about one machine only. Client and server share your computer, and other programs disturb the times. Run it three times. If the single computation is far from one second, change `COMPUTE_STEPS`.

> Run it yourself: `uv run --with "fastapi[standard]" code/async_lab.py stream`

Look at the times on the left. The events of `/progress` should arrive about half a second apart. If they come together at the end, something collects them on the way. Behind a proxy, check that first.

## 11. Where it breaks

**A forgotten `await`.** `save(entry)` on a coroutine function does not run it. It only makes a coroutine object, and nothing is saved. Python gives a warning, "coroutine 'save' was never awaited", but only in the log. A type checker or linter can find it earlier.

**A task that nobody holds.** With `asyncio.create_task(...)`, keep the result in a variable or use a `TaskGroup`. The loop itself holds only a weak reference, so a task that nobody else refers to can disappear before it is done.

**A hidden blocking call.** `requests.get`, a database driver without async, or reading a large file: each holds the loop, and none looks dangerous. Start the program with `PYTHONASYNCIODEBUG=1` and asyncio [logs every step](https://docs.python.org/3/library/asyncio-dev.html) that holds the loop for longer than 100 ms.

**Async everywhere.** Code with `await` is harder to read and test. It pays when many waits overlap, not for a script with three calls.

## Exercises

**1. Predict.** Three `async` routes are called together. Each does `time.sleep(1)` and then `await asyncio.sleep(1)`. When is the last one done?

**2. By hand.** Follow `run_loop` with task A: wait 100, compute 50. Task B: compute 120, wait 30. Task C: wait 60. When does each finish?

**3. Fix.**

```python
@app.get("/rates")
async def rates():
    answer = requests.get("https://rates.example/today", timeout=5)
    return answer.json()
```

Give two repairs, and say which you prefer.

**4. Write.** Write `format_event(data, event, event_id)`, which returns one server-sent event as text. What must happen to a note with a line break in it?

**5. Explain.** A colleague changes all routes from `def` to `async def` "for speed". The routes read a file and call no `await`. What happens under load?

**6. Design.** A yearly report takes 90 seconds of computing. Design its routes.

<details>
<summary>Answers</summary>

**1.** After **4 seconds**. The three `time.sleep(1)` calls run one after another, because each holds the thread: they end at 1, 2 and 3 s. Each request then waits one second without holding it. The last of these waits starts at 3 s and ends at 4 s.

**2.** A starts at 0 and waits until 100. B computes from 0 to 120, then waits until 150. C gets the thread at 120 and waits 60, until 180. Next in line is A, due at 100: it continues at 120 and computes until **170**. Then B, due at 150, continues at **170** and is finished. C finishes at **180**. A was ready at 100 but had to wait for B's computation.

**3.** Delete `async`, and the call moves to a thread. Or keep it and use `httpx.AsyncClient` with `await client.get(...)`. The first is enough for most services. The second is better if very many such calls wait at once, because they need no threads.

**4.** It is in the lab file: `f"event: {event}\nid: {event_id}\ndata: {json.dumps(data)}\n\n"`. A real line break inside `data` would end the field, so the rest would be read as a new line. `json.dumps` writes it as the two characters `\n`, which is safe.

**5.** Each file read now happens on the event loop. While one request reads, all others stand still, including the health check. Before, the reads were in threads. With small files nobody may notice, so the mistake survives until the files have grown.

**6.** `POST /reports` checks the input, stores a job and answers 202 with an address such as `/reports/17`. A separate process does the computing. `GET /reports/17` answers with the state, and with the result when it is ready. If users want to watch, `GET /reports/17/progress` streams events. A request held open for 90 seconds dies with any network break.
</details>

## Check yourself

<details>
<summary>When does a coroutine give the thread back?</summary>

When it reaches an `await` that really has to wait, or when it ends. Never in between.
</details>

<details>
<summary>Why can a <code>def</code> route with <code>time.sleep</code> be better than an <code>async</code> one?</summary>

It sleeps in a thread of the pool. The async one sleeps on the event loop and stops every other request.
</details>

<details>
<summary>Do threads make four Python loops finish earlier?</summary>

Not with the GIL, because they share one lock. Processes can use different cores.
</details>

<details>
<summary>Why can a stream not answer 500 after a failure halfway?</summary>

The status line was sent before the first piece. The server can only cut the connection or send a message inside the stream.
</details>

## Summary

- Ask first: is it waiting or computing? Waits can overlap. Computing on one core cannot.
- The event loop is one thread. A task keeps it until an `await` or its end.
- `async def` promises never to block. If you cannot promise that, write `def`.
- Threads keep a service answering. Only processes, or a Python without the GIL, make Python loops run in parallel.
- Data that is read before an `await` may be old after it.
- A stream uses little memory and starts early, but its status is sent before you know how it ends.

**Next: [1.34 Project 4: Spendlog, the Service](34-final-project-spendlog-service.md).** You now have all the parts: routes, checks, keys, limits, a database and streams. The project puts them around your own package.

## Further reading

- [FastAPI: Concurrency and async / await](https://fastapi.tiangolo.com/async/). The same choice, explained with burgers.
- [Python: Coroutines and tasks](https://docs.python.org/3/library/asyncio-task.html). The reference.
- [Python: Developing with asyncio](https://docs.python.org/3/library/asyncio-dev.html). How to find blocking calls and forgotten awaits.
- [HTML standard: Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html). Section 9.2.5 is the exact format.
