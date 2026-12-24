"""Waiting, computing and streaming, for lesson 1.33. The server lab has not been run yet; only the small functions were tried.

    uv run --with "fastapi[standard]" code/async_lab.py loop     the toy event loop, on a pretend clock
    uv run --with "fastapi[standard]" code/async_lab.py waits    real waits, one after the other and together
    uv run --with "fastapi[standard]" code/async_lab.py server   start a local server and watch /health while other routes are busy
    uv run --with "fastapi[standard]" code/async_lab.py stream   start the server and read its two streams

Needs Python 3.12 or newer and "fastapi[standard]" 0.135 or newer.
"""

import asyncio
import heapq
import json
import multiprocessing
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

PORT = 8001
ADDRESS = f"http://127.0.0.1:{PORT}"
SLOW_SECONDS = 1.0  # how long one slow request takes
COMPUTE_STEPS = 10_000_000  # raise or lower this until /compute-thread takes about a second
BLOCK = 65_536  # bytes per piece of the export

Step = tuple[str, int]  # ("wait", milliseconds) or ("compute", milliseconds)
Task = Generator[Step, None, None]


# --- A toy event loop -------------------------------------------------------


def run_loop(tasks: dict[str, Task]) -> dict[str, int]:
    """Run all tasks in one thread on a pretend clock. Return when each one finished."""
    now = 0
    finished = {}
    line = [(0, number, name) for number, name in enumerate(tasks)]  # when due, order, name
    heapq.heapify(line)
    number = len(line)
    while line:
        due, _, name = heapq.heappop(line)
        now = max(now, due)
        for kind, length in tasks[name]:
            if kind == "compute":
                now += length  # the task keeps the thread, so time passes for everybody
            else:
                heapq.heappush(line, (now + length, number, name))
                number += 1
                break  # the task gives the thread back
        else:
            finished[name] = now
    return finished


def one_step(kind: str, length: int) -> Task:
    yield kind, length


def show_toy_loop() -> None:
    print("waits:   ", run_loop({f"wait {n}": one_step("wait", n) for n in (100, 200, 300)}))
    tasks = {"health": one_step("wait", 500)}
    tasks |= {f"compute {n}": one_step("compute", 2000) for n in range(1, 5)}
    print("computes:", run_loop(tasks))


# --- The real event loop ----------------------------------------------------


async def call(seconds: float) -> float:
    """Stands for a request to another service: only waiting."""
    await asyncio.sleep(seconds)
    return seconds


async def compare_waits() -> None:
    waits = (0.1, 0.2, 0.3)
    start = time.perf_counter()
    for seconds in waits:
        await call(seconds)
    in_turn = time.perf_counter() - start

    start = time.perf_counter()
    await asyncio.gather(*(call(seconds) for seconds in waits))
    together = time.perf_counter() - start
    print(f"in turn {in_turn:.3f} s, together {together:.3f} s")


async def call_with_limit(count: int, at_once: int, seconds: float) -> None:
    """Make `count` calls, but never more than `at_once` together."""
    places = asyncio.Semaphore(at_once)

    async def one() -> None:
        async with places:
            await call(seconds)

    async with asyncio.TaskGroup() as group:
        for _ in range(count):
            group.create_task(one())


async def add_without_lock(box: dict[str, int], cents: int) -> None:
    old = box["cents"]
    await asyncio.sleep(0)  # stands for a slow save; other tasks run here
    box["cents"] = old + cents


async def add_with_lock(box: dict[str, int], cents: int, lock: asyncio.Lock) -> None:
    async with lock:
        await add_without_lock(box, cents)


async def compare_locks() -> None:
    box = {"cents": 4500}
    await asyncio.gather(add_without_lock(box, 300), add_without_lock(box, 480))
    print("without a lock:", box["cents"])
    box, lock = {"cents": 4500}, asyncio.Lock()
    await asyncio.gather(add_with_lock(box, 300, lock), add_with_lock(box, 480, lock))
    print("with a lock:   ", box["cents"])


# --- Streams ----------------------------------------------------------------


def export_blocks(path: Path, size: int = BLOCK) -> Iterator[bytes]:
    """Give the file in pieces. Lines added after the start are left out."""
    with open(path, "rb") as file:
        left = os.fstat(file.fileno()).st_size
        while left > 0:
            block = file.read(min(left, size))
            if not block:
                return
            left -= len(block)
            yield block


def format_event(data: object, event: str, event_id: str) -> str:
    """One server-sent event as text. The empty line at the end closes it."""
    return f"event: {event}\nid: {event_id}\ndata: {json.dumps(data)}\n\n"


# --- The server -------------------------------------------------------------


def compute(steps: int) -> int:
    total = 0
    for number in range(steps):
        total += number * number
    return total


def create_lab_app(data_file: Path) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/blocking")
    async def blocking() -> dict[str, str]:
        time.sleep(SLOW_SECONDS)  # wrong on purpose: holds the event loop
        return {"route": "async def with time.sleep"}

    @app.get("/waiting")
    async def waiting() -> dict[str, str]:
        await asyncio.sleep(SLOW_SECONDS)
        return {"route": "async def with await asyncio.sleep"}

    @app.get("/thread")
    def in_thread() -> dict[str, str]:
        time.sleep(SLOW_SECONDS)
        return {"route": "def with time.sleep"}

    @app.get("/compute-thread")
    def compute_in_thread() -> dict[str, int]:
        return {"total": compute(COMPUTE_STEPS)}

    @app.get("/export")
    def export() -> StreamingResponse:
        return StreamingResponse(export_blocks(data_file), media_type="text/csv")

    @app.get("/progress", response_class=EventSourceResponse)
    async def progress() -> AsyncIterable[ServerSentEvent]:
        for done in range(1, 6):
            await asyncio.sleep(0.5)
            yield ServerSentEvent(data={"done": done, "of": 5}, event="progress", id=str(done))
        yield ServerSentEvent(data={"ok": True}, event="finished", id="6")

    return app


def serve(data_file: Path) -> None:
    uvicorn.run(create_lab_app(data_file), host="127.0.0.1", port=PORT, log_level="warning")


@contextmanager
def running_server(data_file: Path) -> Iterator[None]:
    """Start the server in its own process, wait until it answers, and stop it at the end."""
    process = multiprocessing.Process(target=serve, args=(data_file,))
    process.start()
    try:
        for _ in range(100):
            if not process.is_alive():
                raise RuntimeError(f"the server stopped; is port {PORT} in use?")
            try:
                httpx.get(f"{ADDRESS}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            raise RuntimeError("the server did not answer")
        yield
    finally:
        process.terminate()
        process.join()


# --- The experiment ---------------------------------------------------------


async def watch(client: httpx.AsyncClient, path: str, count: int) -> tuple[float, float]:
    """Send `count` slow requests together and ask /health the whole time.

    Return the time until the last slow answer, and the longest wait for /health.
    """
    start = time.perf_counter()
    slow = [asyncio.create_task(client.get(path)) for _ in range(count)]
    await asyncio.sleep(0.05)
    longest = 0.0
    while not all(task.done() for task in slow):
        asked = time.perf_counter()
        (await client.get("/health")).raise_for_status()
        longest = max(longest, time.perf_counter() - asked)
        await asyncio.sleep(0.02)
    for response in await asyncio.gather(*slow):
        response.raise_for_status()
    return time.perf_counter() - start, longest


async def run_server_lab() -> None:
    print("route              requests   all done after   longest wait for /health")
    async with httpx.AsyncClient(base_url=ADDRESS, timeout=120) as client:
        for path in ("/waiting", "/blocking", "/thread", "/compute-thread"):
            for count in (1, 4):
                total, longest = await watch(client, path, count)
                print(f"{path:<18} {count:>8} {total:>14.2f} s {longest:>22.3f} s")


def read_streams() -> None:
    for path in ("/progress", "/export"):
        start = time.perf_counter()
        with httpx.stream("GET", ADDRESS + path, timeout=30) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                print(f"{time.perf_counter() - start:6.2f} s  {line}")


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else "loop"
    if choice == "loop":
        show_toy_loop()
    elif choice == "waits":
        asyncio.run(compare_waits())
        asyncio.run(compare_locks())
    elif choice in ("server", "stream"):
        with tempfile.TemporaryDirectory() as folder:
            data_file = Path(folder) / "spendlog.csv"
            data_file.write_text("2026-03-01,food,12.50,groceries\n" * 20, encoding="utf-8")
            with running_server(data_file):
                if choice == "server":
                    asyncio.run(run_server_lab())
                else:
                    read_streams()
    else:
        sys.exit("use: async_lab.py loop | waits | server | stream")


if __name__ == "__main__":
    main()
