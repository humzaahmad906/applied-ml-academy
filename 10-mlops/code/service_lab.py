"""Lesson 10.20: a weekly list and a prediction service. Not run on the shop data yet.

Every part was tried on the invented shop only (prepare --toy, no download needed).

    python code/service_lab.py prepare    train, register the champion, write the feature table
    python code/service_lab.py list       write Monday's list
    python code/service_lab.py check      do the list and the service give the same numbers?
    python code/service_lab.py faults     break things on purpose
    python code/service_lab.py serve      start the service on http://127.0.0.1:8000

Needs fastapi, uvicorn, httpx, pyarrow and the files of lessons 10.1 and 10.17.
"""

import argparse
import asyncio
import logging
import math
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

import shop_lab
from registry_lab import Registry, load_model, make_record

log = logging.getLogger(__name__)
TABLE = "data/serving_features.parquet"
MONDAY = "2011-09-05"


# ---------- the list ----------

def weekly_list(table, model, version, size=100):
    """The `size` customers with the lowest chance to buy again. Ties go by number."""
    scored = table[["customer", "as_of"]].assign(p=shop_lab.predict(model, table), version=version)
    return scored.sort_values(["p", "customer"]).head(size).reset_index(drop=True)


def write_whole(frame, path):
    """Write to a temporary name, then rename. Nobody ever sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(temporary, index=False)
    else:
        frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def load_champion(folder="registry"):
    """(version, model). The alias is read once, because it may move at any moment."""
    return load_model(Registry(folder), "champion")


# ---------- the service ----------

class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: int = Field(gt=0, strict=True)


def make_app(load=load_champion, table_path=TABLE, today=None, time_limit=0.2, max_running=4,
             max_age_days=7, predict=shop_lab.predict):
    """Build the service. `load` returns (version, model). `today` is for replays."""

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.version, state.model = load()
        state.table = pd.read_parquet(table_path).set_index("customer", drop=False)
        state.as_of = state.table["as_of"].max()
        shop_lab.predict(state.model, state.table.head(1))  # a broken model fails here
        state.running = 0
        state.pool = ThreadPoolExecutor(max_running)
        yield
        state.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)

    def finished(future):
        app.state.running -= 1
        if not future.cancelled() and future.exception() is not None:
            log.error("model failed", exc_info=future.exception())

    async def ask_model(row):
        """The model's answer, or None if it is busy, slow, broken or makes no sense."""
        state = app.state
        if state.running >= max_running:
            return None
        state.running += 1
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(state.pool, predict, state.model, row)
        future.add_done_callback(finished)
        try:  # shield: a thread cannot be stopped, so count it until it really ends
            p = float((await asyncio.wait_for(asyncio.shield(future), time_limit))[0])
        except Exception:  # any failure of the model means: use the fallback
            return None
        return p if math.isfinite(p) and 0 <= p <= 1 else None

    @app.get("/live")
    async def live():
        return {"status": "alive"}

    @app.get("/ready")
    async def ready():
        return {"status": "ready", "version": app.state.version}

    @app.post("/predict")
    async def answer(question: Question):
        state = app.state
        now = pd.Timestamp(today) if today else pd.Timestamp.now()
        if now - state.as_of > pd.Timedelta(days=max_age_days):
            raise HTTPException(503, "the feature table is too old")
        if question.customer not in state.table.index:
            raise HTTPException(404, "no purchase in the 90 days before the feature table")
        row = state.table.loc[[question.customer]]
        p = await ask_model(row)
        source = "model"
        if p is None:
            p, source = float(row["fallback"].iloc[0]), "fallback"
        return {"prediction_id": uuid.uuid4().hex, "customer": question.customer, "p": p,
                "source": source, "version": state.version,
                "features_as_of": state.as_of.isoformat()}

    return app


# ---------- the lab ----------

def prepare(monday, toy):
    """Train and register a champion if there is none, then write the feature table."""
    orders = shop_lab.toy_orders() if toy else shop_lab.load_orders()
    train = shop_lab.make_rows(orders, "train")
    registry = Registry()
    try:
        version = registry.resolve("champion")
    except KeyError:
        record = make_record(train, shop_lab.FEATURES, code="put your commit here",
                             data="toy" if toy else "put your data key here", kind="boosting")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            joblib.dump(shop_lab.train_model(train), path)
            version = registry.add(path, record)
        registry.point("champion", version, "you", "lesson 10.20: first model")
    table = shop_lab.snapshot(orders, monday)
    table["fallback"] = shop_lab.baseline(train, table)  # the rate of the recency bucket
    write_whole(table, TABLE)
    print(f"champion is version {version}, {len(table)} customers in {TABLE}")


def check(monday):
    """Ask the service about every customer and compare with one call for the whole table."""
    _, model = load_champion()
    table = pd.read_parquet(TABLE)
    start = time.perf_counter()
    whole = shop_lab.predict(model, table)
    batch_seconds = time.perf_counter() - start
    with TestClient(make_app(today=monday, time_limit=10)) as client:
        start = time.perf_counter()
        answers = [client.post("/predict", json={"customer": int(c)}).json()
                   for c in table["customer"]]
        service_seconds = time.perf_counter() - start
    gap = max(abs(a["p"] - p) for a, p in zip(answers, whole, strict=True))
    print(f"customers {len(table)}, fallbacks {sum(a['source'] != 'model' for a in answers)}")
    print(f"largest difference {gap:.2e}")
    print(f"one call for all: {batch_seconds:.3f} s, one request each: {service_seconds:.1f} s")


def faults(monday):
    """Each fault, and what the caller sees."""
    customer = int(pd.read_parquet(TABLE)["customer"].iloc[0])

    def slow(model, rows):
        time.sleep(1)
        return shop_lab.predict(model, rows)

    def crash(model, rows):
        raise RuntimeError("injected fault")

    good = {"customer": customer}
    late = pd.Timestamp(monday) + pd.Timedelta(days=8)
    cases = [("all is well", {}, good), ("text as number", {}, {"customer": str(customer)}),
             ("misspelt field", {}, {**good, "custmer": 1}), ("unknown customer", {}, {"customer": 1}),
             ("slow model", {"predict": slow}, good), ("crashing model", {"predict": crash}, good),
             ("old feature table", {"today": late}, good)]
    for name, settings, body in cases:
        with TestClient(make_app(**{"today": monday, **settings})) as client:
            start = time.perf_counter()
            reply = client.post("/predict", json=body)
            took = time.perf_counter() - start
        print(f"{name:<18} {reply.status_code}  {reply.json().get('source', '-'):<9} {took:.2f} s")


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["prepare", "list", "check", "faults", "serve"])
    parser.add_argument("--monday", default=MONDAY)
    parser.add_argument("--toy", action="store_true", help="prepare: use an invented shop")
    args = parser.parse_args()
    if args.part == "prepare":
        prepare(args.monday, args.toy)
    elif args.part == "list":
        version, model = load_champion()
        table = pd.read_parquet(TABLE)
        path = f"lists/{table['as_of'].iloc[0]:%Y-%m-%d}.csv"
        write_whole(weekly_list(table, model, version), path)
        print(f"wrote {path} with version {version}")
    elif args.part == "check":
        check(args.monday)
    elif args.part == "faults":
        faults(args.monday)
    else:
        uvicorn.run(make_app(today=args.monday), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
