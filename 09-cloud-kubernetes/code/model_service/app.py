"""HTTP service for the shared model. Checked with a hand-written toy model; not run in a container yet.

    python app.py

GET /live, GET /ready, POST /predict. Settings from the environment:
    MODEL_PATH       model file (default model.json)
    MODEL_VERSION    if set, replaces the version stored in the file
    PORT             default 8080
    WEB_CONCURRENCY  worker processes, read by Uvicorn (default 1)
    DRAIN_SECONDS    keep serving this long after SIGTERM (default 0)
Only for labs, all 0 by default:
    LOAD_SECONDS     pretend that loading the model takes this long
    WORK_MS          burn this much CPU time in every prediction
    WAIT_MS          wait this long in every prediction, without using the CPU
"""

import asyncio
import logging
import os
import signal
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from model import FEATURES, load, predict

log = logging.getLogger("uvicorn.error")  # Uvicorn already prints this one


def setting(name):
    return float(os.environ.get(name, "0"))


class PredictRequest(BaseModel):
    rows: Annotated[
        list[Annotated[list[float], Field(min_length=FEATURES, max_length=FEATURES)]],
        Field(min_length=1, max_length=1000),
    ]


async def load_when_possible(state):
    """Load in the background, so /live answers while the model is loading."""
    path = os.environ.get("MODEL_PATH", "model.json")
    await asyncio.sleep(setting("LOAD_SECONDS"))
    while state.model is None:
        try:
            model = await asyncio.to_thread(load, path)
            model["version"] = os.environ.get("MODEL_VERSION") or model["version"]
            state.model = model
            log.info("model %s loaded from %s", model["version"], path)
        except (OSError, ValueError, TypeError) as error:
            log.warning("model not loaded, trying again: %s", error)
            await asyncio.sleep(1)


def drain_on_sigterm(state):
    """On SIGTERM: fail /ready at once, but keep serving for DRAIN_SECONDS."""
    if threading.current_thread() is not threading.main_thread():
        return  # signals belong to the main thread; this happens in tests
    stop_uvicorn = signal.getsignal(signal.SIGTERM)
    if not callable(stop_uvicorn):
        return
    loop = asyncio.get_running_loop()

    def start():
        if not state.draining:
            state.draining = True
            log.info("SIGTERM: draining")
            loop.call_later(setting("DRAIN_SECONDS"), stop_uvicorn, signal.SIGTERM, None)

    loop.add_signal_handler(signal.SIGTERM, start)


@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    app.state.draining = False
    drain_on_sigterm(app.state)
    loading = asyncio.create_task(load_when_possible(app.state))
    yield
    loading.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/live")
async def live():
    return {"status": "alive"}


@app.get("/ready")
async def ready(request: Request):
    state = request.app.state
    if state.model is None or state.draining:
        reason = "draining" if state.draining else "model not loaded"
        return JSONResponse({"status": reason}, status_code=503)
    return {"status": "ready"}


@app.post("/predict")
def predict_rows(body: PredictRequest, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, "model not loaded")
    time.sleep(setting("WAIT_MS") / 1000)
    busy_until = time.thread_time() + setting("WORK_MS") / 1000
    while time.thread_time() < busy_until:
        pass
    try:
        predictions = predict(model, body.rows)
    except ValueError as error:  # NaN and infinity pass the check above
        raise HTTPException(422, str(error)) from error
    return {"predictions": predictions, "version": model["version"]}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
