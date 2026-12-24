"""Not run yet with a real model. The product behind a web API.

uv pip install fastapi uvicorn          # and the packages listed in project.py
export LOG_SECRET="a long random text"
DATA=dev-v2.0.json SEARCH=bm25 uvicorn api:app --app-dir code/final_project
"""
import logging
import os
from contextlib import asynccontextmanager
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

import project                                      # first: importing it also puts the labs on the path
from product import answer, load_data, make_searches

DATA = os.environ.get("DATA", "dev-v2.0.json")
SEARCH = os.environ.get("SEARCH", "bm25")
MODEL = os.environ.get("MODEL", project.MODEL)
USER = "anonymous"                                  # there is no login yet, so we do not know who is asking

logger = logging.getLogger(__name__)
one_at_a_time = Lock()                              # one model, so one question at a time
state = {}


class Ask(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class Reply(BaseModel):
    answer: str
    refused: bool
    passages: list[str]                             # [1] in the answer is the first one; empty after a refusal


@asynccontextmanager
async def lifespan(app):
    """Runs once, before the first request. A missing key or file stops the start, not a user's question."""
    if not os.environ.get("LOG_SECRET"):
        raise RuntimeError("set LOG_SECRET first")
    docs = load_data(DATA)[0]
    state.update(docs=docs, search=make_searches(docs, [SEARCH])[SEARCH], reader=project.Reader(name=MODEL))
    yield
    state.clear()


app = FastAPI(title="Final project", version=project.VERSION, lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "version": project.VERSION}


@app.post("/ask")
def ask(body: Ask) -> Reply:                        # def, not async def: FastAPI runs it in a thread
    with one_at_a_time:
        try:
            row = answer(body.question, state["search"], state["docs"], state["reader"], project.EXTRA)
        except Exception as error:                  # whatever broke, the user gets the same clear message
            logger.exception("the model or the search failed")
            project.write_log(USER, body.question, "", model=MODEL, search=SEARCH, error=type(error).__name__)
            raise HTTPException(status_code=503, detail="The answer service failed. Please try again later.") from error
        shown = project.last_word(row)
        project.log_answer(USER, row, shown, MODEL, SEARCH)
    refused = row["refused"] or not row["cited"]
    return Reply(answer=shown, refused=refused, passages=[] if refused else [state["docs"][d] for d in row["found"]])
