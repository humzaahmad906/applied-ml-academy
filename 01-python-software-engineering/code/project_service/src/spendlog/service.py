"""Spendlog behind a web API.

uv run --env-file .env uvicorn --factory spendlog.service:app_from_env --workers 1 --no-access-log
"""

import hashlib
import logging
import os
import re
import secrets
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator

from spendlog.core import (
    Entry,
    format_cents,
    in_month,
    largest_first,
    over_limits,
    page,
    parse_amount,
    totals,
)
from spendlog.db_store import DbStore
from spendlog.settings import ServiceSettings
from spendlog.store import KeyReused, Store

logger = logging.getLogger(__name__)


class EntryIn(BaseModel):
    """What a client may send."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    day: date
    category: str = Field(min_length=1, max_length=40, pattern=r"^[^\r\n]+$")
    amount: str = Field(max_length=12, examples=["12.50"])
    note: str = Field(default="", max_length=200, pattern=r"^[^\r\n]*$")

    @field_validator("day", mode="before")
    @classmethod
    def day_has_one_form(cls, value: object) -> object:
        """Refuse numbers such as 0, which Pydantic would read as a time since 1970."""
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("send the day as text, for example 2026-03-21")
        return value

    @field_validator("amount")
    @classmethod
    def amount_is_money(cls, value: str) -> str:
        parse_amount(value)  # raises ValueError for "-5", "abc", "0", "1.234"
        return value

    def to_entry(self) -> Entry:
        return Entry(self.day, self.category.lower(), parse_amount(self.amount), self.note)


class EntryOut(BaseModel):
    """What the service promises to send back."""

    day: date
    category: str
    amount: str
    note: str

    @classmethod
    def from_entry(cls, entry: Entry) -> "EntryOut":
        return cls(
            day=entry.day,
            category=entry.category,
            amount=format_cents(entry.cents),
            note=entry.note,
        )


class PageOut(BaseModel):
    items: list[EntryOut]
    next_cursor: int | None


class TotalsOut(BaseModel):
    month: str | None
    categories: dict[str, str]
    all: str
    over_limit: dict[str, str]


Month = Annotated[str | None, Query(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$")]
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(settings: ServiceSettings) -> FastAPI:
    """Build the service. Nothing touches the disk before the lifespan starts."""
    store = (DbStore if settings.store == "sqlite" else Store)(settings.data_file)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        logger.info("started with %d entries", store.open())  # a broken file stops the start
        yield

    app = FastAPI(title="Spendlog", lifespan=lifespan)

    def require_key(key: Annotated[str | None, Security(key_header)]) -> None:
        given = hashlib.sha256((key or "").encode("utf-8")).hexdigest()
        if not key or not secrets.compare_digest(given, settings.key_hash):
            raise HTTPException(
                status_code=401,
                detail="missing or unknown key",
                headers={"WWW-Authenticate": "APIKey"},
            )

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        status = 500  # stays 500 if the route raises an error that nobody expected
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            logger.info(
                "id=%s method=%s path=%r status=%d ms=%.1f",
                request_id,
                request.method,
                request.url.path,
                status,
                (time.perf_counter() - start) * 1000,
            )

    @app.exception_handler(KeyReused)
    def key_reused(request: Request, error: KeyReused) -> JSONResponse:
        detail = "this Idempotency-Key was used for another entry"
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/entries")
    def list_entries(
        category: str | None = None,
        month: Month = None,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> PageOut:
        wanted = category.strip().lower() if category is not None else None
        found, next_cursor = page(store.snapshot(), after, limit, wanted, month)
        return PageOut(items=[EntryOut.from_entry(e) for e in found], next_cursor=next_cursor)

    @app.post("/entries", status_code=201, dependencies=[Depends(require_key)])
    def add_entry(
        new: EntryIn,
        idempotency_key: Annotated[str | None, Header(min_length=1, max_length=100)] = None,
    ) -> EntryOut:
        entry = new.to_entry()
        store.add(entry, idempotency_key)
        return EntryOut.from_entry(entry)

    @app.get("/totals")
    def show_totals(month: Month = None) -> TotalsOut:
        entries = store.snapshot()
        cents = totals(in_month(entries, month) if month else entries)
        over = over_limits(cents, settings.common.limits) if month else {}
        return TotalsOut(
            month=month,
            categories={name: format_cents(value) for name, value in largest_first(cents)},
            all=format_cents(sum(cents.values())),
            over_limit={name: format_cents(value) for name, value in over.items()},
        )

    @app.get("/export")
    def export() -> StreamingResponse:
        headers = {"Content-Disposition": 'attachment; filename="spending.csv"'}
        return StreamingResponse(store.export(), media_type="text/csv", headers=headers)

    return app


def app_from_env() -> FastAPI:
    """Called once by uvicorn with --factory."""
    settings = ServiceSettings.from_env(os.environ)
    logging.basicConfig(
        level=settings.common.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    return create_app(settings)
