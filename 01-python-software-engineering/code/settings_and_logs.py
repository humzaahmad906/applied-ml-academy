"""Settings and logs for Spendlog (lesson 1.23). The lab in this script has not been run yet.

Run from the course folder:

    uv run --with pydantic-settings python code/settings_and_logs.py

It makes its own example settings and changes no files. Everything it logs goes to standard error.
"""

import io
import json
import logging
import sys
import threading
import time
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Self, TextIO

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PREFIX = "SPENDLOG_"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

logger = logging.getLogger("spendlog.demo")


# ---------- settings by hand ----------


class SettingsError(ValueError):
    """One or more settings are missing or wrong."""


def parse_bool(text: str) -> bool:
    """Turn the text of a setting into True or False. Refuse everything unclear."""
    word = text.strip().lower()
    if word in ("true", "1", "yes", "on"):
        return True
    if word in ("false", "0", "no", "off"):
        return False
    raise ValueError("must be true or false")


def read_env_file(path: Path) -> dict[str, str]:
    """Read KEY=value lines. Blank lines and lines that start with # are skipped."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, equals, value = line.partition("=")
        if not equals:
            raise SettingsError(f"{path}: a line has no = sign")
        values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Settings:
    """Everything that may differ between two places where Spendlog runs."""

    data_file: Path
    api_key: str = field(repr=False)
    workers: int = 4
    debug: bool = False
    log_level: str = "INFO"

    @classmethod
    def from_env(
        cls, env: Mapping[str, str], file_values: Mapping[str, str] | None = None
    ) -> Self:
        """Build the settings. The environment wins over the file, the file over the defaults."""
        raw = {**(file_values or {}), **env}
        problems: list[str] = []

        data_file = raw.get(PREFIX + "DATA_FILE", "")
        if not data_file:
            problems.append(f"{PREFIX}DATA_FILE is missing")

        api_key = raw.get(PREFIX + "API_KEY", "")
        if len(api_key) < 16:
            problems.append(f"{PREFIX}API_KEY must have at least 16 characters")

        workers = cls.workers
        try:
            workers = int(raw.get(PREFIX + "WORKERS", workers))
            if workers < 1:
                problems.append(f"{PREFIX}WORKERS must be 1 or more")
        except ValueError:
            problems.append(f"{PREFIX}WORKERS must be a whole number")

        debug = cls.debug
        try:
            debug = parse_bool(raw.get(PREFIX + "DEBUG", str(debug)))
        except ValueError as error:
            problems.append(f"{PREFIX}DEBUG {error}")

        log_level = raw.get(PREFIX + "LOG_LEVEL", cls.log_level).upper()
        if log_level not in LEVELS:
            problems.append(f"{PREFIX}LOG_LEVEL must be one of {', '.join(LEVELS)}")

        if problems:
            raise SettingsError("; ".join(problems))
        return cls(Path(data_file), api_key, workers, debug, log_level)


# ---------- the same settings with a library ----------


class LibrarySettings(BaseSettings):
    """The same five settings, read and checked by pydantic-settings."""

    model_config = SettingsConfigDict(
        env_prefix=PREFIX, env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    data_file: Path
    api_key: SecretStr = Field(min_length=16)
    workers: int = Field(default=4, ge=1)
    debug: bool = False
    log_level: str = "INFO"


# ---------- logs ----------

request_id: ContextVar[str] = ContextVar("request_id", default="-")

# The names that every log record has. Anything else came in through extra=...
STANDARD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "request_id"}


class RequestIdFilter(logging.Filter):
    """Write the current request id onto each record. It never drops a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


class JsonFormatter(logging.Formatter):
    """Turn a log record into one line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for name, value in vars(record).items():
            if name not in STANDARD_FIELDS:
                entry[name] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def set_up_logging(level: str, stream: TextIO | None = None) -> None:
    """Give the root logger exactly one handler. Call this once, when the program starts."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    logging.basicConfig(level=level, handlers=[handler], force=True)


# ---------- the lab ----------


def import_file(name: str, amounts: list[str]) -> None:
    """Pretend to import a file. The thread that runs this has its own request id."""
    request_id.set(f"import-{name}")
    logger.info("import started", extra={"lines": len(amounts)})
    for number, text in enumerate(amounts, start=1):
        time.sleep(0.01)  # reading takes a moment, so the two imports overlap
        try:
            float(text)
        except ValueError:
            logger.warning("line refused", extra={"line": number}, exc_info=True)
    logger.info("import finished")


def two_imports_at_once() -> None:
    """Two threads write to one log. Can you still tell them apart?"""
    threads = [
        threading.Thread(target=import_file, args=("a", ["12.50", "3.00", "4.80"])),
        threading.Thread(target=import_file, args=("b", ["64.00", "1,50", "21.30"])),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def count_lines_with_two_handlers() -> int:
    """Attach one handler to a child and one to its parent. Return the lines for one message."""
    stream = io.StringIO()
    parent, child = logging.getLogger("double"), logging.getLogger("double.child")
    parent.propagate = False  # keep this demonstration away from the root logger
    parent.handlers = [logging.StreamHandler(stream)]
    child.handlers = [logging.StreamHandler(stream)]
    child.warning("one message")
    return len(stream.getvalue().splitlines())


def main() -> None:
    file_values = {
        "SPENDLOG_DATA_FILE": "spending.csv",
        "SPENDLOG_API_KEY": "example-key-not-real",
        "SPENDLOG_WORKERS": "2",
    }
    settings = Settings.from_env({"SPENDLOG_WORKERS": "8"}, file_values)
    print("settings:", settings)

    try:
        Settings.from_env({"SPENDLOG_WORKERS": "many", "SPENDLOG_DEBUG": "maybe"})
    except SettingsError as error:
        print("refused:", error)

    print("lines for one message with two handlers:", count_lines_with_two_handlers())

    set_up_logging(settings.log_level)
    logger.debug("you should not see this at level INFO")
    logger.info("note from a user: %s", "lunch\nERROR the disk is full")
    two_imports_at_once()


if __name__ == "__main__":
    main()
