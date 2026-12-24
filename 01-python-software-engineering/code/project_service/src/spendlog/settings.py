"""Settings of Spendlog, read from the environment and checked at the start."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from spendlog.core import parse_amount

STORES = ("file", "sqlite")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def parse_limits(text: str) -> dict[str, int]:
    """Turn "food=40.00,fun=20" into {"food": 4000, "fun": 2000}."""
    limits: dict[str, int] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, equals, amount = part.partition("=")
        category = name.strip().lower()
        if not equals or not category:
            raise ValueError(f"expected category=amount, got {part!r}")
        if category in limits:
            raise ValueError(f"two limits for {category!r}")
        limits[category] = parse_amount(amount)
    return limits


@dataclass(frozen=True)
class Settings:
    limits: dict[str, int] = field(default_factory=dict)
    log_level: str = "WARNING"

    @classmethod
    def from_env(
        cls, env: Mapping[str, str], file_values: Mapping[str, str] | None = None
    ) -> "Settings":
        """Build the settings. The environment wins over the file, as in lesson 1.23.

        Raise ValueError, naming the variable, if a value is bad.
        """
        raw = {**(file_values or {}), **env}
        level = raw.get("SPENDLOG_LOG_LEVEL", "WARNING").upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"SPENDLOG_LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
        try:
            limits = parse_limits(raw.get("SPENDLOG_LIMITS", ""))
        except ValueError as error:
            raise ValueError(f"SPENDLOG_LIMITS: {error}") from error
        return cls(limits=limits, log_level=level)


@dataclass(frozen=True)
class ServiceSettings:
    """What the web service needs on top. A missing file or key stops the start."""

    data_file: Path
    key_hash: str = field(repr=False)
    common: Settings = field(default_factory=Settings)
    store: str = "file"

    @classmethod
    def from_env(
        cls, env: Mapping[str, str], file_values: Mapping[str, str] | None = None
    ) -> "ServiceSettings":
        raw = {**(file_values or {}), **env}
        data_file = raw.get("SPENDLOG_DATA_FILE", "")
        if not data_file:
            raise ValueError("SPENDLOG_DATA_FILE is not set")
        key_hash = raw.get("SPENDLOG_KEY_HASH", "").lower()
        if len(key_hash) != 64 or not set(key_hash) <= set("0123456789abcdef"):
            raise ValueError("SPENDLOG_KEY_HASH must be the SHA-256 of the key, 64 hex digits")
        store = raw.get("SPENDLOG_STORE", "file").lower()
        if store not in STORES:
            raise ValueError(f"SPENDLOG_STORE must be one of {', '.join(STORES)}")
        return cls(Path(data_file), key_hash, Settings.from_env(raw), store)
