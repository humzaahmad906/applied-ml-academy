"""Settings of Spendlog, read from the environment and checked at the start. Not run yet."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from spendlog.core import parse_amount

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
        """Build the settings. The environment wins over the file, as in lesson 1.21.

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
