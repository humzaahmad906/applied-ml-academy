"""Settings come from the environment and are checked before any work starts. Not run yet."""

import pytest

from spendlog.settings import Settings


def test_defaults() -> None:
    assert Settings.from_env({}) == Settings(limits={}, log_level="WARNING")


def test_values_are_cleaned() -> None:
    env = {"SPENDLOG_LIMITS": " Food = 40.00, fun=20 ,", "SPENDLOG_LOG_LEVEL": "info"}
    assert Settings.from_env(env) == Settings({"food": 4000, "fun": 2000}, "INFO")


def test_the_environment_wins_over_the_file() -> None:
    file_values = {"SPENDLOG_LOG_LEVEL": "DEBUG", "SPENDLOG_LIMITS": "food=40"}
    settings = Settings.from_env({"SPENDLOG_LOG_LEVEL": "ERROR"}, file_values)
    assert settings == Settings({"food": 4000}, "ERROR")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SPENDLOG_LIMITS", "food"),
        ("SPENDLOG_LIMITS", "=40"),
        ("SPENDLOG_LIMITS", "food=forty"),
        ("SPENDLOG_LIMITS", "food=40,Food=50"),
        ("SPENDLOG_LOG_LEVEL", "LOUD"),
    ],
)
def test_a_bad_value_names_the_variable(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        Settings.from_env({name: value})
