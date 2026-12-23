"""Tests for worker.py with a fake queue and a fake model. Passed on a laptop; no cloud is used."""
import json

import pytest

import worker
from worker import INPUT_PREFIX, BadInput, KeywordRules, MemoryTable, file_name, label_file, read_rows, settle

FILE = "\n".join(json.dumps({"id": f"m{n}", "text": f"message {n}"}) for n in range(5))


class CountingModel:
    version = "v1"

    def __init__(self, break_at=None):
        self.calls, self.break_at = 0, break_at

    def label(self, message):
        self.calls += 1
        if self.calls == self.break_at:
            raise ConnectionError("model away")
        return {"category": "other", "urgent": False}, 10, 5


class FakeReceiver:
    def __init__(self):
        self.done = []

    def complete_message(self, message):
        self.done.append("complete")

    def abandon_message(self, message):
        self.done.append("abandon")

    def dead_letter_message(self, message, reason, error_description):
        self.done.append(f"dead: {error_description}")


def test_second_delivery_pays_nothing():
    model, table = CountingModel(), MemoryTable()
    assert label_file("a.jsonl", FILE, model, table) == 5
    assert label_file("a.jsonl", FILE, model, table) == 0
    assert model.calls == 5 and len(table.rows) == 5


def test_a_crash_keeps_the_rows_that_are_paid():
    model, table = CountingModel(break_at=4), MemoryTable()
    with pytest.raises(ConnectionError):
        label_file("a.jsonl", FILE, model, table)
    assert len(table.rows) == 3
    label_file("a.jsonl", FILE, model, table)
    assert model.calls == 6 and len(table.rows) == 5    # 3 good, 1 broken, 2 for the rest


def test_a_new_version_writes_beside_the_old_one():
    model, table = CountingModel(), MemoryTable()
    label_file("a.jsonl", FILE, model, table)
    model.version = "v2"
    label_file("a.jsonl", FILE, model, table)
    assert len(table.rows) == 10


def test_a_bad_last_line_costs_no_call():
    model = CountingModel()
    with pytest.raises(BadInput, match="line 6"):
        label_file("a.jsonl", FILE + '\n{"id": "m9"}', model, MemoryTable())
    assert model.calls == 0


@pytest.mark.parametrize("text", ["", "not json", "[1]", '{"id": "a/b", "text": "x"}', '{"id": "a", "text": ""}',
                                  '{"id": "a", "text": "x"}\n{"id": "a", "text": "y"}'])
def test_bad_files(text):
    with pytest.raises(BadInput):
        read_rows(text)


def test_file_name():
    assert file_name(json.dumps({"subject": INPUT_PREFIX + "day1.jsonl"})) == "day1.jsonl"
    assert file_name(json.dumps([{"subject": INPUT_PREFIX + "day1.jsonl"}])) == "day1.jsonl"
    for body in ["x", "[]", "{}", json.dumps({"subject": INPUT_PREFIX + "a/b.jsonl"}),
                 json.dumps({"subject": INPUT_PREFIX.replace("incoming", "private") + "a.jsonl"})]:
        with pytest.raises(BadInput):
            file_name(body)


@pytest.mark.parametrize("error, expected, goes_on", [
    (None, "complete", True), (BadInput("why"), "dead: why", True), (ConnectionError("x"), "abandon", False)])
def test_settle(error, expected, goes_on):
    def work(body):
        if error:
            raise error

    receiver = FakeReceiver()
    assert settle(receiver, "message", work) is goes_on
    assert receiver.done == [expected]


def test_the_log_never_holds_the_text(caplog):
    caplog.set_level("INFO", logger="triage")
    label_file("a.jsonl", FILE, CountingModel(), MemoryTable())
    assert "message 0" not in caplog.text and '"new": 5' in caplog.text


def test_rules_use_known_categories():
    answer, _, _ = KeywordRules().label("My parcel is late, answer today")
    assert answer == {"category": "delivery", "urgent": True}
    assert set(KeywordRules.words) < set(worker.CATEGORIES)
