"""Tests for project 9.16. They ran on a laptop with toy models; nothing here needs a cloud.

    python -m pytest test_batch.py -v
"""

import json
import random
import string
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0]), str(HERE.parents[0] / "model_service")]

import worker  # noqa: E402
from files import check  # noqa: E402
from iam_lab import ALLOW, evaluate  # noqa: E402
from queue_lab import Queue  # noqa: E402

VISIBLE_AFTER = 300


class Killed(BaseException):
    """Stands for kill -9. Not an Exception, so the worker cannot catch it by accident."""


class Setup:
    """A folder, a queue and a clock that only moves when we say so."""

    def __init__(self, root):
        self.root, self.now = root, 0
        self.queue = Queue(VISIBLE_AFTER, 3)
        self.files = worker.Folder(root)
        rng = random.Random(0)
        self.write_model("v1", rng)
        for name in ("a", "b with space", "c"):
            rows = [{"id": f"{name}-{i}", "row": [rng.gauss(0, 1) for _ in range(30)]}
                    for i in range(20)]
            self.add(f"in/{name}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))

    def write_model(self, version, rng):
        self.version, self.model = version, str(self.root / f"{version}.json")
        Path(self.model).write_text(json.dumps({
            "weights": [rng.gauss(0, 1) for _ in range(30)], "bias": 0.1,
            "mean": [0.0] * 30, "scale": [1.0] * 30, "version": version}))

    def add(self, key, text):
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.queue.send(worker.event(key), self.now)

    def step(self, files=None, queue=None):
        queue = queue or worker.LocalQueue(self.queue, lambda: self.now)
        return worker.work_once(queue, files or self.files, self.model, self.version)

    def drain(self):
        while self.queue.messages:
            if not self.step():
                self.now += VISIBLE_AFTER       # wait until hidden messages come back

    def problems(self):
        return check(self.root, self.version)


@pytest.fixture
def setup(tmp_path):
    return Setup(tmp_path)


def test_every_row_once(setup):
    assert setup.problems()         # the check itself must be able to fail
    setup.drain()
    assert setup.problems() == [] and setup.queue.dead == []


def test_repeated_messages_change_nothing(setup):
    setup.drain()
    before = {p: p.read_bytes() for p in (setup.root / "out").rglob("*") if p.is_file()}
    for _ in range(5):
        setup.queue.send(worker.event("in/a.jsonl"), setup.now)
    setup.drain()
    after = {p: p.read_bytes() for p in (setup.root / "out").rglob("*") if p.is_file()}
    assert before == after and setup.problems() == []


def test_killed_before_the_write(setup):
    class DiesBeforeWrite(worker.Folder):
        def publish(self, path, key):
            raise Killed

    with pytest.raises(Killed):
        setup.step(files=DiesBeforeWrite(setup.root))
    assert not list((setup.root / "out").rglob("*.jsonl"))
    setup.drain()
    assert setup.problems() == []


def test_killed_between_write_and_delete(setup):
    class DiesBeforeDelete(worker.LocalQueue):
        def delete(self, receipt):
            raise Killed

    with pytest.raises(Killed):
        setup.step(queue=DiesBeforeDelete(setup.queue, lambda: setup.now))
    assert len(setup.queue.messages) == 3       # the work is done, the message is not gone
    setup.drain()
    assert setup.problems() == []


def test_bad_file_goes_to_the_dead_list(setup):
    setup.add("in/bad.jsonl", '{"id": "x", "row": [1, 2, 3]}\n')
    setup.drain()
    assert [worker.keys_in(body) for body in setup.queue.dead] == [["in/bad.jsonl"]]
    assert setup.problems() == []               # the good files did not suffer


def test_first_writer_wins(setup):
    out, late = "out/v1/a.jsonl", setup.root / "late.jsonl"
    setup.drain()
    first = (setup.root / out).read_bytes()
    late.write_text("a slow worker with an old result\n")
    assert setup.files.publish(late, out) is False
    assert (setup.root / out).read_bytes() == first


def test_new_model_writes_beside_the_old_results(setup):
    setup.drain()
    setup.write_model("v2", random.Random(1))
    for name in ("a", "b with space", "c"):
        setup.queue.send(worker.event(f"in/{name}.jsonl"), setup.now)
    setup.drain()
    assert setup.problems() == [] and check(setup.root, "v1") == []


def test_message_without_records(setup):
    assert worker.keys_in('{"Event": "s3:TestEvent"}') == []


BUCKET, QUEUE = "arn:aws:s3:::batch", "arn:aws:sqs:us-east-1:111122223333:batch-work"


@pytest.mark.parametrize("action, resource, allowed", [
    ("s3:GetObject", f"{BUCKET}/in/a.jsonl", True),
    ("s3:GetObject", f"{BUCKET}/models/model.json", True),
    ("s3:PutObject", f"{BUCKET}/out/v1/a.jsonl", True),
    ("sqs:ReceiveMessage", QUEUE, True),
    ("sqs:DeleteMessage", QUEUE, True),
    ("s3:GetObject", f"{BUCKET}/out/v1/a.jsonl", False),
    ("s3:GetObject", f"{BUCKET}/private/a.jsonl", False),
    ("s3:GetObject", "arn:aws:s3:::batch-other/in/a.jsonl", False),
    ("s3:PutObject", f"{BUCKET}/in/a.jsonl", False),            # would start a loop
    ("s3:PutObject", f"{BUCKET}/models/model.json", False),     # would change the model
    ("s3:DeleteObject", f"{BUCKET}/out/v1/a.jsonl", False),
    ("s3:ListBucket", BUCKET, False),
    ("sqs:SendMessage", QUEUE, False),
    ("sqs:ReceiveMessage", f"{QUEUE.replace('work', 'dead')}", False),
])
def test_worker_policy(action, resource, allowed):
    text = (HERE / "worker_policy.json.tftpl").read_text()
    policy = json.loads(string.Template(text).substitute(bucket_arn=BUCKET, queue_arn=QUEUE))
    assert (evaluate([policy], action, resource) == ALLOW) is allowed
