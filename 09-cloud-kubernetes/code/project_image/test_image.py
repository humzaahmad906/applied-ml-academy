"""Tests for the shipped image. Not run on a real image yet.

    export IMAGE=localhost:5001/model-service@sha256:...
    python -m pytest test_image.py -v

Needs Docker, numpy and pytest on this machine.
"""

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from ship import compose, docker, request, wait_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_service"))
from model import FEATURES, load, predict  # noqa: E402

IMAGE = os.environ.get("IMAGE", "")
ROW = [0.0] * FEATURES


def write_model(folder):
    """A made-up model with a fixed seed. These tests are about the image, not the accuracy."""
    rng = np.random.default_rng(7)
    model = {
        "weights": rng.normal(size=FEATURES).tolist(),
        "bias": 0.3,
        "mean": rng.normal(size=FEATURES).tolist(),
        "scale": rng.uniform(0.5, 2, size=FEATURES).tolist(),
        "version": "test",
    }
    path = folder / "model.json"
    path.write_text(json.dumps(model))
    path.chmod(0o644)
    return path


def open_folder(folder):
    folder.chmod(0o755)  # pytest makes private folders; user 10001 must be able to look inside
    return folder


@contextmanager
def service(folder, **settings):
    try:
        compose("up", "-d", MODEL_DIR=str(folder), **settings)
        yield
    finally:
        compose("down", MODEL_DIR=str(folder))


@pytest.fixture(scope="class")
def running(tmp_path_factory):
    folder = open_folder(tmp_path_factory.mktemp("model"))
    path = write_model(folder)
    with service(folder):
        wait_for("/ready", 200)
        yield path


def test_name_is_a_digest():
    assert "@sha256:" in IMAGE


def test_user_is_not_root():
    assert docker("run", "--rm", IMAGE, "id", "-u") == "10001"


def test_no_model_inside():
    assert docker("run", "--rm", IMAGE, "ls", "-A", "/model") == ""


def test_starts_without_network(tmp_path):
    write_model(open_folder(tmp_path))
    name = "image-test-offline"
    ask = "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8080/ready').status)"
    docker("run", "-d", "--name", name, "--network", "none", "-v", f"{tmp_path}:/model:ro", IMAGE)
    try:
        for attempt in range(30):
            try:
                assert docker("exec", name, "python", "-c", ask) == "200"
                return
            except RuntimeError:
                time.sleep(1)
        pytest.fail("not ready after 30 tries")
    finally:
        docker("rm", "-f", name)


def test_ready_only_when_loaded(tmp_path):
    with service(open_folder(tmp_path)):
        wait_for("/live", 200)
        assert request("/ready")[0] == 503
        assert request("/predict", json.dumps({"rows": [ROW]}))[0] == 503
        write_model(tmp_path)
        wait_for("/ready", 200)


class TestRunning:
    """These share one container, which is removed after the last of them."""

    def test_same_predictions(self, running):
        rows = np.random.default_rng(11).normal(size=(50, FEATURES)).tolist()
        status, answer = request("/predict", json.dumps({"rows": rows}))
        assert status == 200
        assert answer["version"] == "test"
        assert answer["predictions"] == pytest.approx(predict(load(running), rows), abs=1e-9)

    @pytest.mark.parametrize(
        "body",
        [
            "not json",
            "{}",
            json.dumps({"rows": []}),
            json.dumps({"rows": [ROW[:-1]]}),
            json.dumps({"rows": [["word"] + ROW[1:]]}),
            json.dumps({"rows": [[float("nan")] + ROW[1:]]}),
            json.dumps({"rows": [ROW] * 1001}),
        ],
        ids=["not json", "no rows", "empty", "29 numbers", "text", "nan", "too many"],
    )
    def test_wrong_input_is_422(self, running, body):
        assert request("/predict", body)[0] == 422
        assert request("/ready")[0] == 200


def test_stop_finishes_the_request(tmp_path):
    write_model(open_folder(tmp_path))
    with service(tmp_path, WAIT_MS="2000", DRAIN_SECONDS="1"):
        wait_for("/ready", 200)
        container = compose("ps", "-q", MODEL_DIR=str(tmp_path))
        answers = []
        slow = threading.Thread(
            target=lambda: answers.append(request("/predict", json.dumps({"rows": [ROW]})))
        )
        slow.start()
        time.sleep(0.5)
        begin = time.monotonic()
        docker("stop", "-t", "10", container)
        took = time.monotonic() - begin
        slow.join()
        assert answers[0][0] == 200
        assert took < 9  # at 10 seconds it would have been killed
        # 143 is 128 + 15, "ended by SIGTERM". 137 would mean "killed".
        assert docker("inspect", "--format", "{{.State.ExitCode}}", container) in ("0", "143")


def test_batch_gives_the_same_answers(tmp_path):
    path = write_model(open_folder(tmp_path))
    rows = np.random.default_rng(13).normal(size=(5, FEATURES)).tolist()
    lines = [json.dumps({"id": str(i), "row": row}) for i, row in enumerate(rows)]
    (tmp_path / "in.jsonl").write_text("\n".join(lines) + "\n")
    owner = f"{os.getuid()}:{os.getgid()}"
    docker(
        "run", "--rm", "--user", owner, "-v", f"{tmp_path}:/model", IMAGE,
        "python", "batch.py", "/model/in.jsonl", "/model/out.jsonl",
    )  # fmt: skip
    results = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [item["id"] for item in results] == [str(i) for i in range(5)]
    assert [item["prediction"] for item in results] == pytest.approx(predict(load(path), rows), abs=1e-9)
