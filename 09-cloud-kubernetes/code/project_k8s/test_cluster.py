"""The pass mark of project 9.27 as tests. Not run on a cluster yet.

    python -m pytest code/project_k8s/test_cluster.py -v        about 15 minutes

Needs the kind cluster from the lesson, and pytest on this machine.
"""

import json
import re
import time

import pytest

import lab

RATE = 20  # requests per second: the stated load


@pytest.fixture(scope="session")
def trained():
    """Train v1 and v2 through the queue, stop v1 halfway, and write down what happens."""
    lab.kubectl("apply", "-f", str(lab.HERE / "base.yaml"))
    lab.reset_training()
    lab.train("v1", "v1", epochs=200, epoch_seconds=0.5)
    lab.train("v2", "v2", epochs=300, epoch_seconds=0.2)

    seen, stopped_after = [], None
    end = time.monotonic() + 600
    while time.monotonic() < end:
        seen.append((lab.job_status("v1"), lab.job_status("v2")))
        assert "failed" not in seen[-1]
        if seen[-1] == ("complete", "complete"):
            break
        if stopped_after is None and seen[-1][0] == "running":
            saved = re.findall(r"saved checkpoint at epoch (\d+)", logs("v1"))
            if saved and int(saved[-1]) >= 50:
                stopped_after = int(saved[-1])
                lab.kubectl("delete", "pod", "-l", "job-name=train-v1", "--wait=true")
        time.sleep(1)
    else:
        pytest.fail("training did not finish within 10 minutes")
    last_log = logs("v1")

    # The same training once more, without a stop.
    lab.train("twin", "v1", epochs=200)
    lab.wait_until(lambda: lab.finished("twin"), 300, "training of the twin")
    return {"seen": seen, "stopped_after": stopped_after, "log": last_log}


def logs(name):
    try:
        return lab.kubectl("logs", f"job/train-{name}")
    except RuntimeError:  # the pod is not there yet
        return ""


@pytest.fixture(scope="session")
def service(trained):
    lab.serve("v1")
    lab.serve("v2")
    lab.kubectl("apply", "-f", str(lab.HERE / "gateway.yaml"))
    lab.kubectl("wait", "gateway/front", "--for=condition=Programmed", "--timeout=180s")
    healthy()


@pytest.fixture(autouse=True)
def start_healthy(request):
    """Each serving test starts with v1 only, and with ready pods."""
    if "service" in request.fixturenames:
        request.getfixturevalue("service")
        lab.split(100, 0)
        healthy()


def healthy():
    lab.wait_until(lambda: len(lab.ready_pods("v1")) >= 2 and len(lab.ready_pods("v2")) >= 2, 180, "ready pods")


def replicas():
    return lab.get("deployment", "serve-v1")["spec"]["replicas"]


def test_quota_holds(trained):
    assert ("running", "running") not in trained["seen"]
    assert any(set(pair) == {"running", "waiting"} for pair in trained["seen"])


def test_training_resumes(trained):
    assert trained["stopped_after"] is not None
    resumed = re.search(r"resuming after epoch (\d+)", trained["log"])
    assert resumed and trained["stopped_after"] <= int(resumed[1]) < 200


def test_stop_changed_nothing(trained):
    stopped = json.loads((lab.SHARED / "v1" / "model.json").read_text())
    twin = json.loads((lab.SHARED / "twin" / "model.json").read_text())
    assert stopped == twin


def test_scales_up(service):
    with lab.load(RATE, 180) as result:
        seen = []
        for _ in range(16):
            seen.append(replicas())
            time.sleep(10)
    print("replicas every 10 s:", seen, result)
    assert max(seen) > 2


def test_rolling_update_loses_nothing(service):
    with lab.load(RATE, 180) as result:
        time.sleep(10)
        old = set(lab.ready_pods())
        lab.kubectl("rollout", "restart", "deployment/serve-v1")
        lab.kubectl("rollout", "status", "deployment/serve-v1", "--timeout=150s")
        assert not old & set(lab.ready_pods())
        time.sleep(12)  # the last old pod is still draining
    assert result["sent"] == RATE * 180
    assert result["lost"] == 0, result


def test_bad_image_gets_no_traffic(service):
    with lab.load(RATE, 90) as result:
        time.sleep(5)
        try:
            lab.kubectl("set", "image", "deployment/serve-v1", "model=model-service:missing")
            time.sleep(45)
            new = [
                pod["metadata"]["name"]
                for pod in lab.get("pods", "-l", "app=serve,version=v1")["items"]
                if pod["spec"]["containers"][0]["image"].endswith(":missing")
            ]
            assert new and not set(new) & set(lab.ready_pods())
        finally:
            lab.kubectl("rollout", "undo", "deployment/serve-v1")
    assert result["lost"] == 0, result


def test_deleted_pod_loses_nothing(service):
    with lab.load(RATE, 60) as result:
        time.sleep(10)
        lab.kubectl("delete", "pod", lab.ready_pods()[0], "--wait=false")
        time.sleep(30)
    assert result["lost"] == 0, result


def test_crash_is_short(service):
    with lab.load(RATE, 60) as result:
        time.sleep(10)
        lab.crash(lab.ready_pods()[0])
        time.sleep(30)
    print("crash:", result)
    # Some loss is allowed here, but the router must notice within 10 seconds.
    assert result["lost"] == 0 or result["lost_to"] - result["lost_from"] <= 10


def test_split_and_roll_back(service):
    lab.split(90, 10)
    with lab.load(RATE, 60) as result:
        pass
    # 1,200 requests at 10%: 120, and three standard deviations are 31.
    assert 89 <= result["versions"].get("v2", 0) <= 151, result
    lab.split(100, 0)
    with lab.load(RATE, 20) as result:
        pass
    assert set(result["versions"]) == {"v1"}
