"""The free path of the final project. Only its sums were tried: no container and no cluster was started yet.

    python local.py check           the sums. Needs no Docker
    python local.py up              image, kind cluster, training, version 1 with 2 to 6 pods
    python gate.py --idle 60       way 1, in a second window
    python local.py same            the same 50 rows to both ways and to predict() here
    python local.py access          what may the pods and the reader of the bucket do?
    python local.py load            20 requests per second for 5 minutes, to each way
    python local.py replace         the same load while a copy and pods are taken away
    python local.py idle            wait for zero copies and 2 pods, then time the first request
    python local.py units           the units of the last load, as dollars a month
    python local.py down            delete everything, then list what is left

It costs nothing. Needs docker, kind and kubectl, and numpy for "same".
"""

import argparse
import json
import math
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from predict import HOURS_PER_MONTH, LOW, gke_bill, monthly_cost, run_bill  # before "run": see its sys.path

from gate import ADDRESS as GATE  # isort: skip
from gate import IMAGE, JSON, LABEL, USAGE, stop_copy, write  # isort: skip
from run import CODE, RATE, SECONDS, ask, fifty_rows, largest_gap, tunnel  # isort: skip
import lab  # isort: skip
from iam_lab import evaluate  # isort: skip
from load import run as send  # isort: skip

GITHUB = "https://github.com"
ADDONS = [  # the versions of project 9.27
    (f"{GITHUB}/kubernetes-sigs/kueue/releases/download/v0.21.2/manifests.yaml", "kueue-system", "kueue-controller-manager"),
    (f"{GITHUB}/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml", "kube-system", "metrics-server"),
    (f"{GITHUB}/envoyproxy/gateway/releases/download/v1.10.1/install.yaml", "envoy-gateway-system", "envoy-gateway"),
]
READER = {"Statement": [{"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::ml-data/models/*"}]}


def gate_status():
    try:
        with urllib.request.urlopen(f"http://{GATE}/", timeout=5) as answer:
            return json.load(answer)
    except OSError:
        raise SystemExit("the gate does not answer: run `python gate.py` in a second window") from None


def up():
    if "ama" not in lab.run("kind", "get", "clusters").split():
        lab.SHARED.mkdir(exist_ok=True)
        subprocess.run(["kind", "create", "cluster", "--config", "cluster.yaml"], cwd=lab.HERE, check=True)
        kube = ("kubectl", "--context", "kind-ama")
        for url, _, _ in ADDONS:
            lab.run(*kube, "apply", "--server-side", "-f", url)
        flag = [{"op": "add", "path": "/spec/template/spec/containers/0/args/-", "value": "--kubelet-insecure-tls"}]
        lab.run(*kube, "-n", "kube-system", "patch", "deployment", "metrics-server", "--type=json", "-p", json.dumps(flag))
        for _, namespace, name in ADDONS:
            lab.run(*kube, "-n", namespace, "wait", f"deployment/{name}", "--for=condition=Available", "--timeout=5m")
    subprocess.run(["docker", "build", "-t", IMAGE, str(CODE / "model_service")], check=True)
    lab.run("kind", "load", "docker-image", IMAGE, "--name", "ama")
    lab.kubectl("delete", "deployment,hpa", "--all")  # from an earlier `up`: version 2 stands at zero there
    lab.up()
    lab.kubectl("scale", "deployment/serve-v2", "--replicas=0")  # we compare version 1 only
    print("Way 2 runs. Now start way 1 in a second window: python gate.py --idle 60")


def same():
    from model import load as read_model
    from model import predict

    model = read_model(str(lab.SHARED / "v1" / "model.json"))
    rows = fifty_rows(model)
    body, here = json.dumps({"rows": rows}), predict(model, rows)
    first = ask(f"http://{GATE}", body, JSON)
    with tunnel("kind-ama", "ama", "service/serve-v1") as url:
        second = ask(url, body, JSON)
    gaps = {"gate and here": largest_gap(first, here), "kind and here": largest_gap(second, here), "both": largest_gap(first, second)}
    print(json.dumps(gaps, indent=2))
    if max(gaps.values()) > 1e-9:
        raise SystemExit("the predictions differ")


def access():
    robot = "--as=system:serviceaccount:ama:default"
    for verb, what in (("get", "secrets"), ("list", "pods"), ("create", "pods"), ("delete", "deployments")):
        question = ["kubectl", "--context", "kind-ama", "-n", "ama", "auth", "can-i", verb, what, robot]
        answer = subprocess.run(question, capture_output=True, text=True, check=False)
        print("pod:   ", verb, what, "->", answer.stdout.strip() or answer.stderr.strip())
    for action, path in (("GetObject", "ml-data/models/v1/model.json"), ("GetObject", "ml-data/train/a.csv"),
                         ("PutObject", "ml-data/models/v1/model.json"), ("GetObject", "other/models/v1/model.json")):  # fmt: skip
        print("reader:", action, path, "->", evaluate([READER], f"s3:{action}", f"arn:aws:s3:::{path}"))


def load_gate(during=None):
    ask(f"http://{GATE}", json.dumps({"rows": [[0.0] * 30]}), JSON)  # the cold start is measured by "idle"
    before = gate_status()
    with ThreadPoolExecutor(max_workers=1) as pool:
        traffic = pool.submit(send, GATE, RATE, SECONDS)
        if during:
            time.sleep(100)
            during()
        result = traffic.result()
    after = gate_status()
    return result, {name: after[name] - before[name] for name in ("alive", "busy", "requests")}


def load_cluster(during=None):
    pods = []
    with lab.load(RATE, SECONDS) as result:
        for step in range(SECONDS // 10 - 5):  # the traffic must outlast this loop
            time.sleep(10)
            pods.append(len(lab.ready_pods()))
            if during and step in (9, 15):
                during()
    return result, pods


def load_both():
    first, units = load_gate()
    print("gate", json.dumps(first | units, indent=2), flush=True)
    second, pods = load_cluster()
    print("kind", json.dumps(second | {"pods every 10 s": pods}, indent=2))
    write({"load": SECONDS, **units, "pods": pods[-1]})


def replace():
    def stop_one():
        stop_copy(lab.run("docker", "ps", "-q", "--filter", f"label={LABEL}").split()[0])

    def delete_one():
        lab.kubectl("delete", "pod", lab.ready_pods()[0], "--wait=false")

    lost = 0
    for name, test, harm in (("gate", load_gate, stop_one), ("kind", load_cluster, delete_one)):
        result, _ = test(harm)
        lost += result["lost"]
        print(name, json.dumps(result, indent=2), flush=True)
    if lost:
        raise SystemExit("requests were lost")


def idle():
    start = time.monotonic()
    lab.wait_until(lambda: gate_status()["copies"] == 0, 900, "zero copies")
    print(f"zero copies after {time.monotonic() - start:.0f} s")
    lab.wait_until(lambda: len(lab.ready_pods()) == LOW, 900, f"{LOW} pods")
    print(f"{LOW} pods after {time.monotonic() - start:.0f} s")
    for name in ("first", "second"):
        start = time.monotonic()
        ask(f"http://{GATE}", json.dumps({"rows": [[0.0] * 30]}), JSON)
        print(f"{name} request: {time.monotonic() - start:.2f} s")


def dollars(entry, busy_hours):
    """Put the units of one load into the formulas of the lesson. Return (way 1, way 2 with fee, hours at the flip)."""
    hour = 3600 / entry["load"]
    one = monthly_cost(run_bill(entry["busy"] * hour, entry["requests"] * hour))["total"]  # one busy hour
    fee = monthly_cost(gke_bill(0))["total"]
    pod = monthly_cost(gke_bill(1))["total"] - fee  # one pod for one hour
    pod_hours = entry["pods"] * busy_hours + LOW * (HOURS_PER_MONTH - busy_hours)
    slope = one - (entry["pods"] - LOW) * pod
    flip = LOW * HOURS_PER_MONTH * pod / slope if slope > 0 else math.inf
    return one * busy_hours, fee + pod_hours * pod, flip


def units(busy_hours):
    lines = USAGE.read_text(encoding="utf-8").splitlines() if USAGE.exists() else []
    loads = [entry for entry in map(json.loads, lines) if "load" in entry]
    if not loads:
        raise SystemExit("no load yet: run `python local.py load`")
    print("units", json.dumps(loads[-1]))
    first, second, flip = dollars(loads[-1], busy_hours)
    print(f"way 1, paid per request  ${first:.2f} a month\nway 2, cluster with fee  ${second:.2f} a month")
    print(f"they are equal at {flip:.0f} busy hours, without the fee (a month has {HOURS_PER_MONTH})")


def down():
    copies = lab.run("docker", "ps", "-aq", "--filter", f"label={LABEL}").split()
    if copies:
        lab.run("docker", "rm", "-f", *copies)
    if "ama" in lab.run("kind", "get", "clusters").split():
        lab.run("docker", "exec", "ama-worker", "sh", "-c", "rm -rf /shared/*")  # the node owns the files
        lab.run("kind", "delete", "cluster", "--name", "ama")
    shutil.rmtree(lab.SHARED, ignore_errors=True)
    print("Left. No line may name ama:")
    subprocess.run(["kind", "get", "clusters"], check=True)
    subprocess.run(["docker", "ps", "-a", "--filter", "name=ama", "--format", "{{.Names}}"], check=True)


def check():
    """The sums of the lesson, from the units that the prediction expects."""
    first, second, flip = dollars({"load": 300, "busy": 600, "requests": 6000, "pods": 4}, 176)
    assert (round(first, 2), round(second, 2), round(flip)) == (37.07, 127.46, 292)
    print("the sums hold")


if __name__ == "__main__":
    commands = {f.__name__: f for f in (check, up, same, access, replace, idle, units, down)} | {"load": load_both}
    parser = argparse.ArgumentParser(description="The free path of the final project.")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--busy-hours", type=float, default=176, help="units: busy hours per month")
    args = parser.parse_args()
    commands[args.command](*([args.busy_hours] if args.command == "units" else []))
