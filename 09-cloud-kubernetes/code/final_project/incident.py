"""A bad hour on the kind cluster of the final project. Tried with toy objects and a toy server, never on a cluster.

    python incident.py check            the six faults on toy objects. Needs no cluster
    python incident.py calm             ten minutes of traffic without a fault: how often do your alarms ring?
    python incident.py plant --seed 5   traffic, and one thing breaks within five minutes
    python incident.py watch            in a second window: the signals every 10 seconds, and your alarms
    python incident.py mark noticed     write down a time: noticed, helped, understood, repaired
    python incident.py end              count the damage, name the fault, repair everything

THE ANSWERS ARE IN THIS FILE. If you read on, you lose the exercise.

Your alarms are in alarms.json, at most five. "for" counts reports of 10 seconds:
    [{"name": "requests fail", "signal": "failed", "above": 0.02, "for": 2}]
It needs `python local.py up`, and it talks to the cluster kind-ama only.
"""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

from predict import HIGH, LOW

import run  # isort: skip  # noqa: F401  it makes the folder of lab.py known
import lab  # isort: skip
from capacity_lab import budget, spent  # isort: skip

HERE = Path(__file__).resolve().parent
ALARMS, RECORD = HERE / "alarms.json", HERE / "incident.json"
SIGNALS = ("failed", "wrong", "p95", "ready", "waiting", "restarts")
MARKS = ("noticed", "helped", "understood", "repaired")
FAULTS = {
    "memory": "a release gives the container too little memory",
    "ready": "a release asks a path for readiness that does not exist",
    "policy": "a network policy shuts the gateway out",
    "model": "another model file lies under the name of version 1",
    "ceiling": "the autoscaler may not go above 2 pods while the load grows",
    "node": "a node takes no pods, and a release asks for more cores than the other node has left",
}

# Runs in a pod: 10 requests a second, after two minutes growing to 44. One line of JSON every 10 seconds.
TRAFFIC = '''
import http.client, json, math, os, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
HOST, BODY, ANSWER = os.environ["HOST"], os.environ["BODY"], float(os.environ["ANSWER"])
done, lock = [], threading.Lock()

def one(planned):
    state, connection = "ok", http.client.HTTPConnection(HOST, timeout=10)
    try:
        connection.request("POST", "/predict", BODY, {"Content-Type": "application/json"})
        response = connection.getresponse()
        text = response.read()
        if response.status != 200:
            state = f"status {response.status}"
        elif abs(json.loads(text)["predictions"][0] - ANSWER) > 1e-9:
            state = "wrong"
    except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
        state = type(error).__name__
    finally:
        connection.close()
    with lock:
        done.append((state, time.monotonic() - planned))

def report():
    while True:
        time.sleep(10)
        with lock:
            batch, done[:] = done[:], []
        states = Counter(state for state, _ in batch)
        waits = sorted(wait for state, wait in batch if state in ("ok", "wrong"))
        failed = len(batch) - len(waits)
        p95 = round(waits[math.ceil(0.95 * len(waits)) - 1], 3) if waits else 10.0
        print(json.dumps({"at": int(time.time()), "sent": len(batch), "failed": failed,
                          "wrong": states["wrong"], "p95": p95, "reasons": states}), flush=True)

threading.Thread(target=report, daemon=True).start()
start = planned = time.monotonic()
with ThreadPoolExecutor(max_workers=500) as pool:
    while planned - start < 3600:
        time.sleep(max(0, planned - time.monotonic()))
        pool.submit(one, planned)
        planned += 1 / (10 + 34 * min(1, max(0, planned - start - 120) / 300))
'''


def pick(seed):
    """Seeds 1 to 6 give six different faults."""
    names = list(FAULTS)
    random.Random("a bad hour").shuffle(names)
    return names[(seed - 1) % len(names)]


def change(name, cores):
    """What the fault changes: object -> patch. `cores` is what one node offers."""
    container = {"name": "model"}
    release = {"spec": {  # a careless release: all old pods go before one new pod is ready
        "strategy": {"rollingUpdate": {"maxSurge": 0, "maxUnavailable": "100%"}},
        "template": {"spec": {"containers": [container]}},
    }}  # fmt: skip
    if name == "memory":
        container["resources"] = {"requests": {"memory": "32Mi"}, "limits": {"memory": "32Mi"}}
    elif name == "ready":
        container["readinessProbe"] = {"httpGet": {"path": "/readyz", "port": 8080}}
    elif name == "node":
        container["resources"] = {"requests": {"cpu": f"{int(600 * cores)}m"}}
        return {"node": {"spec": {"unschedulable": True}}, "deployment": release}
    elif name == "ceiling":
        return {"hpa": {"spec": {"maxReplicas": LOW}}}
    elif name == "policy":
        spec = {"podSelector": {"matchLabels": {"app": "serve"}}, "policyTypes": ["Ingress"],
                "ingress": [{"from": [{"podSelector": {"matchLabels": {"role": "shop"}}}]}]}  # fmt: skip
        return {"policy": {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy",
                           "metadata": {"name": "serve-in", "namespace": "ama"}, "spec": spec}}  # fmt: skip
    elif name == "model":
        return {"file": {"version": "v1"}}
    else:
        raise ValueError(f"unknown fault: {name}")
    return {"deployment": release}


# ---------- the cluster

def node_shell(script):
    lab.run("docker", "exec", "ama-worker", "sh", "-c", script)


def break_it(name):
    cores = int(lab.get("node", "ama-worker")["status"]["allocatable"]["cpu"])
    for what, patch in change(name, cores).items():
        if what == "deployment":
            lab.kubectl("patch", "deployment", "serve-v1", "--type=strategic", "-p", json.dumps(patch))
        elif what == "hpa":
            lab.kubectl("patch", "hpa", "serve-v1", "--type=merge", "-p", json.dumps(patch))
        elif what == "node":
            lab.kubectl("cordon", "ama-worker2")
        elif what == "policy":
            lab.kubectl("apply", "-f", "-", text=json.dumps(patch))
        else:  # the file of version 2, which now calls itself version 1, and pods that load it
            node_shell('cp -p /shared/v1/model.json /shared/kept.json && '
                       """sed 's/"version": "v2"/"version": "v1"/' /shared/v2/model.json > /shared/v1/new && """
                       'mv /shared/v1/new /shared/v1/model.json')  # fmt: skip
            lab.kubectl("rollout", "restart", "deployment/serve-v1")


def restore():
    """Back to the state after `local.py up`, whatever happened. Built again and not patched back."""
    lab.kubectl("delete", "pod", "traffic", "--ignore-not-found", "--wait=true")
    lab.kubectl("delete", "networkpolicy", "serve-in", "--ignore-not-found")
    lab.kubectl("uncordon", "ama-worker2")
    node_shell("if [ -f /shared/kept.json ]; then mv /shared/kept.json /shared/v1/model.json; fi")
    lab.kubectl("delete", "deployment/serve-v1", "hpa/serve-v1", "--ignore-not-found", "--wait=true")
    lab.serve("v1")
    lab.wait_until(lambda: len(lab.ready_pods()) >= LOW, 180, "ready pods")


def start_traffic():
    model = json.loads((lab.SHARED / "v1" / "model.json").read_text(encoding="utf-8"))
    env = {  # one known row: at the mean, only the bias is left
        "HOST": "front.envoy-gateway-system.svc.cluster.local",
        "BODY": json.dumps({"rows": [model["mean"]]}),
        "ANSWER": repr(1 / (1 + math.exp(-model["bias"]))),
    }
    container = {
        "name": "traffic", "image": "model-service:1.0.0", "imagePullPolicy": "Never", "command": ["python", "-c", TRAFFIC],
        "env": [{"name": name, "value": value} for name, value in env.items()],
        "resources": {"requests": {"cpu": "200m", "memory": "128Mi"}},
    }  # fmt: skip
    spec = {"restartPolicy": "Never", "automountServiceAccountToken": False, "containers": [container]}
    pod = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": "traffic", "labels": {"app": "traffic"}}, "spec": spec}
    lab.kubectl("apply", "-f", "-", text=json.dumps(pod))
    lab.wait_until(reports, 90, "the first report of the traffic")


def reports(last=None):
    try:
        return [json.loads(line) for line in lab.kubectl("logs", "traffic", *([f"--tail={last}"] if last else [])).splitlines()]
    except RuntimeError:  # no pod yet
        return []


# ---------- signals and alarms

def signals(report, pods):
    """One report and the list of pods, as six numbers. failed and wrong are shares of the requests."""
    status = [pod["status"].get("containerStatuses", [{}])[0] for pod in pods if "deletionTimestamp" not in pod["metadata"]]
    ready = sum(bool(s.get("ready")) for s in status)
    sent = max(report["sent"], 1)
    return {
        "at": report["at"], "failed": report["failed"] / sent, "wrong": report["wrong"] / sent, "p95": report["p95"],
        "ready": ready, "waiting": len(status) - ready, "restarts": sum(s.get("restartCount", 0) for s in status),
    }  # fmt: skip


def read_alarms():
    alarms = json.loads(ALARMS.read_text(encoding="utf-8")) if ALARMS.exists() else []
    if not 1 <= len(alarms) <= 5:
        raise SystemExit("write 1 to 5 alarms into alarms.json first; `python incident.py --help` shows the form")
    for alarm in alarms:
        if alarm["signal"] not in SIGNALS or ("above" in alarm) == ("below" in alarm) or alarm["for"] < 1:
            raise SystemExit(f"this alarm needs a signal of {SIGNALS}, one of above and below, and for: {alarm}")
    return alarms


def ringing(alarms, history):
    """Names of the alarms whose condition held in each of the last `for` reports."""
    names = set()
    for alarm in alarms:
        values = [entry[alarm["signal"]] for entry in history[-alarm["for"]:]]
        hits = [value > alarm["above"] if "above" in alarm else value < alarm["below"] for value in values]
        if len(hits) == alarm["for"] and all(hits):
            names.add(alarm["name"])
    return names


def watch(seconds=math.inf):
    """Show each new report. Return how often an alarm began to ring."""
    alarms, history, before, count = read_alarms(), [], set(), 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        latest = reports(last=1)
        if latest and (not history or latest[0]["at"] != history[-1]["at"]):
            history.append(signals(latest[0], lab.get("pods", "-l", "app=serve,version=v1")["items"]))
            now = ringing(alarms, history)
            clock = time.strftime("%H:%M:%S", time.localtime(latest[0]["at"]))
            numbers = "  ".join(f"{name} {history[-1][name]:.3g}" for name in SIGNALS)
            print(clock, numbers, *(f"ALARM: {name}" for name in sorted(now - before)), flush=True)
            count, before = count + len(now - before), now
        time.sleep(2)
    return count


def calm():
    read_alarms()
    restore()
    start_traffic()
    count = watch(600)
    lab.kubectl("delete", "pod", "traffic")
    print(f"{count} alarms in ten calm minutes." + (" More than one: change the rules." if count > 1 else ""))


# ---------- the exercise

def records():
    return json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else []


def save(record, new=False):
    """incident.json is a list, one entry for each incident. Change the last one, or add one."""
    kept = records() if new else records()[:-1]
    RECORD.write_text(json.dumps([*kept, record], indent=2), encoding="utf-8")


def open_record():
    record = (records() or [{}])[-1]
    if "broken" not in record or "ended" in record:
        raise SystemExit("nothing is broken now")
    return record


def plant(seed):
    read_alarms()
    restore()
    start_traffic()
    save({"seed": seed}, new=True)
    print("Traffic runs. Start `python incident.py watch` in a second window. One thing will break within five minutes.", flush=True)
    wait = random.Random(seed).uniform(60, 240)
    time.sleep(wait)
    save({"seed": seed, "broken": int(time.time())})
    break_it(pick(seed))
    time.sleep(300 - wait)  # so that the end of this command gives nothing away
    print("The five minutes are over. The clock has been running since the fault.")


def mark(word):
    save(open_record() | {word: int(time.time())})


def damage(record, lines):
    """Requests that failed or got a wrong answer after the fault, and the share of the monthly budget that failed."""
    after = [line for line in lines if line["at"] > record["broken"]]
    failed = sum(line["failed"] for line in after)
    allowed = budget(0.999, 20, 176 / 24)  # 20 a second in 176 hours a month
    return {
        "sent": sum(line["sent"] for line in after), "failed": failed, "wrong": sum(line["wrong"] for line in after),
        "share_of_budget": round(spent({"incident": failed}, allowed)["total"], 3),
        "served_at_the_end": len(after) >= 3 and not any(line["failed"] or line["wrong"] for line in after[-3:]),
    }  # fmt: skip


def end():
    record = open_record()
    record |= {"ended": int(time.time()), **damage(record, reports())}
    save(record)
    for word in MARKS:
        minutes = f"{(record[word] - record['broken']) / 60:.1f} minutes after the fault" if word in record else "not written down"
        print(f"{word:12}{minutes}")
    print(json.dumps({name: record[name] for name in ("sent", "failed", "wrong", "share_of_budget", "served_at_the_end")}, indent=2))
    print("The fault:", FAULTS[pick(record["seed"])], "\nNow everything is built again.", flush=True)
    restore()


# ---------- toy check

def merge(old, patch):
    """A strategic merge, small: dictionaries join, and lists of named things join by name."""
    if isinstance(old, dict) and isinstance(patch, dict):
        return old | {key: merge(old.get(key), value) for key, value in patch.items()}
    if isinstance(old, list) and all("name" in item for item in patch):
        new = {item["name"]: item for item in patch}
        return [merge(item, new[item["name"]]) if item["name"] in new else item for item in old]
    return copy.deepcopy(patch)


def check():
    assert sorted(pick(seed) for seed in range(1, 7)) == sorted(FAULTS)
    healthy = {
        "deployment": {"spec": {
            "strategy": {"rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0}},
            "template": {"spec": {"containers": [{
                "name": "model", "image": "model-service:1.0.0",
                "resources": {"requests": {"cpu": "500m", "memory": "256Mi"}, "limits": {"memory": "512Mi"}},
                "readinessProbe": {"httpGet": {"path": "/ready", "port": 8080}, "periodSeconds": 2},
            }]}},
        }},
        "hpa": {"spec": {"minReplicas": LOW, "maxReplicas": HIGH}}, "node": {"spec": {}}, "policy": None, "file": {"version": "v1"},
    }  # fmt: skip
    after = {name: merge(healthy, change(name, 4)) for name in FAULTS}
    main = {name: state["deployment"]["spec"]["template"]["spec"]["containers"][0] for name, state in after.items()}
    assert all(container["image"] == "model-service:1.0.0" for container in main.values())
    assert main["memory"]["resources"] == {"requests": {"cpu": "500m", "memory": "32Mi"}, "limits": {"memory": "32Mi"}}
    assert main["ready"]["readinessProbe"] == {"httpGet": {"path": "/readyz", "port": 8080}, "periodSeconds": 2}
    assert main["node"]["resources"]["requests"]["cpu"] == "2400m" and after["node"]["node"]["spec"]["unschedulable"]
    assert after["ceiling"]["hpa"]["spec"] == {"minReplicas": LOW, "maxReplicas": LOW}
    assert after["policy"]["policy"]["spec"]["podSelector"]["matchLabels"] == {"app": "serve"}
    assert after["model"] == healthy  # nothing to see in any object: only the answers differ
    rule = [{"name": "slow", "signal": "p95", "above": 1, "for": 2}]
    assert ringing(rule, [{"p95": 2}]) == set() and ringing(rule, [{"p95": 2}, {"p95": 3}]) == {"slow"}
    line = {"at": 11, "sent": 9600, "failed": 9600, "wrong": 0}
    assert damage({"broken": 10}, [line])["share_of_budget"] == 0.758  # the sum of the lesson
    print("the six faults, the alarms and the budget hold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for function in (check, calm, watch, end):
        commands.add_parser(function.__name__)
    commands.add_parser("plant").add_argument("--seed", type=int, required=True)
    commands.add_parser("mark").add_argument("word", choices=MARKS)
    args = parser.parse_args()
    if args.command == "plant":
        plant(args.seed)
    elif args.command == "mark":
        mark(args.word)
    else:
        {"check": check, "calm": calm, "watch": watch, "end": end}[args.command]()
