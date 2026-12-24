"""Lab for lesson 9.26. The toy part was checked on its ten snapshots. The commands for a cluster have not been run.

    python code/fault_lab.py                              diagnose nine faults and a healthy service
    python code/fault_lab.py play --seed 1                only the alarm
    python code/fault_lab.py play --seed 1 --show pods    one look, one minute
    python code/fault_lab.py play --seed 1 --answer port  end the game

On a kind cluster that holds the image model-service:v1:
    python code/fault_lab.py plant --seed 1     start the service with one thing wrong, in the namespace "fault"
    python code/fault_lab.py check              does the service answer now?
    python code/fault_lab.py read               let diagnose() read the real cluster
    python code/fault_lab.py answer --seed 1    name the planted fault
    python code/fault_lab.py clean              delete the namespace

diagnose() reads policies with pod labels and numbered ports only, and expects one Service per namespace.
"""

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

FAULTS = {
    "node": "no node fits",
    "image": "the image cannot be pulled",
    "program": "the program ends",
    "memory": "too much memory",
    "ready": "the pods run and are not ready",
    "selector": "the Service selects nothing",
    "port": "wrong target port",
    "policy": "a network policy shuts the caller out",
    "quota": "the quota is used up",
}
VIEWS = ("pods", "describe", "logs", "events", "replicaset", "service", "endpoints", "policy", "call")
GAME = Path("data/fault_game.json")
NAMESPACE = "fault"
IMAGE = "model-service:v1"
PULL = ("ErrImagePull", "ImagePullBackOff")


def pick(seed, part):
    """Seeds 1 to 9 give nine different faults, in another order for each part."""
    names = list(FAULTS)
    random.Random(part).shuffle(names)
    return names[(seed - 1) % len(names)]


def backoff(restarts):
    """Seconds that Kubernetes waits before each of the next tries, after a first restart at once."""
    return [min(10 * 2**i, 300) for i in range(restarts)]


# ---------- toy snapshots: the form of the Kubernetes API, only the fields that we read

def toy_pod(name, labels, owner=None):
    return {
        "metadata": {"name": name, "labels": labels, "ownerReferences": [{"kind": "ReplicaSet", "name": owner}] if owner else []},
        "spec": {"nodeName": "worker", "containers": [{"name": "main", "readinessProbe": {"httpGet": {"path": "/ready", "port": 8080}}}]},
        "status": {
            "phase": "Running",
            "containerStatuses": [{"ready": True, "restartCount": 0, "state": {"running": {}}, "lastState": {}}],
        },
    }


def toy_event(kind, name, reason, message):
    return {"involvedObject": {"kind": kind, "name": name}, "reason": reason, "message": message}


def address(name, ready):
    return {"addresses": [f"10.244.1.{ord(name[-1])}"], "conditions": {"ready": ready}, "targetRef": {"name": name}}


PODS = ("model-5d9f-a", "model-5d9f-b")
HEALTHY = {
    "pods": [toy_pod("front", {"role": "shop"})] + [toy_pod(name, {"app": "model"}, "model-5d9f") for name in PODS],
    "replicasets": [{"metadata": {"name": "model-5d9f"}, "spec": {"replicas": 2}, "status": {"replicas": 2}}],
    "services": [{"metadata": {"name": "model"}, "spec": {"selector": {"app": "model"}, "ports": [{"port": 80, "targetPort": 8080}]}}],
    "endpointslices": [{"endpoints": [address(name, True) for name in PODS], "ports": [{"port": 8080}]}],
    "events": [],
    "policies": [{
        "metadata": {"name": "model-in"},
        "spec": {
            "podSelector": {"matchLabels": {"app": "model"}},
            "policyTypes": ["Ingress"],
            "ingress": [{"from": [{"podSelector": {"matchLabels": {"role": "shop"}}}]}],
        },
    }],
    "logs": {},
}


def faulty(name):
    """A copy of HEALTHY with one fault, and everything that follows from it."""
    snapshot = copy.deepcopy(HEALTHY)
    if name == "healthy":
        return snapshot
    if name not in FAULTS:
        raise ValueError(f"unknown fault: {name}")
    pods, slice_ = snapshot["pods"][1:], snapshot["endpointslices"][0]
    if name == "port":
        snapshot["services"][0]["spec"]["ports"][0]["targetPort"] = 8000
        slice_["ports"][0]["port"] = 8000
        return snapshot
    if name == "policy":
        rule = snapshot["policies"][0]["spec"]["ingress"][0]
        rule["from"][0]["podSelector"]["matchLabels"] = {"role": "web"}
        return snapshot
    if name == "selector":
        snapshot["services"][0]["spec"]["selector"] = {"app": "shop"}
        slice_["endpoints"] = []
        return snapshot
    if name == "quota":
        snapshot["pods"], slice_["endpoints"] = snapshot["pods"][:1], []
        snapshot["replicasets"][0]["status"]["replicas"] = 0
        snapshot["events"] = [toy_event(
            "ReplicaSet", "model-5d9f", "FailedCreate",
            'Error creating: pods "model-5d9f-" is forbidden: exceeded quota: team, requested: pods=1, used: pods=1, limited: pods=1',
        )]
        return snapshot

    slice_["endpoints"] = [address(pod, False) for pod in PODS]
    for pod in pods:
        title, status = pod["metadata"]["name"], pod["status"]["containerStatuses"][0]
        status["ready"] = False
        if name == "node":
            del pod["spec"]["nodeName"]
            pod["status"] = {"phase": "Pending"}
            slice_["endpoints"] = []
            text = ("FailedScheduling", "0/3 nodes are available: 1 node had an untolerated taint, 2 Insufficient cpu.")
        elif name == "image":
            pod["status"]["phase"] = "Pending"
            message = 'Back-off pulling image "model-service:v9": not found'
            status["state"] = {"waiting": {"reason": "ImagePullBackOff", "message": message}}
            text = ("Failed", message)
        elif name == "ready":
            snapshot["logs"][title] = "WARNING model not loaded, trying again: No such file or directory: '/model/missing.json'"
            text = ("Unhealthy", "Readiness probe failed: HTTP probe failed with statuscode: 503")
        else:
            last = {"reason": "OOMKilled", "exitCode": 137} if name == "memory" else {"reason": "Error", "exitCode": 2}
            status.update(restartCount=6, state={"waiting": {"reason": "CrashLoopBackOff"}}, lastState={"terminated": last})
            if name == "program":
                snapshot["logs"][title] = "python: can't open file '/app/server.py': No such file or directory"
            text = ("BackOff", "Back-off restarting failed container main")
        snapshot["events"].append(toy_event("Pod", title, *text))
    return snapshot


# ---------- diagnose: four questions, each answer with its proof

def matches(selector, labels):
    return all(labels.get(key) == value for key, value in selector.items())


def event_of(snapshot, name, *reasons):
    for event in reversed(snapshot["events"]):
        if event["involvedObject"]["name"] == name and event["reason"] in reasons:
            return event["message"]
    return None


def after_the_list(snapshot, pods):
    """The list has ready addresses. Is the port wrong, or does a policy shut the caller out?"""
    port = snapshot["endpointslices"][0]["ports"][0]["port"]
    probe = pods[0]["spec"]["containers"][0]["readinessProbe"]["httpGet"]["port"]
    if port != probe:
        return "port", f"the list sends to port {port}, and the passing readiness check asks port {probe}", "kubectl describe service model"

    callers = [pod["metadata"]["labels"] for pod in snapshot["pods"] if pod["metadata"]["name"] == "front"]
    rules, chosen = [], []
    for policy in snapshot["policies"]:
        spec = policy["spec"]
        if "Ingress" in spec["policyTypes"] and matches(spec["podSelector"].get("matchLabels", {}), pods[0]["metadata"]["labels"]):
            chosen.append(policy["metadata"]["name"])
            rules += spec.get("ingress", [])

    def lets_in(rule, caller):
        who = [peer["podSelector"].get("matchLabels", {}) for peer in rule.get("from", []) if "podSelector" in peer]
        ports = [entry["port"] for entry in rule.get("ports", [])]
        return (not rule.get("from") or any(matches(w, caller) for w in who)) and (not ports or port in ports)

    for caller in callers:
        if chosen and not any(lets_in(rule, caller) for rule in rules):
            return "policy", f"{', '.join(chosen)} selects the pods, and no rule lets {caller} in", f"kubectl describe networkpolicy {chosen[0]}"
    return None


def no_pods(snapshot):
    """The ReplicaSet wants pods and there are none. Only its own events say why."""
    for owner in snapshot["replicasets"]:
        name = owner["metadata"]["name"]
        message = event_of(snapshot, name, "FailedCreate")
        if message and "exceeded quota" in message:
            return "quota", message, "kubectl describe resourcequota"
    return "unknown", "no pods, and no event about a quota", "kubectl describe replicaset"


def inside_the_pod(snapshot, pod):
    """One pod that is not ready: where did it stop?"""
    name = pod["metadata"]["name"]
    if "nodeName" not in pod["spec"]:
        return "node", event_of(snapshot, name, "FailedScheduling") or "the pod has no node", f"kubectl describe pod {name}"
    status = pod["status"].get("containerStatuses", [{}])[0]
    state = status.get("state", {})
    if state.get("waiting", {}).get("reason") in PULL:
        return "image", state["waiting"].get("message") or state["waiting"]["reason"], f"kubectl describe pod {name}"
    ended = state.get("terminated") or status.get("lastState", {}).get("terminated")
    if ended:
        proof = f"last state {ended['reason']}, exit code {ended['exitCode']}"
        if ended["reason"] == "OOMKilled":
            return "memory", proof, f"kubectl describe pod {name}"
        return "program", proof, f"kubectl logs {name} --previous"
    if "running" in state and not status["ready"]:
        return "ready", event_of(snapshot, name, "Unhealthy") or "running, and not ready", f"kubectl logs {name}"
    return None


def diagnose(snapshot):
    """Return (fault, proof, next command). "unknown" is an honest answer."""
    owners = {r["metadata"]["name"] for r in snapshot["replicasets"] if r["spec"]["replicas"]}
    wanted = sum(r["spec"]["replicas"] for r in snapshot["replicasets"])
    pods = [
        pod for pod in snapshot["pods"]
        if "deletionTimestamp" not in pod["metadata"]
        and any(owner["name"] in owners for owner in pod["metadata"].get("ownerReferences", []))
    ]
    listed = [e for s in snapshot["endpointslices"] for e in s.get("endpoints") or [] if e["conditions"].get("ready", True)]

    if listed and pods:                                            # 1. are there ready addresses?
        found = after_the_list(snapshot, pods)
        if found:
            return found
        if len(listed) >= wanted:
            return "healthy", f"{len(listed)} of {wanted} addresses are ready, and nothing stands in the way", None
    if not pods:                                                   # 2. are there pods?
        return no_pods(snapshot)
    for pod in pods:                                               # 3. what stopped a pod?
        found = inside_the_pod(snapshot, pod)
        if found:
            return found
    selector = snapshot["services"][0]["spec"]["selector"]         # 4. ready, and not on the list
    labels = pods[0]["metadata"]["labels"]
    if not matches(selector, labels):
        return "selector", f"the Service looks for {selector}, and the pods carry {labels}", "kubectl get pods --show-labels"
    return "unknown", "none of the nine", "kubectl describe pods"


# ---------- the game: one look, one minute

def show(snapshot, view):
    """One view as text, close to what kubectl shows."""
    lines, pods = [], snapshot["pods"]
    spec = snapshot["services"][0]["spec"]
    if view in ("pods", "describe"):
        for pod in pods:
            status = pod["status"].get("containerStatuses", [{"ready": False, "restartCount": 0}])[0]
            word = status.get("state", {}).get("waiting", {}).get("reason") or pod["status"]["phase"]
            name, node = pod["metadata"]["name"], pod["spec"].get("nodeName", "<none>")
            if view == "pods":
                lines.append(f"{name:14} {int(status['ready'])}/1  {word:18} restarts {status['restartCount']}  node {node}")
                continue
            last = status.get("lastState", {}).get("terminated")
            lines += [name, f"  labels      {pod['metadata']['labels']}", f"  state       {word}", f"  last state  {last or '-'}"]
            lines += [f"  event       {e['reason']}: {e['message']}" for e in snapshot["events"] if e["involvedObject"]["name"] == name]
    elif view == "logs":
        lines = [f"{name}: {text}" for name, text in snapshot["logs"].items()] or ["nothing unusual, or no log at all"]
    elif view == "events":
        lines = [f"{e['involvedObject']['kind']}/{e['involvedObject']['name']}  {e['reason']}: {e['message']}" for e in snapshot["events"]]
    elif view == "replicaset":
        for owner in snapshot["replicasets"]:
            name = owner["metadata"]["name"]
            lines.append(f"{name}  wanted {owner['spec']['replicas']}, there {owner['status']['replicas']}")
            lines += [f"  event  {e['reason']}: {e['message']}" for e in snapshot["events"] if e["involvedObject"]["name"] == name]
    elif view == "service":
        lines = [f"model  selector {spec['selector']}  port {spec['ports'][0]['port']}, target port {spec['ports'][0]['targetPort']}"]
    elif view == "endpoints":
        for slice_ in snapshot["endpointslices"]:
            port = slice_["ports"][0]["port"]
            lines += [f"{e['addresses'][0]}:{port}  ready {e['conditions']['ready']}  {e['targetRef']['name']}" for e in slice_["endpoints"]]
    elif view == "policy":
        for policy in snapshot["policies"]:
            body = policy["spec"]
            lines.append(f"{policy['metadata']['name']}  protects {body['podSelector']['matchLabels']}  allows {body['ingress']}")
    elif view == "call":
        fault = diagnose(snapshot)[0]
        lines = [{"healthy": "200", "policy": "no answer after 5 seconds"}.get(fault, "connection refused")]
    return "\n".join(lines) or "nothing"


def play(seed, view=None, answer=None):
    fault = pick(seed, "play")
    game = json.loads(GAME.read_text()) if GAME.exists() else {}
    if game.get("seed") != seed:
        game = {"seed": seed, "looks": []}
    if answer:
        GAME.unlink(missing_ok=True)
        proof = diagnose(faulty(fault))[1]
        verdict = "Right" if answer == fault else "Wrong"
        return f"{verdict}: {FAULTS[fault]}. Proof: {proof}\nMinutes: {len(game['looks'])}. Looks: {', '.join(game['looks']) or 'none'}."
    if view:
        game["looks"].append(view)
        text = show(faulty(fault), view)
    else:
        text = "03:10  ALARM  every call from the shop to http://model fails"
    GAME.parent.mkdir(exist_ok=True)
    GAME.write_text(json.dumps(game))
    return f"{text}\n[{len(game['looks'])} minutes]"


# ---------- a real cluster, only if it is kind

def run(*args, text=None, check=True):
    result = subprocess.run(args, input=text, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise SystemExit(f"{' '.join(args)}\n{result.stderr}")
    return result


def kubectl(*args, **options):
    context = run("kubectl", "config", "current-context").stdout.strip()
    if not context.startswith("kind-"):
        raise SystemExit(f"refused: the current context is {context!r}, and this script only touches kind clusters")
    return run("kubectl", "--context", context, "-n", NAMESPACE, *args, **options)


def manifest(fault):
    """The objects of model.yaml from lesson 9.19, with two copies, a policy, a caller, and one thing changed."""
    if fault != "healthy" and fault not in FAULTS:
        raise ValueError(f"unknown fault: {fault}")
    mount = [{"name": "model", "mountPath": "/model"}]
    main = {
        "name": "main", "image": IMAGE, "volumeMounts": mount,
        "readinessProbe": {"httpGet": {"path": "/ready", "port": 8080}, "periodSeconds": 2},
    }
    service = {"selector": {"app": "model"}, "ports": [{"port": 80, "targetPort": 8080}]}
    caller = {"role": "shop"}
    if fault == "node":
        main["resources"] = {"requests": {"cpu": "500"}}
    elif fault == "image":
        main["image"] = "model-service:v9"
    elif fault == "program":
        main["command"] = ["python", "server.py"]
    elif fault == "memory":
        main["resources"] = {"limits": {"memory": "32Mi"}}
    elif fault == "ready":
        main["env"] = [{"name": "MODEL_PATH", "value": "/model/missing.json"}]
    elif fault == "selector":
        service["selector"] = {"app": "shop"}
    elif fault == "port":
        service["ports"][0]["targetPort"] = 8000
    elif fault == "policy":
        caller = {"role": "web"}

    # The policy names no port. If it named 8080, a wrong target port would give silence and not "refused".
    def thing(api, kind, name, **fields):
        return {"apiVersion": api, "kind": kind, "metadata": {"name": name, "namespace": NAMESPACE}, **fields}

    front = thing("v1", "Pod", "front", spec={
        "terminationGracePeriodSeconds": 1,
        "containers": [{"name": "main", "image": IMAGE, "command": ["python", "-c", "import time; time.sleep(10**8)"]}],
    })
    front["metadata"]["labels"] = {"role": "shop"}
    objects = [front]
    if fault == "quota":                       # `front` is the one pod that it allows
        objects.append(thing("v1", "ResourceQuota", "team", spec={"hard": {"pods": "1"}}))
    train = {"name": "train", "image": IMAGE, "command": ["python", "model.py"], "volumeMounts": mount}
    return objects + [
        thing("networking.k8s.io/v1", "NetworkPolicy", "model-in", spec={
            "podSelector": {"matchLabels": {"app": "model"}},
            "policyTypes": ["Ingress"],
            "ingress": [{"from": [{"podSelector": {"matchLabels": caller}}]}],
        }),
        thing("v1", "Service", "model", spec=service),
        thing("apps/v1", "Deployment", "model", spec={
            "replicas": 2,
            "selector": {"matchLabels": {"app": "model"}},
            "template": {
                "metadata": {"labels": {"app": "model"}},
                "spec": {"volumes": [{"name": "model", "emptyDir": {}}], "initContainers": [train], "containers": [main]},
            },
        }),
    ]


def plant(seed):
    def apply(objects):
        kubectl("apply", "-f", "-", text=json.dumps({"apiVersion": "v1", "kind": "List", "items": objects}))

    clean()
    kubectl("create", "namespace", NAMESPACE)
    for _ in range(60):                        # a pod needs this account, and it appears a moment later
        if kubectl("get", "serviceaccount", "default", check=False).returncode == 0:
            break
        time.sleep(1)
    front, *rest = manifest(pick(seed, "part 2"))
    apply([front])
    kubectl("wait", "--for=condition=Ready", "pod/front", "--timeout=120s")
    if rest[0]["kind"] == "ResourceQuota":     # it must have counted `front` before the others come
        apply([rest.pop(0)])
        kubectl("wait", "--for=jsonpath={.status.used.pods}=1", "resourcequota/team", "--timeout=60s")
    apply(rest)
    return f"Planted, in the namespace {NAMESPACE}. Give it a minute. The alarm: every call from the pod front to http://model fails."


def check():
    code = "import urllib.request as u; print(u.urlopen('http://model/ready', timeout=5).status)"
    result = kubectl("exec", "front", "--", "python", "-c", code, check=False)
    if result.returncode == 0:
        return "The service answers."
    for sign, meaning in (("refused", "connection refused"), ("timed out", "no answer after 5 seconds")):
        if sign in result.stderr:
            return f"Still broken: {meaning}."
    return f"Still broken:\n{result.stderr}"


def read():
    kinds = {
        "pods": "pods", "replicasets": "replicasets", "services": "services",
        "endpointslices": "endpointslices", "events": "events", "policies": "networkpolicies",
    }
    return {key: json.loads(kubectl("get", kind, "-o", "json").stdout)["items"] for key, kind in kinds.items()}


def clean():
    kubectl("delete", "namespace", NAMESPACE, "--ignore-not-found", "--wait=true")


def checks():
    """The sums of the lesson, and all ten snapshots."""
    assert sum(backoff(5)) == 310 and sum(backoff(6)) == 610
    for part in ("play", "part 2"):
        assert sorted(pick(seed, part) for seed in range(1, 10)) == sorted(FAULTS)
    for name in ["healthy", *FAULTS]:
        found, proof, command = diagnose(faulty(name))
        assert found == name, f"{name} was read as {found}"
        print(f"{name:9} {proof}\n{'':9} next: {command or 'nothing to do'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    for name in ("play", "plant", "check", "read", "answer", "clean"):
        sub = commands.add_parser(name)
        if name in ("play", "plant", "answer"):
            sub.add_argument("--seed", type=int, required=True)
        if name == "play":
            sub.add_argument("--show", choices=VIEWS)
            sub.add_argument("--answer", choices=list(FAULTS))
    args = parser.parse_args()
    if args.command is None:
        checks()
    elif args.command == "play":
        print(play(args.seed, args.show, args.answer))
    elif args.command == "plant":
        print(plant(args.seed))
    elif args.command == "check":
        print(check())
    elif args.command == "read":
        print(*diagnose(read()), sep="\n")
    elif args.command == "answer":
        print(FAULTS[pick(args.seed, "part 2")])
    else:
        clean()
