"""Lab for lesson 9.36. Checked on the toy cluster in this file only; never compared with a real cluster.

    python code/rbac_lab.py

Who may do what in a shared cluster: the rules of RBAC in simple form, the things that a
person reaches through a pod, room per team, and four points of the "restricted" level.

Left out on purpose: API groups, resourceNames, rights on web addresses, and roles that
collect other roles. Ask the real cluster with `kubectl auth can-i`.
"""

import sys

ALL = "*"

# A role is a list of (verbs, resources). A log or a shell is a resource of its own.
ROLES = {
    "developer": [
        ({"get", "list", "watch", "create", "update", "patch", "delete"}, {"deployments"}),
        ({"get", "list", "watch"}, {"pods"}),
        ({"get"}, {"pods/log"}),
    ],
    "see-pods": [({"get", "list", "watch"}, {"pods"})],
    "admin": [({ALL}, {ALL})],
}

# namespace None means: in all namespaces (a ClusterRoleBinding).
BINDINGS = {
    "team-a-developers": {"role": "developer", "to": "group:team-a", "namespace": "team-a"},
    "team-b-developers": {"role": "developer", "to": "group:team-b", "namespace": "team-b"},
    "staff-see-pods": {"role": "see-pods", "to": "group:staff", "namespace": None},
    "platform": {"role": "admin", "to": "user:root-of-cluster", "namespace": None},
}

PEOPLE = {
    "dev-a": ["team-a", "staff"],
    "dev-b": ["team-b", "staff"],
    "root-of-cluster": [],
}

# What lies in each namespace, and what a pod there could use.
CONTENTS = {
    "team-a": {"secrets": ["partner"], "service accounts": ["default", "shop"], "deployments": ["model"]},
    "team-b": {"secrets": ["bank"], "service accounts": ["default"], "deployments": []},
}

# Whoever may create one of these can start a pod of their own design.
MAKES_PODS = ("pods", "deployments", "replicasets", "statefulsets", "daemonsets", "jobs", "cronjobs")


def allowed(user, groups, verb, resource, namespace):
    """Return the name of the binding that says yes, or None. There is no "deny" to look for."""
    me = {f"user:{user}", *(f"group:{group}" for group in groups)}
    for name, binding in BINDINGS.items():
        if binding["to"] not in me or binding["namespace"] not in (None, namespace):
            continue
        for verbs, resources in ROLES[binding["role"]]:
            if verbs & {verb, ALL} and resources & {resource, ALL}:
                return name
    return None


def who_can(verb, resource, namespace):
    """Everybody in PEOPLE who may do this, with the binding that says so."""
    answers = {user: allowed(user, groups, verb, resource, namespace) for user, groups in PEOPLE.items()}
    return {user: binding for user, binding in answers.items() if binding}


def reaches(user, groups, namespace):
    """Secrets and service accounts that this person can use through a pod."""
    there = CONTENTS[namespace]

    def may(verb, resource):
        return allowed(user, groups, verb, resource, namespace)

    starts_pods = any(may("create", kind) for kind in MAKES_PODS)
    # The pod template of a Deployment that exists is as good as a new one.
    changes_pods = there["deployments"] and (may("update", "deployments") or may("patch", "deployments"))
    if not (starts_pods or changes_pods):
        return {"secrets": [], "service accounts": []}
    return {kind: list(there[kind]) for kind in ("secrets", "service accounts")}


def overcommit(quotas, cores):
    """Sum of all quotas, as a multiple of what exists."""
    return sum(quotas.values()) / cores


def left_over(quotas, cores):
    """What each team can still get when all others have filled their quota."""
    total = sum(quotas.values())
    return {team: min(own, max(0, cores - (total - own))) for team, own in quotas.items()}


# The pod of model.yaml (lesson 9.19) and the pod of serve.yaml (Project 4),
# with only the fields that violations() reads.
LOOSE = {
    "initContainers": [{"name": "train"}],
    "containers": [{"name": "model"}],
}
STRICT = {
    "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "seccompProfile": {"type": "RuntimeDefault"}},
    "containers": [{
        "name": "model",
        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
    }],
}


def violations(pod):
    """Four points of the level "restricted". The real level has more, such as the kinds of volumes."""
    shared = pod.get("securityContext", {})
    bad = {}
    for container in pod.get("initContainers", []) + pod["containers"]:
        own = container.get("securityContext", {})
        checks = {
            "may run as root": own.get("runAsNonRoot", shared.get("runAsNonRoot")) is True,
            "no seccomp profile": own.get("seccompProfile", shared.get("seccompProfile", {})).get("type")
            in ("RuntimeDefault", "Localhost"),
            # These two exist only on the container. A pod cannot set them for all.
            "may gain privileges": own.get("allowPrivilegeEscalation") is False,
            "keeps capabilities": "ALL" in own.get("capabilities", {}).get("drop", []),
        }
        for point, fine in checks.items():
            if not fine:
                bad.setdefault(point, []).append(container["name"])
    return bad


# The table of the lesson: verb, resource, namespace, expected answer for dev-a.
ROWS = [
    ("delete", "deployments", "team-a", True),
    ("delete", "deployments", "team-b", False),
    ("list", "pods", "team-b", True),
    ("get", "pods/log", "team-a", True),
    ("get", "pods/log", "team-b", False),
    ("create", "pods/exec", "team-a", False),
    ("list", "secrets", "team-a", False),
]


def check():
    for verb, resource, namespace, expected in ROWS:
        assert bool(allowed("dev-a", PEOPLE["dev-a"], verb, resource, namespace)) == expected
    # Row eight: no right to Secrets, and still a way to them.
    assert reaches("dev-a", PEOPLE["dev-a"], "team-a")["secrets"] == ["partner"]
    assert reaches("dev-a", PEOPLE["dev-a"], "team-b")["secrets"] == []

    quotas = {"a": 24, "b": 16, "c": 24}
    assert round(overcommit(quotas, 48), 2) == 1.33
    assert left_over(quotas, 48) == {"a": 8, "b": 0, "c": 8}
    assert overcommit({"a": 48, "b": 48, "c": 48}, 96) == 1.5

    assert len(violations(LOOSE)) == 4
    assert violations(STRICT) == {}


def main():
    check()
    lines = ["dev-a, row by row"]
    for verb, resource, namespace, _ in ROWS:
        binding = allowed("dev-a", PEOPLE["dev-a"], verb, resource, namespace)
        lines.append(f"  {verb:7}{resource:12}{namespace:8}{'yes, by ' + binding if binding else 'no'}")

    lines.append("\nSecrets of team-a")
    lines.append(f"  by asking for them: {', '.join(who_can('get', 'secrets', 'team-a'))}")
    through = [user for user, groups in PEOPLE.items() if reaches(user, groups, "team-a")["secrets"]]
    lines.append(f"  through a pod:      {', '.join(through)}")

    quotas = {"a": 24, "b": 16, "c": 24}
    lines.append(f"\nQuotas {quotas} on 48 cores: {overcommit(quotas, 48):.2f} times what exists")
    lines.append(f"  left for each team when the others are full: {left_over(quotas, 48)}")

    for name, pod in (("model.yaml", LOOSE), ("serve.yaml", STRICT)):
        lines.append(f"\n{name}: {len(violations(pod))} of four points broken")
        lines += [f"  {point}: {', '.join(names)}" for point, names in violations(pod).items()]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
