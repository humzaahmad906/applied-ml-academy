"""The model's file: build it, check it, approve it, refuse without it. The lab has not been run as a whole yet.

python code/model_record_lab.py refuse   damages a complete toy record in many ways and tries to promote each one
python code/model_record_lab.py groups   who is on the call list, and who is wrongly on it (needs the shop data)

The names, dates and scores in the toy record are examples. They are not results.
"""
import copy
import hashlib
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

RISKS = ("low", "high")
WRITTEN_BY_PEOPLE = ("owner", "backup", "purpose", "decision", "not_for", "limits", "risk", "risk_reason",
                     "review_by")
FROM_THE_MACHINE = ("model_sha256", "run_id", "code", "data", "params", "trained_on", "labels_closed",
                    "scores", "groups", "gate")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_hash(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_record(version, model_path, statement, run, gate, groups, made_on):
    """`statement` comes from people. Everything else is copied from the run, the gate and the model file."""
    tags = run.get("tags", {})
    return {
        "version": version,
        "made_on": made_on,
        "statement": statement,
        "facts": {
            "model_sha256": file_hash(model_path),
            "run_id": run.get("id"),
            "code": tags.get("code"),
            "data": tags.get("data"),
            "params": run.get("params"),
            "trained_on": tags.get("trained_on"),
            "labels_closed": tags.get("labels_closed"),
            "scores": run.get("metrics"),
            "groups": groups,
            "gate": gate,
        },
        "approvals": [],
    }


def signed_part(record):
    """What an approval covers. High risk: everything. Low risk: the statement and the recipe."""
    statement, facts = record["statement"], record["facts"]
    if statement.get("risk") == "low":
        return {"statement": statement, "recipe": {"code": facts["code"], "params": facts["params"]}}
    return {"version": record["version"], "statement": statement, "facts": facts}


def approve(record, name, role, on, note=""):
    """Adds an approval, in place of an older one by the same person. It holds the hash of what they read."""
    others = [a for a in record["approvals"] if a["name"] != name]
    record["approvals"] = others + [{"name": name, "role": role, "on": on, "note": note,
                                     "covers": content_hash(signed_part(record))}]


def carry_over(old, new):
    """Copies approvals to a new version. Those that do not cover it are found by `problems`."""
    new["approvals"] = copy.deepcopy(old["approvals"])


def problems(record, today, made_by, max_age_days=60):
    """One plain sentence per reason to refuse. An empty list means that the record is complete."""
    found = []
    statement, facts = record["statement"], record["facts"]
    for name in WRITTEN_BY_PEOPLE:
        if not statement.get(name):
            found.append(f"nobody wrote down: {name}")
    for name in FROM_THE_MACHINE:
        if not facts.get(name):
            found.append(f"missing from the run or the gate: {name}")
    if facts.get("gate") and facts["gate"].get("passed") is not True:
        found.append("the gate did not pass")
    now = date.fromisoformat(today)
    if statement.get("review_by") and date.fromisoformat(statement["review_by"]) < now:
        found.append(f"the review was due on {statement['review_by']}")
    if facts.get("labels_closed"):
        age = (now - date.fromisoformat(facts["labels_closed"])).days
        if age > max_age_days:
            found.append(f"the newest label used is {age} days old, the limit is {max_age_days}")
        if age < 0:
            found.append("a label is dated in the future")
    risk = statement.get("risk")
    if risk and risk not in RISKS:
        found.append(f"unknown risk: {risk}")
    covers = content_hash(signed_part(record))
    valid = {a["name"]: a["role"] for a in record["approvals"] if a["covers"] == covers and a["name"] != made_by}
    if len(valid) < len(record["approvals"]):
        found.append("an approval was ignored: it covers other content, repeats a name, or is the maker's own")
    needed = {"owner"} if risk == "low" else {"owner", "risk"}
    for role in sorted(needed - set(valid.values())):
        found.append(f"no valid approval from: {role}")
    return found


def promote(registry, record, today, made_by, why, alias="champion"):
    """The only way to move the alias. Refuses if the record is not complete or names another file."""
    found = problems(record, today, made_by)
    if file_hash(registry.path(record["version"])) != record["facts"]["model_sha256"]:
        found.append("the record describes another model file")
    if found:
        raise PermissionError("not promoted: " + "; ".join(found))
    registry.point(alias, record["version"], made_by, why)


def wilson(good, n, z=1.96):
    """95% range for a share (lesson 7.5)."""
    p = good / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def difference(wrong_a, n_a, wrong_b, n_b):
    """Share in b minus share in a, with a 95% range made from the two Wilson ranges (Newcombe)."""
    a, b = wrong_a / n_a, wrong_b / n_b
    (low_a, high_a), (low_b, high_b) = wilson(wrong_a, n_a), wilson(wrong_b, n_b)
    d = b - a
    return d, d - math.hypot(b - low_b, high_a - a), d + math.hypot(high_b - b, a - low_a)


# ---------- experiment 1: does it refuse? ----------

def toy(model_path, version=1):
    statement = {
        "owner": "Sam, account team lead", "backup": "Kim, data team",
        "purpose": "Pick the 100 customers to call each Monday",
        "decision": "A person calls. The call offers help and changes no price",
        "not_for": ["credit or payment terms", "changing prices", "customers who asked for no calls"],
        "limits": ["knows nothing about customers without an order in the last 90 days"],
        "risk": "low", "risk_reason": "a needless call is the worst direct result",
        "review_by": "2011-12-04",
    }
    run = {"id": "example-run", "params": {"kind": "boosting", "seed": 0}, "metrics": {"test_log_loss": 0.5},
           "tags": {"code": "example-commit", "data": "example-key",
                    "trained_on": "2010-03-01 to 2011-03-28", "labels_closed": "2011-08-31"}}
    gate = {"passed": True, "reasons": [], "scores": {}}
    groups = {"UK": {"wrong": 12, "listed": 80}, "not UK": {"wrong": 9, "listed": 30}}
    record = build_record(version, model_path, statement, run, gate, groups, "2011-09-05")
    approve(record, "Sam", "owner", "2011-09-05")
    return record


def damages():
    """Name and a function that harms a record in place."""
    return {
        "no owner": lambda r: r["statement"].update(owner=""),
        "no forbidden uses": lambda r: r["statement"].update(not_for=[]),
        "purpose changed after approval": lambda r: r["statement"].update(purpose="Set the credit limit"),
        "settings changed after approval": lambda r: r["facts"]["params"].update(seed=1),
        "no data key": lambda r: r["facts"].update(data=None),
        "gate failed": lambda r: r["facts"]["gate"].update(passed=False),
        "old labels": lambda r: r["facts"].update(labels_closed="2011-06-29"),
        "nobody approved": lambda r: r["approvals"].clear(),
        "called high risk, one approval": lambda r: r["statement"].update(risk="high"),
        "another model file": lambda r: r["facts"].update(model_sha256="0" * 64),
    }


def experiment_refuse():
    from registry_lab import Registry
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "model.bin"
        model.write_bytes(b"a toy file, not a model")
        registry = Registry(str(Path(folder) / "registry"))
        good = toy(model, registry.add(str(model), {"note": "toy"}))
        for name, harm in damages().items():
            record = copy.deepcopy(good)
            harm(record)
            try:
                promote(registry, record, "2011-09-05", "kim", name)
                print(f"PROMOTED, and should not be: {name}")
            except PermissionError as e:
                print(f"{name} -> {e}")
        promote(registry, good, "2011-09-05", "kim", "complete record")
        print("complete record -> champion is version", registry.resolve("champion"))


# ---------- experiment 2: who is on the list? ----------

def experiment_groups(rounds=2000, listed=100):
    import numpy as np
    import shop_lab as shop
    orders = shop.load_orders()
    model = shop.train_model(shop.make_rows(orders, "train"))
    rows = shop.make_rows(orders, "test").reset_index(drop=True)
    rows["p"] = shop.predict(model, rows)
    rows["on_list"] = rows.groupby("as_of")["p"].rank(method="first") <= listed
    called = rows[rows["on_list"]]
    is_uk = {"UK": 1, "not UK": 0}
    for name, value in is_uk.items():
        of_all = (rows["is_uk"] == value).mean()
        on_list = (called["is_uk"] == value).mean()
        print(f"{name}: {of_all:.1%} of the customers, {on_list:.1%} of the list")
    # one line per customer: list places and wrong list places in each group
    table = np.stack([np.stack([g.groupby("customer")["label"].size().reindex(called["customer"].unique()).fillna(0),
                                g.groupby("customer")["label"].sum().reindex(called["customer"].unique()).fillna(0)])
                      for g in (called[called["is_uk"] == v] for v in is_uk.values())]).astype(float)
    rng = np.random.default_rng(0)
    n = table.shape[2]
    draws = np.array([table[:, :, rng.integers(0, n, n)].sum(axis=2) for _ in range(rounds)])
    total = table.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        share, spread = total[:, 1] / total[:, 0], draws[:, :, 1] / draws[:, :, 0]
    for i, name in enumerate(is_uk):
        low, high = np.nanpercentile(spread[:, i], [2.5, 97.5])
        print(f"{name}: {total[i, 1]:.0f} of {total[i, 0]:.0f} list places were wrong, "
              f"{share[i]:.1%}, range {low:.1%} to {high:.1%}")
    low, high = np.nanpercentile(spread[:, 1] - spread[:, 0], [2.5, 97.5])
    print(f"difference: {share[1] - share[0]:+.1%}, range {low:+.1%} to {high:+.1%}")


def main():
    experiments = {"refuse": experiment_refuse, "groups": experiment_groups}
    if len(sys.argv) != 2 or sys.argv[1] not in experiments:
        sys.exit(__doc__)
    experiments[sys.argv[1]]()


if __name__ == "__main__":
    main()
