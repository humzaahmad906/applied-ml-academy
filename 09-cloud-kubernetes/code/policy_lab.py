"""Lab for lesson 9.37. Checked on the two hand-written plans in code/policy/ only; no real plan and no account was used.

    python code/policy_lab.py                                      the five requests, both plans, a scan
    python code/policy_lab.py check FILE --today 2026-12-24        check one plan; exit code 1 if a rule is broken
    python code/policy_lab.py check FILE --exceptions FILE         the same, with a list of exceptions

FILE comes from `terraform show -json tfplan`. It can hold secrets in plain text: keep it out of git.
The rules read a few resource types of AWS. What they cannot see is listed in the lesson.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from iam_lab import ALLOW, EXPLICIT, IMPLICIT, as_list, evaluate, evaluate_layers

REGION = "us-east-1"
TAGS = ("owner", "course")
HOLDS_DATA = {"aws_s3_bucket", "aws_db_instance", "aws_dynamodb_table", "aws_ebs_volume", "aws_efs_file_system"}
BLOCKS = ("block_public_acls", "block_public_policy", "ignore_public_acls", "restrict_public_buckets")

# ---------- Before: five rules over a plan ----------
# Each rule takes one entry of resource_changes and returns a text, or None if all is well.


def no_public_bucket(item):
    after = item["change"]["after"]
    if item["type"] == "aws_s3_bucket_public_access_block":
        if after is None:
            return "the block against public access is removed"
        off = [name for name in BLOCKS if after.get(name) is not True]
        return f"not switched on: {', '.join(off)}" if off else None
    if item["type"] == "aws_s3_bucket_acl" and after and str(after.get("acl")).startswith("public"):
        return f"the access list is {after['acl']}"
    return None


def only_our_region(item):
    region = (item["change"]["after"] or {}).get("region")
    return f"region {region}, allowed is {REGION}" if region not in (None, REGION) else None


def tags_are_there(item):
    after = item["change"]["after"]
    if not after or not {"tags", "tags_all"} & after.keys():
        return None                                 # deleted, or a type without tags
    tags = after.get("tags_all") or after.get("tags") or {}
    missing = [name for name in TAGS if not tags.get(name)]
    return f"missing tags: {', '.join(missing)}" if missing else None


def data_stays(item):
    # A replacement has the actions delete and create, so it is caught too.
    if item["type"] in HOLDS_DATA and "delete" in item["change"]["actions"]:
        return "this type holds data, and the plan deletes it"
    return None


def no_all_powerful_policy(item):
    text = (item["change"]["after"] or {}).get("policy")
    if not item["type"].startswith("aws_iam_") or not text:
        return None
    for statement in as_list(json.loads(text)["Statement"]):
        wide = all("*" in as_list(statement.get(part, [])) for part in ("Action", "Resource"))
        if statement["Effect"] == "Allow" and wide:
            return "allows every action on every resource"
    return None


RULES = {
    "public": no_public_bucket,
    "region": only_our_region,
    "tags": tags_are_there,
    "data": data_stays,
    "power": no_all_powerful_policy,
}


def check(plan, exceptions, today):
    """Return a list of (rule, address, text, status). `today` is a date."""
    until = {(e["rule"], e["address"]): date.fromisoformat(e["until"]) for e in exceptions}
    findings = []
    for item in plan["resource_changes"]:
        for name, rule in RULES.items():
            text = rule(item)
            if text is None:
                continue
            last_day = until.get((name, item["address"]))
            excepted = last_day is not None and today <= last_day
            status = f"excepted until {last_day}" if excepted else "broken"
            findings.append((name, item["address"], text, status))
    return findings


def unread(plan):
    """Policies whose text is known only after apply. No rule has read them, so a person must."""
    return [item["address"] for item in plan["resource_changes"]
            if (item["change"].get("after_unknown") or {}).get("policy") is True]


# ---------- During: limits from above ----------

# Every unit and account, with what stands above it.
TREE = {
    "root": None,
    "security": "root", "production": "root", "test": "root", "sandbox": "root",
    "logs": "security", "shop": "production", "shop-test": "test", "play": "sandbox",
    "management": "root",
}
MANAGEMENT = "management"

EVERYTHING = {"Statement": {"Effect": "Allow", "Action": "*", "Resource": "*"}}
LIMITS = {
    "root": [
        {"Statement": {"Effect": "Deny", "Action": "*", "Resource": "*",
                       "Condition": {"StringNotEquals": {"aws:RequestedRegion": REGION}}}},
        {"Statement": {"Effect": "Deny", "Action": ["cloudtrail:DeleteTrail", "cloudtrail:StopLogging"],
                       "Resource": "*"}},
    ],
    "production": [{"Statement": {"Effect": "Deny", "Action": "s3:DeleteBucket", "Resource": "*"}}],
}


def limits_above(account):
    """(place, policies) from the root down to the account. Each place also allows everything,
    because a limit without any allow would close the account."""
    if account == MANAGEMENT:
        return []                                   # on AWS, limits do not touch this account
    path, place = [], account
    while place is not None:
        path.insert(0, (place, [EVERYTHING, *LIMITS.get(place, [])]))
        place = TREE[place]
    return path


def decide(account, identity, action, resource, context=None):
    """Return (decision, the place that said no, or None). `identity` is the caller's list of policies."""
    above = limits_above(account)
    decision = evaluate_layers(identity, action, resource, context, limits=[group for _, group in above])
    if decision == ALLOW:
        return decision, None
    for place, group in above:
        if evaluate(group, action, resource, context) != ALLOW:
            return decision, place
    return decision, "the caller's own policies"


HERE = {"aws:RequestedRegion": REGION}
BUCKET = "arn:aws:s3:::example-reports"
TRAIL = f"arn:aws:cloudtrail:{REGION}:111111111111:trail/audit"
FIVE = [
    ("admin", "play", [EVERYTHING], "ec2:RunInstances", "*", HERE, (ALLOW, None)),
    ("admin", "play", [EVERYTHING], "ec2:RunInstances", "*", {"aws:RequestedRegion": "eu-west-1"},
     (EXPLICIT, "root")),
    ("admin", "shop", [EVERYTHING], "s3:DeleteBucket", BUCKET, HERE, (EXPLICIT, "production")),
    ("developer", "shop", [], "s3:GetObject", f"{BUCKET}/a.csv", HERE, (IMPLICIT, "the caller's own policies")),
    ("admin", MANAGEMENT, [EVERYTHING], "cloudtrail:DeleteTrail", TRAIL, HERE, (ALLOW, None)),
]

# ---------- After: a scan of what exists ----------

# Invented: 140 resources were scanned, and these break the rule about tags.
SCANNED = 140
SCAN = [("tags", "search")] * 11 + [("tags", "ranking")] * 7 + [("tags", "nobody knows")] * 5


def rollout(findings):
    """Count findings, given as (rule, owner), by both. The largest group comes first."""
    return Counter(findings).most_common()


# ---------- Run ----------

EXCEPTION = {"rule": "data", "address": "aws_db_instance.orders", "owner": "search", "until": "2027-01-15",
             "reason": "the new database is encrypted, and the old one was copied and tested"}


def report(plan, exceptions, today):
    findings = check(plan, exceptions, today)
    lines = [f"  {status:28}{rule:8}{address}: {text}" for rule, address, text, status in findings]
    lines += [f"  {'read it yourself':28}{'power':8}{address}: the policy is not known yet" for address in unread(plan)]
    return findings, lines or ["  no rule is broken"]


def load(path):
    return json.loads(Path(path).read_text())


def self_check():
    for who, account, identity, action, resource, context, expected in FIVE:
        assert decide(account, identity, action, resource, context) == expected, (who, account, action)
    folder = Path(__file__).parent / "policy"
    good, bad = load(folder / "plan_good.json"), load(folder / "plan_bad.json")
    today = date(2026, 12, 24)
    assert check(good, [], today) == []
    findings = check(bad, [], today)
    assert len(bad["resource_changes"]) == 6
    assert len({address for _, address, _, _ in findings}) == 4      # one of them breaks two rules
    assert len(findings) == 5
    # An exception holds on its last day, and not one day longer.
    broken = [sum(status == "broken" for *_, status in check(bad, [EXCEPTION], day))
              for day in (date(2027, 1, 15), date(2027, 1, 16))]
    assert broken == [4, 5]
    assert len(SCAN) == 23
    return good, bad, today


def tour():
    good, bad, today = self_check()
    lines = ["Five requests"]
    for who, account, identity, action, resource, context, _ in FIVE:
        decision, place = decide(account, identity, action, resource, context)
        where = f", because of: {place}" if place else ""
        lines.append(f"  {who} in {account}: {action} in {context['aws:RequestedRegion']}: {decision}{where}")
    for title, plan, exceptions in (("plan_good.json", good, []), ("plan_bad.json", bad, []),
                                    ("plan_bad.json with one exception", bad, [EXCEPTION])):
        lines += [f"\n{title}", *report(plan, exceptions, today)[1]]
    lines.append(f"\nA scan: {len(SCAN)} of {SCANNED} resources break a rule, {len(SCAN) / SCANNED:.0%}")
    lines += [f"  {rule:8}{owner:14}{count:4}" for (rule, owner), count in rollout(SCAN)]
    sys.stdout.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    one = commands.add_parser("check", help="check one plan")
    one.add_argument("file")
    one.add_argument("--today", type=date.fromisoformat, default=date.today())
    one.add_argument("--exceptions", help="a JSON list with rule, address, owner, reason and until")
    args = parser.parse_args()
    if args.command is None:
        tour()
        return 0
    findings, lines = report(load(args.file), load(args.exceptions) if args.exceptions else [], args.today)
    sys.stdout.write("\n".join(lines) + "\n")
    return int(any(status == "broken" for *_, status in findings))


if __name__ == "__main__":
    sys.exit(main())
