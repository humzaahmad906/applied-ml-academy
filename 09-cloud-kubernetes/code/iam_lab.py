"""Lab for lesson 9.10. Not run against a real cloud account; checked on toy policies only.

A small evaluator for permission policies in the AWS JSON shape.

    python code/iam_lab.py            check the worked examples and the ten practice decisions
    python code/iam_lab.py --show     also print each decision with the statement that caused it

What it leaves out on purpose: policy variables such as ${aws:username}, NotPrincipal,
the ForAnyValue and ForAllValues operators, and session policies. An operator it does
not know raises an error. A security check must never guess.
"""

import argparse
import ipaddress
import re
from datetime import datetime

ALLOW, EXPLICIT, IMPLICIT = "allow", "explicit deny", "implicit deny"


def as_list(value):
    return value if isinstance(value, list) else [value]


def wildcard(pattern, text, ignore_case=False):
    """True if text matches pattern. * is any run of characters, ? is exactly one."""
    regex = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    return re.fullmatch(regex, text, flags) is not None


def _when(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


# Each test compares one value from the request with one value from the policy.
POSITIVE = {
    "StringEquals": lambda have, want: have == want,
    "StringLike": lambda have, want: wildcard(want, have),
    "ArnLike": lambda have, want: wildcard(want, have),
    "Bool": lambda have, want: have.lower() == want.lower(),
    "IpAddress": lambda have, want: ipaddress.ip_address(have) in ipaddress.ip_network(want),
    "DateLessThan": lambda have, want: _when(have) < _when(want),
}
NEGATED = {
    "StringNotEquals": POSITIVE["StringEquals"],
    "StringNotLike": POSITIVE["StringLike"],
    "NotIpAddress": POSITIVE["IpAddress"],
}


def _text(value):
    return str(value).lower() if isinstance(value, bool) else str(value)


def conditions_hold(block, context):
    """Operators and keys are joined with AND. Several values for one key are joined with OR."""
    present = {key.lower(): _text(value) for key, value in context.items()}
    for name, wanted in block.items():
        if_exists = name.endswith("IfExists")
        operator = name.removesuffix("IfExists")
        if operator not in POSITIVE and operator not in NEGATED:
            raise ValueError(f"unknown condition operator: {name}")
        for key, values in wanted.items():
            have = present.get(key.lower())
            if have is None:
                # A missing key fails a positive test and passes a negated one.
                if if_exists or operator in NEGATED:
                    continue
                return False
            test = POSITIVE.get(operator) or NEGATED[operator]
            hit = any(test(have, _text(v)) for v in as_list(values))
            if hit == (operator in NEGATED):
                return False
    return True


def statement_applies(statement, action, resource, context):
    if "Action" in statement:
        if not any(wildcard(p, action, True) for p in as_list(statement["Action"])):
            return False
    elif any(wildcard(p, action, True) for p in as_list(statement["NotAction"])):
        return False
    if "Resource" in statement:
        if not any(wildcard(p, resource) for p in as_list(statement["Resource"])):
            return False
    elif any(wildcard(p, resource) for p in as_list(statement["NotResource"])):
        return False
    return conditions_hold(statement.get("Condition", {}), context)


def explain(policies, action, resource, context=None):
    """Return (decision, name of the statement that decided it, or None)."""
    allowed_by = None
    for number, policy in enumerate(policies):
        for index, statement in enumerate(as_list(policy["Statement"])):
            if not statement_applies(statement, action, resource, context or {}):
                continue
            name = statement.get("Sid", f"policy {number}, statement {index}")
            if statement["Effect"] == "Deny":
                return EXPLICIT, name
            allowed_by = allowed_by or name
    return (ALLOW, allowed_by) if allowed_by else (IMPLICIT, None)


def evaluate(policies: list[dict], action: str, resource: str, context: dict | None = None) -> str:
    """Return "allow", "explicit deny" or "implicit deny" for one request."""
    return explain(policies, action, resource, context)[0]


def evaluate_layers(identity, action, resource, context=None, *, limits=(),
                    resource_policies=(), same_account=True):
    """Join several kinds of policy.

    limits: groups of policies that can only take rights away, for example an
    organisation limit or a permissions boundary. Every group must allow the request.
    resource_policies: policies on the resource itself, already filtered to
    statements that name this caller.
    """
    granted = evaluate(identity, action, resource, context)
    shared = evaluate(resource_policies, action, resource, context)
    capped = [evaluate(group, action, resource, context) for group in limits]
    if EXPLICIT in (granted, shared, *capped):
        return EXPLICIT
    if any(result != ALLOW for result in capped):
        return IMPLICIT
    if same_account:
        return ALLOW if ALLOW in (granted, shared) else IMPLICIT
    return ALLOW if granted == shared == ALLOW else IMPLICIT


def can_assume(trust_policy, principal, action="sts:AssumeRole", context=None):
    """May this principal take the role? principal is (kind, name), such as
    ("Service", "ec2.amazonaws.com"), ("AWS", <arn>) or ("Federated", <arn>).
    Simplified: an account ARN is compared as text and not expanded to its members."""
    kind, name = principal
    allowed = False
    for statement in as_list(trust_policy["Statement"]):
        who = statement["Principal"]
        names = ["*"] if who == "*" else as_list(who.get(kind, []))
        if "*" not in names and name not in names:
            continue
        if not any(wildcard(p, action, True) for p in as_list(statement["Action"])):
            continue
        if not conditions_hold(statement.get("Condition", {}), context or {}):
            continue
        if statement["Effect"] == "Deny":
            return False
        allowed = True
    return allowed


BUCKET = "arn:aws:s3:::ml-data"

JOB_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {"Sid": "ReadObjects", "Effect": "Allow",
         "Action": "s3:GetObject", "Resource": f"{BUCKET}/*"},
        {"Sid": "ListTrainOnly", "Effect": "Allow",
         "Action": "s3:ListBucket", "Resource": BUCKET,
         "Condition": {"StringLike": {"s3:prefix": "train/*"}}},
        {"Sid": "WriteFromOffice", "Effect": "Allow",
         "Action": "s3:Put*", "Resource": f"{BUCKET}/results/*",
         "Condition": {"IpAddress": {"aws:SourceIp": "203.0.113.0/24"}}},
        {"Sid": "NeverPrivate", "Effect": "Deny",
         "Action": "s3:*", "Resource": f"{BUCKET}/private/*"},
    ],
}

# The first example of the lesson: one allow, one deny.
HAND_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"{BUCKET}/*"},
        {"Effect": "Deny", "Action": "s3:GetObject", "Resource": f"{BUCKET}/private/*"},
    ],
}

OFFICE = {"aws:SourceIp": "203.0.113.40"}
HOME = {"aws:SourceIp": "198.51.100.7"}

# The ten practice requests: action, resource, context, expected decision.
TEN = [
    ("s3:GetObject", f"{BUCKET}/train/a.csv", {}, ALLOW),
    ("s3:GetObject", f"{BUCKET}/private/b.csv", {}, EXPLICIT),
    ("s3:ListBucket", BUCKET, {"s3:prefix": "train/2026/"}, ALLOW),
    ("s3:ListBucket", BUCKET, {}, IMPLICIT),
    ("s3:PutObject", f"{BUCKET}/results/r.json", OFFICE, ALLOW),
    ("s3:PutObject", f"{BUCKET}/results/r.json", HOME, IMPLICIT),
    ("s3:PutObject", f"{BUCKET}/private/r.json", OFFICE, EXPLICIT),
    ("s3:DeleteObject", f"{BUCKET}/results/r.json", OFFICE, IMPLICIT),
    ("S3:getobject", f"{BUCKET}/train/a.csv", {}, ALLOW),
    ("s3:GetObject", "arn:aws:s3:::ml-data-backup/a.csv", {}, IMPLICIT),
]


def check():
    hand = [
        ("s3:GetObject", f"{BUCKET}/train/a.csv", ALLOW),
        ("s3:GetObject", f"{BUCKET}/private/b.csv", EXPLICIT),
        ("s3:ListBucket", BUCKET, IMPLICIT),
    ]
    for action, resource, expected in hand:
        assert evaluate([HAND_POLICY], action, resource) == expected
    for action, resource, context, expected in TEN:
        assert evaluate([JOB_POLICY], action, resource, context) == expected

    # Statement order must not matter.
    turned = {"Statement": JOB_POLICY["Statement"][::-1]}
    for action, resource, context, expected in TEN:
        assert evaluate([turned], action, resource, context) == expected

    # Across accounts both sides must allow. In one account either side is enough.
    request = ("s3:GetObject", f"{BUCKET}/train/a.csv")
    assert evaluate_layers([JOB_POLICY], *request) == ALLOW
    assert evaluate_layers([JOB_POLICY], *request, same_account=False) == IMPLICIT
    assert evaluate_layers([JOB_POLICY], *request, resource_policies=[HAND_POLICY],
                           same_account=False) == ALLOW

    # A limit takes rights away and never gives any.
    everything = {"Statement": {"Effect": "Allow", "Action": "*", "Resource": "*"}}
    assert evaluate_layers([], *request, limits=[[everything]]) == IMPLICIT
    assert evaluate_layers([JOB_POLICY], *request, limits=[[]]) == IMPLICIT

    trust = {"Statement": {"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
                           "Action": "sts:AssumeRole"}}
    assert can_assume(trust, ("Service", "ec2.amazonaws.com"))
    assert not can_assume(trust, ("Service", "lambda.amazonaws.com"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true", help="print the ten decisions")
    args = parser.parse_args()
    check()
    print("all checks passed")
    if args.show:
        for action, resource, context, _ in TEN:
            decision, reason = explain([JOB_POLICY], action, resource, context)
            print(f"{decision:14} {action:16} {resource} {context} because: {reason}")


if __name__ == "__main__":
    main()
