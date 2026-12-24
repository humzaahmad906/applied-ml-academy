"""Tickets that say who asked, from lesson 8.22. Tried on toy input only: every person, agent and payment here is invented.

    python code/identity_lab.py            # the hand sums, Monday's refund told twice, seven wrong tickets

For learning, not for real use. At work your identity provider issues the tokens and a maintained library checks them.
Nothing leaves the computer: the "payment service" is the function pay().
"""
import base64
import hashlib
import hmac
import json
import secrets
import time

DAY = 24 * 60                                              # minutes


# ---------- 1. What all three allow ----------
def overlap(person, agent, job):
    """Each side is {(action, booking): limit}. "*" on the agent's side means any booking. An act without money has limit 0."""
    allowed = {}
    for (action, booking), limit in person.items():
        agent_limit = agent.get((action, booking), agent.get((action, "*")))
        job_limit = job.get((action, booking))
        if agent_limit is not None and job_limit is not None:
            allowed[action, booking] = min(limit, agent_limit, job_limit)
    return allowed


# ---------- 2. Make a ticket, check a ticket ----------
class Refused(PermissionError):
    """The first check that failed. `claims` is None if the signature was wrong, because then nothing in it can be believed."""

    def __init__(self, reason, claims=None):
        super().__init__(reason)
        self.claims = claims


def sign(secret, body):
    return hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()


def issue(secret, *, person, agent, run, audience, action, booking, limit, now, seconds=300, ticket_id=None):
    """Return body.signature. Anybody can read the body. Only somebody with the secret can make a signature that fits."""
    claims = {"sub": person, "act": agent, "run": run, "aud": audience, "action": action, "booking": booking,
              "limit": limit, "exp": now + seconds, "id": ticket_id or secrets.token_hex(8)}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
    return f"{body}.{sign(secret, body)}"


def exchange(secret, *, person, agent, run, audience, action, booking, rights, now):
    """The login server's side. `rights` comes from overlap(). Nothing in the overlap means no ticket, not a ticket for 0."""
    if (action, booking) not in rights:
        raise PermissionError(f"no ticket: {person}, {agent} and {run} do not all allow {action} on {booking}")
    return issue(secret, person=person, agent=agent, run=run, audience=audience, action=action, booking=booking,
                 limit=rights[action, booking], now=now)


def check(secret, ticket, *, audience, action, booking, amount, now, taken_back=None):
    """The service's side. Return the claims, or raise Refused with the first reason."""
    body, _, signature = ticket.partition(".")
    if not hmac.compare_digest(sign(secret, body).encode(), signature.encode()):
        raise Refused("signature")                         # before anything inside is read
    claims = json.loads(base64.urlsafe_b64decode(body))
    if claims["aud"] != audience:
        raise Refused("audience", claims)
    if claims["exp"] <= now:
        raise Refused("expired", claims)
    if taken_back is not None and taken_back.covers(claims):
        raise Refused("taken back", claims)
    if claims["action"] != action:
        raise Refused("action", claims)
    if claims["booking"] != booking:
        raise Refused("booking", claims)
    if type(amount) is not int or not 0 <= amount <= claims["limit"]:
        raise Refused("amount", claims)
    return claims


# ---------- 3. Take it back ----------
class TakenBack:
    """Four switches. Each entry is kept until the last ticket it could stop would have ended anyway."""

    def __init__(self):
        self.until = {}                                    # {(claim, value): time}

    def _add(self, claim, value, until):
        self.until[claim, value] = max(until, self.until.get((claim, value), 0))

    def ticket(self, ticket_id, until):
        self._add("id", ticket_id, until)

    def run(self, run, until):
        self._add("run", run, until)

    def agent(self, agent, until):
        self._add("act", agent, until)

    def person(self, person, until):
        self._add("sub", person, until)

    def covers(self, claims):
        return any((claim, claims[claim]) in self.until for claim in ("id", "run", "act", "sub"))

    def tidy(self, now):
        self.until = {key: until for key, until in self.until.items() if until > now}


# ---------- 4. The log ----------
def log_line(claims, action, booking, amount, allowed, reason, now):
    """One action, allowed or refused. The ticket's id is in it, never the ticket."""
    claims = claims or {}
    return {"time": now, "person": claims.get("sub", "unknown"), "agent": claims.get("act", "unknown"),
            "run": claims.get("run", "unknown"), "action": action, "booking": booking, "amount": amount,
            "allowed": allowed, "reason": reason, "ticket": claims.get("id", "unknown")}


def who_did(lines, booking):
    """Every line about one booking, oldest first. Refused ones too."""
    return sorted((line for line in lines if line["booking"] == booking), key=lambda line: line["time"])


# ---------- 5. A payment service that uses all of it ----------
def pay(service, ticket, booking, amount, now):
    """`service` holds secret, taken_back, spent and log. A ticket's limit is a total, so what it already paid is counted."""
    def look(total):
        return check(service["secret"], ticket, audience="payments", action="refund", booking=booking,
                     amount=total, now=now, taken_back=service["taken_back"])
    try:
        claims = look(0)
        total = service["spent"].get(claims["id"], 0) + amount
        look(total if amount > 0 else -1)                  # nobody is refunded 0 or less
    except Refused as err:
        service["log"].append(log_line(err.claims, "refund", booking, amount, False, str(err), now))
        raise
    service["spent"][claims["id"]] = total
    service["log"].append(log_line(claims, "refund", booking, amount, True, "", now))


def new_service(secret):
    return {"secret": secret, "taken_back": TakenBack(), "spent": {}, "log": []}


# ---------- 6. The numbers of the lesson ----------
ANA = {("read", "B1"): 0, ("refund", "B1"): 135}
AGENT = {("read", "*"): 0, ("book", "*"): 0, ("refund", "*"): 15}
JOB = {("refund", "B1"): 135}                              # this job is about B1 and asks for no smaller limit


def alive(tickets_per_hour, minutes):
    """How many tickets are valid at any moment."""
    return tickets_per_hour * minutes / 60


def wrong_tickets(secret, now):
    """Seven tickets for refund 15 on B1 at `payments`, each with one fault: [(what is wrong, ticket, taken_back, expected)]."""
    good = dict(person="C1", agent="oddwell-agent/2", run="job-17", audience="payments", action="refund",
                booking="B1", limit=15, now=now)
    body, signature = issue(secret, **good).split(".")
    claims = {**json.loads(base64.urlsafe_b64decode(body)), "limit": 150}
    changed = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode() + "." + signature
    back = TakenBack()
    back.run("job-17", now + 300)
    return [("15 was changed to 150", changed, None, "signature"),
            ("made for the email service", issue(secret, **{**good, "audience": "email"}), None, "audience"),
            ("made yesterday", issue(secret, **{**good, "now": now - 86_400}), None, "expired"),
            ("its run was stopped", issue(secret, **good), back, "taken back"),
            ("allows reading only", issue(secret, **{**good, "action": "read"}), None, "action"),
            ("made for B2", issue(secret, **{**good, "booking": "B2"}), None, "booking"),
            ("made for at most 10", issue(secret, **{**good, "limit": 10}), None, "amount")]


def first_fault(secret, ticket, now, taken_back=None):
    """The reason for a refusal, or None if the ticket pays 15 on B1."""
    try:
        check(secret, ticket, audience="payments", action="refund", booking="B1", amount=15, now=now, taken_back=taken_back)
    except Refused as err:
        return str(err)
    return None


def self_check():
    secret, now = secrets.token_bytes(32), 1_000_000
    rights = overlap(ANA, AGENT, JOB)
    assert rights == {("refund", "B1"): 15}
    assert overlap(ANA, AGENT, {("refund", "B1"): 10}) == {("refund", "B1"): 10}
    assert overlap({("refund", "B2"): 30}, {("refund", "B1"): 15}, {("refund", "B2"): 30}) == {}      # exercise 1
    assert 90 * DAY == 129_600 and 90 * DAY / 5 == 25_920
    assert round(alive(2000, 5)) == 167 and alive(2000, 8 * 60) == 16_000 and alive(600, 10) == 100

    ticket = exchange(secret, person="C1", agent="oddwell-agent/2", run="job-17", audience="payments", action="refund",
                      booking="B1", rights=rights, now=now)
    assert first_fault(secret, ticket, now) is None and first_fault(secret, ticket, now + 300) == "expired"
    for name, bad, back, expected in wrong_tickets(secret, now):
        assert first_fault(secret, bad, now, back) == expected, name
    for junk in ("", ".", "abc", ticket + "0", "é.é"):
        assert first_fault(secret, junk, now) == "signature"

    service = new_service(secret)
    pay(service, ticket, "B1", 10, now)
    for amount in (10, 0, -5):                             # 10 + 10 is above 15; no amount below 1 is a refund
        try:
            pay(service, ticket, "B1", amount, now)
        except Refused as err:
            assert str(err) == "amount"
        else:
            raise AssertionError(amount)
    assert service["spent"] == {service["log"][0]["ticket"]: 10}
    assert not any(ticket in json.dumps(line) for line in service["log"])

    back = service["taken_back"]
    back.agent("oddwell-agent/2", now + 300)
    assert first_fault(secret, ticket, now, back) == "taken back"
    back.tidy(now + 299)
    assert back.until
    back.tidy(now + 300)
    assert not back.until and first_fault(secret, ticket, now + 300, back) == "expired"


def main():
    self_check()
    print("The sums of the lesson and all checks hold.\n")
    secret, now = secrets.token_bytes(32), int(time.time())

    print("Monday, one key for everything. The payment service knows only this:")
    print("  refund 30 on B2, by oddwell-agent\n")

    print("Monday, with tickets. Ana (C1) is logged in, and the job is about B1.")
    rights = overlap(ANA, AGENT, JOB)
    ticket = exchange(secret, person="C1", agent="oddwell-agent/2", run="job-17", audience="payments", action="refund",
                      booking="B1", rights=rights, now=now)
    service = new_service(secret)
    try:
        pay(service, ticket, "B2", 30, now)
    except Refused:
        pass                                               # the refusal is in the log, and that is what we want to read
    for line in who_did(service["log"], "B2"):
        print("  " + json.dumps(line))

    print("\nSeven wrong tickets. The service is asked for a refund of 15 on B1.")
    for name, bad, back, _ in wrong_tickets(secret, now):
        print(f"  {name:28} stopped by: {first_fault(secret, bad, now, back)}")


if __name__ == "__main__":
    main()
