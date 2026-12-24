# 8.22 Whose Key Is It? Identity for Agents

Oddwell's agent does not pay refunds itself. It calls a payment service, and that service knows one key. The key is called `oddwell-agent`, and it may do everything. On Monday the service writes one line in its log:

> refund 30 on B2, by oddwell-agent

B2 is Ben's booking. Who asked for this refund? Perhaps Ben. Perhaps Ana, by mistake. Perhaps a sentence in a review, or a colleague who was testing. The log cannot say, because all four look the same to the service. And if somebody has copied the key, there is only one repair: cancel it, and the agent stops working for every customer.

(The shop and the refund are an example.)

Lesson [8.21](21-permissions-and-approval.md) limited what the agent may do *inside* your program. This lesson is about the next program in the row. How does it know for whom the agent is working, and how much that person may ask for?

By the end you will be able to:

- name the four identities behind one action, and say which of them a shared key hides
- work out by hand what a person, an agent and a job allow together
- build and check a small, short-lived ticket for one action
- take rights back at four sizes, from one ticket to one person
- write a log that answers "who asked for this?"

**You need:** lesson [8.21](21-permissions-and-approval.md), and signed tokens from lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md#9-signed-tokens). In two sentences: a signed token carries facts that anybody can read and nobody can change without the secret. It ends at a time that is written inside. **Time:** about 2 hours.

The code is in [`code/identity_lab.py`](../code/identity_lab.py). It needs no model and no account, and it was tried on toy input only.

## 1. Four names, not one

Behind each action of an agent stand four names:

| Name | Example | It answers |
|---|---|---|
| The **person** | C1, Ana | For whom? |
| The **agent**, with its version | `oddwell-agent/2` | Which program acted? |
| The **run** | `job-17` | In which conversation or job? |
| The **service** that is asked | `payments` | Who has to decide? |

The key in the opening gives only half of the second name: the agent, without a version.

Now suppose that the line had held all four: person C1, agent `oddwell-agent/2`, run `job-17`, service `payments`. Go through the four guesses again.

- **Ben asked.** No. The person was C1.
- **A colleague was testing.** No, if colleagues test under their own names. That is a rule worth having.
- **Ana asked, or a review did it.** Both are still possible. But now you know which run to open. Its trace ([8.8](../beginner/08-reading-traces.md)) shows what Ana wrote and what the agent read.

So identity does not tell you *why* the agent acted. It takes you to one conversation.

## 2. Three ways to act for somebody

Ana is logged in at the shop. The agent works for her and has to call the payment service. What does it show there?

| | What the service sees | What a thief gets | Who is in the log |
|---|---|---|---|
| **One key for everything** | the agent | every action, for every customer, until somebody notices | only the agent |
| **Ana's own token, passed on** | Ana | everything that Ana may do, wherever the token is accepted | only Ana |
| **A ticket of its own** | Ana, and the agent that acts for her | one small action, for some minutes | both |

The first way is the opening of this lesson. It is also the confused deputy of 8.21.

The second way looks better, because Ana's name appears. But the agent has disappeared, and if it does something strange, the log accuses Ana. And Ana's token was made for the *shop*. If the payment service accepts it, any other service that ever receives this token could use it to pay.

The protocol of lesson [8.10](10-mcp.md) forbids this. The [MCP specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) says that servers "MUST only accept tokens that are valid for use with their own resources", and that they "MUST NOT accept or transit any other tokens". To transit means to pass on. (All pages in this lesson were read on 24 December 2026.)

The third way needs one more step. The agent's server goes to the login server and shows two things: Ana's token, and its own identity. It gets back a *new* token, smaller than either. This is called **token exchange**, and there is a standard for it, [RFC 8693](https://www.rfc-editor.org/rfc/rfc8693.html).

The standard has names for the last two rows. Passing for Ana is **impersonation**: whoever gets the token believes that they are dealing with Ana. Acting for Ana under your own name is **delegation**. There, the agent "still has its own identity separate from" the person. A delegated token holds both names. The field `sub` (subject) is the person. The field `act` (actor) is the one who acts.

From here on we call this small token a **ticket**.

![Ana logs in at the agent's server. The server exchanges her token for a small ticket and shows only the ticket to the payment service](../images/ticket.svg)

Your *code* holds the tokens. The model never sees them, so no review can talk it into repeating one.

## 3. Rights are an overlap

How large should the ticket be? Ask three sides, and take only what all three allow.

**By hand.** Ana's delivery for booking B1 was late, and she wants the fee back.

| Side | What it allows |
|---|---|
| **The person.** Ana | read B1, get back up to 135 on B1 (she paid 135) |
| **The agent** | read and book, and refund up to 15, for anybody |
| **The job** | a refund on B1, with no smaller limit, so 135 |

Go through them:

- *Read B1:* Ana and the agent allow it. The job does not need it. Not in the ticket.
- *Refund on B2:* the agent may do it. Ana may not, because B2 is Ben's. Not in the ticket.
- *Refund on B1:* all three allow it, with the limits 135, 15 and 135. The smallest is 15.

The ticket says: **refund, on B1, at most 15.** Nothing else.

If one side shrinks, the ticket shrinks. If the job had said "at most 10", the ticket would say 10. No side can make it larger. An agent never gets more than the person has, and the person does not hand over all that they have.

In code, each side is a dict from an action and a booking to a limit:

```python
def overlap(person, agent, job):
    allowed = {}
    for (action, booking), limit in person.items():
        agent_limit = agent.get((action, booking), agent.get((action, "*")))
        job_limit = job.get((action, booking))
        if agent_limit is not None and job_limit is not None:
            allowed[action, booking] = min(limit, agent_limit, job_limit)
    return allowed
```

The `"*"` stands for any booking. Only the agent's side may use it. We loop over the *person's* rights, so a right that the person does not have cannot get in.

**Where does the job come from?** This is the question that decides whether the third side is worth anything. If the model writes the job ("this job is about B2"), a fooled model writes what the note wants. So your code sets it before the model starts: Ana opened the chat from the page of B1, or picked B1 from a list.

## 4. One ticket by hand

Here is Ana's ticket:

| Field | Value | Meaning |
|---|---|---|
| `sub` | C1 | the person |
| `act` | oddwell-agent/2 | who acts, with the version |
| `run` | job-17 | the job |
| `aud` | payments | the only service that may accept it (the *audience*) |
| `action` | refund | |
| `booking` | B1 | |
| `limit` | 15 | the most that this ticket may pay in total |
| `exp` | now + 300 seconds | when it ends (*expiry*) |
| `id` | a random number | a name for this ticket |

`sub`, `act`, `aud` and `exp` are names from the standards. (There, `act` is a small object. We use a plain text.) `run`, `action`, `booking` and `limit` are our own.

`issue` writes these fields as JSON, turns them into base64url and adds a signature. That is a signed token as in 1.31, without its header. The payment service then checks in this order, and stops at the first fault:

1. Does the **signature** fit?
2. Is the **audience** me?
3. Has it **expired**?
4. Was it **taken back**?
5. Is this the right **action**?
6. Is this the right **booking**?
7. Is the **amount** within the limit?

The signature must come first. Before that check, every field is only a claim by a stranger.

```python
body, _, signature = ticket.partition(".")
if not hmac.compare_digest(sign(secret, body).encode(), signature.encode()):
    raise Refused("signature")                         # before anything inside is read
claims = json.loads(base64.urlsafe_b64decode(body))
if claims["aud"] != audience:
    raise Refused("audience", claims)
if claims["exp"] <= now:
    raise Refused("expired", claims)
```

**Now you.** The service is asked for a refund of 15 on B1. Each of these seven tickets has one fault. At which check does it stop?

(a) made for B2. (b) made yesterday. (c) 15 was changed to 150. (d) made for the email service. (e) made for at most 10. (f) its run was stopped a minute ago. (g) allows reading only.

<details>
<summary>Answers</summary>

(a) booking. (b) expired. (c) signature: whoever changed the limit could not sign it again. (d) audience. (e) amount. (f) taken back. (g) action.
</details>

**A limit per ticket, not per call.** One hole is left. A ticket for 15 is valid for five minutes. Without more care, the agent could use it ten times in that time and pay 150. So the service adds up what each `id` has already paid, and compares the *total* with the limit. The function `pay` in the lab does this. It is the trap of 8.21 again: always ask "per what?".

This sum does not replace the idempotency key of [8.14](14-surviving-a-crash.md). If an answer gets lost and the agent tries again, the key says "this is the same refund".

## 5. Why five minutes?

A key that is changed every 90 days is open for

$$
90 \times 24 \times 60 = 129{,}600 \text{ minutes}
$$

A ticket is open for 5. That is $129{,}600 / 5 = 25{,}920$ times less.

But this sum covers only a ticket that was *copied*. A fooled agent does not steal an old ticket. It asks for a *new* one, through the front door. What helps there is:

- the overlap, because the new ticket cannot be larger than person, agent and job allow
- the total on the booking, kept in the shop's own records, because two tickets of 15 are 30
- the guard of 8.21, with its budget and its question to a person

Why not one second? A slow service may answer after the ticket has ended. Choose the life by the length of one action, not of the conversation.

## 6. Taking it back

Lesson 1.31 named the price of signed tokens: the server looks nothing up, so you cannot easily take one back. For five minutes you can. The service keeps a small list.

There are four switches, from small to large:

| Switch | Use it when | Who still works |
|---|---|---|
| one **ticket** | it appeared where it should not | everybody, also this run |
| one **run** | a conversation goes wrong | all other conversations |
| one **agent version** | version 2 has a fault | version 1, and people at the counter |
| one **person** | Ana's login was stolen | all other customers |

A shared key has only one switch: off, for all.

**How long must the list remember?** Only until the ticket would have ended anyway. After that, the expiry check stops it. By hand: with 2,000 tickets an hour and a life of 5 minutes, the number that is alive at any moment is

$$
2{,}000 \times \frac{5}{60} \approx 167
$$

With a life of 8 hours it would be $2{,}000 \times 8 = 16{,}000$. Short tickets keep the list short.

```python
class TakenBack:
    def agent(self, agent, until):
        self._add("act", agent, until)

    def covers(self, claims):
        return any((claim, claims[claim]) in self.until for claim in ("id", "run", "act", "sub"))

    def tidy(self, now):
        self.until = {key: until for key, until in self.until.items() if until > now}
```

**The step that people forget.** `tidy` forgets version 2 after five minutes. If the login server still hands out tickets for version 2, the agent is back at work. So a switch has two halves: stop *issuing* first, then take back what is already out. The list covers only the few minutes in between.

## 7. The log that answers the owner

Each action gets one line, written by the service that decides:

```python
{"time": now, "person": claims.get("sub", "unknown"), "agent": claims.get("act", "unknown"),
 "run": claims.get("run", "unknown"), "action": action, "booking": booking, "amount": amount,
 "allowed": allowed, "reason": reason, "ticket": claims.get("id", "unknown")}
```

Four decisions are hidden in these lines:

- **The ticket's id, never the ticket.** Many people can read a log, and for five minutes the ticket is as good as money.
- **Refused lines are written too, and they matter most.** An allowed refund is daily business. Twenty refusals for "booking" in one run mean that somebody, or some text, is trying doors.
- **"unknown" when the signature is wrong.** The ticket may say `sub: C1`, but a stranger may have written that. Do not put a name in your log that nobody has proved.
- **The run links to the trace.** The log says what was asked and by whom. The trace says what the agent read before.

Now tell the opening again. Ana's job is about B1, and something in this conversation makes the agent ask for 30 on B2. With the shared key, the money is gone. With tickets, the service refuses and writes a line: person C1, agent `oddwell-agent/2`, run `job-17`, refund 30 on B2, refused, reason `booking`. The owner's question takes one search for B2, and one look into the trace of `job-17`.

## 8. No person, or many agents

**Nobody asked.** Some agents start by themselves, for example every morning at eight (lesson [8.27](../advanced/27-agents-that-start-themselves.md)). There is no Ana whose rights could be the first side. Do not reach for an administrator's key. Give the agent its own identity, with the few rights that its job needs. An agent that reminds customers of open bookings may read bookings and write drafts. In the ticket, `sub` is then the job itself, with a named colleague who owns it.

**An agent asks another agent** (lesson [8.28](../advanced/28-many-agents.md)). The bookings agent asks a second agent to write Ana a message. It must hand on *less* than it has: message, to Ana, once. Not its refund right, just because that was in the same pocket. One comment sent to a NIST project puts it like this: "Scope attenuation mandates that each agent in a delegation chain has fewer permissions than its predecessor." Scope attenuation means that rights get smaller with each step.

## 9. At work

Do not write the login server, and do not use our `issue` in a real product. You put these parts together:

- **Token exchange** at your identity provider, the service in which your users log in. Look for RFC 8693, "on behalf of" or "delegation" in its documentation. Check that the new token names both the person and the agent.
- **An identity for the agent's program** without a stored key. In a cloud this is a role with credentials that end by themselves: lessons [9.10](../../09-cloud-kubernetes/beginner/10-identity.md#5-roles-trust-and-temporary-credentials) and [9.15](../../09-cloud-kubernetes/intermediate/15-secrets-and-keys.md).
- **A maintained library** that checks tokens in every service, such as the one in 1.31.

One difference is important. We sign with one shared secret, so whoever can check a ticket can also make one. Real systems with several services usually sign with a *private* key and check with a *public* one. Then the payment service can check tickets and cannot invent them.

**What is still open.** The US standards office NIST has started a [project on identity for agents](https://pages.nist.gov/nccoe-ai-identity/). It published a concept paper in February 2026, received more than 600 responses, and has put a [summary of the comments](https://pages.nist.gov/nccoe-ai-identity/summary-of-comments.html) online. Most who answered want to build on existing standards, and the project will test whether that is enough. So the parts of this lesson are stable, and how agents should use them together is still being worked out.

## 10. The lab

> Run it yourself: `python code/identity_lab.py`

First the script checks every sum of this lesson and stops if one is wrong. Then it shows two things.

**Monday, told twice.** Compare the two log entries for the same wish. Take the four guesses of the opening and cross out what each entry rules out.

**Seven wrong tickets.** Compare each reason with your own answers from section 4.

Then break it. Remove the two lines that check `aud` and run again. The script must stop with an error that names the ticket for the email service. If you remove a check and nothing complains, that check was never tested. Do the same with `expired`.

## 11. Where it breaks

**The service checks the signature and forgets `aud`.** Everything seems to work, because all *good* tickets pass. Only a test with a wrong ticket finds this.

**The clocks do not agree.** The clock of the payment service is six minutes fast. Every ticket of five minutes is dead on arrival, and somebody "repairs" it with a life of a day. If the clock is six minutes slow, tickets live for eleven minutes. Keep clocks in step, allow a small difference such as 30 seconds, and set off an alarm if many tickets are refused as expired.

**The ticket lands in a trace.** A helpful developer logs every request with all its headers. Remove tokens in one place, before anything is written, and search your traces for the start of a ticket.

**The agent can ask for any ticket.** The exchange checks that `oddwell-agent` is real and hands out whatever it asks for. That is the shared key again, with more steps. The exchange must compare the person and the job too.

**A valid ticket for a bad wish.** A review says "refund the delivery fee". The job is about B1, Ana may have 15, and the agent asks for 15. Every check passes. Identity says who asked, for what and how much. It does not say whether the delivery was really late. For that you need the approval of 8.21, or a look at the delivery record.

## Exercises

**1. Overlap by hand.** Ben may get back up to 30 on B2. The agent may refund up to 15, and only for bookings with delivery. The job is a refund on B2. What is in the ticket? (Answer: nothing. B2 was collected, so the agent's side does not allow it. An empty overlap means *no ticket*, not a ticket for 0.)

**2. How many are alive?** The shop issues 600 tickets an hour, each with a life of 10 minutes. How many are valid at any moment? (Answer: $600 \times 10/60 = 100$.)

**3. Which check stops it?** (a) A ticket for `payments` is sent to `email`. (b) A ticket for B1 is used for B2. (c) Yesterday's ticket. (d) A ticket in which 15 was changed to 150. (Answer: (a) audience. (b) booking. (c) expiry. (d) signature.)

**4. Which switch?** Version 2 of the agent has a fault: it promises refunds that nobody asked for. What do you do, and who still works? (Answer: stop issuing tickets for `oddwell-agent/2`, then take back the agent version. Version 1 and the people at the counter go on.)

**5. Harder.** A run needs a refund and a message. One ticket with two actions, or two tickets? (Answer: two. Each service sees only what concerns it, and a stolen ticket is worth less. The price is one more exchange.)

## Check yourself

<details>
<summary>Why is it wrong to pass Ana's own token on to the payment service?</summary>

It was made for the shop, so the service would accept a token that was meant for somebody else. And the agent disappears: the log says that Ana did it herself.
</details>

<details>
<summary>The agent is fooled and asks for a new ticket every minute. Does a short life help?</summary>

No. A short life limits what a *copied* ticket is worth. Against a fooled agent you need the overlap, a total on the booking, and the guard.
</details>

<details>
<summary>Why does the log say "unknown" when the signature is wrong?</summary>

Because then nobody has proved what the ticket says. A stranger could write Ana's id into it, and your log would accuse her.
</details>

<details>
<summary>You take back agent version 2 and tidy the list five minutes later. What must have happened before?</summary>

The login server must have stopped issuing tickets for version 2. Otherwise new tickets work again as soon as the list has forgotten it.
</details>

## Summary

- Behind each action are four names: person, agent with version, run, and the service that is asked. A shared key shows one of them at best.
- Do not pass a person's token on. Exchange it for a small ticket that names the person *and* the agent.
- A ticket holds the overlap of what the person, the agent and the job allow. Your code sets the job, not the model.
- The service checks signature, audience, expiry, taken back, action, booking and amount. Test each check with a ticket that must fail.
- Short lives protect against copied tickets, not against a fooled agent. To take rights back, stop issuing first.
- Log one line for each action, refused ones too, with the ticket's id and never the ticket.

**Next: [8.23 Managed Agent Services](23-managed-agents.md).** You have now built a guard, an approval and a ticket by hand. Cloud services offer some of these parts ready-made, so we look at what they take over and what stays yours.

## Further reading

- [RFC 8693, *OAuth 2.0 Token Exchange*](https://www.rfc-editor.org/rfc/rfc8693.html) (2020). Read section 1.1 on delegation and impersonation, and section 4.1 on `act`. Both are short.
- NIST NCCoE, [*Summary of Comments*](https://pages.nist.gov/nccoe-ai-identity/summary-of-comments.html) on identity for agents. The quotes are views of those who wrote in, not rules.
- [MCP specification, *Authorization*](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization). The part "Token Handling" is half a page.
