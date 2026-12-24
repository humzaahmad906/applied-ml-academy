# 11.18 Who Could Misuse This Design?

The language app from lesson 11.16 has grown. 400 schools now use the chat partner, and teachers get a page with the chats of their class. The address of the page ends in `/classes/1041/chats`.

One evening a teacher types 1042 instead, and reads the chats of a class in another town.

No alarm rings. Every row of the failure plan is green, because nothing failed. The server got a correct request and gave a correct answer, to the wrong person.

By the end you will be able to:

- find the places in a design where trust changes
- say with a sum why sixty separate checks will fail, and build one gate instead
- work out how far a stolen key reaches, and how to shorten that
- set a limit that stops a script and not a class of pupils
- write a misuse plan of one page, with what you accept

**You need:** lessons [11.7](../beginner/07-when-parts-fail.md) and [11.16](16-design-chat-service.md). Lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) (Protecting a Service) explains logins and limits in code. **Time:** about 2 hours.

The code is in [`code/misuse_lab.py`](../code/misuse_lab.py), a toy service in memory. It needs only plain Python. The schools and all their numbers are invented.

## 1. Faults hit at random. People do not

A failure plan (lesson 11.7) asks: what if this part stops? A disk fails anywhere, and it does not care what is on it. So "this happens once in a thousand calls" is a good sum for a fault.

For a person it is useless. If one page in a thousand has no check, an attacker does not open pages at random. They look for that page, and then they use it a million times.

So we ask a second question about every part: **what if it works perfectly, for somebody who should not have it?**

"Attacker" is often too grand a word. The teacher was curious. Others are a pupil with a free afternoon, a former employee whose login still works, and a script with a bug.

Course 8 has a full method for this, with four questions and a picture of trust (lesson [8.18](../../08-ai-agents-security/intermediate/18-threat-model.md)). A normal design needs less: one table, next to the failure plan. Sections 2 to 6 give you what goes into it.

## 2. Where does trust change?

Take the picture of your system. Mark each arrow on which something arrives that you do not control. For the schools:

| Arrow | What arrives | Why we cannot trust it |
|---|---|---|
| browser to our server | an address, a class number, a text | anyone can send anything, also without our page |
| the school's login to us | "this is teacher 88 of school 12" | true only if we check who signed it |
| message to the model | text by a pupil | it may contain orders to the model (lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md)) |
| staff tool to the database | questions by our own people | a laptop can be stolen, and people leave |
| report job to the database | a key | whoever has the key *is* the report job |

On each arrow, ask three things:

1. **Who are you?** The login answers this.
2. **May you do this, to this thing?** Here is our hole.
3. **Is this input allowed?** Length, form, how many.

Look at the teacher again. They were logged in, so question 1 was answered. Nobody asked question 2. The number 1042 in the address says *which* class is wanted. It says nothing about who may have it. **What the client sends is a wish, not a right.**

## 3. One gate, or sixty checks

The repair looks easy: compare the class with the login. And it is easy, once. But the app has 60 calls that return data of a school: chats, names, reports, exports, search, the print view. Each needs the check.

Suppose programmers remember it 99 times out of 100, independently of each other. The chance that at least one call lacks it is

$$
1 - 0.99^{60} = 45\%
$$

Nobody did bad work, and the chance of a hole is almost one half.

This mistake is very common. The security group OWASP puts it at [number one of its list for APIs](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/) under the name "broken object level authorization". The wider "broken access control" is [number one of its 2025 list](https://top10.owasp.org/2025/) for web applications (both read 24 December 2026).

### Build one gate

So the check must not depend on memory. Nobody reads the table directly. Every read goes through one function, which takes the *login* and gives back only the rows of that person:

```python
def gate(login):
    allowed = ACCOUNTS.get(login, set())       # an unknown login gets an empty set
    return [row for row in rows if row["class"] in allowed]

def chats(login, class_id):
    return [row for row in gate(login) if row["class"] == class_id]
```

`chats` has no check of its own. If its author forgets the class number, the teacher sees too many of *their own* rows. That is a bug, and not a leak. The mistake that is easy to make has become harmless.

Three details decide whether this works:

- **The gate takes the login from the server's own session**, never from the address or the body of the request.
- **Nobody can walk around it.** The program's database account has no right to read the table in another way. If a colleague needs "just one quick query", the gate gets a new function.
- **It knows the class, not only the school.** With `school_id` alone, a teacher could still read the class of a colleague next door. Ask the client how far a teacher may see. We assume: only their own classes.

Or let the database hold the gate. Postgres can add the condition to each query itself. Lesson [3.32](../../03-data-engineering/intermediate/32-access-and-backups.md) shows how, and where it leaks.

What about a long random id in the address, in place of 1041? OWASP recommends such ids too. They stop simple counting. But addresses end up in mails, logs and browser histories, and then anyone who has the address gets in. A random id helps a little, and it is not a check.

### Test it like an attacker

A normal test logs in as Ana and sees that she gets her class. Such a test was green on the evening of our story. The test that finds the hole asks for everything that belongs to *others*:

```python
for login, own in accounts.items():
    for name, route in service.items():
        for class_id in every_id:
            if any(row["class"] not in own for row in route(login, class_id)):
                leaks.append((login, name, class_id))
```

Run it at each release. And keep the normal test beside it, because a service that refuses everybody has no leaks either.

## 4. How far does one stolen key reach?

Every night, a job writes a report for each school. Its key may read all messages, as fast as the database can give them, for ever. One day the key is in a public code repository by mistake. Somebody uses it to read 2,000 rows a second, and we notice after an hour:

$$
2{,}000 \times 3{,}600 = 7.2 \text{ million messages}
$$

What does the job really need? Yesterday's rows, at about 50 a second. With that as a limit, the same hour gives

$$
50 \times 3{,}600 = 180{,}000
$$

That is 40 times less, from one setting. And the thief gets only yesterday's rows, not three years of them. There are four levers:

| Lever | Question | For the report job |
|---|---|---|
| What | which rows and columns? | yesterday, without names |
| How fast | what is the most it ever needs? | 50 rows a second |
| How long | when does the key expire? | after one night |
| How soon we notice | what would look odd? | reading outside 2 to 4 at night |

The last one works on the same sum. Notice after 5 minutes and not 60, and the loss falls by a factor of 12.

**Give each job its own key.** If the report, the backup and the staff tool share one, you cannot withdraw it without stopping all three. Then people wait until the morning, and the thief does not. One key for each job also tells you *who* was reading.

How to give a program a small set of rights is in lesson [9.10](../../09-cloud-kubernetes/beginner/10-identity.md). How to avoid long-lived keys is in lesson [9.15](../../09-cloud-kubernetes/intermediate/15-secrets-and-keys.md). The design only needs the four answers.

## 5. What you do not have cannot leak

The app gets 5 million messages a day. How many lie there on the day of the accident?

- kept for 30 days: $5 \times 30 = 150$ million
- kept for a year: $5 \times 365 = 1{,}825$ million, twelve times as many

The teachers' page shows the last two weeks. Who needs the other fifty? If nobody has an answer, delete them. This is cheap, and helps against every kind of misuse.

Then follow the copies. A message is not in one place:

| Copy | Easy to forget because |
|---|---|
| backup | it is meant to be kept |
| search index | another team runs it |
| log files | somebody wrote the text into an error line |
| the table for reports | the nightly job copied it |
| an export from May | it is on somebody's laptop |

**A promise to delete is a promise about each of them.** In the European Union, people can ask you to delete their data (article 17 of the [GDPR](https://publications.europa.eu/resource/cellar/3e485e15-11bd-11e6-ba9a-01aa75ed71a1.0006.03/DOC_1)), with some exceptions. You must tell them within one month what you did, and can extend this in difficult cases (article 12). Article 5 asks you to hold no more data than you need, and no longer than you need it. This is not legal advice, and data of children has rules of its own. Ask the person who is responsible for it before you draw the tables.

One trap is worth a line in the design. A pupil is deleted on Monday. On Friday you restore a backup from Sunday, and the pupil is back. So keep a list of the deleted ids, without anything else, and apply it after each restore. Lesson 3.32 has more on backups, and lesson [3.41](../../03-data-engineering/advanced/41-ownership-lineage-privacy.md) finds copies across teams.

## 6. Misuse without breaking in

The next person has a valid login and breaks no wall. Their script chats 10 times a second, day and night:

$$
10 \times 86{,}400 = 864{,}000 \text{ messages a day}
$$

In lesson 11.16, one GPU carried 7.9 requests a second. So this one account needs more than a whole GPU. If you pay somebody for each message instead, at an example \$0.005, it costs \$4,320 a day.

Now set a limit of 200 messages a day for each account. The most that one account can cost is $200 \times 0.005 = \$1$ a day.

Is 200 fair? The average user sends 5, so it is 40 times the average. But an average hides the busiest honest person. Before you choose, look in the log for the largest number that a real user ever sent, and stay above it.

The limit moves the problem, it does not end it. Go through the next ideas that the same person will have:

| Misuse | A limit | A sign to watch | What honest users pay |
|---|---|---|---|
| one script, one account | 200 a day for each account | accounts at the limit three days in a row | a very keen pupil must stop |
| a thousand free accounts | 20 a day until a school confirms the account | many new accounts in one hour | new users start slowly |
| somebody sells your chat inside their own product | the same limits, and only our language lessons | long, even traffic without a night | none |
| "invite a friend" sends mails to strangers | 5 invitations a day, with no free text | mails that people mark as spam | a class list takes longer |

The second row needs its own sum. A thousand accounts at 200 a day are 200,000 messages. With 20 a day it is 20,000.

### Who hits the limit first?

Often not the attacker. Suppose you count for each network address, with 200 messages an hour. A class of 30 sits in one room, behind one address of the school. Each pupil writes 10 messages in the lesson. That is 300, so after two thirds of the class's messages the chat stops, in the middle of a lesson, for people who did nothing wrong.

So count for each login, and use the address only for requests without a login, with a generous number. Say in the message what happened and when it ends: "You have used today's 200 messages. More tomorrow." And count how many honest people hit it each week. A limit that hurts them will be removed quietly, and nobody will tell you.

## 7. The page

This is the misuse plan for the schools. It stands in part 7 of the design, after the failure plan, and has the same length.

| Who | What they want | What stops them | How we notice | What we accept |
|---|---|---|---|---|
| Another teacher | chats of a class that is not theirs | one gate that knows the login's classes | refused reads for each login, alarm above 20 a day | A teacher takes a photo of their own screen. We say so to the schools |
| A pupil | the teacher's page, or to write as a classmate | roles come from the school's login, never from the browser | a pupil's login asks for a teacher's page | Two pupils share a password. Then we cannot tell them apart |
| A script | free answers | 200 a day for each account, 20 until confirmed | accounts at the limit three days in a row | Up to \$1 a day for each account |
| A former employee | old access to the staff tool | staff login ends with the job; no shared passwords | list of staff logins, compared with the staff list each month | What they remember |
| Someone with a stolen key | all messages | the key reads yesterday, 50 rows a second, for one night | reads outside 2 to 4 at night | Up to 180,000 rows in one hour |

**The last column is the honest one.** A plan that accepts nothing was not thought through, or it hides something. Written down, "up to 180,000 rows" is a number that the client can refuse *now*, while it costs a meeting. Somebody who may accept it must sign it, as in the review of lesson [11.23](23-reading-failures.md).

"How we notice" needs a number and a reader, as in the failure plan. "We check the logs" is neither.

### When to write it

Before the options are fixed, because the answer may be an option. For the schools there are three ways to keep them apart:

| | One database for each school | One table, a gate in the code | One table, rules in the database |
|---|---|---|---|
| One forgotten condition | cannot reach another school | harmless, if nobody walks around the gate | harmless, unless the account may skip the rules |
| Teachers of one school | still need a check | the gate does it | the rules do it |
| New column | 400 changes. At 5 minutes each, 33 hours in a row | 1 | 1 |
| Wins when | few large clients, or a contract demands it | one program reads the table | several programs read it |

We take the gate in the code, because one program reads the table. When the report team wants to read it too, we move the rules into the database. That sentence goes into part 8 of the design. If this table had been made after the launch, the first column would have cost a migration.

The [Threat Modeling Manifesto](https://www.threatmodelingmanifesto.org/) ends its four questions with: did we do a good enough job? To find out, give the page to a colleague from another team, and ask them to be the pupil.

## 8. The lab

> Run it yourself: `python code/misuse_lab.py`

The script has four teachers, four classes and six calls. `make_service` builds them with a check in each call. `make_gated_service` builds them behind one gate. `try_everything` is the test of section 3, and `locked_out` lists own classes that a person can *not* read.

1. **One check removed at random.** For each seed, the test must name exactly the call without a check. If it names none, the test is broken.
2. **A new call, and nobody thinks of the check.** Compare the two ways to build. In one you must remember. In the other there is nothing to remember.
3. **The same hole, but the test does not know the new call.** Read this one twice. Zero leaks means that the calls *in the list* are closed. It is no proof for the rest. So take the list from the running program, and not from a file that somebody keeps by hand.
4. **A service that refuses everybody.** Look at both numbers. Leaks alone would call it perfect.

Then change the service yourself. Add a call for the head of a school, who may see all classes of that school. Where do you put the rule? If you have to touch more than the gate and the list of accounts, the gate is in the wrong place.

The toy has no network, no real logins and no database. It tests an idea, not your system.

## 9. Where it breaks

**Security is a meeting in the last week.** Then every finding costs a delay, so findings become "accepted" without a signature. Write the page with the first draft.

**"Only our own network can reach it."** One stolen laptop is inside. A private network is a good second wall (lesson [9.13](../../09-cloud-kubernetes/intermediate/13-private-networks.md)), and it does not answer who somebody is or what they may see.

**The log holds what the table protects.** The gate is perfect, and an error line prints the whole message. The log is open to 60 people and is kept for two years. Log the id of a message, never its text.

**The staff tool from the first month.** It has no login, because "only the three of us know the address". It can do everything. Put it in the picture of section 2, and it gets a row.

**Saved answers.** A cache with the key "class page 1041" is filled by the right teacher and read by the wrong one. The gate must stand in front of the cache, or the login must be part of the key.

## Exercises

**1. Forgotten checks.** An app has 25 calls, and each check is remembered 98 times in 100. What is the chance that at least one is missing? (Answer: $1 - 0.98^{25} = 40\%$.)

**2. A key.** It reads 500 rows a second, and you notice after 3 days. How many rows are gone? Name the cheapest change. (Answer: $500 \times 259{,}200 = 129.6$ million. Let the key read only the rows that its job needs. That is one setting, and it holds even if nobody notices.)

**3. The log line.** Which of these may be in it: user id, message text, time, answer time, school id, login token? (Answer: all but the text and the token. Whoever reads a token in the log can use it, and the text is what we protect.)

**4. One login for a school.** A school has 900 pupils behind one shared login. The limit is 200 a day for each account. What happens, and what do you change? (Answer: the chat stops after 200 messages, long before every pupil has written one. Give each pupil a login of their own. If that is impossible, give this school a limit of its own, for example $900 \times 20 = 18{,}000$, and accept in writing that you cannot tell its pupils apart.)

**5. Harder: two rows.** Write two rows of a misuse plan for the ferry website of lesson [11.8](../beginner/08-project-ferry.md), or for a system you know. Fill all five columns. (One answer: *Someone who reserves all places of a sailing and never pays.* They want to annoy, or to sell the places. Places are held for ten minutes, and at most 8 for each person. We notice when many held places run out unpaid. We accept that a few places are blocked for ten minutes. *Someone who sends round a false "ferry cancelled" page.* They want attention, or card numbers. We cannot stop the page. Our text messages always name the official address. We notice when many people call about a sailing that runs. We accept that some people will believe it.)

## Check yourself

<details>
<summary>The teacher was logged in. Which question did the system not ask?</summary>

May you do this, to this thing? The login says who somebody is. The class number says what they want. Nothing compared the two.
</details>

<details>
<summary>Why is one gate better than a check in each call, if both are correct today?</summary>

Because of the calls that somebody writes next month. With a gate, a forgotten condition shows people too much of their own data. Without it, they see the data of others.
</details>

<details>
<summary>Your test finds no leak. What do you know?</summary>

That the calls it tried are closed for the accounts it used. It says nothing about a call that is missing from its list.
</details>

<details>
<summary>What belongs in the column "What we accept"?</summary>

The damage that is left when everything works as planned, as a number if possible, and agreed by somebody who may accept it.
</details>

## Summary

- A fault hits anywhere. A person looks for the one forgotten door, so "almost everywhere" is not enough.
- Mark where trust changes. What a client sends is a wish. Rights come from the login and your own tables.
- One gate beats sixty checks. Test it by asking for what belongs to others.
- A key's reach is what, how fast, how long, and how soon you notice. One key for each job.
- Data that you deleted cannot leak. Follow every copy, also through a restore.
- Limits also hit honest people. Count for each login, and watch who reaches the limit.
- Write the page before the options are fixed, with a column for what you accept.

**Next: [11.19 Design Case: Search over a Company's Documents](19-design-company-search.md).** Next comes a system in which this question is the whole design: the hard part is not the model. It is who may see what.

## Further reading

All read on 24 December 2026.

- [Broken Object Level Authorization](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/), OWASP. Three short examples, and how to prevent them.
- [OWASP Top 10, 2025](https://top10.owasp.org/2025/). Read the list, and ask of each line where it could sit in your picture.
- [Threat Modeling Manifesto](https://www.threatmodelingmanifesto.org/). Two pages by people who do this for a living.
