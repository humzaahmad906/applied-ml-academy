# 9.37 Rules for Many Accounts

*An example.* The security team asks one question: "Is any of our buckets open to the internet?" The company has dozens of accounts. Somebody clicks through them for two days, finds one open bucket and closes it. A week later there is a new one.

The two days bought an answer for one afternoon. What the company needs is a rule that holds in every account, also in the one that is opened tomorrow. This lesson is about where such a rule can stand, what each place misses, and how you bring a rule in without stopping everybody.

By the end you will be able to:

- say why a company has many accounts, and draw the tree
- work out what is left of a right after all limits above it
- check a Terraform plan with five rules before it is applied
- bring in a new rule in steps, with numbers
- handle an exception that ends by itself

**You need:** policies from [9.10](../beginner/10-identity.md), plans from [9.11](../beginner/11-infrastructure-as-code.md) and the pipeline from [9.17](../intermediate/17-from-commit-to-production.md). **Time:** about 2.5 hours. **Cost:** none. You need no cloud account.

The code is [`code/policy_lab.py`](../code/policy_lab.py). It was tried only on the two plans in [`code/policy/`](../code/policy/), which were written by hand. It has not seen a real plan or a real account. Sources were read on 24 December 2026.

## 1. Why many accounts?

One account would be easier to look at. But an account is the strongest border that a cloud gives you without extra work. AWS lists [its reasons](https://docs.aws.amazon.com/whitepapers/latest/organizing-your-aws-environment/benefits-of-using-multiple-aws-accounts.html), and four matter most:

- **Rights.** An administrator of the test account is nobody in production.
- **Damage.** A stolen key or a wrong script reaches one account.
- **The bill.** Each account has its own, so nobody argues about whose machine it was.
- **Quotas.** A load test in one account cannot use up the machines that production may start.

Lesson 9.36 had the same thought one size smaller: a namespace is the unit of trust in a cluster. An account is a much thicker wall, since two accounts share no API permissions unless somebody connects them.

The price: every account needs a login, logs, alarms and a budget. With three accounts you do that by hand. With thirty you need a tree.

### The tree

AWS calls the inner boxes *organizational units*, Azure *management groups*, and Google Cloud *folders*. A small one:

![A root with four units, one account in each, and the management account beside it](../images/account-tree.svg)

- `security` holds the logs of all others. Few people may read them, and nobody may change them.
- `production` and `test` hold the same systems, with different people.
- `sandbox` is for trying things, with a small budget.

**Sort by the rules that must hold, not by the chart of departments.** Departments change every year. "Customer data lives here" does not. And put each rule at the *highest place where it is always true*. "Nobody deletes the audit log" is true everywhere, so it belongs at the root. "Nobody deletes a bucket" is true in production only: in a sandbox, deleting is what you want.

## 2. A limit from above

Lesson 9.10 had the word **limit**: a policy that gives nothing and only caps what others can give. On AWS, the limit for a whole account or unit is a *service control policy*. An account has only what [every parent above it](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html) allows.

Our tree has two limits at the root: only the region `us-east-1`, and nobody deletes the audit log. `production` adds: nobody deletes a bucket. Decide five requests by hand.

| Who | Wants | Answer |
|---|---|---|
| admin in `sandbox` | start a machine in `us-east-1` | allowed |
| admin in `sandbox` | the same in another region | denied at the root |
| admin in `production` | delete a bucket | denied at `production` |
| developer without a policy in `production` | read a bucket | denied: a limit is not a grant |
| admin of the **management account** on AWS | delete the audit log | **allowed** |

Row 3 is the point of the whole idea. This person holds "all actions on all resources" in the account, and still cannot do it. They also cannot remove the limit, because it hangs above the account, where they have no rights.

Row 5 is the hole. The management account is the one that owns the organization. AWS says that these limits [do not touch it](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html). So [run nothing there](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_best-practices_mgmt-acct.html): no service, no test, no bucket "for a moment".

### Two traps when you write one

**Allow is needed at every level.** AWS attaches a policy that allows everything to each box. If you replace it at one unit with your own list of denies, nothing is allowed there any more, and all accounts below [stand still](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps_evaluation.html). Add your denies next to it.

**Services without a region.** Suppose that your only region were Frankfurt, and you deny everything else. Calls to IAM [always go to `us-east-1`](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-keys.html), so nobody could change a role again. A rule about regions needs a list of services that it leaves alone. Our example uses `us-east-1`, so it does not show this.

## 3. Three places for a rule

Back to the open bucket. You can stop it at three moments:

| | Before | During | After |
|---|---|---|---|
| Where | a check of the plan, in the pull request | the limit, at the moment of the request | a scan of what exists |
| Sees | the whole change, with tags, sizes and the reason | every request, also clicks and scripts | everything, also what is ten years old |
| Misses | whatever does not go through the pipeline | what exists already, and most of the context | the time until the next scan |
| Its "no" reaches | the author, at the desk, with an explanation | somebody in the middle of a change | the owner, if you find them |

None of the three is enough alone. A plan check is kind, and it is blind to clicks. A limit cannot be avoided, but its message is short: "access denied", perhaps at night, for reasons that the caller cannot see. A scan is complete and always late.

So decide by the size of the risk:

- **Something that you can never take back** (the audit log, public customer data): a limit *and* a scan.
- **Something that costs money or order** (tags, sizes of machines): the plan check, and a scan once a week.
- **Something that is only a taste** (names): no rule. Every rule costs attention, and people who meet ten small ones stop reading the large one.

Better than all three is a start that is already right: a template in which the bucket is closed, the tags are filled in and the region is set. Then nobody meets the rule. Such templates are the smallest useful platform, in lesson [11.28](../../11-system-design/advanced/28-platforms.md). For our bucket the cloud itself has moved this way: on AWS, new buckets [do not allow public access by default](https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html). Somebody has to open one on purpose, and that is easy to see in a plan.

## 4. Five rules over a plan

A saved plan can be read by a program:

```bash
terraform show -json tfplan > plan.json
```

**Never put this file into git.** It shows [sensitive values as plain text](https://developer.hashicorp.com/terraform/cli/commands/show), and it contains the state too.

The part that we need is the list [`resource_changes`](https://developer.hashicorp.com/terraform/internals/json-format). Each entry has an address, a type, and a change with `actions` and the values `before` and `after`. A replacement has two actions, `delete` and `create`.

Our five rules:

1. **public**: no bucket is opened to the public
2. **region**: only `us-east-1`
3. **tags**: `owner` and `course` are filled in
4. **data**: nothing of a type that holds data is deleted
5. **power**: no policy allows `*` on `*`

### On paper first

This is `plan_bad.json`, shortened. Which changes break which rule?

| Change | Action | Values after |
|---|---|---|
| `aws_s3_bucket.reports` | create | `us-east-1`, both tags |
| `aws_s3_bucket_public_access_block.reports` | create | `block_public_policy: false`, `restrict_public_buckets: false` |
| `aws_instance.trainer` | create | `eu-west-1`, only the tag `course` |
| `aws_db_instance.orders` | delete, create | encrypted, both tags |
| `aws_iam_role_policy.ci` | create | `Action: *`, `Resource: *` |
| `aws_sqs_queue.work` | update | a longer waiting time, both tags |

Four of the six break a rule, and there are five findings:

- The second one switches off half of the block, so a bucket policy may open the bucket (**public**).
- The machine breaks two rules, **region** and **tags**.
- The database is the one that people miss. Somebody wanted encryption, which is a good thing. The plan reaches it by deleting the database (**data**). The word "create" next to it makes it look harmless.
- The pipeline's role becomes an administrator (**power**).

The bucket and the queue are fine.

### In code

A rule is a function that takes one change and returns a text, or `None`:

```python
def data_stays(item):
    # A replacement has the actions delete and create, so it is caught too.
    if item["type"] in HOLDS_DATA and "delete" in item["change"]["actions"]:
        return "this type holds data, and the plan deletes it"
    return None
```

`check(plan, exceptions, today)` runs all rules over all changes, and returns the rule, the address, the text and a status. The text is for the author, so it says what to change, not "violation 4".

> Run it yourself: `python code/policy_lab.py`

It decides the five requests of section 2 and names the place that said no. Then it checks both plans. Compare the findings with your paper. If you missed the database, read the column "Action" first next time.

Three limits of such a check, so that you do not trust it too far:

- **A list of types is never complete.** `HOLDS_DATA` has five. A new type of store is not on it until somebody adds it.
- **Some values are known only after the apply.** If a policy contains the id of a bucket that does not exist yet, its text is not in the plan. The script cannot read it, so it says "read it yourself". A check that stays silent about what it did not see is worse than none.
- **It asks about one change at a time.** A bucket and the policy that opens it may come in two pull requests.

At work, you write such rules in a tool with more readers than your own script: Open Policy Agent for plans and clusters, and the policy services of the clouds for limits and scans. The five functions are the same idea.

## 5. Report first, then enforce

You add the rule about tags to the scan. *Example:* it looks at 140 resources, and 23 break the rule.

$$
\frac{23}{140} = 16\%
$$

What happens if you enforce it today? Nothing, at first. The 23 keep running. But each one is stopped at its **next change**, whatever that change is. One of them will be a repair at three in the morning, and the person on call will read a message about tags. You saw this at the end of lesson 9.36, with a Deployment that was accepted earlier.

So go in steps:

1. **Count.** Which resources, and who owns them? Here the rule about tags has a joke in it: what breaks it has no owner written on it. Use the account to find one.
2. **Tell the owners**, with a list for each, and the line of code that repairs it.
3. **Warn** in pull requests. The check prints, and the pipeline goes on.
4. **Enforce for new things.** From now on the number can only fall.
5. **Enforce for all**, on a date that everybody has known for weeks.

`rollout` in the script counts by rule and owner. In the invented scan, 11 belong to `search`, 7 to `ranking`, and 5 to nobody. Two conversations solve $11 + 7 = 18$ of 23. The last 5 are the interesting ones: a resource that nobody claims is often one that nobody needs.

**When do you skip the steps?** When the risk today is larger than the damage of a stop. Close an open bucket with customer data now, and explain afterwards.

For limits, AWS gives the same advice in stronger words: do not attach one to the root [without testing it thoroughly](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html). Make a unit for the test, and move accounts into it in small numbers.

## 6. Exceptions end

The team `search` really must replace that database. The rule is right, and so is the team. So there is an exception, and it has five fields:

```json
{"rule": "data", "address": "aws_db_instance.orders", "owner": "search", "until": "2027-01-15",
 "reason": "the new database is encrypted, and the old one was copied and tested"}
```

It names **one** rule and **one** address, not a whole account. And it has a last day. On 16 January the rule is back, and nobody had to remember anything. The script checks exactly this: on the 15th four findings are left, on the 16th there are five again.

Compare it with the usual way, a line `skip: true` with the comment "temporary". It has no date, so somebody would have to decide to remove it. That is easy to put off, because removing it can only cause trouble.

Azure has this built in: an exemption can carry a date, and after it the entry is [kept for the record, but no longer honoured](https://learn.microsoft.com/en-us/azure/governance/policy/concepts/exemption-structure).

Count your exceptions once a quarter. If one rule has many, the rule is wrong for these cases. Change the rule, and do not renew twenty exceptions.

## 7. The door for emergencies

One morning the login system is broken, and nobody can reach production. Or a limit at the root locks out the tool that manages the limits. For this you keep a second way in: an account that does not depend on the normal login.

- Microsoft advises to have [two or more](https://learn.microsoft.com/en-us/entra/identity/role-based-access-control/security-emergency-access), with a second proof of another kind than your daily one.
- **Its use rings an alarm**, every time, for several people. It should be impossible to use it quietly.
- **It is tested on a fixed day.** The same page says at least every 90 days. An untested door is a wall.

It is not a way around a rule that annoys somebody. After each use, somebody writes down why.

## 8. The same idea, three names

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Tree | organization, units, accounts | management groups, subscriptions, resource groups | organization, folders, projects |
| Limit | service control policy: what identities may do | Azure Policy: what a resource may look like | organization policy: what may be configured |
| Only report | test on a small unit | the effect `audit` | [dry-run mode](https://docs.cloud.google.com/organization-policy/overview) |

### Where they truly differ

**AWS limits the caller.** A service control policy asks "may this identity do this?". It does not reach people from outside your organization whom a bucket policy lets in. AWS has a second kind for the resource side, the resource control policy.

**Azure Policy looks at the resource.** It checks the result [without concern for who made the change](https://learn.microsoft.com/en-us/azure/governance/policy/overview). Somebody may have the right to create a machine and still be stopped, because the machine is in the wrong region. The rule about tags is natural here and clumsy on AWS.

**Google Cloud** separates the questions by name: IAM says *who*, the organization policy says [*what*](https://docs.cloud.google.com/organization-policy/overview). Two details from that page: a policy is inherited, but a project or folder below may have its own, so watch who may write them. And a new policy usually does not touch what exists. That is why you need the scan here too.

If you use two clouds, write the rule once in words, and each limit in the language of its cloud. The plan check can be shared, since Terraform plans have one format. The types in it differ.

## 9. How a rule is made

A rule that arrives as a red build has already lost. Write one page before you write code:

1. **The risk**, with an example of the damage.
2. **The rule**, in one sentence that a new colleague understands.
3. **What it will stop by mistake.** There is always something.
4. **How to get an exception**, from whom, and how fast. An answer in a week means that people go around it.
5. **Who decided**, and who owns the rule now.
6. **When it is looked at again.** A rule without a date is kept because it is there.

This is a decision record, as in lesson [11.25](../../11-system-design/advanced/25-decisions.md). Before the decision, talk to the team that the rule hits hardest. They know case 3 better than you ([11.31](../../11-system-design/advanced/31-influence.md)). Rules about private data in tables have their own lesson, [3.41](../../03-data-engineering/advanced/41-ownership-lineage-privacy.md).

## 10. The lab

**Part 1: predict.** Before each command, say how it ends:

```bash
python code/policy_lab.py check code/policy/plan_good.json --today 2026-12-24; echo $?
python code/policy_lab.py check code/policy/plan_bad.json --today 2026-12-24; echo $?
```

The exit code is what a pipeline reads: 0 goes on, 1 stops. If the program itself crashes, the code is 1 too. That is right: a check that did not run is not a yes.

**Part 2: a sixth rule.** Choose one that your team would want, for example "no machine larger than ..." or "every database is encrypted". Write the function, add it to `RULES`, and write two small plans: one that must pass and one that must fail. Then ask for a third, the one that passes and should not. You will usually find it.

**Part 3: into the pipeline.** Add a job to the workflow of lesson 9.17, and make `build` wait for it with `needs: rules`:

```yaml
rules:
  runs-on: ubuntu-24.04
  steps:
    - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
    - run: python3 code/policy_lab.py check code/policy/plan_good.json --today "$(date +%F)"
```

Then point it at `plan_bad.json` and see that nothing is built. In a real pipeline the plan comes from the step before.

**Part 4, optional: a real plan.** If you built Project 3 ([9.18](../intermediate/18-project-batch-scoring.md)), save its plan, turn it into JSON and check it. The project uses other tags than our rule, so expect findings. If the script stops with an error, a real plan has a form that the toy plans do not have. Repair the rule, and keep the case as a test. Delete `plan.json` afterwards.

## 11. Where it breaks

- **A rule without an owner.** It stops somebody, nobody can explain it, and so somebody switches it off.
- **The author changes the judge.** The check runs from the same pull request that it checks, so a change can edit the rule. Keep the rules in another repository, or require a review by their owner for that folder.
- **People click.** The plan check is green, and the change was made in the console. Compare with the scan. If the two disagree often, take the right to click away in production.
- **A limit at the root stops the tool that could remove the limit.** Test on a small unit, and keep the door of section 7.
- **The number of rules is the goal.** Count open risks and the days until they are closed, not rules.

## Exercises

**1.** The limits above an account allow everything. A developer there has no policy. May they read a bucket?

**2.** Where in the tree do you put "no machine with a GPU"?

**3.** An exception ended yesterday. Today the pipeline of that team stops at an urgent repair. What do you do?

**4.** A plan deletes an empty bucket in `test`, and the rule **data** stops it. Is the rule wrong?

**5. Harder.** Write the rule "no port is open to the whole internet, except 80 and 443". Which two plans test it best?

<details>
<summary>Answers</summary>

1. No. Limits do not give anything. Somebody must grant the right in the account.

2. At `sandbox`, or as a quota of 0 for these machines in that account. Not at the root: production trains on them.

3. Let the repair through, by a new exception of a few days with a name on it, or by the way for emergencies. Then ask why the cause still exists after the last day. Do not switch the rule off for all.

4. It does what it says. The plan does not show whether a bucket is empty. Either let the rule hold only in `production`, or give an exception for this address. If this happens every week, take the first.

5. Look at the address range (`0.0.0.0/0`, and `::/0` for IPv6) and at **both** ends of the port range. The rule passes only if both ends are the same port, and that port is 80 or 443. Test it with 443 to 443, which must pass, and with 0 to 65535, which must fail although it contains 443. A third good test is 80 to 443: both ends look allowed, and 362 other ports are open between them. Also stop the setting "all protocols", which has no ports at all.
</details>

## Check yourself

<details>
<summary>An administrator with all rights in an account cannot delete a bucket. Is something broken?</summary>

Probably not. A limit above the account denies it. Look at the units above before you change policies inside.
</details>

<details>
<summary>The plan check is green for a year. Can a bucket be public?</summary>

Yes. It may be older than the check, or somebody opened it by hand. Only a scan sees both.
</details>

<details>
<summary>16% of your resources break a new rule. Why not enforce it today?</summary>

Each of them would stop at its next change, perhaps during a repair. Find the owners, warn, enforce for new things, then for all.
</details>

<details>
<summary>What makes an exception different from switching the rule off?</summary>

It covers one rule and one thing, it has an owner and a reason, and it ends by itself.
</details>

## Summary

- Many accounts are borders for rights, damage, bills and quotas. Put each rule at the highest place where it is always true.
- A limit never gives a right. On AWS it does not touch the management account, so nothing runs there.
- A rule can stand before, during or after a change. The plan check misses clicks, the limit misses what exists, and the scan is late. Large risks get two.
- In a plan, a replacement is a deletion. Read the actions first.
- Count, tell, warn, enforce for new things, then for all. Exceptions have a last day.

**Next: [9.38 Upgrading a Running Cluster](38-upgrading-a-cluster.md).** The rules are in place, and the platform under them grows old. Next you replace the cluster's version while people use it.

## Further reading

- [Service control policies](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html). What they touch, and the list of what they do not.
- [Azure Policy overview](https://learn.microsoft.com/en-us/azure/governance/policy/overview). Rules about resources, and why to begin with `audit`.
- [Terraform's JSON format](https://developer.hashicorp.com/terraform/internals/json-format). Everything that a rule can read.
