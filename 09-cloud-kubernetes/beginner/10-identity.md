# 9.10 Who May Do What: Identity and Permissions

Your training script reads a file from a bucket. On your laptop it works. You put the same container on a cloud machine, and it stops with `AccessDenied`. The code and the file are the same. What changed is **who is asking**.

On the laptop your own login signed the request. In the cloud the machine's identity signs it, and nobody gave that identity any rights. This lesson shows how the cloud decides, and how to give a job exactly what it needs.

By the end you will be able to:

- predict whether a request will be allowed, by reading the policies
- write a policy evaluator (optional) and use it to test your own policies
- explain trust, roles and temporary credentials
- give a job read access to one folder of one bucket, and prove that it has nothing else

**You need:** [9.9 Renting machines](09-renting-machines.md) for accounts, and basic Python. **Time:** about 3 hours with the lab.

The cloud facts below were checked against the linked pages on 23 December 2026.

## 1. The tempting fix

An `AccessDenied` at six in the evening has a famous cure: attach a policy with "FullAccess" in its name and try again.

The job needed to read one folder. It can now read, overwrite and delete every object in the account, and so can anyone who gets into that container through a bad package. The size of the damage one stolen identity can do is called its **blast radius**, and you just made it the whole account. The better fix starts with a question: *which* rule refused me?

## 2. The four parts of a request

Every call to a cloud, from a console click to a line of Python, becomes one request with four parts:

| Part | Question | Example on AWS |
|---|---|---|
| **Principal** | Who is asking? | the role `ml-reader` |
| **Action** | To do what? | `s3:GetObject` |
| **Resource** | To which thing? | `arn:aws:s3:::ml-data/train/a.csv` |
| **Context** | Under what circumstances? | source address, time, folder asked for |

The long name in the third row is an **ARN** (Amazon Resource Name).

A **policy** is a list of statements. Each statement has an effect (allow or deny), actions, resources, and sometimes a **condition** on the context:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": "s3:GetObject",
     "Resource": "arn:aws:s3:::ml-data/*"},
    {"Effect": "Deny", "Action": "s3:GetObject",
     "Resource": "arn:aws:s3:::ml-data/private/*"}
  ]
}
```

`2012-10-17` names the policy language. It is not a date for you to update.

## 3. How one request is decided

The rule has three lines:

1. If any statement that matches says **deny**, the answer is no. This is an **explicit deny**.
2. Otherwise, if some statement that matches says **allow**, the answer is yes.
3. Otherwise the answer is no. Nobody forbade it, but nobody allowed it. This is an **implicit deny**.

Notice what is missing: order. A deny at the end beats an allow at the start.

Why does deny always win? Because permissions are written by many people in many places. With "deny wins", a rule such as "nobody deletes the backups" stays true whatever anyone adds later.

### Work it out by hand

Take the policy above and three requests.

| Request | Matches the allow? | Matches the deny? | Decision |
|---|---|---|---|
| `s3:GetObject` on `ml-data/train/a.csv` | yes | no | **allow** |
| `s3:GetObject` on `ml-data/private/b.csv` | yes | yes | **explicit deny** |
| `s3:ListBucket` on `ml-data` | no | no | **implicit deny** |

The third row surprises many people. The job may read every file outside `private/`, but it may not ask which files exist. There are two reasons:

- **The action.** Listing is a different action from reading.
- **The resource.** You list a *bucket*, so the resource is `arn:aws:s3:::ml-data`. The pattern `ml-data/*` needs a slash after the name, so it covers objects and never the bucket itself.

So adding `s3:ListBucket` to the first statement changes nothing. You need a statement with the bucket's own ARN.

The two kinds of "no" need different repairs. An implicit deny is fixed by adding an allow. An explicit deny cannot be fixed that way: you must find the deny and change it. AWS error messages often tell you which one you met, with phrases such as "because no identity-based policy allows" or "with an explicit deny" ([access denied messages](https://docs.aws.amazon.com/IAM/latest/UserGuide/troubleshoot_access-denied.html)).

### Conditions

A condition narrows a statement. This one allows listing, but only inside `train/`:

```json
{"Effect": "Allow", "Action": "s3:ListBucket",
 "Resource": "arn:aws:s3:::ml-data",
 "Condition": {"StringLike": {"s3:prefix": "train/*"}}}
```

The logic: different operators and different keys are joined with **and**. Several values for one key are joined with **or**. For negated operators, such as `StringNotEquals`, none of the values may match.

What if the request does not carry the key at all? A positive test then fails, so our allow does not apply when someone lists the bucket without a prefix. A negated test *passes* ([condition operators](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_condition_operators.html)). So "deny if the address is **not** in the office range" also fires when no address is given.

## 4. More than one policy has a say

A real request can meet several kinds of policy:

- **Identity policies** hang on the caller and give rights.
- **Resource policies** hang on the thing, for example on a bucket. They also give rights, and they name who gets them.
- **Limits** give nothing. They only cap what the others can give. On AWS: *service control policies* on whole accounts, and *permissions boundaries* on one identity.

![A request passes three boxes: a matching deny, the limits, then a grant](../images/decision.svg)

A limit that allows everything still grants nothing.

**One account or two?** Inside one account, an allow in the identity policy *or* in the resource policy is normally enough. Across two accounts, *both* sides must allow it ([cross-account logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic-cross-account.html)).

Work through four cases for the same read:

| Identity policy | Bucket policy | Limit | Same account | Two accounts |
|---|---|---|---|---|
| allows | silent | allows | allow | implicit deny |
| silent | allows | allows | allow | implicit deny |
| allows | allows | allows | allow | allow |
| allows | allows | silent | implicit deny | implicit deny |

AWS has exceptions. Role trust and encryption key policies must themselves allow the caller, even inside one account. And a permissions boundary does not cap every grant made by a resource policy. The [full evaluation order](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic_policy-eval-denyallow.html) lists them.

## 5. Roles, trust and temporary credentials

How does a container get an identity at all? The old way was to copy an access key into it. That key works from anywhere, for anyone, until somebody deletes it.

A **role** is an identity without a key. Nobody logs in as a role. An identity that is trusted *takes on* the role for a while and receives credentials that expire. So a role carries two policies:

- the **trust policy** says **who may take the role**
- the **permissions policy** says **what the role may then do**

```json
{"Version": "2012-10-17",
 "Statement": [{"Effect": "Allow",
   "Principal": {"Service": "ec2.amazonaws.com"},
   "Action": "sts:AssumeRole"}]}
```

This trust policy lets the EC2 service take the role on behalf of a virtual machine. The machine asks a local address for credentials, and the cloud's library in your code does it for you and fetches new ones before the old ones expire. You never see a key.

That is also why the same code behaves differently in two places. The library looks in a fixed list of places for credentials and uses the first it finds. On your laptop that is your login. In the cloud it is the role. So start every permission problem with:

```bash
aws sts get-caller-identity
```

It says who the cloud thinks you are. Often the answer is an old key in an environment variable, which was found first.

### What expiry is worth

Suppose a credential leaks at a random moment in its life, and nobody notices.

- A key that is changed every 90 days has on average half its life left: 45 days, or 1,080 hours.
- A role session of one hour has on average half an hour left.

$$
\frac{1080}{0.5} = 2160
$$

The thief's window is 2,160 times shorter, and nobody had to remember to change a key. On AWS a session lasts between 15 minutes and 12 hours, with one hour as the usual default ([AssumeRole](https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRole.html)). Short sessions do not replace small permissions, though: half an hour is enough to delete a bucket.

### People: a second proof at the login

Roles solve the problem for programs. A person still logs in, and a password can be guessed, reused or typed into a false page. **Multi-factor authentication** (MFA) asks for a second proof of another kind: something you *have*, such as a phone or a security key, or something you *are*, such as a fingerprint.

The kinds are not equally strong:

- **A six-digit code** from an app stops a thief who has only your password. But if you type both into a false login page, that page can pass them on to the real one at once. For this reason the US standards office NIST does [not count typed codes as phishing-resistant](https://pages.nist.gov/800-63-4/sp800-63b/authenticators/).
- **A passkey or security key** signs a message that is tied to the real site's name. On a false page the signature is worth nothing, and there is no code to steal. Take this where you can, and register two, so that a lost one does not lock you out.

Start with the root user, or whoever owns the account. AWS now [requires MFA for every root user](https://docs.aws.amazon.com/IAM/latest/UserGuide/enable-mfa-for-root.html). Azure [requires it for people](https://learn.microsoft.com/en-us/entra/identity/authentication/concept-mandatory-multifactor-authentication) who change anything, also from the command line. Google Cloud is [phasing it in](https://docs.cloud.google.com/docs/authentication/mfa-requirement) for its console. All of these rules are for people. A program cannot touch a key, so if a rule stops your nightly job, the job was using a person's login. Give it a role.

A policy can ask for MFA too. In the trust policy of an administrator role, add this to the allow:

```json
"Condition": {"Bool": {"aws:MultiFactorAuthPresent": "true"}}
```

Compare it with the version many people write, a deny when the value is `"false"`:

| Request | Key in the context | Allow if `"true"` | Deny if `"false"` |
|---|---|---|---|
| login with MFA | true | applies | does not apply |
| console login without MFA | false | does not apply | applies |
| long-lived access key | missing | does not apply | **does not apply** |

The last cell is the hole. A positive test fails when the key is missing (section 3), so the deny never stops a stolen access key. AWS itself [warns about it](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-keys.html). Use the allow, or `BoolIfExists` in the deny, which also applies when the key is missing.

## 6. Build the evaluator

> Optional, go deeper: the code. Read on from "Ten decisions" in any case.

The rules fit in a page of Python. The core of [`code/iam_lab.py`](../code/iam_lab.py) is this loop:

```python
def explain(policies, action, resource, context=None):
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
```

A deny returns at once. An allow is only written down, because a deny may still come. `evaluate` returns the decision alone, and [9.18](../intermediate/18-project-batch-scoring.md) uses it to check a whole project before anything is created.

Three details are easy to get wrong:

- **Wildcards are not regular expressions.** In a policy, `*` means any run of characters, `?` exactly one, and a dot is just a dot. So `wildcard` escapes every other character before it builds a pattern. Without that, a bucket called `my.data` would also match `my-data`.
- **Actions ignore upper and lower case. Resources do not.**
- **An unknown condition raises an error.** If the code skipped it, a statement would apply more widely than its author wrote. A security check must never guess.

The evaluator matches an ARN as one string. AWS matches it part by part between the colons. For S3 patterns like ours the result is the same.

### Ten decisions

Here is a fuller policy, `JOB_POLICY` in the script. In words:

- **ReadObjects:** allow `s3:GetObject` on `ml-data/*`
- **ListTrainOnly:** allow `s3:ListBucket` on the bucket, if the prefix is like `train/*`
- **WriteFromOffice:** allow `s3:Put*` on `ml-data/results/*`, if the source address is in `203.0.113.0/24`
- **NeverPrivate:** deny `s3:*` on `ml-data/private/*`

Cover the answers in the last column and decide each one first.

| | Action | Resource | Context | Decision |
|---|---|---|---|---|
| 1 | GetObject | `ml-data/train/a.csv` | | allow |
| 2 | GetObject | `ml-data/private/b.csv` | | explicit deny |
| 3 | ListBucket | `ml-data` | prefix `train/2026/` | allow |
| 4 | ListBucket | `ml-data` | none | implicit deny |
| 5 | PutObject | `ml-data/results/r.json` | from 203.0.113.40 | allow |
| 6 | PutObject | `ml-data/results/r.json` | from 198.51.100.7 | implicit deny |
| 7 | PutObject | `ml-data/private/r.json` | from 203.0.113.40 | explicit deny |
| 8 | DeleteObject | `ml-data/results/r.json` | from 203.0.113.40 | implicit deny |
| 9 | `S3:getobject` | `ml-data/train/a.csv` | | allow |
| 10 | GetObject | `ml-data-backup/a.csv` | | implicit deny |

Look again at number 10. `ml-data/*` does not match `ml-data-backup/a.csv`, because of the slash. If somebody writes `arn:aws:s3:::ml-data*` to save a line, it does match, and the backup is open too.

> Run it yourself: `python code/iam_lab.py --show`

It checks the hand example and names the statement behind each of the ten decisions. Then delete the `NeverPrivate` statement and predict which decisions change before you run it again.

## 7. The same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Identity for a program | IAM role | managed identity | service account |
| Bundle of rights | policy | role definition | role |
| Giving it to someone | attach a policy | role assignment | role binding |
| Where it applies | the resources in the policy | a scope | a resource in the hierarchy |
| A cap from above | service control policy | Azure Policy, partly | deny policy, organisation policy |
| Who may use the identity | trust policy | attaching it, or a federated credential | rights on the service account itself |

### Where they truly differ

**AWS joins JSON documents.** You can say almost anything, and you must read everything to know the result.

**Azure assigns a role at a scope.** The scopes are nested: management group, subscription, resource group, single resource. An assignment is inherited downwards, and rights add up. A small assignment further down cannot take away a large one from above. You cannot simply write a deny of your own: Azure creates deny assignments for certain managed cases, and customer-managed ones were still in private preview ([deny assignments](https://learn.microsoft.com/en-us/azure/role-based-access-control/deny-assignments)). So on Azure you subtract by not granting high up.

**Google Cloud binds roles down a hierarchy** of organisation, folder, project and resource, and those add up too. A separate kind of document, the deny policy, is [checked before any allow](https://docs.cloud.google.com/iam/docs/deny-overview).

## 8. Lab: one job, one folder (AWS)

> **No cloud account?** Do the part "Predict" on paper. Then run `python code/iam_lab.py --show`, which decides ten such requests without a cloud. Nothing later needs this bucket or this role.

### What this can cost

- **While idle:** roles and policies are [free](https://docs.aws.amazon.com/IAM/latest/UserGuide/introduction.html). Three tiny files in S3 cost \$0.023 per GB-month in US East (N. Virginia), so far below one cent.
- **Requests:** \$0.005 per 1,000 writes and lists, \$0.004 per 10,000 reads ([S3 pricing](https://aws.amazon.com/s3/pricing/), 23 December 2026).
- **Forgotten for 30 days:** still below one cent.

Do not turn on the "unused access" analyzer of IAM Access Analyzer for this lab. It costs [\$0.20 per role or user per month](https://aws.amazon.com/iam/access-analyzer/pricing/), for every one in the account.

Set a budget alert first. It warns, it does not stop anything, and it can be [many hours late](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/budgets-managing-costs.html).

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=ml-identity-lab-$ACCOUNT
aws budgets create-budget --account-id $ACCOUNT \
  --budget '{"BudgetName":"course-9","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":50},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"you@example.com"}]}]'
```

### Set up

Use an administrator identity of your own, not the root user of the account. The commands assume `us-east-1`. Keep the braces in `${ACCOUNT}`: zsh reads `$ACCOUNT:role` differently.

```bash
aws s3api create-bucket --bucket $BUCKET --region us-east-1
for key in train/a.csv private/b.csv other/c.csv; do
  echo "toy,data" | aws s3 cp - s3://$BUCKET/$key
done

cat > trust.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"AWS":"arn:aws:iam::${ACCOUNT}:root"},"Action":"sts:AssumeRole"}]}
EOF
cat > job.json <<EOF
{"Version":"2012-10-17","Statement":[
 {"Sid":"ReadTrain","Effect":"Allow","Action":"s3:GetObject",
  "Resource":"arn:aws:s3:::$BUCKET/train/*"},
 {"Sid":"ListTrain","Effect":"Allow","Action":"s3:ListBucket",
  "Resource":"arn:aws:s3:::$BUCKET",
  "Condition":{"StringLike":{"s3:prefix":"train/*"}}},
 {"Sid":"LeftOver","Effect":"Allow","Action":"sqs:ListQueues","Resource":"*"}]}
EOF
aws iam create-role --role-name ml-reader --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name ml-reader --policy-name job --policy-document file://job.json
```

In the trust policy, `:root` means "this account", not "only the root user". The account's own policies then decide who may take the role. The last statement, `LeftOver`, is there on purpose.

### Predict, simulate, then ask for real

Write down your prediction for five requests: read `train/a.csv`, read `private/b.csv`, write to `train/`, list `train/`, list the whole bucket.

The **policy simulator** evaluates policies without sending the request:

```bash
aws iam simulate-principal-policy \
  --policy-source-arn arn:aws:iam::${ACCOUNT}:role/ml-reader \
  --action-names s3:GetObject s3:PutObject \
  --resource-arns arn:aws:s3:::$BUCKET/train/a.csv arn:aws:s3:::$BUCKET/private/b.csv \
  --query 'EvaluationResults[].ResourceSpecificResults[].[EvalResourceName,EvalResourceDecision]'

aws iam simulate-principal-policy \
  --policy-source-arn arn:aws:iam::${ACCOUNT}:role/ml-reader \
  --action-names s3:ListBucket --resource-arns arn:aws:s3:::$BUCKET \
  --context-entries ContextKeyName=s3:prefix,ContextKeyValues=train/,ContextKeyType=string
```

Then take the role and send real requests:

```bash
aws configure set profile.ml-reader.role_arn arn:aws:iam::${ACCOUNT}:role/ml-reader
aws configure set profile.ml-reader.source_profile default   # or your own profile name

aws sts get-caller-identity --profile ml-reader
aws s3api get-object --profile ml-reader --bucket $BUCKET --key train/a.csv out.csv
aws s3api get-object --profile ml-reader --bucket $BUCKET --key private/b.csv out.csv
aws s3api put-object --profile ml-reader --bucket $BUCKET --key train/new.csv
aws s3 ls s3://$BUCKET/train/ --profile ml-reader
aws s3 ls s3://$BUCKET --profile ml-reader
```

How to read it:

- **All three agree:** good, for these requests.
- **You were wrong, the other two agree:** find the statement you misread.
- **The simulator says yes and the real request says no:** the simulator does not fetch the bucket policy for you, and it does not support every kind of organisation limit ([what differs](https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies_testing-policies.html)). Look there.
- **A new role fails, then works a minute later:** permission changes need time to spread. Wait and repeat before you edit anything.

**The honest test includes the refusals.** As a baseline, do the same five with the AWS policy `AmazonS3ReadOnlyAccess` in the simulator. It passes every request that should work, and also some that should not. Asking only "does my job run?" cannot tell the two apart. Count correct decisions, not successes.

### Find the right nobody uses

```bash
JOB=$(aws iam generate-service-last-accessed-details \
  --arn arn:aws:iam::${ACCOUNT}:role/ml-reader --query JobId --output text)
aws iam get-service-last-accessed-details --job-id $JOB \
  --query 'ServicesLastAccessed[].[ServiceNamespace,LastAuthenticated]' --output table
```

Look for a service without a date. It was granted and never used, so it is a candidate to remove. Recent use can take up to four hours to appear, so an empty date right after your requests proves nothing.

The report has a limit. It works per service, and for some management actions. It does [not cover data actions](https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies_last-accessed.html) such as reading an object. It can tell you that SQS is unused, but not that nobody has read `train/` in a year.

### Delete everything

```bash
aws iam delete-role-policy --role-name ml-reader --policy-name job
aws iam delete-role --role-name ml-reader
aws s3 rm s3://$BUCKET --recursive
aws s3api delete-bucket --bucket $BUCKET
aws budgets delete-budget --account-id $ACCOUNT --budget-name course-9   # or keep it
rm -f trust.json job.json out.csv

aws iam list-roles --query "Roles[?RoleName=='ml-reader'].RoleName"
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
```

The last two must come back empty. Also remove the `ml-reader` profile from `~/.aws/config`.

### The same in the other two

**Azure.** Create a managed identity and assign a role that covers *data*, at the scope of one container. The two variables hold the identity's `principalId` and the storage account's `id`:

```bash
az identity create --name ml-reader --resource-group rg-lab
az role assignment create --role "Storage Blob Data Reader" \
  --assignee-object-id $PRINCIPAL_ID --assignee-principal-type ServicePrincipal \
  --scope "$STORAGE_ID/blobServices/default/containers/train"
```

Give each access level its own container. A limit by path needs a condition on the assignment.

*The trap:* managing a storage account and reading its data are separate rights. **Owner** and **Contributor** manage the account but do not include the right to read blobs through your login. However, they may fetch the account's master key, and the `az storage` commands try that key when you leave out `--auth-mode login` ([Azure CLI and blob data](https://learn.microsoft.com/en-us/azure/storage/blobs/authorize-data-operations-cli)). Your test then passes for the wrong reason. Always add `--auth-mode login`.

**Google Cloud.** Create a service account and bind a role on a managed folder, which is a prefix with its own permissions:

```bash
gcloud iam service-accounts create ml-reader
gcloud storage managed-folders create gs://$BUCKET/train
gcloud storage managed-folders add-iam-policy-binding gs://$BUCKET/train \
  --member=serviceAccount:ml-reader@$PROJECT.iam.gserviceaccount.com \
  --role=roles/storage.objectViewer
```

*The trap:* a grant on the project is inherited by every bucket in it, and your narrow binding cannot shrink it. Check the project before you trust the folder. To act as the account without a key, add `--impersonate-service-account` to a command.

Delete the identity, the assignment and the storage in both. On Azure, `az group delete --name rg-lab` removes everything in the group.

## 9. Where it breaks

**1. A trust policy that is too wide.** A perfect permissions policy means nothing if anyone may take the role. `"Principal": {"AWS": "*"}` without a condition invites every AWS account in the world. When you let an outside company in, also require an **external ID**, a value they send with each request. Otherwise another customer of that company could point it at *your* role, the [confused deputy problem](https://docs.aws.amazon.com/IAM/latest/UserGuide/confused-deputy.html).

**2. `iam:PassRole` on everything.** To start a machine or a training job with a role, you need permission to *pass* that role. Someone who may start machines and pass any role can start one with an administrator role, log in to it, and is now the administrator. So always name the roles that may be passed, and the service they may go to with the condition `iam:PassedToService`.

**3. Rights that give rights.** `iam:PutRolePolicy`, `iam:AttachRolePolicy` and `iam:CreateAccessKey` let their holder create more access. Treat each one as administrator access unless a boundary limits it.

**4. "Not found" that means "not allowed".** If you may read objects but not list the bucket, S3 answers a request for a *missing* file with 403, not 404 ([GetObject](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)). It will not reveal whether the file exists. So a typing mistake looks like a permission problem.

## Exercises

**1. By hand.** Add this statement to `JOB_POLICY`: allow `s3:*` on `arn:aws:s3:::ml-data*`. Which of the ten decisions change?

*Answer: 4, 6, 8 and 10 become allow. The pattern now covers the bucket, all its objects and the backup bucket. 2 and 7 stay explicit denies, because deny wins.*

**2. Two accounts.** A role in account A has `s3:GetObject` on a bucket in account B. The bucket policy names a different role. What happens, and who must fix it?

*Answer: implicit deny. Account B must add a statement for the role, because both sides must allow. No change in account A can help.*

**3. A missing key.** A bucket policy says: deny `s3:*` if `aws:SourceIp` `NotIpAddress` `203.0.113.0/24`. A request arrives without a source address in its context. What is the decision?

*Answer: explicit deny. A negated test passes when the key is missing.*

**4. Write one.** A scoring job reads `models/v3.json` and writes under `scores/`. It never lists, never reads scores back, and must only write over an encrypted connection (`aws:SecureTransport` is true). Write the policy and six test requests, three of which must be refused.

*A good answer: allow `s3:GetObject` on exactly `models/v3.json`; allow `s3:PutObject` on `scores/*` with `Bool` `aws:SecureTransport` `true`. Refused: reading `models/v2.json`, reading from `scores/`, writing with `aws:SecureTransport` false.*

## Check yourself

<details>
<summary>A policy allows s3:* on arn:aws:s3:::data/*. Why does listing still fail?</summary>

Listing acts on the bucket itself, arn:aws:s3:::data, and the pattern only covers objects behind the slash.
</details>

<details>
<summary>The code works on your laptop and gets AccessDenied in the cloud. What do you check first?</summary>

Who is asking, with `aws sts get-caller-identity` in both places. Then whether the message says explicit deny or that nothing allows it.
</details>

## Summary

- A request has a principal, an action, a resource and a context. A matching deny wins, otherwise a matching allow is needed, otherwise the answer is no.
- Limits cap and never grant. Inside one account one grant is normally enough. Across accounts both sides must agree.
- Programs get roles, not keys. Credentials that expire shrink a thief's window without anyone remembering to change a key.
- People need a second proof at the login, best a passkey. Programs need a role instead.
- Test the refusals, not only the successes. A policy that is far too wide passes every "does it work?" test.

**Next: [9.11 Infrastructure as Code](11-infrastructure-as-code.md).** One small role took a page of commands, and nobody can see later what they built. There is a better way to write that down.

## Further reading

- [AWS policy evaluation logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html). The complete rules, with flow charts.
- [Google Cloud allow policies](https://docs.cloud.google.com/iam/docs/allow-policies). Bindings and the hierarchy.
- [Passing a role to a service](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_use_passrole.html).
