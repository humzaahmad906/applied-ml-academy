# 9.11 Infrastructure as Code

Your team has a test setup in the cloud: a bucket, a role, a queue (a list of messages between two programs, lesson [9.16](../intermediate/16-queues-and-functions.md)) and a few permissions. Somebody made it by clicking, eight months ago. Now you need a second copy for another region, and nobody can say what is in the first one.

You could put the commands in a script. It works once. This lesson shows why it fails the second time, what replaces it, and how to read the one screen that stands between you and a deleted database.

By the end you will be able to:

- explain why a tool needs three records: the code, the state and the cloud
- say what a crash in the middle of an apply leaves behind (writing a small Terraform is optional)
- find the dangerous line in a plan before you approve it
- say which changes made by hand a plan will never show

**You need:** [9.10 Who may do what](10-identity.md) for roles and policies, and basic Python. **Time:** about 3 hours with the lab.

Tool and cloud facts were checked on the linked pages on 23 December 2026.

## 1. First try: a script

```bash
aws s3api create-bucket --bucket ml-data-example
aws iam create-role --role-name ml-reader --assume-role-policy-document file://trust.json
aws sqs create-queue --queue-name ml-work
```

Run it, and you have a setup. Now four ordinary things happen:

1. **It stops at line 2,** because of a typing mistake. You repair it and run the script again. Does line 1 now fail, do nothing, or make a second bucket?
2. **You want a new tag on the bucket.** The script has only `create`. Now two scripts describe one bucket.
3. **You delete line 3,** because the queue is no longer needed. The queue stays. A script cannot say "this should not exist".
4. **A colleague changes the role by hand.** The script does not know.

A script is a list of **actions**. What you want to write down is the **result**: "there is one bucket with this tag, and one role". A tool should work out the actions. This is called **desired state**, and Kubernetes uses the same idea ([9.19](../intermediate/19-kubernetes-is-a-loop.md)). But Kubernetes compares all the time. The tools in this lesson compare only when you start them.

## 2. Three records

To turn a wish into actions, you compare it with what exists. So why not compare the code with the cloud directly?

Because of the queue in point 3. The cloud has it and the code does not mention it. Was it ours, and should it go? Or does it belong to another team? From two records you cannot tell, and a wrong guess deletes somebody's work.

So the tool keeps a third record, the **state**: a list of what *it* created, with the real id of each thing.

![Plan reads code, state and cloud. Apply changes the cloud, then writes the state.](../images/three-records.svg)

Take one resource and ask three yes-or-no questions:

| In the code? | In the state? | In the cloud? | What the plan says |
|---|---|---|---|
| yes | no | no | create |
| yes | yes | yes, the same | nothing |
| yes | yes | yes, but different | update, or destroy and create |
| yes | yes | no, somebody deleted it | create again |
| no | yes | yes | destroy |
| no | no | yes | **nothing: it is invisible** |
| yes | no | yes | create, which fails or makes a second one |

Remember the last two rows.

The state also remembers which resource depends on which. When you remove two resources from the code, the code can no longer say in which order to delete them. The state can ([purpose of state](https://developer.hashicorp.com/terraform/language/state/purpose)).

### Work one out by hand

The state holds a bucket with the tag `team = search`, and a role. The code now has the same bucket with `team = ranking`, and a queue.

| Resource | Code | State and cloud | Step |
|---|---|---|---|
| bucket | tag `ranking` | tag `search` | update |
| queue | yes | no | create |
| role | no | yes | destroy |

The plan is one to add, one to change, one to destroy. Nobody wrote "destroy the role" anywhere. Somebody removed its lines, perhaps by accident. That is why you read the plan and not only the code.

## 3. Change in place, or destroy and create?

A tag can be changed on a living bucket. Its name cannot: AWS says that [you can't change a bucket's name or Region](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html). Another name means a new bucket, and the old one goes with everything in it. In the [documentation of a resource](https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/s3_bucket), such an attribute is marked **"Forces new resource"**.

A replacement also spreads. Say a service runs with a role, and the role gets a new name:

1. The role must be replaced. Its new id is not known yet.
2. The service points to the role's id. That value will change.
3. If the service cannot swap its role while it lives, it must be replaced too.

One edited word, two resources destroyed and two created, and the service is away in between. With a database, the data is gone too.

## 4. Order

The service needs the role, and the role's policy needs the bucket. Nobody has to write the order down. The code says `${bucket.data.id}`, and that reference *is* the dependency. All references together form a graph.

To get an order, take every resource that waits for nothing, put them in the list, cross them off everyone else's needs, and repeat. This is a **topological sort**. If nothing is free and something is left, two resources need each other, and the tool must refuse. For deletion, walk the same order backwards.

## 5. Build it

> Optional, go deeper: the code of `plan`. Read "Kill it halfway" at the end of this section in any case, and run the script.

[`code/mini_terraform.py`](../code/mini_terraform.py) does all of this against a fake cloud, which is a dictionary. The heart of `plan` is short:

```python
for address in topological_order({a: references(attrs) for a, attrs in config.items()}):
    if address not in now:
        ids[address] = UNKNOWN
        others.append(("create", address, []))
        continue
    wanted, actual = resolve(config[address], ids), now[address]["attrs"]
    changed = sorted(k for k in wanted.keys() | actual.keys() if wanted.get(k) != actual.get(k))
    if not changed:
        continue
    if FORCES_NEW[address.split(".")[0]] & set(changed):
        ids[address] = UNKNOWN              # so resources that point here see a change too
        destroys.append(("destroy", address, changed))
        others.append(("create", address, changed))
    else:
        others.append(("update", address, changed))
destroys += [("destroy", address, []) for address in now if address not in config]
```

- `now` is the state after a **refresh**. The tool reads each resource *in the state* from the cloud, so the comparison uses today's values. It never lists the whole account.
- `UNKNOWN` is what makes a replacement spread. A new id differs from the old one, whatever it will be. Real plans print `(known after apply)` for the same reason.

`plan` changes nothing. `apply` carries out the steps, and it saves the state **after every single step**, not at the end.

### Kill it halfway

**Between two steps.** The bucket exists and the state says so. Plan again, and only the missing steps remain. Terraform works the same way: a failed apply is [not rolled back](https://developer.hashicorp.com/terraform/cli/commands/apply). You repair the cause and apply again.

**Inside a step.** The cloud has made the bucket, and the machine dies before the state is written. Now we are in the last row of the table. The plan says "create", and the cloud answers that the name is taken. You must tell the state about the thing that exists, which is called an **import**.

And if the name were not unique, as with virtual machines? Then the second run *succeeds*. You have two machines, one of them in no state, and it bills until somebody finds it.

> Run it yourself: `python code/mini_terraform.py`

It plays the worked example, the new role name, a new label in the code, drift, and both crashes. Before you run it, write down the steps you expect for each. Compare the *order* too. If your list for "only the label changed" is empty, read section 8 twice.

## 6. The real tool

**Terraform** is the most common tool for this. Its language is HCL. One piece of it:

```hcl
resource "aws_iam_role_policy" "read" {
  name   = "read-train"
  role   = aws_iam_role.reader.id
  policy = local.read_policy
}
```

- A **provider** is a plugin that knows one cloud's API. You pin its version: `~> 6.0` allows 6.75, but not 7.0.
- A **resource** has a type and a label of your choice. Together they form its **address**, `aws_iam_role_policy.read`. The address is the key in the state.
- `aws_iam_role.reader.id` is a reference, and so a dependency. Up to [10 steps run at once](https://developer.hashicorp.com/terraform/cli/commands/apply) when nothing makes them wait.

Four commands do the daily work:

| Command | What it does |
|---|---|
| `terraform init` | downloads the providers and writes their exact versions to `.terraform.lock.hcl`. [Commit that file](https://developer.hashicorp.com/terraform/language/files/dependency-lock) |
| `terraform plan -out=tfplan` | refreshes (reads each resource in the state from the cloud again), compares, prints the steps and saves them |
| `terraform apply tfplan` | carries out exactly the saved steps, without asking again |
| `terraform destroy` | removes everything in the state |

In the plan, `+` is create, `~` is update in place, `-` is destroy, and `-/+` is destroy and then create. **Read the summary line first, and look at the "to destroy" number.** If it is not zero, search for `must be replaced` and `will be destroyed`, and explain each one before you go on.

### Terraform or OpenTofu?

Since 2023 Terraform has had the [Business Source License](https://github.com/hashicorp/terraform/blob/main/LICENSE). You may use it in production, but not sell something that competes with the owner's paid versions. **OpenTofu** is a fork [that aims to stay open source](https://opentofu.org/faq/), under the Linux Foundation. The command is `tofu`, and it reads the same language.

Take the one your colleagues use. One reason to choose OpenTofu is that it can [encrypt the state itself](https://opentofu.org/docs/language/state/encryption/). If you lose that key, you lose the state.

### Modules, and a trap with lists

A **module** is a folder of `.tf` files that you call with inputs, like a function. Use one when you need the same group twice, for example for test and production.

To repeat one resource, there are two ways. `count = 3` makes `bucket[0]`, `bucket[1]` and `bucket[2]`. `for_each` uses names: `bucket["a"]`, `bucket["b"]`, `bucket["c"]`.

Now take the buckets named from the list `[a, b, c]` and remove `a`. With `for_each`, one bucket goes. With `count`:

| Address | Name before | Name after | Step |
|---|---|---|---|
| `bucket[0]` | a | b | replace |
| `bucket[1]` | b | c | replace |
| `bucket[2]` | c | | destroy |

The plan destroys all three and creates two empty ones. Use `for_each` for anything that has a name of its own.

## 7. The state file is the dangerous one

**It holds secrets.** State is [stored as plain text](https://developer.hashicorp.com/terraform/language/state/sensitive-data), and it includes the secret values in your resources. Marking a variable `sensitive` only [hides it on the screen](https://developer.hashicorp.com/terraform/language/manage-sensitive-data). So neither the state nor a saved plan belongs in git. Better, keep the secret out: Terraform 1.11 and later have **write-only arguments**, such as `password_wo` on a database, whose value is sent and not stored. Best is no secret at all ([9.15](../intermediate/15-secrets-and-keys.md)).

**It must be shared.** A lost laptop is a lost state. So a team keeps it in a bucket:

```hcl
terraform {
  backend "s3" {
    bucket       = "example-state-bucket"
    key          = "search/test/terraform.tfstate"
    region       = "us-east-1"
    use_lockfile = true
  }
}
```

**It must be locked.** Without a lock, follow two people who apply at the same moment:

1. Ana reads the state: empty. Ben reads the state: empty.
2. Ana creates a bucket and writes a state with the bucket.
3. Ben creates a queue and writes a state with the queue. Ana's version is gone.

The bucket exists, and no state knows it. This is the lost update from lesson 3.21 (Crashes and two people at once), with a cloud bill. `use_lockfile` lets the second person wait or fail. It is [off by default](https://developer.hashicorp.com/terraform/language/backend/s3), and the older way with a DynamoDB table is deprecated.

**It must be recoverable.** Turn on versioning for the state bucket, as the same page strongly recommends. Create this bucket once, separately, because its own state has nowhere to live yet.

**It should be small.** With one state for everything, a mistake in a test queue is planned next to the production database. Split by what changes together and by who may touch it.

## 8. Renames, drift and things that already exist

**A new label.** You rename `aws_s3_bucket.data` to `aws_s3_bucket.training`, only to make the code nicer. So the old address is gone from the code (destroy) and a new one appeared (create). Terraform [reads it exactly so](https://developer.hashicorp.com/terraform/language/modules/develop/refactoring), unless you tell it:

```hcl
moved {
  from = aws_s3_bucket.data
  to   = aws_s3_bucket.training
}
```

**A seat belt.** For anything that holds data, add `lifecycle { prevent_destroy = true }`. A plan that would destroy it then fails. Know the hole in it: if you remove the whole block from the code, the protection [is removed too](https://developer.hashicorp.com/terraform/language/meta-arguments/lifecycle).

**Things made by hand.** To bring one under control, write an `import` block with the address and the real id. For our old test setup, `terraform plan -generate-config-out=found.tf` even [drafts the code](https://developer.hashicorp.com/terraform/language/import/generating-configuration). That feature is experimental, so read the draft. The import is right when the next plan has nothing to change.

**Drift** is a change that somebody made outside the tool. The lab shows how much of it a plan can see. To look regularly, run `terraform plan -detailed-exitcode` on a schedule: it ends with [0 for no changes, 1 for an error and 2 for changes](https://developer.hashicorp.com/terraform/cli/commands/plan).

Then either apply, which undoes the change, or copy it into the code. Ask first who made it. It may have ended an outage.

## 9. The same idea, three names

Terraform works with all three clouds. Each also has its own tool:

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Own tool | CloudFormation | Bicep | Infrastructure Manager, which runs Terraform |
| The plan | [change set](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/using-cfn-updating-stacks-changesets.html) | [what-if](https://learn.microsoft.com/en-us/azure/azure-resource-manager/bicep/overview) | Terraform's plan |
| The state | kept by the service, per *stack* | no state file | [kept by the service](https://docs.cloud.google.com/infrastructure-manager/docs/overview) |

### Where they truly differ

**Azure has no third record by default.** If you remove a resource from a Bicep file and deploy, the resource [stays](https://learn.microsoft.com/en-us/azure/azure-resource-manager/templates/deployment-modes), because the default mode leaves alone what it does not know. To have it deleted, use a *deployment stack*, which is a list of what is yours. That is a state again, kept by Azure.

Choose the cloud's own tool if you live in one cloud and want nothing to store or lock. Choose Terraform or OpenTofu if you also manage GitHub or a second cloud. The language moves with you. The code does not: an `aws_s3_bucket` never becomes a Google bucket.

## 10. Lab: what does a plan see? (AWS)

> **No cloud account?** Say for each of the three changes below whether a plan will show it, and why. Then read how the lab answers. `python code/mini_terraform.py` plays drift and two crashes without a cloud. Nothing later needs what the lab builds.

**The question.** You make three changes by hand. How many does the plan show?

### What this can cost

- **While idle:** an empty bucket, roles and policies cost nothing. [Budgets with mails are free](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/).
- **Requests:** each plan sends some reads to S3, at \$0.004 per 10,000 ([S3 pricing](https://aws.amazon.com/s3/pricing/), Virginia).
- **Forgotten for 30 days:** \$0, as long as the bucket stays empty.

Set the budget alert from lesson 9.10 first. The lab makes a second one, and deletes it at the end.

### Set up

Install [Terraform](https://developer.hashicorp.com/terraform/install) or [OpenTofu](https://opentofu.org/docs/intro/install/). In an empty folder, write `main.tf`:

```hcl
terraform {
  required_version = ">= 1.11"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

variable "email" { type = string }

data "aws_caller_identity" "me" {}

locals {
  account = data.aws_caller_identity.me.account_id
}

resource "aws_s3_bucket" "data" {
  bucket           = "iac-lab-${local.account}-us-east-1-an"
  bucket_namespace = "account-regional"
  tags             = { project = "iac-lab" }
}

resource "aws_iam_role" "reader" {
  name = "iac-lab-reader"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "sts:AssumeRole",
                   Principal = { AWS = "arn:aws:iam::${local.account}:root" } }]
  })
}

resource "aws_iam_role_policy" "read" {
  name = "read-train"
  role = aws_iam_role.reader.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Action = "s3:GetObject",
                   Resource = "${aws_s3_bucket.data.arn}/train/*" }]
  })
}

resource "aws_budgets_budget" "lab" {
  name         = "iac-lab"
  budget_type  = "COST"
  limit_amount = "5"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  notification {
    comparison_operator        = "GREATER_THAN"
    notification_type          = "ACTUAL"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    subscriber_email_addresses = [var.email]
  }
}
```

A `data` block only reads. The bucket uses the [account regional namespace](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html): its name ends in your account number, the Region and `-an`, and nobody else can ever take it.

```bash
export TF_VAR_email=you@example.com
printf '.terraform/\n*.tfstate*\n*.tfplan\n' > .gitignore
terraform init
terraform plan -out=first.tfplan
```

Count the resources in `main.tf` and check the number against the plan. Then apply, and plan again:

```bash
terraform apply first.tfplan
terraform plan -detailed-exitcode; echo $?
```

This second plan is the baseline and must be empty. If it is not, find out why first.

### Three changes by hand

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=iac-lab-${ACCOUNT}-us-east-1-an

# A: another tag on the bucket
aws s3api put-bucket-tagging --bucket $BUCKET --region us-east-1 \
  --tagging 'TagSet=[{Key=project,Value=by-hand}]'
# B: the role may now read every bucket in the account
aws iam attach-role-policy --role-name iac-lab-reader \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess
# C: a second role
aws iam create-role --role-name iac-lab-by-hand --assume-role-policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"sts:AssumeRole\",\"Principal\":{\"AWS\":\"arn:aws:iam::${ACCOUNT}:root\"}}]}"
```

Predict for each one whether the plan will propose a change. Then run `terraform plan`.

How to read it:

- **A should be there,** as an update in place. The tag is written in the code, so it is compared.
- **C should not be there.** The role is in no state. No plan can show it.
- **B is the one to think about.** The role *is* in the state, and it became far more powerful. But the code says nothing about attached policies, and Terraform then [ignores them](https://registry.terraform.io/providers/hashicorp/aws/latest/docs/resources/iam_role).

So an empty plan means "what I wrote down is as I wrote it". It does not mean "nothing else is there". For rights, that difference matters most.

You can close the hole for this role by writing that there are no attachments:

```hcl
resource "aws_iam_role_policy_attachments_exclusive" "reader" {
  role_name   = aws_iam_role.reader.name
  policy_arns = []
}
```

Apply this. It also puts the tag back and removes the extra policy. Then attach the policy by hand once more, and plan. If the plan reports it, the check works. Apply again to remove it.

### Find the destroy

Change the role's name in the code to `iac-lab-reader-2`, and plan. **Do not apply.** How many resources are destroyed? Follow the words `forces replacement`. Then put the name back.

Now change only the *label* of the bucket everywhere in the code, and plan. Add a `moved` block and plan again. The first plan should destroy a bucket, the second nothing.

### Look into the state

```bash
terraform show -json | python3 -m json.tool | grep -n -i email -A 2
```

Your mail address is there in plain text. A password would be too.

### Delete everything

```bash
aws iam detach-role-policy --role-name iac-lab-reader \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess   # an error is fine if it is gone
terraform destroy
aws iam delete-role --role-name iac-lab-by-hand

aws iam list-roles --query "Roles[?starts_with(RoleName, 'iac-lab')].RoleName"
aws s3api list-buckets --query "Buckets[?starts_with(Name, 'iac-lab')].Name"
aws budgets describe-budgets --account-id $ACCOUNT --query "Budgets[?BudgetName=='iac-lab'].BudgetName"
```

The last three must come back empty or `null`. `terraform destroy` could not remove `iac-lab-by-hand`, because it never knew it. Then delete the folder.

### The same in the other two

The commands stay. The provider block changes: `azurerm` needs an empty `features {}` block and a `subscription_id`, and `google` needs a `project` and a `region`.

For the shared state, use the [`azurerm`](https://developer.hashicorp.com/terraform/language/backend/azurerm) backend with a storage container, or [`gcs`](https://developer.hashicorp.com/terraform/language/backend/gcs) with a bucket. Both support locking without an extra setting.

*The trap on Azure:* things live inside a resource group. If somebody made a resource by hand in your group, the provider [refuses to delete the group](https://registry.terraform.io/providers/hashicorp/azurerm/latest/docs/guides/features-block) by default. It found your case C. Look before you switch the check off.

*The trap on Google Cloud:* each service's API must be switched on in the project first. You can do that in code with `google_project_service`. Do not set its `disable_on_destroy` to `true`: then destroying one setup [switches the API off](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/google_project_service) for the others too. Current versions leave it on by default. Write `false` if older ones may run your code.

## 11. Where it breaks

**The state is lost.** The next plan wants to create everything again. Do not apply. Restore an old version of the file, or import the resources one by one.

**Somebody applies from a laptop with old code.** The plan then "repairs" the newer work of others. Let one place apply: a pipeline that plans on each pull request and applies after the merge. Lesson [9.17](../intermediate/17-from-commit-to-production.md) builds it.

**The plan is fine and the apply fails.** A plan does not know your quota, or a name taken by someone else. Repair and apply again.

## Exercises

**1. By hand.** The code has a queue and a bucket. The state has the bucket and a role. In the cloud there are the bucket (as in the code), a queue with the same name, which somebody made by hand, and no role, because somebody deleted it. What does the plan say, and what happens on apply? (Answer: create the queue. Nothing for the bucket. Nothing for the role either: the refresh finds that it is gone, and the code does not want it. In `mini_terraform.py` the apply fails, because the name is taken. Import the queue.)

**2. Lists.** Buckets come from the list `[a, b, c, d]` with `count`. You remove `c`. What does the plan destroy? (Answer: `bucket[2]` changes from c to d, so it is replaced, and `bucket[3]` is destroyed. Both c and d are destroyed, and one empty d is created.)

**3. Harder (optional, section 5).** Add `prevent_destroy` to `mini_terraform.py`: `plan` raises an error if a protected address would be destroyed. Where do you store the mark, so that it also holds when the lines are removed from the code? (Answer: in the state. Terraform reads it from the code, and that is why its version has the hole.)

## Check yourself

<details>
<summary>The plan says "1 to add, 0 to change, 1 to destroy" after you tidied some names in the code. What happened?</summary>

You changed a label, so the address changed. Add a moved block and plan again.
</details>

<details>
<summary>The plan is empty. Is the account as you described it?</summary>

Only the parts that you wrote down. Resources outside the state, and attachments that your code does not mention, are not shown.
</details>

## Summary

- Three records are compared: code, state and cloud. The state says what is yours.
- Some changes force a new resource, and that spreads along references. Read the number of destroys before anything else.
- The state must be shared, locked, versioned and kept out of git, because it holds secrets.
- An empty plan says nothing about what you never wrote down.

**Next: [9.12 Project 2: One Service on One Server](12-project-one-server.md).** Now you use the whole level at once: one service on one server, built from files, broken by somebody else, and repaired by you.

## Further reading

- HashiCorp, [Purpose of Terraform state](https://developer.hashicorp.com/terraform/language/state/purpose). One page on why the third record exists.
- Microsoft, [Deployment modes](https://learn.microsoft.com/en-us/azure/azure-resource-manager/templates/deployment-modes). What a tool can and cannot do without a state.
