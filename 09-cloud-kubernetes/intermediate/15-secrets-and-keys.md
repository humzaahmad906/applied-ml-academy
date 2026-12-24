# 9.15 Secrets and Keys

A cloud access key was committed by mistake. Somebody noticed the same afternoon, deleted the line and committed again. The file is clean, but the key is still in the repository, and it still works.

Two places keep it:

- **Git history.** A commit adds to the past and never edits it. `git log -p -S "AKIA"` finds every change that added or removed that text.
- **Image layers.** If the file was copied into an image and deleted in a later step, it stays in the earlier layer ([lesson 9.5](../beginner/05-container-from-scratch.md)).

So deleting the line fixes nothing. The repair is to **revoke the key**. After that, the copies are harmless, and GitHub says that you then [generally do not need to rewrite the history](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository). Better still is to have no key to lose. This lesson gets you there.

By the end you will be able to:

- replace a stored key with an identity, for a cloud job and for a CI pipeline
- rotate the few secrets that remain without an outage
- build envelope encryption, and explain what changing a master key does and does not do
- say who read a secret, and when

**You need:** [9.10 Who may do what](../beginner/10-identity.md), above all roles and trust. **Time:** about 3 hours with the lab.

Cloud facts and prices were checked on the linked pages on 23 December 2026.

## 1. Four steps, best first

A **secret** is anything that gives access to whoever holds it: a password, an access key, a token. For each one, take the first step on this list that works:

1. **Have no secret.** Give the program an identity, and let the platform hand it credentials that expire.
2. **Keep it in a secrets manager.** The program uses its identity to fetch the secret while it runs.
3. **Let the platform deliver it** as a file or variable from that manager.
4. **Never** in code, in git, in an image, in a build argument or in a log.

Step 1 covers more than people expect: buckets, queues, registries, many managed databases, and access from other clouds and from CI. What remains is mostly somebody else's, such as the API key of an outside company.

If you find yourself storing a password for the secrets manager, go back to step 1.

## 2. How a program proves who it is

Inside the cloud, a machine gets role credentials from its platform. But a CI job on GitHub runs on somebody else's machine. How can AWS trust it without a stored key?

With a signed note. The standard is called **OIDC** (OpenID Connect), and the exchange has four steps:

1. The job asks GitHub for a token. The token holds **claims**, which are facts about the job, and GitHub signs them.
2. The job sends the token to AWS and names the role it wants.
3. AWS checks the signature with GitHub's public keys, then compares the claims with the role's trust policy.
4. If they match, AWS returns credentials for one session.

Nothing is stored in GitHub. A token copied from an old log has expired.

| Claim | Meaning | Example |
|---|---|---|
| `iss` | who signed it | `https://token.actions.githubusercontent.com` |
| `aud` | who it is meant for | `sts.amazonaws.com` |
| `sub` | which job this is | `repo:my-org/shop:ref:refs/heads/main` |

Every GitHub user in the world gets tokens with the same `iss`. The signature only proves that *some* GitHub job is asking. **The condition on `sub` is the whole lock.**

### Work out what a pattern lets in

Which jobs pass each pattern? Use the wildcard rule from 9.10: `*` matches any run of characters, slashes and colons too.

| `sub` of the job | `repo:my-org*` | `repo:my-org/*` | `repo:my-org/shop*` | `repo:my-org/shop:*` | `repo:my-org/shop:ref:refs/heads/main` |
|---|---|---|---|---|---|
| `repo:my-org/shop:ref:refs/heads/main` | yes | yes | yes | yes | yes |
| `repo:my-org/shop:ref:refs/heads/try` | yes | yes | yes | yes | no |
| `repo:my-org/shop:pull_request` | yes | yes | yes | yes | no |
| `repo:my-org/shop-old:ref:refs/heads/main` | yes | yes | yes | no | no |
| `repo:my-org-2/x:ref:refs/heads/main` | **yes** | no | no | no | no |

Look at the last row. `my-org-2` is a different owner, and anyone can register such a name. The first pattern lets them in.

You can test a trust policy before you create it, with `can_assume` from lesson 9.10. Save this file in `code/`, next to `iam_lab.py`:

```python
from iam_lab import can_assume

HOST = "token.actions.githubusercontent.com"
PROVIDER = f"arn:aws:iam::111122223333:oidc-provider/{HOST}"

def passes(pattern, sub):
    trust = {"Statement": [{
        "Effect": "Allow", "Principal": {"Federated": PROVIDER},
        "Action": "sts:AssumeRoleWithWebIdentity",
        "Condition": {"StringEquals": {f"{HOST}:aud": "sts.amazonaws.com"},
                      "StringLike": {f"{HOST}:sub": pattern}}}]}
    return can_assume(trust, ("Federated", PROVIDER), "sts:AssumeRoleWithWebIdentity",
                      {f"{HOST}:aud": "sts.amazonaws.com", f"{HOST}:sub": sub})
```

### The subject changed in 2026

Names can be given up and registered again by someone else, and then the new owner's jobs would carry your old `sub`. So repositories created after 15 July 2026 use a [subject with fixed numbers](https://docs.github.com/en/actions/reference/security/oidc) for owner and repository:

```text
repo:my-org@123456/shop@456789:ref:refs/heads/main
```

Repositories that are renamed or moved after that date change to this form too. A trust policy copied from an older guide then refuses every job. So print the subject first, as the lab does.

Also note that a job which uses a GitHub *environment* has a subject ending in `environment:NAME` **instead of** the branch. Add an environment to a job, and a branch condition stops matching.

## 3. The secrets that remain

For somebody else's API key you need a **secrets manager**: a service that stores the value encrypted, gives it only to allowed identities, keeps versions, and logs each read. In Python, on AWS:

```python
import time
import boto3

class CachedSecret:
    def __init__(self, name, max_age=900):
        self.client = boto3.client("secretsmanager")
        self.name, self.max_age = name, max_age
        self.value, self.read_at = None, float("-inf")

    def get(self, force=False):
        if force or time.monotonic() - self.read_at > self.max_age:
            answer = self.client.get_secret_value(SecretId=self.name)
            self.value, self.read_at = answer["SecretString"], time.monotonic()
        return self.value
```

Without the cache, every prediction waits for one more billed network call. Without the maximum age, the program keeps an old value until someone restarts it. If the outside service answers "wrong key", call `get(force=True)` and try once more. Only once: repeated wrong passwords can lock an account.

### Rotation without an outage

**Rotation** means replacing a secret with a new one. You cannot change every copy at the same moment, so for a while **both values must work**:

1. Create the new value at the service that checks it. The old one stays valid.
2. Store the new value as the current version.
3. Wait until nobody can still be using the old one.
4. Turn the old one off. If something breaks, turn it on again.
5. Delete it.

How long is step 3? Say each program reads the secret again every 15 minutes, and a connection opened with it may live for 60 minutes. The new value is stored at 12:00.

- The unluckiest program read the old value just before 12:00 and keeps it until 12:15.
- Just before 12:15 it opens one more connection, which lives until 13:15.

The overlap must be at least $15 + 60 = 75$ minutes. In general it is the longest cache age plus the longest use. With only 30 minutes, some machines get errors that come and go.

This needs a service that accepts two valid values. For a database, use two users with the same rights and change them in turns. AWS calls this [alternating users](https://docs.aws.amazon.com/secretsmanager/latest/userguide/rotation-strategy.html).

## 4. Envelope encryption

Now the data itself. You have 1,000 objects, 100 GB in total, encrypted. The rule says that the key must change every year.

**The simple way fails.** With one key for everything, a new key means reading, decrypting, encrypting and writing 100 GB. And every machine that reads an object holds the one key that opens them all.

**The fix is two levels of keys:**

- Each object gets its own random **data key**, which encrypts that object.
- One **master key** encrypts the data keys. An encrypted data key is called **wrapped**.
- The wrapped key is stored next to the object. The master key never leaves the key service.

![A master key wraps one data key per object, and the wrapped key is stored beside the data](../images/envelope.svg)

To read an object, you send its wrapped key to the key service. The service checks your permission, unwraps the key, writes a log line and returns the data key. You decrypt the object yourself. The 100 GB never travel to the key service. AWS KMS even limits a direct call: it encrypts at most [4,096 bytes](https://docs.aws.amazon.com/kms/latest/APIReference/API_Encrypt.html).

### The sum

A data key for AES-256 is 32 bytes. Changing the master key means wrapping 1,000 data keys again:

$$
1000 \times 32 = 32{,}000 \text{ bytes} = 32 \text{ KB}
$$

Our format also stores a 12-byte nonce and a 16-byte tag with each wrapped key (both explained below), so 60 bytes each, 60 KB in total. No object is touched.

### Build it

We do not write our own cipher. Bad ciphers pass ordinary tests. We use **AES-GCM** from the `cryptography` package, and build only the envelope around it. From [`code/envelope_lab.py`](../code/envelope_lab.py):

```python
def seal(key, data, context):
    nonce = os.urandom(12)
    return nonce, AESGCM(key).encrypt(nonce, data, context.encode())

def encrypt_object(service, name, data):
    data_key, wrapped = service.new_data_key(name)
    nonce, box = seal(data_key, data, name)
    return {"wrapped": wrapped, "nonce": nonce, "box": box}
```

**The nonce** is a number used once. The same key with the same nonce twice breaks AES-GCM: an attacker can learn how the two texts differ, and can forge messages. The nonce is not secret, but it must not repeat. It has 96 bits, and we pick it at random. How safe is that? With $n$ messages under one key, the chance of any repeat is about $n^2 / (2 \times 2^{96})$. For $n = 2^{32}$, about 4.3 billion:

$$
\frac{2^{64}}{2^{97}} = 2^{-33}
$$

That is about 1 in 8.6 billion, and $2^{32}$ is also the limit that [NIST sets](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-38d.pdf) for random nonces. With a new data key per object, each data key is used once, so we never come near it.

**The tag** is 16 bytes that `encrypt` adds at the end. On decryption it proves that nothing was changed. One flipped bit gives an error, not wrong data.

**The context** is a text that is not encrypted but must be the same on decryption. We use the object's name. Without it, someone who can write to the bucket could swap two encrypted objects, and both would open without an error. KMS has the same idea, called *encryption context*, and it appears in the audit log. So never put anything secret in it.

### Key versions

The wrapped key carries the number of the master key version that made it. `rotate()` adds a version and keeps the old ones, so old envelopes still open. `rewrap()` moves one data key to the current version, inside the service.

> Run it yourself: `python code/envelope_lab.py`

The script encrypts five objects, damages one, swaps two, rotates, moves all but one to the new version, and destroys the old version. Read `check()` line by line and predict each result. The last check matters most: the forgotten object is lost for good.

### What rotation does not do

**"We rotated, so old data is under the new key."** Automatic rotation in AWS KMS creates new key material for *new* data keys. It does not rewrap old ones and [does not re-encrypt data](https://docs.aws.amazon.com/kms/latest/developerguide/rotate-keys.html). Google Cloud KMS [works the same way](https://docs.cloud.google.com/kms/docs/key-rotation).

**"The master key leaked, so we rewrapped everything and are safe."** A thief who has the old master key and copies of the old wrapped keys can unwrap them. The data keys have not changed. After a real leak you need new data keys, which means encrypting the data again.

### What it costs to use

On AWS a key costs [\$1 a month](https://aws.amazon.com/kms/pricing/), and requests cost \$0.03 per 10,000 after the free ones. Take a training set of 1,000,000 small files, each with its own data key:

$$
\frac{1{,}000{,}000}{10{,}000} \times 0.03 = \$3 \text{ per epoch}
$$

In 1,000 shards ([lesson 9.14](14-storage.md)) it is 1,000 requests, or \$0.003. For S3 there is also a *bucket key*, a middle level that AWS says can cut these requests by [up to 99 percent](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucket-key.html).

## 5. Who read it?

After a leak you ask who used the secret, and when. Know in advance what your cloud records:

- **AWS** records every Secrets Manager call in CloudTrail, and the last 90 days can be searched without setup.
- **Azure** Key Vault writes its access log only [after you enable it](https://learn.microsoft.com/en-us/azure/key-vault/general/logging).
- **Google Cloud** treats reading a secret as data access, and those logs are [off by default](https://docs.cloud.google.com/logging/docs/audit) for nearly all services. Turn them on in the same change that creates the first secret.

## 6. The same idea, three names

| | AWS | Azure | Google Cloud |
|---|---|---|---|
| Secrets | Secrets Manager | Key Vault | Secret Manager |
| Master keys | KMS | Key Vault keys | Cloud KMS |
| Names of versions | labels: `AWSCURRENT`, `AWSPREVIOUS`, `AWSPENDING` | a 32-character id per version | numbers 1, 2, 3, and `latest` |
| Deleting a secret | waits at least 7 days, unless you force it | kept 7 to 90 days, 90 by default | a deleted secret cannot be restored; versions can have a delay |
| Deleting a master key | waits 7 to 30 days | the same as secrets | waits 30 days by default |
| Outside identity | OIDC provider and role | federated credential | workload identity pool |

### Where they truly differ

**What a vault holds.** Azure puts secrets, keys and certificates in one vault. AWS and Google Cloud have separate services. So on Azure use the narrow roles, such as "Key Vault Secrets User", or one grant covers all three kinds.

**What delete means.** On Azure the *name* stays taken while the deleted item is kept. A test that creates and deletes the same vault name fails on the second run.

**What `latest` means.** AWS and Azure return the current version if you name none. On Google Cloud you ask for `latest` or a number. With a number, your program will not notice a rotation.

## 7. Lab: a CI job with no stored key (AWS)

> **No cloud account?** Step 1 needs only GitHub. Read the other steps, and say for each lock which job gets in. `python code/envelope_lab.py` shows the part on keys. Nothing later needs this role.

### What this can cost

- **AWS:** identity providers, roles and sessions are [free](https://docs.aws.amazon.com/IAM/latest/UserGuide/introduction.html), idle or not. The role has no permissions, so it cannot create anything that bills.
- **GitHub:** the jobs use a few Actions minutes from your plan.
- **Forgotten for 30 days:** nothing on the bill.
- **If you go further:** a secret costs [$0.40 a month](https://aws.amazon.com/secrets-manager/pricing/) and a KMS key $1 a month, used or not.

Set the budget alert from [9.10](../beginner/10-identity.md) first.

### Step 1: print the subject

In a test repository, add `.github/workflows/keyless.yml`:

```yaml
name: keyless
on: [push]
permissions:
  id-token: write      # lets the job ask for a token
  contents: read
jobs:
  who:
    runs-on: ubuntu-latest
    steps:
      - name: Print the claims, never the token
        run: |
          curl -sS -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
            "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=sts.amazonaws.com" > token.json
          python3 - <<'EOF'
          import base64, json
          part = json.load(open("token.json"))["value"].split(".")[1]
          claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
          print({name: claims[name] for name in ("sub", "aud", "ref", "repository_id")})
          EOF
          rm token.json
```

Push it, open the log and copy `sub`. Everything before `:ref:` is your repository's part. Call it `REPO_PART`.

### Step 2: a loose lock

```bash
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export ISSUER=token.actions.githubusercontent.com
export REPO_PART='repo:...'          # from the log

aws iam create-open-id-connect-provider --url https://$ISSUER --client-id-list sts.amazonaws.com

write_trust() { cat > trust.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
 "Principal":{"Federated":"arn:aws:iam::${ACCOUNT}:oidc-provider/$ISSUER"},
 "Action":"sts:AssumeRoleWithWebIdentity",
 "Condition":{"StringEquals":{"${ISSUER}:aud":"sts.amazonaws.com"},
              "StringLike":{"${ISSUER}:sub":"$1"}}}]}
EOF
}
write_trust "${REPO_PART}:*"
aws iam create-role --role-name ci-keyless --assume-role-policy-document file://trust.json
```

Keep the braces: zsh, the macOS shell, reads `$ACCOUNT:role` differently. If the first command says that the provider exists, someone else in the account uses it. Keep it, and do not delete it at the end.

Add two steps to the job, with your account number:

```yaml
      - uses: aws-actions/configure-aws-credentials@v6
        with:
          role-to-assume: arn:aws:iam::111122223333:role/ci-keyless
          aws-region: us-east-1
      - run: aws sts get-caller-identity
```

For real work, pin the action to a full commit hash and not to `v6`. A tag can be moved to other code, and this step handles your credentials.

Push to `main`, then push the same file to a branch called `try`.

### Step 3: tighten it

```bash
write_trust "${REPO_PART}:ref:refs/heads/main"
aws iam update-assume-role-policy --role-name ci-keyless --policy-document file://trust.json
```

Wait a minute, then push to both branches again. How to read the four runs:

- **Loose lock, both pass:** as intended. Anyone who can push any branch has the role, before any review.
- **Tight lock, `main` passes and `try` fails at the credentials step:** done.
- **Tight lock, both fail:** the subject does not match. Compare it with the log from step 1, letter by letter. Check for the numbers and for an environment.
- **Tight lock, both pass:** the change has not spread yet.

**Baseline:** the old way, an access key in the repository's secrets. It would pass on every branch, before and after step 3, because a key does not know which branch is asking.

### Delete everything

```bash
aws iam delete-role --role-name ci-keyless
aws iam delete-open-id-connect-provider \
  --open-id-connect-provider-arn arn:aws:iam::${ACCOUNT}:oidc-provider/$ISSUER
rm -f trust.json

aws iam list-roles --query "Roles[?RoleName=='ci-keyless'].RoleName"
aws iam list-open-id-connect-providers \
  --query "OpenIDConnectProviderList[?contains(Arn, '$ISSUER')]"
```

Both lists must come back empty. Remove the workflow file too.

### The same in the other two

**Azure.** The trust is a federated credential on a managed identity:

```bash
az identity federated-credential create --name main-only \
  --identity-name ci-keyless --resource-group rg-lab \
  --issuer https://token.actions.githubusercontent.com \
  --subject "${REPO_PART}:ref:refs/heads/main" \
  --audiences api://AzureADTokenExchange
```

*The trap:* the subject must match exactly, including upper and lower case. A wrong one is accepted when you create it, and [fails only at the exchange](https://learn.microsoft.com/en-us/entra/workload-id/workload-identity-federation-create-trust-user-assigned-managed-identity).

**Google Cloud.** A pool holds outside identities, and a provider in it checks their tokens:

```bash
gcloud iam workload-identity-pools create ci --location=global
gcloud iam workload-identity-pools providers create-oidc github \
  --location=global --workload-identity-pool=ci \
  --issuer-uri=https://token.actions.githubusercontent.com/ \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
  --attribute-condition="assertion.repository_id=='456789' && assertion.ref=='refs/heads/main'"
```

*The trap:* the condition belongs to the provider, and the rights are granted elsewhere, to a member of the pool. A second provider added to the same pool later, with a weaker condition, can open the same rights.

Delete with `az identity delete` and `gcloud iam workload-identity-pools delete`.

## 8. Where it breaks

**1. A Kubernetes Secret is not encrypted by its look.** `aHVudGVyMg==` is base64, which is a way of writing bytes and has no key. Anyone can turn it back into `hunter2`. By default these objects are [stored unencrypted](https://kubernetes.io/docs/concepts/configuration/secret/) in the cluster's database, and whoever may create a pod in the namespace can read them through that pod. So never commit the YAML file. Turn on encryption at rest, limit who may read Secrets, and give pods a cloud identity instead: EKS Pod Identity, Microsoft Entra Workload ID, or Workload Identity Federation for GKE.

**2. A secret that never refreshes.** Environment variables are fixed when a process starts. After a rotation, the old value stays until a restart. In Kubernetes a mounted file is updated after a delay, but a variable is not. So make a restart part of the rotation.

**3. Deleting a key with data under it.** Destroying the master key destroys every object it protects, backups included. First *disable* the key and wait for longer than your rarest job, such as a yearly report. Disabling can be undone. Look in the audit log for uses, and only then schedule the deletion.

**4. Two locks, one opened.** To read a secret or an object under your own KMS key, a role may need permission on the item *and* on the key. Look for `kms:Decrypt` in the message.

## Exercises

**1. By hand.** Programs refresh a secret every 10 minutes. A batch job reads it once at the start and runs for up to 6 hours. How long must both values be valid?

*Answer: the batch job decides. It may start just before the change and needs the old value for 6 hours. The programs need only 10 minutes plus their longest connection. So at least 6 hours.*

**2. By hand.** 50,000 objects of 20 MB, one data key each. How much key material do you wrap again when the master key changes, and how much data stays untouched?

*Answer: 50,000 x 32 bytes = 1.6 MB of keys. The data is 50,000 x 20 MB = 1 TB, and none of it moves.*

**3. Find the hole.** A trust policy checks `aud` and has `StringLike` on `sub` with `repo:my-org/*:ref:refs/heads/main`. Who gets in?

*Answer: the `main` branch of every repository in the organisation, including one that an intern creates today. Name the one repository.*

**4. Change the code.** In `encrypt_object` and `decrypt_object`, replace `name` with an empty text in all four calls. Which check in `check()` fails now, and what could an attacker do?

*Answer: the check on swapped objects, because both envelopes are valid. Someone who can write to the bucket could replace a file with another one, with no error.*

## Check yourself

<details>
<summary>A key was pushed to a public repository for two minutes. What do you do first?</summary>

Revoke it. Then read the audit log for its use. Cleaning the history comes last, if at all.
</details>

<details>
<summary>GitHub signs the token. Why is a check of the signature not enough?</summary>

GitHub signs tokens for every user. Only the condition on the subject says that the job is yours.
</details>

<details>
<summary>You rotated the KMS key. Can you delete the old version now?</summary>

No. Old data keys are still wrapped with it. Rewrap them first, disable the old version, wait, then delete.
</details>

## Summary

- The best secret is none. Give programs identities, and let CI prove who it is with a signed token.
- The condition on the subject is the lock. Print the real subject, match one repository and one branch, and test the refusal.
- For secrets that remain, both values must work for the longest cache age plus the longest use.
- Envelope encryption makes a new master key cheap: 32 KB of keys instead of 100 GB of data. It does not repair a leak.
- Disable before you delete, and turn on the read log before you need it.

**Next: [9.16 Queues, Events and Functions](16-queues-and-functions.md).** The parts of a system now trust each other. Next they pass work along, and some messages arrive twice.

## Further reading

- [OpenID Connect in GitHub Actions](https://docs.github.com/en/actions/reference/security/oidc). Every claim and every form of the subject.
- [Authenticated encryption](https://cryptography.io/en/latest/hazmat/primitives/aead/) in the `cryptography` documentation, with its warnings about nonces.
- [Docker build secrets](https://docs.docker.com/build/building/secrets/). For the case where a build really needs a token.
