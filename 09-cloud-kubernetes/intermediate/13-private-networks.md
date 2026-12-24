# 9.13 Private Networks

A training job starts on a machine in a private subnet. The identity is right: a test showed that the role of the job may read the bucket (roles: lesson [9.10](../beginner/10-identity.md)). The first line of the log says "downloading data", and then nothing happens. No `AccessDenied`, no error, just silence, until a timeout minutes later.

The request never arrived, so nobody could refuse it. This lesson builds the way, without opening the machine to the internet and without paying for every gigabyte.

By the end you will be able to:

- say what makes a subnet public or private
- plan a block of addresses, and count what is really usable
- trace one packet from a job to a bucket, and name the first thing that blocks it
- choose between a NAT gateway and private endpoints, with a sum
- build a private subnet that reaches storage and nothing else, and prove it

**You need:** [9.4 Networks](../beginner/04-networks.md) for blocks, routes and "refused or silent", and [9.10](../beginner/10-identity.md) for roles. **Time:** about 2.5 hours with the lab.

The code is in [`code/vpc_lab.py`](../code/vpc_lab.py). Cloud facts and prices were checked on the linked pages on 23 December 2026.

## 1. The quick fix, and why not

The quick fix is to give the machine a public address and a route to the internet. The download works. But now only a list of firewall rules, which somebody will edit in a hurry one day, stands between the machine and the world. It also opens the way **out**: a bad package can send your training data anywhere.

So the usual design turns it around: no public address, no way in, and only the ways out that the job needs.

## 2. Public or private is one line in a table

A **VPC** (virtual private cloud) is your own network inside the cloud, with a block of private addresses. You cut it into **subnets**, and each subnet has a route table (lesson 9.4).

- An **internet gateway** is the door between the network and the internet.
- A subnet is **public** if its route table sends `0.0.0.0/0` to that door.
- Otherwise it is **private**.

No switch says "private". A machine becomes reachable when its subnet has that route **and** it has a public address. With the route alone, no answer finds its way back.

### How many addresses do you get?

Take `10.0.0.0/24`, which has 256 addresses, and cut it into subnets of `/26`. Each has $2^{32-26} = 64$ addresses, so there are four: starting at 0, 64, 128 and 192.

You cannot use all 64. The cloud keeps some for its router, for DNS and for later:

| Cloud | Kept in each subnet | Usable in a /26 |
|---|---|---|
| AWS | [5: the first four and the last](https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html) | 59 |
| Azure | [5: the first four and the last](https://learn.microsoft.com/en-us/azure/virtual-network/virtual-networks-faq) | 59 |
| Google Cloud | [4: the first two and the last two](https://docs.cloud.google.com/vpc/docs/subnets) | 60 |

Is 59 enough? For machines, often. For Kubernetes on AWS, often not, because the standard network add-on gives [every pod an address from your VPC](https://docs.aws.amazon.com/eks/latest/userguide/managing-vpc-cni.html). Say a node runs 20 pods. It needs $1 + 20 = 21$ addresses. Two nodes take 42. The third would bring it to 63, more than 59. The cluster stops growing although your quota and your budget are fine.

Give clusters a `/20` or more, and keep the blocks of different networks apart (lesson 9.4).

## 3. Two kinds of firewall

AWS has two, and they behave differently.

A **security group** belongs to a machine (more exactly, to its network card). It is a list of what is **allowed**. There are no deny rules. It is [**stateful**](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html): if a request was allowed, its answer is allowed too, whatever the other direction says.

A rule can name another group instead of a block of addresses: "let in whoever carries the group `job`, on port 443". This stays right when machines come and go.

A **network ACL** (access control list) belongs to a subnet. Its rules have numbers, the lowest number that matches decides, and it can deny. It is [**stateless**](https://docs.aws.amazon.com/vpc/latest/userguide/nacl-basics.html): it does not remember the request, so it checks the answer as a new packet.

This causes strange failures. Your job calls port 443 of the bucket. The answer comes back to the port that your own machine picked for this connection, somewhere [between 32768 and 61000](https://docs.aws.amazon.com/vpc/latest/userguide/custom-network-acl.html) on many Linux systems. An ACL that lets in only port 443 looks sensible and throws every answer away.

So do the work with security groups, and leave the default ACL, which allows everything.

## 4. Three ways out of a private subnet

### A NAT gateway: a way to everything

A **NAT gateway** (network address translation) stands in the public subnet with a public address. Private machines send their packets to it. It puts its own address on them, sends them on, and hands the answers back. [Nobody outside can start a connection](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-nat-gateway.html) to the machines behind it.

It has a price for each hour and [for each gigabyte](https://aws.amazon.com/vpc/pricing/), \$0.045 each in the AWS example region. A training set is a lot of gigabytes:

$$
10 \text{ TB} = 10{,}000 \text{ GB}, \qquad 10{,}000 \times 0.045 = 450 \text{ dollars}
$$

That is one read of the data. Four epochs with no cache cost $4 \times 450 = 1{,}800$ dollars, although the bucket is in the same region.

### A gateway endpoint: a way to storage

For S3, AWS has a special door. A **gateway endpoint** adds one line to the route table: "for the addresses of S3 in this region, go to the endpoint". It has [no charge](https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints-s3.html), neither per hour nor per gigabyte. The \$1,800 become zero.

If the table also has `0.0.0.0/0` to a NAT gateway, who wins? The longest prefix (lesson 9.4). The S3 blocks are longer than `/0`, so [storage traffic takes the endpoint](https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html) and the rest takes NAT.

![Two ways from a private job to the same bucket](../images/paths.svg)

### An interface endpoint: a way to one service

Most other services use the second kind, also called a **private endpoint**. It puts a network card into *your* subnet, with one of your private addresses. Behind it is one service, for example the queue. It bills per hour and zone, [\$0.01 each, plus \$0.01 per GB](https://aws.amazon.com/privatelink/pricing/) in Virginia.

Your program does not know that address. It asks DNS for the public name of the service, as always. So the name must give a different answer inside your network. This is **private DNS**. Without it the endpoint bills and is never used: the program still gets the public address, and for that there is no route.

A gateway endpoint does not need this. It leaves DNS alone and catches the public addresses in the route table.

### Which is cheaper?

Compare for one zone and a month of 730 hours.

- **NAT:** the gateway costs $730 \times 0.045 = 32.85$ dollars. Its [public address](https://aws.amazon.com/vpc/pricing/) costs $730 \times 0.005 = 3.65$. Together 36.50, plus 0.045 per GB.
- **Interface endpoints:** each costs $730 \times 0.01 = 7.30$, plus 0.01 per GB.

Five endpoints also cost $5 \times 7.30 = 36.50$. So with up to five services, endpoints are never dearer. With six, they cost 7.30 more per month and save 0.035 on each GB. That pays from $7.30 / 0.035 = 209$ GB a month.

Money is not the only difference. With endpoints and no NAT, the job **cannot** reach the rest of the internet, not even by mistake. But `pip install` fails too, so everything must be in the image already (lesson 9.6).

### Peering: a way to another network

The training data sits in a database in the network of another team. You do not need the internet for that. A **peering** joins two networks, so that their machines talk with private addresses. Making one is [free on AWS](https://docs.aws.amazon.com/vpc/latest/peering/what-is-vpc-peering.html), but traffic between zones or regions is charged.

After both sides agree, there is still no traffic. *Each* side needs a route to the other's block, and the firewalls must allow it. Two rules cause most surprises:

- **The blocks must not overlap.** If both networks are `10.0.0.0/16`, a peering [is refused](https://docs.aws.amazon.com/vpc/latest/peering/vpc-peering-basics.html). So plan the blocks before you need them.
- **It is not passed on.** A is joined to B, and A to C. B still cannot reach C through A. B also cannot use A's NAT gateway or A's gateway endpoint for S3.

So every pair needs its own peering. For $n$ networks that is $n(n-1)/2$, and two routes for each:

$$
4 \text{ networks}: \frac{4 \times 3}{2} = 6, \qquad 10 \text{ networks}: \frac{10 \times 9}{2} = 45
$$

With two or three networks, use peering. With many, put one hub in the middle and connect each network once. On AWS this is a [transit gateway](https://docs.aws.amazon.com/vpc/latest/tgw/what-is-transit-gateway.html), billed per hour for each connection and per gigabyte.

## 5. Trace the packet

Walk along the path and ask at each point. For a job that calls port 443 of a target:

1. **Name.** Which address does DNS give, a public or a private one?
2. **Group of the job.** Is there an outbound rule?
3. **ACL of the job's subnet**, outbound.
4. **Route.** Which line matches with the longest prefix, and where does it point?
5. If it points to NAT: does the *NAT gateway's* subnet have a way out?
6. **ACL and group of the target**, inbound, if the target is inside your network.
7. **The answer.** Both ACLs again, on the high ports.

Then come the questions of lesson 9.10: the role, the bucket policy, and also the **endpoint policy**, which says what may be reached through an endpoint. By default it allows everything.

So the error already tells you where to look:

| You see | It means |
|---|---|
| Silence, then a timeout | The packet did not arrive or the answer did not. Look at the path |
| `AccessDenied` | The path is fine. The request arrived and was judged. Look at policies |

### Let the network tell you: flow logs

A timeout does not say *which* firewall was silent. **Flow logs** do. The cloud writes down each connection at a network card: from where, to where, which ports, how much, and `ACCEPT` or `REJECT`. It never records the content.

Our job at `10.0.0.70` calls the queue's endpoint at `10.0.0.80`. These two lines are invented, and cut to source, destination, the two ports and the decision:

```text
card of the job:       10.0.0.70 10.0.0.80 41000 443 ACCEPT
card of the endpoint:  10.0.0.70 10.0.0.80 41000 443 REJECT
```

The job's side let the packet out, and the endpoint's side threw it away. So repair the endpoint's group. Read other cases in the same way:

| At one card you see | It means |
|---|---|
| request `REJECT` | the group or the ACL there forbids it |
| request `ACCEPT`, answer `REJECT` | an ACL. A group [never stops the answer](https://docs.aws.amazon.com/vpc/latest/userguide/flow-logs-records-examples.html) to a request that it allowed |
| request `ACCEPT`, no answer | this firewall is fine. Look at the route and at the other side |

To record only the refused packets of a subnet, in a bucket:

```bash
aws ec2 create-flow-logs --resource-type Subnet --resource-ids "$SUBNET" --traffic-type REJECT \
  --log-destination-type s3 --log-destination "arn:aws:s3:::$LOG_BUCKET/flow/"
```

They are not live. AWS [collects for up to 10 minutes](https://docs.aws.amazon.com/vpc/latest/userguide/flow-log-records.html) by default and then needs some minutes to deliver. They miss some traffic, such as questions to [Amazon's own DNS server](https://docs.aws.amazon.com/vpc/latest/userguide/flow-logs-limitations.html). And you pay for the volume, so log refused packets all the time, and everything only while you search. `aws ec2 delete-flow-logs --flow-log-ids ID` ends it. The files in the bucket stay.

## 6. The code

`can_connect(source, target, port, network)` does this walk on paper. It uses `route` and `contains` from lesson 9.4. This is the middle part:

```python
hop = route(address, home["routes"])
if hop is None:
    return False, f"route: {src['subnet']} has no route to {address}"
if hop == "internet" and not src.get("public"):
    return False, f"route: goes to the internet gateway, but {source} has no public address"
if hop == "nat":
    nat_routes = network["subnets"][network["nat_subnet"]]["routes"]
    if route(address, nat_routes) != "internet":
        return False, f"route: the NAT gateway sits in {network['nat_subnet']}, which has no way out"
```

It returns `True` and the path, or `False` and the **first** thing that blocks. The NAT check catches a common mistake: a NAT gateway placed in the private subnet, which has no way out itself.

For a group, the code asks whether *any* rule allows. For an ACL, it takes the decision of the *first* rule that matches, and "deny" if none does. Only the ACLs are asked a second time, for the answer.

> Run it yourself: `python code/vpc_lab.py`

It takes one job and three targets (a bucket, a queue, a package index) through seven networks, each changed in one point. **Before you run it, write down open or blocked for all 21 cases.** Then look at three of them:

- **Network 4** has both NAT and the storage endpoint. Which way does the bucket take? If you expected NAT, go back to the longest prefix.
- **Networks 5 and 6** differ only in private DNS. Compare the *address* in the line for the queue.
- **Network 7** has the endpoint and the name, and fails at the endpoint's own group. An endpoint is a network card, so it has a firewall too.

`python code/vpc_lab.py plan` repeats the address sum for the three clouds.

The model knows no IPv6, no endpoint policies and no connections between networks. The real tool is [Reachability Analyzer](https://docs.aws.amazon.com/vpc/latest/reachability/what-is-reachability-analyzer.html). It reads your AWS configuration and names the blocking part, for a charge per analysis.

## 7. Same idea, three names

| Idea | AWS | Azure | Google Cloud |
|---|---|---|---|
| Network | VPC | Virtual network (VNet) | VPC network |
| Firewall at the machine | Security group | Network security group | VPC firewall rules |
| Way out to everything | NAT gateway | NAT Gateway | Cloud NAT |
| Way to storage without internet | Gateway endpoint | Private endpoint | Private Google Access |
| Private address for a service | Interface endpoint | Private endpoint | Private Service Connect |
| Join two networks | VPC peering | [Virtual network peering](https://learn.microsoft.com/en-us/azure/virtual-network/virtual-network-peering-overview) | [VPC Network Peering](https://docs.cloud.google.com/vpc/docs/vpc-peering) |
| Record of connections | VPC Flow Logs | [Virtual network flow logs](https://learn.microsoft.com/en-us/azure/network-watcher/vnet-flow-logs-overview) | [VPC Flow Logs](https://docs.cloud.google.com/vpc/docs/flow-logs), a sample of the packets |

### Where they truly differ

**How far a network reaches.** An AWS VPC belongs to one region, and each subnet lives in one zone. On Azure, the network belongs to one region, and [a subnet spans all its zones](https://learn.microsoft.com/en-us/azure/reliability/reliability-virtual-network). On Google Cloud, [the network is global](https://docs.cloud.google.com/vpc/docs/subnets) and each subnet covers a region. On AWS, three zones therefore mean at least three private subnets.

**Where the firewall hangs.** An AWS security group is attached to a machine. An Azure network security group is attached to a subnet or a network card, has numbered allow *and* deny rules, and remembers connections. Google rules belong to [the whole network and are enforced at each machine](https://docs.cloud.google.com/firewall/docs/firewalls). They select machines by tag or by service account.

**Sharing one network.** Google Cloud can also lend a network out: with [Shared VPC](https://docs.cloud.google.com/vpc/docs/shared-vpc), one project owns the network and its firewalls, and other projects start machines in it. Then there is nothing to peer.

**The default way out.** On Azure, a machine without any public address used to get a hidden way to the internet. For [API versions after 31 March 2026](https://learn.microsoft.com/en-us/azure/virtual-network/ip-services/default-outbound-access), new networks get private subnets by default. Old networks keep the old behaviour, so the same machine may reach the internet in one network and not in another.

## 8. Lab: a private subnet that reaches one thing (AWS)

> **No cloud account?** Read the steps, and say before each test what will answer, refuse or stay silent. `python code/vpc_lab.py` asks the same questions without a cloud. Nothing later needs this network.

### What this can cost

Prices for Virginia ([machine](https://aws.amazon.com/ec2/pricing/on-demand/), [disk](https://aws.amazon.com/ebs/pricing/)). If you forget it for 30 days (720 hours):

| Item | Sum | 30 days |
|---|---|---|
| `t3.micro` | 720 x \$0.0104 | \$7.49 |
| Boot disk, 8 GB | 8 x \$0.08 | \$0.64 |
| VPC, gateway endpoint, [connect endpoint](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/connect-with-ec2-instance-connect-endpoint.html) | no charge | \$0.00 |
| **Total** | | **\$8.13** |

Set the budget alert from [lesson 9.9](../beginner/09-renting-machines.md) first. It warns and stops nothing. We build **no** NAT gateway. One would cost \$36 in 30 days even if no byte passes.

### Step 1. The network, without any door

```bash
export AWS_REGION=us-east-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=ml-network-lab-${ACCOUNT}

VPC=$(aws ec2 create-vpc --cidr-block 10.0.0.0/24 --query Vpc.VpcId --output text)
aws ec2 modify-vpc-attribute --vpc-id "$VPC" --enable-dns-hostnames '{"Value":true}'
SUBNET=$(aws ec2 create-subnet --vpc-id "$VPC" --cidr-block 10.0.0.64/26 --query Subnet.SubnetId --output text)
TABLE=$(aws ec2 create-route-table --vpc-id "$VPC" --query RouteTable.RouteTableId --output text)
aws ec2 associate-route-table --route-table-id "$TABLE" --subnet-id "$SUBNET"

SG=$(aws ec2 create-security-group --group-name lab-10 --description "ssh from itself" \
  --vpc-id "$VPC" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --source-group "$SG"
aws ec2 describe-subnets --subnet-ids "$SUBNET" --query 'Subnets[0].AvailableIpAddressCount'
```

Compare the last number with the sum in section 2. The inbound rule names the group itself: members may use SSH to each other.

### Step 2. A bucket, a role and a machine

```bash
aws s3api create-bucket --bucket "$BUCKET"
echo "toy,data" | aws s3 cp - "s3://$BUCKET/train/a.csv"

aws iam create-role --role-name lab-10 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam put-role-policy --role-name lab-10 --policy-name read --policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"s3:GetObject\",\"Resource\":\"arn:aws:s3:::${BUCKET}/train/*\"}]}"
aws iam create-instance-profile --instance-profile-name lab-10
aws iam add-role-to-instance-profile --instance-profile-name lab-10 --role-name lab-10
sleep 15     # a new role needs a moment

ID=$(aws ec2 run-instances --instance-type t3.micro --subnet-id "$SUBNET" --security-group-ids "$SG" \
  --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --iam-instance-profile Name=lab-10 --metadata-options HttpTokens=required \
  --query 'Instances[0].InstanceId' --output text)
EICE=$(aws ec2 create-instance-connect-endpoint --subnet-id "$SUBNET" --security-group-ids "$SG" \
  --query InstanceConnectEndpoint.InstanceConnectEndpointId --output text)
```

The last command makes a way **in** for you: a small proxy in the subnet that checks your AWS identity. It can take a few minutes. Repeat this until it says `create-complete`, then log in:

```bash
aws ec2 describe-instance-connect-endpoints --instance-connect-endpoint-ids "$EICE" \
  --query 'InstanceConnectEndpoints[0].State'
aws ec2-instance-connect ssh --instance-id "$ID" --os-user ec2-user --connection-type eice
```

### Step 3. The silence

Inside the machine (type your real bucket name):

```bash
B=ml-network-lab-111122223333
getent hosts s3.us-east-1.amazonaws.com
aws s3 cp s3://$B/train/a.csv - --region us-east-1 --cli-connect-timeout 5
```

Predict both first. The name should resolve, because the DNS server is inside the VPC, and [neither firewall filters it](https://docs.aws.amazon.com/vpc/latest/userguide/nacl-basics.html). The download should end in a connection timeout. This is our problem from the start.

### Step 4. One line in the route table

Leave the session open, and work in a second terminal on your laptop (set the same variables there):

```bash
VPCE=$(aws ec2 create-vpc-endpoint --vpc-id "$VPC" --vpc-endpoint-type Gateway \
  --service-name com.amazonaws.us-east-1.s3 --route-table-ids "$TABLE" \
  --query VpcEndpoint.VpcEndpointId --output text)
aws ec2 describe-route-tables --route-table-ids "$TABLE" --query 'RouteTables[0].Routes'
```

Look for a new route with a **prefix list**, a named list of blocks that AWS maintains. Then repeat the download on the machine, and add two more requests:

```bash
aws s3 cp s3://$B/train/a.csv - --region us-east-1 --cli-connect-timeout 5
aws sts get-caller-identity --region us-east-1 --cli-connect-timeout 5
curl --connect-timeout 5 https://pypi.org
```

The first should work, and the other two should time out. The endpoint is a way to S3 in this region, and to nothing else. If the first fails, check that the endpoint has *this* subnet's route table.

### Step 5. Prove the path

To prove *which* way it took, make the bucket refuse every other way. The condition `aws:SourceVpce` holds the ID of the endpoint a request came through:

```bash
cat > only-endpoint.json <<EOF
{"Version":"2012-10-17","Statement":[{"Sid":"OnlyThroughEndpoint","Effect":"Deny","Principal":"*",
 "Action":"s3:GetObject","Resource":"arn:aws:s3:::${BUCKET}/*",
 "Condition":{"StringNotEquals":{"aws:SourceVpce":"${VPCE}"}}}]}
EOF
aws s3api put-bucket-policy --bucket "$BUCKET" --policy file://only-endpoint.json
aws s3 cp "s3://$BUCKET/train/a.csv" -
```

Now read the same object from both places. Your laptop has administrator rights and should get a 403. The machine has a tiny role and should still succeed. How to read the other outcomes:

- **Both succeed:** the policy is not active yet, or it names another bucket. Wait a minute and look at it.
- **Both fail with 403:** the request comes through a different endpoint than the policy says.
- **The machine times out:** this is a path problem again, not a policy.

We deny only `s3:GetObject` on purpose. With `s3:*` you would lock yourself out of the bucket's settings, and could not remove the policy from your laptop.

### Delete everything

Close the session first. The order matters, because each thing holds on to the next.

```bash
aws ec2 terminate-instances --instance-ids "$ID"
aws ec2 wait instance-terminated --instance-ids "$ID"
aws ec2 delete-instance-connect-endpoint --instance-connect-endpoint-id "$EICE"
aws ec2 delete-vpc-endpoints --vpc-endpoint-ids "$VPCE"
sleep 180    # the connect endpoint needs time to disappear
aws ec2 delete-security-group --group-id "$SG"
aws ec2 delete-subnet --subnet-id "$SUBNET"
aws ec2 delete-route-table --route-table-id "$TABLE"
aws ec2 delete-vpc --vpc-id "$VPC"

aws s3api delete-bucket-policy --bucket "$BUCKET"
aws s3 rm "s3://$BUCKET" --recursive
aws s3api delete-bucket --bucket "$BUCKET"
aws iam remove-role-from-instance-profile --instance-profile-name lab-10 --role-name lab-10
aws iam delete-instance-profile --instance-profile-name lab-10
aws iam delete-role-policy --role-name lab-10 --policy-name read
aws iam delete-role --role-name lab-10
rm -f only-endpoint.json

# All three must be empty
aws ec2 describe-vpcs --filters Name=cidr,Values=10.0.0.0/24 --query 'Vpcs[].VpcId'
aws ec2 describe-volumes --filters Name=status,Values=available --query 'Volumes[].VolumeId'
aws s3api list-buckets --query "Buckets[?Name=='$BUCKET'].Name"
```

If a command reports a dependency, the connect endpoint is probably still being deleted. Wait and repeat from there. Your own unused disks, or another network with the same block, appear in the lists too.

### The same in the other two

**Azure.** Storage gets a private endpoint, so DNS is a step of its own. `$STORAGE_ID` is the ID of the storage account:

```bash
az network private-endpoint create -g rg-lab -n pe-blob --vnet-name vnet-lab --subnet private \
  --private-connection-resource-id "$STORAGE_ID" --group-id blob --connection-name blob
az network private-dns zone create -g rg-lab -n privatelink.blob.core.windows.net
az network private-dns link vnet create -g rg-lab -n link --virtual-network vnet-lab \
  --zone-name privatelink.blob.core.windows.net --registration-enabled false
az network private-endpoint dns-zone-group create -g rg-lab --endpoint-name pe-blob -n zg \
  --private-dns-zone privatelink.blob.core.windows.net --zone-name blob
```

*The trap:* the endpoint [does not close the public door](https://learn.microsoft.com/en-us/azure/storage/common/storage-private-endpoints). Do that yourself with `az storage account update --public-network-access Disabled`. Keep using the normal name of the account, not the `privatelink` one. The endpoint bills per hour. `az group delete --name rg-lab` removes everything.

**Google Cloud.** It is a setting of the subnet:

```bash
gcloud compute networks subnets update private --region=us-central1 --enable-private-ip-google-access
```

*The trap:* it opens the way to Google's APIs in general, not only to storage. And it [still needs a route to the default internet gateway](https://docs.cloud.google.com/vpc/docs/configure-private-google-access). If you delete that route to be extra safe, storage stops working. Delete the machine, the subnet and the network at the end.

## 9. Where it breaks

**A private endpoint without private DNS.** Resolve the name on the machine with the problem. If you get a public address, the endpoint is not used. A company's own DNS server may not know the private answer.

**The bucket is in another region.** The gateway endpoint covers only its own region. The rest goes to NAT, if there is one, and to your bill.

**An endpoint is added while a job runs.** AWS warns that the change of route [cuts open connections to S3](https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints-s3.html). Add it between jobs.

**"It is private, so it is safe."** With the default endpoint policy, a bad program can write your data to a stranger's bucket, through your own endpoint. Limit the endpoint to your buckets.

**Private subnet, public image.** The job starts, then hangs before the first line of your code, because the container image comes from a registry it cannot reach. Project [9.18](18-project-batch-scoring.md) solves this with one endpoint per service.

## Exercises

**1. By hand.** You cut `10.1.0.0/22` into `/25` subnets. How many are there, and how many addresses are usable in each on AWS and on Google Cloud?

**2. By hand.** A job reads 3 TB, three times, with no cache. Compare NAT at \$0.045 per GB, an interface endpoint at \$0.01, and a gateway endpoint. Count only the price per GB.

**3. Trace.** A private subnet has the routes `10.0.0.0/24` to local, the S3 blocks to the endpoint, and `0.0.0.0/0` to NAT. The outbound rules of the job's group allow only `10.0.0.0/24`. What happens to a download from S3, and what is the smallest repair?

**4. Code.** Give the private subnet in network 3 an inbound ACL that allows only port 443. Predict the message, then call `can_connect`. Repair the ACL.

<details>
<summary>Answers</summary>

**1.** From /22 to /25 are 3 bits, so $2^3 = 8$ subnets of 128 addresses. Usable: 123 on AWS, 124 on Google Cloud.

**2.** $3 \times 3{,}000 = 9{,}000$ GB. NAT: \$405. Interface endpoint: \$90. Gateway endpoint: \$0.

**3.** Silence. The group has no outbound rule for the public addresses of S3, and the gateway endpoint does not change those addresses. The packet is stopped before the route matters. Add an outbound rule for port 443 to the S3 prefix list, not to `0.0.0.0/0`.

**4.** The answer from the bucket is denied at the high ports. Set `network["subnets"]["private"]["acl_in"]` to `[(100, "allow", "0.0.0.0/0", 443, 443)]` to break it, and add `(110, "allow", "0.0.0.0/0", 32768, 61000)` to repair it.
</details>

## Check yourself

<details>
<summary>A security group has no inbound rules. Can the machine still download a file?</summary>

Yes. The group remembers the outgoing request and lets its answer in. An ACL would not.
</details>

<details>
<summary>Why does a gateway endpoint need no private DNS?</summary>

The program still gets the public address of the service. The route table catches that address and sends it to the endpoint.
</details>

## Summary

- Permission and path are two questions. Silence is about the path. `AccessDenied` means that the path works.
- Public or private is one route. The cloud keeps 4 or 5 addresses in each subnet, and pods can use up the rest.
- Security groups remember connections, ACLs do not. Answers come back on high ports.
- Read storage through a gateway endpoint, not through NAT.
- Interface endpoints need private DNS and an open group of their own.
- Peering joins two networks and is not passed on to a third.
- Flow logs name the side that refused. Prove a path by refusing all the others.

**Next: [9.14 Storage That Feeds a GPU](14-storage.md).** The job now reaches the bucket. With a million small files, it will still keep the GPU waiting.

## Further reading

- [Gateway endpoints](https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html). Routing rules, with diagrams.
- [Private endpoints for Azure Storage](https://learn.microsoft.com/en-us/azure/storage/common/storage-private-endpoints). The DNS answers inside and outside, side by side.
- [Private Google Access](https://docs.cloud.google.com/vpc/docs/private-google-access).
