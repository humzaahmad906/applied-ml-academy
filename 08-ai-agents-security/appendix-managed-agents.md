# Appendix: Managed Agent Services

You have built a loop, tools, a view of the history, a memory, crash recovery, a guard and tests. Then somebody asks: "Our cloud has a service for agents. Can we use that and throw all this away?"

Some of it, yes. This appendix sorts out which part. It looks at two services: **Microsoft Foundry** with its Agent Service, and **Amazon Bedrock AgentCore**. It is not a tour. For each part you built, it asks what the service takes over, and what stays your job.

By the end you will be able to:

- name the parts of an agent that a managed service replaces, and those that it cannot
- say what can cost money before you create anything
- start a small agent on each cloud, delete it again, and leave without starting from zero

**You need:** the lessons of this course that the table points to. Cloud accounts, permissions and bills belong to course 9: see lesson 9.9 (Who may do what) and lesson 9.15 (Reading a cloud bill). There is no script here.

All facts about the services come from the official pages linked below, read on 23 December 2026. Names, prices and commands in this area change every few months. Trust the pages over this text.

## 1. First, what can it cost?

Read this before you create anything. A forgotten test can cost more than the test itself. There are four ways to be surprised.

**The loop runs longer than you think.** AgentCore's managed loop allows [75 rounds and one hour](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-operations.html) for one request by default, and sets no token limit. Use the sum from [8.1](01-the-agent-loop.md): a start of 2,000 tokens that grows by 500 at each step. In 75 steps the model reads

$$
75 \times 2000 + 500 \times \frac{75 \times 74}{2} = 1{,}537{,}500 \text{ tokens}
$$

for one question. With a limit of 10 steps it is 42,500. So set the limit yourself, on every agent.

**Waiting is not always free.** Both services keep a session ready after the last message, for 15 minutes by default. A chat of 2 minutes then holds a machine for 17 minutes, and 88% of that is waiting. The two bill it differently. For your own code, Foundry [bills the processor and memory that you reserved](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/hosted-agents), used or not, until the session is suspended. AgentCore [bills what is consumed](https://aws.amazon.com/bedrock/agentcore/pricing/): the processor costs nothing while the agent waits for a model, but memory still counts. In both cases, end sessions when the work is done, and choose a shorter waiting time.

**Each part has its own bill.** Models, tools, search indexes, stored memories, traces and logs are charged separately. The AgentCore managed loop has no price of its own, and still causes charges in up to seven other places.

**A budget is an alarm and not a brake.** An Azure budget [sends messages and stops nothing](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets), and cost data arrives 8 to 24 hours late. [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html) update up to three times a day. AWS also has a special budget for AI costs, which reacts within minutes and can block new Bedrock requests. Set one up first.

And one habit for both clouds: **put everything for a test in one place that you can delete as a whole.**

## 2. What is replaced, and what stays yours

| You built | Microsoft Foundry | Amazon Bedrock AgentCore | Still yours |
|---|---|---|---|
| The loop (8.1) | *Prompt agent*: you give a model, instructions and tools, and Foundry runs the loop. *Hosted agent*: your code, their machines | *Harness*: a managed loop from a configuration. *Runtime*: your code, their machines | Step limits, and what counts as finished |
| Tools (8.2, 8.3) | *Toolbox*: one MCP address for a set of tools | *Gateway*: turns APIs and functions into MCP tools | Good descriptions, argument checks, errors that help |
| The view (8.4) | Conversations are stored for you | Harness: sliding window, summary, or none | Whether an early limit survives |
| Memory (8.5) | *Memory* (preview): extracts facts, and a model merges conflicts | *Memory*: extracts facts in the background and merges them with old ones | What may be stored, wrong merges, deletion on request |
| Crash recovery (8.8) | Session files and a state store | Session storage, if you set it up | No refund paid twice |
| Sandbox (8.10) | A separate virtual machine for each session | A small virtual machine for each session | What the agent can reach from inside |
| Tests (8.12, 8.13) | Evaluations | *Evaluations* | The tasks, the graders, the pass mark |
| Traces (8.14) | Traces in Application Insights | Traces in CloudWatch | Reading them |
| Permissions (8.22) | An identity for each agent, and roles | *Identity*, and *Policy* on calls through the Gateway | Which actions are allowed, and why |
| Approval (8.22) | MCP tools can ask before each call | A policy can demand an earlier approval | The person, the screen, and what it shows |
| Threat model (8.18) | Content filters | Guardrails inside policies | All of it |

(Sources: the overviews of [Foundry Agent Service](https://learn.microsoft.com/en-us/azure/foundry/agents/overview) and [AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html).)

Read the last column from top to bottom. The services take over machines, storage and connections. They do not take over decisions. No cloud can know that Oddwell must not refund more than was paid.

### Four places to look twice

**A managed memory still has Ana's problem.** AgentCore merges new facts with old ones in the background. Foundry lets a model resolve conflicts, and says that this behaviour [may change during the preview](https://learn.microsoft.com/en-us/azure/foundry/agents/concepts/what-is-memory). Its page also warns that harmful text can end up in memory. So run the update and "never told" cases from [8.5](05-memory.md) against it. Test deletion too: remove a customer, and ask again.

**Isolation protects customers from each other, not you from the agent.** One machine per session means that Ben cannot read Ana's files. It does not stop a fooled agent from sending Ana's address by a tool that it is allowed to use.

**Approval is only half built.** With `require_approval="always"`, a Foundry agent does not call the MCP tool. It returns a request, and *your* application must show it to a person and send back the answer. Microsoft's page also says that a Toolbox [does not enforce this setting](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/tools/model-context-protocol). There, your own agent code must do it. If you switch on the setting and never test it, you may have no gate at all.

**A policy guards one door.** AgentCore [Policy](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/policy.html) is close to our `make_guard`: it sits outside the model, denies by default, and can keep a running total within a session. That is a strong design. But it checks the calls that pass through the Gateway. A tool that your code calls directly never meets it.

## 3. Which one, if any?

The honest first question is not "Azure or AWS?". Most teams are already on one of them, their data is there, and that decides it. The real question is how much to hand over. There are three levels:

1. **Only the model.** Your loop runs on your own machine or container and calls a model in the cloud. This is what `real_model` does. It is easiest to test and to move.
2. **Your code on their agent hosting** (hosted agent, Runtime). You keep the loop and hand over machines, isolation and scaling.
3. **Their loop, your configuration** (prompt agent, harness). Fastest to start. You can change only what the configuration offers.

Two examples of a decision:

- *A small shop with one agent and 50 chats a day.* Level 1. One container is enough, and each extra service is one more thing to understand when something breaks.
- *A company where 200 customers at a time upload files, and the agent runs code on them.* Level 2. Safe isolation for each session is hard to build and easy to get wrong. That is worth paying for.

Level 3 fits a prototype, or an internal helper that only reads. Before you let such an agent change data, ask whether you can put all your rules from 8.22 into the configuration. If not, go to level 2.

Whichever you pick, run the same tasks from [8.12](12-tasks-and-graders.md) on both versions, several times each, as in [8.13](13-repeated-runs.md). The managed one must be at least as good, and you must know what a successful job costs.

## 4. A short path on Azure

This follows two official quickstarts: [set up the resources](https://learn.microsoft.com/en-us/azure/foundry/tutorials/quickstart-create-foundry-resources) and [create a prompt agent](https://learn.microsoft.com/en-us/azure/foundry/agents/quickstarts/prompt-agent). Use a test subscription without any real customer data.

**What can cost money:** the model's tokens, any tool with its own price, and stored traces. A prompt agent has no extra charge of its own, unless you choose the Copilot harness.

1. Create a **resource group** that holds nothing else. It is the folder that you delete at the end.

   ```bash
   az login
   az group create --name oddwell-test --location eastus
   ```

2. Follow the first quickstart to create the Foundry resource, a project and a small model deployment *inside this group*. Copy the project address.
3. Follow the second one to create the agent and chat with it. The core is one call: `project.agents.create_version(...)` with a model name and instructions. Each call makes a new, numbered version, so keep the definition in Git and not only in the portal.
4. Give it one read-only tool. Then run five of your shop tasks and read the traces.

Do not add a tool that changes data until you have seen an approval request arrive in your own application, and have seen a refusal work.

## 5. A short path on AWS

This follows [Get started with AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html). You need Node.js, Python, `uv` and AWS credentials for a test account.

**What can cost money:** the model's tokens, the running sessions, stored memory, and logs and traces in CloudWatch. The template below also creates a memory.

```bash
npm install -g @aws/agentcore
agentcore create --name OddwellTest --template agent-python-strands
cd OddwellTest
agentcore dev --mode browser
```

`create` writes a project with an agent built on the Strands framework. `dev` runs that agent on your computer. The model calls are real and cost money even now. Try your tasks at this point, because each repair is quicker before you deploy.

```bash
agentcore deploy
agentcore invoke --runtime agent --payload '{"prompt":"What does a ladder cost?"}'
```

`deploy` creates the resources in your account. If you leave out `--template` and give only a name, you get the managed harness (level 3) in place of your own code (level 2). In that case set the limits from section 1 at once: `--max-iterations`, `--timeout-seconds` and `--max-tokens`.

## 6. How to leave

Plan the exit on the first day, when it is cheap. Look at what would have to be rebuilt:

| Part | Easy to move? | What helps |
|---|---|---|
| Tools | Yes, if they speak MCP (8.3) | Keep the logic in your own server, and not in the service |
| Instructions and settings | Yes, if you have them as files | Git, and a script that creates the agent |
| Tasks and graders | Yes | Never keep the only copy inside the service |
| Loop | Level 2: mostly. Level 3: you write one | You have one from 8.1 |
| Memory and conversations | Hard | Export them regularly in your own format, with owner and date |
| Permissions and policies | Hard | A written table of rules: who, what, why |

AgentCore can turn a harness into Python code with [`agentcore export harness`](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/harness-export.html). Read the notes that it writes next to the code. Gateway tools, the browser and the managed memory are not carried over, and you must connect them yourself.

A good test: could you run your twelve shop tasks against another model or another cloud within a day? If yes, you are using the service. If no, you live in it. That can be a fine choice, as long as somebody has made it.

## 7. Delete everything

Do this on the same day, even if you plan to continue tomorrow.

**Azure.** Deleting the group deletes all that is in it, so look at the list first:

```bash
az resource list --resource-group oddwell-test --output table
az group delete --name oddwell-test --yes --no-wait
az group exists --name oddwell-test
```

The deletion runs in the background. Repeat the last command until it says `false`. If you connected an Application Insights resource from another group, it is still there. Delete it separately.

**AWS.** Run this in the project folder:

```bash
agentcore remove all --yes
agentcore deploy --yes
```

The first command only empties the project file. **The second one deletes the resources in your account.** It is easy to forget. Then open the console in the same region and look at AgentCore, CloudWatch logs and CloudFormation for anything left over. Resources that you created by hand are not part of the project, so delete those by hand.

On both clouds, look at the bill again two days later. Cost data arrives late, and a line that is still growing shows you what you missed.

## Check yourself

<details>
<summary>A managed service runs your loop, memory and traces. Name three things you still have to write.</summary>

For example: the tasks and graders that say whether it works, the rules for what it may do without a person, and the threat model. A step limit and a plan for deleting customer data also count.
</details>

<details>
<summary>You add a policy that forbids refunds above 60 pounds. Your Python code calls the refund system directly. Is the limit enforced?</summary>

No. The policy checks calls that pass through the Gateway. Send the tool through it, or check the limit in the refund system itself. The second also protects you from every other caller.
</details>

<details>
<summary>You ran `agentcore remove all --yes` and closed the laptop. Are you still paying?</summary>

Possibly. That command changes only the project file. The deployed resources disappear after the next `agentcore deploy --yes`.
</details>

## Summary

- A managed service takes over machines, isolation, storage and connections. Tasks, permissions, approval and the threat model stay yours.
- Before you start: limit the steps, know what waiting costs, set a budget, and remember that most budgets only warn.
- Hand over as little as solves your problem. Test the managed version with the same tasks as your own.
- Keep tools, instructions, tasks and rules in files that you own. Then you can leave.
- Delete on the same day, and look at the bill two days later.

Back to the [final project](28-final-project.md).
