# 6.20 Training on Many GPUs in PyTorch

Try to train a model with 7 billion parameters on one GPU with 80 GB of memory. With the 16 bytes per parameter that we count in section 5, the weights, gradients and optimiser state take

$$
7 \times 10^9 \times 16 = 112 \text{ GB}
$$

before we store a single activation. It does not fit, however small the batch is.

So we must use several GPUs. That brings a second problem: when each GPU holds a part of the model, `torch.save` on one GPU no longer saves the model.

By the end you will be able to:

- work out what each GPU stores and sends, for the main ways of splitting a model
- train with DDP, and prove that it gives the same result as one process
- shard a model with FSDP2, save it, and reload it on a different number of GPUs
- choose a method in a sensible order

**You need:** [lesson 6.7](07-flops-and-memory.md) (memory of a training run), [lesson 6.8](08-training-loop.md) (the training loop) and lesson 5.9 (Modules, data and the training loop), which saves an ordinary checkpoint. **Time:** about 3 hours with the labs.

The code is [`code/ddp_lab.py`](code/ddp_lab.py) and [`code/fsdp_lab.py`](code/fsdp_lab.py). Both use the model from [lesson 6.6](06-transformer-block.md) and run on a CPU, with processes in place of GPUs. PyTorch facts come from the 2.16 documentation, read on 23 December 2026.

## 1. Many copies of one program

A tool called `torchrun` starts the same script several times, once per GPU. Each copy is a **process**, and its number is its **rank**. The number of processes is the **world size**, written $W$. Inside the script, they find each other:

```python
dist.init_process_group("gloo")      # "nccl" on NVIDIA GPUs
rank, world = dist.get_rank(), dist.get_world_size()
```

Every rank runs every line, and they meet at certain calls. If one rank skips such a call, for example because it sits inside `if rank == 0:`, the others wait for it, and the job hangs without an error.

## 2. The calls where ranks meet

These calls are named **collectives**. Suppose a list has $W$ chunks.

| Collective | Before | After |
|---|---|---|
| all-reduce | each rank has its own full list | every rank has the full sum |
| reduce-scatter | each rank has its own full list | each rank has **one chunk** of the sum |
| all-gather | each rank has one chunk | every rank has all chunks |
| all-to-all | each rank has a chunk for every other rank | each rank has the chunks meant for it |

A reduce-scatter followed by an all-gather gives the same result as an all-reduce. A fast all-reduce is built this way.

### An all-reduce by hand

Put three ranks in a ring: 0 sends to 1, 1 to 2, and 2 back to 0.

| | chunk 0 | chunk 1 | chunk 2 |
|---|---|---|---|
| rank 0 | 1 | 2 | 3 |
| rank 1 | 10 | 20 | 30 |
| rank 2 | 100 | 200 | 300 |

**First half: add while passing on.**

- Step 1. Each rank sends the chunk with its own number, and the receiver adds. Now rank 1 has $1 + 10 = 11$ in chunk 0, rank 2 has $20 + 200 = 220$ in chunk 1, and rank 0 has $300 + 3 = 303$ in chunk 2.
- Step 2. Each rank passes on the chunk it just received. Rank 2 now has $11 + 100 = 111$ in chunk 0, rank 0 has $220 + 2 = 222$ in chunk 1, and rank 1 has $303 + 30 = 333$ in chunk 2.

That was the reduce-scatter: each rank owns one finished chunk.

**Second half: copy while passing on.** Two more steps carry the finished chunks around, and everyone ends with 111, 222, 333. Each rank sent 4 chunks of one third of the list. In general, for a list of $S$ bytes:

$$
\text{sent by each rank} = 2 \cdot \frac{W-1}{W} \cdot S
$$

The factor $(W-1)/W$ is 0.875 for eight ranks and never reaches 1. So **each GPU sends less than $2S$, however many GPUs there are.** A reduce-scatter or an all-gather alone costs half. `ring_all_reduce` in the lab does these steps on plain lists.

## 3. Split the data: DDP

Give every rank a full copy of the model and one of $W$ parts of the batch. Each rank runs forward and backward on its part, and then the ranks average their gradients.

This equals one big batch, because the gradient of a mean is the mean of the gradients. With $W$ equal parts:

$$
\nabla \frac{1}{B}\sum_{i=1}^{B} \ell_i = \frac{1}{W} \sum_{r=1}^{W} \left( \nabla \frac{1}{B/W} \sum_{i \in \text{part } r} \ell_i \right)
$$

If all ranks start from the same weights and apply the same averaged gradient, they stay the same. By hand it is one function:

```python
def average_gradients(model):
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= dist.get_world_size()
```

This is correct but slow. It sends many small messages, and nothing until the backward pass is over. PyTorch's **DDP** fixes both. You write `net = DistributedDataParallel(model)` and train `net` as usual.

- **Buckets.** Each message has a fixed start-up cost, so DDP collects gradients into groups, 25 MiB each by [default](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html).
- **Overlap.** The backward pass finishes the last layers first. As soon as a bucket is full, it is sent, while the GPU works on earlier layers.

**What does it cost?** Take 1 billion parameters with 2-byte gradients, so $S = 2$ GB. With 8 GPUs each one sends $2 \times 0.875 \times 2 = 3.5$ GB per step. Over a link of 100 GB per second that is 35 ms. Over 10 GB per second it is 350 ms. (Both speeds are examples.) If the backward pass takes 300 ms, only the first can hide behind it. A larger batch on each GPU lengthens the calculation and not the sending. With a small batch on a slow link, two GPUs can be slower than one.

### Three mistakes that give no error

**1. Every rank reads the same data.** `DistributedSampler` gives each rank its own part. Call `sampler.set_epoch(epoch)` before each epoch, or the order is the same every time. If the data does not divide evenly, the sampler repeats some examples by default, which slightly changes a validation score.

**2. The wrong seed.** The weights must start the same on all ranks (DDP copies them from rank 0). Random choices *during* training, such as dropout, should differ. So build the model with one seed, then set `seed + rank`.

**3. Averaging averages.** The proof above needs parts of equal size. If padding is left out of the loss, ranks can have different numbers of real tokens. Say rank 0 has 4 tokens with mean loss 2.0, and rank 1 has 1 token with loss 7.0. DDP gives:

$$
\frac{2.0 + 7.0}{2} = 4.5 \qquad\text{but the true mean is}\qquad \frac{4 \times 2.0 + 7.0}{5} = 3.0
$$

One token got half of the vote. The fix: all-reduce the token count first, and let each rank use its *summed* loss times $W$, divided by the total count. Here that is $8 \times 2 / 5 = 3.2$ and $7 \times 2/5 = 2.8$, and DDP's average of those is 3.0.

## 4. Test it

> Run it yourself: `torchrun --nproc_per_node=2 ddp_lab.py`

(If the processes cannot connect on a laptop, put `GLOO_SOCKET_IFNAME=lo0` in front of the command on a Mac, or `lo` on Linux. It selects the computer's internal network.)

The lab trains the same small model three ways on the same batches of random tokens: one process with the whole batch, the averaging function above, and DDP. It prints three differences:

- **Gradient against one process, first step.** Expect rounding error, about $10^{-7}$ of the size of the numbers, because the sums are done in another order. Much more means wrong data parts or a missing division.
- **Weights against one process, after 20 steps.** Rounding differences may grow a little with each step.
- **Weights between ranks.** This should be exactly zero. If not, you are training two different models.

We use plain SGD on purpose. AdamW divides each gradient by its own typical size, so where a gradient is almost zero, a rounding error can become a visible step.

## 5. Split the training state: ZeRO

With DDP, every GPU still holds everything. Let us count it, in the layout of the [ZeRO paper](https://arxiv.org/abs/1910.02054) (2019), in bytes per parameter:

| Part | Bytes |
|---|---|
| weights, 16-bit | 2 |
| gradients, 16-bit | 2 |
| optimiser: 32-bit copy of the weights, and Adam's two averages | 4 + 4 + 4 |
| total | 16 |

With 8 GPUs we store all of this 8 times. But the optimiser updates each parameter separately, so each GPU can look after one eighth of them. Cutting something into parts, one per rank, is called **sharding**. ZeRO does it in three stages.

For 1 billion parameters on 8 GPUs, per GPU:

| | Sharded | Sum in GB | GB |
|---|---|---|---|
| DDP | nothing | $2 + 2 + 12$ | 16 |
| Stage 1 | optimiser | $2 + 2 + 12/8$ | 5.5 |
| Stage 2 | and gradients | $2 + (2 + 12)/8$ | 3.75 |
| Stage 3 | and weights | $16/8$ | 2 |

The optimiser is 12 of the 16 bytes, so stage 1 saves the most. Only stage 3 lets the model itself grow beyond one GPU.

**How can a GPU run a layer when it holds an eighth of the weights?** Just before the layer runs, an all-gather collects the rest. After it, they are thrown away. In the backward pass they are collected again. Then a reduce-scatter adds up the gradients and leaves each rank with its own part.

**The price.** Count passes, where one pass is one reduce-scatter or one all-gather of the whole model:

- DDP: one all-reduce, so 2 passes.
- Stages 1 and 2: a reduce-scatter of the gradients, and an all-gather of the updated weights. Again 2.
- Stage 3: an all-gather going forward, another going backward, and a reduce-scatter. 3 passes.

So stage 3 sends $3/2 = 1.5$ times as much as DDP, as the paper also finds. In our example: 5.25 GB per step and not 3.5.

ZeRO does not shrink **activations**. If memory runs out at stage 3, use a smaller batch per GPU or activation checkpointing (lesson 6.7).

## 6. FSDP2: stage 3 in PyTorch

PyTorch's version is called **Fully Sharded Data Parallel**. The old class, `FullyShardedDataParallel`, is [deprecated](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html). The new function, [`fully_shard`](https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html), is often called FSDP2.

```python
mesh = init_device_mesh("cpu", (dist.get_world_size(),))     # "cuda" on GPUs
for block in model.blocks:
    fully_shard(block, mesh=mesh)
fully_shard(model, mesh=mesh)            # the rest: embedding, final norm, head
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)         # after sharding
```

**Blocks first, then the whole model.** Each call makes one group, and a group is collected in one piece. With one group per block, a GPU holds its own shards plus the few blocks in use. One call on the whole model would collect all weights at once.

**The optimiser last.** `fully_shard` replaces each parameter with a **DTensor**: a tensor that knows its full shape and the part that this rank holds. An optimiser made earlier would hold the old parameters.

**Call `model(x)`, not `model.forward(x)`.** Hooks do the collecting, and only the first form runs them.

**How is a tensor cut?** Along its first dimension, with the rule of `torch.chunk`. A matrix with 5 rows on 4 ranks gives parts of 2, 2, 1 and 0 rows. So memory will not fall by exactly $W$.

**Number formats.** On real GPUs you add a policy:

```python
policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
fully_shard(block, mesh=mesh, mp_policy=policy)
```

The shards stay in 32 bits for the optimiser, and only the collected copies are bfloat16. Its bill is 4 (weights) + 4 (gradients) + 8 (Adam) = 16 bytes, the same total as before with a different split. The second setting adds up gradients in 32 bits, which loses less to rounding.

## 7. Saving a model that nobody has

After `fully_shard`, rank 0 holds one part of each matrix. If rank 0 calls `torch.save(model.state_dict())`, the other parts are not in the file.

You could collect everything on rank 0 first. For our 7B model, that is $7 \times 12 = 84$ GB of 32-bit weights and Adam averages in one process, while the other GPUs wait.

Better: **each rank writes its own part, and a small index says where everything is.** This is PyTorch's [Distributed Checkpoint](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html), or **DCP**. A checkpoint is a folder with at least one file per rank and an index named `.metadata`.

```python
dcp.save({"model": get_model_state_dict(model),
          "optim": get_optimizer_state_dict(model, opt),
          "step": step}, checkpoint_id=folder)
```

Every rank makes this call. The two `get_` functions return the names that the model has *without* any splitting, such as `blocks.0.attn.q.weight`, also for the optimiser, which normally numbers its parameters. So the file does not depend on how you trained.

### Loading fills what you give it

`torch.load` returns a new object. With `dcp.load`, you first build the model and optimiser and take their state, and DCP writes the saved values **into** it:

```python
state = {"model": get_model_state_dict(model),
         "optim": get_optimizer_state_dict(model, opt), "step": 0}
dcp.load(state, checkpoint_id=folder)
set_model_state_dict(model, state["model"])
set_optimizer_state_dict(model, opt, state["optim"])
```

The tensors in `state` can be the model's own memory, so a load may seem to work without the two `set_` lines. Keep them: the documentation requires them, because not everything in a state is a tensor.

Filling in place also makes a different number of GPUs possible. Suppose a matrix has 8 rows and was saved by 2 ranks, so file 0 holds rows 0 to 3 and file 1 holds rows 4 to 7. We load it on 3 ranks. By the rule of `torch.chunk`, they want rows 0 to 2, 3 to 5, and 6 to 7. Rank 1 sees in the index that it needs row 3 from file 0 and rows 4 and 5 from file 1. Nobody ever builds the whole matrix.

Three rules from the documentation:

- All ranks must ask for the same names. If they do not, the load can fail or hang.
- Load the optimiser before a `backward()` or after a `step()`, never between the two.
- PyTorch does not promise that a newer version can read these files. Use this format to continue a run, not to keep a model for years. The `get_` and `set_` functions are still marked experimental.

### One file for everyone else

Other tools want a normal file:

- **From the running job:** `get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))`. All ranks must call it. Rank 0 gets the weights in CPU memory, the others an empty dict.
- **Afterwards, in one process:** build the plain model and call `dcp.load` without a process group. This is the `export` function in the lab.

`dcp.async_save`, marked experimental, copies the state to CPU memory and writes it in the background. How often to save is the subject of lesson 11.15 (A training run that will be interrupted). Restarting the job on a cluster is lesson 9.20 (Batch jobs and training on a cluster).

## 8. Test the checkpoint

> Run it yourself: `torchrun --nproc_per_node=2 fsdp_lab.py save`

It trains for 20 steps on 2 processes and saves. Then it trains 20 steps more. It stores the model's scores on one fixed batch at the save and at the end.

> Run it yourself: `torchrun --nproc_per_node=4 fsdp_lab.py resume`

This starts 4 processes with **different** starting weights, so a load that does nothing cannot pass. It reports the largest difference in the scores at three moments:

- **Before the load.** This must be clearly above zero.
- **After the load.** This should be zero, or as small as rounding. If it is large, the weights did not arrive.
- **After training on.** This checks the optimiser. Four ranks add numbers in another order than two, so expect a small difference, not exactly zero. If this one is large while the second is fine, the weights came back but Adam's averages or the step number did not. Resume on 2 processes as well to compare.

> Run it yourself: `python fsdp_lab.py export`

One process reads the shards into a plain model, compares the scores, and writes `model.pt`.

## 9. Split the model itself

FSDP cuts by data. There are other ways.

![Three ways to split a model over two GPUs: by data, inside each layer, and by depth](images/20-three-splits.svg)

### Inside each layer: tensor parallelism

A matrix product can be shared in two ways. Take $x = [1, 2]$ and

$$
W = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}, \qquad xW = [5, 2]
$$

**By columns.** GPU 0 takes column $[1, 2]$ and gets $1 + 4 = 5$. GPU 1 takes column $[0, 1]$ and gets $0 + 2 = 2$. Each has a finished part of the answer.

**By rows.** GPU 0 takes $x_1 = 1$ and row $[1, 0]$, and gets $[1, 0]$. GPU 1 takes $x_2 = 2$ and row $[2, 1]$, and gets $[4, 2]$. The answer is the sum, so it needs an all-reduce.

[Megatron-LM](https://arxiv.org/abs/1909.08053) puts the two in a chain. In the feed-forward part, the first matrix is cut by columns and the second by rows. The parts from the first are exactly the inputs that the second needs, so there is only one all-reduce, at the end. Attention, split by heads, needs one more. That makes two all-reduces per layer going forward and two going backward.

They carry activations. For 4 texts of 4,096 tokens and vectors of 4,096 numbers in 2 bytes, one is $4 \times 4096 \times 4096 \times 2 = 134$ MB. With 32 layers there are 128 of them, about 17 GB per step. The next matrix must wait for each sum. So this cut stays inside one machine, where the links are fastest.

### By depth: pipeline parallelism

GPU 0 takes the first layers, GPU 1 the next ones, and so on. Only the activations at each border are sent: one tensor of 134 MB forward and one back. A slower network between machines can carry that.

The problem is waiting: while GPU 0 works on a batch, the others are idle. So we cut the batch into $m$ small pieces that follow each other. With $P$ stages this takes $m + P - 1$ steps, and each GPU works in $m$ of them. The idle share, called the **bubble**, is

$$
\frac{P - 1}{m + P - 1}
$$

For 4 stages and 8 pieces it is $3/11 = 0.273$. More pieces help, but each becomes smaller and uses the GPU less well. ([GPipe](https://arxiv.org/abs/1811.06965) describes the basic method.)

### By length and by expert

**Context parallelism** cuts the text. Each GPU holds the tokens of one stretch and passes keys and values around a ring, as in [Ring Attention](https://arxiv.org/abs/2310.01889). It is for texts too long for one GPU. **Expert parallelism** puts the experts of a mixture-of-experts model on different GPUs. Tokens travel to their expert and back by all-to-all ([lesson 6.16](16-mixture-of-experts.md)).

## 10. Which one, in which order?

Take the first that works:

1. **The training state and a useful batch fit on one GPU:** DDP.
2. **They do not fit:** FSDP2, one group per block. Add activation checkpointing if activations are the problem.
3. **FSDP2 waits for the network, or one layer is too wide:** add tensor parallelism inside each machine.
4. **There are many machines with a slower network between them:** consider a pipeline across machines, and work out the bubble first.
5. **Single texts are too long:** context parallelism. **The model has experts:** expert parallelism.

One rule is behind the whole list: **put the heaviest traffic on the fastest link.** Go down it only when you have measured the problem.

## 11. Where it breaks

**The loss is printed by rank 0 only.** It is the mean of rank 0's part, not of the batch. All-reduce it before you log it.

**Gradient clipping by hand.** Each rank sees the norm of its own shards. The right norm is the root of the sum of squares over *all* ranks. `torch.nn.utils.clip_grad_norm_` handles FSDP2's DTensors.

**Half a checkpoint.** A job that dies while saving leaves a broken folder. Write to a new folder each time, and delete the old one only after the new one is complete.

## Exercises

**1. The 7B model.** Work out the training state per GPU on 8 GPUs, for DDP and the three stages. Which fit in 80 GB, before activations? (Answer: 112, then $28 + 84/8 = 38.5$, then $14 + 98/8 = 26.25$, then $112/8 = 14$ GB. All but DDP fit.)

**2. The bubble.** You have 4 stages. How many pieces do you need for a bubble below 10%? (Answer: $3/(m+3) < 0.1$ gives $m > 27$, so 28.)

**3. Reading shards.** A matrix with 10 rows was saved by 2 ranks and is loaded by 4. Which rows does each new rank read, and from which file? (Answer: `torch.chunk` gives parts of 3, 3, 3 and 1. File 0 has rows 0 to 4. Rank 0 reads rows 0 to 2 from file 0. Rank 1 reads 3 and 4 from file 0 and 5 from file 1. Rank 2 reads 6 to 8 and rank 3 reads row 9, both from file 1.)

**4. Break the checkpoint.** In `load`, take `"optim"` out of `state`, remove the `set_optimizer_state_dict` line, and run `resume` again. Which of the three numbers should change? (Answer: only the last. The weights are correct, but Adam starts with empty averages.)

## Check yourself

<details>
<summary>The scores after a reload are exact, but the loss jumps when training continues. What do you check?</summary>

The rest of the state: Adam's averages, the step number that sets the learning rate, and the position in the data.
</details>

## Summary

- Data parallelism averages gradients. It equals one big batch when the parts are equal and the ranks start the same.
- The training state is about 16 bytes per parameter. ZeRO stage 3 divides it by the number of GPUs and sends 1.5 times as much.
- With FSDP2: shard each block, then the model, then create the optimiser.
- Save a sharded model with DCP. Each rank writes its part, and any number of ranks can load it. Test the reload.
- Use the simplest method that fits, and keep heavy traffic on fast links.

**Next: [6.21 Quantised inference](21-quantised-inference.md).** We make the weights smaller and see what that costs.

## Further reading

- Rajbhandari et al., [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054) (2019). The three stages and their traffic.
- Narayanan et al., [*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*](https://arxiv.org/abs/2104.04473) (2021). Combining data, tensor and pipeline parallelism.
