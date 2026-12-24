# 5.42 Networks on Graphs

An online shop wants to find stolen accounts. Each account is a row in a table: age, number of orders, average basket. Account C looks fine in every column. But C uses the same phone as A and B, and both were blocked last week.

The row does not contain that. The clue is not in the account, it is in **who the account is joined to**. This lesson builds networks that read such joins. It also shows when one extra column in the table does the same job.

By the end you will be able to:

- work out a round of messages on a small graph by hand
- choose between GCN, GraphSAGE and attention by what they lose
- say why more rounds can make a network worse
- find the four ways in which a graph lets the answer leak into a test
- test a graph network against a table with neighbour columns

**You need:** softmax ([5.4](../beginner/04-many-classes.md)), residual connections ([5.19](../intermediate/19-residual-networks.md)), attention ([5.26](../intermediate/26-vision-transformers.md)), and boosted trees ([4.10](../../04-machine-learning/beginner/10-gradient-boosting.md)). **Time:** about 3 hours.

The code is in [`code/graph_lab.py`](../code/graph_lab.py). `python code/graph_lab.py sums` repeats the sums below.

## 1. Why the networks you know do not fit

A **graph** is a set of points, called **nodes**, and lines between some of them, called **edges**. Accounts joined by a shared phone or atoms joined by a bond are graphs. A node can have **features**, which are the columns of its row.

Here is ours. Four accounts, each with one feature:

- A = 2, B = 4, C = 0, D = 6
- edges A-B, A-C, B-C, C-D

How do we give this to a network? The first idea is a table of who is joined to whom, the **adjacency matrix**: 4 rows, 4 columns, 1 for an edge and 0 for none. Flatten it, add the features, and use a network of plain linear layers. It fails twice.

**The size is fixed.** A fifth account needs a new network.

**The order is invented.** Nothing in the shop says that A comes first. Four accounts can be listed in $4 \times 3 \times 2 \times 1 = 24$ orders, and ten accounts in 3,628,800. The network sees different inputs and must learn, order by order, that they mean the same graph.

A convolution does not help either. Its kernel has one weight for "the pixel to the left" and another for "the pixel above". C has three neighbours and D has one, and none of them is to the left.

So we need a layer that works for any number of neighbours and does not care in which order they come. A sum, a mean and a maximum do that.

## 2. One round of messages by hand

Every node sends its number along its edges. Every node then takes the mean of what arrives and its own number.

![One round of messages on a graph with four accounts](../images/messages.svg)

| Node | Collects | First round | Collects | Second round |
|---|---|---|---|---|
| A | 2, 4, 0 | 2 | 2, 2, 3 | 2.33 |
| B | 4, 2, 0 | 2 | 2, 2, 3 | 2.33 |
| C | 0, 2, 4, 6 | 3 | 3, 2, 2, 3 | 2.5 |
| D | 6, 0 | 3 | 3, 3 | 3 |

**The reach grows by one step each round.** A and D are not joined. After the first round A knows nothing about D. Then C passes on a number that contains D's 6. After $k$ rounds, a node has heard from everyone within $k$ steps.

**All nodes use the same rule.** So the layer also works for accounts that did not exist during training.

**The order does not matter.** List the accounts in another order, and you get the same results in that order. The script tests this for every layer below.

This is **message passing** ([Gilmer and others](https://arxiv.org/abs/1704.01212)). A network adds a learned matrix for the features and a function such as ReLU after each round. The rest is a choice of *how to combine the messages*.

In code, we do not store the matrix of who knows whom. With a million accounts it would have $10^{12}$ entries, nearly all zero. We store a list with two rows: where each message starts and where it ends. An edge without a direction appears twice.

```python
def total(messages, target, nodes):
    out = torch.zeros(nodes, *messages.shape[1:], dtype=messages.dtype)
    return out.index_add(0, target, messages)
```

`index_add` adds each message to the row of the node where it ends.

## 3. GCN: a mean that knows about popular nodes

Say 100,000 accounts once used the shop's demo phone, and that phone is a node. A message from it says very little about any one of them. A message from a phone with two users says a lot.

The **graph convolutional network** ([Kipf and Welling](https://arxiv.org/abs/1609.02907)), GCN for short, gives each message a weight. Let $d$ be the number of edges of a node, plus one for itself. The weight from $j$ to $i$ is

$$
\frac{1}{\sqrt{d_i\, d_j}}
$$

It is small if either end is popular. In our graph $d_A = d_B = 3$, $d_C = 4$ and $d_D = 2$. With a learned weight of 1, C gets

$$
\frac{0}{\sqrt{4 \times 4}} + \frac{2}{\sqrt{4 \times 3}} + \frac{4}{\sqrt{4 \times 3}} + \frac{6}{\sqrt{4 \times 2}} = 0 + 0.577 + 1.155 + 2.121 = 3.853
$$

D's message counts more than A's or B's, because D talks to nobody else. The weights add up to 1.181, so this is not exactly a mean.

### What it loses

A GCN pushes a node's own number and its neighbours' numbers through **the same matrix** and adds them up. Afterwards they cannot be told apart.

Take a dating site where most messages go between two groups, coded $+1$ and $-1$. A node with the value $s$ has neighbours with the value $-s$. For a node with one neighbour, $d = 2$ at both ends, and the GCN gives $s/2 - s/2 = 0$. **Both groups get the same answer, 0.** The graph held the full answer, and the layer deleted it. This is the worst case. With four such neighbours at every node, $d = 5$ and the result is $s/5 - 4s/5 = -0.6s$: the groups differ again, but part of the signal is gone.

## 4. GraphSAGE: keep yourself apart

[GraphSAGE](https://arxiv.org/abs/1706.02216) can use two matrices, one for the node itself and one for the mean of its neighbours. The library PyTorch Geometric (PyG) implements this form:

$$
x_i' = W_1 x_i + W_2 \cdot \text{mean of the neighbours}
$$

In the example above, take $W_1 = 1$ and $W_2 = -1$. The result is $s - (-s) = 2s$. If the neighbours are useless, training can push $W_2$ towards 0, and an ordinary network is left.

Many texts say that graph networks need neighbours that are *alike*. That is too simple. They need neighbours that are **informative**. If neighbours are always the opposite, that is as good as always the same. [Platonov and others](https://arxiv.org/abs/2302.11640) tested graphs where joined nodes tend to differ, and report that standard networks almost always beat the ones designed for that case. What no layer can use is a neighbour whose class is a coin flip.

### Sampling

The paper's second idea is about cost. To train on one account with three rounds, you need everyone within three steps. With 50 neighbours each, that can be $1 + 50 + 2{,}500 + 125{,}000 = 127{,}551$ accounts, for one row of the batch.

So take a random sample of 10 neighbours at each step: at most $1 + 10 + 100 + 1{,}000 = 1{,}111$. The mean over 10 is a noisy estimate of the mean over 50.

## 5. Attention on the edges

The GCN fixes the weight of a message from two counts. It cannot learn that a shared phone matters more than a shared city. **Graph attention** learns the weight. Each edge gets a score from the features of both ends, and a softmax over the edges *that arrive at the same node* turns the scores into shares.

*By hand.* A collects from itself, B and C, with values 2, 4 and 0. Say the network gives the scores 0, 2 and 0. The exponentials are 1, 7.389 and 1, with the sum 9.389. The shares are 0.107, 0.787 and 0.107, and A gets

$$
0.107 \times 2 + 0.787 \times 4 + 0.107 \times 0 = 3.36
$$

A trap: the first version, [GAT](https://arxiv.org/abs/1710.10903), builds its score in an order that has a side effect: if one neighbour ranks highest for A, it ranks highest for every other node that sees it too. The choice does not depend on who is asking. [GATv2](https://arxiv.org/abs/2105.14491) swaps two operations and removes the limit. Our `AttentionLayer` is this second version. In PyG, choose `GATv2Conv`.

### Mean, maximum or sum

One more choice. Account P has neighbours with the values 2 and 4. Account Q has 2, 2, 4 and 4.

| | P | Q | Tells them apart? |
|---|---|---|---|
| mean | 3 | 3 | no |
| maximum | 4 | 4 | no |
| sum | 6 | 12 | yes |

If the *number* of neighbours matters, as with atoms in a molecule, use a sum. [Xu and others](https://arxiv.org/abs/1810.00826) prove how much a network can tell apart with each, and build GIN on the sum. But a node with 10,000 neighbours then gets a huge number. A mean plus the count as a column is often calmer.

## 6. Three kinds of question

After the last round every node has a vector. What you do next depends on the question.

**About a node.** Is this account stolen? Put a linear layer on the node's vector. The loss counts only nodes with a known label, but the others still pass messages.

**About an edge.** Will this customer buy this product? Take the two vectors and compute their dot product, then a sigmoid. With $(1, 2)$ and $(0.5, 1)$ the dot product is 2.5 and the chance $1/(1 + e^{-2.5}) = 0.924$. For training you also need pairs that are *not* joined. Random pairs are easy: a customer in Oslo and a shop in Lima. A model that only learned "same country" scores well on them. [Li and others](https://arxiv.org/abs/2306.10453) name easy negatives as one of the main faults in published tests. Use hard ones: a product that similar customers bought and this one did not, or two people who share a friend but are not joined.

**About a whole graph.** Is this molecule poisonous? Combine all node vectors with a mean or a sum, then use a linear layer. Here each graph is one example, and you split by graph.

## 7. More rounds, worse network

Why not ten rounds? Go back to the table in section 2. At the start the numbers ran from 0 to 6. After one round, from 2 to 3. After two, from 2.33 to 3. Each round is a mean, and means pull together. Keep going, and all four end at the same number. To find it, multiply each start value by its $d$, add up, and divide by the sum of all $d$:

$$
\frac{3 \times 2 + 3 \times 4 + 4 \times 0 + 2 \times 6}{3 + 3 + 4 + 2} = \frac{30}{12} = 2.5
$$

To see why, check that the top never changes. After the first round it is $3 \times 2 + 3 \times 2 + 4 \times 3 + 2 \times 3 = 30$ again. So the only value that all four can share is 2.5.

At that point A and D are the same to the network. This is **over-smoothing** ([Li and others](https://arxiv.org/abs/1801.07606)). A trained network has weights and may resist for a while, but the pull is there.

There is a second limit. If each node has 3 new neighbours, then 10 rounds bring in $3^{10} = 59{,}049$ nodes at the last step alone. All of that must fit into one vector of maybe 32 numbers. This is **over-squashing** ([Alon and Yahav](https://arxiv.org/abs/2006.05205)). It hurts when the answer depends on one far node.

What to do:

- Start with 2 rounds. Treat 1, 2 and 3 as settings to tune.
- Add a skip connection, so that a node keeps its own number.
- If a far node matters, add an edge to it or a column about it.

A **graph transformer** lets all nodes attend to all. Before you go there: [Luo and others](https://arxiv.org/abs/2406.08993) tuned plain GCN, GAT and GraphSAGE with care and matched or beat such models on 17 of 18 datasets.

## 8. Four ways to leak

In a graph the rows are **joined**, so test rows send messages to training rows. Decide first which question you are asking:

- **The graph is known, some labels are missing.** Test nodes and their features may be present in training, their labels not. This is called *transductive*.
- **New nodes will arrive.** Then remove the test nodes and all their edges before training. This is called *inductive*, and it is the case for new accounts.

A score for the first says little about the second. Then look for these leaks.

**1. Labels through the neighbours.** You add the column "share of blocked neighbours" and count over all labels, those of test accounts too. On the day of use, nobody knows those labels. *By hand:* an account has four neighbours, three of them blocked, but only one of the four has a known label, and it is good. The leaking column says 0.75, the honest one says 0.

**2. Edges from the future.** You want to predict on Monday whether an account is stolen. On Wednesday the thief adds four more accounts to the same phone. A graph built on Friday contains these edges. Every edge needs a time, and a node may only see edges older than the moment of its prediction. See lesson [10.13](../../10-mlops/intermediate/13-point-in-time-join.md).

**3. The edge you want to predict.** For the question "are A and B joined?", the edge A-B must not carry messages. Each edge is stored in both directions, so remove **both**. If B-A stays, A's vector already contains B.

**4. Twins.** Two nodes with the same neighbours and the same answer, one in training and one in the test, are almost the same example twice. The network only has to recognise the neighbours. The paper by Platonov and others in section 4 found this in two popular datasets, Squirrel and Chameleon. Removing the copies strongly changed the results.

## 9. When a table is enough

One round of messages without learned weights is a column: "mean basket of the accounts that share a phone". You can compute it in SQL and give it to boosted trees. Two rounds give a second column, the degree a third.

What does the graph network add? It *learns* which mix of features to pass on. The table passes the plain mean of each column.

The [GraphLand](https://arxiv.org/abs/2409.14500) benchmark (NeurIPS 2025) has 14 datasets from industry. It gave boosted trees the mean, maximum and minimum over the neighbours for each feature. The authors conclude that such trees "can sometimes be very strong baselines", above all when the target is a number. With few labels, the best graph network still beat them on most datasets. Splits by time were harder for all models on all but one dataset. The ready-made "graph foundation models" in the test gave very weak results, though the authors mention newer ones that do better.

| Your case | Start with |
|---|---|
| Good columns, few edges, a fast answer needed | Trees with neighbour columns |
| Weak columns, many edges, the pattern lies two or three steps away | A graph network, with the trees as the test |
| Molecules: the shape is the data | A graph network |
| Live scoring in a few milliseconds | Trees with stored counters. Reading neighbours of neighbours costs lookups |

Lesson [11.13](../../11-system-design/intermediate/13-design-fraud.md) makes this choice for a real-time system.

## 10. The tool at work

[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/) (PyG, version 2.8.1 on 23 December 2026) has all these layers, and loaders that sample:

```python
loader = NeighborLoader(data, num_neighbors=[10, 10], batch_size=128,
                        input_nodes=torch.as_tensor(world["train"]), shuffle=True)
for batch in loader:
    out = model(batch.x, batch.edge_index)[:batch.batch_size]
    loss = F.cross_entropy(out, batch.y[:batch.batch_size])
```

`num_neighbors` has one number for each round. The first `batch_size` rows are the nodes you asked for, and the rest were only fetched to send messages. **Cut them off before the loss.** Without the slice, nothing crashes, and you train on labels of nodes from the validation or test set.

Two more tools for section 8: `time_attr` makes the loader pick only neighbours that are not later than the node, and `RandomLinkSplit` with `is_undirected=True` keeps the two directions of an edge together.

> Run it yourself: `uv pip install torch_geometric`, add the sampler `pyg_lib` as the [install page](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) shows for your PyTorch, then `python code/graph_lab.py library`

## 11. The lab: does the graph earn its place?

We invent the graphs, so that we know what is in them. Each has 2,000 nodes, two equally common classes and four weak features. Three worlds differ only in the edges:

| World | An edge leads to the same class |
|---|---|
| `friends` | 9 times in 10 |
| `random` | 5 times in 10, so an edge says nothing |
| `opposites` | 1 time in 10 |

**What is compared.** Trees on the plain table, on the table with one round of neighbour means, and with two. Then GCN, GraphSAGE and attention, two rounds each.

**How it stays honest.** All methods get the same split: 40% training, 20% validation, 40% test. Each gets three settings to choose from, on validation. There are five separate graphs, and you compare methods *within* each graph, because some graphs are easier than others. The question is the transductive one of section 8.

> Run it yourself: `python code/graph_lab.py compare --quick` for one graph, then `python code/graph_lab.py compare`

| You see | It means |
|---|---|
| In `friends`, all graph methods beat the plain table | the edges carry the clue, and even plain means catch it |
| Trees with two hops equal the best network | the learned mix is not needed here. Ship the trees |
| In `random`, a graph method falls *below* the plain table | it mixes noise into the node's own features and cannot switch that off. Compare GCN with GraphSAGE |
| In `opposites`, GCN falls behind GraphSAGE | the cancelling of section 3 |
| GraphSAGE loses in `random` too | it could ignore the neighbours, but with few labels it did not learn to |

The worlds are invented, so the size of a gain says nothing about your data.

**Depth.** `python code/graph_lab.py depth` trains a GCN with 1 to 16 rounds, with and without a skip connection. It prints the *spread*: how much of the vectors differs from node to node, where 0 means that all are equal. A GCN need not reach 0 exactly, because its weights depend on the number of edges. If the training score and the spread fall together, the nodes have become alike. If training is fine and the test falls, it is ordinary overfitting.

**Leak.** `python code/graph_lab.py leak` builds the column "share of class 1 among the neighbours", once from all labels and once from training labels only. The first line is the score you would have reported. The second is the same model on the day of use. The third is the honest model. The gap between lines one and two is what the leak hid. If line three is above line two, the leak also did damage: the model learned to trust a column that later became poor.

## 12. Where it breaks

**The graph is wrong.** Somebody decided what an edge is. If all users of an airport network are joined, strangers look like friends.

**The loners.** New accounts have no edges yet, and they are often the ones you care about. Report the score by number of neighbours, not only the average.

**The neighbours change.** A node's answer can change although the node did not. That can be unfair: someone is flagged for the people they know. A person should check such cases.

## Exercises

**1. By hand.** Remove the edge C-D. Do one round of plain means. (Answer: A, B and C all collect 2, 4 and 0, so all three get 2. D has only itself and stays 6.)

**2. By hand.** After many rounds, where do the nodes of exercise 1 end? (Answer: A, B and C stay at 2, D stays at 6. Smoothing works only inside a connected part.)

**3. By hand.** Work out the GCN value of D in the full graph. (Answer: $6/\sqrt{2 \times 2} + 0/\sqrt{2 \times 4} = 3$.)

**4. Find the leak.** A team predicts friendships. It hides 10% of the edges as a test, and stores every edge in both directions. It picks the hidden 10% at random from the stored list. What is wrong? (Answer: for most hidden edges, the other direction is still in the graph. Split the pairs, then store both directions.)

**5. In code.** Set `partners=8` in `make_world` and run `compare` again. Before you run it, write down what should happen to the trees with one hop in `friends`, and why. (Answer: the mean now covers about 16 neighbours in place of 4, so it is less noisy and the column gets stronger. The networks gain as well, but have less left to win.)

## Check yourself

<details>
<summary>Which layer can ignore useless neighbours, and how?</summary>

GraphSAGE. It has a separate matrix for them, which can go to zero. A GCN uses one matrix for the node and its neighbours.
</details>

<details>
<summary>A graph network beats boosted trees by a wide margin. What do you check first?</summary>

Whether the trees had neighbour columns, and then the four leaks: labels, time, the predicted edge, and twins.
</details>

## Summary

- A graph layer collects messages with an operation that ignores order. After $k$ rounds a node knows its surroundings up to $k$ steps.
- GCN weights by popularity but mixes a node with its neighbours. GraphSAGE keeps them apart. Attention learns the weight of each edge.
- Many rounds make nodes alike and squeeze too much into one vector. Start with two.
- Joined rows leak: through labels, future edges, the predicted edge, and twins.
- One round without weights is a column. Test every graph network against trees with such columns.

**Next: [5.43 Learning from Recordings, and Planning Ahead](43-recorded-data-and-planning.md).** Networks can now read pictures, draw them and follow connections. We go back to agents, and take the world away from them. All they have is a log of what somebody else did. If you came only for vision, go on with lesson 5.45.

## Further reading

- Hamilton and others, [*Inductive Representation Learning on Large Graphs*](https://arxiv.org/abs/1706.02216) (2017). GraphSAGE. With the sampling in detail.
- Bronstein and others, [*Geometric Deep Learning*](https://arxiv.org/abs/2104.13478) (2021). Convolutions, attention and message passing as one idea.
- Fey and others, [*Relational Deep Learning*](https://arxiv.org/abs/2312.04615) (2023). Reads a whole database as a graph with times, one node for each row.
