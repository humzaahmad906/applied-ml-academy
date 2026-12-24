"""Networks on graphs from scratch, on small invented graphs (lesson 5.40).

What was tried: `sums` was run, and `compare`, `depth` and `leak` were each started once with
--quick to see that they finish. The full lab has not been run, and the PyTorch Geometric
model in `library` has not been run at all.

python code/graph_lab.py sums             # the hand sums of the lesson, no training
python code/graph_lab.py compare          # tables against graph networks in three worlds
python code/graph_lab.py depth            # what many rounds of messages do
python code/graph_lab.py leak             # labels that arrive through the neighbours
python code/graph_lab.py library          # the same network in PyTorch Geometric
Add --quick for a short trial with one graph and few epochs.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

SAME_CLASS = {"friends": 0.9, "random": 0.5, "opposites": 0.1}
HAND_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3)]        # A-B, A-C, B-C, C-D


def both_ways(pairs, nodes):
    """Pairs (a, b) to an edge list of shape (2, edges): every edge once in each direction."""
    pairs = np.asarray(pairs)
    pairs = np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1)
    pairs = np.unique(pairs, axis=0)
    if pairs.max() >= nodes:
        raise ValueError("an edge names a node that does not exist")
    return torch.tensor(np.concatenate([pairs, pairs[:, ::-1]]).T.copy())


def add_self(edges, nodes):
    loops = torch.arange(nodes).expand(2, -1)
    return torch.cat([edges, loops], dim=1)


def total(messages, target, nodes):
    """Add up the messages that arrive at each node."""
    out = torch.zeros(nodes, *messages.shape[1:], dtype=messages.dtype)
    return out.index_add(0, target, messages)


def average(x, edges, nodes):
    """Mean over the neighbours. A node without neighbours gets zeros."""
    source, target = edges
    count = total(torch.ones(len(source), 1), target, nodes)
    return total(x[source], target, nodes) / count.clamp(min=1)


class GCNLayer(nn.Module):
    """Mix a node with its neighbours, weight 1 / sqrt(degree * degree)."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x, edges):
        source, target = add_self(edges, len(x))
        degree = total(torch.ones(len(source)), target, len(x))
        weight = (degree[source] * degree[target]).rsqrt()
        return total(weight[:, None] * self.linear(x)[source], target, len(x))


class SAGELayer(nn.Module):
    """One matrix for the node itself, another for the mean of its neighbours."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.own = nn.Linear(inputs, outputs)
        self.others = nn.Linear(inputs, outputs, bias=False)

    def forward(self, x, edges):
        return self.own(x) + self.others(average(x, edges, len(x)))


def neighbour_softmax(scores, target, nodes):
    """Softmax over the edges that arrive at the same node."""
    largest = torch.full((nodes,), -torch.inf).scatter_reduce(0, target, scores, "amax")
    parts = (scores - largest[target].detach()).exp()
    return parts / total(parts, target, nodes)[target]


class AttentionLayer(nn.Module):
    """One head of GATv2: each edge gets a score from both of its ends."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.receiver = nn.Linear(inputs, outputs)
        self.sender = nn.Linear(inputs, outputs, bias=False)
        self.score = nn.Linear(outputs, 1, bias=False)

    def forward(self, x, edges):
        source, target = add_self(edges, len(x))
        sent = self.sender(x)[source]
        scores = self.score(F.leaky_relu(self.receiver(x)[target] + sent, 0.2))[:, 0]
        share = neighbour_softmax(scores, target, len(x))
        return total(share[:, None] * sent, target, len(x))


LAYERS = {"gcn": GCNLayer, "sage": SAGELayer, "attention": AttentionLayer}


class GraphNet(nn.Module):
    def __init__(self, kind, inputs, hidden=32, classes=2, rounds=2, skip=False, dropout=0.3):
        super().__init__()
        self.enter = nn.Linear(inputs, hidden)
        self.rounds = nn.ModuleList([LAYERS[kind](hidden, hidden) for _ in range(rounds)])
        self.leave = nn.Linear(hidden, classes)
        self.skip, self.dropout = skip, dropout

    def embed(self, x, edges):
        x = F.relu(self.enter(x))
        for layer in self.rounds:
            new = F.relu(layer(F.dropout(x, self.dropout, self.training), edges))
            x = x + new if self.skip else new
        return x

    def forward(self, x, edges):
        return self.leave(self.embed(x, edges))


def make_world(kind, seed, nodes=2000, features=4, signal=0.35, partners=2):
    """Two classes, weak features, and edges that prefer the same class, no class or the other."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, nodes)
    x = rng.normal(size=(nodes, features)) + signal * (2 * y[:, None] - 1)
    members = [np.flatnonzero(y == c) for c in (0, 1)]
    pairs = []
    for node in range(nodes):
        for _ in range(partners):
            same = rng.random() < SAME_CLASS[kind]
            pairs.append((node, rng.choice(members[y[node] if same else 1 - y[node]])))
    order = rng.permutation(nodes)
    cut = [int(0.4 * nodes), int(0.6 * nodes)]
    train, valid, test = np.split(order, cut)
    return {"x": torch.tensor(x, dtype=torch.float32), "y": torch.tensor(y),
            "edges": both_ways(pairs, nodes), "train": train, "valid": valid, "test": test}


def accuracy(guess, y, rows):
    return float((np.asarray(guess)[rows] == y.numpy()[rows]).mean())


def train_net(world, kind, rate, seed, epochs, **options):
    torch.manual_seed(seed)
    model = GraphNet(kind, world["x"].shape[1], **options)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-3)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        loss = F.cross_entropy(model(world["x"], world["edges"])[world["train"]],
                               world["y"][world["train"]])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        model.eval()
        with torch.no_grad():
            guess = model(world["x"], world["edges"]).argmax(1)
        score = accuracy(guess, world["y"], world["valid"])
        if score > best:
            best, state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    return best, model


def tuned_net(world, kind, seed, epochs, **options):
    """Three learning rates, chosen on validation nodes."""
    runs = [train_net(world, kind, rate, seed, epochs, **options) for rate in (0.003, 0.01, 0.03)]
    model = max(runs, key=lambda run: run[0])[1]
    with torch.no_grad():
        return model(world["x"], world["edges"]).argmax(1).numpy(), model


def table_features(world, hops):
    """Own features, then the neighbour mean, then the mean of that mean, and the degree."""
    x, edges = world["x"], world["edges"]
    columns, current = [x], x
    for _ in range(hops):
        current = average(current, edges, len(x))
        columns.append(current)
    if hops:
        columns.append(total(torch.ones(edges.shape[1], 1), edges[1], len(x)))
    return torch.cat(columns, dim=1).numpy()


def fit_trees(columns, world, seed):
    """Three tree sizes, chosen on the same validation nodes."""
    y, best, choice = world["y"].numpy(), -1.0, None
    for leaves in (4, 8, 16):
        model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=0.05,
                                               max_iter=150, early_stopping=False,
                                               random_state=seed)
        model.fit(columns[world["train"]], y[world["train"]])
        score = model.score(columns[world["valid"]], y[world["valid"]])
        if score > best:
            best, choice = score, model
    return choice


def compare(graphs, epochs):
    for kind in SAME_CLASS:
        scores = {}
        for seed in range(graphs):
            world = make_world(kind, seed)
            for hops in (0, 1, 2):
                columns = table_features(world, hops)
                guess = fit_trees(columns, world, seed).predict(columns)
                name = f"trees, {hops} hops"
                scores.setdefault(name, []).append(accuracy(guess, world["y"], world["test"]))
            for layer in LAYERS:
                guess, _ = tuned_net(world, layer, seed, epochs)
                scores.setdefault(layer, []).append(accuracy(guess, world["y"], world["test"]))
        print(f"\n{kind}: test accuracy for each graph, then the mean")
        for name, values in scores.items():
            print(f"  {name:14}", *(f"{v:.3f}" for v in values), f"| {np.mean(values):.3f}")


def spread(vectors):
    """Share of the vectors' total size that differs from node to node. 0: all are equal."""
    size = vectors.pow(2).sum()
    return float((vectors - vectors.mean(0)).pow(2).sum() / size) if size > 0 else 0.0


def depth(graphs, epochs):
    for skip in (False, True):
        print("\nwith a skip connection" if skip else "\nplain GCN")
        for rounds in (1, 2, 4, 8, 16):
            rows = []
            for seed in range(graphs):
                world = make_world("friends", seed)
                guess, model = tuned_net(world, "gcn", seed, epochs, rounds=rounds, skip=skip)
                with torch.no_grad():
                    vectors = model.embed(world["x"], world["edges"])
                fits = accuracy(guess, world["y"], world["train"])
                rows.append((fits, accuracy(guess, world["y"], world["test"]), spread(vectors)))
            fits, test, wide = np.mean(rows, axis=0)
            print(f"  {rounds:2} rounds: train {fits:.3f}  test {test:.3f}  spread {wide:.3f}")


def bad_neighbour_share(world, known):
    """Share of class 1 among the neighbours with a known label. No known label: 0.5."""
    source, target = world["edges"]
    use = torch.zeros(len(world["y"]), dtype=torch.bool)
    use[torch.as_tensor(known)] = True
    keep = use[source]
    nodes = len(world["y"])
    count = total(torch.ones(int(keep.sum())), target[keep], nodes)
    bad = total(world["y"][source[keep]].float(), target[keep], nodes)
    return torch.where(count > 0, bad / count.clamp(min=1), torch.tensor(0.5))[:, None].numpy()


def leak(graphs):
    rows = []
    for seed in range(graphs):
        world = make_world("friends", seed)
        own = world["x"].numpy()
        everything = np.arange(len(own))
        seen = np.hstack([own, bad_neighbour_share(world, everything)])
        honest = np.hstack([own, bad_neighbour_share(world, world["train"])])
        cheat, fair = fit_trees(seen, world, seed), fit_trees(honest, world, seed)
        rows.append([accuracy(m.predict(c), world["y"], world["test"])
                     for m, c in ((cheat, seen), (cheat, honest), (fair, honest))])
    names = ("all labels in the feature, tested the same way",
             "the same model, with only the labels known on the day",
             "trained and tested with known labels only")
    for name, values in zip(names, np.array(rows).T):
        print(f"{name:55}", *(f"{v:.3f}" for v in values), f"| {values.mean():.3f}")


def sums():
    x = torch.tensor([[2.0], [4.0], [0.0], [6.0]])
    edges = both_ways(HAND_EDGES, 4)
    mixed = x
    for number in (1, 2):
        mixed = average(mixed, add_self(edges, 4), 4)
        print(f"plain mean, round {number}:", mixed[:, 0].tolist())
    for _ in range(100):
        mixed = average(mixed, add_self(edges, 4), 4)
    print("after 100 more rounds:", mixed[:, 0].tolist())
    layer = GCNLayer(1, 1)
    nn.init.ones_(layer.linear.weight)
    nn.init.zeros_(layer.linear.bias)
    print("GCN with weight 1:", layer(x, edges)[:, 0].tolist())
    shares = neighbour_softmax(torch.tensor([2.0, 0.0, 0.0]), torch.tensor([0, 0, 0]), 1)
    print("attention shares:", shares.tolist())
    order = torch.tensor([2, 0, 3, 1])                    # node i of the new graph was order[i]
    place = torch.argsort(order)
    torch.manual_seed(0)
    for name, kind in LAYERS.items():
        layer = kind(1, 3)
        same = torch.allclose(layer(x, edges)[order], layer(x[order], place[edges]), atol=1e-6)
        print(f"{name}: new numbering of the nodes only reorders the output: {same}")


def library(epochs):
    try:
        from torch_geometric.data import Data
        from torch_geometric.loader import NeighborLoader
        from torch_geometric.nn import SAGEConv
    except ImportError as error:
        raise SystemExit("uv pip install torch_geometric pyg_lib (see the PyG install page "
                         f"for the wheel that fits your PyTorch): {error}")

    class Net(nn.Module):
        def __init__(self, inputs, hidden, classes):
            super().__init__()
            self.first = SAGEConv(inputs, hidden)
            self.second = SAGEConv(hidden, classes)

        def forward(self, x, edge_index):
            return self.second(F.relu(self.first(x, edge_index)), edge_index)

    world = make_world("friends", 0)
    data = Data(x=world["x"], y=world["y"], edge_index=world["edges"])
    torch.manual_seed(0)
    loader = NeighborLoader(data, num_neighbors=[10, 10], batch_size=128,
                            input_nodes=torch.as_tensor(world["train"]), shuffle=True)
    model = Net(data.num_features, 32, 2)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(epochs):
        for batch in loader:
            out = model(batch.x, batch.edge_index)[:batch.batch_size]
            loss = F.cross_entropy(out, batch.y[:batch.batch_size])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    with torch.no_grad():
        guess = model(data.x, data.edge_index).argmax(1)
    print("validation accuracy:", accuracy(guess, world["y"], world["valid"]))


def main():
    parser = argparse.ArgumentParser(description="Graph networks on invented graphs")
    parser.add_argument("command", choices=["sums", "compare", "depth", "leak", "library"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    graphs, epochs = (1, 20) if args.quick else (5, 200)
    if args.command == "sums":
        sums()
    elif args.command == "compare":
        compare(graphs, epochs)
    elif args.command == "depth":
        depth(graphs, epochs)
    elif args.command == "leak":
        leak(graphs)
    else:
        library(min(epochs, 20))


if __name__ == "__main__":
    main()
