import argparse
import ast
import json
from pathlib import Path
from textwrap import dedent

from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import load_split, validation_metrics


def build_graph(code):
    try:
        tree = ast.parse(dedent(code))
    except (SyntaxError, ValueError):
        return ["ParseError"], []

    nodes = [type(tree).__name__]
    edges = []
    pending = [(0, tree)]
    while pending:
        parent, node = pending.pop()
        for child in ast.iter_child_nodes(node):
            index = len(nodes)
            nodes.append(type(child).__name__)
            edges.extend(((parent, index), (index, parent)))
            pending.append((index, child))
    return nodes, edges


def encode_graphs(graphs, labels, vocabulary):
    return [
        ([vocabulary.get(node, 0) for node in nodes], edges, label)
        for (nodes, edges), label in zip(graphs, labels)
    ]


def collate(batch):
    nodes, edges, graph_ids, sizes, labels = [], [], [], [], []
    # Смещаем индексы рёбер, чтобы объединить графы в один пакет.
    for graph_id, (graph_nodes, graph_edges, label) in enumerate(batch):
        offset = len(nodes)
        edges.extend((left + offset, right + offset) for left, right in graph_edges)
        nodes.extend(graph_nodes)
        graph_ids.extend([graph_id] * len(graph_nodes))
        sizes.append(len(graph_nodes))
        labels.append(label)
    return (
        torch.tensor(nodes),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        torch.tensor(graph_ids),
        torch.tensor(sizes),
        torch.tensor(labels, dtype=torch.float32),
    )


class GIN(nn.Module):
    def __init__(self, vocabulary_size, hidden_size, layers):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, hidden_size)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
            )
            for _ in range(layers)
        ])
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, nodes, edges, graph_ids, sizes):
        states = self.embedding(nodes)
        source, target = edges
        for layer in self.layers:
            neighbors = torch.zeros_like(states).index_add_(0, target, states[source])
            states = layer(states + neighbors)

        graph_states = states.new_zeros((len(sizes), states.shape[1]))
        graph_states.index_add_(0, graph_ids, states)
        graph_states = graph_states / sizes.unsqueeze(1)
        return self.classifier(graph_states).squeeze(1)


def train_epoch(model, batches, optimizer, criterion):
    model.train()
    for nodes, edges, graph_ids, sizes, labels in batches:
        optimizer.zero_grad()
        loss = criterion(model(nodes, edges, graph_ids, sizes), labels)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def predict(model, batches):
    model.eval()
    scores = [
        model(nodes, edges, graph_ids, sizes).sigmoid()
        for nodes, edges, graph_ids, sizes, _ in batches
    ]
    return torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--output", type=Path, default=Path("results/gin.json"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    train_code, train_labels = load_split(args.data / "train.jsonl")
    validation_code, validation_labels = load_split(args.data / "validation.jsonl")
    train_graphs = [build_graph(code) for code in train_code]
    validation_graphs = [build_graph(code) for code in validation_code]
    node_types = sorted({node for nodes, _ in train_graphs for node in nodes})
    vocabulary = {node: index for index, node in enumerate(node_types, start=1)}
    train = encode_graphs(train_graphs, train_labels, vocabulary)
    validation = encode_graphs(validation_graphs, validation_labels, vocabulary)

    batch_size = 16
    hidden_size = 32
    learning_rate = 0.001
    seed = 42
    criterion = nn.BCEWithLogitsLoss()
    validation_batches = DataLoader(validation, batch_size=batch_size, collate_fn=collate)
    trials = []
    best_ap = -1
    for layers in (2, 3):
        torch.manual_seed(seed)
        train_batches = DataLoader(
            train, batch_size=batch_size, shuffle=True, collate_fn=collate,
            generator=torch.Generator().manual_seed(seed),
        )
        model = GIN(len(vocabulary) + 1, hidden_size, layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        for epoch in range(1, 9):
            train_epoch(model, train_batches, optimizer, criterion)
            scores = predict(model, validation_batches)
            ap = float(average_precision_score(validation_labels, scores))
            trials.append({"layers": layers, "epoch": epoch, "average_precision": ap})
            print(f"layers={layers}, epoch={epoch}, AP={ap:.4f}", flush=True)
            if ap > best_ap:
                best_ap = ap
                best_layers, best_epoch, best_scores = layers, epoch, scores

    report = {
        "model": "gin_ast",
        "split": "validation",
        "train_size": len(train),
        "validation_size": len(validation),
        "train_ast_failures": sum(nodes == ["ParseError"] for nodes, _ in train_graphs),
        "validation_ast_failures": sum(nodes == ["ParseError"] for nodes, _ in validation_graphs),
        "seed": seed,
        "params": {
            "layers": best_layers,
            "epochs": best_epoch,
            "hidden_size": hidden_size,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
        },
        **validation_metrics(validation_labels, best_scores),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
