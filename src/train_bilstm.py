import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from evaluation import load_split, validation_metrics
from sklearn.metrics import average_precision_score
from train_logreg import python_tokens


MAX_TOKENS = 256


def make_vocabulary(token_lists):
    counts = Counter(token for tokens in token_lists for token in tokens)
    return {
        token: index
        for index, token in enumerate(
            (token for token, count in counts.most_common() if count >= 2), start=2
        )
    }


def encode(tokens, vocabulary, max_tokens):
    if len(tokens) > max_tokens:
        head = (max_tokens + 1) // 2
        tail = max_tokens // 2
        tokens = tokens[:head] + tokens[-tail:] if tail else tokens[:head]
    return torch.tensor([vocabulary.get(token, 1) for token in tokens] or [1])


def collate(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    forward = pad_sequence(sequences, batch_first=True)
    backward = pad_sequence([sequence.flip(0) for sequence in sequences], batch_first=True)
    return forward, backward, lengths, torch.tensor(labels).float()


class BiLSTM(nn.Module):
    def __init__(self, vocabulary_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 64, padding_idx=0)
        self.forward_lstm = nn.LSTM(64, hidden_size, batch_first=True)
        self.backward_lstm = nn.LSTM(64, hidden_size, batch_first=True)
        self.classifier = nn.Linear(2 * hidden_size, 1)

    def forward(self, forward_tokens, backward_tokens, lengths):
        forward_states, _ = self.forward_lstm(self.embedding(forward_tokens))
        backward_states, _ = self.backward_lstm(self.embedding(backward_tokens))
        # Берём состояние после последнего настоящего токена в каждом направлении.
        rows = torch.arange(len(lengths))
        last_token = lengths - 1
        hidden = torch.cat((forward_states[rows, last_token], backward_states[rows, last_token]), dim=1)
        return self.classifier(hidden).squeeze(1)


def train_epoch(model, batches, optimizer, criterion):
    model.train()
    for forward, backward, lengths, labels in batches:
        optimizer.zero_grad()
        loss = criterion(model(forward, backward, lengths), labels)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def predict(model, batches):
    model.eval()
    scores = [model(forward, backward, lengths).sigmoid() for forward, backward, lengths, _ in batches]
    return torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--output", type=Path, default=Path("results/bilstm.json"))
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens должен быть положительным")

    torch.set_num_threads(2)
    train_code, train_labels = load_split(args.data / "train.jsonl")
    validation_code, validation_labels = load_split(args.data / "validation.jsonl")
    train_tokens = [python_tokens(code) for code in train_code]
    validation_tokens = [python_tokens(code) for code in validation_code]
    vocabulary = make_vocabulary(train_tokens)
    train = [
        (encode(tokens, vocabulary, args.max_tokens), label)
        for tokens, label in zip(train_tokens, train_labels)
    ]
    validation = [
        (encode(tokens, vocabulary, args.max_tokens), label)
        for tokens, label in zip(validation_tokens, validation_labels)
    ]
    validation_batches = DataLoader(validation, batch_size=32, collate_fn=collate)

    trials = []
    best_ap = -1
    criterion = nn.BCEWithLogitsLoss()
    seed = 42
    for hidden_size in (32, 64):
        torch.manual_seed(seed)
        train_batches = DataLoader(
            train, batch_size=32, shuffle=True, collate_fn=collate,
            generator=torch.Generator().manual_seed(seed),
        )
        model = BiLSTM(len(vocabulary) + 2, hidden_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for epoch in range(1, 6):
            train_epoch(model, train_batches, optimizer, criterion)
            scores = predict(model, validation_batches)
            ap = float(average_precision_score(validation_labels, scores))
            trial = {"hidden_size": hidden_size, "epoch": epoch, "average_precision": ap}
            trials.append(trial)
            print(f"hidden_size={hidden_size}, epoch={epoch}, AP={ap:.4f}", flush=True)
            if ap > best_ap:
                best_ap = ap
                best_trial = trial
                best_scores = scores

    report = {
        "model": "bilstm",
        "split": "validation",
        "train_size": len(train),
        "validation_size": len(validation),
        "max_tokens": args.max_tokens,
        "train_truncated": sum(len(tokens) > args.max_tokens for tokens in train_tokens),
        "validation_truncated": sum(len(tokens) > args.max_tokens for tokens in validation_tokens),
        "seed": seed,
        "params": {
            "hidden_size": best_trial["hidden_size"],
            "epochs": best_trial["epoch"],
            "embedding_size": 64,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
        **validation_metrics(validation_labels, best_scores),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
