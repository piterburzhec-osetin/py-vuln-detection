import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModel, AutoTokenizer

from evaluation import load_split, validation_metrics


MAX_LENGTH = 512


@torch.inference_mode()
def embed_functions(model, tokenizer, codes, batch_size, split):
    sequences = tokenizer(codes, add_special_tokens=False, verbose=False)["input_ids"]
    capacity = MAX_LENGTH - 2
    head = (capacity + 1) // 2
    tail = capacity - head
    truncated = sum(len(tokens) > capacity for tokens in sequences)
    sequences = [
        [
            tokenizer.cls_token_id,
            *(tokens[:head] + tokens[-tail:] if len(tokens) > capacity else tokens),
            tokenizer.sep_token_id,
        ]
        for tokens in sequences
    ]
    # Похожие длины в одном пакете уменьшают число токенов-заполнителей.
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    vectors = np.empty((len(sequences), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch = tokenizer.pad({"input_ids": [sequences[i] for i in indices]}, return_tensors="pt")
        states = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
        vectors[indices] = pooled.numpy()
        processed = start + len(indices)
        if processed == len(order) or processed % (16 * batch_size) == 0:
            print(f"{split}: {processed}/{len(order)}", flush=True)
    return vectors, truncated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--model", type=Path, default=Path("models/codebert-base"))
    parser.add_argument("--output", type=Path, default=Path("results/codebert.json"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    train_code, train_labels = load_split(args.data / "train.jsonl")
    validation_code, validation_labels = load_split(args.data / "validation.jsonl")
    train, train_truncated = embed_functions(model, tokenizer, train_code, 16, "train")
    validation, validation_truncated = embed_functions(
        model, tokenizer, validation_code, 16, "validation"
    )

    trials = []
    best_ap = -1
    for c in (0.01, 0.1, 1.0, 10.0):
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        classifier.fit(train, train_labels)
        scores = classifier.predict_proba(validation)[:, 1]
        ap = float(average_precision_score(validation_labels, scores))
        trials.append({"C": c, "average_precision": ap})
        if ap > best_ap:
            best_ap, best_c, best_scores = ap, c, scores

    report = {
        "model": "frozen_codebert_logreg",
        "checkpoint": str(args.model),
        "split": "validation",
        "train_size": len(train_labels),
        "validation_size": len(validation_labels),
        "max_length": MAX_LENGTH,
        "train_truncated": train_truncated,
        "validation_truncated": validation_truncated,
        "params": {"C": best_c},
        **validation_metrics(validation_labels, best_scores),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
