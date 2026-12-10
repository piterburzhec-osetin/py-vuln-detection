import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import classification_metrics, load_split
from train_ast import code_features
import train_bilstm as bilstm
from train_codebert import embed_functions
import train_gin as gin
from train_logreg import build_vectorizer, python_tokens
from transformers import AutoModel, AutoTokenizer


def fit_predict(model, train, labels, test):
    model.fit(train, labels)
    return model.predict_proba(test)[:, 1]


def evaluate_sklearn(train, labels, test, settings):
    vectorizer = build_vectorizer()
    tfidf_train = vectorizer.fit_transform(train)
    tfidf_test = vectorizer.transform(test)
    yield "logreg_tfidf", fit_predict(
        LogisticRegression(max_iter=1000, **settings["logreg_tfidf"]["params"]),
        tfidf_train, labels, tfidf_test,
    )

    vectorizer = DictVectorizer(sparse=False)
    ast_train = vectorizer.fit_transform([code_features(code) for code in train])
    ast_test = vectorizer.transform([code_features(code) for code in test])
    logreg = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, **settings["logreg_ast"]["params"])
    )
    boosting = HistGradientBoostingClassifier(
        early_stopping=False, random_state=42, **settings["gradient_boosting_ast"]["params"]
    )
    yield "logreg_ast", fit_predict(logreg, ast_train, labels, ast_test)
    yield "gradient_boosting_ast", fit_predict(boosting, ast_train, labels, ast_test)


def train_neural(model, module, train, test, settings):
    params = settings["params"]
    train_batches = DataLoader(
        train, batch_size=params["batch_size"], shuffle=True, collate_fn=module.collate,
        generator=torch.Generator().manual_seed(settings["seed"]),
    )
    test_batches = DataLoader(test, batch_size=params["batch_size"], collate_fn=module.collate)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(params["epochs"]):
        module.train_epoch(model, train_batches, optimizer, criterion)
        print(f"{settings['model']}: epoch {epoch + 1}/{params['epochs']}", flush=True)
    return module.predict(model, test_batches)


def evaluate_bilstm(train, labels, test, test_labels, settings):
    train_tokens = [python_tokens(code) for code in train]
    vocabulary = bilstm.make_vocabulary(train_tokens)
    limit = settings["max_tokens"]
    train_data = [
        (bilstm.encode(tokens, vocabulary, limit), label)
        for tokens, label in zip(train_tokens, labels)
    ]
    test_data = [
        (bilstm.encode(python_tokens(code), vocabulary, limit), label)
        for code, label in zip(test, test_labels)
    ]
    torch.manual_seed(settings["seed"])
    model = bilstm.BiLSTM(len(vocabulary) + 2, settings["params"]["hidden_size"])
    return train_neural(model, bilstm, train_data, test_data, settings)


def evaluate_gin(train, labels, test, test_labels, settings):
    train_graphs = [gin.build_graph(code) for code in train]
    test_graphs = [gin.build_graph(code) for code in test]
    node_types = sorted({node for nodes, _ in train_graphs for node in nodes})
    vocabulary = {node: index for index, node in enumerate(node_types, start=1)}
    train_data = gin.encode_graphs(train_graphs, labels, vocabulary)
    test_data = gin.encode_graphs(test_graphs, test_labels, vocabulary)
    torch.manual_seed(settings["seed"])
    params = settings["params"]
    model = gin.GIN(len(vocabulary) + 1, params["hidden_size"], params["layers"])
    return train_neural(model, gin, train_data, test_data, settings)


def evaluate_codebert(train, labels, test, settings):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(settings["checkpoint"], local_files_only=True)
    encoder = AutoModel.from_pretrained(settings["checkpoint"], local_files_only=True).eval()
    train_vectors, _ = embed_functions(encoder, tokenizer, train, 16, "codebert train")
    test_vectors, _ = embed_functions(encoder, tokenizer, test, 16, "codebert test")
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, **settings["params"])
    )
    return fit_predict(classifier, train_vectors, labels, test_vectors)


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["split"] != "validation":
        raise ValueError(f"{path}: ожидался отчёт валидации")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--group", choices=("all", "local", "codebert"), default="all")
    args = parser.parse_args()

    reports = args.results
    settings = {}
    if args.group != "codebert":
        ast_report = read_report(reports / "ast_models.json")
        settings.update({
            "logreg_tfidf": read_report(reports / "logreg_tuned.json"),
            "logreg_ast": ast_report["logreg_ast"],
            "gradient_boosting_ast": ast_report["gradient_boosting_ast"],
            "bilstm": read_report(reports / "bilstm_512.json"),
            "gin_ast": read_report(reports / "gin.json"),
        })
    if args.group != "local":
        settings["codebert"] = read_report(reports / "codebert.json")

    train, labels = load_split(args.data / "train.jsonl")
    test, test_labels = load_split(args.data / "test.jsonl")
    scores = {}
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.group != "codebert":
            scores.update(evaluate_sklearn(train, labels, test, settings))
            scores["bilstm"] = evaluate_bilstm(train, labels, test, test_labels, settings["bilstm"])
            scores["gin_ast"] = evaluate_gin(train, labels, test, test_labels, settings["gin_ast"])
        if args.group != "local":
            scores["codebert"] = evaluate_codebert(train, labels, test, settings["codebert"])

    models = {
        name: {
            "params": settings[name]["params"],
            **classification_metrics(test_labels, probabilities, settings[name]["threshold"]),
        }
        for name, probabilities in scores.items()
    }
    report = {
        "split": "test",
        "train_size": len(train),
        "test_size": len(test),
        "always_positive": classification_metrics(test_labels, np.ones(len(test)), 0.5),
        "models": models,
    }
    suffix = "" if args.group == "all" else f"_{args.group}"
    output = reports / f"test_metrics{suffix}.json"
    text = json.dumps(report, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
