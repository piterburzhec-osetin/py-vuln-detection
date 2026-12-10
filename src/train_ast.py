import argparse
import ast
from collections import Counter
import json
from pathlib import Path
from textwrap import dedent

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import load_split, validation_metrics


def code_features(code):
    code = dedent(code)
    features = {"characters": len(code), "lines": len(code.splitlines())}
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        features["ast_parsed"] = 0
        return features

    features["ast_parsed"] = 1
    node_counts = Counter(type(node).__name__ for node in ast.walk(tree))
    features.update({f"nodes_{name}": count for name, count in node_counts.items()})

    stack = [(tree, 0)]
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    features["ast_depth"] = max_depth
    return features


def compare_settings(build_model, settings, train, validation):
    train_features, train_labels = train
    validation_features, validation_labels = validation
    trials = []
    best_ap = -1
    for params in settings:
        model = build_model(**params)
        model.fit(train_features, train_labels)
        scores = model.predict_proba(validation_features)[:, 1]
        ap = average_precision_score(validation_labels, scores)
        trials.append({"params": params, "average_precision": float(ap)})
        if ap > best_ap:
            best_ap = ap
            best_params = params
            best_scores = scores

    return {
        "params": best_params,
        **validation_metrics(validation_labels, best_scores),
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--output", type=Path, default=Path("results/ast_models.json"))
    args = parser.parse_args()

    train_code, train_labels = load_split(args.data / "train.jsonl")
    validation_code, validation_labels = load_split(args.data / "validation.jsonl")
    train_rows = [code_features(code) for code in train_code]
    validation_rows = [code_features(code) for code in validation_code]
    vectorizer = DictVectorizer(sparse=False)
    train = vectorizer.fit_transform(train_rows), train_labels
    validation = vectorizer.transform(validation_rows), validation_labels

    def build_logreg(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))

    def build_boosting(**params):
        return HistGradientBoostingClassifier(early_stopping=False, random_state=42, **params)

    report = {
        "split": "validation",
        "train_size": len(train_rows),
        "validation_size": len(validation_rows),
        "train_ast_failures": sum(row["ast_parsed"] == 0 for row in train_rows),
        "validation_ast_failures": sum(row["ast_parsed"] == 0 for row in validation_rows),
        "logreg_ast": compare_settings(
            build_logreg, [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)], train, validation
        ),
        "gradient_boosting_ast": compare_settings(
            build_boosting,
            [
                {"max_leaf_nodes": leaves, "learning_rate": rate, "max_iter": rounds}
                for leaves in (7, 15)
                for rate in (0.05, 0.1)
                for rounds in (50, 100)
            ],
            train,
            validation,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, indent=2)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
