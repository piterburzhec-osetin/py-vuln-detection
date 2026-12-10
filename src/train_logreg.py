import argparse
import io
import json
from pathlib import Path
import re
from textwrap import dedent
import token
import tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from evaluation import load_split, validation_metrics


def python_tokens(code):
    tokens = []
    code = dedent(code)
    try:
        for item in tokenize.generate_tokens(io.StringIO(code).readline):
            if item.type in (token.NAME, token.OP, token.NUMBER, token.STRING):
                tokens.append(item.string)
            elif item.type in (token.INDENT, token.DEDENT, token.NEWLINE):
                tokens.append(token.tok_name[item.type])
    except (tokenize.TokenError, SyntaxError):
        # У неполных фрагментов PyVul сохраняем слова и знаки.
        return re.findall(r"\w+|[^\w\s]", code)
    return tokens


def build_vectorizer():
    return TfidfVectorizer(
        tokenizer=python_tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/pyvul"))
    parser.add_argument("--output", type=Path, default=Path("results/logreg.json"))
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()

    train_code, train_labels = load_split(args.data / "train.jsonl")
    validation_code, validation_labels = load_split(args.data / "validation.jsonl")
    vectorizer = build_vectorizer()
    train = vectorizer.fit_transform(train_code)
    validation = vectorizer.transform(validation_code)
    candidates = (0.01, 0.1, 1.0, 10.0) if args.tune else (1.0,)
    trials = []
    best_ap = -1
    for c in candidates:
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(train, train_labels)
        scores = model.predict_proba(validation)[:, 1]
        ap = float(average_precision_score(validation_labels, scores))
        trials.append({"C": c, "average_precision": ap})
        if ap > best_ap:
            best_ap, best_c, best_scores = ap, c, scores

    metrics = {
        "model": "logistic_regression_tfidf",
        "split": "validation",
        "train_size": len(train_labels),
        "validation_size": len(validation_labels),
        "params": {"C": best_c},
        **validation_metrics(validation_labels, best_scores),
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(metrics, indent=2)
    args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
