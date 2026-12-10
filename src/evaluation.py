import json

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def load_split(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    return [row["code"] for row in rows], [row["label"] for row in rows]


def validation_metrics(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    # Последняя точка PR-кривой не соответствует ни одному порогу.
    total = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1], total,
        out=np.zeros_like(total), where=total > 0,
    )
    threshold = float(thresholds[np.argmax(f1_scores)])
    return classification_metrics(labels, probabilities, threshold)


def classification_metrics(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0
    )
    return {
        "threshold": threshold,
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
