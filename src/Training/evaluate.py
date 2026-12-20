"""Shared metrics for all models."""
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def metrics(y_true, y_pred) -> dict:
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "offensive_f1": f1_score(y_true, y_pred, pos_label=1),
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
