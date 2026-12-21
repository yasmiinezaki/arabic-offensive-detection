"""The same metrics for every model."""
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute(y_true, y_pred) -> dict:
    return {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "offensive_f1": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
