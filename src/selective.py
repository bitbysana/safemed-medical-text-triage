import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def predictive_entropy(probs):
    clipped = np.clip(probs, 1e-12, 1.0)

    return -(clipped * np.log(clipped)).sum(axis=1)


def risk_coverage_curve(uncertainty, correct):
    order = np.argsort(uncertainty, kind="stable")
    hits = np.asarray(correct, dtype=float)[order]
    answered = np.arange(1, len(hits) + 1)

    return answered / len(hits), 1.0 - np.cumsum(hits) / answered


def aurc(uncertainty, correct):
    _, risk = risk_coverage_curve(uncertainty, correct)

    return float(risk.mean())


def ranked_outcomes(uncertainty, correct):
    order = np.argsort(uncertainty, kind="stable")

    return "".join("1" if hit else "0" for hit in np.asarray(correct)[order])


def ood_auroc(uncertainty_in, uncertainty_out):
    labels = np.r_[np.zeros(len(uncertainty_in)), np.ones(len(uncertainty_out))]

    return float(roc_auc_score(labels, np.r_[uncertainty_in, uncertainty_out]))


def threshold_for_defer_rate(uncertainty, defer_rate):
    return float(np.quantile(uncertainty, 1.0 - defer_rate))


def deferral_report(uncertainty, y_true, y_pred, threshold):
    deferred = uncertainty > threshold
    kept = ~deferred
    correct = y_true == y_pred
    wrong = ~correct

    return {
        "threshold": float(threshold),
        "defer_rate": float(deferred.mean()),
        "accuracy_all": float(correct.mean()),
        "accuracy_kept": float(correct[kept].mean()) if kept.any() else None,
        "macro_f1_all": float(f1_score(y_true, y_pred, average="macro")),
        "macro_f1_kept": (
            float(f1_score(y_true[kept], y_pred[kept], average="macro")) if kept.any() else None
        ),
        "errors_caught": float((wrong & deferred).sum() / max(wrong.sum(), 1)),
    }
