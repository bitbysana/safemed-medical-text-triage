import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exponentials = np.exp(scaled)

    return exponentials / exponentials.sum(axis=1, keepdims=True)


def reliability_bins(probs, labels, n_bins=15):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)

    bins = {
        "lower": edges[:-1].tolist(),
        "upper": edges[1:].tolist(),
        "accuracy": [],
        "confidence": [],
        "count": [],
    }

    for index in range(n_bins):
        in_bin = bin_index == index
        count = int(in_bin.sum())
        bins["count"].append(count)
        bins["accuracy"].append(float(correct[in_bin].mean()) if count else 0.0)
        bins["confidence"].append(float(confidence[in_bin].mean()) if count else 0.0)

    return bins


def expected_calibration_error(probs, labels, n_bins=15):
    bins = reliability_bins(probs, labels, n_bins)
    total = len(labels)

    return float(
        sum(
            count / total * abs(accuracy - confidence)
            for accuracy, confidence, count in zip(
                bins["accuracy"],
                bins["confidence"],
                bins["count"],
            )
        )
    )


def negative_log_likelihood(probs, labels):
    true_class = probs[np.arange(len(labels)), labels]

    return float(-np.mean(np.log(np.clip(true_class, 1e-12, 1.0))))


def fit_temperature(logits, labels, bounds=(0.05, 10.0)):
    def objective(temperature):
        return negative_log_likelihood(softmax(logits, temperature), labels)

    return float(minimize_scalar(objective, bounds=bounds, method="bounded").x)
