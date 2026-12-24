import json
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import constants
from pipeline import report
from shared.enums import Method
from src import calibration, data, modeling, plots, selective

HISTOGRAM_BINS = 24


def uncertainty(method, probs):
    if method == Method.MC_DROPOUT:
        return selective.predictive_entropy(probs)

    return 1.0 - probs.max(axis=1)


def collect_probabilities(model, loaders, y_val, device):
    logits = {
        name: modeling.predict_logits(model, loader, device)[0] for name, loader in loaders.items()
    }
    temperature = calibration.fit_temperature(logits["val"], y_val)
    print(f"Temperature {temperature:.3f}, now {constants.MC_SAMPLES} dropout passes")

    probs = {
        Method.SOFTMAX: {name: calibration.softmax(value) for name, value in logits.items()},
        Method.TEMPERATURE: {
            name: calibration.softmax(value, temperature) for name, value in logits.items()
        },
        Method.MC_DROPOUT: {
            name: modeling.mc_dropout_probs(model, loader, device, constants.MC_SAMPLES)
            for name, loader in loaders.items()
        },
    }

    return probs, temperature


def score_method(method, probs, y_test):
    predicted = probs["test"].argmax(axis=1)
    correct = predicted == y_test
    doubt = uncertainty(method, probs["test"])

    return {
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro"),
        "ece": calibration.expected_calibration_error(
            probs["test"],
            y_test,
            constants.ECE_BINS,
        ),
        "nll": calibration.negative_log_likelihood(probs["test"], y_test),
        "aurc": selective.aurc(doubt, correct),
        "ranked": selective.ranked_outcomes(doubt, correct),
        "reliability": calibration.reliability_bins(probs["test"], y_test, constants.ECE_BINS),
    }


def score_ood(method, probs):
    confidence = probs["ood"].max(axis=1)

    return {
        "auroc": selective.ood_auroc(
            uncertainty(method, probs["test"]),
            uncertainty(method, probs["ood"]),
        ),
        "mean_confidence_ood": float(confidence.mean()),
        "share_ood_above_90": float((confidence > 0.9).mean()),
        "mean_confidence_in": float(probs["test"].max(axis=1).mean()),
    }


def deferral_rows(method, probs, y_test):
    val_doubt = uncertainty(method, probs["val"])
    test_doubt = uncertainty(method, probs["test"])
    predicted = probs["test"].argmax(axis=1)
    rows = []

    for rate in constants.DEFER_RATES:
        threshold = selective.threshold_for_defer_rate(val_doubt, rate)
        result = selective.deferral_report(test_doubt, y_test, predicted, threshold)
        rows.append({"method": method, "target_rate": rate, **result})

    return rows


def entropy_histogram(test_entropy, ood_entropy, max_entropy):
    edges = np.linspace(0.0, max_entropy, HISTOGRAM_BINS + 1)

    return {
        "edges": edges.round(4).tolist(),
        "statements": (np.histogram(test_entropy, edges)[0] / len(test_entropy)).tolist(),
        "news": (np.histogram(ood_entropy, edges)[0] / len(ood_entropy)).tolist(),
    }


def save_predictions(test_frame, ood_frame, probs, labels, threshold):
    test_probs = probs[Method.MC_DROPOUT]["test"]
    test_entropy = selective.predictive_entropy(test_probs)
    test_frame = test_frame.assign(
        pred=[labels[index] for index in test_probs.argmax(axis=1)],
        confidence=test_probs.max(axis=1).round(4),
        entropy=test_entropy.round(4),
        deferred=test_entropy > threshold,
    )
    test_frame["correct"] = test_frame["pred"] == test_frame["label"]
    test_frame.to_csv(constants.RESULTS_DIR / "test_predictions.csv", index=False)

    ood_probs = probs[Method.MC_DROPOUT]["ood"]
    ood_entropy = selective.predictive_entropy(ood_probs)
    ood_frame.assign(
        pred=[labels[index] for index in ood_probs.argmax(axis=1)],
        confidence=ood_probs.max(axis=1).round(4),
        entropy=ood_entropy.round(4),
        deferred=ood_entropy > threshold,
    ).to_csv(constants.RESULTS_DIR / "ood_predictions.csv", index=False)


def main():
    constants.ensure_dirs()
    modeling.set_seed(constants.SEED)
    device = modeling.get_device()

    labels = data.load_labels()
    tokenizer, model = modeling.load_finetuned(constants.FINETUNED_DIR)
    frames = {
        "val": data.load_split("val", max_rows=constants.MAX_EVAL_SAMPLES),
        "test": data.load_split("test", max_rows=constants.MAX_EVAL_SAMPLES),
        "ood": data.load_split("ood_news", max_rows=constants.OOD_SAMPLES),
    }
    targets = {
        "val": data.encode_labels(frames["val"], labels),
        "test": data.encode_labels(frames["test"], labels),
        "ood": np.zeros(len(frames["ood"]), dtype=int),
    }
    loaders = {
        name: data.make_loader(
            frame["text"],
            targets[name],
            tokenizer,
            constants.BATCH_SIZE * 2,
            max_length=constants.MAX_LENGTH,
        )
        for name, frame in frames.items()
    }
    sizes = {name: len(frame) for name, frame in frames.items()}
    print(f"Evaluating on {device}: {sizes}")

    y_test = targets["test"]
    probs, temperature = collect_probabilities(model, loaders, targets["val"], device)
    entropy = {
        name: selective.predictive_entropy(value)
        for name, value in probs[Method.MC_DROPOUT].items()
    }
    max_entropy = float(np.log(len(labels)))
    threshold = selective.threshold_for_defer_rate(entropy["val"], constants.DEFAULT_DEFER_RATE)

    rule = {
        "temperature": temperature,
        "max_entropy": max_entropy,
        "entropy_threshold": threshold,
        "max_length": constants.MAX_LENGTH,
        "mc_samples": constants.MC_SAMPLES,
        "target_defer_rate": constants.DEFAULT_DEFER_RATE,
    }
    oracle_correct = probs[Method.MC_DROPOUT]["test"].argmax(axis=1) == y_test
    matrix = confusion_matrix(
        y_test,
        probs[Method.MC_DROPOUT]["test"].argmax(axis=1),
        labels=range(len(labels)),
    )
    metrics = {
        "profile": constants.PROFILE,
        "labels": labels,
        "sizes": sizes,
        "rule": rule,
        "methods": {method: score_method(method, probs[method], y_test) for method in Method},
        "oracle_aurc": selective.aurc(-oracle_correct.astype(float), oracle_correct),
        "ood": {
            "methods": {method: score_ood(method, probs[method]) for method in Method},
            "histogram": entropy_histogram(entropy["test"], entropy["ood"], max_entropy),
            "deferred_share": float((entropy["ood"] > threshold).mean()),
        },
        "deferral": [
            row for method in Method for row in deferral_rows(method, probs[method], y_test)
        ],
        "confusion_matrix": matrix.tolist(),
    }

    save_predictions(frames["test"], frames["ood"], probs, labels, threshold)
    (constants.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (constants.RESULTS_DIR / "abstention_rule.json").write_text(json.dumps(rule, indent=2))

    table = report.results_table(metrics)
    (constants.RESULTS_DIR / "results_table.md").write_text(table)
    plots.reliability_diagrams(metrics, constants.FIGURES_DIR / "reliability_diagram.png")
    plots.risk_coverage(metrics, constants.FIGURES_DIR / "risk_coverage.png")
    plots.ood_histogram(metrics, constants.FIGURES_DIR / "ood_entropy.png")
    plots.confusion(metrics, constants.FIGURES_DIR / "confusion_matrix.png")
    print(table)


if __name__ == "__main__":
    main()
