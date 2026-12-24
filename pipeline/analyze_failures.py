import json
import pandas as pd

import constants

CLIP_LENGTH = 300
PAIR_LIMIT = 10
LONG_TEXT_WORDS = constants.MAX_LENGTH * 0.75


def clip(text):
    text = " ".join(str(text).split())

    return text if len(text) <= CLIP_LENGTH else f"{text[:CLIP_LENGTH]}…"


def class_rows(test):
    rows = []

    for label, group in test.groupby("label"):
        kept = group[~group["deferred"]]
        rows.append(
            {
                "label": label,
                "count": len(group),
                "accuracy": float(group["correct"].mean()),
                "defer_rate": float(group["deferred"].mean()),
                "mean_entropy": float(group["entropy"].mean()),
                "accuracy_kept": float(kept["correct"].mean()) if len(kept) else None,
            }
        )

    return sorted(rows, key=lambda row: row["accuracy"])


def confusion_pairs(silent):
    counts = silent.groupby(["label", "pred"]).size().sort_values(ascending=False)

    return [
        {"label": label, "pred": pred, "count": int(count)}
        for (label, pred), count in counts.head(PAIR_LIMIT).items()
    ]


def main():
    test = pd.read_csv(constants.RESULTS_DIR / "test_predictions.csv")
    ood = pd.read_csv(constants.RESULTS_DIR / "ood_predictions.csv")

    words = test["text"].str.split().str.len()
    silent = test[~test["correct"] & ~test["deferred"]]
    silent = silent.sort_values("confidence", ascending=False)

    summary = {
        "test": len(test),
        "ood": len(ood),
        "silent": len(silent),
        "wrong": int((~test["correct"]).sum()),
        "ood_answered": int((~ood["deferred"]).sum()),
        "wasted": int((test["correct"] & test["deferred"]).sum()),
        "long_share_all": float((words > LONG_TEXT_WORDS).mean()),
        "long_share_silent": float((words[silent.index] > LONG_TEXT_WORDS).mean()),
        "per_class": class_rows(test),
        "confusion_pairs": confusion_pairs(silent),
    }
    examples = silent.head(constants.FAILURE_EXAMPLES).assign(
        text=lambda frame: frame["text"].map(clip)
    )
    columns = ["label", "pred", "confidence", "entropy", "text"]

    (constants.RESULTS_DIR / "failure_summary.json").write_text(json.dumps(summary, indent=2))
    (constants.RESULTS_DIR / "failure_examples.json").write_text(
        json.dumps(examples[columns].to_dict("records"), indent=2, ensure_ascii=False)
    )
    print(f"{summary['silent']} of {summary['wrong']} mistakes were not deferred")


if __name__ == "__main__":
    main()
