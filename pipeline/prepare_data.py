import json
import pandas as pd
from sklearn.model_selection import train_test_split

import constants
from src.text_utils import clean_text, word_count


def load_raw():
    frame = pd.read_csv(constants.RAW_DIR / "mental_health" / constants.RAW_CSV_NAME)

    return frame.rename(columns={"statement": "text", "status": "label"})[["text", "label"]]


def clean(frame):
    counts = {"raw_rows": len(frame)}

    frame = frame.dropna(subset=["text", "label"]).copy()
    counts["after_dropna"] = len(frame)

    frame["text"] = frame["text"].map(clean_text)
    frame = frame[frame["text"].map(word_count) >= constants.MIN_WORDS]
    counts["after_min_words"] = len(frame)

    labels_per_text = frame.groupby("text")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    counts["conflicting_duplicate_texts"] = len(conflicting)

    frame = frame[~frame["text"].isin(conflicting)].drop_duplicates(subset="text")
    counts["final_rows"] = len(frame)

    return frame.reset_index(drop=True), counts


def split(frame):
    held_out = constants.VAL_FRACTION + constants.TEST_FRACTION
    train, rest = train_test_split(
        frame,
        test_size=held_out,
        stratify=frame["label"],
        random_state=constants.SEED,
    )
    val, test = train_test_split(
        rest,
        stratify=rest["label"],
        random_state=constants.SEED,
        test_size=constants.TEST_FRACTION / held_out,
    )

    return {"train": train, "val": val, "test": test}


def prepare_news():
    path = next((constants.RAW_DIR / "ag_news").rglob("*.parquet"))
    news = pd.read_parquet(path)
    size = min(constants.OOD_POOL_SIZE, len(news))
    news = news.sample(n=size, random_state=constants.SEED)

    return pd.DataFrame({"text": news["text"].map(clean_text)})


def main():
    constants.ensure_dirs()

    frame, summary = clean(load_raw())
    splits = split(frame)
    news = prepare_news()
    labels = sorted(frame["label"].unique())

    for name, part in splits.items():
        part.to_csv(constants.PROCESSED_DIR / f"{name}.csv", index=False)
    news.to_csv(constants.PROCESSED_DIR / "ood_news.csv", index=False)
    (constants.PROCESSED_DIR / "labels.json").write_text(json.dumps(labels, indent=2))

    summary["labels"] = labels
    summary["split_sizes"] = {name: len(part) for name, part in splits.items()}
    summary["split_sizes"]["ood_news"] = len(news)
    summary["class_counts"] = {
        name: part["label"].value_counts().to_dict() for name, part in splits.items()
    }
    (constants.SUMMARY_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
