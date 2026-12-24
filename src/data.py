import json
import torch
import pandas as pd
from torch.utils.data import DataLoader

import constants


def load_labels():
    return json.loads((constants.PROCESSED_DIR / "labels.json").read_text())


def load_split(name, max_rows=None, seed=constants.SEED):
    frame = pd.read_csv(constants.PROCESSED_DIR / f"{name}.csv")

    if max_rows and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    return frame


def encode_labels(frame, labels):
    return frame["label"].map({name: index for index, name in enumerate(labels)}).to_numpy()


def make_loader(texts, label_ids, tokenizer, batch_size, shuffle=False, max_length=128):
    def collate(batch):
        encoded = tokenizer(
            [text for text, _ in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([label for _, label in batch], dtype=torch.long)

        return encoded

    return DataLoader(
        list(zip(texts, label_ids)),
        shuffle=shuffle,
        collate_fn=collate,
        batch_size=batch_size,
        generator=torch.Generator().manual_seed(constants.SEED),
    )
