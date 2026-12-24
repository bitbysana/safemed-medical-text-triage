import json
import time

import constants
from src import data, modeling


def main():
    constants.ensure_dirs()
    modeling.set_seed(constants.SEED)
    device = modeling.get_device()

    labels = data.load_labels()
    train_frame = data.load_split("train", max_rows=constants.MAX_TRAIN_SAMPLES)
    val_frame = data.load_split("val", max_rows=constants.MAX_EVAL_SAMPLES)
    print(f"Training on {device} with {len(train_frame)} statements ({constants.PROFILE} profile)")

    tokenizer, model = modeling.load_pretrained(constants.PRETRAINED_DIR, labels)
    modeling.freeze_lower_layers(model, constants.FROZEN_LAYERS)

    train_loader = data.make_loader(
        train_frame["text"],
        data.encode_labels(train_frame, labels),
        tokenizer,
        constants.BATCH_SIZE,
        shuffle=True,
        max_length=constants.MAX_LENGTH,
    )
    val_loader = data.make_loader(
        val_frame["text"],
        data.encode_labels(val_frame, labels),
        tokenizer,
        constants.BATCH_SIZE * 2,
        max_length=constants.MAX_LENGTH,
    )

    start = time.time()
    history = modeling.train(
        model,
        tokenizer,
        train_loader,
        val_loader,
        device,
        epochs=constants.EPOCHS,
        save_dir=constants.FINETUNED_DIR,
        warmup_ratio=constants.WARMUP_RATIO,
        weight_decay=constants.WEIGHT_DECAY,
        learning_rate=constants.LEARNING_RATE,
    )

    log = {
        "model": constants.MODEL_NAME,
        "device": str(device),
        "profile": constants.PROFILE,
        "epochs": constants.EPOCHS,
        "val_size": len(val_frame),
        "train_size": len(train_frame),
        "batch_size": constants.BATCH_SIZE,
        "max_length": constants.MAX_LENGTH,
        "frozen_layers": constants.FROZEN_LAYERS,
        "learning_rate": constants.LEARNING_RATE,
        "minutes": round((time.time() - start) / 60, 1),
        "history": history,
    }
    (constants.RESULTS_DIR / "training_log.json").write_text(json.dumps(log, indent=2))
    print(f"Saved the best epoch to {constants.FINETUNED_DIR}")


if __name__ == "__main__":
    main()
