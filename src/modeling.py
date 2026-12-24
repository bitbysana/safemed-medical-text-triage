import time
import torch
import random
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    AutoModelForSequenceClassification,
)

NO_DECAY = ("bias", "LayerNorm.weight")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pretrained(path, labels):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: index for index, label in enumerate(labels)},
    )

    return tokenizer, model


def load_finetuned(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)

    return tokenizer, model


def freeze_lower_layers(model, count):
    if not count:
        return

    frozen = [model.base_model.embeddings, *model.base_model.encoder.layer[:count]]

    for module in frozen:
        module.requires_grad_(False)


def build_optimizer(model, learning_rate, weight_decay):
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    decayed = [param for name, param in trainable if not name.endswith(NO_DECAY)]
    undecayed = [param for name, param in trainable if name.endswith(NO_DECAY)]

    return torch.optim.AdamW(
        [
            {"params": decayed, "weight_decay": weight_decay},
            {"params": undecayed, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


def train_epoch(model, loader, optimizer, scheduler, device, log_every=25):
    model.train()
    running_loss = 0.0
    start = time.time()

    for step, batch in enumerate(loader, 1):
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch).loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running_loss += loss.item()

        if step % log_every == 0 or step == len(loader):
            minutes = (time.time() - start) / 60
            print(f"  step {step}/{len(loader)}, loss {running_loss / step:.4f}, {minutes:.1f} min")

    return running_loss / len(loader)


def train(
    model,
    tokenizer,
    train_loader,
    val_loader,
    device,
    epochs,
    learning_rate,
    weight_decay,
    warmup_ratio,
    save_dir,
):
    model.to(device)
    total_steps = epochs * len(train_loader)
    optimizer = build_optimizer(model, learning_rate, weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(warmup_ratio * total_steps),
        total_steps,
    )
    history = []
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        logits, labels = predict_logits(model, val_loader, device)
        predicted = logits.argmax(1)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": accuracy_score(labels, predicted),
            "val_macro_f1": f1_score(labels, predicted, average="macro"),
        }
        history.append(record)
        print(f"  accuracy {record['val_accuracy']:.4f}, macro-F1 {record['val_macro_f1']:.4f}")

        if record["val_macro_f1"] > best_f1:
            best_f1 = record["val_macro_f1"]
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    return history


@torch.inference_mode()
def predict_logits(model, loader, device):
    model.to(device).eval()
    all_logits, all_labels = [], []

    for batch in loader:
        labels = batch.pop("labels")
        batch = {key: value.to(device) for key, value in batch.items()}
        all_logits.append(model(**batch).logits.float().cpu())
        all_labels.append(labels)

    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def enable_dropout(model):
    model.eval()

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()


@torch.inference_mode()
def mc_dropout_probs(model, loader, device, n_samples=20, seed=0):
    torch.manual_seed(seed)
    model.to(device)
    enable_dropout(model)
    means = []

    for batch in loader:
        batch.pop("labels")
        batch = {key: value.to(device) for key, value in batch.items()}
        total = sum(
            torch.softmax(model(**batch).logits.float(), dim=-1) for _ in range(n_samples)
        )
        means.append((total / n_samples).cpu())

    model.eval()

    return torch.cat(means).numpy()


@torch.inference_mode()
def predict_one(model, tokenizer, text, device, max_length=128, n_samples=20, seed=0):
    encoded = tokenizer([text], truncation=True, max_length=max_length, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    model.to(device).eval()
    logits = model(**encoded).logits.float().cpu().numpy()[0]

    torch.manual_seed(seed)
    enable_dropout(model)
    repeated = {key: value.repeat(n_samples, 1) for key, value in encoded.items()}
    passes = torch.softmax(model(**repeated).logits.float(), dim=-1).cpu().numpy()
    model.eval()

    return logits, passes
