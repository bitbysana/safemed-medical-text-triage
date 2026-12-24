import threading
import numpy as np
from functools import lru_cache

import constants
from shared.enums import Decision
from src import calibration, modeling
from src.selective import predictive_entropy

from .outputs import read_result

predict_lock = threading.Lock()


class ModelNotReady(Exception):
    pass


def model_ready():
    return (constants.FINETUNED_DIR / "config.json").exists()


@lru_cache(maxsize=1)
def load_model():
    return modeling.load_finetuned(constants.FINETUNED_DIR)


def decide(entropy, threshold):
    if threshold is None:
        return Decision.UNKNOWN

    return Decision.DEFER if entropy > threshold else Decision.ANSWER


def predict(text):
    if not model_ready():
        raise ModelNotReady

    rule = read_result("abstention_rule.json") or {}
    temperature = rule.get("temperature", 1.0)
    threshold = rule.get("entropy_threshold")

    with predict_lock:
        tokenizer, model = load_model()
        logits, passes = modeling.predict_one(
            model,
            tokenizer,
            text,
            modeling.get_device(),
            n_samples=rule.get("mc_samples", constants.MC_SAMPLES),
            max_length=rule.get("max_length", constants.MAX_LENGTH),
        )

    labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
    probs = passes.mean(axis=0)
    entropy = float(predictive_entropy(probs[None])[0])
    max_entropy = float(np.log(len(labels)))
    order = np.argsort(-probs)
    label = labels[order[0]]

    return {
        "label": label,
        "entropy": entropy,
        "passes": len(passes),
        "decision": decide(entropy, threshold),
        "show_crisis_note": label == constants.CRISIS_LABEL,
        "doubt": entropy / max_entropy,
        "doubt_limit": threshold / max_entropy if threshold is not None else None,
        "confidence": float(probs.max()),
        "raw_confidence": float(calibration.softmax(logits[None])[0].max()),
        "scaled_confidence": float(calibration.softmax(logits[None], temperature)[0].max()),
        "classes": [
            {
                "label": labels[index],
                "probability": float(probs[index]),
                "passes": [round(float(value), 4) for value in passes[:, index]],
            }
            for index in order
        ],
    }
