import constants


def pipeline_steps():
    results = constants.RESULTS_DIR
    prepared = (constants.PROCESSED_DIR / "labels.json").exists()
    steps = [
        {
            "title": "Download the data and RoBERTa",
            "command": "python -m pipeline.download_data",
            "done": prepared or (constants.PRETRAINED_DIR / "config.json").exists(),
        },
        {
            "title": "Clean the text and split it",
            "command": "python -m pipeline.prepare_data",
            "done": prepared,
        },
        {
            "title": "Fine-tune RoBERTa",
            "command": "python -m pipeline.train",
            "done": (constants.FINETUNED_DIR / "config.json").exists(),
        },
        {
            "title": "Measure calibration and deferral",
            "command": "python -m pipeline.evaluate",
            "done": (results / "metrics.json").exists(),
        },
        {
            "title": "Collect the mistakes",
            "command": "python -m pipeline.analyze_failures",
            "done": (results / "failure_summary.json").exists(),
        },
    ]

    return steps
