from shared.enums import Method


def percent(value, digits=2):
    return "n/a" if value is None else f"{value * 100:.{digits}f}"


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]

    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def results_table(metrics):
    rule = metrics["rule"]
    names = {
        Method.SOFTMAX: Method.SOFTMAX.title,
        Method.TEMPERATURE: f"{Method.TEMPERATURE.title} (T = {rule['temperature']:.2f})",
        Method.MC_DROPOUT: f"{Method.MC_DROPOUT.title} ({rule['mc_samples']} passes)",
    }

    scores = markdown_table(
        ["Method", "Accuracy %", "Macro-F1 %", "ECE %", "NLL", "AURC %"],
        [
            [
                names[method],
                percent(row["accuracy"]),
                percent(row["macro_f1"]),
                percent(row["ece"]),
                f"{row['nll']:.3f}",
                percent(row["aurc"]),
            ]
            for method, row in metrics["methods"].items()
        ],
    )
    news = markdown_table(
        ["Method", "AUROC", "Confidence on statements %", "Confidence on news %", "News above 90%"],
        [
            [
                names[method],
                f"{row['auroc']:.3f}",
                percent(row["mean_confidence_in"]),
                percent(row["mean_confidence_ood"]),
                percent(row["share_ood_above_90"]),
            ]
            for method, row in metrics["ood"]["methods"].items()
        ],
    )
    deferral = markdown_table(
        ["Method", "Target %", "Deferred %", "Accuracy, all %", "Accuracy, kept %", "Caught %"],
        [
            [
                names[row["method"]],
                percent(row["target_rate"], 0),
                percent(row["defer_rate"]),
                percent(row["accuracy_all"]),
                percent(row["accuracy_kept"]),
                percent(row["errors_caught"]),
            ]
            for row in metrics["deferral"]
        ],
    )
    sections = [
        ("Classification and calibration", scores),
        ("News text", news),
        ("Deferral", deferral),
    ]

    return "\n\n".join(f"### {title}\n\n{table}" for title, table in sections) + "\n"
