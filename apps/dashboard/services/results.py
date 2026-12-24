from shared.enums import Method

LOWER_IS_BETTER = ("ece", "nll", "aurc")


def method_rows(metrics):
    methods = metrics["methods"]
    news = metrics["ood"]["methods"]
    best = {key: min(methods, key=lambda name: methods[name][key]) for key in LOWER_IS_BETTER}
    best["auroc"] = max(news, key=lambda name: news[name]["auroc"])

    return [
        {
            "key": name,
            "ood": news[name],
            "title": Method(name).title,
            "best": [key for key, winner in best.items() if winner == name],
            **scores,
        }
        for name, scores in methods.items()
    ]


def deferral_rows(metrics):
    return [
        {
            **row,
            "title": Method(row["method"]).title,
            "gain": row["accuracy_kept"] - row["accuracy_all"],
        }
        for row in metrics["deferral"]
    ]


def chart_data(metrics):
    return {
        "labels": metrics["labels"],
        "histogram": metrics["ood"]["histogram"],
        "threshold": metrics["rule"]["entropy_threshold"],
        "confusion": metrics["confusion_matrix"],
        "methods": {
            name: {
                "title": Method(name).title,
                "ece": scores["ece"],
                "ranked": scores["ranked"],
                "reliability": scores["reliability"],
            }
            for name, scores in metrics["methods"].items()
        },
    }


def handoff_data(metrics):
    return {
        "ranked": metrics["methods"][Method.MC_DROPOUT]["ranked"],
        "rate": metrics["rule"]["target_defer_rate"],
    }
