import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from shared.enums import Method

matplotlib.use("Agg")

INK = "#1a1c1e"
MUTED = "#63686e"
GRID = "#e6e8ea"
AXIS = "#c3c7cb"
COLORS = {
    Method.SOFTMAX: "#257de0",
    Method.MC_DROPOUT: "#0f9d7e",
    Method.TEMPERATURE: "#e0632a",
}
HEAT = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#8ecfbf", "#0f9d7e", "#07503f"])

plt.rcParams.update(
    {
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "font.family": "sans-serif",
        "grid.color": GRID,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def save(figure, path):
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def draw_reliability(axis, bins, color):
    lower = np.array(bins["lower"])
    width = np.array(bins["upper"]) - lower
    accuracy = np.array(bins["accuracy"])
    confidence = np.array(bins["confidence"])
    used = np.array(bins["count"]) > 0

    axis.bar(
        lower[used],
        confidence[used] - accuracy[used],
        width[used],
        accuracy[used],
        align="edge",
        color=color,
        alpha=0.22,
        edgecolor="white",
        label="Gap to confidence",
    )
    axis.bar(
        lower[used],
        accuracy[used],
        width[used],
        align="edge",
        color=color,
        edgecolor="white",
        label="Accuracy",
    )
    axis.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1.2, label="Perfect calibration")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence")


def reliability_diagrams(metrics, path):
    methods = metrics["methods"]
    figure, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 4.2), sharey=True)

    for axis, (method, scores) in zip(axes, methods.items()):
        draw_reliability(axis, scores["reliability"], COLORS[method])
        axis.set_title(f"{method.title}\nECE = {scores['ece'] * 100:.2f}%")

    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="upper left")
    save(figure, path)


def risk_coverage(metrics, path):
    figure, axis = plt.subplots(figsize=(6.4, 4.4))

    for method, scores in metrics["methods"].items():
        hits = np.array([int(hit) for hit in scores["ranked"]])
        answered = np.arange(1, len(hits) + 1)
        risk = 1 - np.cumsum(hits) / answered
        label = f"{method.title} (AURC {scores['aurc'] * 100:.2f})"
        axis.plot(answered / len(hits) * 100, risk * 100, color=COLORS[method], label=label)

    axis.set(
        xlim=(0, 100),
        ylim=(0, None),
        xlabel="Cases the model answers (%)",
        ylabel="Error rate on answered cases (%)",
        title="Risk-coverage on the test set",
    )
    axis.legend(loc="upper left")
    save(figure, path)


def ood_histogram(metrics, path):
    histogram = metrics["ood"]["histogram"]
    edges = np.array(histogram["edges"])
    figure, axis = plt.subplots(figsize=(6.4, 4.0))

    for key, label, color in (
        ("statements", "Mental-health statements", COLORS[Method.SOFTMAX]),
        ("news", "News articles", COLORS[Method.TEMPERATURE]),
    ):
        share = np.array(histogram[key]) * 100
        axis.stairs(share, edges, fill=True, color=color, alpha=0.5, label=label)

    axis.set(
        xlabel="Predictive entropy (MC Dropout)",
        ylabel="Share of texts (%)",
        title="Doubt on familiar and unfamiliar text",
    )
    axis.legend()
    save(figure, path)


def confusion(metrics, path):
    labels = metrics["labels"]
    counts = np.array(metrics["confusion_matrix"], dtype=float)
    shares = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    figure, axis = plt.subplots(figsize=(len(labels) + 2.5, 0.9 * len(labels) + 2))
    axis.imshow(shares, cmap=HEAT, vmin=0, vmax=1)
    axis.grid(False)

    for (row, column), share in np.ndenumerate(shares):
        color = "white" if share > 0.5 else INK
        axis.text(column, row, f"{share:.2f}", ha="center", va="center", fontsize=8, color=color)

    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (share of each true class)")
    save(figure, path)
