"""Generate reproducible report figures from committed pipeline artifacts."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "report" / "evidence"
WHAT_IF = ROOT / "outputs" / "what_if"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.8,
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(EVIDENCE / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def tfma_slices() -> None:
    labels = ["Overall", "Female", "Male", "Family: no", "Family: yes"]
    accuracy = [0.5753, 0.6077, 0.5435, 0.5953, 0.5533]
    auc = [0.4892, 0.4483, 0.5274, 0.5261, 0.4516]
    recall = [0.0556, 0.0438, 0.0651, 0.0789, 0.0325]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - width, accuracy, width, label="Binary accuracy", color="#2563eb")
    ax.bar(x, auc, width, label="AUC", color="#0d9488")
    ax.bar(x + width, recall, width, label="Recall", color="#f97316")
    ax.set_title("TFMA metrics by evaluation slice — candidate model")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 0.7)
    ax.set_xticks(x, labels)
    ax.legend(ncols=3, loc="upper right")
    ax.text(
        0.01,
        0.97,
        "Artifact: Evaluator/evaluation/81 (730 examples)",
        transform=ax.transAxes,
        va="top",
        color="#475569",
    )
    _save(fig, "tfma_slice_metrics.png")


def tfma_runs() -> None:
    labels = ["Earlier blessed", "Dropout 0.10", "Dropout 0.20"]
    accuracy = [0.5521, 0.5685, 0.5753]
    auc = [0.4983, 0.4869, 0.4892]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars1 = ax.bar(x - width / 2, accuracy, width, label="Binary accuracy", color="#2563eb")
    bars2 = ax.bar(x + width / 2, auc, width, label="AUC", color="#0d9488")
    ax.set_title("Model-run comparison")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0.42, 0.62)
    ax.set_xticks(x, labels)
    ax.legend()
    ax.bar_label(bars1, fmt="%.4f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.4f", padding=3, fontsize=9)
    ax.text(
        0.01,
        0.02,
        "Accuracy improved, but AUC remains near random ranking (0.50).",
        transform=ax.transAxes,
        color="#9a3412",
    )
    _save(fig, "tfma_model_comparison.png")


def counterfactuals() -> None:
    with (WHAT_IF / "counterfactuals.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    baseline = float(rows[0]["obesity_probability"])
    configs = [
        (rows[1], "Counterfactual 1 — Weight +20 kg", "counterfactual_weight.png", "Weight: 135.5 → 155.5 kg"),
        (rows[2], "Counterfactual 2 — Activity to maximum", "counterfactual_activity.png", "FAF: observed → 3.0"),
        (rows[3], "Counterfactual 3 — Family-history flip", "counterfactual_family_history.png", "family history: yes → no"),
    ]
    for row, title, filename, change in configs:
        changed = float(row["obesity_probability"])
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        bars = ax.bar(["Baseline", "Changed example"], [baseline, changed], color=["#64748b", "#2563eb"])
        ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.5, label="Decision threshold = 0.50")
        ax.set_ylim(0.44, 0.52)
        ax.set_ylabel("Predicted obesity probability")
        ax.set_title(title)
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.legend(loc="upper right")
        ax.text(0.02, 0.05, change, transform=ax.transAxes, color="#334155")
        _save(fig, filename)


def fairness_thresholds() -> None:
    values = defaultdict(lambda: defaultdict(list))
    with (WHAT_IF / "fairness_thresholds.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            gender = row["Gender"]
            values[gender]["threshold"].append(float(row["threshold"]))
            values[gender]["tpr"].append(float(row["true_positive_rate"]))
            values[gender]["fpr"].append(float(row["false_positive_rate"]))
            values[gender]["ppr"].append(float(row["positive_prediction_rate"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharex=True, sharey=True)
    colors = {"Female": "#7c3aed", "Male": "#0891b2"}
    for gender in ("Female", "Male"):
        axes[0].plot(values[gender]["threshold"], values[gender]["tpr"], marker="o", label=gender, color=colors[gender])
        axes[1].plot(values[gender]["threshold"], values[gender]["fpr"], marker="o", label=gender, color=colors[gender])
    for ax, title, ylabel in zip(axes, ["True-positive rate", "False-positive rate"], ["TPR", "FPR"]):
        ax.axvline(0.5, color="#dc2626", linestyle="--", label="Selected threshold")
        ax.set_title(title)
        ax.set_xlabel("Decision threshold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.03)
        ax.legend()
    fig.suptitle("Fairness threshold analysis by gender", fontsize=14, fontweight="bold")
    _save(fig, "fairness_threshold_analysis.png")


def partial_dependence() -> None:
    grouped = defaultdict(lambda: ([], []))
    with (WHAT_IF / "partial_dependence.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            feature = row["feature"]
            grouped[feature][0].append(float(row["value"]))
            grouped[feature][1].append(float(row["mean_prediction"]))
    features = ["Weight", "FCVC", "FAF", "TUE"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    for ax, feature in zip(axes.ravel(), features):
        x, y = grouped[feature]
        ax.plot(x, y, color="#2563eb", linewidth=2.2)
        ax.set_title(feature)
        ax.set_xlabel("Feature value")
        ax.set_ylabel("Mean prediction")
    fig.suptitle("Partial-dependence diagnostics", fontsize=14, fontweight="bold")
    _save(fig, "partial_dependence.png")


def example_validator() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.axis("off")
    ax.text(0.02, 0.90, "ExampleValidator data-health summary", fontsize=18, fontweight="bold", color="#0f172a")
    cards = [
        ("TRAIN", "0 anomalies", "SchemaDiff.pb · artifact 61"),
        ("EVAL", "0 anomalies", "SchemaDiff.pb · artifact 61"),
        ("SCHEMA", "18 features", "Required presence and shape checks"),
    ]
    for index, (title, value, note) in enumerate(cards):
        left = 0.02 + index * 0.325
        rect = plt.Rectangle((left, 0.38), 0.29, 0.36, facecolor="#ecfdf5", edgecolor="#10b981", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(left + 0.025, 0.66, title, fontsize=11, fontweight="bold", color="#047857")
        ax.text(left + 0.025, 0.53, value, fontsize=17, fontweight="bold", color="#064e3b")
        ax.text(left + 0.025, 0.43, note, fontsize=8.5, color="#475569", wrap=True)
    ax.text(
        0.02,
        0.18,
        "Result: both input splits conform to the inferred schema; no missing-feature, type, domain, or skew anomalies were recorded.",
        fontsize=11,
        color="#334155",
    )
    ax.text(0.02, 0.08, "Source: outputs/obesity_pipeline/ExampleValidator/anomalies/61", fontsize=9, color="#64748b")
    _save(fig, "example_validator_summary.png")


def main() -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    _style()
    tfma_slices()
    tfma_runs()
    counterfactuals()
    fairness_thresholds()
    partial_dependence()
    example_validator()


if __name__ == "__main__":
    main()
