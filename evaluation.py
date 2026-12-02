"""Métricas de classificação e visualizações dos resultados."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def calculate_metrics(
    y_true: np.ndarray, predictions: np.ndarray, risk_scores: np.ndarray
) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "acuracia": accuracy_score(y_true, predictions),
        "acuracia_balanceada": balanced_accuracy_score(y_true, predictions),
        "precisao": precision_score(y_true, predictions, zero_division=0),
        "sensibilidade": recall_score(y_true, predictions, zero_division=0),
        "especificidade": specificity,
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, risk_scores),
        "average_precision": average_precision_score(y_true, risk_scores),
    }


def make_roc_plot(
    y_test: np.ndarray,
    result_scores: dict[str, np.ndarray],
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, (roc_axis, metric_axis) = plt.subplots(1, 2, figsize=(13, 5))
    for name, scores in result_scores.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        roc_axis.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    roc_axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    roc_axis.set(
        title="Curvas ROC no conjunto de teste",
        xlabel="Taxa de falsos positivos",
        ylabel="Sensibilidade",
    )
    roc_axis.legend(fontsize=8, loc="lower right")
    metrics.set_index("metodo")[["f1", "roc_auc", "acuracia"]].plot(
        kind="bar", ax=metric_axis, ylim=(0, 1), rot=35
    )
    metric_axis.set_title("Métricas no conjunto de teste")
    metric_axis.set_ylabel("Valor")
    metric_axis.set_xlabel("")
    metric_axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
