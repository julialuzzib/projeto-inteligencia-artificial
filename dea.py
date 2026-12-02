"""Cálculo da fronteira DEA e calibração do limiar de classificação."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from sklearn.metrics import roc_curve
from sklearn.model_selection import KFold


SEED = 42


def fit_dea_frontier(reference_outputs: np.ndarray) -> np.ndarray:
    """Obtém as inequações da fronteira convexa da DEA BCC em duas dimensões."""
    if reference_outputs.ndim != 2 or reference_outputs.shape[1] != 2:
        raise ValueError("A DEA deste projeto requer exatamente duas saídas.")
    if len(reference_outputs) < 3:
        raise ValueError("São necessários pelo menos três pacientes para ajustar a DEA.")
    try:
        return ConvexHull(reference_outputs).equations
    except QhullError as error:
        raise ValueError(
            "Não foi possível calcular a fronteira DEA; verifique se as saídas "
            "possuem variação suficiente."
        ) from error


def score_against_frontier(
    frontier: np.ndarray, patient_outputs: np.ndarray
) -> np.ndarray:
    """Calcula a eficiência DEA radial de cada paciente contra uma fronteira fixa."""
    normals = frontier[:, :2]
    offsets = frontier[:, 2]
    denominators = patient_outputs @ normals.T
    limits = np.full_like(denominators, np.inf, dtype=float)
    positive = denominators > 1e-12
    impossible = (np.abs(denominators) <= 1e-12) & (offsets > 1e-12)
    if impossible.any(axis=1).any():
        raise ValueError(
            "Há pacientes fora do cone das saídas de referência DEA; "
            "não foi possível projetá-los radialmente na fronteira."
        )
    np.divide(-offsets, denominators, out=limits, where=positive)
    expansion_factor = np.min(limits, axis=1)
    if not np.isfinite(expansion_factor).all() or (expansion_factor <= 0).any():
        raise ValueError(
            "Há pacientes fora do cone das saídas de referência DEA; "
            "não foi possível projetá-los radialmente na fronteira."
        )
    return 1 / expansion_factor


def cross_validated_dea_scores(
    outputs: np.ndarray, seed: int = SEED
) -> np.ndarray:
    """Gera scores out-of-fold para calibrar o limiar DEA sem auto-referência."""
    scores = np.empty(len(outputs), dtype=float)
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    for reference_indices, held_out_indices in folds.split(outputs):
        frontier = fit_dea_frontier(outputs[reference_indices])
        scores[held_out_indices] = score_against_frontier(
            frontier, outputs[held_out_indices]
        )
    return scores


def choose_youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Escolhe o limiar com maior sensibilidade + especificidade - 1."""
    false_positive_rate, true_positive_rate, thresholds = roc_curve(y_true, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        raise ValueError("Não foi possível calibrar um limiar DEA no conjunto de treino.")
    best = np.argmax((true_positive_rate - false_positive_rate)[finite])
    return float(thresholds[finite][best])
