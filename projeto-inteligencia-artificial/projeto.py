"""Compara uma análise DEA com classificadores de aprendizado de máquina."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 42
TARGET = "cardio"
REQUIRED_COLUMNS = {
    "age",
    "height",
    "weight",
    "gender",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    TARGET,
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, int]:
    """Lê a base e remove registros inválidos por regras de domínio."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Base não encontrada: {path}\n"
            "Baixe cardio_train.csv do Kaggle e informe o caminho com --data."
        )

    data = pd.read_csv(path, sep=";")
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing_columns)}")

    numeric_columns = sorted(REQUIRED_COLUMNS)
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    valid = data[numeric_columns].notna().all(axis=1)
    valid &= data["age"].between(18 * 365.25, 100 * 365.25)
    valid &= data["height"].between(120, 220)
    valid &= data["weight"].between(30, 200)
    valid &= data["gender"].isin([1, 2])
    valid &= data["ap_hi"].between(60, 250)
    valid &= data["ap_lo"].between(40, 200)
    valid &= data["ap_hi"] >= data["ap_lo"]
    valid &= data["cholesterol"].isin([1, 2, 3])
    valid &= data["gluc"].isin([1, 2, 3])
    for column in ("smoke", "alco", "active", TARGET):
        valid &= data[column].isin([0, 1])

    cleaned = data.loc[valid].copy().reset_index(drop=True)
    removed = len(data) - len(cleaned)
    if cleaned.empty:
        raise ValueError("Nenhum registro restou após a validação dos dados.")
    if cleaned[TARGET].nunique() != 2:
        raise ValueError("A coluna cardio precisa conter as duas classes 0 e 1.")
    return cleaned, removed


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Cria variáveis derivadas sem usar o alvo nem o identificador do paciente."""
    features = data[
        [
            "age",
            "height",
            "weight",
            "gender",
            "ap_hi",
            "ap_lo",
            "cholesterol",
            "gluc",
            "smoke",
            "alco",
            "active",
        ]
    ].copy()
    features["age_years"] = features["age"] / 365.25
    features["bmi"] = features["weight"] / (features["height"] / 100) ** 2
    return features.drop(columns="age")


def dea_outputs(data: pd.DataFrame) -> np.ndarray:
    """Monta as duas saídas de risco usadas na DEA BCC orientada a outputs.

    Cada paciente recebe uma entrada constante igual a 1. As saídas são idade
    (risco não modificável) e um índice explícito de fatores clínicos/comportamentais.
    """
    age_risk = data["age"] / 365.25
    bmi = data["weight"] / (data["height"] / 100) ** 2
    bmi_risk = np.maximum(bmi - 22, 0) / 5
    blood_pressure_risk = (
        np.maximum(data["ap_hi"] - 120, 0) / 40
        + np.maximum(data["ap_lo"] - 80, 0) / 20
    )
    metabolic_risk = (data["cholesterol"] - 1) + (data["gluc"] - 1)
    behavior_risk = data["smoke"] + data["alco"] + (1 - data["active"])
    clinical_risk = (
        1 + bmi_risk + blood_pressure_risk + metabolic_risk + behavior_risk
    )
    return np.column_stack((age_risk, clinical_risk)).astype(float)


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


def make_models(seed: int) -> dict[str, object]:
    """Cria os quatro classificadores inspirados no artigo da SBC."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "SVM RBF": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                cache_size=1000,
            ),
        ),
        "RBF (aproximado)": make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=200, random_state=seed),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=150,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=seed,
            ),
        ),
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


def run_analysis(data_path: Path, output_dir: Path, test_size: float, seed: int) -> None:
    data, removed_count = load_dataset(data_path)
    features = build_features(data)
    target = data[TARGET].astype(int).to_numpy()
    all_indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=seed,
        stratify=target,
    )
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = target[train_indices], target[test_indices]
    raw_train, raw_test = data.iloc[train_indices], data.iloc[test_indices]
    class_counts = data[TARGET].value_counts().sort_index()
    train_class_counts = pd.Series(y_train).value_counts().sort_index()
    test_class_counts = pd.Series(y_test).value_counts().sort_index()

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Registros válidos: {len(data):,} (removidos: {removed_count:,})")
    print(f"Treino: {len(train_indices):,} | Teste: {len(test_indices):,}")
    print(
        "Classes cardio (base): "
        + " | ".join(f"{label}={count:,}" for label, count in class_counts.items())
    )
    print(
        "Classes cardio (treino/teste): "
        + " | ".join(
            f"{label}={train_class_counts.get(label, 0):,}/"
            f"{test_class_counts.get(label, 0):,}"
            for label in (0, 1)
        )
    )
    print("Ajustando DEA e classificadores; o teste ficará reservado para a avaliação.")

    train_outputs = dea_outputs(raw_train)
    test_outputs = dea_outputs(raw_test)
    train_oof_scores = cross_validated_dea_scores(train_outputs, seed)
    dea_threshold = choose_youden_threshold(y_train, train_oof_scores)
    dea_frontier = fit_dea_frontier(train_outputs)
    dea_test_scores = score_against_frontier(dea_frontier, test_outputs)

    result_scores: dict[str, np.ndarray] = {"DEA BCC": dea_test_scores}
    result_predictions: dict[str, np.ndarray] = {
        "DEA BCC": (dea_test_scores >= dea_threshold).astype(int)
    }
    metric_rows = [
        {
            "metodo": "DEA BCC",
            **calculate_metrics(y_test, result_predictions["DEA BCC"], dea_test_scores),
            "limiar_treino": dea_threshold,
        }
    ]

    for name, model in make_models(seed).items():
        print(f"Treinando {name}...")
        if name == "MLP":
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test).astype(int)
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(x_test)[:, 1]
        else:
            scores = model.decision_function(x_test)
        result_scores[name] = np.asarray(scores)
        result_predictions[name] = predictions
        metric_rows.append(
            {
                "metodo": name,
                **calculate_metrics(y_test, predictions, result_scores[name]),
                "limiar_treino": np.nan,
            }
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "metricas.csv", index=False, encoding="utf-8-sig")

    prediction_data = pd.DataFrame(
        {
            "indice_base_validada": raw_test.index.to_numpy(),
            "id": raw_test["id"].to_numpy()
            if "id" in raw_test.columns
            else raw_test.index.to_numpy(),
            "cardio_real": y_test,
        }
    )
    for name in result_scores:
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        prediction_data[f"{safe_name}_score"] = result_scores[name]
        prediction_data[f"{safe_name}_predito"] = result_predictions[name]
    prediction_data.to_csv(
        output_dir / "predicoes_teste.csv", index=False, encoding="utf-8-sig"
    )

    make_roc_plot(
        y_test,
        result_scores,
        metrics,
        output_dir / "comparacao.png",
    )
    report_lines = [
        "COMPARAÇÃO DEA E APRENDIZADO DE MÁQUINA",
        f"Base: {data_path}",
        f"Registros válidos: {len(data)}",
        f"Registros removidos por validação: {removed_count}",
        f"Treino: {len(train_indices)} ({1 - test_size:.0%})",
        f"Teste: {len(test_indices)} ({test_size:.0%})",
        "Classes na base: "
        + ", ".join(f"cardio={label}: {count}" for label, count in class_counts.items()),
        "Classes no treino/teste: "
        + ", ".join(
            f"cardio={label}: {train_class_counts.get(label, 0)}/"
            f"{test_class_counts.get(label, 0)}"
            for label in (0, 1)
        ),
        f"Random state: {seed}",
        f"Limiar DEA calibrado só no treino (5-fold OOF): {dea_threshold:.6f}",
        "",
        metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        "Observação: DEA é um ranking relativo à fronteira da amostra de treino; "
        "o rótulo cardio é usado apenas para calibrar o limiar e avaliar.",
        "O Framingham original não é calculado: a base não possui colesterol total/HDL "
        "laboratorial, tratamento de hipertensão ou diagnóstico de diabetes.",
        "SVM RBF usa margem de decisão como score; RBF aproximado usa Nystroem "
        "com regressão logística.",
        "Resultados acadêmicos, não destinados a diagnóstico ou decisão clínica.",
    ]
    (output_dir / "relatorio.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\nMétricas no conjunto de teste:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nArquivos gerados em: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara DEA BCC com modelos de classificação cardíaca."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "cardio_train.csv",
        help="Caminho para cardio_train.csv (separado por ponto e vírgula).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("resultados"),
        help="Pasta para métricas, previsões, gráfico e relatório.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporção reservada para teste (padrão: 0.2).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Semente aleatória.")
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.4:
        parser.error("--test-size deve estar entre 0.1 e 0.4.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    run_analysis(arguments.data, arguments.output_dir, arguments.test_size, arguments.seed)
