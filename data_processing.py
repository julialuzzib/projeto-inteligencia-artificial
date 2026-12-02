"""Leitura, validação e preparação das variáveis do conjunto cardiovascular."""

from pathlib import Path

import numpy as np
import pandas as pd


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
    """Monta as duas saídas de risco usadas na DEA BCC orientada a outputs."""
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
