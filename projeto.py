"""Ponto de entrada para a comparação entre DEA e classificadores."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

from data_processing import (
    REQUIRED_COLUMNS,
    TARGET,
    build_features,
    dea_outputs,
    load_dataset,
)
from dea import (
    SEED,
    choose_youden_threshold,
    cross_validated_dea_scores,
    fit_dea_frontier,
    score_against_frontier,
)
from evaluation import calculate_metrics, make_roc_plot
from models import make_models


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
        if name.startswith("MLP"):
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
