"""Definições dos classificadores usados na comparação."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_models(seed: int) -> dict[str, object]:
    """Cria os classificadores inspirados no artigo da SBC."""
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
        "MLP compacta": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                max_iter=150,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=seed,
            ),
        ),
    }
