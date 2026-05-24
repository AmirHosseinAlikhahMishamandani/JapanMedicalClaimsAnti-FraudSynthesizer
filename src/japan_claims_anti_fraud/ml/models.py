"""Honest model registry for tabular fraud experiments."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd


CORE_MODELS = [
    "DummyClassifier",
    "LogisticRegression",
    "NaiveBayes",
    "DecisionTree",
    "RandomForest",
    "ExtraTrees",
    "HistGradientBoosting",
    "IsolationForest",
]

OPTIONAL_MODELS = ["XGBoost", "LightGBM", "CatBoost"]


class IsolationForestProbabilityAdapter:
    """Expose IsolationForest anomaly scores through a classifier-like API."""

    def __init__(self, random_state: int = 42) -> None:
        from sklearn.ensemble import IsolationForest

        self.model = IsolationForest(n_estimators=100, contamination="auto", random_state=random_state, n_jobs=-1)

    def fit(self, X: pd.DataFrame, y=None):
        self.model.fit(X)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = -self.model.score_samples(X)
        if np.ptp(raw) == 0:
            p = np.full(len(raw), 0.5)
        else:
            p = (raw - raw.min()) / np.ptp(raw)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_model(name: str, random_seed: int = 42):
    """Return the requested real estimator.

    Core models require scikit-learn. Optional gradient-boosting packages raise
    a clear ImportError when not installed instead of silently aliasing to a
    different algorithm.
    """

    normalized = _normalize(name)
    if normalized == "dummyclassifier":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="prior")
    if normalized == "logisticregression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=300, class_weight="balanced", solver="liblinear", random_state=random_seed)
    if normalized in {"naivebayes", "gaussiannb"}:
        from sklearn.naive_bayes import GaussianNB

        return GaussianNB()
    if normalized == "decisiontree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=random_seed)
    if normalized == "randomforest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=random_seed,
            n_jobs=-1,
        )
    if normalized == "extratrees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=-1,
        )
    if normalized == "histgradientboosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, random_state=random_seed)
    if normalized == "isolationforest":
        return IsolationForestProbabilityAdapter(random_state=random_seed)
    if normalized == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("XGBoost is not installed. Install with `pip install xgboost`.") from exc
        return XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=-1,
        )
    if normalized == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("LightGBM is not installed. Install with `pip install lightgbm`.") from exc
        return LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=-1,
            verbose=-1,
        )
    if normalized == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("CatBoost is not installed. Install with `pip install catboost`.") from exc
        return CatBoostClassifier(
            iterations=120,
            depth=6,
            learning_rate=0.06,
            loss_function="Logloss",
            random_seed=random_seed,
            verbose=False,
            allow_writing_files=False,
        )
    if normalized in {"balancedrandomforest", "easyensemble"}:
        raise ImportError("Imbalance-aware ensemble models require imbalanced-learn. Install with `pip install imbalanced-learn`.")
    if normalized in {"node2veclightgbm", "node2vec+lightgbm"}:
        raise ImportError("node2vec + LightGBM requires graph embedding dependencies and LightGBM.")
    raise ValueError(f"Unknown model name: {name}")


def make_tabular_pipeline(model, X: pd.DataFrame):
    """Wrap a real estimator in preprocessing suitable for mixed-type marts."""

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    categorical_columns = [
        column
        for column in X.columns
        if X[column].dtype == object or str(X[column].dtype).startswith("string") or str(X[column].dtype).startswith("category")
    ]
    numeric_columns = [column for column in X.columns if column not in categorical_columns]

    encoder_kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        encoder_kwargs["sparse_output"] = False
    else:
        encoder_kwargs["sparse"] = False

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_columns),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(**encoder_kwargs))]), categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def available_models(include_optional: bool = True) -> list[str]:
    return CORE_MODELS + (OPTIONAL_MODELS if include_optional else [])


def _normalize(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")
