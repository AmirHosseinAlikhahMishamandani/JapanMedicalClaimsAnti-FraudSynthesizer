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

# A dense float64 design matrix above this limit is already about 400 MB before
# the estimator allocates working memory.  The guard is evaluated from the
# development frame before fitting, so a production run fails with a precise
# explanation instead of being killed while materialising one-hot columns.
MAX_DENSE_PREPROCESSING_CELLS = 50_000_000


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


def preprocessing_plan(
    model,
    X: pd.DataFrame,
    *,
    max_dense_cells: int = MAX_DENSE_PREPROCESSING_CELLS,
) -> dict[str, object]:
    """Return and enforce the bounded preprocessing plan for an estimator."""

    categorical_columns = [
        column
        for column in X.columns
        if X[column].dtype == object
        or str(X[column].dtype).startswith("string")
        or str(X[column].dtype).startswith("category")
    ]
    numeric_columns = [column for column in X.columns if column not in categorical_columns]
    model_class = model.__class__.__name__
    ordinal_dense = model_class in {"GaussianNB", "HistGradientBoostingClassifier"}
    if ordinal_dense:
        strategy = "bounded_ordinal_dense"
        output_format = "dense_float64"
        estimated_output_features = len(numeric_columns) + len(categorical_columns)
        estimated_dense_cells = int(len(X) * estimated_output_features)
    else:
        strategy = "sparse_one_hot"
        output_format = "sparse_csr" if categorical_columns else "dense_numeric_only"
        estimated_output_features = len(numeric_columns) + sum(
            max(int(X[column].nunique(dropna=True)), 1) for column in categorical_columns
        )
        estimated_dense_cells = (
            0 if categorical_columns else int(len(X) * len(numeric_columns))
        )
    guard_status = (
        "PASS"
        if estimated_dense_cells <= int(max_dense_cells)
        else "FAIL_PREDICTED_DENSE_ALLOCATION"
    )
    plan = {
        "model_class": model_class,
        "strategy": strategy,
        "output_format": output_format,
        "input_row_count": int(len(X)),
        "input_feature_count": int(len(X.columns)),
        "numeric_feature_count": int(len(numeric_columns)),
        "categorical_feature_count": int(len(categorical_columns)),
        "estimated_output_feature_count": int(estimated_output_features),
        "estimated_dense_cells": int(estimated_dense_cells),
        "maximum_dense_cells": int(max_dense_cells),
        "guard_status": guard_status,
    }
    if guard_status != "PASS":
        raise MemoryError(
            "Preprocessing would materialise "
            f"{estimated_dense_cells:,} dense cells for {model_class}, exceeding the "
            f"predeclared limit of {int(max_dense_cells):,}."
        )
    return plan


def make_tabular_pipeline(
    model,
    X: pd.DataFrame,
    *,
    max_dense_cells: int = MAX_DENSE_PREPROCESSING_CELLS,
):
    """Wrap a real estimator in bounded preprocessing for mixed-type marts."""

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    categorical_columns = [
        column
        for column in X.columns
        if X[column].dtype == object or str(X[column].dtype).startswith("string") or str(X[column].dtype).startswith("category")
    ]
    numeric_columns = [column for column in X.columns if column not in categorical_columns]

    plan = preprocessing_plan(model, X, max_dense_cells=max_dense_cells)
    ordinal_dense = plan["strategy"] == "bounded_ordinal_dense"
    if ordinal_dense:
        categorical_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float64,
        )
    else:
        encoder_kwargs = {"handle_unknown": "ignore"}
        if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
            encoder_kwargs["sparse_output"] = True
        else:
            encoder_kwargs["sparse"] = True
        categorical_encoder = OneHotEncoder(**encoder_kwargs)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_columns),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", categorical_encoder),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0 if ordinal_dense else 1.0,
    )
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    pipeline.preprocessing_plan_ = plan
    return pipeline


def available_models(include_optional: bool = True) -> list[str]:
    return CORE_MODELS + (OPTIONAL_MODELS if include_optional else [])


def _normalize(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")
