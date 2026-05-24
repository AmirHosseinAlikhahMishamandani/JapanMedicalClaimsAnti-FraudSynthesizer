from __future__ import annotations

from dataclasses import dataclass, field

from japan_claims_anti_fraud.config.serialization import SerializableConfig


VALID_SPLIT_STRATEGIES = {
    "random_stratified",
    "stratified_random",
    "patient_group",
    "provider_group",
    "temporal",
    "temporal_blocked",
    "prefecture_holdout",
    "fraud_type_holdout",
}


@dataclass(frozen=True)
class MLConfig(SerializableConfig):
    """Machine-learning experiment settings."""

    target_col: str = "is_fraud"
    split_strategy: str = "random_stratified"
    models: list[str] = field(default_factory=lambda: ["DummyClassifier", "LogisticRegression", "RandomForest"])
    metrics: list[str] = field(default_factory=lambda: ["roc_auc", "pr_auc", "precision_at_k", "amount_recovered_at_k"])
    top_k_values: list[float] = field(default_factory=lambda: [0.001, 0.005, 0.01, 0.03, 0.05, 0.10])
    random_seed: int = 42
    calibration_enabled: bool = True
    calibration_timeout_seconds: int = 30
    selection_objective: str = "fraud_amount_recovered_at_1pct"
    cv_enabled: bool = False
    outer_strategy: str = "temporal_blocked"
    inner_strategy: str = "temporal_blocked"
    group_col: str = ""
    embargo_days: int = 0
    outer_folds: int = 5
    inner_folds: int = 3
    inner_trials: int = 10
    cv_objective: str = "amount_recovered_at_1pct"
    optional_model_policy: str = "skip_with_warning"
    experiment_mode: str = "smoke"
    minimum_dataset_claims: int = 0
    minimum_fraud_labels: int = 0
    minimum_fraud_labels_per_type: int = 0
    dummy_pr_auc_margin: float = 0.01

    @classmethod
    def from_dict(cls, data: dict):
        data = dict(data)
        cv = data.pop("cv", None)
        if isinstance(cv, dict):
            mapping = {
                "enabled": "cv_enabled",
                "outer_folds": "outer_folds",
                "inner_folds": "inner_folds",
                "inner_trials": "inner_trials",
                "objective": "cv_objective",
                "outer_strategy": "outer_strategy",
                "inner_strategy": "inner_strategy",
                "group_col": "group_col",
                "embargo_days": "embargo_days",
            }
            for source, target in mapping.items():
                if source in cv and target not in data:
                    data[target] = cv[source]
        return super().from_dict(data)

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", list(self.models))
        object.__setattr__(self, "metrics", list(self.metrics))
        object.__setattr__(self, "top_k_values", list(self.top_k_values))
        if not self.target_col:
            raise ValueError("target_col must not be empty.")
        if self.split_strategy not in VALID_SPLIT_STRATEGIES:
            raise ValueError(f"Unknown split_strategy: {self.split_strategy!r}")
        if self.outer_strategy not in VALID_SPLIT_STRATEGIES:
            raise ValueError(f"Unknown outer_strategy: {self.outer_strategy!r}")
        if self.inner_strategy not in VALID_SPLIT_STRATEGIES:
            raise ValueError(f"Unknown inner_strategy: {self.inner_strategy!r}")
        if not self.models:
            raise ValueError("models must not be empty.")
        if not self.metrics:
            raise ValueError("metrics must not be empty.")
        if self.calibration_timeout_seconds <= 0:
            raise ValueError("calibration_timeout_seconds must be positive.")
        if self.outer_folds <= 1:
            raise ValueError("outer_folds must be greater than 1.")
        if self.inner_folds <= 1:
            raise ValueError("inner_folds must be greater than 1.")
        if self.inner_trials <= 0:
            raise ValueError("inner_trials must be positive.")
        if self.minimum_dataset_claims < 0 or self.minimum_fraud_labels < 0 or self.minimum_fraud_labels_per_type < 0:
            raise ValueError("minimum dataset and fraud counts must be non-negative.")
        if self.embargo_days < 0:
            raise ValueError("embargo_days must be non-negative.")
        if self.optional_model_policy not in {"fail", "skip_with_warning"}:
            raise ValueError("optional_model_policy must be 'fail' or 'skip_with_warning'.")
        invalid_k = [k for k in self.top_k_values if not 0 < float(k) <= 1]
        if invalid_k:
            raise ValueError(f"top_k_values must be in (0, 1]: {invalid_k}")
