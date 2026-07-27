"""Leakage scanner for fraud-detection feature inputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


LEAKAGE_TOKENS = (
    "fraud",
    "label",
    "mutation",
    "upcoded",
    "injected",
    "rule",
    "target",
    "delta",
    "before",
    "after",
    "after_value",
    "before_value",
    "fraud_amount",
    "provider_fraud_claims",
    "patient_fraud_claims",
    "future_aggregate",
    "post_injection",
    "duplicate",
    "near_duplicate",
    "phantom",
    "collusion",
    "upcoding",
    "unbundling",
    "overprescribing",
    "excessive_testing",
    "simulator",
)
_NORMALIZED_LEAKAGE_PATTERN = re.compile(
    r"(?:^|_)(?:"
    + "|".join(re.escape(token) for token in LEAKAGE_TOKENS)
    + r")(?:_|$)"
)
RAW_ID_COLUMNS = {"claim_id", "patient_id", "provider_id", "episode_id", "mutation_id"}
RAW_DATE_COLUMNS = {
    "claim_date",
    "episode_start_date",
    "episode_end_date",
    "service_date",
    "submission_month",
}

# Backward-compatible columns whose historical names imply unavailable label
# history or whose implementation was a constant placeholder.  They may remain
# in a feature mart so older readers do not break, but they must never enter X.
LEGACY_PLACEHOLDER_FEATURES = {
    "provider_peer_zscore_drug_days_supply",
    "provider_dpc_upcoding_rate_prior",
    "provider_duplicate_near_match_rate_prior",
}

BACKWARD_COMPATIBILITY_ALIASES = {
    "shared_patient_count_with_peer_providers_prior",
    "provider_peer_zscore_total_points",
    "patient_claim_count_30d",
    "patient_claim_count_90d",
    "rolling_provider_avg_points",
    "episode_day_index",
    "seasonality_month",
    "patient_provider_visit_count_prior",
    "provider_patient_degree",
    "provider_graph_betweenness",
    "provider_graph_clustering_coefficient",
    "provider_collusion_score",
    "provider_community_id",
}

# ``duration_days`` is computed from the episode end date.  For a claim dated
# before that end date it crosses the declared claim-date as-of boundary, even
# though the completed episode table already contains the value.
FUTURE_DERIVED_FEATURES = {"duration_days"}

# These columns expose simulator decisions or latent state used while assigning
# care or synthetic fraud.  They are retained in generated tables for fidelity
# auditing, but are not observable claims features and therefore must never
# enter a fraud model.  In particular, phantom billing is assigned to the
# maximum provider_risk_score provider, making that score circular target state.
SIMULATOR_STATE_FEATURES = {
    "episode_position",
    "prior_patient_claim_count",
    "prior_same_diagnosis_count",
    "prior_same_procedure_family_count",
    "longitudinal_decision",
    "clinical_context_score",
    "legitimate_hard_negative_flag",
    "simulation_assumption_id",
    "prior_same_therapeutic_class_count",
    "medication_continuity_state",
    "provider_risk_score",
    "provider_risk_band",
    "chronic_risk_score",
    "comorbidity_score",
    "provider_capacity_score",
    "episode_risk_band",
    "fraud_scenario",
    "fraud_difficulty",
    "scenario_id",
    "source_claim_id",
    "inserted_claim_flag",
    "candidate_status",
    "candidate_reason",
    "mutation_reason",
    "rule_id",
}

FRAUD_MUTABLE_COMPOSITE_FEATURES = {
    "procedure_signature",
    "drug_signature",
}

EXPLICIT_EXCLUDED_FEATURES = (
    LEGACY_PLACEHOLDER_FEATURES
    | BACKWARD_COMPATIBILITY_ALIASES
    | FUTURE_DERIVED_FEATURES
    | SIMULATOR_STATE_FEATURES
    | FRAUD_MUTABLE_COMPOSITE_FEATURES
)

NEAR_CONSTANT_DOMINANT_FRACTION = 0.999


@dataclass(frozen=True)
class LeakageScanResult:
    blocked_columns: list[str]
    textual_leakage_columns: list[str]

    @property
    def passed(self) -> bool:
        return not self.blocked_columns and not self.textual_leakage_columns


def scan_feature_columns(df: pd.DataFrame, *, allowed_targets: set[str] | None = None, allow_group_ids: bool = False) -> LeakageScanResult:
    allowed_targets = allowed_targets or set()
    blocked: list[str] = []
    for column in df.columns:
        if column in allowed_targets:
            continue
        if _matches_leakage_vocabulary(column):
            blocked.append(str(column))
        elif not allow_group_ids and column in RAW_ID_COLUMNS:
            blocked.append(str(column))
        elif column in RAW_DATE_COLUMNS:
            blocked.append(str(column))

    textual: list[str] = []
    already_blocked = set(blocked)
    object_cols = [c for c in df.columns if c not in allowed_targets and c not in already_blocked and (df[c].dtype == object or str(df[c].dtype).startswith("string"))]
    for column in object_cols:
        values = df[column].dropna().astype(str).unique()
        if any(_matches_leakage_vocabulary(value) for value in values):
            textual.append(str(column))
    return LeakageScanResult(sorted(set(blocked)), sorted(set(textual)))


def _matches_leakage_vocabulary(value: object) -> bool:
    """Match normalized terms at token boundaries, never raw substrings."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).casefold(),
    ).strip("_")
    if not normalized:
        return False
    return _NORMALIZED_LEAKAGE_PATTERN.search(normalized) is not None


def assert_no_leakage(df: pd.DataFrame, *, allowed_targets: set[str] | None = None, allow_group_ids: bool = False) -> None:
    result = scan_feature_columns(df, allowed_targets=allowed_targets, allow_group_ids=allow_group_ids)
    if not result.passed:
        raise ValueError(f"Leakage detected. Columns={result.blocked_columns}; text={result.textual_leakage_columns}")


def feature_columns(df: pd.DataFrame, target_col: str = "is_fraud") -> list[str]:
    blocked = (
        set(RAW_ID_COLUMNS)
        | set(RAW_DATE_COLUMNS)
        | set(EXPLICIT_EXCLUDED_FEATURES)
        | {target_col, "fraud_amount_yen", "fraud_amount_points", "fraud_type"}
    )
    scan = scan_feature_columns(df.drop(columns=[c for c in [target_col] if c in df.columns]), allow_group_ids=False)
    blocked.update(scan.blocked_columns)
    candidates = [c for c in df.columns if c not in blocked]
    # A constant column cannot contribute predictive information and was the
    # route by which several legacy placeholders entered the model matrix.
    return [c for c in candidates if not feature_variation_diagnostic(df[c])["constant_flag"]]


def feature_variation_diagnostic(series: pd.Series) -> dict[str, object]:
    """Return deterministic constant/near-constant diagnostics for lineage."""

    if len(series) == 0:
        return {
            "unique_value_count": 0,
            "dominant_value_fraction": 0.0,
            "constant_flag": True,
            "near_constant_flag": False,
        }
    normalized = series.astype("object").where(series.notna(), "<MISSING>")
    counts = normalized.value_counts(dropna=False)
    unique_count = int(len(counts))
    dominant_fraction = float(counts.iloc[0] / len(series)) if len(counts) else 0.0
    constant = unique_count <= 1
    return {
        "unique_value_count": unique_count,
        "dominant_value_fraction": dominant_fraction,
        "constant_flag": constant,
        "near_constant_flag": bool(not constant and dominant_fraction >= NEAR_CONSTANT_DOMINANT_FRACTION),
    }
