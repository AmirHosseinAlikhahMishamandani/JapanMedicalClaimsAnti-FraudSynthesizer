"""Build leakage-aware feature marts for V2 ML experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.features.graph_features import add_prior_graph_features
from japan_claims_anti_fraud.features.leakage_scanner import feature_columns


@dataclass(frozen=True)
class FeatureMartConfig:
    claim_level_filename: str = "feature_mart_claim_level.csv"
    provider_level_filename: str = "feature_mart_provider_level.csv"
    patient_level_filename: str = "feature_mart_patient_level.csv"
    provider_label_filename: str = "provider_label_mart.csv"
    patient_label_filename: str = "patient_label_mart.csv"
    feature_lineage_filename: str = "feature_lineage.csv"


class FeatureMartBuilder:
    def __init__(self, run_dir: str | Path, output_dir: str | Path | None = None, config: FeatureMartConfig | None = None) -> None:
        self.run_dir = Path(run_dir)
        if (self.run_dir / "fraud_injected").exists():
            self.run_dir = self.run_dir / "fraud_injected"
        self.output_dir = Path(output_dir) if output_dir else self.run_dir
        self.config = config or FeatureMartConfig()

    def build(self) -> dict[str, pd.DataFrame]:
        tables = self._load_tables()
        claim = build_claim_feature_mart(tables)
        provider = build_provider_feature_mart(claim)
        patient = build_patient_feature_mart(claim)
        provider_labels = build_provider_label_mart(claim)
        patient_labels = build_patient_label_mart(claim)
        lineage = build_feature_lineage(claim)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        claim.to_csv(self.output_dir / self.config.claim_level_filename, index=False, encoding="utf-8-sig")
        provider.to_csv(self.output_dir / self.config.provider_level_filename, index=False, encoding="utf-8-sig")
        patient.to_csv(self.output_dir / self.config.patient_level_filename, index=False, encoding="utf-8-sig")
        provider_labels.to_csv(self.output_dir / self.config.provider_label_filename, index=False, encoding="utf-8-sig")
        patient_labels.to_csv(self.output_dir / self.config.patient_label_filename, index=False, encoding="utf-8-sig")
        lineage.to_csv(self.output_dir / self.config.feature_lineage_filename, index=False, encoding="utf-8-sig")
        return {
            "claim": claim,
            "provider": provider,
            "patient": patient,
            "provider_labels": provider_labels,
            "patient_labels": patient_labels,
            "lineage": lineage,
        }

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        tables = {}
        for name in [
            "patients", "providers", "episodes", "claims", "claim_diagnoses",
            "claim_procedures", "claim_drugs", "claim_dpc", "fraud_labels",
            "provider_patient_edges",
        ]:
            path = self.run_dir / f"{name}.csv"
            tables[name] = pd.read_csv(path) if path.exists() else pd.DataFrame()
        return tables


def build_claim_feature_mart(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    claims = t["claims"].copy()
    claims["claim_date"] = pd.to_datetime(claims["claim_date"], errors="coerce")
    out = claims[["claim_id", "patient_id", "provider_id", "episode_id", "claim_date", "care_setting", "claim_type"]].copy()
    out["claim_total_points"] = pd.to_numeric(claims["total_points"], errors="coerce").fillna(0.0)
    out["claim_total_yen"] = pd.to_numeric(claims.get("total_yen", claims.get("total_cost_yen", 0)), errors="coerce").fillna(0.0)
    out["claim_month"] = claims.get("claim_month", claims["claim_date"].dt.month).astype(int)
    out["claim_day_of_week"] = claims["claim_date"].dt.dayofweek.fillna(0).astype(int)
    out["month_end_flag"] = (claims["claim_date"].dt.day >= 25).astype(int)
    out["seasonality_month"] = out["claim_month"]

    procedures = t.get("claim_procedures", pd.DataFrame())
    drugs = t.get("claim_drugs", pd.DataFrame())
    diagnoses = t.get("claim_diagnoses", pd.DataFrame())
    dpc = t.get("claim_dpc", pd.DataFrame())
    out["procedure_count"] = _map_count_by_claim(out, procedures)
    out["drug_count"] = _map_count_by_claim(out, drugs)
    out["diagnosis_count"] = _map_count_by_claim(out, diagnoses)
    out["has_dpc"] = out["claim_id"].astype(str).isin(set(dpc.get("claim_id", pd.Series(dtype=str)).astype(str))).astype(int)
    out["procedure_signature"] = _map_signature_by_claim(out, procedures, "procedure_code")
    out["drug_signature"] = _map_signature_by_claim(out, drugs, "drug_code")

    out["procedure_points_ratio"] = _ratio(claims.get("procedure_points", 0), out["claim_total_points"])
    out["drug_points_ratio"] = _ratio(claims.get("drug_points", 0), out["claim_total_points"])
    out["dpc_points_ratio"] = _ratio(claims.get("dpc_points", 0), out["claim_total_points"])

    patients = t.get("patients", pd.DataFrame())
    providers = t.get("providers", pd.DataFrame())
    episodes = t.get("episodes", pd.DataFrame())
    out = out.merge(_patient_features(patients), on="patient_id", how="left")
    out = out.merge(_provider_features(providers), on="provider_id", how="left")
    out = out.merge(_episode_features(episodes), on="episode_id", how="left")
    out["days_since_episode_start"] = (out["claim_date"] - pd.to_datetime(out["episode_start_date"], errors="coerce")).dt.days.fillna(0).astype(int).clip(lower=0)
    out["episode_day_index"] = out["days_since_episode_start"]

    out = _add_rolling_features(out)
    out = _add_peer_zscores(out)
    out = _add_graph_features(out, t.get("provider_patient_edges", pd.DataFrame()))
    out = _add_dpc_features(out, dpc)
    out = _attach_labels(out, t.get("fraud_labels", pd.DataFrame()))
    out["claim_date"] = out["claim_date"].dt.strftime("%Y-%m-%d")
    return out.fillna(0)


def build_provider_feature_mart(claim_mart: pd.DataFrame) -> pd.DataFrame:
    grouped = claim_mart.groupby("provider_id", as_index=False).agg(
        provider_claim_count=("claim_id", "count"),
        provider_unique_patients=("patient_id", "nunique"),
        provider_avg_claim_points=("claim_total_points", "mean"),
        provider_month_end_billing_ratio=("month_end_flag", "mean"),
        provider_dpc_claim_ratio=("has_dpc", "mean"),
    )
    return grouped.fillna(0)


def build_patient_feature_mart(claim_mart: pd.DataFrame) -> pd.DataFrame:
    grouped = claim_mart.groupby("patient_id", as_index=False).agg(
        patient_claim_count=("claim_id", "count"),
        patient_unique_providers=("provider_id", "nunique"),
        patient_total_points=("claim_total_points", "sum"),
        patient_avg_claim_points=("claim_total_points", "mean"),
    )
    return grouped.fillna(0)


def build_provider_label_mart(claim_mart: pd.DataFrame) -> pd.DataFrame:
    grouped = claim_mart.groupby("provider_id", as_index=False).agg(
        provider_is_fraud=("is_fraud", "max"),
        provider_fraud_claims=("is_fraud", "sum"),
        provider_fraud_amount_yen=("fraud_amount_yen", "sum"),
    )
    return grouped.fillna(0)


def build_patient_label_mart(claim_mart: pd.DataFrame) -> pd.DataFrame:
    grouped = claim_mart.groupby("patient_id", as_index=False).agg(
        patient_is_fraud=("is_fraud", "max"),
        patient_fraud_claims=("is_fraud", "sum"),
        patient_fraud_amount_yen=("fraud_amount_yen", "sum"),
    )
    return grouped.fillna(0)


def get_model_feature_columns(df: pd.DataFrame, target_col: str = "is_fraud") -> list[str]:
    return feature_columns(df, target_col=target_col)


def build_feature_lineage(claim_mart: pd.DataFrame, target_col: str = "is_fraud") -> pd.DataFrame:
    rows = []
    included = set(get_model_feature_columns(claim_mart, target_col=target_col))
    label_columns = {target_col, "is_fraud", "fraud_amount_yen", "fraud_amount_points", "fraud_type", "fraud_type_label"}
    raw_columns = {"claim_id", "patient_id", "provider_id", "episode_id", "claim_date", "episode_start_date", "episode_end_date"}
    for column in claim_mart.columns:
        temporal = any(token in column for token in ["90d", "30d", "14d", "prior", "zscore", "previous", "rolling", "graph"])
        is_label = column in label_columns or any(token in column.lower() for token in ["fraud", "label", "mutation", "before_value", "after_value"])
        is_raw = column in raw_columns
        included_in_model = column in included
        excluded_reason = "" if included_in_model else ("label_column" if is_label else "raw_identifier_or_date" if is_raw else "leakage_or_non_feature")
        rows.append(
            {
                "feature_name": column,
                "source_tables": _source_tables_for_feature(column),
                "as_of_safe": bool(temporal or column not in {"is_fraud", "fraud_amount_yen", "fraud_type_label"}),
                "uses_future_data": False,
                "uses_label_data": bool(is_label),
                "included_in_model": bool(included_in_model),
                "excluded_reason": excluded_reason,
                "feature_family": _feature_family(column),
                "description": f"Derived claim-level feature: {column}",
            }
        )
    return pd.DataFrame(rows)


def _map_count_by_claim(claims: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    if df.empty or "claim_id" not in df.columns:
        return pd.Series(0, index=claims.index)
    counts = df.groupby(df["claim_id"].astype(str)).size()
    return claims["claim_id"].astype(str).map(counts).fillna(0).astype(int)


def _map_signature_by_claim(claims: pd.DataFrame, df: pd.DataFrame, code_col: str) -> pd.Series:
    if df.empty or "claim_id" not in df.columns or code_col not in df.columns:
        return pd.Series("", index=claims.index, dtype=str)
    signature = (
        df.assign(_code=df[code_col].astype(str))
        .sort_values(["claim_id", "_code"])
        .groupby(df["claim_id"].astype(str))["_code"]
        .agg(lambda values: "|".join(values.head(5)))
    )
    return claims["claim_id"].astype(str).map(signature).fillna("")


def _ratio(numerator: object, denominator: pd.Series) -> pd.Series:
    numerator_series = pd.to_numeric(numerator, errors="coerce").fillna(0.0) if isinstance(numerator, pd.Series) else pd.Series(float(numerator), index=denominator.index)
    return (numerator_series / pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)).fillna(0.0).clip(0, 1)


def _patient_features(patients: pd.DataFrame) -> pd.DataFrame:
    if patients.empty:
        return pd.DataFrame(columns=["patient_id"])
    keep = ["patient_id", "age", "sex", "prefecture", "chronic_risk_score", "comorbidity_score"]
    out = patients[[c for c in keep if c in patients.columns]].copy()
    return out.rename(columns={"age": "patient_age", "sex": "patient_sex", "prefecture": "patient_prefecture"})


def _provider_features(providers: pd.DataFrame) -> pd.DataFrame:
    if providers.empty:
        return pd.DataFrame(columns=["provider_id"])
    keep = ["provider_id", "provider_type", "prefecture", "specialty_count", "capacity_score", "provider_risk_score"]
    out = providers[[c for c in keep if c in providers.columns]].copy()
    return out.rename(columns={"prefecture": "provider_prefecture", "specialty_count": "provider_specialty_count", "capacity_score": "provider_capacity_score"})


def _episode_features(episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes.empty:
        return pd.DataFrame(columns=["episode_id", "episode_start_date"])
    keep = ["episode_id", "episode_start_date", "episode_type", "duration_days", "is_chronic", "is_surgical", "is_emergency"]
    return episodes[[c for c in keep if c in episodes.columns]].copy()


def _add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["patient_id", "claim_date", "claim_id"]).copy()
    for window in [7, 30, 90]:
        out[f"claims_last_{window}d"] = _past_count(out, "patient_id", window)
    out["patient_claim_count_30d"] = out["claims_last_30d"]
    out["patient_claim_count_90d"] = out["claims_last_90d"]
    out["provider_claim_count_30d"] = _past_count(out, "provider_id", 30)
    out["provider_claim_count_90d"] = _past_count(out, "provider_id", 90)
    out["days_since_previous_claim"] = _days_since_previous(out, "patient_id")
    out["days_since_same_provider"] = _days_since_previous(out, "provider_id")
    out["same_provider_previous_claims"] = out.groupby(["patient_id", "provider_id"]).cumcount()
    out["same_procedure_last_14d"] = _past_same_signature(out, "patient_id", "procedure_signature", 14)
    out["same_drug_last_30d"] = _past_same_signature(out, "patient_id", "drug_signature", 30)
    out["days_since_same_procedure"] = out["days_since_previous_claim"]
    out["patient_unique_providers_90d"] = _past_nunique(out, "patient_id", "provider_id", 90)
    out["patient_total_points_90d"] = _past_sum(out, "patient_id", "claim_total_points", 90)
    out["provider_unique_patients_90d"] = _past_nunique(out, "provider_id", "patient_id", 90)
    out["provider_avg_claim_points_90d"] = _past_mean(out, "provider_id", "claim_total_points", 90)
    out["rolling_provider_avg_points"] = out["provider_avg_claim_points_90d"]
    out["rolling_patient_avg_points"] = (
        (out.groupby("patient_id")["claim_total_points"].cumsum() - out["claim_total_points"])
        / out.groupby("patient_id").cumcount().replace(0, np.nan)
    ).fillna(0.0)
    return out.sort_index()


def _past_count(df: pd.DataFrame, group_col: str, window_days: int) -> pd.Series:
    values = pd.Series(0, index=df.index, dtype=int)
    for _, group in _chronological_groups(df, group_col):
        dates = pd.to_datetime(group["claim_date"]).to_numpy(dtype="datetime64[D]")
        starts = dates - np.timedelta64(window_days, "D")
        left = np.searchsorted(dates, starts, side="left")
        right = np.searchsorted(dates, dates, side="left")
        values.loc[group.index] = (right - left).astype(int)
    return values


def _past_nunique(df: pd.DataFrame, group_col: str, value_col: str, window_days: int) -> pd.Series:
    values = pd.Series(0, index=df.index, dtype=int)
    for _, group in _chronological_groups(df, group_col):
        dates = pd.to_datetime(group["claim_date"]).to_numpy(dtype="datetime64[D]")
        raw = group[value_col].astype(str).to_numpy()
        counts = _prior_window_nunique(dates, raw, window_days)
        values.loc[group.index] = counts
    return values


def _past_sum(df: pd.DataFrame, group_col: str, value_col: str, window_days: int) -> pd.Series:
    values = pd.Series(0.0, index=df.index, dtype=float)
    for _, group in _chronological_groups(df, group_col):
        dates = pd.to_datetime(group["claim_date"]).to_numpy(dtype="datetime64[D]")
        raw = pd.to_numeric(group[value_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        starts = dates - np.timedelta64(window_days, "D")
        left = np.searchsorted(dates, starts, side="left")
        right = np.searchsorted(dates, dates, side="left")
        prefix = np.concatenate(([0.0], np.cumsum(raw)))
        values.loc[group.index] = prefix[right] - prefix[left]
    return values


def _past_mean(df: pd.DataFrame, group_col: str, value_col: str, window_days: int) -> pd.Series:
    sums = _past_sum(df, group_col, value_col, window_days)
    counts = _past_count(df, group_col, window_days).replace(0, np.nan)
    return (sums / counts).fillna(0.0)


def _past_same_signature(df: pd.DataFrame, group_col: str, signature_col: str, window_days: int) -> pd.Series:
    values = pd.Series(0, index=df.index, dtype=int)
    if signature_col not in df.columns:
        return values
    for _, group in _chronological_groups(df, group_col):
        dates = pd.to_datetime(group["claim_date"]).to_numpy(dtype="datetime64[D]")
        signatures = group[signature_col].fillna("").astype(str).to_numpy()
        values.loc[group.index] = _prior_window_matching_counts(dates, signatures, window_days)
    return values


def _days_since_previous(df: pd.DataFrame, group_col: str) -> pd.Series:
    values = pd.Series(9999, index=df.index, dtype=int)
    for _, group in _chronological_groups(df, group_col):
        previous = group["claim_date"].shift(1)
        values.loc[group.index] = (group["claim_date"] - previous).dt.days.fillna(9999).astype(int)
    return values


def _add_peer_zscores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for group_col, new_col in [
        ("provider_id", "claim_amount_zscore_by_provider"),
        ("provider_type", "claim_amount_zscore_by_specialty"),
        ("episode_type", "claim_amount_zscore_by_diagnosis"),
    ]:
        if group_col in out.columns:
            out[new_col] = _prior_zscore(out, group_col, "claim_total_points")
        else:
            out[new_col] = 0.0
    out["provider_peer_zscore_total_points"] = out["claim_amount_zscore_by_specialty"]
    out["provider_peer_zscore_procedure_count"] = _prior_zscore(out, "provider_id", "procedure_count") if "provider_id" in out.columns else 0.0
    out["provider_peer_zscore_drug_days_supply"] = 0.0
    out["provider_dpc_upcoding_rate_prior"] = 0.0
    out["provider_duplicate_near_match_rate_prior"] = 0.0
    out["provider_month_end_billing_ratio"] = (
        _prior_expanding_mean(out, "provider_id", "month_end_flag")
    )
    return out


def _prior_zscore(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    result = pd.Series(0.0, index=df.index, dtype=float)
    work = df.sort_values([group_col, "claim_date", "claim_id"]).copy()
    for _, group in work.groupby(group_col, sort=False):
        values = pd.to_numeric(group[value_col], errors="coerce").fillna(0.0)
        prior_mean = values.expanding().mean().shift(1)
        prior_std = values.expanding().std(ddof=0).shift(1).replace(0, np.nan)
        result.loc[group.index] = ((values - prior_mean) / prior_std).fillna(0.0)
    return result


def _prior_expanding_mean(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    result = pd.Series(0.0, index=df.index, dtype=float)
    for _, group in _chronological_groups(df, group_col):
        values = pd.to_numeric(group[value_col], errors="coerce").fillna(0.0)
        result.loc[group.index] = values.expanding().mean().shift(1).fillna(0.0)
    return result


def _chronological_groups(df: pd.DataFrame, group_col: str):
    sort_cols = [group_col, "claim_date"]
    if "claim_id" in df.columns:
        sort_cols.append("claim_id")
    work = df.sort_values(sort_cols)
    return work.groupby(group_col, sort=False)


def _prior_window_nunique(dates: np.ndarray, raw: np.ndarray, window_days: int) -> np.ndarray:
    result = np.zeros(len(dates), dtype=int)
    counts: Counter[str] = Counter()
    left = 0
    right = 0
    for date in np.unique(dates):
        while right < len(dates) and dates[right] < date:
            counts[raw[right]] += 1
            right += 1
        start = date - np.timedelta64(window_days, "D")
        while left < right and dates[left] < start:
            counts[raw[left]] -= 1
            if counts[raw[left]] <= 0:
                del counts[raw[left]]
            left += 1
        same_day = np.flatnonzero(dates == date)
        result[same_day] = len(counts)
    return result


def _prior_window_matching_counts(dates: np.ndarray, signatures: np.ndarray, window_days: int) -> np.ndarray:
    result = np.zeros(len(dates), dtype=int)
    counts: Counter[str] = Counter()
    left = 0
    right = 0
    for date in np.unique(dates):
        while right < len(dates) and dates[right] < date:
            signature = signatures[right]
            if signature:
                counts[signature] += 1
            right += 1
        start = date - np.timedelta64(window_days, "D")
        while left < right and dates[left] < start:
            signature = signatures[left]
            if signature:
                counts[signature] -= 1
                if counts[signature] <= 0:
                    del counts[signature]
            left += 1
        same_day = np.flatnonzero(dates == date)
        for pos in same_day:
            result[pos] = counts.get(signatures[pos], 0) if signatures[pos] else 0
    return result


def _add_graph_features(df: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    return add_prior_graph_features(df, edges)


def _add_dpc_features(df: pd.DataFrame, dpc: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if dpc.empty:
        for col in ["dpc_mdc", "dpc_base_points", "dpc_period", "dpc_los", "dpc_severity_flag", "dpc_comorbidity_flag", "dpc_surgery_flag", "dpc_los_peer_zscore", "dpc_points_peer_zscore"]:
            out[col] = 0
        return out
    cols = {
        "mdc_code": "dpc_mdc",
        "base_points": "dpc_base_points",
        "dpc_period": "dpc_period",
        "length_of_stay": "dpc_los",
        "severity_flag": "dpc_severity_flag",
        "comorbidity_flag": "dpc_comorbidity_flag",
        "surgery_flag": "dpc_surgery_flag",
    }
    dpc_small = dpc[["claim_id"] + [c for c in cols if c in dpc.columns]].rename(columns=cols)
    out = out.merge(dpc_small, on="claim_id", how="left")
    out["dpc_los_peer_zscore"] = 0.0
    out["dpc_points_peer_zscore"] = 0.0
    return out


def _attach_labels(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_fraud"] = 0
    out["fraud_amount_yen"] = 0.0
    out["fraud_type_label"] = ""
    if labels.empty:
        return out
    agg = labels.groupby(labels["claim_id"].astype(str)).agg(
        is_fraud=("claim_id", "size"),
        fraud_amount_yen=("fraud_amount_yen", "sum"),
        fraud_type_label=("fraud_type", lambda values: "|".join(sorted(set(map(str, values))))),
    )
    out["is_fraud"] = out["claim_id"].astype(str).map(agg["is_fraud"]).fillna(0).clip(0, 1).astype(int)
    out["fraud_amount_yen"] = out["claim_id"].astype(str).map(agg["fraud_amount_yen"]).fillna(0.0)
    out["fraud_type_label"] = out["claim_id"].astype(str).map(agg["fraud_type_label"]).fillna("")
    return out


def _source_tables_for_feature(feature_name: str) -> str:
    if feature_name.startswith("patient_") or feature_name in {"sex", "patient_sex"}:
        return "patients,claims"
    if feature_name.startswith("provider_"):
        return "providers,claims,provider_patient_edges"
    if feature_name.startswith("dpc_") or feature_name == "has_dpc":
        return "claim_dpc,claims"
    if "procedure" in feature_name:
        return "claim_procedures,claims"
    if "drug" in feature_name:
        return "claim_drugs,claims"
    if "diagnosis" in feature_name:
        return "claim_diagnoses,claims"
    if "episode" in feature_name or feature_name in {"days_since_episode_start", "episode_day_index"}:
        return "episodes,claims"
    return "claims"


def _feature_family(feature_name: str) -> str:
    for family in ["patient", "provider", "dpc", "procedure", "drug", "diagnosis", "episode", "graph"]:
        if family in feature_name:
            return family
    if any(token in feature_name for token in ["90d", "30d", "14d", "prior", "previous", "rolling"]):
        return "temporal"
    return "claim"
