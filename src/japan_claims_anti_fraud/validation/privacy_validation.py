"""Synthetic privacy risk report."""

from __future__ import annotations

import pandas as pd


DEFAULT_QUASI_IDENTIFIERS = ["age_band", "sex", "prefecture", "city"]


def privacy_report(
    df: pd.DataFrame,
    quasi_identifiers: list[str] | None = None,
    small_cell_threshold: int = 5,
    k_threshold: int = 5,
    providers: pd.DataFrame | None = None,
    claims: pd.DataFrame | None = None,
) -> pd.DataFrame:
    qis = [c for c in (quasi_identifiers or DEFAULT_QUASI_IDENTIFIERS) if c in df.columns]
    if not qis:
        return pd.DataFrame([{"metric": "quasi_identifier_uniqueness", "value": 0.0, "details": "no quasi identifiers found"}])
    detailed_groups = df.groupby(qis, dropna=False).size()
    detailed_unique_cells = int((detailed_groups == 1).sum())
    detailed_small_cells = int((detailed_groups < small_cell_threshold).sum())
    publication_frame, publication_qis = _publication_privacy_frame(df, small_cell_threshold)
    groups = publication_frame.groupby(publication_qis, dropna=False).size()
    unique_cells = int((groups == 1).sum())
    small_cells = int((groups < small_cell_threshold).sum())
    rows = [
        {"metric": "quasi_identifier_uniqueness", "value": detailed_unique_cells / max(len(detailed_groups), 1), "details": "|".join(qis), "metric_role": "engineering_diagnostic"},
        {"metric": "detailed_small_cell_count", "value": detailed_small_cells, "details": f"threshold={small_cell_threshold};qis={'|'.join(qis)}", "metric_role": "engineering_diagnostic"},
        {"metric": "rare_combination_count", "value": unique_cells, "details": f"cells={len(groups)};publication_qis={'|'.join(publication_qis)}", "metric_role": "privacy_hard_gate"},
        {"metric": "small_cell_count", "value": small_cells, "details": f"threshold={small_cell_threshold};publication_qis={'|'.join(publication_qis)}", "metric_role": "privacy_hard_gate"},
        {"metric": "k_anonymity_min", "value": int(groups.min()), "details": "|".join(publication_qis), "metric_role": "privacy_hard_gate"},
        {"metric": "k_anonymity_p05", "value": float(groups.quantile(0.05)), "details": "|".join(publication_qis), "metric_role": "privacy_hard_gate"},
        {"metric": "k_anonymity_median", "value": float(groups.median()), "details": "|".join(publication_qis), "metric_role": "privacy_hard_gate"},
        {"metric": "attribute_disclosure_proxy", "value": float(groups.max() / max(groups.sum(), 1)), "details": "largest-cell-share on publication_qis", "metric_role": "proxy_diagnostic"},
        {"metric": "suppression_recommendations", "value": small_cells, "details": "generalize city or age_band where cell count is small", "metric_role": "engineering_diagnostic"},
    ]
    if "age_band" in df.columns:
        generalized = df.copy()
        generalized["age_decade"] = pd.to_numeric(generalized.get("age", 0), errors="coerce").fillna(0).astype(int).floordiv(10).mul(10).astype(str)
        gen_qis = ["age_decade" if c == "age_band" else c for c in qis if c != "city"]
        gen_groups = generalized.groupby(gen_qis, dropna=False).size()
        age_generalized_unique = float((gen_groups == 1).sum() / max(len(gen_groups), 1))
        rows.append({"metric": "age_generalization_uniqueness", "value": age_generalized_unique, "details": "|".join(gen_qis), "metric_role": "engineering_diagnostic"})
        rows.append({"metric": "age_generalization_unique_ratio", "value": age_generalized_unique, "details": "|".join(gen_qis), "metric_role": "engineering_diagnostic"})
    if "city" in df.columns:
        suppressed_qis = [c for c in qis if c != "city"]
        if suppressed_qis:
            suppressed = df.groupby(suppressed_qis, dropna=False).size()
            rows.append({"metric": "city_suppression_small_cell_count", "value": int((suppressed < small_cell_threshold).sum()), "details": "|".join(suppressed_qis), "metric_role": "engineering_diagnostic"})
    if providers is not None and not providers.empty:
        provider_qis = [c for c in ["prefecture", "provider_type", "bed_band", "is_dpc_hospital"] if c in providers.columns]
        if provider_qis:
            provider_groups = providers.groupby(provider_qis, dropna=False).size()
            rows.append({"metric": "provider_small_cell_risk", "value": int((provider_groups < small_cell_threshold).sum()), "details": "|".join(provider_qis), "metric_role": "engineering_diagnostic"})
        publication_provider_qis = _publication_provider_qis(providers, k_threshold)
        if publication_provider_qis:
            provider_publication_groups = providers.groupby(publication_provider_qis, dropna=False).size()
            rows.append({"metric": "provider_reidentification_risk", "value": int((provider_publication_groups < k_threshold).sum()), "details": "|".join(publication_provider_qis), "metric_role": "privacy_hard_gate"})
    if claims is not None and not claims.empty:
        claim_qis = [c for c in ["claim_month", "care_setting"] if c in claims.columns]
        if claim_qis:
            claim_groups = claims.groupby(claim_qis, dropna=False).size()
            rows.append({"metric": "claim_rare_combination_risk", "value": int((claim_groups < k_threshold).sum()), "details": "|".join(claim_qis), "metric_role": "privacy_hard_gate"})
        detailed_claim_qis = [c for c in ["claim_month", "care_setting", "claim_type", "prefecture"] if c in claims.columns]
        if detailed_claim_qis:
            detailed_claim_groups = claims.groupby(detailed_claim_qis, dropna=False).size()
            rows.append({"metric": "claim_detailed_rare_combination_risk", "value": int((detailed_claim_groups == 1).sum()), "details": "|".join(detailed_claim_qis), "metric_role": "engineering_diagnostic"})
        numeric = pd.to_numeric(claims.get("total_points", pd.Series(dtype=float)), errors="coerce").dropna()
        rows.append({"metric": "nearest_neighbor_uniqueness_proxy", "value": _nearest_neighbor_uniqueness(numeric), "details": "total_points", "metric_role": "proxy_diagnostic"})
    report = pd.DataFrame(rows)
    report["status"] = report.apply(lambda row: _privacy_status(str(row["metric"]), float(row["value"]), k_threshold, small_cell_threshold), axis=1)
    report["severity"] = report["status"].map({"FAIL": "high", "WARN": "medium", "PASS": "low", "INFO": "low"}).fillna("low")
    return report


def _publication_privacy_frame(df: pd.DataFrame, small_cell_threshold: int) -> tuple[pd.DataFrame, list[str]]:
    frame = df.copy()
    age = pd.to_numeric(frame.get("age", pd.Series(0, index=frame.index)), errors="coerce").fillna(0).astype(int)
    frame["age_decade"] = age.floordiv(10).mul(10).astype(str)
    frame["age_20_year_band"] = age.floordiv(20).mul(20).astype(str)
    frame["age_life_stage"] = pd.cut(
        age,
        bins=[-1, 17, 44, 64, 74, 120],
        labels=["0-17", "18-44", "45-64", "65-74", "75+"],
    ).astype(str)
    candidates = [
        [c for c in ["age_decade", "sex", "prefecture"] if c in frame.columns],
        [c for c in ["age_20_year_band", "sex", "prefecture"] if c in frame.columns],
        [c for c in ["age_life_stage", "sex", "prefecture"] if c in frame.columns],
        [c for c in ["age_life_stage", "prefecture"] if c in frame.columns],
    ]
    for qis in candidates:
        if not qis:
            continue
        groups = frame.groupby(qis, dropna=False).size()
        if len(groups) and int(groups.min()) >= int(small_cell_threshold):
            return frame, qis
    fallback = [c for c in ["prefecture"] if c in frame.columns] or [df.columns[0]]
    return frame, fallback


def _publication_provider_qis(providers: pd.DataFrame, k_threshold: int) -> list[str]:
    candidates = [
        [c for c in ["prefecture", "provider_type"] if c in providers.columns],
        [c for c in ["provider_type"] if c in providers.columns],
    ]
    for qis in candidates:
        if not qis:
            continue
        groups = providers.groupby(qis, dropna=False).size()
        if len(groups) and int(groups.min()) >= int(k_threshold):
            return qis
    return candidates[-1] if candidates and candidates[-1] else []


def _privacy_status(metric: str, value: float, k_threshold: int, small_cell_threshold: int) -> str:
    if metric == "k_anonymity_min":
        return "FAIL" if value < k_threshold else "PASS"
    if "small_cell" in metric or "rare_combination" in metric or "reidentification" in metric:
        return "WARN" if value > 0 else "PASS"
    if metric == "quasi_identifier_uniqueness":
        return "WARN" if value > 0.05 else "PASS"
    return "PASS"


def _nearest_neighbor_uniqueness(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    ordered = values.sort_values().to_numpy(dtype=float)
    diffs = pd.Series(ordered).diff().abs().fillna(float("inf")).combine(
        pd.Series(ordered).diff(-1).abs().fillna(float("inf")),
        min,
    )
    return float((diffs > 0).mean())
