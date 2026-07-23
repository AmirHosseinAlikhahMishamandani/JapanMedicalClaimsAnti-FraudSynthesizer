"""Synthetic privacy risk report."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_QUASI_IDENTIFIERS = ["age_band", "sex", "prefecture", "city"]
PROVIDER_LINKAGE_EXACT_COLUMNS = [
    "provider_type",
    "prefecture",
    "city",
    "bed_count",
    "specialty_count",
]


def privacy_report(
    df: pd.DataFrame,
    quasi_identifiers: list[str] | None = None,
    small_cell_threshold: int = 5,
    k_threshold: int = 5,
    providers: pd.DataFrame | None = None,
    claims: pd.DataFrame | None = None,
    provider_reference: pd.DataFrame | None = None,
    provider_specialties: pd.DataFrame | None = None,
    provider_linkage: pd.DataFrame | None = None,
) -> pd.DataFrame:
    qis = [
        c for c in (quasi_identifiers or DEFAULT_QUASI_IDENTIFIERS) if c in df.columns
    ]
    analysis_frame = df
    no_quasi_identifiers = not qis
    if no_quasi_identifiers:
        # Keep evaluating provider linkage and other release gates even when the
        # patient table has no configured QIs.
        analysis_frame = df.assign(_all_records="all")
        qis = ["_all_records"]
    detailed_groups = analysis_frame.groupby(qis, dropna=False).size()
    detailed_unique_cells = int((detailed_groups == 1).sum())
    detailed_small_cells = int((detailed_groups < small_cell_threshold).sum())
    publication_frame, publication_qis = _publication_privacy_frame(
        analysis_frame, small_cell_threshold
    )
    groups = publication_frame.groupby(publication_qis, dropna=False).size()
    unique_cells = int((groups == 1).sum())
    small_cells = int((groups < small_cell_threshold).sum())
    k_min = int(groups.min()) if len(groups) else 0
    k_p05 = float(groups.quantile(0.05)) if len(groups) else 0.0
    k_median = float(groups.median()) if len(groups) else 0.0
    largest_cell_share = (
        float(groups.max() / max(groups.sum(), 1)) if len(groups) else 0.0
    )
    detailed_group_count = int(len(detailed_groups))
    publication_group_count = int(len(groups))
    rows = [
        {
            "metric": "quasi_identifier_uniqueness",
            "value": detailed_unique_cells / max(detailed_group_count, 1),
            "numerator": detailed_unique_cells,
            "denominator": detailed_group_count,
            "details": "no quasi identifiers found"
            if no_quasi_identifiers
            else "|".join(qis),
            "metric_role": "engineering_diagnostic",
        },
        {
            "metric": "detailed_small_cell_count",
            "value": detailed_small_cells,
            "numerator": detailed_small_cells,
            "denominator": detailed_group_count,
            "details": f"threshold={small_cell_threshold};qis={'|'.join(qis)}",
            "metric_role": "engineering_diagnostic",
        },
        {
            "metric": "rare_combination_count",
            "value": unique_cells,
            "numerator": unique_cells,
            "denominator": publication_group_count,
            "details": f"cells={len(groups)};publication_qis={'|'.join(publication_qis)}",
            "metric_role": "privacy_hard_gate",
        },
        {
            "metric": "small_cell_count",
            "value": small_cells,
            "numerator": small_cells,
            "denominator": publication_group_count,
            "details": f"threshold={small_cell_threshold};publication_qis={'|'.join(publication_qis)}",
            "metric_role": "privacy_hard_gate",
        },
        {
            "metric": "k_anonymity_min",
            "value": k_min,
            "numerator": k_min,
            "denominator": publication_group_count,
            "details": "|".join(publication_qis),
            "metric_role": "privacy_hard_gate",
        },
        {
            "metric": "k_anonymity_p05",
            "value": k_p05,
            "numerator": k_p05,
            "denominator": publication_group_count,
            "details": "|".join(publication_qis),
            "metric_role": "privacy_hard_gate",
        },
        {
            "metric": "k_anonymity_median",
            "value": k_median,
            "numerator": k_median,
            "denominator": publication_group_count,
            "details": "|".join(publication_qis),
            "metric_role": "privacy_hard_gate",
        },
        {
            "metric": "attribute_disclosure_proxy",
            "value": largest_cell_share,
            "numerator": int(groups.max()) if len(groups) else 0,
            "denominator": int(groups.sum()) if len(groups) else 0,
            "details": "largest-cell-share on publication_qis",
            "metric_role": "proxy_diagnostic",
        },
        {
            "metric": "suppression_recommendations",
            "value": small_cells,
            "numerator": small_cells,
            "denominator": publication_group_count,
            "details": "generalize city or age_band where cell count is small",
            "metric_role": "engineering_diagnostic",
        },
    ]
    if "age_band" in df.columns:
        generalized = df.copy()
        generalized["age_decade"] = (
            pd.to_numeric(generalized.get("age", 0), errors="coerce")
            .fillna(0)
            .astype(int)
            .floordiv(10)
            .mul(10)
            .astype(str)
        )
        gen_qis = ["age_decade" if c == "age_band" else c for c in qis if c != "city"]
        gen_groups = generalized.groupby(gen_qis, dropna=False).size()
        age_generalized_unique = float(
            (gen_groups == 1).sum() / max(len(gen_groups), 1)
        )
        generalized_unique_count = int((gen_groups == 1).sum())
        rows.append(
            {
                "metric": "age_generalization_uniqueness",
                "value": age_generalized_unique,
                "numerator": generalized_unique_count,
                "denominator": int(len(gen_groups)),
                "details": "|".join(gen_qis),
                "metric_role": "engineering_diagnostic",
            }
        )
        rows.append(
            {
                "metric": "age_generalization_unique_ratio",
                "value": age_generalized_unique,
                "numerator": generalized_unique_count,
                "denominator": int(len(gen_groups)),
                "details": "|".join(gen_qis),
                "metric_role": "engineering_diagnostic",
            }
        )
    if "city" in df.columns:
        suppressed_qis = [c for c in qis if c != "city"]
        if suppressed_qis:
            suppressed = df.groupby(suppressed_qis, dropna=False).size()
            suppressed_small = int((suppressed < small_cell_threshold).sum())
            rows.append(
                {
                    "metric": "city_suppression_small_cell_count",
                    "value": suppressed_small,
                    "numerator": suppressed_small,
                    "denominator": int(len(suppressed)),
                    "details": "|".join(suppressed_qis),
                    "metric_role": "engineering_diagnostic",
                }
            )
    if providers is not None and not providers.empty:
        provider_qis = [
            c
            for c in ["prefecture", "provider_type", "bed_band", "is_dpc_hospital"]
            if c in providers.columns
        ]
        if provider_qis:
            provider_groups = providers.groupby(provider_qis, dropna=False).size()
            provider_small = int((provider_groups < small_cell_threshold).sum())
            rows.append(
                {
                    "metric": "provider_small_cell_risk",
                    "value": provider_small,
                    "numerator": provider_small,
                    "denominator": int(len(provider_groups)),
                    "details": "|".join(provider_qis),
                    "metric_role": "engineering_diagnostic",
                }
            )
        publication_provider_qis = _publication_provider_qis(providers, k_threshold)
        if publication_provider_qis:
            provider_publication_groups = providers.groupby(
                publication_provider_qis, dropna=False
            ).size()
            provider_reidentification = int(
                (provider_publication_groups < k_threshold).sum()
            )
            rows.append(
                {
                    "metric": "provider_reidentification_risk",
                    "value": provider_reidentification,
                    "numerator": provider_reidentification,
                    "denominator": int(len(provider_publication_groups)),
                    "details": "|".join(publication_provider_qis),
                    "metric_role": "privacy_hard_gate",
                }
            )
        linkage = provider_linkage
        if (
            linkage is None
            and provider_reference is not None
            and not provider_reference.empty
        ):
            linkage = provider_linkage_diagnostics(
                providers,
                provider_reference,
                provider_specialties=provider_specialties,
            )
        if linkage is not None and not linkage.empty:
            rows.extend(linkage.to_dict(orient="records"))
        else:
            rows.append(
                {
                    "metric": "provider_source_linkage_not_assessed",
                    "value": 1.0,
                    "numerator": 1,
                    "denominator": 1,
                    "threshold": "assessment_required",
                    "details": "provider_linkage_diagnostics.csv or provider reference required",
                    "metric_role": "privacy_hard_gate",
                    "status": "FAIL",
                    "interpretation": "Provider source-linkage must be assessed before either the clean or fraud-injected dataset is release-ready.",
                }
            )
    if claims is not None and not claims.empty:
        claim_qis = [c for c in ["claim_month", "care_setting"] if c in claims.columns]
        if claim_qis:
            claim_groups = claims.groupby(claim_qis, dropna=False).size()
            claim_rare = int((claim_groups < k_threshold).sum())
            rows.append(
                {
                    "metric": "claim_rare_combination_risk",
                    "value": claim_rare,
                    "numerator": claim_rare,
                    "denominator": int(len(claim_groups)),
                    "details": "|".join(claim_qis),
                    "metric_role": "privacy_hard_gate",
                }
            )
        detailed_claim_qis = [
            c
            for c in ["claim_month", "care_setting", "claim_type", "prefecture"]
            if c in claims.columns
        ]
        if detailed_claim_qis:
            detailed_claim_groups = claims.groupby(
                detailed_claim_qis, dropna=False
            ).size()
            detailed_claim_rare = int((detailed_claim_groups == 1).sum())
            rows.append(
                {
                    "metric": "claim_detailed_rare_combination_risk",
                    "value": detailed_claim_rare,
                    "numerator": detailed_claim_rare,
                    "denominator": int(len(detailed_claim_groups)),
                    "details": "|".join(detailed_claim_qis),
                    "metric_role": "engineering_diagnostic",
                }
            )
        numeric = pd.to_numeric(
            claims.get("total_points", pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        nearest_uniqueness = _nearest_neighbor_uniqueness(numeric)
        rows.append(
            {
                "metric": "nearest_neighbor_uniqueness_proxy",
                "value": nearest_uniqueness,
                "numerator": nearest_uniqueness * len(numeric),
                "denominator": int(len(numeric)),
                "details": "total_points",
                "metric_role": "proxy_diagnostic",
            }
        )
    report = pd.DataFrame(rows)
    if "status" not in report.columns:
        report["status"] = ""
    missing_status = report["status"].fillna("").astype(str).eq("")
    report.loc[missing_status, "status"] = report.loc[missing_status].apply(
        lambda row: _privacy_status(
            str(row["metric"]), float(row["value"]), k_threshold, small_cell_threshold
        ),
        axis=1,
    )
    report["severity"] = (
        report["status"]
        .map({"FAIL": "high", "WARN": "medium", "PASS": "low", "INFO": "low"})
        .fillna("low")
    )
    return _add_privacy_evidence_columns(
        report,
        population_size=len(df),
        k_threshold=k_threshold,
        small_cell_threshold=small_cell_threshold,
    )


def provider_linkage_diagnostics(
    providers: pd.DataFrame,
    provider_reference: pd.DataFrame,
    *,
    provider_specialties: pd.DataFrame | None = None,
    exact_match_threshold: float = 0.0,
    nearest_distance_warn: float = 0.02,
) -> pd.DataFrame:
    """Measure source-to-synthetic provider linkage on release-relevant fields.

    The distance is a transparent mixed-attribute diagnostic, not a formal
    privacy guarantee.  Exact matching is a hard release gate; nearest-neighbor
    distance is reported as a warning-oriented residual-risk measure.
    """

    synthetic = _normalize_synthetic_providers(providers, provider_specialties)
    reference = _normalize_reference_providers(provider_reference)
    if synthetic.empty or reference.empty:
        return pd.DataFrame(
            [
                {
                    "metric": "provider_source_linkage_not_assessed",
                    "value": 1.0,
                    "numerator": 1,
                    "denominator": 1,
                    "details": "provider or reference rows unavailable",
                    "metric_role": "privacy_hard_gate",
                    "status": "FAIL",
                    "threshold": "both datasets required",
                }
            ]
        )

    exact = _provider_source_exact_match_mask(synthetic, reference)
    nearest = _nearest_provider_distances(synthetic, reference)
    exact_count = int(exact.sum())
    exact_rate = float(exact.mean()) if len(exact) else 0.0
    nearest_min = float(nearest.min()) if len(nearest) else 1.0
    nearest_p05 = float(np.quantile(nearest, 0.05)) if len(nearest) else 1.0
    rows = [
        {
            "metric": "provider_source_exact_match_count",
            "value": exact_count,
            "numerator": exact_count,
            "denominator": int(len(synthetic)),
            "threshold": int(exact_match_threshold),
            "details": "provider_type|prefecture|city|bed_count|specialty_count",
            "metric_role": "privacy_hard_gate",
            "status": "FAIL" if exact_count > exact_match_threshold else "PASS",
            "interpretation": "Synthetic providers must not exactly reproduce a public facility attribute signature.",
        },
        {
            "metric": "provider_source_exact_match_rate",
            "value": exact_rate,
            "numerator": exact_count,
            "denominator": int(len(synthetic)),
            "threshold": float(exact_match_threshold),
            "details": "exact source-signature share",
            "metric_role": "privacy_hard_gate",
            "status": "FAIL" if exact_rate > exact_match_threshold else "PASS",
            "interpretation": "Zero exact source-signature linkage is required for release.",
        },
        {
            "metric": "provider_source_nearest_distance_min",
            "value": nearest_min,
            "numerator": nearest_min,
            "denominator": 1,
            "threshold": nearest_distance_warn,
            "details": "mixed categorical and normalized numeric distance; larger is safer",
            "metric_role": "proxy_diagnostic",
            "status": "WARN" if nearest_min < nearest_distance_warn else "PASS",
            "interpretation": "Very small distances indicate residual source-linkage risk even without exact matches.",
        },
        {
            "metric": "provider_source_nearest_distance_p05",
            "value": nearest_p05,
            "numerator": nearest_p05,
            "denominator": 1,
            "threshold": nearest_distance_warn,
            "details": "5th percentile mixed-attribute nearest distance; larger is safer",
            "metric_role": "proxy_diagnostic",
            "status": "WARN" if nearest_p05 < nearest_distance_warn else "PASS",
            "interpretation": "The lower tail summarizes residual linkage risk across providers.",
        },
    ]
    report = pd.DataFrame(rows)
    report["evidence_class"] = "privacy_release_governance"
    report["directly_targeted"] = False
    report["severity"] = report["status"].map(
        {"FAIL": "high", "WARN": "medium", "PASS": "low"}
    )
    return report


def provider_source_exact_match_count(
    providers: pd.DataFrame,
    provider_reference: pd.DataFrame,
    *,
    provider_specialties: pd.DataFrame | None = None,
) -> int:
    """Count exact public-source signatures using the release-gate convention."""

    synthetic = _normalize_synthetic_providers(providers, provider_specialties)
    reference = _normalize_reference_providers(provider_reference)
    if synthetic.empty or reference.empty:
        raise ValueError(
            "Provider source-linkage matching requires non-empty synthetic and reference data."
        )
    return int(_provider_source_exact_match_mask(synthetic, reference).sum())


def _provider_source_exact_match_mask(
    synthetic: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.Series:
    reference_signatures = set(
        map(
            tuple,
            reference[PROVIDER_LINKAGE_EXACT_COLUMNS].astype(object).to_numpy(),
        )
    )
    return (
        synthetic[PROVIDER_LINKAGE_EXACT_COLUMNS]
        .astype(object)
        .apply(tuple, axis=1)
        .isin(reference_signatures)
    )


def _publication_privacy_frame(
    df: pd.DataFrame, small_cell_threshold: int
) -> tuple[pd.DataFrame, list[str]]:
    frame = df.copy()
    if "_all_records" in frame.columns:
        return frame, ["_all_records"]
    age = (
        pd.to_numeric(
            frame.get("age", pd.Series(0, index=frame.index)), errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )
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


def _privacy_status(
    metric: str, value: float, k_threshold: int, small_cell_threshold: int
) -> str:
    if metric in {
        "provider_source_exact_match_count",
        "provider_source_exact_match_rate",
    }:
        return "FAIL" if value > 0 else "PASS"
    if metric == "provider_source_linkage_not_assessed":
        return "FAIL"
    if metric == "k_anonymity_min":
        return "FAIL" if value < k_threshold else "PASS"
    if (
        "small_cell" in metric
        or "rare_combination" in metric
        or "reidentification" in metric
    ):
        return "WARN" if value > 0 else "PASS"
    if metric == "quasi_identifier_uniqueness":
        return "WARN" if value > 0.05 else "PASS"
    return "INFO"


def _nearest_neighbor_uniqueness(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    ordered = values.sort_values().to_numpy(dtype=float)
    diffs = (
        pd.Series(ordered)
        .diff()
        .abs()
        .fillna(float("inf"))
        .combine(
            pd.Series(ordered).diff(-1).abs().fillna(float("inf")),
            min,
        )
    )
    return float((diffs > 0).mean())


def _normalize_synthetic_providers(
    providers: pd.DataFrame,
    provider_specialties: pd.DataFrame | None,
) -> pd.DataFrame:
    normalized_columns = [
        "provider_type",
        "prefecture",
        "city",
        "bed_count",
        "specialty_count",
    ]
    required = {"provider_type", "prefecture", "city", "bed_count"}
    if providers.empty or not required.issubset(providers.columns):
        return pd.DataFrame(columns=normalized_columns)
    frame = pd.DataFrame(index=providers.index)
    frame["provider_type"] = (
        _column_series(providers, "provider_type").astype(str).str.lower()
    )
    frame["prefecture"] = (
        _column_series(providers, "prefecture").astype(str).str.strip()
    )
    frame["city"] = _column_series(providers, "city").astype(str).str.strip()
    frame["bed_count"] = (
        pd.to_numeric(
            _column_series(providers, "bed_count", default=0), errors="coerce"
        )
        .fillna(0)
        .round()
        .astype(int)
    )
    if (
        provider_specialties is not None
        and not provider_specialties.empty
        and {"provider_id", "specialty"}.issubset(provider_specialties.columns)
    ):
        counts = provider_specialties.groupby(
            provider_specialties["provider_id"].astype(str)
        )["specialty"].nunique()
        frame["specialty_count"] = (
            _column_series(providers, "provider_id")
            .astype(str)
            .map(counts)
            .fillna(1)
            .astype(int)
        )
    else:
        frame["specialty_count"] = (
            pd.to_numeric(
                _column_series(
                    providers,
                    "specialty_count",
                    "provider_specialty_count",
                    default=1,
                ),
                errors="coerce",
            )
            .fillna(1)
            .astype(int)
        )
    return frame.reset_index(drop=True)


def _normalize_reference_providers(reference: pd.DataFrame) -> pd.DataFrame:
    normalized_columns = [
        "provider_type",
        "prefecture",
        "city",
        "bed_count",
        "specialty_count",
    ]
    required_groups = [
        {"Provider_Type", "provider_type"},
        {"Provider_Prefecture", "prefecture"},
        {"Provider_City", "city"},
        {"Total_Beds", "bed_count"},
    ]
    if reference.empty or any(
        not (options & set(reference.columns)) for options in required_groups
    ):
        return pd.DataFrame(columns=normalized_columns)
    frame = pd.DataFrame(index=reference.index)
    names = _column_series(reference, "Provider_Name", "provider_name").astype(str)
    raw_type = (
        _column_series(reference, "Provider_Type", "provider_type")
        .astype(str)
        .str.lower()
    )
    beds = (
        pd.to_numeric(
            _column_series(reference, "Total_Beds", "bed_count", default=0),
            errors="coerce",
        )
        .fillna(0)
        .round()
        .astype(int)
    )
    frame["provider_type"] = np.where(
        names.str.contains("クリニック|診療所", regex=True, na=False)
        | raw_type.isin({"clinic", "2", "診療所"}),
        "clinic",
        np.where(
            names.str.contains("病院", regex=False, na=False) | (beds >= 20),
            "hospital",
            raw_type.replace({"1": "hospital"}),
        ),
    )
    frame["provider_type"] = pd.Series(frame["provider_type"], index=frame.index).where(
        pd.Series(frame["provider_type"], index=frame.index).isin(
            {"hospital", "clinic"}
        ),
        "clinic",
    )
    frame["prefecture"] = (
        _column_series(reference, "Provider_Prefecture", "prefecture")
        .astype(str)
        .str.strip()
    )
    frame["city"] = (
        _column_series(reference, "Provider_City", "city").astype(str).str.strip()
    )
    frame["bed_count"] = beds
    if "Specialties" in reference.columns or "specialties" in reference.columns:
        specialties = (
            _column_series(reference, "Specialties", "specialties")
            .fillna("")
            .astype(str)
        )
        frame["specialty_count"] = specialties.map(_specialty_count)
    else:
        frame["specialty_count"] = (
            pd.to_numeric(
                _column_series(
                    reference,
                    "specialty_count",
                    "provider_specialty_count",
                    default=1,
                ),
                errors="coerce",
            )
            .fillna(1)
            .round()
            .astype(int)
        )
    return frame.reset_index(drop=True)


def _column_series(
    frame: pd.DataFrame,
    *names: str,
    default: object = "",
) -> pd.Series:
    """Return an index-aligned column fallback instead of a scalar fallback."""

    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series(default, index=frame.index)


def _specialty_count(value: object) -> int:
    text = str(value or "")
    for separator in ["，", ",", "、", "/", "／", ";", "；"]:
        text = text.replace(separator, "|")
    values = {part.strip() for part in text.split("|") if part.strip()}
    return max(len(values), 1)


def _nearest_provider_distance(row: pd.Series, reference: pd.DataFrame) -> float:
    """Scalar compatibility wrapper around the batched linkage calculation."""
    return float(_nearest_provider_distances(pd.DataFrame([row]), reference)[0])


def _nearest_provider_distances(
    synthetic: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute mixed-distance nearest neighbors in vectorized strata batches."""

    if synthetic.empty:
        return np.asarray([], dtype=float)
    if reference.empty:
        return np.ones(len(synthetic), dtype=float)
    output = pd.Series(1.0, index=synthetic.index, dtype=float)
    for (provider_type, prefecture), group in synthetic.groupby(
        ["provider_type", "prefecture"], dropna=False, sort=False
    ):
        candidates = reference[
            reference["provider_type"].eq(str(provider_type))
            & reference["prefecture"].eq(str(prefecture))
        ]
        base_penalty = 0.0
        if candidates.empty:
            candidates = reference[reference["provider_type"].eq(str(provider_type))]
            base_penalty = 0.25
        if candidates.empty:
            candidates = reference
            base_penalty = 0.50
        candidate_beds = candidates["bed_count"].to_numpy(dtype=float)
        candidate_specialties = candidates["specialty_count"].to_numpy(dtype=float)
        candidate_cities = candidates["city"].astype(str).to_numpy(dtype=object)
        bed_scale = max(float(np.max(candidate_beds)), 100.0)
        specialty_scale = max(float(np.max(candidate_specialties)), 5.0)
        positions = list(group.index)
        for start in range(0, len(positions), max(int(batch_size), 1)):
            batch_index = positions[start : start + max(int(batch_size), 1)]
            batch = synthetic.loc[batch_index]
            city_distance = (
                batch["city"].astype(str).to_numpy(dtype=object)[:, None]
                != candidate_cities[None, :]
            ).astype(float)
            bed_distance = (
                np.abs(
                    batch["bed_count"].to_numpy(dtype=float)[:, None]
                    - candidate_beds[None, :]
                )
                / bed_scale
            )
            specialty_distance = (
                np.abs(
                    batch["specialty_count"].to_numpy(dtype=float)[:, None]
                    - candidate_specialties[None, :]
                )
                / specialty_scale
            )
            distances = (
                base_penalty
                + 0.25 * city_distance
                + 0.55 * bed_distance
                + 0.20 * specialty_distance
            )
            output.loc[batch_index] = distances.min(axis=1)
    return output.loc[synthetic.index].to_numpy(dtype=float)


def _nearest_provider_distance_legacy(row: pd.Series, reference: pd.DataFrame) -> float:
    """Reference implementation retained for diagnostic comparison tests."""
    candidates = reference[
        (reference["provider_type"] == str(row["provider_type"]))
        & (reference["prefecture"] == str(row["prefecture"]))
    ]
    base_penalty = 0.0
    if candidates.empty:
        candidates = reference[reference["provider_type"] == str(row["provider_type"])]
        base_penalty = 0.25
    if candidates.empty:
        candidates = reference
        base_penalty = 0.50
    bed_scale = max(float(candidates["bed_count"].max()), 100.0)
    specialty_scale = max(float(candidates["specialty_count"].max()), 5.0)
    distances = (
        base_penalty
        + 0.25 * candidates["city"].ne(str(row["city"])).astype(float)
        + 0.55
        * (candidates["bed_count"].astype(float) - float(row["bed_count"])).abs()
        / bed_scale
        + 0.20
        * (
            candidates["specialty_count"].astype(float) - float(row["specialty_count"])
        ).abs()
        / specialty_scale
    )
    return float(distances.min()) if len(distances) else 1.0


def _add_privacy_evidence_columns(
    report: pd.DataFrame,
    *,
    population_size: int,
    k_threshold: int,
    small_cell_threshold: int,
) -> pd.DataFrame:
    out = report.copy()
    if "evidence_class" not in out.columns:
        out["evidence_class"] = "privacy_release_governance"
    else:
        out["evidence_class"] = out["evidence_class"].fillna(
            "privacy_release_governance"
        )
    if "numerator" not in out.columns:
        out["numerator"] = out["value"]
    else:
        out["numerator"] = out["numerator"].where(
            out["numerator"].notna(), out["value"]
        )
    if "denominator" not in out.columns:
        out["denominator"] = pd.NA
    if "threshold" not in out.columns:
        out["threshold"] = ""
    out["threshold"] = out["threshold"].astype(object)
    out.loc[out["threshold"].isna(), "threshold"] = ""
    empty_threshold = out["threshold"].fillna("").astype(str).eq("")
    out.loc[out["metric"].eq("k_anonymity_min") & empty_threshold, "threshold"] = int(
        k_threshold
    )
    out.loc[
        out["metric"].eq("quasi_identifier_uniqueness") & empty_threshold,
        "threshold",
    ] = "warn>0.05"
    out.loc[
        out["metric"].astype(str).str.contains("small_cell") & empty_threshold,
        "threshold",
    ] = f"warn>0 cells;cell_size<{small_cell_threshold}"
    out.loc[
        out["metric"].isin(
            {"rare_combination_count", "claim_detailed_rare_combination_risk"}
        )
        & empty_threshold,
        "threshold",
    ] = "warn>0 singleton cells;cell_size=1"
    out.loc[
        out["metric"].isin(
            {"provider_reidentification_risk", "claim_rare_combination_risk"}
        )
        & empty_threshold,
        "threshold",
    ] = f"warn>0 cells;k<{k_threshold}"
    out.loc[
        out["metric"].eq("provider_source_linkage_not_assessed") & empty_threshold,
        "threshold",
    ] = "assessment_required"
    if "interpretation" not in out.columns:
        out["interpretation"] = ""
    out["interpretation"] = out["interpretation"].fillna("")
    empty = out["interpretation"].astype(str).eq("")
    out.loc[empty, "interpretation"] = out.loc[empty, "metric"].map(
        lambda metric: f"Quantitative privacy/release diagnostic: {metric}."
    )
    out["directly_targeted"] = False
    return out
