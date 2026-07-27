"""Build leakage-aware feature marts for V2 ML experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.features.graph_features import add_prior_graph_features
from japan_claims_anti_fraud.features.categorical_provenance import (
    assert_categorical_contract_passes,
    audit_categorical_values,
    load_categorical_policy,
    write_categorical_provenance_artifacts,
)
from japan_claims_anti_fraud.features.leakage_scanner import (
    BACKWARD_COMPATIBILITY_ALIASES,
    EXPLICIT_EXCLUDED_FEATURES,
    FRAUD_MUTABLE_COMPOSITE_FEATURES,
    FUTURE_DERIVED_FEATURES,
    LEGACY_PLACEHOLDER_FEATURES,
    RAW_DATE_COLUMNS,
    RAW_ID_COLUMNS,
    SIMULATOR_STATE_FEATURES,
    feature_columns,
    feature_variation_diagnostic,
)

CATEGORICAL_MISSING_SENTINEL = "__MISSING__"


@dataclass(frozen=True)
class FeatureMartConfig:
    claim_level_filename: str = "feature_mart_claim_level.csv"
    provider_level_filename: str = "feature_mart_provider_level.csv"
    patient_level_filename: str = "feature_mart_patient_level.csv"
    provider_label_filename: str = "provider_label_mart.csv"
    patient_label_filename: str = "patient_label_mart.csv"
    feature_lineage_filename: str = "feature_lineage.csv"
    categorical_policy_path: str = "configs/model_categorical_value_policy_v13.yaml"


class FeatureMartBuilder:
    def __init__(self, run_dir: str | Path, output_dir: str | Path | None = None, config: FeatureMartConfig | None = None) -> None:
        requested_run_dir = Path(run_dir)
        if requested_run_dir.name == "fraud_injected":
            self.generation_root = requested_run_dir.parent
            self.run_dir = requested_run_dir
        elif (requested_run_dir / "fraud_injected").exists():
            self.generation_root = requested_run_dir
            self.run_dir = requested_run_dir / "fraud_injected"
        else:
            self.generation_root = requested_run_dir
            self.run_dir = requested_run_dir
        self.output_dir = Path(output_dir) if output_dir else self.run_dir
        self.config = config or FeatureMartConfig()

    def build(self) -> dict[str, pd.DataFrame]:
        tables = self._load_tables()
        clean_tables = self._load_clean_tables()
        mutation_audit_path = self._optional_artifact_path(
            "fraud_mutation_audit.csv"
        )
        mutation_audit = (
            pd.read_csv(mutation_audit_path, low_memory=False)
            if mutation_audit_path is not None
            else pd.DataFrame()
        )
        remediation = restore_source_clinical_episode_semantics(
            tables,
            clean_tables,
            mutation_audit,
        )
        claim = build_claim_feature_mart(tables)
        provider = build_provider_feature_mart(claim)
        patient = build_patient_feature_mart(claim)
        provider_labels = build_provider_label_mart(claim)
        patient_labels = build_patient_label_mart(claim)
        lineage = build_feature_lineage(claim)
        policy_path = Path(self.config.categorical_policy_path)
        if not policy_path.is_absolute():
            policy_path = Path.cwd() / policy_path
        policy, policy_sha256 = load_categorical_policy(policy_path)
        if not clean_tables:
            if self.run_dir.name != "fraud_injected":
                clean_tables = {
                    name: frame.copy(deep=True) for name, frame in tables.items()
                }
            else:
                raise ValueError(
                    "Categorical provenance fails closed when a clean baseline "
                    "is unavailable for fraud-injected data."
                )
        clean_categorical = build_categorical_projection(clean_tables)
        injected_for_audit = claim.copy()
        injected_for_audit["_claim_id"] = injected_for_audit["claim_id"].astype(str)
        provenance, vocabulary, fraud_created, feature_contract = (
            audit_categorical_values(
                injected=injected_for_audit,
                clean=clean_categorical,
                mutation_audit=mutation_audit,
                final_model_features=get_model_feature_columns(claim),
                policy=policy,
                policy_sha256=policy_sha256,
                require_mutation_lineage=(
                    self.run_dir.name == "fraud_injected"
                ),
            )
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        claim.to_csv(self.output_dir / self.config.claim_level_filename, index=False, encoding="utf-8-sig")
        provider.to_csv(self.output_dir / self.config.provider_level_filename, index=False, encoding="utf-8-sig")
        patient.to_csv(self.output_dir / self.config.patient_level_filename, index=False, encoding="utf-8-sig")
        provider_labels.to_csv(self.output_dir / self.config.provider_label_filename, index=False, encoding="utf-8-sig")
        patient_labels.to_csv(self.output_dir / self.config.patient_label_filename, index=False, encoding="utf-8-sig")
        lineage.to_csv(self.output_dir / self.config.feature_lineage_filename, index=False, encoding="utf-8-sig")
        remediation.to_csv(
            self.output_dir / "episode_semantics_remediation_audit.csv",
            index=False,
            encoding="utf-8-sig",
        )
        remediation_summary = _episode_semantics_remediation_summary(
            remediation,
            raw_audit_path=(
                self.output_dir
                / "episode_semantics_remediation_audit.csv"
            ),
            mutation_audit_path=mutation_audit_path,
        )
        remediation_summary_path = (
            self.output_dir
            / "episode_semantics_remediation_summary.json"
        )
        remediation_summary_path.write_text(
            json.dumps(
                remediation_summary,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        feature_contract["episode_semantics_remediation"] = {
            "status": remediation_summary["status"],
            "target_or_evaluation_labels_used": False,
            "raw_private_audit_sha256": remediation_summary[
                "raw_private_audit_sha256"
            ],
            "public_summary_sha256": _sha256_file(
                remediation_summary_path
            ),
        }
        write_categorical_provenance_artifacts(
            self.output_dir,
            provenance=provenance,
            vocabulary=vocabulary,
            fraud_created=fraud_created,
            contract=feature_contract,
            feature_mart_path=(
                self.output_dir / self.config.claim_level_filename
            ),
        )
        assert_categorical_contract_passes(feature_contract)
        return {
            "claim": claim,
            "provider": provider,
            "patient": patient,
            "provider_labels": provider_labels,
            "patient_labels": patient_labels,
            "lineage": lineage,
            "categorical_provenance": provenance,
            "categorical_vocabulary": vocabulary,
            "fraud_created_model_values": fraud_created,
            "episode_semantics_remediation": remediation,
        }

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        return self._load_tables_from(self.run_dir)

    def _load_clean_tables(self) -> dict[str, pd.DataFrame]:
        candidates = [
            self.generation_root / "clean",
            self.generation_root,
        ]
        for candidate in candidates:
            if (candidate / "claims.csv").is_file() and candidate != self.run_dir:
                return self._load_tables_from(candidate)
        return {}

    @staticmethod
    def _load_tables_from(directory: Path) -> dict[str, pd.DataFrame]:
        tables = {}
        for name in [
            "patients", "providers", "provider_specialties", "episodes", "claims", "claim_diagnoses",
            "claim_procedures", "claim_drugs", "claim_dpc", "fraud_labels",
            "provider_patient_edges",
        ]:
            path = directory / f"{name}.csv"
            tables[name] = pd.read_csv(path) if path.exists() else pd.DataFrame()
        return tables

    def _load_optional_artifact(self, name: str) -> pd.DataFrame:
        path = self._optional_artifact_path(name)
        return (
            pd.read_csv(path, low_memory=False)
            if path is not None
            else pd.DataFrame()
        )

    def _optional_artifact_path(self, name: str) -> Path | None:
        for path in [
            self.run_dir / name,
            self.generation_root / name,
        ]:
            if path.is_file():
                return path
        return None


def restore_source_clinical_episode_semantics(
    injected_tables: dict[str, pd.DataFrame],
    clean_tables: dict[str, pd.DataFrame],
    mutation_audit: pd.DataFrame,
) -> pd.DataFrame:
    """Restore source clinical semantics for inserted episodes in memory.

    This makes hash-valid historical relational tables reusable without
    rewriting them. New v13 generation already preserves these values, so its
    audit rows report preservation rather than a repair.
    """

    columns = [
        "claim_id",
        "source_claim_id",
        "fraud_mechanism",
        "fraud_subtype",
        "injected_episode_id",
        "source_episode_id",
        "episode_type_before",
        "episode_type_after",
        "care_setting_before",
        "care_setting_after",
        "status",
    ]
    if not clean_tables:
        return pd.DataFrame(columns=columns)
    injected_claims = injected_tables.get("claims", pd.DataFrame())
    injected_episodes = injected_tables.get("episodes", pd.DataFrame())
    clean_claims = clean_tables.get("claims", pd.DataFrame())
    clean_episodes = clean_tables.get("episodes", pd.DataFrame())
    required_lineage_columns = {"claim_id", "source_claim_id"}
    if (
        mutation_audit.empty
        or not required_lineage_columns.issubset(mutation_audit.columns)
        or injected_claims.empty
        or injected_episodes.empty
        or clean_claims.empty
        or clean_episodes.empty
    ):
        return pd.DataFrame(columns=columns)

    target_claim_to_episode = (
        injected_claims.assign(_claim_id=injected_claims["claim_id"].astype(str))
        .drop_duplicates("_claim_id")
        .set_index("_claim_id")["episode_id"]
        .astype(str)
    )
    source_claim_to_episode = (
        clean_claims.assign(_claim_id=clean_claims["claim_id"].astype(str))
        .drop_duplicates("_claim_id")
        .set_index("_claim_id")["episode_id"]
        .astype(str)
    )
    clean_episode_ids = set(clean_episodes["episode_id"].astype(str))
    clean_episode_index = (
        clean_episodes.assign(_episode_id=clean_episodes["episode_id"].astype(str))
        .drop_duplicates("_episode_id")
        .set_index("_episode_id", drop=False)
    )
    injected_episode_index = {
        str(value): index
        for index, value in injected_episodes["episode_id"].astype(str).items()
    }
    semantic_fields = [
        "episode_type",
        "care_setting",
        "is_chronic",
        "is_surgical",
        "is_emergency",
    ]
    rows: list[dict[str, object]] = []
    work = mutation_audit.copy()
    work["_claim_id"] = work["claim_id"].fillna("").astype(str)
    work["_source_claim_id"] = work["source_claim_id"].fillna("").astype(str)
    work = work[
        work["_claim_id"].ne("")
        & work["_source_claim_id"].ne("")
        & work["_source_claim_id"].str.lower().ne("nan")
    ].drop_duplicates(["_claim_id", "_source_claim_id"])
    for lineage in work.to_dict(orient="records"):
        claim_id = str(lineage["_claim_id"])
        source_claim_id = str(lineage["_source_claim_id"])
        target_episode_id = str(target_claim_to_episode.get(claim_id, ""))
        source_episode_id = str(source_claim_to_episode.get(source_claim_id, ""))
        # Inserted claims that intentionally share an existing clean episode
        # (for example the relationship-ablation comparator) do not create a
        # new episode row and therefore require no episode repair.
        if not target_episode_id or target_episode_id in clean_episode_ids:
            continue
        if (
            target_episode_id not in injected_episode_index
            or source_episode_id not in clean_episode_index.index
        ):
            raise ValueError(
                "Inserted episode cannot be reconciled to its clean source "
                f"claim: claim_id={claim_id!r}, source_claim_id={source_claim_id!r}."
            )
        target_index = injected_episode_index[target_episode_id]
        source_episode = clean_episode_index.loc[source_episode_id]
        before_type = str(
            injected_episodes.at[target_index, "episode_type"]
            if "episode_type" in injected_episodes.columns
            else ""
        )
        before_setting = str(
            injected_episodes.at[target_index, "care_setting"]
            if "care_setting" in injected_episodes.columns
            else ""
        )
        changed = False
        for field in semantic_fields:
            if field in injected_episodes.columns and field in source_episode.index:
                source_value = source_episode[field]
                if str(injected_episodes.at[target_index, field]) != str(source_value):
                    injected_episodes.at[target_index, field] = source_value
                    changed = True
        rows.append(
            {
                "claim_id": claim_id,
                "source_claim_id": source_claim_id,
                "fraud_mechanism": str(
                    lineage.get(
                        "fraud_mechanism",
                        lineage.get("fraud_type", ""),
                    )
                ),
                "fraud_subtype": str(lineage.get("fraud_subtype", "")),
                "injected_episode_id": target_episode_id,
                "source_episode_id": source_episode_id,
                "episode_type_before": before_type,
                "episode_type_after": str(
                    injected_episodes.at[target_index, "episode_type"]
                ),
                "care_setting_before": before_setting,
                "care_setting_after": str(
                    injected_episodes.at[target_index, "care_setting"]
                ),
                "status": (
                    "RESTORED_SOURCE_CLINICAL_SEMANTICS"
                    if changed
                    else "PRESERVED_SOURCE_CLINICAL_SEMANTICS"
                ),
            }
        )
    injected_tables["episodes"] = injected_episodes
    return pd.DataFrame(rows, columns=columns)


def _episode_semantics_remediation_summary(
    remediation: pd.DataFrame,
    *,
    raw_audit_path: Path,
    mutation_audit_path: Path | None,
) -> dict[str, object]:
    """Build a public aggregate summary without row-level identifiers."""

    status_counts = (
        remediation["status"].fillna("").astype(str).value_counts().sort_index()
        if "status" in remediation.columns
        else pd.Series(dtype="int64")
    )
    mechanism_counts = (
        remediation["fraud_mechanism"]
        .fillna("")
        .astype(str)
        .loc[lambda values: values.str.strip().ne("")]
        .value_counts()
        .sort_index()
        if "fraud_mechanism" in remediation.columns
        else pd.Series(dtype="int64")
    )
    subtype_counts = (
        remediation["fraud_subtype"]
        .fillna("")
        .astype(str)
        .loc[lambda values: values.str.strip().ne("")]
        .value_counts()
        .sort_index()
        if "fraud_subtype" in remediation.columns
        else pd.Series(dtype="int64")
    )
    return {
        "schema_version": "episode-semantics-remediation-summary-v1",
        "status": "PASS",
        "source_lineage_artifact": "fraud_mutation_audit.csv",
        "source_lineage_sha256": (
            _sha256_file(mutation_audit_path)
            if mutation_audit_path is not None
            else None
        ),
        "target_or_evaluation_labels_used": False,
        "clinical_fields_reconciled": [
            "episode_type",
            "care_setting",
            "is_chronic",
            "is_surgical",
            "is_emergency",
        ],
        "row_count": int(len(remediation)),
        "status_counts": {
            str(key): int(value)
            for key, value in status_counts.items()
        },
        "fraud_mechanism_counts": {
            str(key): int(value)
            for key, value in mechanism_counts.items()
        },
        "fraud_subtype_counts": {
            str(key): int(value)
            for key, value in subtype_counts.items()
        },
        "raw_private_audit_filename": raw_audit_path.name,
        "raw_private_audit_sha256": _sha256_file(raw_audit_path),
        "row_level_identifiers_in_public_summary": False,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_categorical_projection(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build current-claim categorical values without historical numerics."""

    claims = tables.get("claims", pd.DataFrame()).copy()
    if claims.empty or "claim_id" not in claims.columns:
        raise ValueError("Clean categorical projection requires claims.csv.")
    required = {
        "claim_id",
        "patient_id",
        "provider_id",
        "episode_id",
        "care_setting",
        "claim_type",
    }
    missing = sorted(required - set(claims.columns))
    if missing:
        raise ValueError(
            f"Clean categorical projection is missing claim columns: {missing}"
        )
    out = claims[
        [
            "claim_id",
            "patient_id",
            "provider_id",
            "episode_id",
            "care_setting",
            "claim_type",
        ]
    ].copy()
    out["_claim_id"] = out["claim_id"].astype(str)
    out["provider_specialty"] = _map_provider_specialty(
        out,
        claims,
        tables.get("provider_specialties", pd.DataFrame()),
    )
    out["procedure_signature"] = _map_signature_by_claim(
        out,
        tables.get("claim_procedures", pd.DataFrame()),
        "procedure_code",
    )
    out["drug_signature"] = _map_signature_by_claim(
        out,
        tables.get("claim_drugs", pd.DataFrame()),
        "drug_code",
    )
    out["primary_diagnosis_group"] = _map_primary_diagnosis_group(
        out,
        claims,
        tables.get("claim_diagnoses", pd.DataFrame()),
    )
    out = out.merge(
        _patient_features(tables.get("patients", pd.DataFrame())),
        on="patient_id",
        how="left",
    )
    out = out.merge(
        _provider_features(tables.get("providers", pd.DataFrame())),
        on="provider_id",
        how="left",
    )
    out = out.merge(
        _episode_features(tables.get("episodes", pd.DataFrame())),
        on="episode_id",
        how="left",
    )
    for signature in ["procedure_signature", "drug_signature"]:
        out[signature] = (
            out[signature].fillna("").astype(str).replace("", "__NONE__")
        )
    keep = [
        "_claim_id",
        "care_setting",
        "claim_type",
        "provider_specialty",
        "procedure_signature",
        "drug_signature",
        "primary_diagnosis_group",
        "patient_sex",
        "patient_prefecture",
        "provider_type",
        "provider_prefecture",
        "episode_type",
    ]
    missing_projection = sorted(set(keep) - set(out.columns))
    if missing_projection:
        raise ValueError(
            "Clean categorical projection lacks required values: "
            f"{missing_projection}"
        )
    for column in set(keep) - {
        "_claim_id",
        "procedure_signature",
        "drug_signature",
    }:
        out[column] = (
            out[column]
            .fillna(CATEGORICAL_MISSING_SENTINEL)
            .astype(str)
            .replace("", CATEGORICAL_MISSING_SENTINEL)
        )
    return out[keep].copy()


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
    out["provider_specialty"] = _map_provider_specialty(
        out,
        claims,
        t.get("provider_specialties", pd.DataFrame()),
    )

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
    out["primary_diagnosis_group"] = _map_primary_diagnosis_group(out, claims, diagnoses)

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
    out = _add_dpc_features(out, dpc)
    out = _add_peer_zscores(out)
    out = _add_graph_features(out, t.get("provider_patient_edges", pd.DataFrame()))
    out = _attach_labels(out, t.get("fraud_labels", pd.DataFrame()))
    # Keep empty signatures non-matching during history construction, then use
    # an explicit text sentinel so CSV readers cannot infer numeric dtype from
    # numeric-looking procedure/drug codes plus blank cells.
    for signature_col in ["procedure_signature", "drug_signature"]:
        out[signature_col] = out[signature_col].fillna("").astype(str).replace("", "__NONE__")
    for categorical_col in [
        "care_setting",
        "claim_type",
        "provider_specialty",
        "primary_diagnosis_group",
        "patient_sex",
        "patient_prefecture",
        "provider_type",
        "provider_prefecture",
        "episode_type",
    ]:
        if categorical_col in out.columns:
            out[categorical_col] = (
                out[categorical_col]
                .fillna(CATEGORICAL_MISSING_SENTINEL)
                .astype(str)
                .replace("", CATEGORICAL_MISSING_SENTINEL)
            )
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
    """Build executable, column-by-column feature provenance for the exact mart."""

    rows: list[dict[str, object]] = []
    included = set(get_model_feature_columns(claim_mart, target_col=target_col))
    label_columns = {
        target_col,
        "is_fraud",
        "fraud_amount_yen",
        "fraud_amount_points",
        "fraud_type",
        "fraud_type_label",
        "fraud_subtype",
        "fraud_subtype_label",
    }
    for column in claim_mart.columns:
        spec = _lineage_spec(column)
        is_label = column in label_columns or any(token in column.lower() for token in ["fraud", "label", "mutation", "before_value", "after_value"])
        included_in_model = column in included
        diagnostic = feature_variation_diagnostic(claim_mart[column])
        excluded_reason = _feature_exclusion_reason(
            column,
            included_in_model=included_in_model,
            is_label=is_label,
            diagnostic=diagnostic,
        )
        rows.append(
            {
                "feature_name": column,
                "exact_definition": spec["exact_definition"],
                "source_tables": spec["source_tables"],
                "grouping_keys": spec["grouping_keys"],
                "time_window": spec["time_window"],
                "same_day_policy": spec["same_day_policy"],
                "prior_only_flag": bool(spec["prior_only_flag"]),
                "future_data_flag": column in FUTURE_DERIVED_FEATURES,
                "label_data_flag": bool(is_label),
                "missing_value_handling": spec["missing_value_handling"],
                "included_in_model": bool(included_in_model),
                "inclusion_status": "INCLUDED" if included_in_model else "EXCLUDED",
                "excluded_reason": excluded_reason,
                "unique_value_count": diagnostic["unique_value_count"],
                "dominant_value_fraction": diagnostic["dominant_value_fraction"],
                "constant_flag": diagnostic["constant_flag"],
                "near_constant_flag": diagnostic["near_constant_flag"],
                "constant_diagnostic": (
                    "CONSTANT" if diagnostic["constant_flag"] else "NEAR_CONSTANT" if diagnostic["near_constant_flag"] else "VARIABLE"
                ),
                "manuscript_name": spec["manuscript_name"],
                "feature_family": _feature_family(column),
                # Compatibility aliases retained for existing downstream readers.
                "as_of_safe": bool(included_in_model),
                "uses_future_data": column in FUTURE_DERIVED_FEATURES,
                "uses_label_data": bool(is_label),
                "description": spec["exact_definition"],
            }
        )
    return pd.DataFrame(rows)


def _feature_exclusion_reason(
    column: str,
    *,
    included_in_model: bool,
    is_label: bool,
    diagnostic: dict[str, object],
) -> str:
    if included_in_model:
        return ""
    if is_label:
        return "label_column"
    if column in RAW_ID_COLUMNS or column in RAW_DATE_COLUMNS or column in {"episode_start_date", "episode_end_date"}:
        return "raw_identifier_or_date"
    if column in FUTURE_DERIVED_FEATURES:
        return "future_derived_episode_attribute"
    if column in SIMULATOR_STATE_FEATURES:
        return "simulator_state"
    if column in FRAUD_MUTABLE_COMPOSITE_FEATURES:
        return "fraud_mutable_composite_category"
    if column in EXPLICIT_EXCLUDED_FEATURES:
        if column in BACKWARD_COMPATIBILITY_ALIASES:
            return "backward_compatibility_alias"
        if column in LEGACY_PLACEHOLDER_FEATURES:
            return "legacy_constant_or_label_history_placeholder"
    if bool(diagnostic["constant_flag"]):
        return "constant_feature"
    return "leakage_or_non_feature_policy"


def _map_count_by_claim(claims: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    if df.empty or "claim_id" not in df.columns:
        return pd.Series(0, index=claims.index)
    counts = df.groupby(df["claim_id"].astype(str)).size()
    return claims["claim_id"].astype(str).map(counts).fillna(0).astype(int)


def _map_signature_by_claim(claims: pd.DataFrame, df: pd.DataFrame, code_col: str) -> pd.Series:
    if df.empty or "claim_id" not in df.columns or code_col not in df.columns:
        return pd.Series("", index=claims.index, dtype=str)
    signature = (
        df.assign(_claim_id=df["claim_id"].astype(str), _code=df[code_col].fillna("").astype(str))
        .query("_code != ''")
        .sort_values(["_claim_id", "_code"], kind="mergesort")
        .groupby("_claim_id", sort=False)["_code"]
        .agg("|".join)
    )
    return claims["claim_id"].astype(str).map(signature).fillna("")


def _map_primary_diagnosis_group(
    claims_out: pd.DataFrame,
    claims: pd.DataFrame,
    diagnoses: pd.DataFrame,
) -> pd.Series:
    """Map each claim to its primary ICD chapter (or a documented fallback)."""

    mapped = pd.Series("", index=claims_out.index, dtype=str)
    if not diagnoses.empty and "claim_id" in diagnoses.columns:
        primary = diagnoses.copy()
        if "diagnosis_role" in primary.columns:
            primary = primary[primary["diagnosis_role"].fillna("").astype(str).str.upper().eq("PRIMARY")]
        if "icd_chapter" in primary.columns:
            group = primary["icd_chapter"].fillna("").astype(str)
        elif "icd10_code" in primary.columns:
            group = primary["icd10_code"].fillna("").astype(str).str.strip().str[:1].str.upper()
        else:
            group = pd.Series("", index=primary.index, dtype=str)
        lookup = (
            primary.assign(_claim_id=primary["claim_id"].astype(str), _diagnosis_group=group)
            .loc[lambda frame: frame["_diagnosis_group"].ne("")]
            .drop_duplicates("_claim_id", keep="first")
            .set_index("_claim_id")["_diagnosis_group"]
        )
        mapped = claims_out["claim_id"].astype(str).map(lookup).fillna("")
    fallback = claims.get("primary_diagnosis_code", pd.Series("", index=claims.index)).fillna("").astype(str)
    # Legacy datasets may not contain ICD chapter metadata.  Preserve an
    # explicit exact-code peer rather than silently substituting episode type.
    return mapped.where(mapped.ne(""), fallback).fillna("").astype(str)


def _map_provider_specialty(
    claims_out: pd.DataFrame,
    claims: pd.DataFrame,
    provider_specialties: pd.DataFrame,
) -> pd.Series:
    """Use the claim's care-delivery specialty with a primary-specialty fallback."""

    selected = (
        claims.get("selected_specialty", pd.Series("", index=claims.index))
        .fillna("")
        .astype(str)
        .str.strip()
    )
    if provider_specialties.empty or not {"provider_id", "specialty"}.issubset(provider_specialties.columns):
        return selected
    specialties = provider_specialties.copy()
    specialties["_provider_id"] = specialties["provider_id"].astype(str)
    specialties["_specialty"] = specialties["specialty"].fillna("").astype(str).str.strip()
    specialties = specialties[specialties["_specialty"].ne("")].copy()
    if specialties.empty:
        return selected
    specialties["_rank"] = (
        pd.to_numeric(specialties["specialty_rank"], errors="coerce").fillna(np.inf)
        if "specialty_rank" in specialties.columns
        else 0
    )
    primary = (
        specialties.sort_values(["_provider_id", "_rank", "_specialty"], kind="mergesort")
        .drop_duplicates("_provider_id", keep="first")
        .set_index("_provider_id")["_specialty"]
    )
    fallback = claims_out["provider_id"].astype(str).map(primary).fillna("")
    return selected.where(selected.ne(""), fallback).fillna("").astype(str)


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
    out["days_since_same_provider"] = _days_since_previous(out, ["patient_id", "provider_id"])
    out["same_provider_previous_claims"] = _prior_count_all_time(out, ["patient_id", "provider_id"])
    out["same_procedure_last_14d"] = _past_same_signature(out, "patient_id", "procedure_signature", 14)
    out["same_drug_last_30d"] = _past_same_signature(out, "patient_id", "drug_signature", 30)
    out["days_since_same_procedure"] = _days_since_same_signature(out, "patient_id", "procedure_signature")
    out["patient_unique_providers_90d"] = _past_nunique(out, "patient_id", "provider_id", 90)
    out["patient_total_points_90d"] = _past_sum(out, "patient_id", "claim_total_points", 90)
    out["provider_unique_patients_90d"] = _past_nunique(out, "provider_id", "patient_id", 90)
    out["provider_avg_claim_points_90d"] = _past_mean(out, "provider_id", "claim_total_points", 90)
    out["rolling_provider_avg_points"] = out["provider_avg_claim_points_90d"]
    out["rolling_patient_avg_points"] = _prior_expanding_mean(out, "patient_id", "claim_total_points")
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


def _days_since_previous(df: pd.DataFrame, group_col: str | list[str]) -> pd.Series:
    """Days since the latest date in the group, excluding the current day."""

    values = pd.Series(9999, index=df.index, dtype=int)
    for _, group in _chronological_groups(df, group_col):
        previous_date: pd.Timestamp | None = None
        for claim_date, same_day in group.groupby("claim_date", sort=True, dropna=False):
            if previous_date is not None and pd.notna(claim_date):
                values.loc[same_day.index] = max(int((pd.Timestamp(claim_date) - previous_date).days), 0)
            if pd.notna(claim_date):
                previous_date = pd.Timestamp(claim_date)
    return values


def _prior_count_all_time(df: pd.DataFrame, group_cols: str | list[str]) -> pd.Series:
    """Count group rows from dates strictly before each claim date."""

    result = pd.Series(0, index=df.index, dtype=int)
    for _, group in _chronological_groups(df, group_cols):
        prior_count = 0
        for _, same_day in group.groupby("claim_date", sort=True, dropna=False):
            result.loc[same_day.index] = prior_count
            prior_count += len(same_day)
    return result


def _days_since_same_signature(
    df: pd.DataFrame,
    group_col: str,
    signature_col: str,
) -> pd.Series:
    """Days since a matching signature for the patient, using prior days only."""

    result = pd.Series(9999, index=df.index, dtype=int)
    if signature_col not in df.columns:
        return result
    for _, group in _chronological_groups(df, group_col):
        latest_date: dict[str, pd.Timestamp] = {}
        for claim_date, same_day in group.groupby("claim_date", sort=True, dropna=False):
            current_date = pd.Timestamp(claim_date) if pd.notna(claim_date) else None
            signatures = same_day[signature_col].fillna("").astype(str)
            if current_date is not None:
                for idx, signature in signatures.items():
                    previous = latest_date.get(signature) if signature else None
                    if previous is not None:
                        result.loc[idx] = max(int((current_date - previous).days), 0)
                for signature in signatures.unique():
                    if signature:
                        latest_date[signature] = current_date
    return result


def _add_peer_zscores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for group_col, new_col in [
        ("provider_id", "claim_amount_zscore_by_provider"),
        ("provider_specialty", "claim_amount_zscore_by_specialty"),
        ("primary_diagnosis_group", "claim_amount_zscore_by_diagnosis"),
    ]:
        if group_col in out.columns:
            valid_peer = out[group_col].fillna("").astype(str).ne("")
            out[new_col] = _prior_zscore(out, group_col, "claim_total_points", eligible=valid_peer)
        else:
            out[new_col] = 0.0
    out["specialty_peer_zscore_total_points_prior"] = out["claim_amount_zscore_by_specialty"]
    # Ambiguous legacy alias retained for readers that expect the old schema.
    out["provider_peer_zscore_total_points"] = out["specialty_peer_zscore_total_points_prior"]
    out["provider_peer_zscore_procedure_count"] = _prior_zscore(out, "provider_id", "procedure_count") if "provider_id" in out.columns else 0.0
    has_dpc = out["has_dpc"] if "has_dpc" in out.columns else pd.Series(0, index=out.index)
    dpc_eligible = pd.to_numeric(has_dpc, errors="coerce").fillna(0).astype(int).eq(1)
    if "dpc_mdc" in out.columns:
        dpc_eligible &= out["dpc_mdc"].notna() & out["dpc_mdc"].astype(str).str.strip().ne("")
    if {"dpc_mdc", "dpc_los"}.issubset(out.columns):
        los_eligible = dpc_eligible & pd.to_numeric(out["dpc_los"], errors="coerce").notna()
        out["dpc_los_peer_zscore"] = _prior_zscore(out, "dpc_mdc", "dpc_los", eligible=los_eligible)
    else:
        out["dpc_los_peer_zscore"] = 0.0
    if {"dpc_mdc", "dpc_total_points"}.issubset(out.columns):
        points_eligible = dpc_eligible & pd.to_numeric(out["dpc_total_points"], errors="coerce").notna()
        out["dpc_points_peer_zscore"] = _prior_zscore(
            out,
            "dpc_mdc",
            "dpc_total_points",
            eligible=points_eligible,
        )
    else:
        out["dpc_points_peer_zscore"] = 0.0
    # Legacy compatibility aliases. Their names imply unavailable adjudicated
    # history or an unbuilt days-supply aggregate, so leakage_scanner excludes
    # them from every model matrix.
    out["provider_peer_zscore_drug_days_supply"] = 0.0
    out["provider_dpc_upcoding_rate_prior"] = 0.0
    out["provider_duplicate_near_match_rate_prior"] = 0.0
    out["provider_month_end_billing_ratio"] = (
        _prior_expanding_mean(out, "provider_id", "month_end_flag")
    )
    return out


def _prior_zscore(
    df: pd.DataFrame,
    group_col: str | list[str],
    value_col: str,
    *,
    eligible: pd.Series | None = None,
) -> pd.Series:
    """Population z-score against rows from dates strictly before each row."""

    result = pd.Series(0.0, index=df.index, dtype=float)
    eligible_mask = (
        pd.Series(True, index=df.index)
        if eligible is None
        else pd.Series(eligible).reindex(df.index).fillna(False).astype(bool)
    )
    work = df.loc[eligible_mask].copy()
    if work.empty:
        return result
    for _, group in _chronological_groups(work, group_col):
        prior_count = 0
        prior_sum = 0.0
        prior_sum_sq = 0.0
        for _, same_day in group.groupby("claim_date", sort=True, dropna=False):
            current = pd.to_numeric(same_day[value_col], errors="coerce").fillna(0.0).astype(float)
            if prior_count > 0:
                prior_mean = prior_sum / prior_count
                prior_variance = max(prior_sum_sq / prior_count - prior_mean * prior_mean, 0.0)
                if prior_variance > 1e-12:
                    result.loc[same_day.index] = (current - prior_mean) / np.sqrt(prior_variance)
            prior_count += len(current)
            prior_sum += float(current.sum())
            prior_sum_sq += float(np.square(current.to_numpy(dtype=float)).sum())
    return result


def _prior_expanding_mean(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    result = pd.Series(0.0, index=df.index, dtype=float)
    for _, group in _chronological_groups(df, group_col):
        prior_count = 0
        prior_sum = 0.0
        for _, same_day in group.groupby("claim_date", sort=True, dropna=False):
            current = pd.to_numeric(same_day[value_col], errors="coerce").fillna(0.0).astype(float)
            if prior_count:
                result.loc[same_day.index] = prior_sum / prior_count
            prior_count += len(current)
            prior_sum += float(current.sum())
    return result


def _chronological_groups(df: pd.DataFrame, group_col: str | list[str]):
    group_cols = [group_col] if isinstance(group_col, str) else list(group_col)
    sort_cols = [*group_cols, "claim_date"]
    if "claim_id" in df.columns:
        sort_cols.append("claim_id")
    work = df.sort_values(sort_cols, kind="mergesort")
    grouper: str | list[str] = group_cols[0] if len(group_cols) == 1 else group_cols
    return work.groupby(grouper, sort=False, dropna=False)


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
    output_columns = [
        "dpc_mdc", "dpc_base_points", "dpc_total_points", "dpc_period", "dpc_los",
        "dpc_severity_flag", "dpc_comorbidity_flag", "dpc_surgery_flag",
    ]
    if dpc.empty:
        for col in output_columns:
            out[col] = 0
        return out
    cols = {
        "mdc_code": "dpc_mdc",
        "base_points": "dpc_base_points",
        "total_dpc_points": "dpc_total_points",
        "dpc_period": "dpc_period",
        "length_of_stay": "dpc_los",
        "severity_flag": "dpc_severity_flag",
        "comorbidity_flag": "dpc_comorbidity_flag",
        "surgery_flag": "dpc_surgery_flag",
    }
    dpc_small = (
        dpc[["claim_id"] + [c for c in cols if c in dpc.columns]]
        .drop_duplicates("claim_id", keep="first")
        .rename(columns=cols)
    )
    out = out.merge(dpc_small, on="claim_id", how="left")
    # Preserve a stable mart schema when an older claim_dpc file omits one of
    # the optional severity or point components.  Any resulting constant is
    # diagnosed and excluded by the model-feature policy.
    for column in output_columns:
        if column not in out.columns:
            out[column] = 0
    return out


def _attach_labels(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_fraud"] = 0
    out["fraud_amount_yen"] = 0.0
    out["fraud_type_label"] = ""
    out["fraud_subtype_label"] = ""
    if labels.empty:
        return out
    required_label_columns = {"claim_id", "fraud_amount_yen", "fraud_type", "fraud_subtype"}
    missing_label_columns = sorted(required_label_columns - set(labels.columns))
    if missing_label_columns:
        raise ValueError(f"Fraud labels are missing required evaluation metadata: {missing_label_columns}")
    normalized_subtypes = labels["fraud_subtype"].fillna("").astype(str).str.strip()
    blank_subtypes = int(normalized_subtypes.eq("").sum())
    if blank_subtypes:
        raise ValueError(
            "Fraud labels require a non-blank fraud_subtype for every label row; "
            f"blank rows: {blank_subtypes}"
        )

    def _joined_distinct(values: pd.Series) -> str:
        return "|".join(
            sorted(
                {
                    text
                    for value in values
                    if pd.notna(value) and (text := str(value).strip())
                }
            )
        )

    aggregations: dict[str, tuple[str, object]] = {
        "is_fraud": ("claim_id", "size"),
        "fraud_amount_yen": ("fraud_amount_yen", "sum"),
        "fraud_type_label": ("fraud_type", _joined_distinct),
    }
    aggregations["fraud_subtype_label"] = ("fraud_subtype", _joined_distinct)
    agg = labels.groupby(labels["claim_id"].astype(str)).agg(**aggregations)
    out["is_fraud"] = out["claim_id"].astype(str).map(agg["is_fraud"]).fillna(0).clip(0, 1).astype(int)
    out["fraud_amount_yen"] = out["claim_id"].astype(str).map(agg["fraud_amount_yen"]).fillna(0.0)
    out["fraud_type_label"] = out["claim_id"].astype(str).map(agg["fraud_type_label"]).fillna("")
    out["fraud_subtype_label"] = (
        out["claim_id"].astype(str).map(agg["fraud_subtype_label"]).fillna("")
    )
    return out


_PRIOR_DAY_POLICY = (
    "All claims dated t use state from claim_date < t; claims on t are batch-added only after every claim on t is scored."
)
_STATIC_POLICY = "Not applicable: uses only the current claim or a static dimension joined to that claim."
_GRAPH_SNAPSHOT_POLICY = (
    "All claims dated t use a deterministic projected-graph snapshot built before t; same-day claims never update one another."
)


def _lineage_spec(feature_name: str) -> dict[str, object]:
    source_tables = _source_tables_for_feature(feature_name)
    spec: dict[str, object] = {
        "exact_definition": (
            f"Current-claim value `{feature_name}` copied or deterministically derived from {source_tables}; "
            "no other claim dates are aggregated."
        ),
        "source_tables": source_tables,
        "grouping_keys": "claim_id",
        "time_window": "current claim only",
        "same_day_policy": _STATIC_POLICY,
        "prior_only_flag": False,
        "missing_value_handling": "Missing numeric values are filled with 0; missing categorical values use an empty value before final mart fill.",
        "manuscript_name": feature_name,
    }
    spec.update(_current_feature_spec(feature_name))
    overrides: dict[str, dict[str, object]] = {
        "procedure_signature": {
            "exact_definition": "Lexicographically sorted multiset of all procedure_code values on the current claim, joined with `|`; no truncation.",
            "grouping_keys": "claim_id",
            "missing_value_handling": "No procedure rows or codes use `__NONE__` after prior-history computation.",
        },
        "drug_signature": {
            "exact_definition": "Lexicographically sorted multiset of all drug_code values on the current claim, joined with `|`; no truncation.",
            "grouping_keys": "claim_id",
            "missing_value_handling": "No drug rows or codes use `__NONE__` after prior-history computation.",
        },
        "primary_diagnosis_group": {
            "exact_definition": "ICD chapter on the PRIMARY claim_diagnoses row; exact claims.primary_diagnosis_code is the documented legacy fallback when chapter metadata are unavailable.",
            "source_tables": "claim_diagnoses,claims",
            "grouping_keys": "claim_id, diagnosis_role=PRIMARY",
            "missing_value_handling": "Falls back to primary_diagnosis_code, then empty string.",
        },
        "provider_specialty": {
            "exact_definition": "Care-delivery specialty from claims.selected_specialty, not provider type; the provider's lowest-rank provider_specialties specialty is the fallback when the claim value is missing.",
            "source_tables": "claims,provider_specialties",
            "grouping_keys": "claim_id",
            "missing_value_handling": "Missing selected_specialty is an empty string.",
        },
        "episode_day_index": {
            "exact_definition": "Backward-compatible alias of days_since_episode_start for the current claim.",
            "source_tables": "episodes,claims",
            "grouping_keys": "episode_id",
            "time_window": "current claim relative to episode start",
            "missing_value_handling": "0 when episode start or claim date is missing; explicitly excluded from model input.",
        },
        "seasonality_month": {
            "exact_definition": "Backward-compatible alias of claim_month.",
            "source_tables": "claims",
            "grouping_keys": "claim_id",
            "time_window": "current claim month",
            "missing_value_handling": "Uses the normalized current claim month; explicitly excluded from model input.",
        },
        "days_since_previous_claim": {
            "exact_definition": "Calendar days since the patient's latest claim on a strictly earlier claim date.",
            "grouping_keys": "patient_id",
            "time_window": "all prior dates",
            "missing_value_handling": "9999 denotes no prior dated claim.",
        },
        "days_since_same_provider": {
            "exact_definition": "Calendar days since the same patient's latest claim with the same provider on a strictly earlier claim date.",
            "grouping_keys": "patient_id, provider_id",
            "time_window": "all prior dates",
            "missing_value_handling": "9999 denotes no prior dated patient-provider claim.",
        },
        "same_provider_previous_claims": {
            "exact_definition": "Count of claims for the same patient-provider pair on strictly earlier claim dates.",
            "grouping_keys": "patient_id, provider_id",
            "time_window": "all prior dates",
            "missing_value_handling": "0 denotes no prior patient-provider claim.",
        },
        "days_since_same_procedure": {
            "exact_definition": "Calendar days since the patient's latest strictly earlier claim with the identical complete procedure_signature.",
            "grouping_keys": "patient_id, procedure_signature",
            "time_window": "all prior dates",
            "missing_value_handling": "9999 denotes no prior matching non-empty signature.",
        },
        "rolling_patient_avg_points": {
            "exact_definition": "Mean claim_total_points over all claims for the patient on strictly earlier dates.",
            "grouping_keys": "patient_id",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior claim exists.",
        },
        "provider_month_end_billing_ratio": {
            "exact_definition": "Mean month_end_flag for the provider over claims on strictly earlier dates.",
            "source_tables": "claims",
            "grouping_keys": "provider_id",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior provider claim exists.",
        },
        "claim_amount_zscore_by_provider": {
            "exact_definition": "Population z-score of current claim_total_points against the provider's claims on strictly earlier dates.",
            "grouping_keys": "provider_id",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior peer rows or prior variance is zero.",
        },
        "claim_amount_zscore_by_specialty": {
            "exact_definition": "Population z-score of current claim_total_points against claims with the same provider_specialty on strictly earlier dates.",
            "source_tables": "claims,provider_specialties",
            "grouping_keys": "provider_specialty",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior peer rows or prior variance is zero.",
        },
        "claim_amount_zscore_by_diagnosis": {
            "exact_definition": "Population z-score of current claim_total_points against claims with the same primary_diagnosis_group on strictly earlier dates.",
            "grouping_keys": "primary_diagnosis_group",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior peer rows or prior variance is zero.",
        },
        "provider_peer_zscore_total_points": {
            "exact_definition": "Deprecated ambiguous alias of specialty_peer_zscore_total_points_prior; retained only for backward-compatible reading.",
            "source_tables": "claims,provider_specialties",
            "grouping_keys": "provider_specialty",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior peer rows or prior variance is zero; explicitly excluded from model input.",
        },
        "specialty_peer_zscore_total_points_prior": {
            "exact_definition": "Alias of claim_amount_zscore_by_specialty with an explicit prior specialty-peer name.",
            "source_tables": "claims,provider_specialties",
            "grouping_keys": "provider_specialty",
            "time_window": "all prior dates",
            "missing_value_handling": "0 when no prior peer rows or prior variance is zero.",
        },
        "dpc_los_peer_zscore": {
            "exact_definition": "Population z-score of current DPC length of stay against DPC claims in the same MDC on strictly earlier dates.",
            "grouping_keys": "dpc_mdc; has_dpc=1",
            "time_window": "all prior DPC dates",
            "missing_value_handling": "0 for non-DPC claims, no prior peers, or zero prior variance.",
        },
        "dpc_points_peer_zscore": {
            "exact_definition": "Population z-score of current total_dpc_points against DPC claims in the same MDC on strictly earlier dates.",
            "grouping_keys": "dpc_mdc; has_dpc=1",
            "time_window": "all prior DPC dates",
            "missing_value_handling": "0 for non-DPC claims, no prior peers, or zero prior variance.",
        },
        "provider_peer_zscore_drug_days_supply": {
            "exact_definition": "Deprecated compatibility placeholder; no drug-days-supply aggregate is constructed.",
            "source_tables": "none (not constructed)",
            "grouping_keys": "none",
            "time_window": "none",
            "missing_value_handling": "Always 0 and explicitly excluded from model input.",
        },
        "provider_dpc_upcoding_rate_prior": {
            "exact_definition": "Deprecated compatibility placeholder; adjudicated prior upcoding labels are unavailable and label-derived history is prohibited.",
            "source_tables": "none (not constructed)",
            "grouping_keys": "none",
            "time_window": "none",
            "missing_value_handling": "Always 0 and explicitly excluded from model input.",
        },
        "provider_duplicate_near_match_rate_prior": {
            "exact_definition": "Deprecated compatibility placeholder; adjudicated prior duplicate labels are unavailable and label-derived history is prohibited.",
            "source_tables": "none (not constructed)",
            "grouping_keys": "none",
            "time_window": "none",
            "missing_value_handling": "Always 0 and explicitly excluded from model input.",
        },
        "shared_patient_count_with_peer_providers_prior": {
            "exact_definition": "Deprecated ambiguous alias of max_shared_patient_edge_weight_prior; retained only for backward-compatible reading.",
            "grouping_keys": "projected provider edge",
            "time_window": "all strictly prior dates",
            "missing_value_handling": "0 when the provider has no projected neighbor; explicitly excluded from model input.",
        },
        "patient_provider_distance_proxy": {
            "exact_definition": "Static distance_proxy attached to the current patient-provider pair from provider_patient_edges; it is not a graph-distance algorithm.",
            "source_tables": "provider_patient_edges",
            "grouping_keys": "patient_id, provider_id",
            "time_window": "static pair attribute",
            "missing_value_handling": "0 when the pair has no distance_proxy entry.",
        },
    }
    if feature_name in overrides:
        spec.update(overrides[feature_name])

    window_definitions = {
        "claims_last_7d": ("patient_id", 7, "Count of the patient's claims"),
        "claims_last_30d": ("patient_id", 30, "Count of the patient's claims"),
        "claims_last_90d": ("patient_id", 90, "Count of the patient's claims"),
        "patient_claim_count_30d": ("patient_id", 30, "Count of the patient's claims"),
        "patient_claim_count_90d": ("patient_id", 90, "Count of the patient's claims"),
        "provider_claim_count_30d": ("provider_id", 30, "Count of the provider's claims"),
        "provider_claim_count_90d": ("provider_id", 90, "Count of the provider's claims"),
        "patient_unique_providers_90d": ("patient_id", 90, "Distinct providers used by the patient"),
        "patient_total_points_90d": ("patient_id", 90, "Sum of claim_total_points for the patient"),
        "provider_unique_patients_90d": ("provider_id", 90, "Distinct patients seen by the provider"),
        "provider_avg_claim_points_90d": ("provider_id", 90, "Mean claim_total_points for the provider"),
        "rolling_provider_avg_points": ("provider_id", 90, "Mean claim_total_points for the provider"),
        "same_procedure_last_14d": ("patient_id, procedure_signature", 14, "Prior matching procedure-signature claim count"),
        "same_drug_last_30d": ("patient_id, drug_signature", 30, "Prior matching drug-signature claim count"),
    }
    if feature_name in window_definitions:
        keys, days, definition = window_definitions[feature_name]
        window_source = (
            "claim_procedures,claims" if "procedure" in feature_name
            else "claim_drugs,claims" if "drug" in feature_name
            else "claims"
        )
        spec.update(
            {
                "exact_definition": f"{definition} in [t-{days} days, t), excluding every claim dated t.",
                "source_tables": window_source,
                "grouping_keys": keys,
                "time_window": f"[t-{days} calendar days, t)",
                "missing_value_handling": "0 when the prior window is empty.",
            }
        )

    temporal = feature_name in overrides and feature_name in {
        "days_since_previous_claim", "days_since_same_provider", "same_provider_previous_claims",
        "days_since_same_procedure", "rolling_patient_avg_points", "provider_month_end_billing_ratio",
        "claim_amount_zscore_by_provider", "claim_amount_zscore_by_specialty",
        "claim_amount_zscore_by_diagnosis", "provider_peer_zscore_total_points",
        "specialty_peer_zscore_total_points_prior",
        "dpc_los_peer_zscore", "dpc_points_peer_zscore",
    }
    temporal = temporal or feature_name in window_definitions or feature_name == "provider_peer_zscore_procedure_count"
    if feature_name == "provider_peer_zscore_procedure_count":
        spec.update(
            {
                "exact_definition": "Population z-score of current procedure_count against the provider's claims on strictly earlier dates.",
                "source_tables": "claim_procedures,claims",
                "grouping_keys": "provider_id",
                "time_window": "all prior dates",
                "missing_value_handling": "0 when no prior rows or prior variance is zero.",
            }
        )
    if temporal:
        spec["same_day_policy"] = _PRIOR_DAY_POLICY
        spec["prior_only_flag"] = True

    graph_prior = feature_name in {
        "provider_degree_prior", "patient_degree_prior", "weighted_provider_degree_prior",
        "provider_pagerank_prior", "provider_betweenness_prior", "provider_clustering_projected_prior",
        "max_shared_patient_edge_weight_prior", "shared_patient_count_with_peer_providers_prior", "provider_community_id_prior",
        "community_density_prior", "suspicious_bridge_score_prior", "patient_provider_edge_age_days",
        "patient_provider_repeat_count_prior", "patient_provider_visit_count_prior",
        "patient_provider_continuity_score", "provider_patient_degree",
        "max_projected_edge_weight_per_provider_degree_prior",
        "provider_graph_degree", "provider_graph_betweenness", "provider_graph_clustering_coefficient",
        "provider_collusion_score", "provider_community_id",
    }
    if graph_prior:
        spec.update(
            {
                "source_tables": "claims",
                "grouping_keys": "temporal bipartite patient_id-provider_id graph and projected provider graph",
                "time_window": "all prior dates; PageRank/betweenness/clustering/component values use lagged monthly snapshots",
                "same_day_policy": _GRAPH_SNAPSHOT_POLICY,
                "prior_only_flag": True,
                "missing_value_handling": "0 for absent counts/scores; -1 for a provider absent from the latest component snapshot.",
            }
        )
    graph_definitions = {
        "provider_degree_prior": "Bipartite provider degree: number of distinct patients linked to the provider on strictly earlier dates.",
        "patient_degree_prior": "Bipartite patient degree: number of distinct providers linked to the patient on strictly earlier dates.",
        "weighted_provider_degree_prior": "Claim-count-weighted bipartite provider degree on strictly earlier dates.",
        "provider_pagerank_prior": "Weighted PageRank from 50 power iterations with damping 0.85 on the lagged projected provider graph, with shared-patient counts as edge weights.",
        "provider_betweenness_prior": "Normalized unweighted Brandes shortest-path betweenness on the lagged projected provider graph; 64 deterministic source pivots are used above 64 nodes.",
        "provider_clustering_projected_prior": "Unweighted local clustering coefficient on the lagged projected provider graph.",
        "provider_community_id_prior": "Deterministic connected-component identifier on the lagged projected provider graph.",
        "community_density_prior": "Undirected edge density of the provider's connected component on the lagged projected graph.",
        "max_shared_patient_edge_weight_prior": "Maximum shared-patient edge weight from the provider to any projected-graph peer on strictly earlier dates.",
        "patient_provider_edge_age_days": "Calendar age in days of the patient-provider edge from its first strictly earlier claim.",
        "patient_provider_repeat_count_prior": "Number of claims for the patient-provider edge on strictly earlier dates.",
        "patient_provider_visit_count_prior": "Alias of patient_provider_repeat_count_prior.",
        "patient_provider_continuity_score": "Prior patient-provider claim count divided by all prior claims for the patient.",
        "provider_patient_degree": "Alias of the prior bipartite provider degree (distinct prior patients).",
        "max_projected_edge_weight_per_provider_degree_prior": (
            "Maximum projected-provider edge weight divided by prior bipartite "
            "provider degree."
        ),
        "provider_graph_degree": "Projected-provider degree on the lagged projected graph.",
        "provider_graph_betweenness": "Alias of provider_betweenness_prior using the actual graph algorithm.",
        "provider_graph_clustering_coefficient": "Alias of provider_clustering_projected_prior using the actual graph algorithm.",
        "provider_community_id": "Alias of provider_community_id_prior using deterministic connected components.",
        "suspicious_bridge_score_prior": "Documented bridge heuristic: betweenness × (1-clustering) × log1p(max shared-patient weight + bipartite provider degree).",
        "provider_collusion_score": "Alias of suspicious_bridge_score_prior; a heuristic score, not a graph algorithm or fraud label.",
    }
    if feature_name in graph_definitions:
        spec["exact_definition"] = graph_definitions[feature_name]
    manuscript_aliases = {
        "seasonality_month": "claim_month",
        "episode_day_index": "days_since_episode_start",
        "patient_claim_count_30d": "claims_last_30d",
        "patient_claim_count_90d": "claims_last_90d",
        "rolling_provider_avg_points": "provider_avg_claim_points_90d",
        "provider_peer_zscore_total_points": "specialty_peer_zscore_total_points_prior",
        "shared_patient_count_with_peer_providers_prior": "max_shared_patient_edge_weight_prior",
        "patient_provider_visit_count_prior": "patient_provider_repeat_count_prior",
        "provider_patient_degree": "provider_degree_prior",
        "provider_graph_betweenness": "provider_betweenness_prior",
        "provider_graph_clustering_coefficient": "provider_clustering_projected_prior",
        "provider_collusion_score": "suspicious_bridge_score_prior",
        "provider_community_id": "provider_community_id_prior",
    }
    if feature_name in manuscript_aliases:
        spec["manuscript_name"] = manuscript_aliases[feature_name]
    return spec


def _current_feature_spec(feature_name: str) -> dict[str, object]:
    """Return exact lineage for non-historical mart columns."""

    definitions: dict[str, tuple[str, str, str, str]] = {
        "claim_id": (
            "Claim primary key copied from claims.claim_id; excluded from model input.",
            "claims", "claim_id", "No imputation is applied.",
        ),
        "patient_id": (
            "Patient foreign key copied from claims.patient_id; excluded from model input.",
            "claims", "claim_id", "No imputation is applied.",
        ),
        "provider_id": (
            "Provider foreign key copied from claims.provider_id; excluded from model input.",
            "claims", "claim_id", "No imputation is applied.",
        ),
        "episode_id": (
            "Episode foreign key copied from claims.episode_id; excluded from model input.",
            "claims", "claim_id", "No imputation is applied.",
        ),
        "claim_date": (
            "Current claim date normalized to YYYY-MM-DD; retained for splitting and excluded from model input.",
            "claims", "claim_id", "Unparseable dates remain missing before CSV serialization.",
        ),
        "care_setting": (
            "Care setting copied from claims.care_setting for the current claim.",
            "claims", "claim_id", "Missing values are filled with 0 in the final mart.",
        ),
        "claim_type": (
            "Claim type copied from claims.claim_type for the current claim.",
            "claims", "claim_id", "Missing values are filled with 0 in the final mart.",
        ),
        "claim_total_points": (
            "Numeric claims.total_points for the current claim.",
            "claims", "claim_id", "Missing or non-numeric values are filled with 0.",
        ),
        "claim_total_yen": (
            "Numeric claims.total_yen, falling back to claims.total_cost_yen, for the current claim.",
            "claims", "claim_id", "Missing or non-numeric values are filled with 0.",
        ),
        "claim_month": (
            "Calendar month from claims.claim_month, falling back to the parsed current claim date.",
            "claims", "claim_id", "The normalized month is stored as an integer.",
        ),
        "claim_day_of_week": (
            "Parsed current claim date weekday encoded Monday=0 through Sunday=6.",
            "claims", "claim_id", "An unparseable claim date is encoded as 0.",
        ),
        "month_end_flag": (
            "Indicator equal to 1 when the current claim date day-of-month is at least 25, otherwise 0.",
            "claims", "claim_id", "An unparseable claim date is encoded as 0.",
        ),
        "procedure_count": (
            "Number of claim_procedures rows linked to the current claim_id.",
            "claim_procedures,claims", "claim_id", "0 when no procedure row exists.",
        ),
        "drug_count": (
            "Number of claim_drugs rows linked to the current claim_id.",
            "claim_drugs,claims", "claim_id", "0 when no drug row exists.",
        ),
        "diagnosis_count": (
            "Number of claim_diagnoses rows linked to the current claim_id.",
            "claim_diagnoses,claims", "claim_id", "0 when no diagnosis row exists.",
        ),
        "has_dpc": (
            "Indicator equal to 1 when claim_dpc contains the current claim_id, otherwise 0.",
            "claim_dpc,claims", "claim_id", "0 when no DPC row exists.",
        ),
        "procedure_points_ratio": (
            "Current claims.procedure_points divided by claim_total_points, clipped to [0,1].",
            "claims", "claim_id", "0 when either input is missing or claim_total_points is 0.",
        ),
        "drug_points_ratio": (
            "Current claims.drug_points divided by claim_total_points, clipped to [0,1].",
            "claims", "claim_id", "0 when either input is missing or claim_total_points is 0.",
        ),
        "dpc_points_ratio": (
            "Current claims.dpc_points divided by claim_total_points, clipped to [0,1].",
            "claims", "claim_id", "0 when either input is missing or claim_total_points is 0.",
        ),
        "patient_age": (
            "Patient age copied from patients.age through the current claim patient_id.",
            "patients,claims", "patient_id", "Missing joined values are filled with 0.",
        ),
        "patient_sex": (
            "Patient sex copied from patients.sex through the current claim patient_id.",
            "patients,claims", "patient_id", "Missing joined values are filled with 0.",
        ),
        "patient_prefecture": (
            "Patient prefecture copied from patients.prefecture through the current claim patient_id.",
            "patients,claims", "patient_id", "Missing joined values are filled with 0.",
        ),
        "chronic_risk_score": (
            "Static patients.chronic_risk_score joined through the current claim patient_id.",
            "patients,claims", "patient_id", "Missing joined values are filled with 0.",
        ),
        "comorbidity_score": (
            "Static patients.comorbidity_score joined through the current claim patient_id.",
            "patients,claims", "patient_id", "Missing joined values are filled with 0.",
        ),
        "provider_type": (
            "Provider type copied from providers.provider_type through the current claim provider_id.",
            "providers,claims", "provider_id", "Missing joined values are filled with 0.",
        ),
        "provider_prefecture": (
            "Provider prefecture copied from providers.prefecture through the current claim provider_id.",
            "providers,claims", "provider_id", "Missing joined values are filled with 0.",
        ),
        "provider_specialty_count": (
            "Static providers.specialty_count joined through the current claim provider_id.",
            "providers,claims", "provider_id", "Missing joined values are filled with 0.",
        ),
        "provider_capacity_score": (
            "Static providers.capacity_score joined through the current claim provider_id.",
            "providers,claims", "provider_id", "Missing joined values are filled with 0.",
        ),
        "provider_risk_score": (
            "Static providers.provider_risk_score joined through the current claim provider_id.",
            "providers,claims", "provider_id", "Missing joined values are filled with 0.",
        ),
        "episode_start_date": (
            "Episode start date copied from episodes.episode_start_date; excluded as a raw date.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0 in the final mart.",
        ),
        "episode_type": (
            "Episode type copied from episodes.episode_type through the current claim episode_id.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0.",
        ),
        "duration_days": (
            "Completed episode duration copied from episodes.duration_days (episode_end_date minus episode_start_date); excluded because the end can follow the current claim date.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0; never included in model input.",
        ),
        "is_chronic": (
            "Episode chronic indicator copied from episodes.is_chronic through the current claim episode_id.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0.",
        ),
        "is_surgical": (
            "Episode surgical indicator copied from episodes.is_surgical through the current claim episode_id.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0.",
        ),
        "is_emergency": (
            "Episode emergency indicator copied from episodes.is_emergency through the current claim episode_id.",
            "episodes,claims", "episode_id", "Missing joined values are filled with 0.",
        ),
        "days_since_episode_start": (
            "Non-negative calendar days from episodes.episode_start_date to the current claim date.",
            "episodes,claims", "episode_id", "0 when either date is missing or the difference is negative.",
        ),
        "dpc_mdc": (
            "Current claim_dpc.mdc_code joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_base_points": (
            "Current claim_dpc.base_points joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_total_points": (
            "Current claim_dpc.total_dpc_points joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_period": (
            "Current claim_dpc.dpc_period joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_los": (
            "Current claim_dpc.length_of_stay joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_severity_flag": (
            "Current claim_dpc.severity_flag joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_comorbidity_flag": (
            "Current claim_dpc.comorbidity_flag joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "dpc_surgery_flag": (
            "Current claim_dpc.surgery_flag joined by claim_id.",
            "claim_dpc,claims", "claim_id", "0 when no DPC value exists.",
        ),
        "is_fraud": (
            "Binary claim label equal to 1 when fraud_labels contains at least one row for claim_id; excluded from X.",
            "fraud_labels,claims", "claim_id", "0 when no label row exists.",
        ),
        "fraud_amount_yen": (
            "Sum of fraud_labels.fraud_amount_yen rows for claim_id; excluded from X.",
            "fraud_labels,claims", "claim_id", "0 when no label row exists.",
        ),
        "fraud_type_label": (
            "Sorted distinct fraud_labels.fraud_type values for claim_id joined with `|`; excluded from X.",
            "fraud_labels,claims", "claim_id", "Empty string when no label row exists.",
        ),
        "fraud_subtype_label": (
            "Sorted distinct fraud_labels.fraud_subtype values for claim_id joined with `|`; excluded from X.",
            "fraud_labels,claims", "claim_id", "Empty string when no label row exists.",
        ),
    }
    if feature_name not in definitions:
        return {}
    definition, source_tables, grouping_keys, missing = definitions[feature_name]
    return {
        "exact_definition": definition,
        "source_tables": source_tables,
        "grouping_keys": grouping_keys,
        "missing_value_handling": missing,
    }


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
