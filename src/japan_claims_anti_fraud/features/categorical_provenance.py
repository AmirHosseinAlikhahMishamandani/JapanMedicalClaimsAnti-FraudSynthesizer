"""Fail-closed value-level provenance for categorical model inputs."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from japan_claims_anti_fraud.features.leakage_scanner import scan_feature_columns


PROVENANCE_COLUMNS = (
    "feature_name",
    "category_value",
    "source_table",
    "source_column",
    "originating_stage",
    "present_in_clean_baseline",
    "introduced_only_by_fraud_injection",
    "introduced_or_modified_during_fraud_injection",
    "fraud_mechanism_responsible",
    "fraud_subtype_responsible",
    "rule_identifier_responsible",
    "model_visible_status",
    "allowed_status",
    "allowlist_rule",
    "scientific_rationale",
    "clean_row_count",
    "injected_non_fraud_row_count",
    "injected_fraud_row_count",
    "injection_touched_row_count",
    "semantic_vocabulary_matches",
    "blocking_reason",
    "final_disposition",
)


class CategoricalProvenanceError(ValueError):
    """Raised when the categorical feature contract cannot pass fail-closed."""


def load_categorical_policy(path: str | Path) -> tuple[dict[str, Any], str]:
    policy_path = Path(path)
    if not policy_path.is_file():
        raise CategoricalProvenanceError(
            f"Categorical-value policy is missing: {policy_path}"
        )
    payload = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CategoricalProvenanceError(
            "Categorical-value policy must contain a YAML mapping."
        )
    required = {
        "schema_version",
        "policy_id",
        "default_injected_only_action",
        "fail_closed",
        "static_excluded_features",
        "sensitive_semantic_terms",
        "categorical_features",
        "injected_only_allowlist",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise CategoricalProvenanceError(
            f"Categorical-value policy is missing required keys: {missing}"
        )
    if payload.get("schema_version") != "model-categorical-value-policy-v1":
        raise CategoricalProvenanceError(
            "Unsupported categorical-value policy schema."
        )
    if payload.get("default_injected_only_action") != "block_run":
        raise CategoricalProvenanceError(
            "Categorical-value policy must block injected-only values by default."
        )
    if payload.get("fail_closed") is not True:
        raise CategoricalProvenanceError(
            "Categorical-value policy must set fail_closed=true."
        )
    if not isinstance(payload.get("categorical_features"), dict):
        raise CategoricalProvenanceError(
            "categorical_features must be a mapping."
        )
    if not isinstance(payload.get("injected_only_allowlist"), list):
        raise CategoricalProvenanceError(
            "injected_only_allowlist must be a list."
        )
    return payload, _sha256(policy_path)


def audit_categorical_values(
    *,
    injected: pd.DataFrame,
    clean: pd.DataFrame,
    mutation_audit: pd.DataFrame,
    final_model_features: list[str],
    policy: dict[str, Any],
    policy_sha256: str,
    require_mutation_lineage: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit category values and return the three CSVs plus final contract."""

    if "_claim_id" not in injected.columns or "_claim_id" not in clean.columns:
        raise CategoricalProvenanceError(
            "Categorical projections must contain _claim_id."
        )
    injected = injected.reset_index(drop=True).copy()
    clean = clean.reset_index(drop=True).copy()
    injected["_claim_id"] = injected["_claim_id"].astype(str)
    clean["_claim_id"] = clean["_claim_id"].astype(str)
    if injected["_claim_id"].duplicated().any() or clean["_claim_id"].duplicated().any():
        raise CategoricalProvenanceError(
            "Categorical projections must contain unique claim identifiers."
        )

    feature_specs = policy["categorical_features"]
    static_excluded = {
        str(value) for value in policy.get("static_excluded_features", [])
    }
    final_features = [str(value) for value in final_model_features]
    categorical_model_features = [
        feature
        for feature in final_features
        if feature in injected.columns and _is_categorical(injected[feature])
    ]
    missing_policy_features = sorted(
        set(categorical_model_features) - set(feature_specs)
    )
    missing_projection_features = sorted(
        feature
        for feature in feature_specs
        if feature not in injected.columns or feature not in clean.columns
    )

    lineage_frame = _normalize_mutation_lineage(
        mutation_audit,
        required=require_mutation_lineage,
    )
    injected_claim_ids = set(injected["_claim_id"])
    clean_claim_ids = set(clean["_claim_id"])
    lineage_claim_ids = set(lineage_frame["_claim_id"])
    unknown_lineage_claim_ids = sorted(
        lineage_claim_ids - injected_claim_ids
    )
    unbound_inserted_claim_ids = sorted(
        (injected_claim_ids - clean_claim_ids) - lineage_claim_ids
    )
    changed_claim_ids: set[str] = set()
    shared = injected_claim_ids & clean_claim_ids
    if shared:
        clean_by_claim = clean.set_index("_claim_id", drop=False)
        injected_by_claim = injected.set_index("_claim_id", drop=False)
        comparable_features = [
            feature
            for feature in policy["categorical_features"]
            if feature in injected_by_claim.columns
            and feature in clean_by_claim.columns
        ]
        for claim_id in sorted(shared):
            if any(
                _normalized_value(injected_by_claim.at[claim_id, feature])
                != _normalized_value(clean_by_claim.at[claim_id, feature])
                for feature in comparable_features
            ):
                changed_claim_ids.add(claim_id)
    unbound_changed_claim_ids = sorted(
        changed_claim_ids - lineage_claim_ids
    )
    lineage_failure_reasons: list[str] = []
    if require_mutation_lineage and lineage_frame.empty:
        lineage_failure_reasons.append(
            "required_fraud_mutation_lineage_is_empty"
        )
    if unknown_lineage_claim_ids:
        lineage_failure_reasons.append(
            "mutation_lineage_references_unknown_injected_claims"
        )
    if unbound_inserted_claim_ids:
        lineage_failure_reasons.append(
            "inserted_claims_lack_mutation_lineage"
        )
    if unbound_changed_claim_ids:
        lineage_failure_reasons.append(
            "categorically_modified_claims_lack_mutation_lineage"
        )
    lineage_by_claim = (
        lineage_frame.groupby("_claim_id", sort=False)
        .agg(
            _mechanisms=("_mechanism", _joined_values),
            _subtypes=("_subtype", _joined_values),
            _rules=("_rule", _joined_values),
            _source_claim_id=("_source_claim_id", _first_nonblank),
            _inserted=("_inserted", "max"),
        )
        if not lineage_frame.empty
        else pd.DataFrame(
            columns=[
                "_mechanisms",
                "_subtypes",
                "_rules",
                "_source_claim_id",
                "_inserted",
            ]
        )
    )
    injected = injected.merge(
        lineage_by_claim,
        how="left",
        left_on="_claim_id",
        right_index=True,
    )
    injected["_mechanisms"] = injected.get(
        "_mechanisms", pd.Series("", index=injected.index)
    ).fillna("").astype(str)
    injected["_subtypes"] = injected.get(
        "_subtypes", pd.Series("", index=injected.index)
    ).fillna("").astype(str)
    injected["_rules"] = injected.get(
        "_rules", pd.Series("", index=injected.index)
    ).fillna("").astype(str)
    injected["_source_claim_id"] = injected.get(
        "_source_claim_id", pd.Series("", index=injected.index)
    ).fillna("").astype(str)
    injected["_inserted"] = pd.to_numeric(
        injected.get("_inserted", 0), errors="coerce"
    ).fillna(0).astype(int)
    injected["_injection_touched"] = (
        injected["_mechanisms"].ne("")
        | injected["_subtypes"].ne("")
        | injected["_rules"].ne("")
        | injected["_inserted"].eq(1)
    )

    semantic_vocabulary = _semantic_vocabulary(policy, lineage_frame)
    policy_features = list(feature_specs)
    rows: list[dict[str, Any]] = []
    clean_index = clean.set_index("_claim_id", drop=False)

    for feature in policy_features:
        if feature not in injected.columns or feature not in clean.columns:
            continue
        spec = feature_specs.get(feature)
        if not isinstance(spec, dict):
            raise CategoricalProvenanceError(
                f"Categorical policy entry for {feature!r} must be a mapping."
            )
        required_spec = {
            "source_table",
            "source_column",
            "originating_stage",
            "scientific_rationale",
        }
        if required_spec - set(spec):
            raise CategoricalProvenanceError(
                f"Categorical policy entry for {feature!r} lacks required provenance."
            )

        clean_values = _normalized_value_series(clean[feature])
        injected_values = _normalized_value_series(injected[feature])
        clean_counts = clean_values.value_counts(dropna=False)
        source_values = _source_values_for_injected(
            injected,
            clean_index,
            feature,
        )
        touched = (
            injected["_inserted"].eq(1)
            | injected_values.ne(source_values)
            | ~injected["_claim_id"].isin(clean_claim_ids)
        )
        nonfraud_counts = injected_values[
            ~injected["_injection_touched"]
        ].value_counts(
            dropna=False
        )
        fraud_counts = injected_values[
            injected["_injection_touched"]
        ].value_counts(
            dropna=False
        )
        values = sorted(
            set(clean_counts.index.astype(str))
            | set(nonfraud_counts.index.astype(str))
            | set(fraud_counts.index.astype(str))
        )
        model_visible = feature in categorical_model_features
        feature_name_matches = _semantic_matches(feature, semantic_vocabulary)

        for value in values:
            value_mask = injected_values.eq(value)
            touched_mask = value_mask & touched
            clean_count = int(clean_counts.get(value, 0))
            nonfraud_count = int(nonfraud_counts.get(value, 0))
            fraud_count = int(fraud_counts.get(value, 0))
            touched_count = int(touched_mask.sum())
            present_clean = clean_count > 0
            introduced_only = not present_clean and (nonfraud_count + fraud_count) > 0
            value_matches = _semantic_matches(value, semantic_vocabulary)
            semantic_matches = sorted(set(feature_name_matches) | set(value_matches))
            exception = _matching_allowlist_exception(
                policy.get("injected_only_allowlist", []),
                feature,
                value,
            )
            mechanisms = _joined_values(injected.loc[touched_mask, "_mechanisms"])
            subtypes = _joined_values(injected.loc[touched_mask, "_subtypes"])
            rules = _joined_values(injected.loc[touched_mask, "_rules"])
            blocking_reason = ""
            allowlist_rule = ""
            allowed_status = "ALLOWED"
            final_disposition = "RETAINED_IN_MODEL"

            if not model_visible:
                allowed_status = "NOT_APPLICABLE"
                final_disposition = (
                    "EXCLUDED_STATIC_CONTRACT"
                    if feature in static_excluded
                    else "NOT_MODEL_VISIBLE"
                )
            elif (touched_count > 0 or introduced_only) and not mechanisms:
                allowed_status = "BLOCKED"
                blocking_reason = (
                    "injection_category_lacks_mutation_lineage_provenance"
                )
                final_disposition = "BLOCK_RUN"
            elif semantic_matches and (touched_count > 0 or introduced_only):
                allowed_status = "BLOCKED"
                blocking_reason = (
                    "fraud_or_simulator_semantic_descriptor_in_model_category"
                )
                final_disposition = "BLOCK_RUN"
            elif introduced_only and exception is None:
                allowed_status = "BLOCKED"
                blocking_reason = (
                    "injected_only_category_lacks_precommitted_domain_allowlist"
                )
                final_disposition = "BLOCK_RUN"
            elif introduced_only and exception is not None:
                allowlist_rule = str(exception["rule_id"])
                allowed_status = "ALLOWED_PRECOMMITTED_DOMAIN_MASTER"
                final_disposition = "RETAINED_IN_MODEL"
            elif present_clean:
                allowlist_rule = "observed_in_clean_baseline"

            rows.append(
                {
                    "feature_name": feature,
                    "category_value": value,
                    "source_table": str(spec["source_table"]),
                    "source_column": str(spec["source_column"]),
                    "originating_stage": str(spec["originating_stage"]),
                    "present_in_clean_baseline": bool(present_clean),
                    "introduced_only_by_fraud_injection": bool(introduced_only),
                    "introduced_or_modified_during_fraud_injection": bool(
                        introduced_only or touched_count > 0
                    ),
                    "fraud_mechanism_responsible": mechanisms,
                    "fraud_subtype_responsible": subtypes,
                    "rule_identifier_responsible": rules,
                    "model_visible_status": (
                        "MODEL_VISIBLE" if model_visible else "AUDIT_ONLY"
                    ),
                    "allowed_status": allowed_status,
                    "allowlist_rule": allowlist_rule,
                    "scientific_rationale": str(spec["scientific_rationale"]),
                    "clean_row_count": clean_count,
                    "injected_non_fraud_row_count": nonfraud_count,
                    "injected_fraud_row_count": fraud_count,
                    "injection_touched_row_count": touched_count,
                    "semantic_vocabulary_matches": "|".join(semantic_matches),
                    "blocking_reason": blocking_reason,
                    "final_disposition": final_disposition,
                }
            )

    provenance = pd.DataFrame(rows, columns=PROVENANCE_COLUMNS)
    vocabulary = provenance[
        [
            "feature_name",
            "category_value",
            "present_in_clean_baseline",
            "introduced_only_by_fraud_injection",
            "clean_row_count",
            "injected_non_fraud_row_count",
            "injected_fraud_row_count",
            "model_visible_status",
            "allowed_status",
            "final_disposition",
        ]
    ].copy()
    fraud_created = provenance[
        provenance["introduced_or_modified_during_fraud_injection"].astype(bool)
        | provenance["blocking_reason"].astype(str).ne("")
    ].copy()

    blocked = provenance[
        provenance["model_visible_status"].eq("MODEL_VISIBLE")
        & provenance["allowed_status"].eq("BLOCKED")
    ]
    exact_matrix = injected[
        [feature for feature in final_features if feature in injected.columns]
    ].copy()
    matrix_scan = scan_feature_columns(exact_matrix)
    status = (
        "PASS"
        if (
            blocked.empty
            and not missing_policy_features
            and not missing_projection_features
            and not lineage_failure_reasons
            and matrix_scan.passed
        )
        else "FAIL"
    )
    contract = {
        "schema_version": "final-feature-contract-audit-v1",
        "policy_id": str(policy.get("policy_id", "")),
        "policy_sha256": policy_sha256,
        "status": status,
        "fail_closed": True,
        "default_injected_only_action": "block_run",
        "final_model_feature_count": len(final_features),
        "final_model_features": final_features,
        "categorical_model_feature_count": len(categorical_model_features),
        "categorical_model_features": categorical_model_features,
        "static_excluded_categorical_features": sorted(
            static_excluded & set(policy_features)
        ),
        "audited_category_value_count": int(len(provenance)),
        "blocked_model_value_count": int(len(blocked)),
        "blocked_model_features": sorted(
            blocked["feature_name"].astype(str).unique().tolist()
        ),
        "missing_policy_features": missing_policy_features,
        "missing_projection_features": missing_projection_features,
        "exact_matrix_field_scan": {
            "passed": matrix_scan.passed,
            "blocked_columns": matrix_scan.blocked_columns,
            "textual_leakage_columns": matrix_scan.textual_leakage_columns,
        },
        "fraud_mechanism_semantics_are_audit_only": True,
        "mutation_lineage_required": bool(require_mutation_lineage),
        "mutation_lineage_row_count": int(len(lineage_frame)),
        "mutation_lineage_claim_count": int(len(lineage_claim_ids)),
        "unknown_mutation_lineage_claim_count": len(
            unknown_lineage_claim_ids
        ),
        "unbound_inserted_claim_count": len(unbound_inserted_claim_ids),
        "unbound_categorically_modified_claim_count": len(
            unbound_changed_claim_ids
        ),
        "mutation_lineage_coverage_status": (
            "PASS" if not lineage_failure_reasons else "FAIL"
        ),
        "post_run_policy_redesign_permitted": False,
        "feature_retention_decision_uses_final_period_labels": False,
        "feature_retention_decision_inputs": [
            "committed categorical policy",
            "clean categorical vocabulary",
            "unlabeled injected model matrix vocabulary",
            "fraud-mutation lineage metadata for provenance only",
        ],
        "evaluation_target_column_read_for_contract_decision": False,
        "principal_failure_reasons": sorted(
            set(blocked["blocking_reason"].astype(str))
            | {
                *(
                    [f"missing_policy_features:{','.join(missing_policy_features)}"]
                    if missing_policy_features
                    else []
                ),
                *(
                    [
                        "missing_projection_features:"
                        + ",".join(missing_projection_features)
                    ]
                    if missing_projection_features
                    else []
                ),
                *(
                    ["exact_matrix_field_or_value_scan_failed"]
                    if not matrix_scan.passed
                    else []
                ),
                *lineage_failure_reasons,
            }
        ),
    }
    return provenance, vocabulary, fraud_created, contract


def write_categorical_provenance_artifacts(
    output_dir: str | Path,
    *,
    provenance: pd.DataFrame,
    vocabulary: pd.DataFrame,
    fraud_created: pd.DataFrame,
    contract: dict[str, Any],
    feature_mart_path: str | Path | None = None,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = output / "model_categorical_value_provenance.csv"
    vocabulary_path = output / "clean_vs_injected_categorical_vocabulary.csv"
    fraud_created_path = output / "fraud_created_model_value_audit.csv"
    provenance.to_csv(
        provenance_path,
        index=False,
        encoding="utf-8-sig",
    )
    vocabulary.to_csv(
        vocabulary_path,
        index=False,
        encoding="utf-8-sig",
    )
    fraud_created.to_csv(
        fraud_created_path,
        index=False,
        encoding="utf-8-sig",
    )
    contract["categorical_artifact_sha256"] = {
        provenance_path.name: _sha256(provenance_path),
        vocabulary_path.name: _sha256(vocabulary_path),
        fraud_created_path.name: _sha256(fraud_created_path),
    }
    if feature_mart_path is not None:
        mart_path = Path(feature_mart_path)
        if not mart_path.is_file():
            raise CategoricalProvenanceError(
                f"Feature mart is missing before contract binding: {mart_path}"
            )
        contract["feature_mart_filename"] = mart_path.name
        contract["feature_mart_sha256"] = _sha256(mart_path)
    (output / "final_feature_contract_audit.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def assert_categorical_contract_passes(contract: dict[str, Any]) -> None:
    if contract.get("status") != "PASS":
        reasons = contract.get("principal_failure_reasons", [])
        raise CategoricalProvenanceError(
            "Final categorical feature contract failed closed: "
            + ", ".join(str(value) for value in reasons)
        )


def _normalize_mutation_lineage(
    mutation_audit: pd.DataFrame,
    *,
    required: bool,
) -> pd.DataFrame:
    """Normalize simulator lineage without reading the evaluation target."""

    if mutation_audit.empty:
        if required:
            raise CategoricalProvenanceError(
                "Fraud-injected feature construction requires a nonempty "
                "fraud_mutation_audit.csv."
            )
        return pd.DataFrame(
            columns=[
                "_claim_id",
                "_mechanism",
                "_subtype",
                "_rule",
                "_source_claim_id",
                "_inserted",
            ]
        )
    required_column_groups = {
        "claim_id": ("claim_id",),
        "fraud_mechanism": ("fraud_mechanism", "fraud_type"),
        "fraud_rule": ("fraud_rule_id", "rule_id", "rule_version"),
        "source_claim_id": ("source_claim_id",),
        "inserted_claim_flag": ("inserted_claim_flag",),
    }
    missing_groups = [
        label
        for label, candidates in required_column_groups.items()
        if not any(column in mutation_audit.columns for column in candidates)
    ]
    if missing_groups:
        raise CategoricalProvenanceError(
            "Fraud mutation lineage lacks required provenance fields: "
            + ", ".join(missing_groups)
        )
    frame = pd.DataFrame(index=mutation_audit.index)
    frame["_claim_id"] = mutation_audit["claim_id"].fillna("").astype(str)
    frame["_mechanism"] = _first_available(
        mutation_audit, ["fraud_mechanism", "fraud_type"]
    )
    frame["_subtype"] = _first_available(mutation_audit, ["fraud_subtype"])
    frame["_rule"] = _first_available(
        mutation_audit, ["fraud_rule_id", "rule_id", "rule_version"]
    )
    frame["_source_claim_id"] = _first_available(
        mutation_audit,
        ["source_claim_id"],
    )
    frame["_inserted"] = pd.to_numeric(
        mutation_audit.get("inserted_claim_flag", 0), errors="coerce"
    )
    invalid_rows = (
        frame["_claim_id"].str.strip().eq("")
        | frame["_mechanism"].str.strip().eq("")
        | frame["_rule"].str.strip().eq("")
        | frame["_source_claim_id"].str.strip().eq("")
        | ~frame["_inserted"].isin([0, 1])
    )
    if invalid_rows.any():
        raise CategoricalProvenanceError(
            "Fraud mutation lineage contains blank mechanism/rule/source "
            "provenance or an invalid inserted-claim flag."
        )
    frame["_inserted"] = frame["_inserted"].astype(int)
    return frame.copy()


def _first_available(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    for column in columns:
        if column in frame.columns:
            return frame[column].fillna("").astype(str)
    return pd.Series("", index=frame.index, dtype=str)


def _source_values_for_injected(
    injected: pd.DataFrame,
    clean_index: pd.DataFrame,
    feature: str,
) -> pd.Series:
    values: list[str] = []
    for row in injected[
        ["_claim_id", "_source_claim_id", feature]
    ].itertuples(index=False, name=None):
        claim_id, source_claim_id, current_value = row
        source_key = str(source_claim_id or "").strip() or str(claim_id)
        if source_key in clean_index.index:
            source_value = clean_index.at[source_key, feature]
            if isinstance(source_value, pd.Series):
                source_value = source_value.iloc[0]
            values.append(_normalized_value(source_value))
        else:
            values.append(_normalized_value(current_value))
    return pd.Series(values, index=injected.index, dtype=str)


def _semantic_vocabulary(
    policy: dict[str, Any],
    mutation_lineage: pd.DataFrame,
) -> set[str]:
    values = {
        _normalize_text(value)
        for value in policy.get("sensitive_semantic_terms", [])
        if _normalize_text(value)
    }
    if not mutation_lineage.empty:
        for column in ["_mechanism", "_subtype", "_rule"]:
            values.update(
                _normalize_text(value)
                for value in mutation_lineage[column].dropna().astype(str)
                if _normalize_text(value)
            )
    return values


def _semantic_matches(value: object, vocabulary: set[str]) -> list[str]:
    normalized = _normalize_text(value)
    if not normalized:
        return []
    tokens = set(normalized.split("_"))
    matches: list[str] = []
    for term in vocabulary:
        if normalized == term:
            matches.append(term)
            continue
        term_tokens = term.split("_")
        if len(term_tokens) == 1 and term in tokens:
            matches.append(term)
            continue
        if len(term_tokens) > 1 and re.search(
            rf"(?:^|_){re.escape(term)}(?:_|$)", normalized
        ):
            matches.append(term)
    return sorted(set(matches))


def _matching_allowlist_exception(
    exceptions: list[Any],
    feature: str,
    value: str,
) -> dict[str, Any] | None:
    for raw in exceptions:
        if not isinstance(raw, dict):
            raise CategoricalProvenanceError(
                "Every injected-only allowlist entry must be a mapping."
            )
        required = {
            "rule_id",
            "feature_name",
            "category_value",
            "approved_master",
            "scientific_rationale",
        }
        if required - set(raw):
            raise CategoricalProvenanceError(
                "Injected-only allowlist entry lacks its required scientific record."
            )
        if (
            str(raw["feature_name"]) == feature
            and _normalized_value(raw["category_value"]) == value
            and str(raw["approved_master"]).strip()
            and str(raw["scientific_rationale"]).strip()
        ):
            return raw
    return None


def _joined_values(values: pd.Series) -> str:
    output: set[str] = set()
    for raw in values.dropna().astype(str):
        output.update(
            part.strip()
            for part in raw.split("|")
            if part.strip() and part.strip().lower() != "nan"
        )
    return "|".join(sorted(output))


def _first_nonblank(values: pd.Series) -> str:
    for value in values.dropna().astype(str):
        if value.strip() and value.strip().lower() != "nan":
            return value.strip()
    return ""


def _is_categorical(series: pd.Series) -> bool:
    dtype = str(series.dtype)
    return (
        series.dtype == object
        or dtype.startswith("string")
        or dtype.startswith("category")
    )


def _normalized_value_series(series: pd.Series) -> pd.Series:
    return series.map(_normalized_value).astype(str)


def _normalized_value(value: object) -> str:
    if pd.isna(value):
        return "<MISSING>"
    text = str(value)
    return text if text else "<EMPTY>"


def _normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"[^0-9a-z]+", "_", text).strip("_")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
