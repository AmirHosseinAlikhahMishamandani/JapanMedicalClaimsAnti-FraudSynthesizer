"""Clinical plausibility checks."""

from __future__ import annotations

from pathlib import Path
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml


PEDIATRIC_PREFIXES = ("P",)
OBGYN_PREFIXES = ("O",)


def validate_clinical_plausibility(
    patients: pd.DataFrame,
    claims: pd.DataFrame,
    diagnoses: pd.DataFrame,
    procedures: pd.DataFrame,
    drugs: pd.DataFrame,
    dpc: pd.DataFrame,
    *,
    strict_age: bool = True,
    rules_dir: str | Path | None = None,
    fraud_labels: pd.DataFrame | None = None,
    fraud_policy_path: str | Path | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rules = load_clinical_rule_files(rules_dir)
    fraud_policy = load_fraud_expected_violation_policy(fraud_policy_path, rules_dir=rules_dir)
    fraud_claim_policy = _fraud_claim_allowed_violations(fraud_labels, fraud_policy)

    def add(
        check: str,
        passed: bool,
        rows_failed: int = 0,
        severity: str = "high",
        denominator: int | None = None,
        *,
        failed_rule_id: str = "",
        failed_rule_family: str = "",
        examples: pd.DataFrame | None = None,
        violation_id: str = "",
    ) -> None:
        total_failed = int(rows_failed)
        expected_signal_rows, unjustified_rows = _classify_failed_examples(
            examples,
            violation_id or failed_rule_id,
            fraud_claim_policy,
            total_failed,
        )
        status = "PASS"
        if total_failed:
            status = "EXPECTED_FRAUD_SIGNAL" if unjustified_rows == 0 and expected_signal_rows > 0 else "FAIL"
        evaluated = int(denominator if denominator is not None else max(total_failed, 0))
        numerator = max(evaluated - int(unjustified_rows), 0)
        pass_rate = float(numerator / evaluated) if evaluated else 1.0
        rows.append(
            {
                "family": "clinical",
                "check": check,
                "status": status,
                "severity": severity,
                "severity_category": severity,
                "rows_failed": int(unjustified_rows),
                "total_rows_failed": total_failed,
                "expected_fraud_signal_rows": int(expected_signal_rows),
                "unjustified_rows_failed": int(unjustified_rows),
                "failed_rule_id": failed_rule_id,
                "failed_rule_family": failed_rule_family,
                "failed_rows": int(rows_failed),
                "example_rows": _examples_json(examples),
                "evidence_class": "internal_clinical_rule_consistency",
                "evidence_role": "software_validation",
                "numerator": numerator,
                "denominator": evaluated,
                "metric_value": pass_rate,
                "threshold": 1.0,
                "interpretation": (
                    "All evaluated clean rows must satisfy the rule; only violations explicitly "
                    "allowed by the fraud policy may be reported as expected injected signals."
                ),
                "directly_targeted": False,
            }
        )

    normal_diagnoses = diagnoses.copy()
    normal_procedures = procedures.copy()
    normal_drugs = drugs.copy()
    normal_dpc = dpc.copy()

    patient_columns = [
        column
        for column in ["patient_id", "age", "sex", "birth_year"]
        if column in patients.columns
    ]
    patient_context = (
        patients[patient_columns].copy()
        if {"patient_id", "age", "sex"}.issubset(patient_columns)
        else pd.DataFrame()
    )
    dx = normal_diagnoses.merge(patient_context, on="patient_id", how="left") if not patient_context.empty else normal_diagnoses.copy()
    if {"claim_id", "patient_age_at_claim"}.issubset(claims.columns):
        if claims["claim_id"].astype(str).duplicated().any():
            raise ValueError("Clinical validation requires unique claim_id values.")
        claim_columns = ["claim_id", "patient_age_at_claim"]
        if "claim_date" in claims.columns:
            claim_columns.append("claim_date")
        claim_age_context = claims[claim_columns].rename(
            columns={"patient_age_at_claim": "age_at_diagnosis"}
        )
        dx = dx.merge(claim_age_context, on="claim_id", how="left")
        dx["age_at_diagnosis"] = pd.to_numeric(dx["age_at_diagnosis"], errors="coerce")
    elif not strict_age and "age" in dx.columns:
        dx["age_at_diagnosis"] = pd.to_numeric(dx["age"], errors="coerce")
    else:
        dx["age_at_diagnosis"] = pd.Series(np.nan, index=dx.index, dtype=float)
    diagnosis_age = pd.to_numeric(dx["age_at_diagnosis"], errors="coerce")
    age_context_fail = dx[diagnosis_age.isna() | (diagnosis_age < 0)]
    if not strict_age:
        age_context_fail = age_context_fail.head(0)
    add(
        "diagnosis age context completeness",
        age_context_fail.empty,
        len(age_context_fail),
        denominator=len(dx),
        failed_rule_id="diagnosis_age_context_required",
        failed_rule_family="age_diagnosis",
        examples=age_context_fail,
        violation_id="age_diagnosis_context_missing",
    )
    temporal_age_fail = dx.head(0)
    if {"claim_date", "birth_year"}.issubset(dx.columns):
        service_year = pd.to_datetime(dx["claim_date"], errors="coerce").dt.year
        birth_year = pd.to_numeric(dx["birth_year"], errors="coerce")
        expected_age = service_year - birth_year
        invalid_temporal_age = (
            service_year.isna()
            | birth_year.isna()
            | diagnosis_age.isna()
            | ~diagnosis_age.eq(expected_age)
        )
        temporal_age_fail = dx[invalid_temporal_age]
    if not strict_age:
        temporal_age_fail = temporal_age_fail.head(0)
    add(
        "claim age temporal consistency",
        temporal_age_fail.empty,
        len(temporal_age_fail),
        denominator=len(dx) if {"claim_date", "birth_year"}.issubset(dx.columns) else 0,
        failed_rule_id="claim_year_minus_birth_year",
        failed_rule_family="age_context",
        examples=temporal_age_fail,
        violation_id="claim_age_temporal_inconsistency",
    )
    age_fail = _age_rule_failures(dx, rules["icd_age_sex_constraints"])
    if not strict_age:
        age_fail = age_fail.head(0)
    add(
        "age-diagnosis compatibility",
        age_fail.empty,
        len(age_fail),
        denominator=len(dx),
        failed_rule_id=_joined_rule_ids(age_fail),
        failed_rule_family="age_diagnosis",
        examples=age_fail,
        violation_id="age_diagnosis_compatibility",
    )
    sex_fail = _sex_rule_failures(dx, rules["icd_age_sex_constraints"])
    add(
        "sex-diagnosis compatibility",
        sex_fail.empty,
        len(sex_fail),
        denominator=len(dx),
        failed_rule_id=_joined_rule_ids(sex_fail),
        failed_rule_family="sex_diagnosis",
        examples=sex_fail,
        violation_id="sex_diagnosis_compatibility",
    )

    if not procedures.empty and "care_setting" in procedures.columns and "procedure_category" in procedures.columns:
        bad_outpatient = (procedures["care_setting"].astype(str) == "outpatient") & (procedures["procedure_category"].astype(str) == "inpatient_base")
        add(
            "inpatient-only procedure not outpatient",
            not bad_outpatient.any(),
            int(bad_outpatient.sum()),
            denominator=len(procedures),
        )
    else:
        add("inpatient-only procedure not outpatient", True, 0, denominator=0)

    primary = normal_diagnoses[normal_diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"] if "diagnosis_role" in normal_diagnoses.columns else pd.DataFrame()
    if not normal_dpc.empty and "mdc_code" in normal_dpc.columns and not primary.empty:
        dpc_ctx = normal_dpc.merge(primary[["claim_id", "icd10_code"]], on="claim_id", how="left")
        explicit_bad_flag = (
            pd.to_numeric(dpc_ctx.get("dpc_mdc_compatible_flag", pd.Series(1, index=dpc_ctx.index)), errors="coerce")
            .fillna(1)
            .astype(int)
            .eq(0)
        )
        bad_dpc = explicit_bad_flag | ~dpc_ctx.apply(
            lambda r: _dpc_mdc_icd_compatible(str(r.get("mdc_code", "")), str(r.get("icd10_code", "")), rules["dpc_mdc_icd_compatibility"]),
            axis=1,
        )
        add(
            "DPC-MDC-diagnosis compatibility",
            not bad_dpc.any(),
            int(bad_dpc.sum()),
            denominator=len(dpc_ctx),
            failed_rule_id="dpc_mdc_icd_compatibility",
            failed_rule_family="dpc_mdc_icd",
            examples=dpc_ctx.loc[bad_dpc],
            violation_id="dpc_mdc_icd_compatibility",
        )
    else:
        add("DPC-MDC-diagnosis compatibility", True, 0, denominator=0)

    if not normal_procedures.empty and not primary.empty:
        proc_ctx = normal_procedures.merge(primary[["claim_id", "icd10_code"]], on="claim_id", how="left")
        bad_proc = ~proc_ctx.apply(
            lambda r: _diagnosis_procedure_compatible(str(r.get("icd10_code", "")), str(r.get("procedure_category", "")), rules["diagnosis_procedure_compatibility"]),
            axis=1,
        )
        add(
            "diagnosis-procedure compatibility",
            not bad_proc.any(),
            int(bad_proc.sum()),
            denominator=len(proc_ctx),
            failed_rule_id="diagnosis_procedure_compatibility",
            failed_rule_family="diagnosis_procedure",
            examples=proc_ctx.loc[bad_proc],
            violation_id="diagnosis_procedure_compatibility",
        )
        if "provider_specialty" in proc_ctx.columns:
            bad_specialty = ~proc_ctx.apply(
                lambda r: _provider_specialty_procedure_compatible(str(r.get("provider_specialty", "")), str(r.get("procedure_category", "")), rules["provider_specialty_procedure_rules"]),
                axis=1,
            )
            add(
                "provider-specialty-procedure compatibility",
                not bad_specialty.any(),
                int(bad_specialty.sum()),
                denominator=len(proc_ctx),
                failed_rule_id="provider_specialty_procedure_rules",
                failed_rule_family="provider_specialty_procedure",
                examples=proc_ctx.loc[bad_specialty],
                violation_id="provider_specialty_procedure_compatibility",
            )
    else:
        add("diagnosis-procedure compatibility", True, 0, denominator=0)
        add("provider-specialty-procedure compatibility", True, 0, denominator=0)

    if not normal_drugs.empty and not primary.empty:
        drug_ctx = normal_drugs.merge(primary[["claim_id", "icd10_code"]], on="claim_id", how="left")
        bad_drug = ~drug_ctx.apply(
            lambda r: _diagnosis_drug_compatible(str(r.get("icd10_code", "")), str(r.get("drug_class", "")), rules["diagnosis_drug_compatibility"]),
            axis=1,
        )
        add(
            "diagnosis-drug compatibility",
            not bad_drug.any(),
            int(bad_drug.sum()),
            denominator=len(drug_ctx),
            failed_rule_id="diagnosis_drug_compatibility",
            failed_rule_family="diagnosis_drug",
            examples=drug_ctx.loc[bad_drug],
            violation_id="diagnosis_drug_compatibility",
        )
    else:
        add("diagnosis-drug compatibility", True, 0, denominator=0)
    return pd.DataFrame(rows)


def load_clinical_rule_files(rules_dir: str | Path | None = None) -> dict[str, list[dict[str, object]]]:
    base = Path(rules_dir) if rules_dir is not None else Path(__file__).resolve().parents[3] / "data" / "rules"
    files = {
        "icd_age_sex_constraints": "icd_age_sex_constraints.yaml",
        "diagnosis_procedure_compatibility": "diagnosis_procedure_compatibility.yaml",
        "diagnosis_drug_compatibility": "diagnosis_drug_compatibility.yaml",
        "dpc_mdc_icd_compatibility": "dpc_mdc_icd_compatibility.yaml",
        "provider_specialty_procedure_rules": "provider_specialty_procedure_rules.yaml",
    }
    loaded: dict[str, list[dict[str, object]]] = {}
    for key, filename in files.items():
        path = base / filename
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {"rules": []}
        loaded[key] = list(payload.get("rules", []) or [])
    return loaded


def load_fraud_expected_violation_policy(
    policy_path: str | Path | None = None,
    *,
    rules_dir: str | Path | None = None,
) -> dict[str, set[str]]:
    if policy_path is None:
        base = Path(rules_dir) if rules_dir is not None else Path(__file__).resolve().parents[3] / "data" / "rules"
        policy_path = base / "fraud_expected_violation_policy.yaml"
    path = Path(policy_path)
    if not path.exists():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    policy: dict[str, set[str]] = {}
    for fraud_type, config in payload.items():
        values = config.get("allowed_violations", []) if isinstance(config, dict) else []
        policy[str(fraud_type)] = {str(value) for value in values or []}
        subtype_values = config.get("subtype_allowed_violations", {}) if isinstance(config, dict) else {}
        if isinstance(subtype_values, dict):
            for fraud_subtype, allowed in subtype_values.items():
                policy[f"{fraud_type}:{fraud_subtype}"] = {
                    str(value) for value in allowed or []
                }
        scenario_values = (
            config.get("scenario_subtype_allowed_violations", {})
            if isinstance(config, dict)
            else {}
        )
        if isinstance(scenario_values, dict):
            for scenario, subtype_policy in scenario_values.items():
                if not isinstance(subtype_policy, dict):
                    continue
                for fraud_subtype, allowed in subtype_policy.items():
                    policy[f"{fraud_type}:{fraud_subtype}@{scenario}"] = {
                        str(value) for value in allowed or []
                    }
    return policy


def diagnosis_procedure_compatible(icd10: str, procedure_category: str, rules: list[dict[str, object]] | None = None) -> bool:
    return _diagnosis_procedure_compatible(icd10, procedure_category, rules)


def diagnosis_drug_compatible(icd10: str, drug_class: str, rules: list[dict[str, object]] | None = None) -> bool:
    return _diagnosis_drug_compatible(icd10, drug_class, rules)


def provider_specialty_procedure_compatible(specialty: str, procedure_category: str, rules: list[dict[str, object]] | None = None) -> bool:
    return _provider_specialty_procedure_compatible(specialty, procedure_category, rules)


def dpc_mdc_icd_compatible(mdc_code: str, icd10: str, rules: list[dict[str, object]] | None = None) -> bool:
    return _dpc_mdc_icd_compatible(mdc_code, icd10, rules)


def _fraud_claim_allowed_violations(
    fraud_labels: pd.DataFrame | None,
    policy: dict[str, set[str]],
) -> dict[str, set[str]]:
    if fraud_labels is None or fraud_labels.empty or not {"claim_id", "fraud_type"}.issubset(fraud_labels.columns):
        return {}
    claim_policy: dict[str, set[str]] = {}
    columns = ["claim_id", "fraud_type"]
    columns.extend(
        column
        for column in (
            "fraud_subtype",
            "fraud_difficulty_scenario",
            "clinical_compatibility_enforced",
        )
        if column in fraud_labels.columns
    )
    for row in fraud_labels[columns].itertuples(index=False):
        claim_id = str(row.claim_id)
        allowed = set(policy.get(str(row.fraud_type), set()))
        raw_subtype = getattr(row, "fraud_subtype", "")
        fraud_subtype = "" if pd.isna(raw_subtype) else str(raw_subtype)
        if fraud_subtype:
            allowed.update(policy.get(f"{row.fraud_type}:{fraud_subtype}", set()))
        raw_scenario = getattr(row, "fraud_difficulty_scenario", "")
        scenario = "" if pd.isna(raw_scenario) else str(raw_scenario)
        compatibility_enforced = getattr(
            row,
            "clinical_compatibility_enforced",
            None,
        )
        explicitly_disabled = (
            isinstance(compatibility_enforced, (int, float, np.integer, np.floating))
            and not isinstance(compatibility_enforced, (bool, np.bool_))
            and np.isfinite(float(compatibility_enforced))
            and float(compatibility_enforced) == 0.0
        )
        if fraud_subtype and scenario and explicitly_disabled:
            allowed.update(
                policy.get(
                    f"{row.fraud_type}:{fraud_subtype}@{scenario}",
                    set(),
                )
            )
        claim_policy.setdefault(claim_id, set()).update(allowed)
    return claim_policy


def _classify_failed_examples(
    examples: pd.DataFrame | None,
    violation_id: str,
    fraud_claim_policy: dict[str, set[str]],
    rows_failed: int,
) -> tuple[int, int]:
    if rows_failed <= 0:
        return 0, 0
    if examples is None or examples.empty or "claim_id" not in examples.columns or not violation_id:
        return 0, int(rows_failed)
    expected = examples["claim_id"].astype(str).map(
        lambda claim_id: violation_id in fraud_claim_policy.get(claim_id, set())
    )
    expected_rows = int(expected.sum())
    return expected_rows, int(rows_failed - expected_rows)


def _diagnosis_procedure_compatible(icd10: str, procedure_category: str, rules: list[dict[str, object]] | None = None) -> bool:
    if rules:
        code = _normalize_icd10(icd10)
        category = _normalize_procedure_category(procedure_category)
        matched = [rule for rule in rules if code.startswith(_normalize_icd10(rule.get("diagnosis_prefix", "")))]
        if matched:
            allowed = {
                _normalize_procedure_category(value)
                for rule in matched
                for value in rule.get("compatible_procedure_categories", []) or []
            }
            return category in allowed
    chapter = icd10[:1].upper()
    category = procedure_category.lower()
    if category in {"consultation", "management", "laboratory", "imaging", "treatment", "injection", "emergency"}:
        return True
    if category == "surgery":
        return chapter in {"C", "D", "I", "K", "M", "N", "S", "T"}
    if category == "inpatient_base":
        return True
    return True


def _diagnosis_drug_compatible(icd10: str, drug_class: str, rules: list[dict[str, object]] | None = None) -> bool:
    code = icd10.upper().replace(".", "")
    drug = drug_class.lower()
    if rules:
        matched = [rule for rule in rules if code.startswith(_normalize_icd10(rule.get("diagnosis_prefix", "")))]
        if matched:
            allowed = {str(value).strip().lower() for rule in matched for value in rule.get("compatible_drug_classes", []) or []}
            return drug in allowed
    rules = {
        "antihypertensive": ("I10", "I11", "I12", "I13", "I15"),
        "antidiabetic": ("E10", "E11", "E12", "E13", "E14"),
        "cardiovascular": ("I",),
        "respiratory": ("J4", "J45"),
        "antibiotic": ("A", "B", "J0", "J1", "N10", "N30"),
        "analgesic": ("M", "S", "T"),
        "gastrointestinal": ("K",),
        "urology": ("N40", "N41", "N42"),
        "psychiatric": ("F",),
        "dermatology": ("L", "H10"),
    }
    prefixes = rules.get(drug)
    return True if prefixes is None else code.startswith(prefixes)


def _provider_specialty_procedure_compatible(specialty: str, procedure_category: str, rules: list[dict[str, object]] | None = None) -> bool:
    specialty = specialty.lower()
    category = _normalize_procedure_category(procedure_category)
    if rules:
        matched = [rule for rule in rules if str(rule.get("specialty", "")).strip().lower() == specialty]
        if matched:
            allowed = {
                _normalize_procedure_category(value)
                for rule in matched
                for value in rule.get("compatible_procedure_categories", []) or []
            }
            return category in allowed
    if category in {"consultation", "management", "laboratory", "imaging", "treatment", "emergency"}:
        return True
    if category == "surgery":
        return any(token in specialty for token in ["surgery", "orthopedics", "urology", "neurosurgery", "cardio"])
    if category == "inpatient_base":
        return specialty not in {"dermatology", "ophthalmology"}
    return True


def _dpc_mdc_icd_compatible(mdc_code: str, icd10: str, rules: list[dict[str, object]] | None = None) -> bool:
    code = icd10.upper().replace(".", "")
    mdc = str(mdc_code).zfill(2)
    official_mdcs = _official_dpc_mdcs_for_icd(code)
    if official_mdcs and mdc in official_mdcs:
        return True
    if rules:
        matched = [rule for rule in rules if str(rule.get("mdc_code", "")).zfill(2) == mdc]
        if matched:
            prefixes = tuple(_normalize_icd10(prefix) for rule in matched for prefix in rule.get("icd10_prefixes", []) or [])
            return code.startswith(prefixes)
    if official_mdcs:
        return False
    common = {
        "01": ("G", "I60", "I61", "I62", "I63", "I64"),
        "04": ("J",),
        "05": ("I",),
        "06": ("K",),
        "07": ("M", "S", "T"),
        "10": ("E",),
        "11": ("N",),
    }
    prefixes = common.get(mdc)
    return True if prefixes is None else code.startswith(prefixes)


@lru_cache(maxsize=1)
def _official_dpc_icd_mapping() -> pd.DataFrame:
    path = Path(__file__).resolve().parents[3] / "data" / "dpc_sheets" / "04_icd_mapping.csv"
    if not path.exists():
        return pd.DataFrame(columns=["mdc_code", "match_code", "is_wildcard"])
    mapping = pd.read_csv(path, dtype={"icd_code": "string"})
    if not {"mdc_code", "icd_code"}.issubset(mapping.columns):
        return pd.DataFrame(columns=["mdc_code", "match_code", "is_wildcard"])
    out = mapping[["mdc_code", "icd_code"]].dropna().copy()
    out["match_code"] = out["icd_code"].map(_normalize_icd10).str.replace("$", "", regex=False)
    out["is_wildcard"] = out["icd_code"].astype(str).str.contains("$", regex=False)
    out["mdc_code"] = out["mdc_code"].astype(str).str.zfill(2)
    return out


def _official_dpc_mdcs_for_icd(code: str) -> set[str]:
    mapping = _official_dpc_icd_mapping()
    if mapping.empty:
        return set()
    exact = mapping[(~mapping["is_wildcard"]) & (mapping["match_code"] == code)]
    wildcard = mapping[mapping["is_wildcard"] & mapping["match_code"].map(lambda prefix: code.startswith(str(prefix)))]
    return set(pd.concat([exact, wildcard], ignore_index=True)["mdc_code"].astype(str).str.zfill(2))


def _age_rule_failures(dx: pd.DataFrame, rules: list[dict[str, object]]) -> pd.DataFrame:
    if dx.empty:
        return dx.head(0)
    code = dx.get("icd10_code", dx.get("diagnosis_code", pd.Series("", index=dx.index))).astype(str).map(_normalize_icd10)
    age = pd.to_numeric(dx.get("age_at_diagnosis", dx.get("age", np.nan)), errors="coerce")
    failed = []
    for rule in rules:
        if "max_age_years" not in rule and "min_age_years" not in rule:
            continue
        applies = _prefix_mask(code, rule.get("icd10_prefixes", []))
        mask = applies & (age.isna() | (age < 0))
        if "max_age_years" in rule:
            mask |= applies & (age > float(rule["max_age_years"]))
        if "min_age_years" in rule:
            mask |= applies & (age < float(rule["min_age_years"]))
        if mask.any():
            part = dx.loc[mask].copy()
            part["failed_rule_id"] = str(rule.get("id", "age_rule"))
            failed.append(part)
    return pd.concat(failed, ignore_index=True) if failed else dx.head(0)


def _sex_rule_failures(dx: pd.DataFrame, rules: list[dict[str, object]]) -> pd.DataFrame:
    if dx.empty:
        return dx.head(0)
    code = dx.get("icd10_code", dx.get("diagnosis_code", pd.Series("", index=dx.index))).astype(str).map(_normalize_icd10)
    sex = dx.get("sex", pd.Series("", index=dx.index)).map(_normalize_sex)
    failed = []
    for rule in rules:
        allowed_raw = rule.get("allowed_sex")
        if not allowed_raw:
            continue
        allowed = {_normalize_sex(value) for value in allowed_raw}
        mask = _prefix_mask(code, rule.get("icd10_prefixes", [])) & ~sex.isin(allowed)
        if mask.any():
            part = dx.loc[mask].copy()
            part["failed_rule_id"] = str(rule.get("id", "sex_rule"))
            failed.append(part)
    return pd.concat(failed, ignore_index=True) if failed else dx.head(0)


def _prefix_mask(code: pd.Series, prefixes: object) -> pd.Series:
    prefix_tuple = tuple(_normalize_icd10(prefix) for prefix in (prefixes or []))
    if not prefix_tuple:
        return pd.Series(False, index=code.index)
    return code.map(lambda value: str(value).startswith(prefix_tuple))


def _normalize_icd10(code: object) -> str:
    return str(code or "").strip().upper().replace(".", "")


def _normalize_sex(value: object) -> str:
    text = str(value or "").strip().upper()
    if text in {"M", "MALE", "男"}:
        return "M"
    if text in {"F", "FEMALE", "女"}:
        return "F"
    return text


def _normalize_procedure_category(value: object) -> str:
    category = str(value or "").strip().lower()
    if category in {"laboratory", "lab", "imaging", "diagnostic_test", "diagnostic_imaging"}:
        return "test" if category in {"laboratory", "lab", "diagnostic_test"} else "imaging"
    if category in {"rehab", "rehabilitation"}:
        return "rehabilitation"
    return category


def _joined_rule_ids(failures: pd.DataFrame) -> str:
    if failures is None or failures.empty or "failed_rule_id" not in failures.columns:
        return ""
    return "|".join(sorted(set(failures["failed_rule_id"].astype(str))))


def _examples_json(examples: pd.DataFrame | None, n: int = 3) -> str:
    if examples is None or examples.empty:
        return ""
    keep = [c for c in ["claim_id", "patient_id", "provider_id", "icd10_code", "age_at_diagnosis", "claim_date", "birth_year", "mdc_code", "procedure_category", "drug_class", "provider_specialty", "failed_rule_id"] if c in examples.columns]
    if not keep:
        return ""
    return json.dumps(examples[keep].head(n).astype(str).to_dict(orient="records"), ensure_ascii=False)
