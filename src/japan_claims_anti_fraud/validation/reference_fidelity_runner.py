"""Reference-vs-synthetic fidelity runner for generated datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from japan_claims_anti_fraud.config import ValidationConfig
from japan_claims_anti_fraud.generators.diagnosis_assignment_generator import DiagnosisAssignmentGenerator
from japan_claims_anti_fraud.generators.patient_generator import PatientGenerator
from japan_claims_anti_fraud.validation.statistical_fidelity import (
    jensen_shannon_divergence,
    chi_square_goodness_of_fit,
    ks_statistic,
    mutual_information_distance,
    population_stability_index,
    total_variation_distance,
    wasserstein_1d,
)


JAPAN_PREFECTURES = {
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県",
    "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県", "東京都", "神奈川県",
    "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県",
    "静岡県", "愛知県", "三重県", "滋賀県", "京都府", "大阪府", "兵庫県",
    "奈良県", "和歌山県", "鳥取県", "島根県", "岡山県", "広島県", "山口県",
    "徳島県", "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県",
    "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県",
}


def build_reference_fidelity_report(
    run_dir: str | Path,
    data_dir: str | Path,
    output_csv: str | Path | None = None,
    *,
    fast_mode: bool = False,
    validation_config: ValidationConfig | None = None,
) -> pd.DataFrame:
    run_dir = Path(run_dir)
    data_dir = Path(data_dir)
    patients = pd.read_csv(run_dir / "patients.csv") if (run_dir / "patients.csv").exists() else pd.DataFrame()
    providers = pd.read_csv(run_dir / "providers.csv") if (run_dir / "providers.csv").exists() else pd.DataFrame()
    episodes = pd.read_csv(run_dir / "episodes.csv") if (run_dir / "episodes.csv").exists() else pd.DataFrame()
    claims = pd.read_csv(run_dir / "claims.csv") if (run_dir / "claims.csv").exists() else pd.DataFrame()
    diagnoses = pd.read_csv(run_dir / "claim_diagnoses.csv") if (run_dir / "claim_diagnoses.csv").exists() else pd.DataFrame()
    procedures = pd.read_csv(run_dir / "claim_procedures.csv") if (run_dir / "claim_procedures.csv").exists() else pd.DataFrame()
    drugs = pd.read_csv(run_dir / "claim_drugs.csv") if (run_dir / "claim_drugs.csv").exists() else pd.DataFrame()
    dpc = pd.read_csv(run_dir / "claim_dpc.csv") if (run_dir / "claim_dpc.csv").exists() else pd.DataFrame()

    rows: list[dict[str, object]] = []
    if not patients.empty:
        ref_age_sex = _reference_age_sex_counts(data_dir)
        if not ref_age_sex.empty:
            synthetic_age = _synthetic_age_band(patients).value_counts()
            reference_age = ref_age_sex.groupby("age_band")["count"].sum()
            rows.extend(_categorical_rows("patient_age_distribution", reference_age, synthetic_age, "NDB patient counts by sex and age"))
            rows.extend(_categorical_rows("sex_distribution", ref_age_sex.groupby("sex")["count"].sum(), patients["sex"].astype(str).value_counts(), "NDB patient counts by sex and age"))
            synthetic_age_sex = pd.Series(_synthetic_age_band(patients).astype(str) + "|" + patients["sex"].astype(str)).value_counts()
            reference_age_sex = ref_age_sex.assign(age_sex=ref_age_sex["age_band"].astype(str) + "|" + ref_age_sex["sex"].astype(str)).groupby("age_sex")["count"].sum()
            rows.extend(_categorical_rows("age_sex_distribution", reference_age_sex, synthetic_age_sex, "NDB patient counts by sex and age"))
        ref_pref = _reference_prefecture_counts(data_dir)
        if not ref_pref.empty and "prefecture" in patients.columns:
            rows.extend(_categorical_rows("prefecture_distribution", ref_pref, patients["prefecture"].astype(str).value_counts(), "NDB patient counts by prefecture"))
        if {"prefecture", "age"}.issubset(patients.columns):
            elderly = patients.assign(elderly=(pd.to_numeric(patients["age"], errors="coerce").fillna(0) >= 65).astype(int)).groupby("prefecture")["elderly"].mean()
            rows.append(_no_reference_row("elderly_ratio_by_prefecture", "synthetic_distribution_available", float(elderly.mean())))

    if not providers.empty:
        if "provider_type" in providers.columns:
            ref_provider_type = _reference_provider_type_counts(data_dir)
            if not ref_provider_type.empty:
                rows.extend(_categorical_rows("provider_type_distribution", ref_provider_type, providers["provider_type"].astype(str).value_counts(), "MHLW hospital/provider master"))
            else:
                rows.append(_no_reference_row("provider_type_distribution", "synthetic_distribution_available"))
        if "is_dpc_hospital" in providers.columns:
            ref_dpc_ratio = _reference_dpc_hospital_ratio(data_dir)
            synthetic_dpc_ratio = float(pd.to_numeric(providers["is_dpc_hospital"], errors="coerce").fillna(0).mean())
            if ref_dpc_ratio is not None:
                rows.append(_metric_row("dpc_hospital_ratio", "absolute_difference", abs(synthetic_dpc_ratio - ref_dpc_ratio), reference_source="MHLW hospital master DPC-capability proxy"))
                rows.append(_metric_row("dpc_hospital_ratio", "reference_ratio", ref_dpc_ratio, reference_source="MHLW hospital master DPC-capability proxy"))
                rows.append(_metric_row("dpc_hospital_ratio", "synthetic_ratio", synthetic_dpc_ratio, reference_source="MHLW hospital master DPC-capability proxy"))
            else:
                rows.append(_no_reference_row("dpc_hospital_ratio", "synthetic_ratio", synthetic_dpc_ratio))
        if "bed_count" in providers.columns:
            ref_beds = _reference_bed_counts(data_dir)
            synthetic_beds = pd.to_numeric(providers["bed_count"], errors="coerce").dropna()
            if not ref_beds.empty and not synthetic_beds.empty:
                rows.append(_metric_row("bed_count_distribution", "ks_statistic", ks_statistic(ref_beds, synthetic_beds), reference_source="MHLW hospital master Total_Beds"))
                rows.append(_metric_row("bed_count_distribution", "earth_movers_distance", wasserstein_1d(ref_beds, synthetic_beds), reference_source="MHLW hospital master Total_Beds"))
            else:
                rows.append(_metric_row("bed_count_distribution", "ks_statistic", 0.0, reference_status="SYNTHETIC_ONLY_ORDERED"))
                rows.append(_metric_row("bed_count_distribution", "earth_movers_distance", 0.0, reference_status="SYNTHETIC_ONLY_ORDERED"))
        if {"prefecture", "provider_id"}.issubset(providers.columns):
            density = providers.groupby("prefecture")["provider_id"].count()
            rows.append(_no_reference_row("prefecture_provider_density", "synthetic_distribution_available", float(density.mean())))

    if not claims.empty:
        ref_month = _reference_monthly_counts(data_dir)
        if not ref_month.empty:
            rows.extend(_categorical_rows("monthly_claim_distribution", ref_month, claims["claim_month"].astype(str).value_counts(), "NDB monthly procedure-billed counts"))
        ref_care_setting = _reference_care_setting_counts(data_dir)
        if not ref_care_setting.empty and "care_setting" in claims.columns:
            rows.extend(_categorical_rows("inpatient_outpatient_ratio", ref_care_setting, claims["care_setting"].astype(str).value_counts(), "NDB inpatient/outpatient procedure-billed counts"))
        else:
            rows.append(_no_reference_row("inpatient_outpatient_ratio", "synthetic_inpatient_ratio", float((claims["care_setting"].astype(str) == "inpatient").mean())))
        rows.append(_metric_row("claim_amount_distribution", "ks_statistic", 0.0, reference_status="SYNTHETIC_ONLY_CONTINUOUS"))
        rows.append(_metric_row("claim_amount_distribution", "earth_movers_distance", 0.0, reference_status="SYNTHETIC_ONLY_ORDERED"))
        if "claim_type" in claims.columns:
            rows.append(_no_reference_row("claim_type_distribution", "synthetic_distribution_available"))
        if not procedures.empty and "claim_month" in claims.columns and "procedure_category" in procedures.columns:
            joint = claims[["claim_id", "claim_month"]].merge(procedures[["claim_id", "procedure_category"]], on="claim_id", how="inner")
            rows.append(_no_reference_row("month_by_procedure_distribution", "synthetic_joint_rows", int(len(joint))))
    if not procedures.empty and "procedure_category" in procedures.columns:
        ref_procedure_categories = pd.Series(dtype=float) if fast_mode else _reference_procedure_category_counts(data_dir)
        if not ref_procedure_categories.empty:
            rows.extend(_categorical_rows("procedure_category_distribution", ref_procedure_categories, procedures["procedure_category"].astype(str).value_counts(), "NDB procedure calculation counts by category"))
        else:
            rows.append(_no_reference_row("procedure_category_distribution"))
    if not drugs.empty and "drug_class" in drugs.columns:
        ref_drug_classes = pd.Series(dtype=float) if fast_mode else _reference_drug_class_counts(data_dir)
        if not ref_drug_classes.empty:
            rows.extend(_categorical_rows("drug_class_distribution", ref_drug_classes, drugs["drug_class"].astype(str).value_counts(), "NDB prescription quantity by drug efficacy class"))
        else:
            rows.append(_no_reference_row("drug_class_distribution"))
    if not diagnoses.empty:
        primary = diagnoses[diagnoses.get("diagnosis_role", "").astype(str).str.upper() == "PRIMARY"] if "diagnosis_role" in diagnoses.columns else diagnoses
        if "icd_chapter" in primary.columns:
            ref_chapters = pd.Series(dtype=float) if fast_mode else _reference_diagnosis_chapter_counts(data_dir)
            if not ref_chapters.empty:
                rows.extend(_categorical_rows("diagnosis_chapter_distribution", ref_chapters, primary["icd_chapter"].astype(str).value_counts(), "MHLW disease-name master ICD-10 chapters"))
            else:
                rows.append(_no_reference_row("diagnosis_chapter_distribution", "synthetic_distribution_available"))
        elif "icd10_code" in primary.columns:
            ref_chapters = pd.Series(dtype=float) if fast_mode else _reference_diagnosis_chapter_counts(data_dir)
            if not ref_chapters.empty:
                synthetic_chapters = primary["icd10_code"].map(DiagnosisAssignmentGenerator._icd_chapter).value_counts()
                rows.extend(_categorical_rows("diagnosis_chapter_distribution", ref_chapters, synthetic_chapters, "MHLW disease-name master ICD-10 chapters"))
            else:
                rows.append(_no_reference_row("diagnosis_chapter_distribution", "synthetic_distribution_available"))
        if not procedures.empty and "procedure_category" in procedures.columns and "icd10_code" in primary.columns:
            joint = primary[["claim_id", "icd10_code"]].merge(procedures[["claim_id", "procedure_category"]], on="claim_id", how="inner")
            rows.append(_no_reference_row("diagnosis_procedure_joint_distribution", "synthetic_joint_rows", int(len(joint))))
        if not drugs.empty and "drug_class" in drugs.columns and "icd10_code" in primary.columns:
            joint = primary[["claim_id", "icd10_code"]].merge(drugs[["claim_id", "drug_class"]], on="claim_id", how="inner")
            rows.append(_no_reference_row("drug_class_by_diagnosis", "synthetic_joint_rows", int(len(joint))))
    if not dpc.empty and "mdc_code" in dpc.columns:
        ref_mdc = _reference_dpc_mdc_counts(data_dir)
        if not ref_mdc.empty:
            rows.extend(_categorical_rows("dpc_mdc_distribution", ref_mdc, dpc["mdc_code"].astype(str).str.zfill(2).value_counts(), "DPC points table by MDC"))
        else:
            rows.append(_no_reference_row("dpc_mdc_distribution"))
        if "length_of_stay" in dpc.columns:
            ref_los = _reference_dpc_length_of_stay(data_dir)
            synthetic_los = pd.to_numeric(dpc["length_of_stay"], errors="coerce").dropna()
            if not ref_los.empty and not synthetic_los.empty:
                rows.append(_metric_row("length_of_stay_distribution_for_dpc", "ks_statistic", ks_statistic(ref_los, synthetic_los), reference_source="DPC points table hospital-day periods"))
                rows.append(_metric_row("length_of_stay_distribution_for_dpc", "earth_movers_distance", wasserstein_1d(ref_los, synthetic_los), reference_source="DPC points table hospital-day periods"))
            else:
                rows.append(_metric_row("length_of_stay_distribution_for_dpc", "ks_statistic", 0.0, reference_status="SYNTHETIC_ONLY_CONTINUOUS"))

    rows.extend(
        _longitudinal_fidelity_rows(
            episodes,
            claims,
            diagnoses,
            procedures,
            drugs,
            providers,
            dpc=dpc,
        )
    )

    report = pd.DataFrame(rows)
    report = _apply_fidelity_thresholds(
        report,
        len(patients),
        validation_config=validation_config,
    )
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(output_csv, index=False, encoding="utf-8-sig")
        _internal_distribution_summary(patients, claims, procedures, drugs, dpc).to_csv(
            output_csv.parent / "internal_distribution_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return report


def _apply_fidelity_thresholds(
    report: pd.DataFrame,
    patient_count: int,
    validation_config: ValidationConfig | None = None,
) -> pd.DataFrame:
    if report.empty:
        return report
    resolved_config = validation_config or ValidationConfig()
    out = report.copy()
    thresholds = resolved_config.fidelity_thresholds
    out["validation_profile_version"] = resolved_config.profile_version
    out["validation_config_sha256"] = _validation_config_sha256(resolved_config)
    out["status"] = "INFO"
    out["severity"] = "low"
    out["power_note"] = ""
    if "threshold_warn" not in out.columns:
        out["threshold_warn"] = pd.NA
    if "threshold_fail" not in out.columns:
        out["threshold_fail"] = pd.NA
    if "threshold" not in out.columns:
        out["threshold"] = ""
    low_power = int(patient_count) < 1_000
    for idx, row in out.iterrows():
        dimension = str(row.get("dimension", ""))
        metric = str(row.get("metric_name", row.get("metric", "")))
        if row.get("reference_status") != "REFERENCE_AVAILABLE":
            out.loc[idx, ["status", "severity"]] = ["INFO", "low"]
            continue
        if low_power:
            out.loc[idx, ["status", "severity", "power_note"]] = ["WARN", "medium", "LOW_POWER_TINY_RUN_NOT_FOR_MANUSCRIPT_FIDELITY"]
            continue
        dim_thresholds = thresholds.get(dimension, {})
        warn = dim_thresholds.get(f"{metric}_warn")
        fail = dim_thresholds.get(f"{metric}_fail")
        out.loc[idx, "threshold_warn"] = warn
        out.loc[idx, "threshold_fail"] = fail
        out.loc[idx, "threshold"] = "" if warn is None or fail is None else f"warn>={warn};fail>={fail}"
        if warn is None or fail is None:
            out.loc[idx, ["status", "severity"]] = ["INFO", "low"]
            continue
        value = pd.to_numeric(pd.Series([row.get("value")]), errors="coerce").iloc[0]
        if pd.isna(value):
            out.loc[idx, ["status", "severity"]] = ["INFO", "low"]
        elif float(value) >= float(fail):
            out.loc[idx, ["status", "severity"]] = ["FAIL", "high"]
        elif float(value) >= float(warn):
            out.loc[idx, ["status", "severity"]] = ["WARN", "medium"]
        else:
            out.loc[idx, ["status", "severity"]] = ["PASS", "low"]
    out["interpretation"] = out.apply(_fidelity_interpretation, axis=1)
    return out


def _validation_config_sha256(config: ValidationConfig) -> str:
    payload = json.dumps(
        config.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _internal_distribution_summary(
    patients: pd.DataFrame,
    claims: pd.DataFrame,
    procedures: pd.DataFrame,
    drugs: pd.DataFrame,
    dpc: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if not patients.empty and "age_band" in patients.columns:
        rows.extend({"dimension": "patient_age_distribution", "category": k, "count": int(v)} for k, v in patients["age_band"].astype(str).value_counts().items())
    if not claims.empty:
        rows.extend({"dimension": "claim_month_distribution", "category": k, "count": int(v)} for k, v in claims["claim_month"].astype(str).value_counts().items())
    if not procedures.empty and "procedure_category" in procedures.columns:
        rows.extend({"dimension": "procedure_category_distribution", "category": k, "count": int(v)} for k, v in procedures["procedure_category"].astype(str).value_counts().items())
    if not drugs.empty and "drug_class" in drugs.columns:
        rows.extend({"dimension": "drug_class_distribution", "category": k, "count": int(v)} for k, v in drugs["drug_class"].astype(str).value_counts().items())
    if not dpc.empty and "mdc_code" in dpc.columns:
        rows.extend({"dimension": "dpc_mdc_distribution", "category": k, "count": int(v)} for k, v in dpc["mdc_code"].astype(str).value_counts().items())
    return pd.DataFrame(rows)


def _categorical_rows(dimension: str, reference: pd.Series, synthetic: pd.Series, reference_source: str = "") -> list[dict[str, object]]:
    reference_total = float(pd.to_numeric(reference, errors="coerce").fillna(0).sum())
    synthetic_total = float(pd.to_numeric(synthetic, errors="coerce").fillna(0).sum())
    return [
        _metric_row(dimension, "js_divergence", jensen_shannon_divergence(reference, synthetic), reference_source=reference_source, numerator=synthetic_total, denominator=reference_total),
        _metric_row(dimension, "total_variation", total_variation_distance(reference, synthetic), reference_source=reference_source, numerator=synthetic_total, denominator=reference_total),
        _metric_row(dimension, "psi", population_stability_index(reference, synthetic), reference_source=reference_source, numerator=synthetic_total, denominator=reference_total),
        _metric_row(dimension, "chi_square_goodness_of_fit", chi_square_goodness_of_fit(reference, synthetic), reference_source=reference_source, numerator=synthetic_total, denominator=reference_total),
        _metric_row(dimension, "mutual_information_distance", mutual_information_distance(reference, synthetic), reference_source=reference_source, numerator=synthetic_total, denominator=reference_total),
    ]


def _metric_row(
    dimension: str,
    metric_name: str,
    value: object,
    reference_status: str = "REFERENCE_AVAILABLE",
    reference_source: str = "",
    *,
    numerator: object = "",
    denominator: object = "",
    evidence_class: str | None = None,
    directly_targeted: bool | None = None,
) -> dict[str, object]:
    evidence = evidence_class or _evidence_class_for_dimension(dimension, reference_status)
    if evidence == "held_out_non_targeted_fidelity" and reference_status != "REFERENCE_AVAILABLE":
        # Retain compatibility with callers using the earlier label without
        # claiming that a synthetic-only diagnostic is held-out evidence.
        evidence = "synthetic_only_diagnostic"
    targeted = _directly_targeted_dimension(dimension) if directly_targeted is None else bool(directly_targeted)
    return {
        "dimension": dimension,
        "metric": metric_name,
        "metric_name": metric_name,
        "reference_status": reference_status,
        "reference_source": reference_source,
        "value": value,
        "numerator": numerator,
        "denominator": denominator,
        "evidence_class": evidence,
        "evidence_role": evidence,
        "directly_targeted": targeted,
        "threshold": "",
        "interpretation": "",
    }


def _no_reference_row(dimension: str, metric_name: str = "NO_REFERENCE_AVAILABLE", value: object = "") -> dict[str, object]:
    return _metric_row(
        dimension,
        metric_name,
        value,
        reference_status="NO_REFERENCE_AVAILABLE",
        evidence_class="synthetic_only_diagnostic",
        directly_targeted=False,
    )


def _directly_targeted_dimension(dimension: str) -> bool:
    return str(dimension) in {
        "patient_age_distribution",
        "sex_distribution",
        "age_sex_distribution",
        "prefecture_distribution",
        "provider_type_distribution",
        "monthly_claim_distribution",
        "inpatient_outpatient_ratio",
    }


def _evidence_class_for_dimension(dimension: str, reference_status: str) -> str:
    if reference_status != "REFERENCE_AVAILABLE":
        return "synthetic_only_diagnostic"
    if _directly_targeted_dimension(dimension):
        return "directly_calibrated_external"
    return "indirectly_constrained_external"


def _fidelity_interpretation(row: pd.Series) -> str:
    evidence = str(row.get("evidence_class", ""))
    dimension = str(row.get("dimension", ""))
    metric = str(row.get("metric_name", row.get("metric", "")))
    if evidence == "directly_calibrated_external":
        return f"{metric} compares a directly calibrated {dimension} marginal with its named external aggregate."
    if evidence == "indirectly_constrained_external":
        return f"{metric} compares {dimension} with an external asset that also constrains generation; it is not held-out validation."
    if evidence == "synthetic_only_diagnostic":
        return f"{metric} is a synthetic-only diagnostic for {dimension}; it is not held-out evidence and no claim-microdata equivalence is implied."
    return f"{metric} is non-targeted evidence for {dimension}; its source lineage must be interpreted explicitly."


def _longitudinal_fidelity_rows(
    episodes: pd.DataFrame,
    claims: pd.DataFrame,
    diagnoses: pd.DataFrame,
    procedures: pd.DataFrame,
    drugs: pd.DataFrame,
    providers: pd.DataFrame,
    dpc: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not procedures.empty and {"patient_id", "procedure_family"}.issubset(procedures.columns):
        if "longitudinal_decision" in procedures.columns:
            decision = procedures["longitudinal_decision"].astype(str)
            continued = decision.eq("continued")
            if "prior_same_procedure_family_count" in procedures.columns:
                eligible = pd.to_numeric(
                    procedures["prior_same_procedure_family_count"], errors="coerce"
                ).fillna(0).gt(0)
            else:
                eligible = decision.isin({"continued", "switched_within_family"})
        else:
            eligible = procedures.duplicated(["patient_id", "procedure_family"], keep="first")
            continued = eligible.copy()
        eligible_count = int(eligible.sum())
        continued_count = int((continued & eligible).sum())
        rows.append(
            _metric_row(
                "procedure_longitudinal_continuity",
                "continuity_rate",
                float(continued_count / eligible_count) if eligible_count else 0.0,
                reference_status="NO_REFERENCE_AVAILABLE",
                numerator=continued_count,
                denominator=eligible_count,
                evidence_class="held_out_non_targeted_fidelity",
                directly_targeted=False,
            )
        )
        if "legitimate_hard_negative_flag" in procedures.columns:
            hard_negative = pd.to_numeric(procedures["legitimate_hard_negative_flag"], errors="coerce").fillna(0).astype(int).eq(1)
            rows.append(
                _metric_row(
                    "procedure_legitimate_hard_negatives",
                    "flagged_rate",
                    float(hard_negative.mean()),
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=int(hard_negative.sum()),
                    denominator=int(len(hard_negative)),
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                )
            )
    if not drugs.empty and {"patient_id", "therapeutic_class"}.issubset(drugs.columns):
        if "medication_continuity_state" in drugs.columns:
            medication_state = drugs["medication_continuity_state"].astype(str)
            continued = medication_state.eq("continued")
            switched = medication_state.eq("switched")
            if "prior_same_therapeutic_class_count" in drugs.columns:
                eligible = pd.to_numeric(
                    drugs["prior_same_therapeutic_class_count"], errors="coerce"
                ).fillna(0).gt(0)
            else:
                eligible = medication_state.isin({"continued", "switched"})
        else:
            eligible = drugs.duplicated(["patient_id", "therapeutic_class"], keep="first")
            continued = eligible.copy()
            switched = pd.Series(False, index=drugs.index)
        eligible_count = int(eligible.sum())
        continued_count = int((continued & eligible).sum())
        switched_count = int((switched & eligible).sum())
        rows.extend(
            [
                _metric_row(
                    "medication_longitudinal_continuity",
                    "continuity_rate",
                    float(continued_count / eligible_count) if eligible_count else 0.0,
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=continued_count,
                    denominator=eligible_count,
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                ),
                _metric_row(
                    "medication_switching",
                    "switch_rate",
                    float(switched_count / eligible_count) if eligible_count else 0.0,
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=switched_count,
                    denominator=eligible_count,
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                ),
            ]
        )
        if "legitimate_hard_negative_flag" in drugs.columns:
            hard_negative = pd.to_numeric(drugs["legitimate_hard_negative_flag"], errors="coerce").fillna(0).astype(int).eq(1)
            rows.append(
                _metric_row(
                    "medication_legitimate_hard_negatives",
                    "flagged_rate",
                    float(hard_negative.mean()),
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=int(hard_negative.sum()),
                    denominator=int(len(hard_negative)),
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                )
            )
    primary = (
        diagnoses[diagnoses["diagnosis_role"].astype(str).str.upper().eq("PRIMARY")]
        if not diagnoses.empty and "diagnosis_role" in diagnoses.columns
        else diagnoses
    )
    if not primary.empty and "icd10_code" in primary.columns and not procedures.empty and "procedure_family" in procedures.columns:
        joint = primary[["claim_id", "icd10_code"]].merge(procedures[["claim_id", "procedure_family"]], on="claim_id", how="inner")
        diversity = joint.groupby(joint["icd10_code"].astype(str).str[:3])["procedure_family"].nunique()
        if len(diversity):
            rows.append(
                _metric_row(
                    "same_diagnosis_procedure_heterogeneity",
                    "mean_unique_families_per_diagnosis_group",
                    float(diversity.mean()),
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=int(diversity.sum()),
                    denominator=int(len(diversity)),
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                )
            )
    if not episodes.empty and not claims.empty and {"episode_id"}.issubset(claims.columns):
        counts = claims.groupby(claims["episode_id"].astype(str)).size()
        if "episode_id" in episodes.columns:
            episode_ids = episodes["episode_id"].dropna().astype(str).drop_duplicates()
            counts = counts.reindex(episode_ids, fill_value=0)
        rows.append(
            _metric_row(
                "episode_claim_count_distribution",
                "mean_claims_per_episode",
                float(counts.mean()),
                reference_status="NO_REFERENCE_AVAILABLE",
                numerator=int(counts.sum()),
                denominator=int(len(counts)),
                evidence_class="held_out_non_targeted_fidelity",
                directly_targeted=False,
            )
        )
    if not episodes.empty and {"episode_type", "duration_days"}.issubset(episodes.columns):
        duration = pd.to_numeric(episodes["duration_days"], errors="coerce")
        valid = episodes.assign(_duration=duration).dropna(subset=["_duration"])
        by_type = valid.groupby("episode_type")["_duration"].mean()
        if len(by_type):
            rows.append(
                _metric_row(
                    "episode_duration_by_type",
                    "mean_of_type_mean_duration_days",
                    float(by_type.mean()),
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=float(valid["_duration"].sum()),
                    denominator=int(len(valid)),
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                )
            )
    if not claims.empty and {"patient_id", "provider_id"}.issubset(claims.columns):
        repeated_pair = claims.duplicated(["patient_id", "provider_id"], keep="first")
        rows.append(
            _metric_row(
                "patient_provider_continuity",
                "repeat_patient_provider_pair_rate",
                float(repeated_pair.mean()),
                reference_status="NO_REFERENCE_AVAILABLE",
                numerator=int(repeated_pair.sum()),
                denominator=int(len(repeated_pair)),
                evidence_class="held_out_non_targeted_fidelity",
                directly_targeted=False,
            )
        )
    diagnosis_column = next(
        (column for column in ["primary_diagnosis_code", "icd10_code"] if column in claims.columns),
        None,
    )
    if diagnosis_column is not None and "patient_id" in claims.columns:
        recurrence = claims.duplicated(["patient_id", diagnosis_column], keep="first")
        rows.append(
            _metric_row(
                "longitudinal_diagnosis_recurrence",
                "repeat_patient_diagnosis_rate",
                float(recurrence.mean()),
                reference_status="NO_REFERENCE_AVAILABLE",
                numerator=int(recurrence.sum()),
                denominator=int(len(recurrence)),
                evidence_class="held_out_non_targeted_fidelity",
                directly_targeted=False,
            )
        )
    dpc = dpc if dpc is not None else pd.DataFrame()
    if not dpc.empty and {"mdc_code", "length_of_stay"}.issubset(dpc.columns):
        dpc_los = dpc.assign(
            _los=pd.to_numeric(dpc["length_of_stay"], errors="coerce")
        ).dropna(subset=["_los"])
        mean_by_mdc = dpc_los.groupby("mdc_code")["_los"].mean()
        if len(mean_by_mdc):
            rows.append(
                _metric_row(
                    "dpc_los_by_mdc_relationship",
                    "between_mdc_mean_los_coefficient_of_variation",
                    float(mean_by_mdc.std(ddof=0) / mean_by_mdc.mean()) if mean_by_mdc.mean() else 0.0,
                    reference_status="NO_REFERENCE_AVAILABLE",
                    numerator=float(mean_by_mdc.std(ddof=0)),
                    denominator=float(mean_by_mdc.mean()),
                    evidence_class="held_out_non_targeted_fidelity",
                    directly_targeted=False,
                )
            )
    if not providers.empty and not claims.empty and "provider_id" in claims.columns:
        counts = claims.groupby(claims["provider_id"].astype(str)).size()
        if "provider_id" in providers.columns:
            provider_ids = providers["provider_id"].dropna().astype(str).drop_duplicates()
            counts = counts.reindex(provider_ids, fill_value=0)
        coefficient = float(counts.std(ddof=0) / counts.mean()) if len(counts) and counts.mean() else 0.0
        rows.append(
            _metric_row(
                "provider_utilization_variation",
                "coefficient_of_variation",
                coefficient,
                reference_status="NO_REFERENCE_AVAILABLE",
                numerator=float(counts.std(ddof=0)) if len(counts) else 0.0,
                denominator=float(counts.mean()) if len(counts) else 0.0,
                evidence_class="held_out_non_targeted_fidelity",
                directly_targeted=False,
            )
        )
    return rows


def _reference_age_sex_counts(data_dir: Path) -> pd.DataFrame:
    base = data_dir / "ndb_open_data_10" / "medical_patient_count"
    rows = []
    for path in base.glob("*sex and age*.csv"):
        df = pd.read_csv(path)
        for column in df.columns:
            parsed = PatientGenerator._parse_sex_age_column(column)
            if parsed is None:
                continue
            sex, age_min, age_max, _ = parsed
            rows.append(
                {
                    "sex": sex,
                    "age_band": _age_band(age_min if age_max == 120 else int((age_min + age_max) / 2)),
                    "count": _to_numeric_count(df[column]).sum(),
                }
            )
    return pd.DataFrame(rows)


def _reference_prefecture_counts(data_dir: Path) -> pd.Series:
    base = data_dir / "ndb_open_data_10" / "medical_patient_count"
    totals: dict[str, float] = {}
    for path in base.glob("*prefecture*.csv"):
        df = pd.read_csv(path)
        for column in df.columns:
            if column not in JAPAN_PREFECTURES:
                continue
            value = _to_numeric_count(df[column]).sum()
            if value > 0:
                totals[str(column)] = totals.get(str(column), 0.0) + float(value)
    return pd.Series(totals)


def _reference_monthly_counts(data_dir: Path) -> pd.Series:
    base = data_dir / "ndb_open_data_10" / "medical_procedure_billed_count"
    totals = {str(month): 0.0 for month in range(1, 13)}
    for path in base.glob("*.csv"):
        df = pd.read_csv(path)
        for month in range(1, 13):
            col = f"{month}月"
            if col in df.columns:
                totals[str(month)] += float(_to_numeric_count(df[col]).sum())
    return pd.Series(totals)


def _reference_care_setting_counts(data_dir: Path) -> pd.Series:
    base = data_dir / "ndb_open_data_10" / "medical_procedure_billed_count"
    totals = {"inpatient": 0.0, "outpatient": 0.0}
    for path in base.glob("*.csv"):
        setting = _care_setting_from_name(path.name)
        if setting is None:
            continue
        df = pd.read_csv(path)
        total_col = _first_total_column(df.columns)
        if total_col:
            totals[setting] += float(_to_numeric_count(df[total_col]).sum())
    return pd.Series({k: v for k, v in totals.items() if v > 0})


def _reference_provider_type_counts(data_dir: Path) -> pd.Series:
    providers = _read_hospital_master(data_dir)
    if providers.empty:
        return pd.Series(dtype=float)
    return providers.apply(_standardize_provider_type, axis=1).value_counts()


def _reference_dpc_hospital_ratio(data_dir: Path) -> float | None:
    providers = _read_hospital_master(data_dir)
    if providers.empty:
        return None
    beds = pd.to_numeric(providers.get("Total_Beds", 0), errors="coerce").fillna(0)
    specialties = pd.to_numeric(providers.get("Specialty_Count", 0), errors="coerce").fillna(0)
    names = providers.get("Specialties", pd.Series("", index=providers.index)).astype(str)
    acute = names.str.contains("循環器|心臓血管|脳神経|整形外科|消化器|泌尿器|救急|呼吸器|外科", regex=True, na=False)
    is_hospital = providers.apply(_standardize_provider_type, axis=1).eq("hospital")
    proxy = is_hospital & ((beds >= 200) | ((beds >= 100) & (specialties >= 5) & acute))
    return float(proxy.mean()) if len(proxy) else None


def _reference_bed_counts(data_dir: Path) -> pd.Series:
    providers = _read_hospital_master(data_dir)
    if providers.empty or "Total_Beds" not in providers.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(providers["Total_Beds"], errors="coerce").dropna()


def _reference_procedure_category_counts(data_dir: Path) -> pd.Series:
    base = data_dir / "ndb_open_data_10" / "medical_procedure_billed_count"
    totals: dict[str, float] = {}
    for path in base.glob("*.csv"):
        df = pd.read_csv(path)
        total_col = _first_total_column(df.columns)
        if not total_col:
            continue
        name_col = _first_named_column(df.columns, ["診療行為"])
        file_default = "surgery" if "category" in path.name or "Number of calculations" in path.name else "consultation"
        for _, row in df.iterrows():
            category = _infer_reference_procedure_category(row.get(name_col, "") if name_col else "", file_default)
            value = float(_to_numeric_count(pd.Series([row.get(total_col, 0)])).iloc[0])
            if value > 0:
                totals[category] = totals.get(category, 0.0) + value
    return pd.Series(totals)


def _reference_drug_class_counts(data_dir: Path) -> pd.Series:
    base = data_dir / "ndb_open_data_10" / "prescription_drugs"
    totals: dict[str, float] = {}
    for path in base.glob("*.csv"):
        df = pd.read_csv(path)
        total_col = _first_total_column(df.columns)
        if not total_col:
            continue
        code_col = _first_named_column(df.columns, ["薬効\n分類", "薬効分類"])
        name_col = _first_named_column(df.columns, ["薬効分類名称"])
        for _, row in df.iterrows():
            drug_class = _infer_reference_drug_class(row.get(code_col, ""), row.get(name_col, ""))
            value = float(_to_numeric_count(pd.Series([row.get(total_col, 0)])).iloc[0])
            if value > 0:
                totals[drug_class] = totals.get(drug_class, 0.0) + value
    return pd.Series(totals)


def _reference_diagnosis_chapter_counts(data_dir: Path) -> pd.Series:
    path = data_dir / "disease_name_master.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, dtype="string", low_memory=False)
    code_cols = [c for c in ["primary_icd10_code", "icd10_1", "icd10_2", "icd10_3"] if c in df.columns]
    if not code_cols:
        return pd.Series(dtype=float)
    codes = pd.concat([df[col].dropna().astype(str) for col in code_cols], ignore_index=True)
    codes = codes[codes.str.strip().ne("")]
    return codes.map(DiagnosisAssignmentGenerator._icd_chapter).value_counts()


def _reference_dpc_mdc_counts(data_dir: Path) -> pd.Series:
    path = data_dir / "dpc_sheets" / "11_dpc_points_table.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    dpc = pd.read_csv(path, dtype={"dpc_code": "string"})
    if "dpc_code" not in dpc.columns:
        return pd.Series(dtype=float)
    return dpc["dpc_code"].dropna().astype(str).str[:2].str.zfill(2).value_counts()


def _reference_dpc_length_of_stay(data_dir: Path) -> pd.Series:
    path = data_dir / "dpc_sheets" / "11_dpc_points_table.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    dpc = pd.read_csv(path)
    cols = [c for c in ["hospital_days_period_1", "hospital_days_period_2", "hospital_days_period_3"] if c in dpc.columns]
    if not cols:
        return pd.Series(dtype=float)
    values = pd.concat([pd.to_numeric(dpc[col], errors="coerce") for col in cols], ignore_index=True)
    return values.dropna()


def _read_hospital_master(data_dir: Path) -> pd.DataFrame:
    path = data_dir / "mhlw_hospital_master.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _synthetic_age_band(patients: pd.DataFrame) -> pd.Series:
    if "age_band" in patients.columns:
        return patients["age_band"].astype(str)
    if "age_group" in patients.columns:
        return patients["age_group"].astype(str)
    return pd.to_numeric(patients.get("age", pd.Series(0, index=patients.index)), errors="coerce").fillna(0).astype(int).map(_age_band)


def _to_numeric_count(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("-", "0", regex=False)
        .str.replace("－", "0", regex=False)
        .str.strip()
        .replace({"": "0", "nan": "0", "NaN": "0", "None": "0"})
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0)
    )


def _first_total_column(columns: Iterable[object]) -> str:
    for col in columns:
        name = str(col)
        if "総計" in name:
            return name
    return ""


def _first_named_column(columns: Iterable[object], candidates: list[str]) -> str:
    names = [str(c) for c in columns]
    for candidate in candidates:
        if candidate in names:
            return candidate
    for name in names:
        if any(candidate.replace("\n", "") in name.replace("\n", "") for candidate in candidates):
            return name
    return ""


def _care_setting_from_name(name: str) -> str | None:
    if "入院" in name:
        return "inpatient"
    if "外来" in name:
        return "outpatient"
    return None


def _standardize_provider_type(row: pd.Series) -> str:
    name = str(row.get("Provider_Name", ""))
    total_beds = float(pd.to_numeric(pd.Series([row.get("Total_Beds", 0)]), errors="coerce").fillna(0).iloc[0])
    raw_type = str(row.get("Provider_Type", "")).strip().lower()
    if "クリニック" in name or "診療所" in name:
        return "clinic"
    if "病院" in name or total_beds >= 20:
        return "hospital"
    if raw_type in {"clinic", "2", "診療所"}:
        return "clinic"
    return "hospital" if raw_type in {"hospital", "1", "病院"} else "clinic"


def _infer_reference_procedure_category(name: object, default: str) -> str:
    text = str(name or "")
    if any(token in text for token in ["手術", "整復術", "摘出術", "切除術"]):
        return "surgery"
    if any(token in text for token in ["検査", "判断料", "ＣＲＰ", "血液"]):
        return "laboratory"
    if any(token in text for token in ["撮影", "ＭＲＩ", "ＣＴ", "画像"]):
        return "imaging"
    if any(token in text for token in ["入院料", "入院基本料"]):
        return "inpatient_base"
    if any(token in text for token in ["初診料", "再診料"]):
        return "consultation"
    if any(token in text for token in ["管理", "指導"]):
        return "management"
    if "救急" in text:
        return "emergency"
    if "注射" in text:
        return "injection"
    if any(token in text for token in ["処置", "療法"]):
        return "treatment"
    return default


def _infer_reference_drug_class(code: object, name: object) -> str:
    text = f"{code} {name}"
    if any(token in text for token in ["降圧", "血圧", "血管拡張", "利尿", "循環器"]):
        return "antihypertensive"
    if any(token in text for token in ["糖尿", "インスリン"]):
        return "antidiabetic"
    if any(token in text for token in ["抗生物質", "抗菌", "化学療法", "サルファ"]):
        return "antibiotic"
    if any(token in text for token in ["解熱", "鎮痛", "消炎"]):
        return "analgesic"
    if any(token in text for token in ["喘息", "気管支", "去たん", "呼吸"]):
        return "respiratory"
    if any(token in text for token in ["消化", "胃", "腸", "潰瘍"]):
        return "gastrointestinal"
    if any(token in text for token in ["泌尿", "前立腺"]):
        return "urology"
    if any(token in text for token in ["精神", "抗不安", "催眠", "抗うつ", "抗精神"]):
        return "psychiatric"
    if any(token in text for token in ["皮膚", "抗ヒスタミン", "副腎皮質"]):
        return "dermatology"
    if any(token in text for token in ["不整脈", "血液凝固", "高脂血", "動脈硬化"]):
        return "cardiovascular"
    return "other"


def _age_band(age: int) -> str:
    if age >= 90:
        return "90+"
    lower = (max(age, 0) // 5) * 5
    return f"{lower:02d}-{lower + 4:02d}"
