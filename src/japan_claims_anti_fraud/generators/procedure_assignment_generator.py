"""
ProcedureAssignmentGenerator
============================

Creates claim_procedures.csv and updates claims.total_points/total_cost_yen for
the clean synthetic Japanese anti-fraud claims baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import (
    diagnosis_procedure_compatible,
    load_clinical_rule_files,
    provider_specialty_procedure_compatible,
)
from japan_claims_anti_fraud.generators.simulation_assumptions import (
    assumption_rows,
    first_finite_attribute,
    stable_unit_interval,
    write_assumption_manifest,
)

_CATALOG_CACHE: dict[tuple[str, int], dict[str, dict[str, object]]] = {}


@dataclass(frozen=True)
class ProcedureAssignmentConfig:
    random_seed: int = 2024
    procedure_id_prefix: str = "CPR"
    cost_yen_per_point: int = 10
    chronic_management_probability: float = 0.35
    followup_test_probability: float = 0.12
    consultation_test_probability: float = 0.08
    dpc_supporting_procedure_probability: float = 0.18
    dpc_surgery_probability: float = 0.22
    inpatient_surgery_probability: float = 0.30
    longitudinal_continuity_probability: float = 0.70
    procedure_switch_probability: float = 0.12
    escalation_probability: float = 0.18
    elective_discontinuation_probability: float = 0.08
    patient_heterogeneity_strength: float = 0.24
    legitimate_high_utilization_min_prior_claims: int = 3
    assumption_manifest_path: str | None = None
    max_actions: int | None = None


class ProcedureAssignmentGenerator:
    REQUIRED_CLAIM_COLUMNS = {
        "claim_id", "episode_id", "patient_id", "provider_id", "claim_date", "care_setting",
        "claim_type", "selected_specialty", "total_points", "total_cost_yen",
    }
    REQUIRED_DIAGNOSIS_COLUMNS = {"claim_id", "diagnosis_code", "icd10_code", "diagnosis_role", "is_chronic"}
    REQUIRED_ACTION_COLUMNS = {"medical_action_code", "short_name_ja", "points"}
    CLAIM_PROCEDURE_COLUMNS = [
        "claim_procedure_id", "claim_id", "patient_id", "provider_id", "procedure_code",
        "procedure_name_ja", "procedure_name_en", "procedure_category", "quantity",
        "points_per_unit", "total_points", "service_date", "care_setting", "is_addon",
        "is_surgery", "is_test", "is_consultation", "procedure_family", "procedure_intensity",
        "diagnosis_chapter", "provider_specialty", "compatibility_fallback_reason",
        "episode_position", "prior_patient_claim_count", "prior_same_diagnosis_count",
        "prior_same_procedure_family_count", "longitudinal_decision",
        "clinical_context_score", "legitimate_hard_negative_flag",
        "simulation_assumption_id",
    ]

    def __init__(
        self,
        claims_csv: str | Path,
        claim_diagnoses_csv: str | Path,
        medical_action_master_csv: str | Path,
        config: Optional[ProcedureAssignmentConfig] = None,
        patients_csv: str | Path | None = None,
        episodes_csv: str | Path | None = None,
    ) -> None:
        self.claims_csv = Path(claims_csv)
        self.claim_diagnoses_csv = Path(claim_diagnoses_csv)
        self.medical_action_master_csv = Path(medical_action_master_csv)
        self.patients_csv = Path(patients_csv) if patients_csv is not None else None
        self.episodes_csv = Path(episodes_csv) if episodes_csv is not None else None
        self.config = config or ProcedureAssignmentConfig()
        self.rng = np.random.default_rng(self.config.random_seed)
        self._assert_files_exist([self.claims_csv, self.claim_diagnoses_csv, self.medical_action_master_csv])
        self.claims = self._load_claims()
        self.primary_diagnoses = self._load_primary_diagnoses()
        self.patient_context = self._load_patient_context()
        self.episode_context = self._load_episode_context()
        self.catalog = self._build_catalog()
        self.clinical_rules = load_clinical_rule_files()

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        ctx = self._claim_context()
        if ctx[["diagnosis_code", "icd10_code", "is_chronic"]].isna().any().any():
            raise ValueError("Every claim must have a primary diagnosis before procedure assignment.")

        rows: list[tuple[object, ...]] = []
        seq = 1
        history: dict[str, dict[str, object]] = defaultdict(self._empty_history)
        ordered = ctx.sort_values(["patient_id", "claim_date", "claim_id"], kind="mergesort")
        for claim in ordered.itertuples(index=False):
            state = history[str(claim.patient_id)]
            context = self._history_context(claim, state)
            selected = self._action_keys_for_claim(claim, context)
            for action_key, fallback_reason in selected:
                action = self.catalog[action_key]
                decision = self._longitudinal_decision(action_key, action, state, context)
                rows.append(self._procedure_tuple(seq, claim, action, fallback_reason, context, decision))
                seq += 1
            self._update_history(state, claim, selected)

        procedures = pd.DataFrame.from_records(rows, columns=self.CLAIM_PROCEDURE_COLUMNS)
        updated_claims = self._apply_claim_totals(self.claims, procedures)
        self._validate_outputs(updated_claims, procedures)
        return updated_claims, procedures

    def generate_to_csv(
        self,
        updated_claims_csv: str | Path,
        claim_procedures_csv: str | Path,
        assumption_manifest_path: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        updated_claims_csv = Path(updated_claims_csv)
        claim_procedures_csv = Path(claim_procedures_csv)
        updated_claims_csv.parent.mkdir(parents=True, exist_ok=True)
        claim_procedures_csv.parent.mkdir(parents=True, exist_ok=True)
        updated_claims, procedures = self.generate()
        updated_claims.to_csv(updated_claims_csv, index=False, encoding="utf-8-sig")
        procedures.to_csv(claim_procedures_csv, index=False, encoding="utf-8-sig")
        manifest_path = assumption_manifest_path or self.config.assumption_manifest_path
        if manifest_path is not None:
            write_assumption_manifest(
                manifest_path,
                generator="procedure_assignment",
                seed=self.config.random_seed,
                assumptions=self.simulation_assumption_manifest(),
            )
        return updated_claims, procedures

    def simulation_assumption_manifest(self) -> list[dict[str, object]]:
        """Return every treatment-path probability as an explicit assumption."""

        definitions = [
            ("PROC_CHRONIC_MANAGEMENT", "chronic_management_probability", "Controls optional chronic management rows."),
            ("PROC_FOLLOWUP_TEST", "followup_test_probability", "Controls optional tests at follow-up."),
            ("PROC_CONSULT_TEST", "consultation_test_probability", "Controls optional tests at initial consultation."),
            ("PROC_DPC_SUPPORT", "dpc_supporting_procedure_probability", "Controls non-surgical DPC supporting actions."),
            ("PROC_DPC_SURGERY", "dpc_surgery_probability", "Controls compatible DPC surgery assignment."),
            ("PROC_INPATIENT_SURGERY", "inpatient_surgery_probability", "Controls compatible fee-for-service inpatient surgery."),
            ("PROC_CONTINUITY", "longitudinal_continuity_probability", "Controls persistence of compatible prior care patterns."),
            ("PROC_SWITCH", "procedure_switch_probability", "Controls bounded switching among compatible diagnostic actions."),
            ("PROC_ESCALATION", "escalation_probability", "Controls context-driven escalation for higher-acuity episodes."),
            ("PROC_DISCONTINUE", "elective_discontinuation_probability", "Controls discontinuation of optional repeated management actions."),
            ("PROC_HETEROGENEITY", "patient_heterogeneity_strength", "Adds stable patient-level variation within diagnosis/provider strata."),
        ]
        rows = [
            {"assumption_id": assumption_id, "parameter": parameter, "rationale": rationale}
            for assumption_id, parameter, rationale in definitions
        ]
        rows.extend(
            [
                {
                    "assumption_id": "PROC_HARD_NEGATIVE_THRESHOLD",
                    "parameter": "legitimate_high_utilization_min_prior_claims",
                    "rationale": "Flags compatible chronic or acute care after sustained prior utilization as a legitimate hard negative.",
                },
                {
                    "assumption_id": "PROC_CONTEXT_SCORE",
                    "value": "0.20*age + 0.25*comorbidity + 0.25*acute_setting + 0.15*episode_position + 0.15*prior_utilization",
                    "rationale": "Traceable bounded context score used only to vary compatible simulated care.",
                },
                {
                    "assumption_id": "PROC_TEST_SELECTION",
                    "value": "ICD-prefix family mapping; stable within-context 0.55 blood-test split; alternative branch for switching",
                    "rationale": "Deterministic compatible test-family selection heuristic, not an observed treatment rate.",
                },
                {
                    "assumption_id": "PROC_HISTORY_ORDER",
                    "value": "patient_id, claim_date, claim_id stable ascending order",
                    "rationale": "Defines the longitudinal history available to each simulated claim.",
                },
            ]
        )
        return assumption_rows("procedure_assignment", self.config, rows)

    def _load_claims(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.claims_csv,
            dtype={
                "claim_id": "string",
                "episode_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "primary_diagnosis_code": "string",
            },
        )
        missing = self.REQUIRED_CLAIM_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claims.csv is missing required column(s): {sorted(missing)}")
        df["claim_date"] = pd.to_datetime(df["claim_date"], errors="raise")
        df["total_points"] = pd.to_numeric(df["total_points"], errors="coerce").fillna(0.0)
        df["total_cost_yen"] = pd.to_numeric(df["total_cost_yen"], errors="coerce").fillna(0.0)
        return df.reset_index(drop=True)

    def _load_primary_diagnoses(self) -> pd.DataFrame:
        df = pd.read_csv(self.claim_diagnoses_csv, dtype={"claim_id": "string", "diagnosis_code": "string", "icd10_code": "string"})
        missing = self.REQUIRED_DIAGNOSIS_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claim_diagnoses.csv is missing required column(s): {sorted(missing)}")
        primary = df[df["diagnosis_role"] == "PRIMARY"][["claim_id", "diagnosis_code", "icd10_code", "is_chronic"]].copy()
        if primary["claim_id"].duplicated().any():
            raise ValueError("Every claim must have exactly one primary diagnosis.")
        primary["is_chronic"] = pd.to_numeric(primary["is_chronic"], errors="coerce").fillna(0).astype(int)
        return primary

    def _load_patient_context(self) -> pd.DataFrame:
        if self.patients_csv is None or not self.patients_csv.exists():
            return pd.DataFrame(columns=["patient_id"])
        patients = pd.read_csv(self.patients_csv, dtype={"patient_id": "string"})
        keep = [
            column
            for column in ["patient_id", "age", "sex", "comorbidity_count", "comorbidity_score", "chronic_risk_score"]
            if column in patients.columns
        ]
        if "patient_id" not in keep:
            return pd.DataFrame(columns=["patient_id"])
        return patients[keep].drop_duplicates("patient_id", keep="first")

    def _load_episode_context(self) -> pd.DataFrame:
        if self.episodes_csv is None or not self.episodes_csv.exists():
            return pd.DataFrame(columns=["episode_id"])
        episodes = pd.read_csv(self.episodes_csv, dtype={"episode_id": "string"})
        keep = [
            column
            for column in ["episode_id", "episode_type", "selected_specialty", "duration_days", "expected_claim_count"]
            if column in episodes.columns
        ]
        if "episode_id" not in keep:
            return pd.DataFrame(columns=["episode_id"])
        renamed = {
            column: f"episode_{column}"
            for column in keep
            if column != "episode_id" and column in self.claims.columns
        }
        return episodes[keep].drop_duplicates("episode_id", keep="first").rename(columns=renamed)

    def _claim_context(self) -> pd.DataFrame:
        context = self.claims.merge(self.primary_diagnoses, on="claim_id", how="left")
        if not self.patient_context.empty:
            context = context.merge(self.patient_context, on="patient_id", how="left", suffixes=("", "_patient"))
        if not self.episode_context.empty and "episode_id" in context.columns:
            context = context.merge(self.episode_context, on="episode_id", how="left")
        if "claim_sequence_in_episode" not in context.columns:
            context["claim_sequence_in_episode"] = (
                context.sort_values(["episode_id", "claim_date", "claim_id"], kind="mergesort")
                .groupby("episode_id")
                .cumcount()
                .add(1)
                .reindex(context.index)
            )
        return context

    @staticmethod
    def _empty_history() -> dict[str, object]:
        return {
            "claim_count": 0,
            "diagnosis_counts": defaultdict(int),
            "action_counts": defaultdict(int),
            "family_counts": defaultdict(int),
            "last_action_date": {},
        }

    def _history_context(self, claim: object, state: dict[str, object]) -> dict[str, object]:
        diagnosis = self._normalize_icd10(claim.icd10_code)
        age = first_finite_attribute(claim, ("age", "age_patient"))
        comorbidity = first_finite_attribute(
            claim,
            (
                "comorbidity_score",
                "comorbidity_count",
                "comorbidity_score_patient",
                "comorbidity_count_patient",
                "chronic_risk_score",
                "chronic_risk_score_patient",
            ),
        )
        if comorbidity > 1:
            comorbidity = min(comorbidity / 6.0, 1.0)
        position = max(
            int(first_finite_attribute(claim, ("claim_sequence_in_episode",), default=1.0)),
            1,
        )
        claim_type = str(claim.claim_type)
        acuity = 1.0 if claim_type in {"emergency", "inpatient_fee_for_service", "dpc"} else 0.0
        score = min(
            1.0,
            0.20 * min(age / 100.0, 1.0)
            + 0.25 * min(max(comorbidity, 0.0), 1.0)
            + 0.25 * acuity
            + 0.15 * min((position - 1) / 3.0, 1.0)
            + 0.15 * min(int(state["claim_count"]) / 6.0, 1.0),
        )
        patient_propensity = stable_unit_interval(
            self.config.random_seed,
            "procedure_patient_propensity",
            getattr(claim, "patient_id", ""),
        )
        raw_sex = getattr(claim, "sex", getattr(claim, "sex_patient", ""))
        sex = "" if pd.isna(raw_sex) else str(raw_sex)
        return {
            "diagnosis": diagnosis,
            "sex": sex,
            "episode_position": position,
            "prior_patient_claim_count": int(state["claim_count"]),
            "prior_same_diagnosis_count": int(state["diagnosis_counts"].get(diagnosis, 0)),
            "prior_diagnostic_test_count": int(state["family_counts"].get("diagnostic_test", 0)),
            "clinical_context_score": round(score, 4),
            "patient_propensity": patient_propensity,
        }

    def _probability_event(self, claim: object, name: str, probability: float, context: dict[str, object]) -> bool:
        heterogeneity = (float(context["patient_propensity"]) - 0.5) * self.config.patient_heterogeneity_strength
        adjusted = min(max(float(probability) + heterogeneity, 0.0), 1.0)
        draw = stable_unit_interval(
            self.config.random_seed,
            "procedure_decision",
            getattr(claim, "claim_id", ""),
            name,
            context.get("sex", ""),
            getattr(claim, "selected_specialty", ""),
        )
        return draw < adjusted

    def _build_catalog(self) -> dict[str, dict[str, object]]:
        cache_key = (
            str(self.medical_action_master_csv.resolve()),
            self.medical_action_master_csv.stat().st_mtime_ns,
            int(self.config.max_actions or 0),
        )
        if cache_key in _CATALOG_CACHE:
            return {key: value.copy() for key, value in _CATALOG_CACHE[cache_key].items()}
        actions = pd.read_csv(self.medical_action_master_csv, dtype={"medical_action_code": "string"}, low_memory=False)
        missing = self.REQUIRED_ACTION_COLUMNS - set(actions.columns)
        if missing:
            raise ValueError(f"medical_action_master.csv is missing required column(s): {sorted(missing)}")
        actions = actions[["medical_action_code", "short_name_ja", "points"]].copy()
        actions["points"] = pd.to_numeric(actions["points"], errors="coerce").fillna(0.0)
        actions = actions[(actions["points"] > 0) & actions["short_name_ja"].notna()]
        if self.config.max_actions is not None and len(actions) > int(self.config.max_actions):
            required_tokens = [
                "初診料", "再診料", "外来管理加算", "特定疾患療養管理料", "救急医療管理加算１",
                "急性期一般入院料１", "末梢血液一般検査", "ＣＲＰ", "生化学的検査（１）判断料",
                "単純撮影", "ＭＲＩ撮影", "創傷処置", "消炎鎮痛等処置", "関節腔内注射",
                "骨折非観血的整復術", "虫垂切除術", "胆嚢摘出術", "ヘルニア手術",
            ]
            required_mask = pd.Series(False, index=actions.index)
            text = actions["short_name_ja"].astype(str)
            for token in required_tokens:
                required_mask |= text.str.contains(token, regex=False, na=False)
            keep = actions[required_mask]
            sampled = actions.drop(index=keep.index, errors="ignore").sample(
                n=max(0, int(self.config.max_actions) - len(keep)),
                random_state=self.config.random_seed,
            )
            actions = pd.concat([keep, sampled], ignore_index=True).drop_duplicates("medical_action_code")

        def pick(key: str, patterns: tuple[str, ...], category: str, english: str, flags: tuple[int, int, int, int], exclude: tuple[str, ...] = ()) -> tuple[str, dict[str, object]]:
            mask = pd.Series(False, index=actions.index)
            for pattern in patterns:
                mask |= actions["short_name_ja"].astype(str).str.contains(pattern, regex=False, na=False)
            for token in exclude:
                mask &= ~actions["short_name_ja"].astype(str).str.contains(token, regex=False, na=False)
            candidates = actions[mask].sort_values("points")
            if candidates.empty:
                raise ValueError(f"No medical action matched template {key}: {patterns}")
            row = candidates.iloc[0]
            is_addon, is_surgery, is_test, is_consultation = flags
            return key, {
                "code": str(row["medical_action_code"]),
                "name_ja": str(row["short_name_ja"]),
                "name_en": english,
                "category": category,
                "points": float(row["points"]),
                "is_addon": is_addon,
                "is_surgery": is_surgery,
                "is_test": is_test,
                "is_consultation": is_consultation,
            }

        items = [
            pick("initial_consultation", ("初診料",), "consultation", "Initial consultation fee", (0, 0, 0, 1), ("加算", "特定妥結率", "同一日", "情報通信", "文書")),
            pick("followup_consultation", ("再診料",), "consultation", "Follow-up consultation fee", (0, 0, 0, 1), ("加算", "特定妥結率", "同一日", "電話", "情報通信")),
            pick("outpatient_management", ("外来管理加算",), "management", "Outpatient management add-on", (1, 0, 0, 0)),
            pick("chronic_management", ("特定疾患療養管理料",), "management", "Chronic disease management fee", (0, 0, 0, 0), ("情報通信",)),
            pick("emergency_management", ("救急医療管理加算１",), "emergency", "Emergency medical management add-on", (1, 0, 0, 0)),
            pick("inpatient_base", ("急性期一般入院料１",), "inpatient_base", "Acute inpatient base fee", (0, 0, 0, 0), ("物価対応", "減算", "ＤＰＣ", "（選）")),
            pick("blood_test", ("末梢血液一般検査",), "laboratory", "Complete blood count", (0, 0, 1, 0)),
            pick("crp_test", ("ＣＲＰ",), "laboratory", "C-reactive protein test", (0, 0, 1, 0), ("ＰＣＴ",)),
            pick("biochemistry_test", ("生化学的検査（１）判断料",), "laboratory", "Biochemistry interpretation fee", (0, 0, 1, 0)),
            pick("plain_xray", ("単純撮影（デジタル撮影）", "単純撮影（アナログ撮影）"), "imaging", "Plain radiography", (0, 0, 1, 0)),
            pick("mri", ("ＭＲＩ撮影（１．５テスラ以上３テスラ未満の機器）", "ＭＲＩ撮影"), "imaging", "MRI imaging", (0, 0, 1, 0), ("加算", "２回目")),
            pick("wound_care", ("創傷処置（１００ｃｍ２未満）",), "treatment", "Small wound care", (0, 0, 0, 0)),
            pick("pain_treatment", ("消炎鎮痛等処置（器具等による療法）", "消炎鎮痛等処置"), "treatment", "Anti-inflammatory pain treatment", (0, 0, 0, 0)),
            pick("joint_injection", ("関節腔内注射",), "injection", "Intra-articular injection", (0, 0, 0, 0)),
            pick("fracture_reduction", ("骨折非観血的整復術",), "surgery", "Closed fracture reduction", (0, 1, 0, 0)),
            pick("appendectomy", ("虫垂切除術（虫垂周囲膿瘍を伴わないもの）", "虫垂切除術"), "surgery", "Appendectomy", (0, 1, 0, 0), ("腹腔鏡",)),
            pick("cholecystectomy", ("腹腔鏡下胆嚢摘出術", "胆嚢摘出術"), "surgery", "Cholecystectomy", (0, 1, 0, 0)),
            pick("hernia_surgery", ("鼠径ヘルニア手術", "臍ヘルニア手術", "ヘルニア手術"), "surgery", "Hernia repair", (0, 1, 0, 0), ("物価対応", "短手", "短３")),
        ]
        catalog = dict(items)
        _CATALOG_CACHE[cache_key] = {key: value.copy() for key, value in catalog.items()}
        return catalog

    def _action_keys_for_claim(
        self,
        claim: object,
        context: dict[str, object] | None = None,
    ) -> list[tuple[str, str]]:
        context = context or {
            "patient_propensity": 0.5,
            "clinical_context_score": 0.0,
            "episode_position": 1,
            "prior_patient_claim_count": 0,
            "prior_same_diagnosis_count": 0,
        }
        claim_type = str(claim.claim_type)
        icd10 = self._normalize_icd10(claim.icd10_code)
        keys: list[str] = []

        if claim_type == "consultation":
            keys.append("initial_consultation")
            if self._probability_event(claim, "consultation_test", self.config.consultation_test_probability, context):
                keys.append(self._test_key_for_icd(icd10, claim))
        elif claim_type == "followup":
            keys.append("followup_consultation")
            chronic_probability = self.config.chronic_management_probability
            if int(context["prior_same_diagnosis_count"]) > 0:
                chronic_probability = max(chronic_probability, self.config.longitudinal_continuity_probability)
            if (
                int(claim.is_chronic) == 1
                and self._probability_event(claim, "chronic_management", chronic_probability, context)
                and not self._probability_event(
                    claim,
                    "elective_management_discontinuation",
                    self.config.elective_discontinuation_probability,
                    context,
                )
            ):
                keys.append("chronic_management")
            followup_probability = self.config.followup_test_probability + 0.12 * float(context["clinical_context_score"])
            test_key = None
            if self._probability_event(claim, "followup_test", followup_probability, context):
                test_key = self._test_key_for_icd(icd10, claim)
            if (
                int(context.get("prior_diagnostic_test_count", 0)) > 0
                and self._probability_event(claim, "procedure_switch", self.config.procedure_switch_probability, context)
            ):
                # Switching chooses an alternative compatible path; it must not
                # silently add a second test and turn switching into overuse.
                test_key = self._test_key_for_icd(icd10, claim, prefer_alternative=True)
            if test_key is not None:
                keys.append(test_key)
        elif claim_type == "diagnostic":
            keys.extend(["followup_consultation", self._test_key_for_icd(icd10, claim)])
            escalation_probability = 0.20 + 0.35 * float(context["clinical_context_score"])
            if (
                self._starts_with_any(icd10, ("I", "G", "S", "T", "C"))
                and self._probability_event(claim, "diagnostic_escalation", escalation_probability, context)
            ):
                keys.append("mri")
        elif claim_type == "emergency":
            keys.extend(["initial_consultation", "emergency_management", self._test_key_for_icd(icd10, claim)])
            if self._starts_with_any(icd10, ("S", "T", "M")):
                keys.append("plain_xray")
        elif claim_type == "inpatient_fee_for_service":
            keys.append("inpatient_base")
            keys.append(self._test_key_for_icd(icd10, claim))
            surgery = self._surgery_key_for_icd(icd10)
            surgery_probability = self.config.inpatient_surgery_probability + 0.20 * float(context["clinical_context_score"])
            if surgery and self._probability_event(claim, "inpatient_surgery", surgery_probability, context):
                keys.append(surgery)
        elif claim_type == "dpc":
            surgery = self._surgery_key_for_icd(icd10)
            if surgery and self._probability_event(
                claim,
                "dpc_surgery",
                self.config.dpc_surgery_probability + 0.20 * float(context["clinical_context_score"]),
                context,
            ):
                keys.append(surgery)
            elif self._probability_event(claim, "dpc_support", self.config.dpc_supporting_procedure_probability, context):
                keys.append(self._test_key_for_icd(icd10, claim))

        if (
            float(context["clinical_context_score"]) >= 0.55
            and claim_type not in {"dpc", "emergency"}
            and self._probability_event(claim, "context_escalation", self.config.escalation_probability, context)
        ):
            keys.append(self._test_key_for_icd(icd10, claim, prefer_alternative=True))

        if not keys and claim_type != "dpc":
            keys.append("followup_consultation")
        keys = list(dict.fromkeys(keys))
        return self._repair_action_keys_for_compatibility(claim, keys)

    def _repair_action_keys_for_compatibility(self, claim: object, keys: list[str]) -> list[tuple[str, str]]:
        compatible = [(key, "none") for key in keys if key in self.catalog and self._action_key_compatible(claim, key)]
        if compatible:
            return compatible
        if str(claim.claim_type) == "dpc":
            return []
        fallback = self._fallback_action_key(claim)
        if fallback is None:
            return []
        reason = "compatibility_filter_empty"
        return [(fallback, reason)]

    def _fallback_action_key(self, claim: object) -> Optional[str]:
        preferred = "inpatient_base" if str(claim.care_setting) == "inpatient" else "followup_consultation"
        if str(claim.claim_type) == "consultation":
            preferred = "initial_consultation"
        for key in [preferred, "followup_consultation", "initial_consultation", "outpatient_management"]:
            if key in self.catalog and self._action_key_compatible(claim, key):
                return key
        for key, action in self.catalog.items():
            if str(action["category"]) in {"consultation", "management"} and self._action_key_compatible(claim, key):
                return key
        return None

    def _action_key_compatible(self, claim: object, action_key: str) -> bool:
        action = self.catalog[action_key]
        category = str(action["category"])
        claim_type = str(claim.claim_type)
        care_setting = str(claim.care_setting)
        if care_setting == "outpatient" and category == "inpatient_base":
            return False
        if claim_type == "dpc" and category in {"consultation", "management", "emergency", "inpatient_base"}:
            return False
        icd10 = self._normalize_icd10(claim.icd10_code)
        specialty = str(getattr(claim, "selected_specialty", ""))
        if not diagnosis_procedure_compatible(icd10, category, self.clinical_rules.get("diagnosis_procedure_compatibility")):
            return False
        if not provider_specialty_procedure_compatible(specialty, category, self.clinical_rules.get("provider_specialty_procedure_rules")):
            return False
        return True

    def _test_key_for_icd(
        self,
        icd10: str,
        claim: object | None = None,
        *,
        prefer_alternative: bool = False,
    ) -> str:
        if self._starts_with_any(icd10, ("S", "T", "M", "I6", "G", "H")):
            return "mri" if prefer_alternative and "mri" in self.catalog else "plain_xray"
        if self._starts_with_any(icd10, ("J", "A", "B", "N1", "N3", "K", "C", "D", "E")):
            draw = stable_unit_interval(
                self.config.random_seed,
                "procedure_test_choice",
                getattr(claim, "claim_id", icd10),
                int(prefer_alternative),
            )
            return "blood_test" if (draw < 0.55) != prefer_alternative else "crp_test"
        return "biochemistry_test"

    def _surgery_key_for_icd(self, icd10: str) -> Optional[str]:
        if self._starts_with_any(icd10, ("K35",)):
            return "appendectomy"
        if self._starts_with_any(icd10, ("K40", "K41", "K42", "K43", "K44")):
            return "hernia_surgery"
        if self._starts_with_any(icd10, ("K80", "K81")):
            return "cholecystectomy"
        if self._starts_with_any(icd10, ("S", "T")):
            return "fracture_reduction"
        return None

    def _procedure_tuple(
        self,
        seq: int,
        claim: object,
        action: dict[str, object],
        fallback_reason: str = "none",
        context: dict[str, object] | None = None,
        longitudinal_decision: str = "initiated",
    ) -> tuple[object, ...]:
        context = context or {
            "episode_position": 1,
            "prior_patient_claim_count": 0,
            "prior_same_diagnosis_count": 0,
            "clinical_context_score": 0.0,
            "prior_same_procedure_family_count": 0,
        }
        quantity = 1
        points_per_unit = float(action["points"])
        total_points = round(quantity * points_per_unit, 2)
        family = self._procedure_family(str(action["category"]))
        prior_family_count = int(context.get("prior_same_procedure_family_count", 0))
        legitimate_hard_negative = int(
            int(context.get("prior_patient_claim_count", 0))
            >= int(self.config.legitimate_high_utilization_min_prior_claims)
            and (
                int(getattr(claim, "is_chronic", 0)) == 1
                or str(claim.claim_type) in {"emergency", "inpatient_fee_for_service", "dpc"}
            )
        )
        return (
            f"{self.config.procedure_id_prefix}{seq:012d}",
            str(claim.claim_id),
            str(claim.patient_id),
            str(claim.provider_id),
            str(action["code"]),
            str(action["name_ja"]),
            str(action["name_en"]),
            str(action["category"]),
            quantity,
            points_per_unit,
            total_points,
            pd.Timestamp(claim.claim_date).strftime("%Y-%m-%d"),
            str(claim.care_setting),
            int(action["is_addon"]),
            int(action["is_surgery"]),
            int(action["is_test"]),
            int(action["is_consultation"]),
            family,
            self._procedure_intensity(float(action["points"])),
            self._normalize_icd10(claim.icd10_code)[:1],
            str(claim.selected_specialty),
            str(fallback_reason),
            int(context.get("episode_position", 1)),
            int(context.get("prior_patient_claim_count", 0)),
            int(context.get("prior_same_diagnosis_count", 0)),
            prior_family_count,
            str(longitudinal_decision),
            float(context.get("clinical_context_score", 0.0)),
            legitimate_hard_negative,
            "PROC_LONGITUDINAL_CONTEXT_V12",
        )

    def _longitudinal_decision(
        self,
        action_key: str,
        action: dict[str, object],
        state: dict[str, object],
        context: dict[str, object],
    ) -> str:
        family = self._procedure_family(str(action["category"]))
        context["prior_same_procedure_family_count"] = int(state["family_counts"].get(family, 0))
        if int(state["action_counts"].get(action_key, 0)) > 0:
            return "continued"
        if int(state["family_counts"].get(family, 0)) > 0:
            return "switched_within_family"
        if float(context.get("clinical_context_score", 0.0)) >= 0.55 and str(action["category"]) in {"imaging", "surgery", "laboratory"}:
            return "escalated"
        return "initiated"

    def _update_history(
        self,
        state: dict[str, object],
        claim: object,
        selected: list[tuple[str, str]],
    ) -> None:
        diagnosis = self._normalize_icd10(claim.icd10_code)
        state["claim_count"] = int(state["claim_count"]) + 1
        state["diagnosis_counts"][diagnosis] += 1
        for action_key, _ in selected:
            if action_key not in self.catalog:
                continue
            state["action_counts"][action_key] += 1
            family = self._procedure_family(str(self.catalog[action_key]["category"]))
            state["family_counts"][family] += 1
            state["last_action_date"][action_key] = pd.Timestamp(claim.claim_date)

    def _apply_claim_totals(self, claims: pd.DataFrame, procedures: pd.DataFrame) -> pd.DataFrame:
        updated = claims.copy()
        procedure_points = procedures.groupby("claim_id")["total_points"].sum()
        current_points = pd.to_numeric(updated["total_points"], errors="coerce").fillna(0.0)
        updated["total_points"] = (current_points + updated["claim_id"].map(procedure_points).fillna(0.0)).round(2)
        updated["total_cost_yen"] = (updated["total_points"] * self.config.cost_yen_per_point).round().astype(int)
        updated["claim_date"] = pd.to_datetime(updated["claim_date"]).dt.strftime("%Y-%m-%d")
        return updated

    def _validate_outputs(self, updated_claims: pd.DataFrame, procedures: pd.DataFrame) -> None:
        if procedures.empty:
            raise ValueError("claim_procedures output is empty.")
        if procedures["claim_procedure_id"].duplicated().any():
            raise ValueError("claim_procedure_id must be unique.")
        if procedures[self.CLAIM_PROCEDURE_COLUMNS].isna().any().any():
            raise ValueError("claim_procedures contains null values.")
        claim_ids = set(updated_claims["claim_id"].astype(str))
        if not set(procedures["claim_id"].astype(str)).issubset(claim_ids):
            raise ValueError("Every procedure claim_id must exist in claims.")
        if (procedures["points_per_unit"] <= 0).any() or (procedures["quantity"] <= 0).any():
            raise ValueError("Procedure quantity and points_per_unit must be positive.")
        expected = (procedures["quantity"] * procedures["points_per_unit"]).round(2)
        if not np.allclose(expected, procedures["total_points"]):
            raise ValueError("Procedure total_points must equal quantity * points_per_unit.")
        non_dpc_claims = updated_claims[updated_claims["claim_type"] != "dpc"]["claim_id"].astype(str)
        covered = set(procedures["claim_id"].astype(str))
        missing = set(non_dpc_claims) - covered
        if missing:
            raise ValueError("Every non-DPC claim must have at least one procedure.")
        outpatient_inpatient_base = procedures[
            (procedures["care_setting"] == "outpatient")
            & (procedures["procedure_category"] == "inpatient_base")
        ]
        if not outpatient_inpatient_base.empty:
            raise ValueError("Outpatient claims must not receive inpatient base procedures.")

    @staticmethod
    def _procedure_family(category: str) -> str:
        mapping = {
            "consultation": "evaluation",
            "management": "evaluation",
            "laboratory": "diagnostic_test",
            "imaging": "diagnostic_imaging",
            "treatment": "therapeutic",
            "injection": "therapeutic",
            "surgery": "surgical",
            "inpatient_base": "facility",
            "emergency": "facility",
        }
        return mapping.get(str(category), "other")

    @staticmethod
    def _procedure_intensity(points: float) -> str:
        points = float(points)
        if points >= 1000:
            return "high"
        if points >= 300:
            return "medium"
        return "low"

    @staticmethod
    def _normalize_icd10(code: object) -> str:
        return str(code).strip().upper().replace(".", "")

    @classmethod
    def _starts_with_any(cls, code: object, prefixes: Iterable[str]) -> bool:
        normalized = cls._normalize_icd10(code)
        return any(normalized.startswith(cls._normalize_icd10(prefix)) for prefix in prefixes)

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    generator = ProcedureAssignmentGenerator(
        claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_diagnoses_csv=SYNTHETIC_DIR / "claim_diagnoses.csv",
        medical_action_master_csv=DATA_DIR / "medical_action_master.csv",
        config=ProcedureAssignmentConfig(random_seed=2024),
    )
    claims, procedures = generator.generate_to_csv(
        updated_claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_procedures_csv=SYNTHETIC_DIR / "claim_procedures.csv",
    )
    print(claims.head())
    print(procedures.head())
    print(f"Generated procedures: {len(procedures):,}")
