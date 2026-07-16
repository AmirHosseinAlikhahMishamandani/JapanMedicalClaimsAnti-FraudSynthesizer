"""
DrugAssignmentGenerator
=======================

Creates claim_drugs.csv and adds drug points/costs to claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import (
    diagnosis_drug_compatible,
    load_clinical_rule_files,
)
from japan_claims_anti_fraud.generators.simulation_assumptions import (
    assumption_rows,
    first_finite_attribute,
    stable_unit_interval,
    write_assumption_manifest,
)

_DRUG_CATALOG_CACHE: dict[tuple[str, int, int, int], dict[str, dict[str, object]]] = {}


@dataclass(frozen=True)
class DrugAssignmentConfig:
    random_seed: int = 2025
    drug_id_prefix: str = "CDR"
    cost_yen_per_point: int = 10
    chronic_followup_probability: float = 0.72
    acute_drug_probability: float = 0.55
    pain_drug_probability: float = 0.45
    diagnostic_drug_probability: float = 0.08
    dpc_drug_probability: float = 0.10
    chronic_continuity_probability: float = 0.82
    therapeutic_switch_probability: float = 0.10
    discontinuation_probability: float = 0.10
    escalation_probability: float = 0.14
    patient_heterogeneity_strength: float = 0.22
    legitimate_long_supply_days: int = 28
    assumption_manifest_path: str | None = None
    max_drugs: int | None = None


class DrugAssignmentGenerator:
    REQUIRED_CLAIM_COLUMNS = {
        "claim_id", "patient_id", "provider_id", "claim_date", "claim_type", "care_setting",
        "total_points", "total_cost_yen",
    }
    REQUIRED_DIAGNOSIS_COLUMNS = {"claim_id", "icd10_code", "diagnosis_role", "is_chronic"}
    REQUIRED_DRUG_COLUMNS = {"drug_code", "drug_name_ja", "unit_name_ja", "unit_price_numeric"}
    CLAIM_DRUG_COLUMNS = [
        "claim_drug_id", "claim_id", "patient_id", "provider_id", "drug_code",
        "drug_name_ja", "drug_name_en", "drug_class", "route", "dosage_unit",
        "quantity", "days_supply", "points_per_unit", "total_points",
        "prescription_date", "outside_hospital_flag", "therapeutic_class",
        "drug_episode_type", "age_min", "age_max", "age_contraindication_flag",
        "compatibility_fallback_reason",
        "episode_position", "prior_patient_claim_count", "prior_same_therapeutic_class_count",
        "medication_continuity_state", "clinical_context_score",
        "legitimate_hard_negative_flag", "simulation_assumption_id",
    ]

    def __init__(
        self,
        claims_csv: str | Path,
        claim_diagnoses_csv: str | Path,
        drug_master_csv: str | Path,
        config: Optional[DrugAssignmentConfig] = None,
        patients_csv: str | Path | None = None,
        episodes_csv: str | Path | None = None,
    ) -> None:
        self.claims_csv = Path(claims_csv)
        self.claim_diagnoses_csv = Path(claim_diagnoses_csv)
        self.drug_master_csv = Path(drug_master_csv)
        self.patients_csv = Path(patients_csv) if patients_csv is not None else None
        self.episodes_csv = Path(episodes_csv) if episodes_csv is not None else None
        self.config = config or DrugAssignmentConfig()
        self.rng = np.random.default_rng(self.config.random_seed)
        self._assert_files_exist([self.claims_csv, self.claim_diagnoses_csv, self.drug_master_csv])
        self.claims = self._load_claims()
        self.primary_diagnoses = self._load_primary_diagnoses()
        self.patient_context = self._load_patient_context()
        self.episode_context = self._load_episode_context()
        self.catalog = self._build_drug_catalog()
        self.clinical_rules = load_clinical_rule_files()

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        ctx = self._claim_context()
        if ctx[["icd10_code", "is_chronic"]].isna().any().any():
            raise ValueError("Every claim must have a primary diagnosis before drug assignment.")

        rows: list[tuple[object, ...]] = []
        seq = 1
        history: dict[str, dict[str, object]] = defaultdict(self._empty_history)
        ordered = ctx.sort_values(["patient_id", "claim_date", "claim_id"], kind="mergesort")
        for claim in ordered.itertuples(index=False):
            state = history[str(claim.patient_id)]
            context = self._history_context(claim, state)
            drug_class, fallback_reason = self._drug_class_for_claim(claim, context)
            if drug_class is None:
                self._update_history(state, claim, None, None)
                continue
            drug, continuity_state = self._select_drug_variant(claim, drug_class, state, context)
            if drug is None:
                self._update_history(state, claim, drug_class, None)
                continue
            rows.append(self._drug_tuple(seq, claim, drug_class, drug, fallback_reason, context, continuity_state))
            self._update_history(state, claim, drug_class, drug)
            seq += 1

        drugs = pd.DataFrame.from_records(rows, columns=self.CLAIM_DRUG_COLUMNS)
        updated_claims = self._apply_claim_totals(self.claims, drugs)
        self._validate_outputs(updated_claims, drugs)
        return updated_claims, drugs

    def generate_to_csv(
        self,
        updated_claims_csv: str | Path,
        claim_drugs_csv: str | Path,
        assumption_manifest_path: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        updated_claims_csv = Path(updated_claims_csv)
        claim_drugs_csv = Path(claim_drugs_csv)
        updated_claims_csv.parent.mkdir(parents=True, exist_ok=True)
        claim_drugs_csv.parent.mkdir(parents=True, exist_ok=True)
        updated_claims, drugs = self.generate()
        updated_claims.to_csv(updated_claims_csv, index=False, encoding="utf-8-sig")
        drugs.to_csv(claim_drugs_csv, index=False, encoding="utf-8-sig")
        manifest_path = assumption_manifest_path or self.config.assumption_manifest_path
        if manifest_path is not None:
            write_assumption_manifest(
                manifest_path,
                generator="drug_assignment",
                seed=self.config.random_seed,
                assumptions=self.simulation_assumption_manifest(),
            )
        return updated_claims, drugs

    def simulation_assumption_manifest(self) -> list[dict[str, object]]:
        definitions = [
            ("DRUG_CHRONIC_FOLLOWUP", "chronic_followup_probability", "Controls chronic/follow-up prescribing."),
            ("DRUG_ACUTE", "acute_drug_probability", "Controls acute compatible prescribing."),
            ("DRUG_PAIN", "pain_drug_probability", "Controls compatible analgesic prescribing."),
            ("DRUG_DIAGNOSTIC", "diagnostic_drug_probability", "Controls low-frequency prescribing on diagnostic claims."),
            ("DRUG_DPC", "dpc_drug_probability", "Controls drug rows represented within DPC claims."),
            ("DRUG_CONTINUITY", "chronic_continuity_probability", "Controls persistence of a compatible prior medication."),
            ("DRUG_SWITCH", "therapeutic_switch_probability", "Controls bounded switching within a compatible class."),
            ("DRUG_DISCONTINUE", "discontinuation_probability", "Controls simulated medication discontinuation."),
            ("DRUG_ESCALATION", "escalation_probability", "Controls higher-intensity supply under elevated context."),
            ("DRUG_HETEROGENEITY", "patient_heterogeneity_strength", "Adds stable patient-level variation within diagnosis/provider strata."),
        ]
        rows = [
            {"assumption_id": assumption_id, "parameter": parameter, "rationale": rationale}
            for assumption_id, parameter, rationale in definitions
        ]
        rows.extend(
            [
                {
                    "assumption_id": "DRUG_HARD_NEGATIVE_SUPPLY",
                    "parameter": "legitimate_long_supply_days",
                    "rationale": "Flags compatible long-supply chronic treatment as a legitimate hard negative.",
                },
                {
                    "assumption_id": "DRUG_CONTEXT_SCORE",
                    "value": "0.20*age + 0.30*comorbidity + 0.20*acute_setting + 0.15*episode_position + 0.15*prior_utilization",
                    "rationale": "Traceable bounded context score used only to vary compatible simulated prescribing.",
                },
                {
                    "assumption_id": "DRUG_DAYS_SUPPLY",
                    "value": {
                        "chronic_or_followup": {"days": [14, 28, 30, 56], "probabilities": [0.18, 0.42, 0.30, 0.10]},
                        "antibiotic": {"days": [3, 5, 7, 10], "probabilities": [0.20, 0.35, 0.35, 0.10]},
                        "other": {"days": [5, 7, 14, 28], "probabilities": [0.30, 0.35, 0.25, 0.10]},
                    },
                    "rationale": "Simulated days-supply mixture; no empirical Japanese prescribing-rate claim is made.",
                },
                {
                    "assumption_id": "DRUG_DAILY_UNITS",
                    "value": {"general": {"units": [1, 2, 3], "probabilities": [0.35, 0.45, 0.20]}, "respiratory_or_urology": 1},
                    "rationale": "Deterministic quantity heuristic conditional on drug class.",
                },
                {
                    "assumption_id": "DRUG_ESCALATION_CONTEXT_THRESHOLD",
                    "value": 0.60,
                    "rationale": "Minimum simulated context score before a higher-price compatible variant may be selected.",
                },
                {
                    "assumption_id": "DRUG_HISTORY_ORDER",
                    "value": "patient_id, claim_date, claim_id stable ascending order",
                    "rationale": "Defines the longitudinal history available to each simulated claim.",
                },
                {
                    "assumption_id": "DRUG_TRANSITION_ORDER",
                    "value": "mutually exclusive discontinuation, switching, continuity, then initiation",
                    "rationale": "Prevents a high continuity probability from shadowing configured switching.",
                },
            ]
        )
        return assumption_rows("drug_assignment", self.config, rows)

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
        df = pd.read_csv(self.claim_diagnoses_csv, dtype={"claim_id": "string", "icd10_code": "string"})
        missing = self.REQUIRED_DIAGNOSIS_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claim_diagnoses.csv is missing required column(s): {sorted(missing)}")
        primary = df[df["diagnosis_role"] == "PRIMARY"][["claim_id", "icd10_code", "is_chronic"]].copy()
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
            if "episode_id" in context.columns:
                context["claim_sequence_in_episode"] = (
                    context.sort_values(["episode_id", "claim_date", "claim_id"], kind="mergesort")
                    .groupby("episode_id")
                    .cumcount()
                    .add(1)
                    .reindex(context.index)
                )
            else:
                context["claim_sequence_in_episode"] = 1
        return context

    @staticmethod
    def _empty_history() -> dict[str, object]:
        return {
            "claim_count": 0,
            "therapeutic_counts": defaultdict(int),
            "last_drug_by_class": {},
            "diagnosis_counts": defaultdict(int),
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
        score = min(
            1.0,
            0.20 * min(age / 100.0, 1.0)
            + 0.30 * min(max(comorbidity, 0.0), 1.0)
            + 0.20 * float(claim_type in {"emergency", "inpatient_fee_for_service", "dpc"})
            + 0.15 * min((position - 1) / 3.0, 1.0)
            + 0.15 * min(int(state["claim_count"]) / 6.0, 1.0),
        )
        raw_sex = getattr(claim, "sex", getattr(claim, "sex_patient", ""))
        sex = "" if pd.isna(raw_sex) else str(raw_sex)
        return {
            "diagnosis": diagnosis,
            "sex": sex,
            "episode_position": position,
            "prior_patient_claim_count": int(state["claim_count"]),
            "prior_same_diagnosis_count": int(state["diagnosis_counts"].get(diagnosis, 0)),
            "clinical_context_score": round(score, 4),
            "patient_propensity": stable_unit_interval(
                self.config.random_seed,
                "drug_patient_propensity",
                getattr(claim, "patient_id", ""),
            ),
        }

    def _probability_event(self, claim: object, name: str, probability: float, context: dict[str, object]) -> bool:
        heterogeneity = (float(context["patient_propensity"]) - 0.5) * self.config.patient_heterogeneity_strength
        adjusted = min(max(float(probability) + heterogeneity, 0.0), 1.0)
        draw = stable_unit_interval(
            self.config.random_seed,
            "drug_decision",
            getattr(claim, "claim_id", ""),
            name,
            context.get("sex", ""),
            getattr(claim, "care_setting", ""),
        )
        return draw < adjusted

    def _build_drug_catalog(self) -> dict[str, dict[str, object]]:
        cache_key = (
            str(self.drug_master_csv.resolve()),
            self.drug_master_csv.stat().st_mtime_ns,
            int(self.config.max_drugs or 0),
            int(self.config.cost_yen_per_point),
        )
        if cache_key in _DRUG_CATALOG_CACHE:
            return {key: value.copy() for key, value in _DRUG_CATALOG_CACHE[cache_key].items()}
        drugs = pd.read_csv(self.drug_master_csv, dtype={"drug_code": "string"}, low_memory=False)
        missing = self.REQUIRED_DRUG_COLUMNS - set(drugs.columns)
        if missing:
            raise ValueError(f"drug_master.csv is missing required column(s): {sorted(missing)}")
        cols = ["drug_code", "drug_name_ja", "unit_name_ja", "unit_price_numeric"]
        if "general_name_ja" in drugs.columns:
            cols.append("general_name_ja")
        drugs = drugs[cols].copy()
        drugs["unit_price_numeric"] = pd.to_numeric(drugs["unit_price_numeric"], errors="coerce").fillna(0.0)
        drugs = drugs[(drugs["unit_price_numeric"] > 0) & drugs["drug_name_ja"].notna()]
        drugs["search_text"] = (
            drugs["drug_name_ja"].astype(str)
            + " "
            + drugs.get("general_name_ja", pd.Series("", index=drugs.index)).fillna("").astype(str)
        )
        if self.config.max_drugs is not None and len(drugs) > int(self.config.max_drugs):
            required_tokens = [
                "アムロジピン", "ロサルタン", "メトホルミン", "インスリン", "アジスロマイシン",
                "クラリスロマイシン", "セフカペン", "レボフロキサシン", "ロキソプロフェン",
                "アセトアミノフェン", "モンテルカスト", "サルブタモール", "ブデソニド",
                "ランソプラゾール", "オメプラゾール", "タムスロシン", "セルトラリン",
                "エスシタロプラム", "リスペリドン", "オランザピン", "フェキソフェナジン",
                "ベタメタゾン", "ヒドロコルチゾン", "ワルファリン", "アトルバスタチン",
            ]
            required_mask = pd.Series(False, index=drugs.index)
            for token in required_tokens:
                required_mask |= drugs["search_text"].str.contains(token, regex=False, na=False)
            keep = drugs[required_mask]
            sampled = drugs.drop(index=keep.index, errors="ignore").sample(
                n=max(0, int(self.config.max_drugs) - len(keep)),
                random_state=self.config.random_seed,
            )
            drugs = pd.concat([keep, sampled], ignore_index=True).drop_duplicates("drug_code")

        templates = {
            "antihypertensive": ("アムロジピン", "ロサルタン"),
            "antidiabetic": ("メトホルミン", "インスリン"),
            "antibiotic": ("アジスロマイシン", "クラリスロマイシン", "セフカペン", "レボフロキサシン"),
            "analgesic": ("ロキソプロフェン", "アセトアミノフェン"),
            "respiratory": ("モンテルカスト", "サルブタモール", "ブデソニド"),
            "gastrointestinal": ("ランソプラゾール", "オメプラゾール"),
            "urology": ("タムスロシン",),
            "psychiatric": ("セルトラリン", "エスシタロプラム", "リスペリドン", "オランザピン"),
            "dermatology": ("フェキソフェナジン", "ベタメタゾン", "ヒドロコルチゾン"),
            "cardiovascular": ("ワルファリン", "アトルバスタチン"),
        }
        catalog: dict[str, dict[str, object]] = {}
        for drug_class, patterns in templates.items():
            mask = pd.Series(False, index=drugs.index)
            for pattern in patterns:
                mask |= drugs["search_text"].str.contains(pattern, regex=False, na=False)
            if drug_class == "respiratory":
                mask &= ~drugs["search_text"].str.contains("麻酔", regex=False, na=False)
            candidates = drugs[mask].sort_values("unit_price_numeric")
            if candidates.empty:
                raise ValueError(f"No drug matched class {drug_class}: {patterns}")
            positions = sorted(set([0, min(len(candidates) // 3, len(candidates) - 1), len(candidates) - 1]))
            variants = []
            for position in positions:
                row = candidates.iloc[position]
                variants.append(
                    {
                        "code": str(row["drug_code"]),
                        "name_ja": str(row["drug_name_ja"]),
                        "name_en": drug_class.replace("_", " ").title(),
                        "unit": str(row["unit_name_ja"]),
                        "unit_price_yen": float(row["unit_price_numeric"]),
                        "points_per_unit": round(
                            max(float(row["unit_price_numeric"]) / self.config.cost_yen_per_point, 0.1),
                            2,
                        ),
                    }
                )
            primary = variants[min(len(variants) // 2, len(variants) - 1)].copy()
            primary["alternatives"] = variants
            catalog[drug_class] = primary
        _DRUG_CATALOG_CACHE[cache_key] = {key: value.copy() for key, value in catalog.items()}
        return catalog

    def _drug_class_for_claim(
        self,
        claim: object,
        context: dict[str, object] | None = None,
    ) -> tuple[Optional[str], str]:
        context = context or {
            "patient_propensity": 0.5,
            "clinical_context_score": 0.0,
            "prior_patient_claim_count": 0,
            "prior_same_diagnosis_count": 0,
        }
        claim_type = str(claim.claim_type)
        icd10 = self._normalize_icd10(claim.icd10_code)
        drug_class = self._drug_class_for_icd(icd10)
        if drug_class is None:
            return None, "none"

        if claim_type == "dpc":
            p = self.config.dpc_drug_probability
        elif claim_type == "diagnostic":
            p = self.config.diagnostic_drug_probability
        elif int(claim.is_chronic) == 1 or claim_type == "followup":
            p = self.config.chronic_followup_probability
        elif drug_class in {"antibiotic", "respiratory", "dermatology"}:
            p = self.config.acute_drug_probability
        elif drug_class == "analgesic":
            p = self.config.pain_drug_probability
        else:
            p = 0.35
        if int(context["prior_same_diagnosis_count"]) > 0 and (int(claim.is_chronic) == 1 or claim_type == "followup"):
            p = max(p, self.config.chronic_continuity_probability)
        p = min(1.0, p + 0.10 * float(context["clinical_context_score"]))
        if not self._probability_event(claim, "prescribe", p, context):
            return None, "none"
        if self._drug_class_compatible(icd10, drug_class):
            return drug_class, "none"
        replacement = self._compatible_drug_class_for_icd(icd10)
        return (replacement, "diagnosis_drug_compatibility_repair") if replacement else (None, "no_compatible_drug_class")

    def _select_drug_variant(
        self,
        claim: object,
        drug_class: str,
        state: dict[str, object],
        context: dict[str, object],
    ) -> tuple[dict[str, object] | None, str]:
        therapeutic_class = self._therapeutic_class(drug_class)
        context["prior_same_therapeutic_class_count"] = int(
            state["therapeutic_counts"].get(therapeutic_class, 0)
        )
        prior = state["last_drug_by_class"].get(drug_class)
        chronic_context = int(claim.is_chronic) == 1 or str(claim.claim_type) == "followup"
        variants = list(self.catalog[drug_class].get("alternatives", [self.catalog[drug_class]]))
        if prior is not None and chronic_context:
            heterogeneity = (
                (float(context["patient_propensity"]) - 0.5)
                * self.config.patient_heterogeneity_strength
            )
            discontinue_probability = min(
                max(float(self.config.discontinuation_probability) + heterogeneity, 0.0), 1.0
            )
            switch_probability = min(
                max(float(self.config.therapeutic_switch_probability) + heterogeneity, 0.0),
                max(1.0 - discontinue_probability, 0.0),
            )
            continuity_probability = min(
                max(float(self.config.chronic_continuity_probability) + heterogeneity, 0.0),
                max(1.0 - discontinue_probability - switch_probability, 0.0),
            )
            transition_draw = stable_unit_interval(
                self.config.random_seed,
                "drug_transition",
                claim.claim_id,
                drug_class,
                context.get("sex", ""),
            )
            if transition_draw < discontinue_probability:
                return None, "discontinued"
            if transition_draw < discontinue_probability + switch_probability and len(variants) > 1:
                alternatives = [variant for variant in variants if str(variant["code"]) != str(prior["code"])]
                if alternatives:
                    index = int(
                        stable_unit_interval(self.config.random_seed, "drug_switch_choice", claim.claim_id, drug_class)
                        * len(alternatives)
                    )
                    return dict(alternatives[min(index, len(alternatives) - 1)]), "switched"
            if transition_draw < discontinue_probability + switch_probability + continuity_probability:
                return dict(prior), "continued"
        index = int(
            stable_unit_interval(self.config.random_seed, "drug_initial_choice", claim.patient_id, claim.claim_id, drug_class)
            * len(variants)
        )
        chosen = dict(variants[min(index, len(variants) - 1)])
        if float(context["clinical_context_score"]) >= 0.60 and self._probability_event(
            claim,
            "drug_escalation",
            self.config.escalation_probability,
            context,
        ):
            chosen = dict(max(variants, key=lambda variant: float(variant["points_per_unit"])))
            return chosen, "escalated"
        return chosen, "initiated"

    def _update_history(
        self,
        state: dict[str, object],
        claim: object,
        drug_class: str | None,
        drug: dict[str, object] | None,
    ) -> None:
        state["claim_count"] = int(state["claim_count"]) + 1
        state["diagnosis_counts"][self._normalize_icd10(claim.icd10_code)] += 1
        if drug_class is not None and drug is not None:
            state["therapeutic_counts"][self._therapeutic_class(drug_class)] += 1
            state["last_drug_by_class"][drug_class] = dict(drug)
        elif drug_class is not None:
            # A simulated discontinuation ends continuity for the next claim;
            # subsequent prescribing is therefore a fresh initiation.
            state["last_drug_by_class"].pop(drug_class, None)

    def _drug_class_compatible(self, icd10: str, drug_class: str) -> bool:
        return diagnosis_drug_compatible(
            icd10,
            drug_class,
            self.clinical_rules.get("diagnosis_drug_compatibility"),
        )

    def _compatible_drug_class_for_icd(self, icd10: str) -> Optional[str]:
        for drug_class in sorted(self.catalog):
            if self._drug_class_compatible(icd10, drug_class):
                return drug_class
        return None

    def _drug_class_for_icd(self, icd10: str) -> Optional[str]:
        if self._starts_with_any(icd10, ("I10", "I11", "I12", "I13", "I15")):
            return "antihypertensive"
        if self._starts_with_any(icd10, ("I20", "I21", "I22", "I25", "I48", "I50")):
            return "cardiovascular"
        if self._starts_with_any(icd10, ("E10", "E11", "E12", "E13", "E14")):
            return "antidiabetic"
        if self._starts_with_any(icd10, ("J40", "J41", "J42", "J43", "J44", "J45")):
            return "respiratory"
        if self._starts_with_any(icd10, ("A", "B", "J00", "J01", "J02", "J03", "J04", "J06", "J09", "J10", "J11", "J12", "J13", "J14", "J15", "J18", "N10", "N30")):
            return "antibiotic"
        if self._starts_with_any(icd10, ("M", "S", "T")):
            return "analgesic"
        if self._starts_with_any(icd10, ("K20", "K21", "K25", "K26", "K29", "K30", "K70", "K71", "K72", "K73", "K74", "K76")):
            return "gastrointestinal"
        if self._starts_with_any(icd10, ("N40", "N41", "N42")):
            return "urology"
        if self._starts_with_any(icd10, ("F20", "F25", "F31", "F32", "F33", "F4")):
            return "psychiatric"
        if self._starts_with_any(icd10, ("L", "H10")):
            return "dermatology"
        return None

    def _drug_tuple(
        self,
        seq: int,
        claim: object,
        drug_class: str,
        drug: dict[str, object],
        fallback_reason: str = "none",
        context: dict[str, object] | None = None,
        continuity_state: str = "initiated",
    ) -> tuple[object, ...]:
        context = context or {
            "episode_position": 1,
            "prior_patient_claim_count": 0,
            "clinical_context_score": 0.0,
        }
        chronic = int(claim.is_chronic) == 1
        if chronic or str(claim.claim_type) == "followup":
            choices, probabilities = [14, 28, 30, 56], [0.18, 0.42, 0.30, 0.10]
        elif drug_class == "antibiotic":
            choices, probabilities = [3, 5, 7, 10], [0.20, 0.35, 0.35, 0.10]
        else:
            choices, probabilities = [5, 7, 14, 28], [0.30, 0.35, 0.25, 0.10]
        draw = stable_unit_interval(self.config.random_seed, "days_supply", claim.claim_id, drug_class)
        cumulative = 0.0
        days_supply = int(choices[-1])
        for choice, probability in zip(choices, probabilities):
            cumulative += probability
            if draw < cumulative:
                days_supply = int(choice)
                break
        if continuity_state == "escalated":
            days_supply = max(days_supply, int(self.config.legitimate_long_supply_days))
        if drug_class in {"respiratory", "urology"}:
            daily_units = 1
        else:
            daily_draw = stable_unit_interval(self.config.random_seed, "daily_units", claim.claim_id, drug_class)
            daily_units = 1 if daily_draw < 0.35 else 2 if daily_draw < 0.80 else 3
        quantity = int(max(1, days_supply * daily_units))
        points_per_unit = float(drug["points_per_unit"])
        total_points = round(quantity * points_per_unit, 2)
        route = "inhaled" if drug_class == "respiratory" else "oral"
        prior_class_count = int(context.get("prior_same_therapeutic_class_count", 0))
        legitimate_hard_negative = int(
            days_supply >= int(self.config.legitimate_long_supply_days)
            and (chronic or continuity_state in {"continued", "escalated"})
        )
        return (
            f"{self.config.drug_id_prefix}{seq:012d}",
            str(claim.claim_id),
            str(claim.patient_id),
            str(claim.provider_id),
            str(drug["code"]),
            str(drug["name_ja"]),
            str(drug["name_en"]),
            drug_class,
            route,
            str(drug["unit"]),
            quantity,
            days_supply,
            points_per_unit,
            total_points,
            pd.Timestamp(claim.claim_date).strftime("%Y-%m-%d"),
            int(str(claim.care_setting) == "outpatient"),
            self._therapeutic_class(drug_class),
            "chronic" if chronic or str(claim.claim_type) == "followup" else "acute",
            0,
            120 if drug_class != "urology" else 120,
            int(False),
            str(fallback_reason),
            int(context.get("episode_position", 1)),
            int(context.get("prior_patient_claim_count", 0)),
            prior_class_count,
            str(continuity_state),
            float(context.get("clinical_context_score", 0.0)),
            legitimate_hard_negative,
            "DRUG_LONGITUDINAL_CONTEXT_V12",
        )

    def _apply_claim_totals(self, claims: pd.DataFrame, drugs: pd.DataFrame) -> pd.DataFrame:
        updated = claims.copy()
        drug_points = drugs.groupby("claim_id")["total_points"].sum() if not drugs.empty else pd.Series(dtype=float)
        current_points = pd.to_numeric(updated["total_points"], errors="coerce").fillna(0.0)
        updated["total_points"] = (current_points + updated["claim_id"].map(drug_points).fillna(0.0)).round(2)
        updated["total_cost_yen"] = (updated["total_points"] * self.config.cost_yen_per_point).round().astype(int)
        updated["claim_date"] = pd.to_datetime(updated["claim_date"]).dt.strftime("%Y-%m-%d")
        return updated

    def _validate_outputs(self, updated_claims: pd.DataFrame, drugs: pd.DataFrame) -> None:
        if drugs.empty:
            raise ValueError("claim_drugs output is empty; configure explicitly if an empty drug table is desired.")
        if drugs["claim_drug_id"].duplicated().any():
            raise ValueError("claim_drug_id must be unique.")
        if drugs[self.CLAIM_DRUG_COLUMNS].isna().any().any():
            raise ValueError("claim_drugs contains null values.")
        claim_ids = set(updated_claims["claim_id"].astype(str))
        if not set(drugs["claim_id"].astype(str)).issubset(claim_ids):
            raise ValueError("Every drug claim_id must exist in claims.")
        if (drugs["quantity"] <= 0).any() or (drugs["days_supply"] <= 0).any() or (drugs["points_per_unit"] < 0).any():
            raise ValueError("Drug quantity, days_supply, and points must be non-negative/positive as applicable.")
        expected = (drugs["quantity"] * drugs["points_per_unit"]).round(2)
        if not np.allclose(expected, drugs["total_points"]):
            raise ValueError("Drug total_points must equal quantity * points_per_unit.")
        if not drugs["outside_hospital_flag"].isin({0, 1}).all():
            raise ValueError("outside_hospital_flag must be 0/1.")

    @staticmethod
    def _therapeutic_class(drug_class: str) -> str:
        mapping = {
            "antihypertensive": "cardiometabolic",
            "antidiabetic": "cardiometabolic",
            "cardiovascular": "cardiometabolic",
            "antibiotic": "antiinfective",
            "analgesic": "pain",
            "respiratory": "respiratory",
            "gastrointestinal": "gastrointestinal",
            "urology": "urology",
            "psychiatric": "psychiatric",
            "dermatology": "dermatology",
        }
        return mapping.get(str(drug_class), "other")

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
    generator = DrugAssignmentGenerator(
        claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_diagnoses_csv=SYNTHETIC_DIR / "claim_diagnoses.csv",
        drug_master_csv=DATA_DIR / "drug_master.csv",
        config=DrugAssignmentConfig(random_seed=2025),
    )
    claims, drugs = generator.generate_to_csv(
        updated_claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_drugs_csv=SYNTHETIC_DIR / "claim_drugs.csv",
    )
    print(claims.head())
    print(drugs.head())
    print(f"Generated drugs: {len(drugs):,}")
