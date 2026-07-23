"""
DiagnosisAssignmentGenerator
============================

Creates claim_diagnoses.csv and updates claims.primary_diagnosis_code for a
synthetic Japanese healthcare anti-fraud claims dataset.

This generator assigns diagnoses after claim-header generation and before
procedure/drug/DPC assignment. It keeps fraud injection separate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import load_clinical_rule_files


@dataclass(frozen=True)
class DiagnosisAssignmentConfig:
    random_seed: int = 42
    max_secondary_diagnoses: int = 3
    suspected_probability: float = 0.03
    emergency_suspected_probability: float = 0.08
    chronic_followup_primary_chronic_lift: float = 0.85
    inpatient_primary_dpc_lift: float = 0.75
    secondary_base_probability: float = 0.20
    secondary_per_comorbidity_probability: float = 0.18
    elderly_age_threshold: int = 65
    diagnosis_id_prefix: str = "CDX"
    max_primary_candidate_pool_size: int = 1200
    max_secondary_candidate_pool_size: int = 5000
    excluded_disease_name_tokens: tuple[str, ...] = ("未コード化", "疑い", "の疑い")
    secondary_comorbidity_icd_prefixes: tuple[str, ...] = (
        "E10", "E11", "E12", "E13", "E14", "E66",
        "I10", "I11", "I12", "I13", "I15", "I20", "I25", "I48", "I50",
        "J44", "J45", "N18", "N19", "F32", "F33", "K70", "K73", "K74", "K76",
        "M15", "M16", "M17", "M19",
    )
    female_only_icd_prefixes: tuple[str, ...] = (
        "O", "Z34", "Z35", "N70", "N71", "N72", "N73", "N80", "N81", "N83",
        "C53", "C54", "C56",
    )
    male_only_icd_prefixes: tuple[str, ...] = (
        "C60", "C61", "C62", "C63",
        "N40", "N41", "N42", "N43", "N44", "N45", "N46", "N47", "N48", "N49", "N50", "N51",
    )
    female_only_disease_name_tokens: tuple[str, ...] = (
        "妊娠", "分娩", "産褥", "胎児", "子宮", "卵巣", "卵管", "膣", "外陰", "胎盤",
    )
    male_only_disease_name_tokens: tuple[str, ...] = (
        "前立腺", "精巣", "陰茎", "精索", "精管", "精子", "男性",
    )
    chronic_icd_prefixes: tuple[str, ...] = (
        "E10", "E11", "E12", "E13", "E14", "E66",
        "I10", "I11", "I12", "I13", "I15", "I20", "I25", "I48", "I50",
        "J40", "J41", "J42", "J43", "J44", "J45", "N18", "N19",
        "F20", "F25", "F31", "F32", "F33",
        "M05", "M06", "M15", "M16", "M17", "M18", "M19",
        "K70", "K71", "K72", "K73", "K74", "K76", "C",
    )
    acute_icd_prefixes: tuple[str, ...] = (
        "A", "B", "J00", "J01", "J02", "J03", "J04", "J06", "J09", "J10", "J11",
        "K35", "K80", "K81", "N10", "N20", "N30", "S", "T", "R",
    )
    inpatient_icd_prefixes: tuple[str, ...] = (
        "C", "D", "I21", "I22", "I50", "I60", "I61", "I63", "I64",
        "J12", "J13", "J14", "J15", "J18", "J44", "K35", "K56", "K80", "K81",
        "N17", "N18", "S", "T",
    )
    specialty_icd_prefixes: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "internal_medicine": ("A", "B", "C", "D", "E", "I", "J", "K", "N", "R"),
            "general_medicine": ("A", "B", "E", "I", "J", "K", "N", "R"),
            "cardiology": ("I", "E10", "E11"),
            "cardiovascular_surgery": ("I", "Q20", "Q21", "Q22", "Q23", "Q24"),
            "gastroenterology": ("K", "C15", "C16", "C17", "C18", "C19", "C20", "C22", "C25"),
            "respiratory_medicine": ("J", "C33", "C34"),
            "orthopedics": ("M", "S", "T"),
            "neurosurgery": ("G", "I60", "I61", "I62", "I63", "S06", "C70", "C71", "D32", "D33"),
            "neurology": ("G", "I60", "I61", "I63", "F00", "F01", "F02", "F03"),
            "psychiatry": ("F",),
            "pediatrics": ("A", "B", "J", "K", "L", "Q", "P"),
            "obstetrics_gynecology": ("N70", "N71", "N72", "N73", "N80", "N81", "N83", "O", "Z34", "Z35", "C53", "C54", "C56"),
            "dermatology": ("L", "B35", "B36", "B37"),
            "ophthalmology": ("H00", "H01", "H02", "H03", "H04", "H05", "H10", "H11", "H15", "H16", "H17", "H18", "H25", "H26", "H35", "H40"),
            "otolaryngology": ("H60", "H61", "H65", "H66", "H68", "H69", "H70", "H71", "H72", "H73", "H80", "H81", "H90", "H91", "J30", "J31", "J32", "J33", "J34", "J35", "J36", "J37", "J38"),
            "urology": ("N", "C61", "C62", "C64", "C65", "C66", "C67", "C68"),
            "dialysis": ("N18", "N19", "E10", "E11", "I12", "I13"),
            "oncology": ("C", "D00", "D01", "D02", "D03", "D04", "D05", "D06", "D07", "D09"),
            "hematology": ("C81", "C82", "C83", "C84", "C85", "C86", "C88", "C90", "C91", "C92", "C93", "C94", "C95", "D50", "D51", "D52", "D53", "D60", "D61", "D64"),
            "emergency_medicine": ("A", "B", "I21", "I60", "I61", "I63", "J18", "K35", "N10", "R", "S", "T"),
            "radiology": ("C", "D", "R", "S", "T"),
            "rehabilitation": ("I69", "M", "S", "T", "G80", "G81", "G82"),
            "anesthesiology": ("M", "G", "R", "S", "T"),
            "general_surgery": ("K35", "K40", "K41", "K42", "K43", "K44", "K56", "K80", "K81", "C", "D", "S", "T"),
            "plastic_surgery": ("S", "T", "L", "Q"),
            "dentistry": ("K00", "K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "K09", "K10", "K11", "K12", "K13", "K14"),
        }
    )


class DiagnosisAssignmentGenerator:
    REQUIRED_CLAIM_COLUMNS = {
        "claim_id", "episode_id", "patient_id", "provider_id", "claim_date", "care_setting",
        "claim_type", "patient_age_at_claim", "patient_sex", "selected_specialty", "primary_diagnosis_code",
    }
    REQUIRED_PATIENT_COLUMNS = {"patient_id", "chronic_condition_flag", "comorbidity_count", "patient_risk_band", "age", "sex"}
    REQUIRED_DISEASE_COLUMNS = {"disease_code", "disease_name_ja", "primary_icd10_code"}
    REQUIRED_ICD_COLUMNS = {"normalized_code", "title_eng", "title_ja", "chapter_id"}
    CLAIM_DIAGNOSIS_COLUMNS = [
        "claim_diagnosis_id", "claim_id", "patient_id", "provider_id", "diagnosis_code",
        "diagnosis_name_ja", "diagnosis_name_en", "icd10_code", "diagnosis_role", "onset_date",
        "is_chronic", "is_suspected", "icd_chapter", "mdc_code", "is_age_restricted",
        "is_sex_restricted", "comorbidity_group",
    ]

    def __init__(
        self,
        claims_csv: str | Path,
        patients_csv: str | Path,
        episodes_csv: str | Path,
        disease_name_master_csv: str | Path,
        icd10_master_csv: str | Path,
        dpc_icd_mapping_csv: Optional[str | Path] = None,
        config: Optional[DiagnosisAssignmentConfig] = None,
    ) -> None:
        self.claims_csv = Path(claims_csv)
        self.patients_csv = Path(patients_csv)
        self.episodes_csv = Path(episodes_csv)
        self.disease_name_master_csv = Path(disease_name_master_csv)
        self.icd10_master_csv = Path(icd10_master_csv)
        self.dpc_icd_mapping_csv = Path(dpc_icd_mapping_csv) if dpc_icd_mapping_csv else None
        self.config = config or DiagnosisAssignmentConfig()
        self._age_constraint_rules = tuple(
            rule
            for rule in load_clinical_rule_files().get("icd_age_sex_constraints", [])
            if "max_age_years" in rule or "min_age_years" in rule
        )
        if not self._age_constraint_rules:
            raise ValueError("At least one canonical ICD age-constraint rule is required.")
        self.rng = np.random.default_rng(self.config.random_seed)
        paths = [self.claims_csv, self.patients_csv, self.episodes_csv, self.disease_name_master_csv, self.icd10_master_csv]
        if self.dpc_icd_mapping_csv is not None:
            paths.append(self.dpc_icd_mapping_csv)
        self._assert_files_exist(paths)
        self.claims = self._load_claims()
        self.patients = self._load_patients()
        self.episodes = self._load_episodes()
        self.dpc_icd_codes, self.dpc_icd_prefixes, self.dpc_mdc_by_icd = self._load_dpc_icd_codes()
        self.diagnosis_pool = self._build_diagnosis_pool()
        self._prepare_numpy_views()
        self._candidate_cache: dict[tuple[str, str, str], np.ndarray] = {}

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        ctx = self._build_claim_context()
        rows: list[tuple[object, ...]] = []
        primary_codes: list[str] = []
        episode_primary_indices: dict[str, int] = {}
        episode_primary_onsets: dict[str, pd.Timestamp] = {}
        diag_seq = 1

        for claim in ctx.itertuples(index=False):
            episode_id = str(claim.episode_id)
            if episode_id not in episode_primary_indices:
                episode_primary_indices[episode_id] = self._sample_primary_index(claim)
                episode_primary_onsets[episode_id] = self._primary_onset_date(
                    claim,
                    bool(self.is_chronic[episode_primary_indices[episode_id]]),
                )
            primary_idx = episode_primary_indices[episode_id]
            primary_code = self.diagnosis_code[primary_idx]
            primary_codes.append(primary_code)
            rows.append(self._diagnosis_tuple(diag_seq, claim, primary_idx, "PRIMARY", episode_primary_onsets[episode_id], self._is_suspected(claim)))
            diag_seq += 1

            n_secondary = self._secondary_diagnosis_count(claim)
            if n_secondary:
                sec_indices = self._sample_secondary_indices(claim, n_secondary, primary_idx)
                for sec_idx in sec_indices:
                    rows.append(self._diagnosis_tuple(diag_seq, claim, int(sec_idx), "SECONDARY", self._secondary_onset_date(claim, bool(self.is_chronic[sec_idx])), False))
                    diag_seq += 1

        updated_claims = self.claims.copy()
        updated_claims["primary_diagnosis_code"] = primary_codes
        claim_diagnoses = pd.DataFrame.from_records(rows, columns=self.CLAIM_DIAGNOSIS_COLUMNS)
        self._validate_outputs(updated_claims, claim_diagnoses)
        return updated_claims, claim_diagnoses

    def generate_to_csv(self, updated_claims_csv: str | Path, claim_diagnoses_csv: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        updated_claims_csv = Path(updated_claims_csv)
        claim_diagnoses_csv = Path(claim_diagnoses_csv)
        updated_claims_csv.parent.mkdir(parents=True, exist_ok=True)
        claim_diagnoses_csv.parent.mkdir(parents=True, exist_ok=True)
        updated_claims, claim_diagnoses = self.generate()
        updated_claims.to_csv(updated_claims_csv, index=False, encoding="utf-8-sig")
        claim_diagnoses.to_csv(claim_diagnoses_csv, index=False, encoding="utf-8-sig")
        return updated_claims, claim_diagnoses

    def _load_claims(self) -> pd.DataFrame:
        df = pd.read_csv(self.claims_csv, dtype={"claim_id": "string", "episode_id": "string", "patient_id": "string", "provider_id": "string"})
        missing = self.REQUIRED_CLAIM_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claims.csv is missing required column(s): {sorted(missing)}")
        df["claim_date"] = pd.to_datetime(df["claim_date"], errors="raise")
        return df.reset_index(drop=True)

    def _load_patients(self) -> pd.DataFrame:
        df = pd.read_csv(self.patients_csv, dtype={"patient_id": "string"})
        missing = self.REQUIRED_PATIENT_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"patients.csv is missing required column(s): {sorted(missing)}")
        return df.drop_duplicates(subset=["patient_id"], keep="first")

    def _load_episodes(self) -> pd.DataFrame:
        df = pd.read_csv(self.episodes_csv, dtype={"episode_id": "string"})
        required = {"episode_id", "episode_start_date", "episode_end_date", "episode_type", "episode_risk_band"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"episodes.csv is missing required column(s): {sorted(missing)}")
        return df.drop_duplicates(subset=["episode_id"], keep="first")

    def _load_dpc_icd_codes(self) -> tuple[set[str], tuple[str, ...], dict[str, str]]:
        if self.dpc_icd_mapping_csv is None:
            return set(), tuple(), {}
        dpc = pd.read_csv(self.dpc_icd_mapping_csv, dtype={"icd_code": "string"})
        if "icd_code" not in dpc.columns:
            return set(), tuple(), {}
        codes = dpc["icd_code"].dropna().map(self._normalize_icd10)
        wildcard_prefixes = tuple(sorted({c.replace("$", "") for c in codes if "$" in c and c.replace("$", "")}))
        exact_codes = {c for c in codes if "$" not in c}
        mdc_by_icd = {}
        if "mdc_code" in dpc.columns:
            for row in dpc.dropna(subset=["icd_code", "mdc_code"]).itertuples(index=False):
                mdc_by_icd[self._normalize_icd10(getattr(row, "icd_code"))] = str(getattr(row, "mdc_code"))
        return exact_codes, wildcard_prefixes, mdc_by_icd

    def _build_diagnosis_pool(self) -> pd.DataFrame:
        disease = pd.read_csv(self.disease_name_master_csv, dtype={"disease_code": "string", "primary_icd10_code": "string"})
        missing = self.REQUIRED_DISEASE_COLUMNS - set(disease.columns)
        if missing:
            raise ValueError(f"disease_name_master.csv is missing required column(s): {sorted(missing)}")
        disease = disease[["disease_code", "disease_name_ja", "primary_icd10_code"]].dropna().copy()
        disease["raw_icd10_code"] = disease["primary_icd10_code"].map(self._normalize_icd10)
        disease = disease[disease["raw_icd10_code"].str.len() >= 3]
        for token in self.config.excluded_disease_name_tokens:
            disease = disease[~disease["disease_name_ja"].astype(str).str.contains(token, regex=False, na=False)]

        icd = pd.read_csv(self.icd10_master_csv, dtype={"normalized_code": "string"})
        missing = self.REQUIRED_ICD_COLUMNS - set(icd.columns)
        if missing:
            raise ValueError(f"icd10 master is missing required column(s): {sorted(missing)}")
        icd = icd[["normalized_code", "title_eng", "title_ja", "chapter_id"]].copy()
        icd["icd10_code"] = icd["normalized_code"].map(self._normalize_icd10)
        icd = icd.drop_duplicates(subset=["icd10_code"], keep="first")
        valid_icd_codes = set(icd["icd10_code"].dropna().astype(str))
        disease["icd10_code"] = disease["raw_icd10_code"].map(lambda c: self._resolve_icd10_code(c, valid_icd_codes))
        disease = disease.dropna(subset=["icd10_code"])

        pool = disease.merge(icd, on="icd10_code", how="left")
        pool["diagnosis_code"] = pool["disease_code"].astype(str)
        pool["diagnosis_name_ja"] = pool["disease_name_ja"].astype(str)
        pool["diagnosis_name_en"] = pool["title_eng"].fillna(pool["icd10_code"])
        pool = pool.drop_duplicates(subset=["diagnosis_code"], keep="first")
        pool["is_chronic"] = pool["icd10_code"].map(lambda c: self._starts_with_any(c, self.config.chronic_icd_prefixes))
        pool["is_acute"] = pool["icd10_code"].map(lambda c: self._starts_with_any(c, self.config.acute_icd_prefixes))
        pool["is_inpatient_compatible"] = pool["icd10_code"].map(lambda c: self._starts_with_any(c, self.config.inpatient_icd_prefixes))
        pool["is_dpc_mapped"] = pool["icd10_code"].map(self._is_dpc_mapped_code) if (self.dpc_icd_codes or self.dpc_icd_prefixes) else False
        pool["is_female_only"] = pool.apply(
            lambda row: self._starts_with_any(row["icd10_code"], self.config.female_only_icd_prefixes)
            or self._contains_any_token(row["diagnosis_name_ja"], self.config.female_only_disease_name_tokens),
            axis=1,
        )
        pool["is_male_only"] = pool.apply(
            lambda row: self._starts_with_any(row["icd10_code"], self.config.male_only_icd_prefixes)
            or self._contains_any_token(row["diagnosis_name_ja"], self.config.male_only_disease_name_tokens),
            axis=1,
        )
        pool = pool[
            [
                "diagnosis_code", "diagnosis_name_ja", "diagnosis_name_en", "icd10_code",
                "is_chronic", "is_acute", "is_inpatient_compatible", "is_dpc_mapped",
                "is_female_only", "is_male_only",
            ]
        ]
        if pool.empty:
            raise ValueError("Diagnosis pool is empty after filtering.")
        return pool.reset_index(drop=True)

    def _prepare_numpy_views(self) -> None:
        self.diagnosis_code = self.diagnosis_pool["diagnosis_code"].astype(str).to_numpy()
        self.diagnosis_name_ja = self.diagnosis_pool["diagnosis_name_ja"].astype(str).to_numpy()
        self.diagnosis_name_en = self.diagnosis_pool["diagnosis_name_en"].astype(str).to_numpy()
        self.icd10_code = self.diagnosis_pool["icd10_code"].astype(str).to_numpy()
        self.is_chronic = self.diagnosis_pool["is_chronic"].to_numpy(dtype=bool)
        self.is_acute = self.diagnosis_pool["is_acute"].to_numpy(dtype=bool)
        self.is_inpatient_compatible = self.diagnosis_pool["is_inpatient_compatible"].to_numpy(dtype=bool)
        self.is_dpc_mapped = self.diagnosis_pool["is_dpc_mapped"].to_numpy(dtype=bool)
        self.is_female_only = self.diagnosis_pool["is_female_only"].to_numpy(dtype=bool)
        self.is_male_only = self.diagnosis_pool["is_male_only"].to_numpy(dtype=bool)
        self.is_age_restricted = np.array(
            [self._code_has_age_constraint(c) for c in self.icd10_code],
            dtype=bool,
        )
        self.all_indices = np.arange(len(self.diagnosis_pool), dtype=np.int64)
        self.chronic_indices = self.all_indices[self.is_chronic]
        self.secondary_comorbidity_indices = self.all_indices[
            [self._starts_with_any(c, self.config.secondary_comorbidity_icd_prefixes) for c in self.icd10_code]
        ]
        self.pediatric_secondary_indices = self.all_indices[[self._starts_with_any(c, ("J", "A", "B", "L", "Q")) for c in self.icd10_code]]
        self.elderly_compatible = np.array([self._starts_with_any(c, ("C", "D", "E10", "E11", "I", "J44", "M", "N18")) for c in self.icd10_code], dtype=bool)

    def _build_claim_context(self) -> pd.DataFrame:
        patient_cols = ["patient_id", "chronic_condition_flag", "comorbidity_count", "patient_risk_band"]
        episode_cols = ["episode_id", "episode_start_date", "episode_end_date", "episode_type", "episode_risk_band"]
        ctx = self.claims.merge(self.patients[patient_cols], on="patient_id", how="left")
        ctx = ctx.merge(self.episodes[episode_cols], on="episode_id", how="left")
        if ctx[patient_cols + episode_cols].isna().any().any():
            missing = ctx.columns[ctx.isna().any()].tolist()
            raise ValueError(f"Claim context has missing joined values in: {missing}")
        ctx["episode_start_date"] = pd.to_datetime(ctx["episode_start_date"], errors="raise")
        ctx["episode_end_date"] = pd.to_datetime(ctx["episode_end_date"], errors="raise")
        claim_age = pd.to_numeric(ctx["patient_age_at_claim"], errors="coerce")
        if claim_age.isna().any() or (claim_age < 0).any():
            raise ValueError("patient_age_at_claim must be a non-negative numeric value for every claim.")
        ctx["patient_age_at_claim"] = claim_age
        # A PRIMARY diagnosis is shared across an episode. Use the oldest claim
        # age in that episode so an episode crossing the age boundary cannot
        # receive an age-limited diagnosis on its earlier claims.
        ctx["episode_max_patient_age_at_claim"] = ctx.groupby("episode_id", sort=False)[
            "patient_age_at_claim"
        ].transform("max")
        ctx["episode_min_patient_age_at_claim"] = ctx.groupby("episode_id", sort=False)[
            "patient_age_at_claim"
        ].transform("min")
        return ctx

    def _candidate_indices(self, specialty: str, claim_type: str, care_setting: str) -> np.ndarray:
        key = (specialty, claim_type, care_setting)
        if key in self._candidate_cache:
            return self._candidate_cache[key]
        prefixes = self.config.specialty_icd_prefixes.get(specialty, self.config.specialty_icd_prefixes["general_medicine"])
        base_mask = np.array([self._starts_with_any(c, prefixes) for c in self.icd10_code], dtype=bool)
        indices = self.all_indices[base_mask]
        if claim_type == "emergency":
            narrowed = indices[self.is_acute[indices]]
            if len(narrowed) >= 25:
                indices = narrowed
        elif claim_type == "dpc":
            narrowed = indices[self.is_dpc_mapped[indices]]
            if len(narrowed) >= 25:
                indices = narrowed
            else:
                narrowed = indices[self.is_inpatient_compatible[indices]]
                if len(narrowed) >= 25:
                    indices = narrowed
        elif care_setting == "inpatient":
            narrowed = indices[self.is_inpatient_compatible[indices]]
            if len(narrowed) >= 25:
                indices = narrowed
        if len(indices) == 0:
            indices = self.all_indices
        if len(indices) > self.config.max_primary_candidate_pool_size:
            # Keep each clinical pool bounded for 1M+ claim scalability.
            # Sampling remains reproducible because it uses this generator RNG.
            indices = self.rng.choice(indices, size=self.config.max_primary_candidate_pool_size, replace=False)
        self._candidate_cache[key] = indices
        return indices

    def _sample_primary_index(self, claim: object) -> int:
        indices = self._candidate_indices(str(claim.selected_specialty), str(claim.claim_type), str(claim.care_setting))
        indices = self._filter_by_patient_constraints(
            indices,
            claim,
            patient_ages=(
                float(claim.episode_min_patient_age_at_claim),
                float(claim.episode_max_patient_age_at_claim),
            ),
        )
        weights = np.ones(len(indices), dtype=float)
        if str(claim.claim_type) == "followup" or int(claim.chronic_condition_flag) == 1:
            weights += self.is_chronic[indices].astype(float) * self.config.chronic_followup_primary_chronic_lift
        if str(claim.claim_type) == "emergency":
            weights += self.is_acute[indices].astype(float) * 0.90
        if str(claim.claim_type) == "dpc":
            weights += self.is_dpc_mapped[indices].astype(float) * self.config.inpatient_primary_dpc_lift
            weights += self.is_inpatient_compatible[indices].astype(float) * 0.35
        if str(claim.care_setting) == "inpatient":
            weights += self.is_inpatient_compatible[indices].astype(float) * 0.40
        if int(claim.patient_age_at_claim) >= self.config.elderly_age_threshold:
            weights += self.elderly_compatible[indices].astype(float) * 0.30
        weights = weights / weights.sum()
        return int(self.rng.choice(indices, p=weights))

    def _secondary_diagnosis_count(self, claim: object) -> int:
        comorbidity_count = int(claim.comorbidity_count)
        p = self.config.secondary_base_probability + self.config.secondary_per_comorbidity_probability * comorbidity_count
        if int(claim.chronic_condition_flag) == 1:
            p += 0.20
        if str(claim.patient_risk_band) == "HIGH":
            p += 0.20
        elif str(claim.patient_risk_band) == "MEDIUM":
            p += 0.10
        p = min(p, 0.95)
        return int(self.rng.binomial(self.config.max_secondary_diagnoses, p / self.config.max_secondary_diagnoses))

    def _sample_secondary_indices(self, claim: object, n: int, primary_idx: int) -> np.ndarray:
        candidates = self.secondary_comorbidity_indices if len(self.secondary_comorbidity_indices) else self.chronic_indices
        if len(candidates) > self.config.max_secondary_candidate_pool_size:
            candidates = self.rng.choice(candidates, size=self.config.max_secondary_candidate_pool_size, replace=False)
        if int(claim.patient_age_at_claim) < 18 and len(self.pediatric_secondary_indices) >= 10:
            candidates = self.pediatric_secondary_indices
        candidates = self._filter_by_patient_constraints(candidates, claim)
        candidates = candidates[self.icd10_code[candidates] != self.icd10_code[primary_idx]]
        if len(candidates) == 0:
            candidates = self.all_indices[self.icd10_code != self.icd10_code[primary_idx]]
            candidates = self._filter_by_patient_constraints(candidates, claim)
        n = min(n, len(candidates))
        return self.rng.choice(candidates, size=n, replace=False)

    def _filter_by_patient_constraints(
        self,
        indices: np.ndarray,
        claim: object,
        *,
        patient_age: float | None = None,
        patient_ages: Iterable[float] | None = None,
    ) -> np.ndarray:
        if len(indices) == 0:
            return indices
        sex = str(getattr(claim, "patient_sex", "")).upper().strip()
        if patient_ages is not None:
            ages = tuple(float(value) for value in patient_ages)
        else:
            age = patient_age
            if age is None:
                age = pd.to_numeric(
                    getattr(claim, "patient_age_at_claim", np.nan),
                    errors="coerce",
                )
            ages = (float(age),) if not pd.isna(age) else tuple()
        if not ages or any(not np.isfinite(age) or age < 0 for age in ages):
            raise ValueError("patient_age_at_claim must be a non-negative numeric value.")

        def compatible(candidate_indices: np.ndarray) -> np.ndarray:
            mask = np.ones(len(candidate_indices), dtype=bool)
            if sex == "M":
                mask &= ~self.is_female_only[candidate_indices]
            elif sex == "F":
                mask &= ~self.is_male_only[candidate_indices]
            for age in ages:
                mask &= self._age_compatible_mask(candidate_indices, age)
            return candidate_indices[mask]

        filtered = compatible(indices)
        if len(filtered) == 0:
            fallback = compatible(self.all_indices)
            if len(fallback) == 0:
                raise ValueError(
                    "Diagnosis pool contains no age- and sex-compatible candidates "
                    f"for patient sex={sex!r}, ages={ages!r}."
                )
            return fallback
        return filtered

    def _diagnosis_tuple(self, seq: int, claim: object, idx: int, role: str, onset_date: pd.Timestamp, is_suspected: bool) -> tuple[object, ...]:
        return (
            f"{self.config.diagnosis_id_prefix}{seq:012d}",
            str(claim.claim_id),
            str(claim.patient_id),
            str(claim.provider_id),
            self.diagnosis_code[idx],
            self.diagnosis_name_ja[idx],
            self.diagnosis_name_en[idx],
            self.icd10_code[idx],
            role,
            pd.Timestamp(onset_date).strftime("%Y-%m-%d"),
            int(bool(self.is_chronic[idx])),
            int(bool(is_suspected)),
            self._icd_chapter(self.icd10_code[idx]),
            self._mdc_for_icd(self.icd10_code[idx]),
            int(bool(self.is_age_restricted[idx])),
            int(bool(self.is_female_only[idx] or self.is_male_only[idx])),
            self._comorbidity_group(self.icd10_code[idx]),
        )

    def _primary_onset_date(self, claim: object, is_chronic: bool) -> pd.Timestamp:
        claim_date = pd.Timestamp(claim.claim_date)
        if is_chronic:
            return claim_date - pd.Timedelta(days=int(self.rng.integers(30, 365 * 5 + 1)))
        return pd.Timestamp(claim.episode_start_date)

    def _secondary_onset_date(self, claim: object, is_chronic: bool) -> pd.Timestamp:
        claim_date = pd.Timestamp(claim.claim_date)
        if is_chronic:
            return claim_date - pd.Timedelta(days=int(self.rng.integers(90, 365 * 8 + 1)))
        return claim_date

    def _is_suspected(self, claim: object) -> bool:
        p = self.config.emergency_suspected_probability if str(claim.claim_type) == "emergency" else self.config.suspected_probability
        return bool(self.rng.random() < p)

    def _mdc_for_icd(self, code: object) -> str:
        normalized = self._normalize_icd10(code)
        if normalized in self.dpc_mdc_by_icd:
            return self.dpc_mdc_by_icd[normalized]
        wildcard = [(prefix.replace("$", ""), mdc) for prefix, mdc in self.dpc_mdc_by_icd.items() if "$" in prefix]
        for prefix, mdc in sorted(wildcard, key=lambda item: len(item[0]), reverse=True):
            if normalized.startswith(prefix):
                return mdc
        return "NO_MDC"

    @staticmethod
    def _icd_chapter(code: object) -> str:
        normalized = DiagnosisAssignmentGenerator._normalize_icd10(code)
        return normalized[:1]

    @classmethod
    def _comorbidity_group(cls, code: object) -> str:
        normalized = cls._normalize_icd10(code)
        if cls._starts_with_any(normalized, ("E10", "E11", "E12", "E13", "E14")):
            return "diabetes"
        if cls._starts_with_any(normalized, ("I10", "I11", "I12", "I13", "I15")):
            return "hypertension"
        if cls._starts_with_any(normalized, ("I20", "I25", "I48", "I50")):
            return "cardiovascular"
        if cls._starts_with_any(normalized, ("J40", "J41", "J42", "J43", "J44", "J45")):
            return "respiratory"
        if cls._starts_with_any(normalized, ("N18", "N19")):
            return "renal"
        return "none"

    def _validate_outputs(self, updated_claims: pd.DataFrame, claim_diagnoses: pd.DataFrame) -> None:
        if claim_diagnoses.empty:
            raise ValueError("claim_diagnoses output is empty.")
        if claim_diagnoses["claim_diagnosis_id"].duplicated().any():
            raise ValueError("claim_diagnosis_id must be unique.")
        claim_ids = set(updated_claims["claim_id"].astype(str))
        if not set(claim_diagnoses["claim_id"].astype(str)).issubset(claim_ids):
            raise ValueError("Every claim_id in claim_diagnoses must exist in claims.")
        primary = claim_diagnoses[claim_diagnoses["diagnosis_role"] == "PRIMARY"]
        primary_counts = primary.groupby("claim_id").size()
        if len(primary_counts) != len(updated_claims) or not (primary_counts == 1).all():
            raise ValueError("Every claim must have exactly one PRIMARY diagnosis.")
        if primary["claim_id"].duplicated().any():
            raise ValueError("No duplicate PRIMARY diagnosis per claim is allowed.")
        if updated_claims["primary_diagnosis_code"].isna().any() or (updated_claims["primary_diagnosis_code"].astype(str) == "UNKNOWN").any():
            raise ValueError("No claim may remain UNKNOWN/null in primary_diagnosis_code.")
        if not claim_diagnoses["diagnosis_role"].isin({"PRIMARY", "SECONDARY"}).all():
            raise ValueError("diagnosis_role must be PRIMARY or SECONDARY.")
        if claim_diagnoses["icd10_code"].isna().any() or (claim_diagnoses["icd10_code"].astype(str).str.len() == 0).any():
            raise ValueError("ICD-10 code must be non-null.")
        if claim_diagnoses[self.CLAIM_DIAGNOSIS_COLUMNS].isna().any().any():
            raise ValueError("claim_diagnoses contains null values.")

        sex_context = claim_diagnoses.merge(
            updated_claims[["claim_id", "episode_id", "patient_sex", "patient_age_at_claim"]],
            on="claim_id",
            how="left",
        )
        male_incompatible = sex_context[
            (sex_context["patient_sex"].astype(str) == "M")
            & (
                sex_context["icd10_code"].map(lambda c: self._starts_with_any(c, self.config.female_only_icd_prefixes))
                | sex_context["diagnosis_name_ja"].map(lambda n: self._contains_any_token(n, self.config.female_only_disease_name_tokens))
            )
        ]
        if not male_incompatible.empty:
            raise ValueError("Male patients received female-only diagnoses.")
        female_incompatible = sex_context[
            (sex_context["patient_sex"].astype(str) == "F")
            & (
                sex_context["icd10_code"].map(lambda c: self._starts_with_any(c, self.config.male_only_icd_prefixes))
                | sex_context["diagnosis_name_ja"].map(lambda n: self._contains_any_token(n, self.config.male_only_disease_name_tokens))
            )
        ]
        if not female_incompatible.empty:
            raise ValueError("Female patients received male-only diagnoses.")

        diagnosis_age = pd.to_numeric(sex_context["patient_age_at_claim"], errors="coerce")
        if diagnosis_age.isna().any() or (diagnosis_age < 0).any():
            raise ValueError("Diagnosis validation requires a non-negative numeric patient age.")
        age_incompatible = np.zeros(len(sex_context), dtype=bool)
        normalized_codes = sex_context["icd10_code"].map(self._normalize_icd10)
        for rule in self._age_constraint_rules:
            prefixes = tuple(
                self._normalize_icd10(prefix)
                for prefix in rule.get("icd10_prefixes", []) or []
            )
            if not prefixes:
                continue
            matched = normalized_codes.str.startswith(prefixes)
            if "max_age_years" in rule:
                age_incompatible |= matched & (
                    diagnosis_age > float(rule["max_age_years"])
                )
            if "min_age_years" in rule:
                age_incompatible |= matched & (
                    diagnosis_age < float(rule["min_age_years"])
                )
        if age_incompatible.any():
            raise ValueError(
                "One or more diagnoses violate canonical ICD age constraints."
            )

        primary_episode_counts = sex_context[sex_context["diagnosis_role"] == "PRIMARY"].groupby("episode_id")["diagnosis_code"].nunique()
        if (primary_episode_counts > 1).any():
            raise ValueError("Every episode must keep a coherent PRIMARY diagnosis across its claims.")

    @staticmethod
    def _normalize_icd10(code: object) -> str:
        return str(code).strip().upper().replace(".", "")

    @classmethod
    def _resolve_icd10_code(cls, code: object, valid_codes: set[str]) -> Optional[str]:
        normalized = cls._normalize_icd10(code)
        if normalized in valid_codes:
            return normalized
        # Japanese receipt disease masters can carry site/extension characters
        # beyond the ICD-10 reference. Keep the disease code but anchor output to
        # the longest valid ICD-10 parent.
        for length in range(len(normalized) - 1, 2, -1):
            candidate = normalized[:length]
            if candidate in valid_codes:
                return candidate
        return None

    @classmethod
    def _starts_with_any(cls, code: object, prefixes: Iterable[str]) -> bool:
        normalized = cls._normalize_icd10(code)
        normalized_prefixes = cls._normalized_prefixes(tuple(str(prefix) for prefix in prefixes))
        return normalized.startswith(normalized_prefixes)

    @staticmethod
    @lru_cache(maxsize=256)
    def _normalized_prefixes(prefixes: tuple[str, ...]) -> tuple[str, ...]:
        """Normalize repeated clinical prefix sets once, preserving semantics."""

        return tuple(str(prefix).strip().upper().replace(".", "") for prefix in prefixes)

    def _is_dpc_mapped_code(self, code: object) -> bool:
        normalized = self._normalize_icd10(code)
        return normalized in self.dpc_icd_codes or normalized.startswith(self.dpc_icd_prefixes)

    def _code_has_age_constraint(self, code: object) -> bool:
        normalized = self._normalize_icd10(code)
        return any(
            normalized.startswith(
                tuple(
                    self._normalize_icd10(prefix)
                    for prefix in rule.get("icd10_prefixes", []) or []
                )
            )
            for rule in self._age_constraint_rules
        )

    def _age_compatible_mask(
        self,
        indices: np.ndarray,
        age: float,
    ) -> np.ndarray:
        compatible = np.ones(len(indices), dtype=bool)
        codes = self.icd10_code[indices]
        for rule in self._age_constraint_rules:
            prefixes = tuple(
                self._normalize_icd10(prefix)
                for prefix in rule.get("icd10_prefixes", []) or []
            )
            if not prefixes:
                continue
            matched = np.fromiter(
                (str(code).startswith(prefixes) for code in codes),
                dtype=bool,
                count=len(codes),
            )
            if "max_age_years" in rule and age > float(rule["max_age_years"]):
                compatible &= ~matched
            if "min_age_years" in rule and age < float(rule["min_age_years"]):
                compatible &= ~matched
        return compatible

    @staticmethod
    def _contains_any_token(text: object, tokens: Iterable[str]) -> bool:
        value = str(text)
        return any(token in value for token in tokens)

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    DPC_DIR = DATA_DIR / "dpc_sheets"

    generator = DiagnosisAssignmentGenerator(
        claims_csv=SYNTHETIC_DIR / "claims.csv",
        patients_csv=SYNTHETIC_DIR / "patients.csv",
        episodes_csv=SYNTHETIC_DIR / "episodes.csv",
        disease_name_master_csv=DATA_DIR / "disease_name_master.csv",
        icd10_master_csv=DATA_DIR / "icd10_2019_master_bilingual_complete.csv",
        dpc_icd_mapping_csv=DPC_DIR / "04_icd_mapping.csv",
        config=DiagnosisAssignmentConfig(random_seed=42),
    )
    updated_claims, claim_diagnoses = generator.generate_to_csv(
        updated_claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_diagnoses_csv=SYNTHETIC_DIR / "claim_diagnoses.csv",
    )
    print(updated_claims.head())
    print(claim_diagnoses.head())
    print(f"Updated claims: {len(updated_claims):,}")
    print(f"Generated diagnoses: {len(claim_diagnoses):,}")
