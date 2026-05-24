"""
EpisodeGenerator
================

Creates episodes.csv for a synthetic Japanese healthcare anti-fraud claims dataset.

Purpose
-------
An episode is the clinical-temporal bridge between patients/providers and claims:
patient + provider + care setting + specialty + date range + expected claim count.

Design principles
-----------------
1. Do not generate claims randomly from patients/providers directly.
2. Respect provider capability constraints.
3. Use provider_specialties.csv for specialty compatibility instead of one forced provider specialty.
4. Use NDB monthly procedure-count files to produce realistic seasonality.
5. Keep episode_risk_band as structural/utilization risk, not fraud.

Expected output columns
-----------------------
episode_id
patient_id
provider_id
episode_start_date
episode_end_date
episode_type
care_setting
selected_specialty
prefecture
city
patient_age_at_episode
patient_sex
expected_claim_count
episode_risk_band
episode_group
duration_distribution
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
import calendar
import re

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EpisodeGeneratorConfig:
    """Configuration for EpisodeGenerator."""

    random_seed: int = 42
    episode_id_prefix: str = "E"
    episode_year: int = 2024
    start_date: str = "2024-04-01"
    end_date: str = "2025-03-31"

    # NDB monthly tables are usually fiscal-year ordered: Apr ... Mar.
    # If True, 1月,2月,3月 are assigned to episode_year + 1.
    use_japanese_fiscal_year: bool = True

    # Patient utilization weighting.
    # These parameters control how often a patient is selected for episodes.
    # They model utilization intensity, not fraud.
    patient_chronic_episode_lift: float = 1.5
    patient_elderly_age_threshold: int = 65
    patient_elderly_episode_lift: float = 0.8
    patient_high_risk_episode_lift: float = 1.0
    patient_medium_risk_episode_lift: float = 0.35
    patient_comorbidity_episode_lift: float = 0.25
    patient_max_episode_weight: float = 8.0

    # Geography behavior.
    outpatient_same_prefecture_probability: float = 0.86
    inpatient_same_prefecture_probability: float = 0.68

    # Base care-setting probability before patient-risk adjustment.
    base_inpatient_probability: float = 0.055
    chronic_inpatient_lift: float = 0.025
    elderly_inpatient_lift: float = 0.035
    high_risk_patient_inpatient_lift: float = 0.035
    max_inpatient_probability: float = 0.22

    # Episode type probabilities.
    chronic_followup_probability_if_chronic: float = 0.58
    chronic_followup_probability_if_non_chronic_elderly: float = 0.20
    emergency_outpatient_probability: float = 0.045
    outpatient_diagnostic_probability: float = 0.18
    inpatient_dpc_probability_when_available: float = 0.82

    # Expected claim count ranges.
    chronic_followup_claim_min: int = 2
    chronic_followup_claim_max: int = 4
    outpatient_diagnostic_claim_min: int = 1
    outpatient_diagnostic_claim_max: int = 2
    inpatient_non_dpc_claim_min: int = 1
    inpatient_non_dpc_claim_max: int = 3

    # Structural episode risk thresholds.
    episode_risk_low_threshold: float = 0.40
    episode_risk_high_threshold: float = 0.72

    # Small random noise to avoid deterministic ties while preserving reproducibility.
    episode_risk_noise_std: float = 0.025

    # Specialty groups used when patient profile gives no stronger signal.
    default_specialty_weights: dict[str, float] = field(
        default_factory=lambda: {
            "internal_medicine": 22.0,
            "general_medicine": 10.0,
            "orthopedics": 8.0,
            "gastroenterology": 7.0,
            "cardiology": 7.0,
            "dermatology": 5.0,
            "ophthalmology": 5.0,
            "otolaryngology": 4.0,
            "pediatrics": 4.0,
            "psychiatry": 4.0,
            "urology": 3.0,
            "neurology": 3.0,
            "rehabilitation": 3.0,
            "general_surgery": 3.0,
            "respiratory_medicine": 3.0,
            "radiology": 2.0,
            "obstetrics_gynecology": 2.0,
            "emergency_medicine": 1.0,
        }
    )

    chronic_specialty_lifts: dict[str, float] = field(
        default_factory=lambda: {
            "internal_medicine": 8.0,
            "cardiology": 7.0,
            "gastroenterology": 4.0,
            "urology": 3.0,
            "neurology": 3.0,
            "respiratory_medicine": 3.0,
            "ophthalmology": 2.0,
            "rehabilitation": 2.0,
            "dialysis": 2.0,
        }
    )

    elderly_specialty_lifts: dict[str, float] = field(
        default_factory=lambda: {
            "orthopedics": 5.0,
            "cardiology": 5.0,
            "ophthalmology": 4.0,
            "urology": 3.0,
            "neurology": 3.0,
            "rehabilitation": 4.0,
            "internal_medicine": 4.0,
        }
    )

    pediatric_specialty_lifts: dict[str, float] = field(
        default_factory=lambda: {
            "pediatrics": 12.0,
            "otolaryngology": 4.0,
            "dermatology": 3.0,
            "internal_medicine": -6.0,
            "cardiology": -3.0,
            "urology": -2.0,
        }
    )

    female_adult_specialty_lifts: dict[str, float] = field(
        default_factory=lambda: {
            "obstetrics_gynecology": 4.0,
        }
    )

    male_excluded_specialties: tuple[str, ...] = ("obstetrics_gynecology",)

    inpatient_specialty_lifts: dict[str, float] = field(
        default_factory=lambda: {
            "general_surgery": 7.0,
            "orthopedics": 7.0,
            "cardiology": 5.0,
            "gastroenterology": 4.0,
            "neurosurgery": 4.0,
            "urology": 3.0,
            "respiratory_medicine": 3.0,
            "emergency_medicine": 3.0,
            "rehabilitation": 2.0,
            "dermatology": -3.0,
            "pediatrics": -2.0,
        }
    )

    disease_group_month_lifts: dict[str, dict[int, float]] = field(
        default_factory=lambda: {
            "respiratory": {1: 1.8, 2: 1.5, 12: 1.4},
            "gastroenterology": {7: 1.2, 8: 1.25},
            "orthopedics": {1: 1.15, 8: 1.10, 12: 1.10},
            "cardiology": {1: 1.2, 2: 1.1, 12: 1.15},
            "emergency_medicine": {1: 1.25, 8: 1.20, 12: 1.25},
        }
    )


class EpisodeGenerator:
    """Generate episodes.csv from patient, provider, provider-specialty, and NDB monthly files."""

    REQUIRED_PATIENT_COLUMNS = {
        "patient_id",
        "sex",
        "birth_year",
        "age",
        "age_group",
        "prefecture",
        "city",
        "chronic_condition_flag",
        "comorbidity_count",
        "patient_risk_band",
        "created_year",
    }

    REQUIRED_PROVIDER_COLUMNS = {
        "provider_id",
        "provider_name",
        "provider_type",
        "prefecture",
        "city",
        "bed_count",
        "bed_count_band",
        "dpc_capable_flag",
        "outpatient_capable_flag",
        "inpatient_capable_flag",
        "provider_volume_band",
        "provider_risk_score",
        "provider_risk_band",
    }

    REQUIRED_PROVIDER_SPECIALTY_COLUMNS = {"provider_id", "specialty", "specialty_rank"}

    OUTPUT_COLUMNS = [
        "episode_id",
        "patient_id",
        "provider_id",
        "episode_start_date",
        "episode_end_date",
        "episode_type",
        "care_setting",
        "selected_specialty",
        "prefecture",
        "city",
        "patient_age_at_episode",
        "patient_sex",
        "expected_claim_count",
        "episode_risk_band",
        "episode_group",
        "duration_distribution",
    ]

    MONTH_PATTERN = re.compile(r"^(\d{1,2})月$")

    def __init__(
            self,
            patients_csv: str | Path,
            providers_csv: str | Path,
            provider_specialties_csv: str | Path,
            ndb_monthly_procedure_csvs: Optional[Iterable[str | Path]] = None,
            provider_patient_edges_csv: Optional[str | Path] = None,
            config: Optional[EpisodeGeneratorConfig] = None,
    ) -> None:
        self.patients_csv = Path(patients_csv)
        self.providers_csv = Path(providers_csv)
        self.provider_specialties_csv = Path(provider_specialties_csv)
        self.provider_patient_edges_csv = Path(provider_patient_edges_csv) if provider_patient_edges_csv else None
        self.ndb_monthly_procedure_csvs = [Path(p) for p in (ndb_monthly_procedure_csvs or [])]
        self.config = config or EpisodeGeneratorConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

        self._assert_files_exist([self.patients_csv, self.providers_csv, self.provider_specialties_csv])
        self._assert_files_exist(self.ndb_monthly_procedure_csvs)

        self.patients = self._load_patients()
        self.providers = self._load_providers()
        self.provider_specialties = self._load_provider_specialties()
        self.provider_patient_edges = self._load_candidate_edges()
        self.monthly_weights = self._load_monthly_weights()
        self.patient_episode_probabilities = self._build_patient_episode_probabilities()

        self._provider_specialty = self._build_provider_specialty_table()
        self._provider_sampling = self._build_provider_sampling_indexes()
        self._pool_cache = self._build_sampling_cache()
        self._edge_provider_pool, self._edge_pool_by_patient = self._build_edge_pool_by_patient()
        self._available_specialties = sorted(self._provider_specialty["specialty"].unique().tolist())

    def generate(self, n_episodes: int) -> pd.DataFrame:
        """Generate an episode table."""
        if n_episodes <= 0:
            raise ValueError("n_episodes must be positive.")

        patient_indices = self.rng.choice(
            np.arange(len(self.patients), dtype=int),
            size=n_episodes,
            replace=True,
            p=self.patient_episode_probabilities,
        )
        records: list[dict[str, object]] = []

        for i, patient_idx in enumerate(patient_indices, start=1):
            patient = self.patients.iloc[int(patient_idx)]
            care_setting = self._sample_care_setting(patient)
            specialty = self._sample_specialty(patient, care_setting)
            episode_type = self._sample_episode_type(patient, care_setting, specialty)

            provider = self._sample_provider(
                patient_id=str(patient["patient_id"]),
                patient_prefecture=str(patient["prefecture"]),
                care_setting=care_setting,
                episode_type=episode_type,
                specialty=specialty,
            )

            # If sampled specialty has no provider in the constrained pool, _sample_provider may return
            # a provider with a fallback specialty. Keep output specialty provider-compatible.
            specialty = str(provider["selected_specialty"])
            provider_row = provider["provider"]

            if care_setting == "inpatient" and episode_type == "DPC_inpatient":
                # Hard publication-quality rule.
                if int(provider_row["inpatient_capable_flag"]) != 1 or int(provider_row["dpc_capable_flag"]) != 1:
                    provider = self._sample_provider(
                        patient_id=str(patient["patient_id"]),
                        patient_prefecture=str(patient["prefecture"]),
                        care_setting="inpatient",
                        episode_type="DPC_inpatient",
                        specialty=specialty,
                    )
                    specialty = str(provider["selected_specialty"])
                    provider_row = provider["provider"]

            start_date, end_date, duration_distribution = self._sample_episode_dates(care_setting, episode_type, specialty)
            patient_age_at_episode = self._age_at_episode(patient, start_date)
            expected_claim_count = self._expected_claim_count(episode_type)
            episode_risk_band = self._episode_risk_band(patient, provider_row, episode_type, expected_claim_count)

            records.append(
                {
                    "episode_id": f"{self.config.episode_id_prefix}{i:08d}",
                    "patient_id": str(patient["patient_id"]),
                    "provider_id": str(provider_row["provider_id"]),
                    "episode_start_date": start_date.date().isoformat(),
                    "episode_end_date": end_date.date().isoformat(),
                    "episode_type": episode_type,
                    "care_setting": care_setting,
                    "selected_specialty": specialty,
                    "prefecture": str(provider_row["prefecture"]),
                    "city": str(provider_row["city"]),
                    "patient_age_at_episode": int(patient_age_at_episode),
                    "patient_sex": str(patient["sex"]),
                    "expected_claim_count": int(expected_claim_count),
                    "episode_risk_band": episode_risk_band,
                    "episode_group": episode_type,
                    "duration_distribution": duration_distribution,
                }
            )

        out = pd.DataFrame.from_records(records, columns=self.OUTPUT_COLUMNS)
        self._validate_output(out)
        return out

    def generate_to_csv(self, n_episodes: int, output_csv: str | Path) -> pd.DataFrame:
        """Generate episodes and save to CSV."""
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df = self.generate(n_episodes=n_episodes)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        return df

    def _load_candidate_edges(self) -> pd.DataFrame:
        if self.provider_patient_edges_csv is None or not self.provider_patient_edges_csv.exists():
            return pd.DataFrame()
        df = pd.read_csv(self.provider_patient_edges_csv, dtype={"patient_id": "string", "provider_id": "string"})
        required = {"patient_id", "provider_id"}
        if not required.issubset(df.columns):
            return pd.DataFrame()
        return df.drop_duplicates(["patient_id", "provider_id"]).reset_index(drop=True)

    def _load_patients(self) -> pd.DataFrame:
        df = pd.read_csv(self.patients_csv, dtype={"patient_id": "string"})
        missing = self.REQUIRED_PATIENT_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"patients.csv is missing required column(s): {sorted(missing)}")
        df = df.dropna(subset=["patient_id", "sex", "birth_year", "prefecture", "city"])
        df["patient_id"] = df["patient_id"].astype(str).str.strip()
        if df["patient_id"].duplicated().any():
            raise ValueError("patients.csv contains duplicated patient_id values.")
        df["chronic_condition_flag"] = pd.to_numeric(df["chronic_condition_flag"], errors="coerce").fillna(0).astype(int).clip(0, 1)
        df["comorbidity_count"] = pd.to_numeric(df["comorbidity_count"], errors="coerce").fillna(0).astype(int).clip(lower=0)
        df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0).astype(int).clip(0, 120)
        df["birth_year"] = pd.to_numeric(df["birth_year"], errors="coerce").fillna(self.config.episode_year).astype(int)
        return df.reset_index(drop=True)


    def _patient_episode_weight(self, patient: pd.Series) -> float:
        """Return the relative expected episode-utilization weight for a patient.

        This makes episode frequency clinically plausible: chronic, elderly,
        comorbid, and high-risk patients naturally appear in more episodes.
        It is a utilization-intensity weight, not a fraud indicator.
        """
        weight = 1.0
        age = self._safe_int(patient.get("age", 0))
        chronic = self._safe_int(patient.get("chronic_condition_flag", 0)) == 1
        comorbidity_count = max(self._safe_int(patient.get("comorbidity_count", 0)), 0)
        patient_risk_band = str(patient.get("patient_risk_band", "LOW")).upper().strip()

        if chronic:
            weight += self.config.patient_chronic_episode_lift
        if age >= self.config.patient_elderly_age_threshold:
            weight += self.config.patient_elderly_episode_lift
        if patient_risk_band == "HIGH":
            weight += self.config.patient_high_risk_episode_lift
        elif patient_risk_band == "MEDIUM":
            weight += self.config.patient_medium_risk_episode_lift
        weight += self.config.patient_comorbidity_episode_lift * comorbidity_count

        return float(np.clip(weight, 0.001, self.config.patient_max_episode_weight))

    def _build_patient_episode_probabilities(self) -> np.ndarray:
        """Precompute weighted patient sampling probabilities."""
        weights = self.patients.apply(self._patient_episode_weight, axis=1).to_numpy(dtype=float)
        if len(weights) == 0 or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("Patient episode weights are invalid or empty.")
        return weights / weights.sum()

    def _load_providers(self) -> pd.DataFrame:
        df = pd.read_csv(self.providers_csv, dtype={"provider_id": "string"})
        # Accept fixed generator file name providers_fixed.csv as long as schema is fixed.
        missing = self.REQUIRED_PROVIDER_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"providers.csv is missing required column(s): {sorted(missing)}")
        df = df.dropna(subset=["provider_id", "prefecture", "city"])
        df["provider_id"] = df["provider_id"].astype(str).str.strip()
        if df["provider_id"].duplicated().any():
            raise ValueError("providers.csv contains duplicated provider_id values.")
        for flag in ["dpc_capable_flag", "outpatient_capable_flag", "inpatient_capable_flag"]:
            df[flag] = pd.to_numeric(df[flag], errors="coerce").fillna(0).astype(int).clip(0, 1)
        df["provider_risk_score"] = pd.to_numeric(df["provider_risk_score"], errors="coerce").fillna(0.0).clip(0, 1)
        df["bed_count"] = pd.to_numeric(df["bed_count"], errors="coerce").fillna(0).astype(int).clip(lower=0)
        return df.reset_index(drop=True)

    def _load_provider_specialties(self) -> pd.DataFrame:
        df = pd.read_csv(self.provider_specialties_csv, dtype={"provider_id": "string"})
        missing = self.REQUIRED_PROVIDER_SPECIALTY_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"provider_specialties.csv is missing required column(s): {sorted(missing)}")
        df = df.dropna(subset=["provider_id", "specialty"])
        df["provider_id"] = df["provider_id"].astype(str).str.strip()
        df["specialty"] = df["specialty"].astype(str).str.strip()
        df["specialty_rank"] = pd.to_numeric(df["specialty_rank"], errors="coerce").fillna(999).astype(int)
        df = df.drop_duplicates(subset=["provider_id", "specialty"], keep="first")
        provider_ids = set(self.providers["provider_id"])
        df = df[df["provider_id"].isin(provider_ids)].reset_index(drop=True)
        if df.empty:
            raise ValueError("provider_specialties.csv has no provider IDs matching providers.csv.")
        return df

    def _load_monthly_weights(self) -> dict[str, pd.Series]:
        """Load monthly weights by care setting from NDB monthly procedure files.

        Returns a dict with keys outpatient/inpatient and index values 1..12.
        If no valid monthly file is supplied for a setting, uniform weights are used.
        """
        totals = {
            "outpatient": pd.Series(0.0, index=range(1, 13)),
            "inpatient": pd.Series(0.0, index=range(1, 13)),
        }
        for path in self.ndb_monthly_procedure_csvs:
            setting = self._care_setting_from_filename(path.name)
            if setting is None:
                continue
            df = pd.read_csv(path)
            month_cols = [c for c in df.columns if self.MONTH_PATTERN.match(str(c).strip())]
            if not month_cols:
                continue
            for col in month_cols:
                month = int(self.MONTH_PATTERN.match(str(col).strip()).group(1))
                totals[setting].loc[month] += pd.to_numeric(df[col], errors="coerce").fillna(0).sum()

        out: dict[str, pd.Series] = {}
        for setting, series in totals.items():
            if series.sum() <= 0:
                out[setting] = pd.Series(1 / 12, index=range(1, 13), dtype=float)
            else:
                out[setting] = series / series.sum()
        return out

    @staticmethod
    def _care_setting_from_filename(filename: str) -> Optional[str]:
        if "外来" in filename:
            return "outpatient"
        if "入院" in filename:
            return "inpatient"
        return None

    def _build_provider_specialty_table(self) -> pd.DataFrame:
        table = self.provider_specialties.merge(self.providers, on="provider_id", how="inner")
        table["sampling_weight"] = table.apply(self._provider_sampling_weight, axis=1)
        return table.reset_index(drop=True)

    def _provider_sampling_weight(self, row: pd.Series) -> float:
        volume = str(row.get("provider_volume_band", "MEDIUM"))
        volume_weight = {"LOW": 0.45, "MEDIUM": 1.0, "HIGH": 1.8, "VERY_HIGH": 2.8}.get(volume, 1.0)
        bed_weight = 1.0 + min(float(row.get("bed_count", 0)) / 600.0, 1.2)
        rank = max(int(row.get("specialty_rank", 1)), 1)
        rank_weight = 1.0 / (rank ** 0.35)
        return float(max(volume_weight * bed_weight * rank_weight, 0.001))

    def _build_provider_sampling_indexes(self) -> dict[str, pd.DataFrame]:
        table = self._provider_specialty
        return {
            "all": table,
            "outpatient": table[table["outpatient_capable_flag"] == 1],
            "inpatient": table[table["inpatient_capable_flag"] == 1],
            "inpatient_dpc": table[(table["inpatient_capable_flag"] == 1) & (table["dpc_capable_flag"] == 1)],
        }

    def _sample_care_setting(self, patient: pd.Series) -> str:
        age = int(patient["age"])
        chronic = int(patient["chronic_condition_flag"]) == 1
        risk = str(patient["patient_risk_band"])
        p = self.config.base_inpatient_probability
        if chronic:
            p += self.config.chronic_inpatient_lift
        if age >= 70:
            p += self.config.elderly_inpatient_lift
        if risk == "HIGH":
            p += self.config.high_risk_patient_inpatient_lift
        p = min(max(p, 0.0), self.config.max_inpatient_probability)
        return "inpatient" if self.rng.random() < p else "outpatient"

    def _sample_episode_type(self, patient: pd.Series, care_setting: str, specialty: str = "") -> str:
        age = int(patient["age"])
        chronic = int(patient["chronic_condition_flag"]) == 1
        if care_setting == "inpatient":
            # Final DPC/non-DPC validity is enforced after provider selection.
            if self.rng.random() < self.config.inpatient_dpc_probability_when_available:
                return "DPC_inpatient"
            return "surgical" if specialty in {"general_surgery", "orthopedics", "neurosurgery", "urology"} and self.rng.random() < 0.55 else "inpatient"

        if self.rng.random() < self.config.emergency_outpatient_probability:
            return "emergency"
        if chronic and self.rng.random() < self.config.chronic_followup_probability_if_chronic:
            return "chronic"
        if (not chronic) and age >= 65 and self.rng.random() < self.config.chronic_followup_probability_if_non_chronic_elderly:
            return "outpatient_followup"
        if self.rng.random() < self.config.outpatient_diagnostic_probability:
            return "acute"
        return "outpatient_followup"

    def _sample_specialty(self, patient: pd.Series, care_setting: str) -> str:
        weights = dict(self.config.default_specialty_weights)
        age = int(patient["age"])
        sex = str(patient["sex"])
        chronic = int(patient["chronic_condition_flag"]) == 1

        if chronic:
            self._apply_weight_lifts(weights, self.config.chronic_specialty_lifts)
        if age >= 65:
            self._apply_weight_lifts(weights, self.config.elderly_specialty_lifts)
        if age <= 14:
            self._apply_weight_lifts(weights, self.config.pediatric_specialty_lifts)
        if sex == "F" and 15 <= age <= 55:
            self._apply_weight_lifts(weights, self.config.female_adult_specialty_lifts)
        if care_setting == "inpatient":
            self._apply_weight_lifts(weights, self.config.inpatient_specialty_lifts)

        excluded = set(self.config.male_excluded_specialties) if sex == "M" else set()
        filtered = {
            s: max(w, 0.05)
            for s, w in weights.items()
            if s in self._available_specialties and s not in excluded and w > 0
        }
        if not filtered:
            specialty_counts = self._provider_specialty[
                ~self._provider_specialty["specialty"].isin(excluded)
            ]["specialty"].value_counts()
            filtered = specialty_counts.to_dict()
        if not filtered:
            specialty_counts = self._provider_specialty["specialty"].value_counts()
            filtered = specialty_counts.to_dict()
        labels = np.array(list(filtered.keys()), dtype=object)
        probs = np.array(list(filtered.values()), dtype=float)
        probs = probs / probs.sum()
        return str(self.rng.choice(labels, p=probs))

    @staticmethod
    def _apply_weight_lifts(weights: dict[str, float], lifts: dict[str, float]) -> None:
        for specialty, lift in lifts.items():
            weights[specialty] = weights.get(specialty, 0.0) + lift

    def _build_sampling_cache(self) -> dict[str, dict[object, tuple[np.ndarray, np.ndarray]]]:
        """Precompute provider-specialty pools for fast repeated sampling."""
        cache: dict[str, dict[object, tuple[np.ndarray, np.ndarray]]] = {}

        def pack(subset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            return self._pack_sampling_positions(subset, "sampling_weight")

        for key, pool in self._provider_sampling.items():
            pool = pool.copy()
            cache[f"{key}:all"] = {None: pack(pool)} if not pool.empty else {}
            by_specialty: dict[object, tuple[np.ndarray, np.ndarray]] = {}
            by_prefecture: dict[object, tuple[np.ndarray, np.ndarray]] = {}
            by_specialty_prefecture: dict[object, tuple[np.ndarray, np.ndarray]] = {}

            for specialty, subset in pool.groupby("specialty", sort=False):
                by_specialty[specialty] = pack(subset)
            for prefecture, subset in pool.groupby("prefecture", sort=False):
                by_prefecture[prefecture] = pack(subset)
            for (specialty, prefecture), subset in pool.groupby(["specialty", "prefecture"], sort=False):
                by_specialty_prefecture[(specialty, prefecture)] = pack(subset)

            cache[f"{key}:specialty"] = by_specialty
            cache[f"{key}:prefecture"] = by_prefecture
            cache[f"{key}:specialty_prefecture"] = by_specialty_prefecture

        return cache

    def _build_edge_pool_by_patient(self) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
        if self.provider_patient_edges.empty:
            return pd.DataFrame(), {}
        pool = self.provider_patient_edges.merge(self._provider_specialty, on="provider_id", how="inner")
        if pool.empty or "patient_id" not in pool.columns:
            return pd.DataFrame(), {}
        pool = pool.reset_index(drop=True)
        by_patient: dict[str, dict[str, np.ndarray]] = {}
        weight_col = "edge_weight" if "edge_weight" in pool.columns else "sampling_weight"
        weights = pd.to_numeric(pool[weight_col], errors="coerce").fillna(1.0).clip(lower=0.001)
        pool["_edge_weight_numeric"] = weights
        grouped = pool.groupby(pool["patient_id"].astype(str), sort=False)
        for patient_id, group in grouped:
            by_patient[str(patient_id)] = {
                "positions": group.index.to_numpy(dtype=int),
                "specialty": group["specialty"].astype(str).to_numpy(dtype=object),
                "outpatient": (pd.to_numeric(group["outpatient_capable_flag"], errors="coerce").fillna(0).astype(int).to_numpy() == 1),
                "inpatient": (pd.to_numeric(group["inpatient_capable_flag"], errors="coerce").fillna(0).astype(int).to_numpy() == 1),
                "dpc": (pd.to_numeric(group["dpc_capable_flag"], errors="coerce").fillna(0).astype(int).to_numpy() == 1),
                "weights": group["_edge_weight_numeric"].to_numpy(dtype=float),
            }
        return pool, by_patient

    @staticmethod
    def _pack_sampling_positions(subset: pd.DataFrame, weight_col: str) -> tuple[np.ndarray, np.ndarray]:
        positions = subset.index.to_numpy(dtype=int)
        if weight_col in subset.columns:
            raw_weights = subset[weight_col]
        else:
            raw_weights = pd.Series(1.0, index=subset.index)
        weights = pd.to_numeric(raw_weights, errors="coerce").fillna(0).clip(lower=0).to_numpy(dtype=float)
        total = weights.sum()
        if total > 0:
            cumulative = np.cumsum(weights / total)
            cumulative[-1] = 1.0
        else:
            cumulative = np.linspace(1.0 / len(positions), 1.0, len(positions)) if len(positions) else np.array([])
        return positions, cumulative

    def _sample_provider(
            self,
            patient_id: str,
            patient_prefecture: str,
            care_setting: str,
            episode_type: str,
            specialty: str,
    ) -> dict[str, object]:
        edge_provider = self._sample_graph_provider(patient_id, care_setting, episode_type, specialty)
        if edge_provider is not None:
            return edge_provider

        key = "inpatient_dpc" if episode_type == "DPC_inpatient" else care_setting
        if not self._provider_sampling.get(key, pd.DataFrame()).empty:
            pool_key = key
        elif key == "inpatient_dpc" and not self._provider_sampling.get("inpatient", pd.DataFrame()).empty:
            pool_key = "inpatient"
        else:
            pool_key = "all"

        same_pref_prob = (
            self.config.inpatient_same_prefecture_probability
            if care_setting == "inpatient"
            else self.config.outpatient_same_prefecture_probability
        )
        use_local = self.rng.random() < same_pref_prob

        packed: Optional[tuple[np.ndarray, np.ndarray]] = None
        if use_local:
            packed = self._pool_cache.get(f"{pool_key}:specialty_prefecture", {}).get((specialty, patient_prefecture))
        if packed is None:
            packed = self._pool_cache.get(f"{pool_key}:specialty", {}).get(specialty)
        if packed is None and use_local:
            packed = self._pool_cache.get(f"{pool_key}:prefecture", {}).get(patient_prefecture)
        if packed is None:
            packed = self._pool_cache.get(f"{pool_key}:all", {}).get(None)
        if packed is None or len(packed[0]) == 0:
            packed = self._pool_cache.get("all:all", {}).get(None)
        if packed is None or len(packed[0]) == 0:
            raise ValueError("No providers are available for episode sampling.")

        positions, cumulative = packed
        selected_position = self._sample_packed_position(positions, cumulative)
        selected = self._provider_specialty.iloc[selected_position]
        return {"provider": selected, "selected_specialty": selected["specialty"]}

    def _sample_packed_position(self, positions: np.ndarray, cumulative: np.ndarray) -> int:
        draw = float(self.rng.random())
        index = int(np.searchsorted(cumulative, draw, side="right"))
        index = min(index, len(positions) - 1)
        return int(positions[index])

    def _sample_graph_provider(self, patient_id: str, care_setting: str, episode_type: str, specialty: str) -> dict[str, object] | None:
        entry = self._edge_pool_by_patient.get(str(patient_id))
        if entry is None:
            return None
        mask = entry["specialty"] == str(specialty)
        if care_setting == "inpatient":
            mask = mask & entry["inpatient"]
        else:
            mask = mask & entry["outpatient"]
        if episode_type == "DPC_inpatient":
            mask = mask & entry["dpc"]
        if not mask.any():
            return None
        positions = entry["positions"][mask]
        weights = entry["weights"][mask]
        cumulative = np.cumsum(weights / weights.sum())
        cumulative[-1] = 1.0
        selected_position = self._sample_packed_position(positions, cumulative)
        selected = self._edge_provider_pool.iloc[selected_position]
        return {"provider": selected, "selected_specialty": selected["specialty"]}

    def _sample_episode_dates(self, care_setting: str, episode_type: str, specialty: str = "") -> tuple[pd.Timestamp, pd.Timestamp, str]:
        min_date = pd.Timestamp(self.config.start_date)
        max_date = pd.Timestamp(self.config.end_date)
        if min_date > max_date:
            raise ValueError("EpisodeGeneratorConfig.start_date must be on or before end_date.")
        month_probs = self.monthly_weights.get(care_setting)
        candidates = []
        cursor = pd.Timestamp(year=min_date.year, month=min_date.month, day=1)
        final_month = pd.Timestamp(year=max_date.year, month=max_date.month, day=1)
        while cursor <= final_month:
            disease_lift = self.config.disease_group_month_lifts.get(str(specialty), {}).get(cursor.month, 1.0)
            weight = float(month_probs.get(cursor.month, 1.0)) * float(disease_lift)
            candidates.append((cursor.year, cursor.month, max(weight, 0.001)))
            cursor = cursor + pd.offsets.MonthBegin(1)
        probabilities = np.array([row[2] for row in candidates], dtype=float)
        year, month, _ = candidates[int(self.rng.choice(np.arange(len(candidates)), p=probabilities / probabilities.sum()))]
        month_start = max(pd.Timestamp(year=year, month=month, day=1), min_date)
        month_end = min(pd.Timestamp(year=year, month=month, day=calendar.monthrange(year, month)[1]), max_date)
        days_available = max(int((month_end - month_start).days), 0)
        start = month_start + pd.Timedelta(days=int(self.rng.integers(0, days_available + 1)))

        if episode_type == "acute":
            duration_days = int(self.rng.poisson(2))
            distribution = "poisson"
        elif episode_type == "emergency":
            duration_days = int(self.rng.negative_binomial(2, 0.70))
            distribution = "negative_binomial"
        elif episode_type in {"chronic", "outpatient_followup"}:
            duration_days = int(min(max(self.rng.lognormal(mean=3.0, sigma=0.45), 7), 90))
            distribution = "lognormal"
        elif episode_type == "DPC_inpatient":
            duration_days = int(min(max(self.rng.weibull(1.7) * 12, 3), 45))
            distribution = "weibull"
        elif episode_type == "surgical":
            duration_days = int(min(max(self.rng.weibull(1.4) * 10, 2), 30))
            distribution = "weibull"
        else:
            duration_days = int(self.rng.negative_binomial(4, 0.45) + 2)
            distribution = "negative_binomial"
        end = min(start + pd.Timedelta(days=duration_days), max_date)
        return start, end, distribution

    @staticmethod
    def _age_at_episode(patient: pd.Series, start_date: pd.Timestamp) -> int:
        birth_year = int(patient.get("birth_year", start_date.year - int(patient.get("age", 0))))
        return max(0, min(120, int(start_date.year - birth_year)))

    def _expected_claim_count(self, episode_type: str) -> int:
        if episode_type in {"outpatient_consultation", "outpatient_followup"}:
            return 1
        if episode_type in {"emergency_outpatient", "emergency"}:
            return int(self.rng.choice([1, 1, 2]))
        if episode_type in {"outpatient_diagnostic", "acute"}:
            return int(self.rng.integers(self.config.outpatient_diagnostic_claim_min, self.config.outpatient_diagnostic_claim_max + 1))
        if episode_type in {"chronic_followup", "chronic"}:
            return int(self.rng.integers(self.config.chronic_followup_claim_min, self.config.chronic_followup_claim_max + 1))
        if episode_type in {"inpatient_dpc", "DPC_inpatient"}:
            return 1
        return int(self.rng.integers(self.config.inpatient_non_dpc_claim_min, self.config.inpatient_non_dpc_claim_max + 1))

    def _episode_risk_band(
            self,
            patient: pd.Series,
            provider: pd.Series,
            episode_type: str,
            expected_claim_count: int,
    ) -> str:
        patient_band_score = {"LOW": 0.20, "MEDIUM": 0.55, "HIGH": 0.82}.get(str(patient["patient_risk_band"]), 0.35)
        provider_score = float(provider.get("provider_risk_score", 0.0))
        chronic_score = float(int(patient.get("chronic_condition_flag", 0)))
        comorbidity_score = min(float(patient.get("comorbidity_count", 0)) / 5.0, 1.0)
        claim_score = min(max(expected_claim_count - 1, 0) / 4.0, 1.0)
        inpatient_score = 1.0 if episode_type in {"inpatient", "surgical", "DPC_inpatient", "inpatient_dpc", "inpatient_non_dpc"} else 0.0
        dpc_score = 1.0 if episode_type in {"DPC_inpatient", "inpatient_dpc"} else 0.0
        raw = (
                0.27 * patient_band_score
                + 0.22 * provider_score
                + 0.16 * chronic_score
                + 0.13 * comorbidity_score
                + 0.10 * claim_score
                + 0.08 * inpatient_score
                + 0.04 * dpc_score
        )
        raw += float(self.rng.normal(0, self.config.episode_risk_noise_std))
        score = float(np.clip(raw, 0.0, 1.0))
        if score >= self.config.episode_risk_high_threshold:
            return "HIGH"
        if score >= self.config.episode_risk_low_threshold:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _safe_int(value: object) -> int:
        try:
            if pd.isna(value):
                return 0
            return int(float(value))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")

    def _validate_output(self, df: pd.DataFrame) -> None:
        missing_columns = [c for c in self.OUTPUT_COLUMNS if c not in df.columns]
        if missing_columns:
            raise ValueError(f"episodes.csv is missing output column(s): {missing_columns}")
        if df.empty:
            raise ValueError("Episode output is empty.")
        if df["episode_id"].duplicated().any():
            raise ValueError("episode_id must be unique.")
        if df[self.OUTPUT_COLUMNS].isna().any().any():
            null_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Episode output contains null values in: {null_cols}")
        if not df["care_setting"].isin(["outpatient", "inpatient"]).all():
            raise ValueError("care_setting must be outpatient or inpatient.")
        valid_types = {
            "outpatient_consultation",
            "chronic_followup",
            "outpatient_diagnostic",
            "emergency_outpatient",
            "inpatient_dpc",
            "inpatient_non_dpc",
            "acute",
            "chronic",
            "surgical",
            "inpatient",
            "outpatient_followup",
            "emergency",
            "DPC_inpatient",
        }
        if not df["episode_type"].isin(valid_types).all():
            raise ValueError(f"episode_type must be one of {sorted(valid_types)}.")
        if not df["episode_risk_band"].isin(["LOW", "MEDIUM", "HIGH"]).all():
            raise ValueError("episode_risk_band must be LOW, MEDIUM, or HIGH.")
        if (df["expected_claim_count"] <= 0).any():
            raise ValueError("expected_claim_count must be positive.")

        # Hard constraints requested by project design.
        provider_flags = self.providers.set_index("provider_id")[[
            "outpatient_capable_flag",
            "inpatient_capable_flag",
            "dpc_capable_flag",
        ]]
        joined = df[["provider_id", "care_setting", "episode_type"]].join(provider_flags, on="provider_id")
        bad_outpatient = joined[(joined["care_setting"] == "outpatient") & (joined["outpatient_capable_flag"] != 1)]
        if not bad_outpatient.empty:
            raise ValueError("Outpatient episodes contain providers without outpatient capability.")
        bad_inpatient = joined[(joined["care_setting"] == "inpatient") & (joined["inpatient_capable_flag"] != 1)]
        if not bad_inpatient.empty:
            raise ValueError("Inpatient episodes contain providers without inpatient capability.")
        bad_dpc = joined[
            (joined["episode_type"].isin(["inpatient_dpc", "DPC_inpatient"]))
            & ~((joined["inpatient_capable_flag"] == 1) & (joined["dpc_capable_flag"] == 1))
            ]
        if not bad_dpc.empty:
            raise ValueError("inpatient_dpc episodes must use inpatient and DPC-capable providers only.")

        valid_specialty_pairs = set(
            map(tuple, self.provider_specialties[["provider_id", "specialty"]].to_numpy())
        )
        output_pairs = set(map(tuple, df[["provider_id", "selected_specialty"]].to_numpy()))
        invalid_pairs = output_pairs - valid_specialty_pairs
        if invalid_pairs:
            sample = sorted(invalid_pairs)[:10]
            raise ValueError(f"Episodes contain provider/specialty pairs absent from provider_specialties.csv: {sample}")

        male_obgyn = df[
            (df["patient_sex"].astype(str) == "M")
            & (df["selected_specialty"].astype(str) == "obstetrics_gynecology")
        ]
        if not male_obgyn.empty:
            raise ValueError("Male patients must not be assigned obstetrics_gynecology episodes.")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    PROCEDURE_DIR = DATA_DIR / "ndb_open_data_10" / "medical_procedure_billed_count"
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    monthly_files = [
        PROCEDURE_DIR / "Medical procedures —Initial_follow-up consultation fees — by month__入院.csv",
        PROCEDURE_DIR / "Medical procedures —Initial_follow-up consultation fees — by month__入院（加算）.csv",
        PROCEDURE_DIR / "Medical procedures —Initial_follow-up consultation fees — by month__外来.csv",
        PROCEDURE_DIR / "Medical procedures —Initial_follow-up consultation fees — by month__外来（加算）.csv",
        ]

    generator = EpisodeGenerator(
        patients_csv=SYNTHETIC_DIR / "patients.csv",
        providers_csv=SYNTHETIC_DIR / "providers.csv",
        provider_specialties_csv=SYNTHETIC_DIR / "provider_specialties.csv",
        ndb_monthly_procedure_csvs=monthly_files,
        config=EpisodeGeneratorConfig(random_seed=42, episode_year=2024),
    )

    episodes = generator.generate_to_csv(
        n_episodes=1_000_000,
        output_csv=SYNTHETIC_DIR / "episodes.csv",
    )
    print(episodes.head())
    print(f"Generated {len(episodes):,} episodes")
    print(f"Saved to: {SYNTHETIC_DIR / 'episodes.csv'}")
