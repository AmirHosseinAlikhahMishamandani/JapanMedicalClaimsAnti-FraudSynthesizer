"""
ClaimGenerator
==============

Expands episodes.csv into claim header rows for a synthetic Japanese healthcare
anti-fraud claims dataset.

Design principles
-----------------
1. Claims are generated from episodes of care, not independently at random.
2. This generator creates claim headers only. Diagnosis, procedure, drug, DPC,
   and payment detail rows are generated later.
3. No fraud labels are assigned here. Fraud injection remains separate.
4. Seasonality and care setting are inherited from episodes.csv.

Expected output columns
-----------------------
claim_id
claim_sequence_in_episode
episode_id
patient_id
provider_id
claim_date
claim_month
claim_year
care_setting
claim_type
patient_age_at_claim
patient_sex
prefecture
city
selected_specialty
primary_diagnosis_code
total_points
total_cost_yen
claim_status
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClaimGeneratorConfig:
    """Configuration for ClaimGenerator."""

    random_seed: int = 4444
    claim_id_prefix: str = "CL"
    claim_id_width: int = 10
    default_primary_diagnosis_code: str = "UNKNOWN"
    default_total_points: int = 0
    default_total_cost_yen: int = 0
    default_claim_status: str = "PAID"
    max_expected_claim_count: int = 31

    # Optional fiscal/window validation. Disabled by default because episodes usually
    # already carry the intended fiscal-year seasonality.
    claim_date_min: str = "2024-04-01"
    claim_date_max: str = "2025-03-31"
    enforce_claim_date_bounds: bool = False


class ClaimGenerator:
    """Generate claims.csv from episodes.csv.

    Parameters
    ----------
    patients_csv:
        Synthetic patient dimension CSV.
    providers_csv:
        Synthetic provider dimension CSV.
    provider_specialties_csv:
        Provider-specialty bridge table. Used for referential validation.
    episodes_csv:
        Episode table produced by EpisodeGenerator.
    config:
        ClaimGeneratorConfig.
    """

    REQUIRED_PATIENT_COLUMNS = {"patient_id", "birth_year"}
    REQUIRED_PROVIDER_COLUMNS = {"provider_id"}
    REQUIRED_PROVIDER_SPECIALTY_COLUMNS = {"provider_id", "specialty"}
    REQUIRED_EPISODE_COLUMNS = {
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
    }

    OUTPUT_COLUMNS = [
        "claim_id",
        "claim_sequence_in_episode",
        "episode_id",
        "patient_id",
        "provider_id",
        "claim_date",
        "claim_month",
        "claim_year",
        "care_setting",
        "claim_type",
        "patient_age_at_claim",
        "patient_sex",
        "prefecture",
        "city",
        "selected_specialty",
        "primary_diagnosis_code",
        "total_points",
        "total_cost_yen",
        "claim_status",
    ]

    CLAIM_TYPE_BY_EPISODE_TYPE = {
        "outpatient_consultation": "consultation",
        "chronic_followup": "followup",
        "outpatient_diagnostic": "diagnostic",
        "emergency_outpatient": "emergency",
        "inpatient_dpc": "dpc",
        "inpatient_non_dpc": "inpatient_fee_for_service",
        "acute": "diagnostic",
        "chronic": "followup",
        "surgical": "inpatient_fee_for_service",
        "inpatient": "inpatient_fee_for_service",
        "outpatient_followup": "followup",
        "emergency": "emergency",
        "DPC_inpatient": "dpc",
    }

    VALID_CARE_SETTINGS = {"outpatient", "inpatient"}

    def __init__(
            self,
            patients_csv: str | Path,
            providers_csv: str | Path,
            provider_specialties_csv: str | Path,
            episodes_csv: str | Path,
            config: Optional[ClaimGeneratorConfig] = None,
    ) -> None:
        self.patients_csv = Path(patients_csv)
        self.providers_csv = Path(providers_csv)
        self.provider_specialties_csv = Path(provider_specialties_csv)
        self.episodes_csv = Path(episodes_csv)
        self.config = config or ClaimGeneratorConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

        self._assert_files_exist(
            [
                self.patients_csv,
                self.providers_csv,
                self.provider_specialties_csv,
                self.episodes_csv,
            ]
        )

        self.patients = self._load_patients()
        self.providers = self._load_providers()
        self.provider_specialties = self._load_provider_specialties()
        self.episodes = self._load_episodes()
        self._validate_referential_integrity()

    def generate(self) -> pd.DataFrame:
        """Generate claim header rows as a pandas DataFrame."""
        episodes = self.episodes.copy().reset_index(drop=True)
        counts = episodes["expected_claim_count"].to_numpy(dtype=np.int64)

        if counts.sum() <= 0:
            raise ValueError("The sum of expected_claim_count must be positive.")

        repeated_episode_indices = np.repeat(np.arange(len(episodes), dtype=np.int64), counts)
        claims = episodes.iloc[repeated_episode_indices].reset_index(drop=True)

        claim_dates = self._generate_claim_dates(episodes, counts, repeated_episode_indices)
        claims["claim_sequence_in_episode"] = self._generate_claim_sequence_in_episode(counts)
        claims["claim_date"] = claim_dates.dt.strftime("%Y-%m-%d")
        claims["claim_month"] = claim_dates.dt.month.astype(int)
        claims["claim_year"] = claim_dates.dt.year.astype(int)

        claims["claim_type"] = claims["episode_type"].map(self.CLAIM_TYPE_BY_EPISODE_TYPE)
        birth_year_by_patient = self.patients.set_index("patient_id")["birth_year"]
        claim_birth_year = claims["patient_id"].map(birth_year_by_patient)
        claims["patient_age_at_claim"] = self._calendar_year_age_at_claim(
            claim_dates,
            claim_birth_year,
        )
        claims["primary_diagnosis_code"] = self.config.default_primary_diagnosis_code
        claims["total_points"] = int(self.config.default_total_points)
        claims["total_cost_yen"] = int(self.config.default_total_cost_yen)
        claims["claim_status"] = self.config.default_claim_status
        claims["claim_id"] = self._make_claim_ids(len(claims))

        out = claims[
            [
                "claim_id",
                "claim_sequence_in_episode",
                "episode_id",
                "patient_id",
                "provider_id",
                "claim_date",
                "claim_month",
                "claim_year",
                "care_setting",
                "claim_type",
                "patient_age_at_claim",
                "patient_sex",
                "prefecture",
                "city",
                "selected_specialty",
                "primary_diagnosis_code",
                "total_points",
                "total_cost_yen",
                "claim_status",
            ]
        ].copy()

        self._validate_output(out)
        return out

    def generate_to_csv(self, output_csv: str | Path) -> pd.DataFrame:
        """Generate claim headers and save them to CSV."""
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df = self.generate()
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        return df

    def _load_patients(self) -> pd.DataFrame:
        df = pd.read_csv(self.patients_csv, usecols=lambda c: c in self.REQUIRED_PATIENT_COLUMNS)
        missing = self.REQUIRED_PATIENT_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"patients.csv is missing required column(s): {sorted(missing)}")
        df["patient_id"] = df["patient_id"].astype(str).str.strip()
        if df["patient_id"].duplicated().any():
            raise ValueError("patients.csv contains duplicate patient_id values.")
        df["birth_year"] = pd.to_numeric(df["birth_year"], errors="coerce")
        if df["birth_year"].isna().any() or (df["birth_year"] % 1 != 0).any():
            raise ValueError("patients.csv contains invalid birth_year values.")
        df["birth_year"] = df["birth_year"].astype(int)
        return df

    def _load_providers(self) -> pd.DataFrame:
        df = pd.read_csv(self.providers_csv, usecols=lambda c: c in self.REQUIRED_PROVIDER_COLUMNS)
        missing = self.REQUIRED_PROVIDER_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"providers.csv is missing required column(s): {sorted(missing)}")
        df["provider_id"] = df["provider_id"].astype(str).str.strip()
        if df["provider_id"].duplicated().any():
            raise ValueError("providers.csv contains duplicate provider_id values.")
        return df

    def _load_provider_specialties(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.provider_specialties_csv,
            usecols=lambda c: c in self.REQUIRED_PROVIDER_SPECIALTY_COLUMNS,
        )
        missing = self.REQUIRED_PROVIDER_SPECIALTY_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"provider_specialties.csv is missing required column(s): {sorted(missing)}"
            )
        df["provider_id"] = df["provider_id"].astype(str).str.strip()
        df["specialty"] = df["specialty"].astype(str).str.strip()
        df = df.drop_duplicates(subset=["provider_id", "specialty"]).reset_index(drop=True)
        return df

    def _load_episodes(self) -> pd.DataFrame:
        df = pd.read_csv(self.episodes_csv)
        missing = self.REQUIRED_EPISODE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"episodes.csv is missing required column(s): {sorted(missing)}")

        df = df.copy()
        text_cols = [
            "episode_id",
            "patient_id",
            "provider_id",
            "episode_type",
            "care_setting",
            "selected_specialty",
            "prefecture",
            "city",
            "patient_sex",
            "episode_risk_band",
        ]
        for col in text_cols:
            df[col] = df[col].astype(str).str.strip()

        if df["episode_id"].duplicated().any():
            raise ValueError("episodes.csv contains duplicate episode_id values.")

        df["episode_start_date"] = pd.to_datetime(df["episode_start_date"], errors="coerce")
        df["episode_end_date"] = pd.to_datetime(df["episode_end_date"], errors="coerce")
        if df[["episode_start_date", "episode_end_date"]].isna().any().any():
            raise ValueError("episodes.csv contains invalid episode_start_date or episode_end_date.")
        if (df["episode_end_date"] < df["episode_start_date"]).any():
            raise ValueError("episode_end_date must be on or after episode_start_date.")

        df["expected_claim_count"] = pd.to_numeric(
            df["expected_claim_count"], errors="coerce"
        )
        if df["expected_claim_count"].isna().any():
            raise ValueError("expected_claim_count contains non-numeric values.")
        df["expected_claim_count"] = df["expected_claim_count"].round().astype(int)
        if (df["expected_claim_count"] < 1).any():
            raise ValueError("expected_claim_count must be >= 1 for every episode.")
        if (df["expected_claim_count"] > self.config.max_expected_claim_count).any():
            raise ValueError(
                "expected_claim_count contains unexpectedly large values. "
                f"Maximum allowed by config is {self.config.max_expected_claim_count}."
            )

        df["patient_age_at_episode"] = pd.to_numeric(
            df["patient_age_at_episode"], errors="coerce"
        )
        if df["patient_age_at_episode"].isna().any():
            raise ValueError("patient_age_at_episode contains non-numeric values.")
        df["patient_age_at_episode"] = df["patient_age_at_episode"].round().astype(int)

        invalid_episode_types = set(df["episode_type"].unique()) - set(
            self.CLAIM_TYPE_BY_EPISODE_TYPE.keys()
        )
        if invalid_episode_types:
            raise ValueError(f"Unsupported episode_type value(s): {sorted(invalid_episode_types)}")

        invalid_care_settings = set(df["care_setting"].unique()) - self.VALID_CARE_SETTINGS
        if invalid_care_settings:
            raise ValueError(f"Invalid care_setting value(s): {sorted(invalid_care_settings)}")

        return df

    def _validate_referential_integrity(self) -> None:
        patient_ids = set(self.patients["patient_id"])
        provider_ids = set(self.providers["provider_id"])
        specialty_pairs = set(
            map(tuple, self.provider_specialties[["provider_id", "specialty"]].to_numpy())
        )

        missing_patients = set(self.episodes["patient_id"]) - patient_ids
        if missing_patients:
            sample = sorted(missing_patients)[:10]
            raise ValueError(f"episodes.csv references missing patient_id value(s): {sample}")

        missing_providers = set(self.episodes["provider_id"]) - provider_ids
        if missing_providers:
            sample = sorted(missing_providers)[:10]
            raise ValueError(f"episodes.csv references missing provider_id value(s): {sample}")

        episode_pairs = set(
            map(tuple, self.episodes[["provider_id", "selected_specialty"]].to_numpy())
        )
        invalid_specialty_pairs = episode_pairs - specialty_pairs
        if invalid_specialty_pairs:
            sample = sorted(invalid_specialty_pairs)[:10]
            raise ValueError(
                "episodes.csv contains provider_id/selected_specialty pairs that do not exist "
                f"in provider_specialties.csv. Sample: {sample}"
            )

    def _generate_claim_dates(
            self,
            episodes: pd.DataFrame,
            counts: np.ndarray,
            repeated_episode_indices: np.ndarray,
    ) -> pd.Series:
        starts = episodes["episode_start_date"].to_numpy(dtype="datetime64[D]")
        ends = episodes["episode_end_date"].to_numpy(dtype="datetime64[D]")
        durations = (ends - starts).astype("timedelta64[D]").astype(np.int64)

        repeated_starts = starts[repeated_episode_indices]
        repeated_durations = durations[repeated_episode_indices]
        repeated_counts = counts[repeated_episode_indices]

        # Claim occurrence index within each episode: 0, 1, ..., expected_claim_count - 1.
        occurrence_positions = np.concatenate([np.arange(c, dtype=np.int64) for c in counts])

        offsets = np.zeros(len(repeated_episode_indices), dtype=np.int64)

        one_claim_mask = repeated_counts == 1
        if one_claim_mask.any():
            max_offsets = repeated_durations[one_claim_mask]
            offsets[one_claim_mask] = self._random_offsets_inclusive(max_offsets)

        multiple_claim_mask = ~one_claim_mask
        if multiple_claim_mask.any():
            # For multi-claim episodes, spread claims across the episode window in chronological order.
            denominators = repeated_counts[multiple_claim_mask] - 1
            offsets[multiple_claim_mask] = np.rint(
                occurrence_positions[multiple_claim_mask]
                * repeated_durations[multiple_claim_mask]
                / denominators
            ).astype(np.int64)

        claim_dates = repeated_starts + offsets.astype("timedelta64[D]")
        return pd.Series(pd.to_datetime(claim_dates))

    @staticmethod
    def _generate_claim_sequence_in_episode(counts: np.ndarray) -> np.ndarray:
        """Return 1-based claim order within each episode."""
        return np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in counts])

    @staticmethod
    def _calendar_year_age_at_claim(
        claim_dates: pd.Series,
        birth_years: pd.Series,
    ) -> pd.Series:
        """Return year-grain age because the synthetic schema has birth year only."""

        dates = pd.to_datetime(claim_dates, errors="coerce")
        years = pd.to_numeric(birth_years, errors="coerce")
        if dates.isna().any() or years.isna().any() or (years % 1 != 0).any():
            raise ValueError("Claim age requires valid claim dates and patient birth years.")
        ages = dates.dt.year - years.astype(int)
        if (ages < 0).any() or (ages > 120).any():
            raise ValueError("Computed patient_age_at_claim is outside the supported range 0-120.")
        return ages.astype(int)

    def _random_offsets_inclusive(self, max_offsets: np.ndarray) -> np.ndarray:
        # numpy Generator.integers supports scalar high, not per-row high in all versions.
        # Multiplying uniform randoms by max+1 gives inclusive integer offsets per row.
        upper = max_offsets.astype(np.float64) + 1.0
        draws = np.floor(self.rng.random(len(max_offsets)) * upper).astype(np.int64)
        return np.minimum(draws, max_offsets.astype(np.int64))

    def _make_claim_ids(self, n_claims: int) -> list[str]:
        return [
            f"{self.config.claim_id_prefix}{i:0{self.config.claim_id_width}d}"
            for i in range(1, n_claims + 1)
        ]

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")

    def _validate_output(self, df: pd.DataFrame) -> None:
        missing_columns = [c for c in self.OUTPUT_COLUMNS if c not in df.columns]
        if missing_columns:
            raise ValueError(f"claims output is missing column(s): {missing_columns}")
        if df.empty:
            raise ValueError("claims output is empty.")
        if df["claim_id"].duplicated().any():
            raise ValueError("claim_id must be unique.")
        if df[self.OUTPUT_COLUMNS].isna().any().any():
            null_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"claims output contains null values in: {null_cols}")
        if not df["care_setting"].isin(self.VALID_CARE_SETTINGS).all():
            raise ValueError("care_setting contains invalid values.")
        if not df["claim_type"].isin(set(self.CLAIM_TYPE_BY_EPISODE_TYPE.values())).all():
            raise ValueError("claim_type contains invalid values.")
        if not (df["total_points"] == self.config.default_total_points).all():
            raise ValueError("total_points must start as the configured default value.")
        if not (df["total_cost_yen"] == self.config.default_total_cost_yen).all():
            raise ValueError("total_cost_yen must start as the configured default value.")
        if not (df["claim_status"] == self.config.default_claim_status).all():
            raise ValueError("claim_status contains unexpected values.")

        if not (df["claim_sequence_in_episode"] >= 1).all():
            raise ValueError("claim_sequence_in_episode must be >= 1.")

        birth_year_by_patient = self.patients.set_index("patient_id")["birth_year"]
        expected_age = self._calendar_year_age_at_claim(
            df["claim_date"],
            df["patient_id"].map(birth_year_by_patient),
        )
        observed_age = pd.to_numeric(df["patient_age_at_claim"], errors="coerce")
        if observed_age.isna().any() or not observed_age.eq(expected_age).all():
            raise ValueError(
                "patient_age_at_claim must equal claim year minus patient birth year."
            )

        if self.config.enforce_claim_date_bounds:
            claim_dates = pd.to_datetime(df["claim_date"], errors="coerce")
            min_date = pd.to_datetime(self.config.claim_date_min, errors="raise")
            max_date = pd.to_datetime(self.config.claim_date_max, errors="raise")
            if min_date > max_date:
                raise ValueError("claim_date_min must be on or before claim_date_max.")
            outside_bounds = (claim_dates < min_date) | (claim_dates > max_date)
            if outside_bounds.any():
                raise ValueError(
                    "claim_date contains values outside configured bounds: "
                    f"{self.config.claim_date_min} to {self.config.claim_date_max}"
                )


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    generator = ClaimGenerator(
        patients_csv=SYNTHETIC_DIR / "patients.csv",
        providers_csv=SYNTHETIC_DIR / "providers.csv",
        provider_specialties_csv=SYNTHETIC_DIR / "provider_specialties.csv",
        episodes_csv=SYNTHETIC_DIR / "episodes.csv",
        config=ClaimGeneratorConfig(random_seed=4444),
    )

    claims = generator.generate_to_csv(SYNTHETIC_DIR / "claims.csv")
    print(claims.head())
    print(f"Generated {len(claims):,} claims")
    print(f"Saved to: {SYNTHETIC_DIR / 'claims.csv'}")
