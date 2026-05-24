"""
PatientGenerator for a Japanese synthetic anti-fraud claims dataset.

Purpose
-------
Creates a clean synthetic patient dimension table (`patients.csv`) with no claims,
diagnoses, drugs, or procedures. Sampling is grounded in:

1. Japanese prefecture/city population weights
2. NDB patient-count distribution by sex and age
3. NDB patient-count distribution by prefecture
4. Explicit, reproducible simulation assumptions for chronic/comorbidity/risk fields

Expected output columns
-----------------------
patient_id, sex, birth_year, age, age_group, prefecture, city,
chronic_condition_flag, comorbidity_count, patient_risk_band, created_year
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


AGE_COL_PATTERN = re.compile(r"^(男|女)\s*(\d+)～(\d+)歳$|^(男|女)\s*(\d+)歳以上$")
TOTAL_COL = "総計\n(患者数)"
PREFECTURE_COL = "都道府県"


@dataclass(frozen=True)
class PatientGeneratorConfig:
    """Configuration for reproducible patient generation."""

    created_year: int = 2024
    random_seed: int = 42
    patient_id_prefix: str = "P"
    patient_id_width: int = 6
    min_age: int = 0
    max_age_for_90_plus: int = 100
    laplace_smoothing_alpha: float = 1.0

    # Age-based chronic condition probabilities.
    # These are simulation assumptions, not direct NDB prevalence estimates.
    chronic_probability_by_age_band: dict[tuple[int, int], float] = field(
        default_factory=lambda: {
            (0, 14): 0.03,
            (15, 29): 0.06,
            (30, 44): 0.12,
            (45, 59): 0.25,
            (60, 74): 0.45,
            (75, 89): 0.65,
            (90, 120): 0.78,
        }
    )


class PatientGenerator:
    """
    Generate a reproducible synthetic patient population.

    Parameters
    ----------
    city_population_csv:
        CSV with columns: Prefecture_Ja, City_Ja, Population.
    ndb_sex_age_csvs:
        One or more NDB CSVs whose columns include Japanese sex-age columns such as
        '男 65～69歳', '女 90歳以上'. Recommended default: initial/follow-up
        consultation fee files by sex and age, excluding add-on files.
    ndb_prefecture_csvs:
        One or more NDB CSVs whose columns include the 47 Japanese prefectures.
        Recommended default: initial/follow-up consultation fee files by prefecture,
        excluding add-on files.
    config:
        Optional PatientGeneratorConfig.
    """

    REQUIRED_OUTPUT_COLUMNS = [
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
    ]

    CITY_REQUIRED_COLUMNS = {"Prefecture_Ja", "City_Ja", "Population"}

    def __init__(
        self,
        city_population_csv: str | Path,
        ndb_sex_age_csvs: Iterable[str | Path],
        ndb_prefecture_csvs: Iterable[str | Path],
        config: Optional[PatientGeneratorConfig] = None,
    ) -> None:
        self.city_population_csv = Path(city_population_csv)
        self.ndb_sex_age_csvs = [Path(p) for p in ndb_sex_age_csvs]
        self.ndb_prefecture_csvs = [Path(p) for p in ndb_prefecture_csvs]
        self.config = config or PatientGeneratorConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

        self.city_population = self._load_city_population()
        self.sex_age_distribution = self._build_sex_age_distribution()
        self.prefecture_distribution = self._build_prefecture_distribution()
        self._validate_prefecture_alignment()

    # -----------------------------
    # Public API
    # -----------------------------
    def generate(self, n_patients: int) -> pd.DataFrame:
        """Return a synthetic patients DataFrame with exactly n_patients unique rows."""
        if n_patients <= 0:
            raise ValueError("n_patients must be a positive integer.")

        sex_age_samples = self._sample_sex_age(n_patients)
        location_samples = self._sample_locations(n_patients)

        ages = np.array(
            [self._sample_age_within_group(row.age_min, row.age_max) for row in sex_age_samples.itertuples()],
            dtype=int,
        )
        chronic_flags = np.array([self._sample_chronic_flag(age) for age in ages], dtype=int)
        comorbidities = np.array(
            [self._sample_comorbidity_count(age, chronic) for age, chronic in zip(ages, chronic_flags)],
            dtype=int,
        )
        risk_bands = [
            self._assign_risk_band(age, chronic, comorbidity)
            for age, chronic, comorbidity in zip(ages, chronic_flags, comorbidities)
        ]

        df = pd.DataFrame(
            {
                "patient_id": [
                    f"{self.config.patient_id_prefix}{i:0{self.config.patient_id_width}d}"
                    for i in range(1, n_patients + 1)
                ],
                "sex": sex_age_samples["sex"].to_numpy(),
                "birth_year": self.config.created_year - ages,
                "age": ages,
                "age_group": sex_age_samples["age_group"].to_numpy(),
                "prefecture": location_samples["prefecture"].to_numpy(),
                "city": location_samples["city"].to_numpy(),
                "chronic_condition_flag": chronic_flags,
                "comorbidity_count": comorbidities,
                "patient_risk_band": risk_bands,
                "created_year": self.config.created_year,
            }
        )

        return self._validate_patient_output(df)

    def generate_to_csv(self, n_patients: int, output_csv: str | Path) -> pd.DataFrame:
        """Generate patients and save to CSV using UTF-8 with BOM for Excel safety."""
        df = self.generate(n_patients)
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        return df

    def get_sampling_diagnostics(self) -> dict[str, pd.DataFrame]:
        """Return source distributions for auditability/publication reporting."""
        return {
            "sex_age_distribution": self.sex_age_distribution.copy(),
            "prefecture_distribution": self.prefecture_distribution.copy(),
            "city_population": self.city_population.copy(),
        }

    # -----------------------------
    # Load and distribution builders
    # -----------------------------
    def _load_city_population(self) -> pd.DataFrame:
        self._assert_files_exist([self.city_population_csv])
        df = pd.read_csv(self.city_population_csv, encoding="utf-8-sig")
        missing = self.CITY_REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"City population file is missing required columns: {sorted(missing)}")

        df = df[["Prefecture_Ja", "City_Ja", "Population"]].copy()
        df.columns = ["prefecture", "city", "population"]
        df["population"] = self._to_numeric_count(df["population"])
        df = df.dropna(subset=["prefecture", "city"])
        df = df[df["population"] > 0].copy()

        duplicate_pairs = df.duplicated(["prefecture", "city"]).sum()
        if duplicate_pairs:
            # Combine duplicate municipality rows rather than silently allowing duplicated sampling keys.
            df = df.groupby(["prefecture", "city"], as_index=False)["population"].sum()

        if df.empty:
            raise ValueError("City population file contains no usable rows.")
        return df.reset_index(drop=True)

    def _build_sex_age_distribution(self) -> pd.DataFrame:
        self._assert_files_exist(self.ndb_sex_age_csvs)
        records: list[dict[str, object]] = []
        for path in self.ndb_sex_age_csvs:
            df = pd.read_csv(path, encoding="utf-8-sig")
            age_cols = [c for c in df.columns if self._parse_sex_age_column(c) is not None]
            if not age_cols:
                raise ValueError(f"No sex-age columns found in {path.name}")

            for col in age_cols:
                parsed = self._parse_sex_age_column(col)
                assert parsed is not None
                sex, age_min, age_max, age_group = parsed
                count = self._to_numeric_count(df[col]).sum()
                if count > 0:
                    records.append(
                        {
                            "sex": sex,
                            "age_min": age_min,
                            "age_max": age_max,
                            "age_group": age_group,
                            "patient_count": float(count),
                            "source_file": path.name,
                        }
                    )

        dist = pd.DataFrame(records)
        if dist.empty:
            raise ValueError("No positive patient counts found in sex-age input files.")

        dist = (
            dist.groupby(["sex", "age_min", "age_max", "age_group"], as_index=False)["patient_count"]
            .sum()
            .sort_values(["sex", "age_min"])
            .reset_index(drop=True)
        )
        dist["patient_count"] = dist["patient_count"].astype(float) + float(self.config.laplace_smoothing_alpha)
        dist["probability"] = dist["patient_count"] / dist["patient_count"].sum()
        return dist

    def _build_prefecture_distribution(self) -> pd.DataFrame:
        self._assert_files_exist(self.ndb_prefecture_csvs)
        known_prefs = sorted(self.city_population["prefecture"].unique())
        pref_counts = {pref: 0.0 for pref in known_prefs}

        for path in self.ndb_prefecture_csvs:
            df = pd.read_csv(path, encoding="utf-8-sig")
            found = [pref for pref in known_prefs if pref in df.columns]
            if not found:
                raise ValueError(f"No Japanese prefecture columns found in {path.name}")
            for pref in found:
                pref_counts[pref] += float(self._to_numeric_count(df[pref]).sum())

        dist = pd.DataFrame(
            [{"prefecture": pref, "patient_count": count} for pref, count in pref_counts.items() if count > 0]
        )
        if dist.empty:
            raise ValueError("No positive patient counts found in prefecture input files.")
        dist["patient_count"] = dist["patient_count"].astype(float) + float(self.config.laplace_smoothing_alpha)
        dist["probability"] = dist["patient_count"] / dist["patient_count"].sum()
        return dist.sort_values("prefecture").reset_index(drop=True)

    # -----------------------------
    # Sampling logic
    # -----------------------------
    def _sample_sex_age(self, n: int) -> pd.DataFrame:
        idx = self.rng.choice(
            self.sex_age_distribution.index.to_numpy(),
            size=n,
            replace=True,
            p=self.sex_age_distribution["probability"].to_numpy(),
        )
        return self.sex_age_distribution.loc[idx, ["sex", "age_min", "age_max", "age_group"]].reset_index(drop=True)

    def _sample_locations(self, n: int) -> pd.DataFrame:
        sampled_prefs = self.rng.choice(
            self.prefecture_distribution["prefecture"].to_numpy(),
            size=n,
            replace=True,
            p=self.prefecture_distribution["probability"].to_numpy(),
        )

        cities_by_pref = {
            pref: group.reset_index(drop=True)
            for pref, group in self.city_population.groupby("prefecture", sort=False)
        }
        rows = []
        for pref in sampled_prefs:
            city_df = cities_by_pref[pref]
            city_weights = city_df["population"].to_numpy(dtype=float) + float(self.config.laplace_smoothing_alpha)
            city_weights = city_weights / city_weights.sum()
            j = self.rng.choice(city_df.index.to_numpy(), p=city_weights)
            rows.append({"prefecture": pref, "city": city_df.loc[j, "city"]})
        return pd.DataFrame(rows)

    def _sample_age_within_group(self, age_min: int, age_max: int) -> int:
        capped_max = min(age_max, self.config.max_age_for_90_plus)
        return int(self.rng.integers(age_min, capped_max + 1))

    def _sample_chronic_flag(self, age: int) -> int:
        p = self._chronic_probability(age)
        return int(self.rng.random() < p)

    def _sample_comorbidity_count(self, age: int, chronic_flag: int) -> int:
        if chronic_flag == 0:
            # Mostly zero, with a small chance of one mild condition for older non-chronic patients.
            if age < 45:
                probs = [0.96, 0.04, 0.00, 0.00, 0.00]
            elif age < 65:
                probs = [0.88, 0.11, 0.01, 0.00, 0.00]
            else:
                probs = [0.75, 0.20, 0.05, 0.00, 0.00]
        else:
            if age < 30:
                probs = [0.00, 0.82, 0.16, 0.02, 0.00]
            elif age < 60:
                probs = [0.00, 0.55, 0.30, 0.12, 0.03]
            elif age < 75:
                probs = [0.00, 0.32, 0.34, 0.24, 0.10]
            else:
                probs = [0.00, 0.20, 0.30, 0.32, 0.18]

        return int(self.rng.choice(np.array([0, 1, 2, 3, 4]), p=np.array(probs, dtype=float)))

    def _assign_risk_band(self, age: int, chronic_flag: int, comorbidity_count: int) -> str:
        score = 0
        if age >= 75:
            score += 3
        elif age >= 65:
            score += 2
        elif age >= 45:
            score += 1

        score += 2 if chronic_flag else 0
        score += min(comorbidity_count, 4)

        if score >= 6:
            return "HIGH"
        if score >= 3:
            return "MEDIUM"
        return "LOW"

    def _chronic_probability(self, age: int) -> float:
        for (lo, hi), p in self.config.chronic_probability_by_age_band.items():
            if lo <= age <= hi:
                return p
        return 0.0

    # -----------------------------
    # Validation and parsing helpers
    # -----------------------------
    def _validate_patient_output(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.REQUIRED_OUTPUT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Generated patients DataFrame is missing columns: {missing}")

        df = df[self.REQUIRED_OUTPUT_COLUMNS].copy()

        if df["patient_id"].duplicated().any():
            raise ValueError("Duplicate patient_id values detected.")
        if df.isna().any().any():
            null_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Generated patients contain null values in: {null_cols}")
        if not set(df["sex"].unique()).issubset({"M", "F"}):
            raise ValueError("sex must contain only M/F.")
        if not set(df["chronic_condition_flag"].unique()).issubset({0, 1}):
            raise ValueError("chronic_condition_flag must contain only 0/1.")
        if not set(df["patient_risk_band"].unique()).issubset({"LOW", "MEDIUM", "HIGH"}):
            raise ValueError("patient_risk_band contains unexpected values.")
        if (df["age"] < self.config.min_age).any() or (df["age"] > self.config.max_age_for_90_plus).any():
            raise ValueError("age is outside configured bounds.")
        if (df["birth_year"] != self.config.created_year - df["age"]).any():
            raise ValueError("birth_year does not match created_year - age.")

        return df

    def _validate_prefecture_alignment(self) -> None:
        city_prefs = set(self.city_population["prefecture"].unique())
        ndb_prefs = set(self.prefecture_distribution["prefecture"].unique())
        missing_in_city = ndb_prefs - city_prefs
        missing_in_ndb = city_prefs - ndb_prefs
        if missing_in_city:
            raise ValueError(f"NDB prefectures missing from city file: {sorted(missing_in_city)}")
        if missing_in_ndb:
            # For strict publication-level generation, every city-prefecture should be represented by NDB weights.
            raise ValueError(f"City prefectures missing from NDB prefecture distribution: {sorted(missing_in_ndb)}")

    @staticmethod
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

    @staticmethod
    def _parse_sex_age_column(column_name: str) -> Optional[tuple[str, int, int, str]]:
        col = str(column_name).strip()
        match = AGE_COL_PATTERN.match(col)
        if not match:
            return None

        if match.group(1):
            sex_ja = match.group(1)
            age_min = int(match.group(2))
            age_max = int(match.group(3))
        else:
            sex_ja = match.group(4)
            age_min = int(match.group(5))
            age_max = 120

        sex = "M" if sex_ja == "男" else "F"
        age_group = f"{age_min}-{age_max}" if age_max < 120 else f"{age_min}+"
        return sex, age_min, age_max, age_group

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    PATIENT_COUNT_DIR = DATA_DIR / "ndb_open_data_10" / "medical_patient_count"
    OUTPUT_DIR = DATA_DIR / "synthetic"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generator = PatientGenerator(
        city_population_csv=DATA_DIR / "japan_city_population_2020_ja.csv",
        ndb_sex_age_csvs=[
            PATIENT_COUNT_DIR / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__入院.csv",
            PATIENT_COUNT_DIR / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__外来.csv",
            ],
        ndb_prefecture_csvs=[
            PATIENT_COUNT_DIR / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__入院.csv",
            PATIENT_COUNT_DIR / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__外来.csv",
            ],
        config=PatientGeneratorConfig(
            created_year=2024,
            random_seed=42,
        ),
    )

    patients_df = generator.generate_to_csv(
        n_patients=500_000,
        output_csv=OUTPUT_DIR / "patients.csv",
    )

    print(patients_df.head())
    print(f"Generated {len(patients_df):,} patients")
    print(f"Saved to: {OUTPUT_DIR / 'patients.csv'}")
