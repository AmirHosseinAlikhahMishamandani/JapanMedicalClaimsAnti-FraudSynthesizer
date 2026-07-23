"""
ProviderGenerator
=================

Creates provider-level and provider-specialty tables for a synthetic Japanese
healthcare anti-fraud claims dataset.

Outputs
-------
1. providers.csv
   One row per synthetic provider/facility.

2. provider_specialties.csv
   One row per provider-specialty relationship.

Design principles
-----------------
1. Use real public facility reference structure when available.
2. Do not expose real provider names/IDs by default.
3. Do not force a single primary specialty into providers.csv.
4. Represent multi-specialty hospitals in a normalized child table.
5. Keep provider_risk_score as structural/utilization risk, not a fraud label.
6. Keep fraud injection separate from provider generation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProviderGeneratorConfig:
    """Configuration for ProviderGenerator."""

    random_seed: int = 42
    use_real_provider_names: bool = False
    use_real_provider_ids: bool = False
    synthetic_provider_prefix_hospital: str = "H"
    synthetic_provider_prefix_clinic: str = "C"
    synthetic_name_prefix_hospital: str = "synthetic_hospital"
    synthetic_name_prefix_clinic: str = "synthetic_clinic"

    # DPC capability is inferred unless a real DPC-designated-provider file is supplied later.
    dpc_min_beds_strong: int = 200
    dpc_min_beds_possible: int = 100
    dpc_min_specialty_count_possible: int = 5

    # Small random noise avoids deterministic ties while preserving reproducibility.
    risk_noise_std: float = 0.025

    # Output bands.
    risk_low_threshold: float = 0.45
    risk_high_threshold: float = 0.75
    max_providers: int | None = None

    # Default release-safe behavior: synthesize from aggregate archetype strata
    # rather than emitting one transformed row per public facility.
    delink_source_rows: bool = True
    bed_count_jitter_fraction: float = 0.12
    specialty_resample_probability: float = 0.85
    minimum_archetype_pool_size: int = 3
    write_linkage_diagnostics: bool = True

    # If True, provider rows whose city is absent from city-population file are retained.
    # Recommended because hospital master city naming may include towns/villages not in a reduced city file.
    allow_city_not_in_population_reference: bool = True

    # Specialty groups with higher structural opportunity for expensive/repeated claims.
    higher_structural_risk_specialties: set[str] = field(
        default_factory=lambda: {
            "orthopedics",
            "cardiology",
            "cardiovascular_surgery",
            "neurosurgery",
            "gastroenterology",
            "urology",
            "dialysis",
            "oncology",
            "emergency_medicine",
            "radiology",
            "rehabilitation",
            "nephrology",
            "general_surgery",
        }
    )

    # Acute specialty groups used only for conservative DPC capability proxying.
    acute_specialties: set[str] = field(
        default_factory=lambda: {
            "cardiology",
            "cardiovascular_surgery",
            "neurosurgery",
            "orthopedics",
            "gastroenterology",
            "urology",
            "oncology",
            "emergency_medicine",
            "general_surgery",
            "respiratory_medicine",
            "respiratory_surgery",
        }
    )


class ProviderGenerator:
    """Generate providers.csv and provider_specialties.csv from facility reference data."""

    REQUIRED_HOSPITAL_COLUMNS = {
        "Provider_ID",
        "Provider_Name",
        "Provider_Type",
        "Provider_Prefecture",
        "Provider_City",
        "Specialties",
        "Total_Beds",
    }

    PROVIDER_COLUMNS = [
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
        "provider_archetype_id",
        "provider_generation_method",
    ]

    PROVIDER_SPECIALTY_COLUMNS = [
        "provider_id",
        "specialty",
        "specialty_rank",
    ]

    # Ordered as exact/specific-to-broad matches for each individual department name.
    # This does not assign a primary specialty. It maps every listed department independently.
    SPECIALTY_PATTERNS: tuple[tuple[str, str], ...] = (
        ("人工透析", "dialysis"),
        ("透析", "dialysis"),
        ("心臓血管外科", "cardiovascular_surgery"),
        ("循環器", "cardiology"),
        ("脳神経外科", "neurosurgery"),
        ("神経内科", "neurology"),
        ("脳神経内科", "neurology"),
        ("脳神経", "neurology"),
        ("整形外科", "orthopedics"),
        ("消化器", "gastroenterology"),
        ("胃腸", "gastroenterology"),
        ("泌尿器", "urology"),
        ("腫瘍", "oncology"),
        ("血液", "hematology"),
        ("救急", "emergency_medicine"),
        ("放射線", "radiology"),
        ("リハビリ", "rehabilitation"),
        ("精神", "psychiatry"),
        ("心療内科", "psychosomatic_medicine"),
        ("小児", "pediatrics"),
        ("産婦人", "obstetrics_gynecology"),
        ("婦人", "obstetrics_gynecology"),
        ("産科", "obstetrics_gynecology"),
        ("皮膚", "dermatology"),
        ("眼科", "ophthalmology"),
        ("耳鼻", "otolaryngology"),
        ("歯科口腔外科", "oral_surgery"),
        ("歯科", "dentistry"),
        ("麻酔", "anesthesiology"),
        ("形成", "plastic_surgery"),
        ("美容", "cosmetic_surgery"),
        ("呼吸器外科", "respiratory_surgery"),
        ("呼吸器", "respiratory_medicine"),
        ("腎臓", "nephrology"),
        ("糖尿病", "endocrinology"),
        ("内分泌", "endocrinology"),
        ("膠原病", "rheumatology"),
        ("リウマチ", "rheumatology"),
        ("感染症", "infectious_disease"),
        ("緩和", "palliative_care"),
        ("病理", "pathology"),
        ("検査", "laboratory_medicine"),
        ("外科", "general_surgery"),
        ("内科", "internal_medicine"),
    )

    def __init__(
            self,
            mhlw_hospital_master_csv: str | Path,
            city_population_csv: str | Path,
            dpc_dir: Optional[str | Path] = None,
            medical_action_master_csv: Optional[str | Path] = None,
            config: Optional[ProviderGeneratorConfig] = None,
    ) -> None:
        self.mhlw_hospital_master_csv = Path(mhlw_hospital_master_csv)
        self.city_population_csv = Path(city_population_csv)
        self.dpc_dir = Path(dpc_dir) if dpc_dir is not None else None
        self.medical_action_master_csv = (
            Path(medical_action_master_csv) if medical_action_master_csv is not None else None
        )
        self.config = config or ProviderGeneratorConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

        self._assert_files_exist([self.mhlw_hospital_master_csv, self.city_population_csv])
        if self.medical_action_master_csv is not None:
            self._assert_files_exist([self.medical_action_master_csv])
        if self.dpc_dir is not None and not self.dpc_dir.exists():
            raise FileNotFoundError(f"DPC directory not found: {self.dpc_dir}")

        # Keep an unsampled, cleaned copy for privacy linkage.  ``max_providers``
        # is a generation-performance control and must never narrow the public
        # reference against which release linkage is assessed.
        self.full_hospital_master = self._load_hospital_master()
        self.hospital_master = self._sample_hospital_master(self.full_hospital_master)
        self.city_reference = self._load_city_reference()
        self.dpc_available = self._validate_dpc_reference_available()

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate provider and provider-specialty tables."""
        working = self._build_working_provider_frame()
        providers = working[self.PROVIDER_COLUMNS].copy()
        providers = self._deduplicate_provider_ids(providers)

        provider_specialties = self._build_provider_specialties(working)
        self._validate_provider_output(providers)
        self._validate_provider_specialties(provider_specialties, providers)
        if self.config.delink_source_rows and not (
            self.config.use_real_provider_ids or self.config.use_real_provider_names
        ):
            self._validate_no_exact_source_signatures(providers, provider_specialties)
        return providers, provider_specialties

    def generate_to_csv(
            self,
            providers_csv: str | Path,
            provider_specialties_csv: str | Path,
            linkage_diagnostics_csv: str | Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate both output tables and save them to CSV."""
        providers_csv = Path(providers_csv)
        provider_specialties_csv = Path(provider_specialties_csv)
        providers_csv.parent.mkdir(parents=True, exist_ok=True)
        provider_specialties_csv.parent.mkdir(parents=True, exist_ok=True)

        providers, provider_specialties = self.generate()
        providers.to_csv(providers_csv, index=False, encoding="utf-8-sig")
        provider_specialties.to_csv(provider_specialties_csv, index=False, encoding="utf-8-sig")
        if self.config.write_linkage_diagnostics:
            from japan_claims_anti_fraud.validation.privacy_validation import provider_linkage_diagnostics

            diagnostics_path = Path(linkage_diagnostics_csv) if linkage_diagnostics_csv is not None else providers_csv.parent / "provider_linkage_diagnostics.csv"
            diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostics = provider_linkage_diagnostics(
                providers,
                self.full_hospital_master,
                provider_specialties=provider_specialties,
            )
            diagnostics["reference_scope"] = "full_public_source"
            diagnostics["source_reference_sha256"] = self._sha256(
                self.mhlw_hospital_master_csv
            )
            diagnostics["source_reference_rows"] = int(len(self.full_hospital_master))
            diagnostics.to_csv(diagnostics_path, index=False, encoding="utf-8-sig")
        return providers, provider_specialties

    def _build_working_provider_frame(self) -> pd.DataFrame:
        source = self.hospital_master.copy().reset_index(drop=True)
        if self.config.delink_source_rows and not (self.config.use_real_provider_ids or self.config.use_real_provider_names):
            df = self._synthesize_provider_archetypes(source)
            generation_method = "aggregate_archetype_resample"
        else:
            df = source
            generation_method = "source_row_compatibility_mode"
        df["provider_type"] = df.apply(self._standardize_provider_type, axis=1)
        df["prefecture"] = df["Provider_Prefecture"].astype(str).str.strip()
        df["city"] = df["Provider_City"].astype(str).str.strip()
        df["bed_count"] = pd.to_numeric(df["Total_Beds"], errors="coerce").fillna(0).round().astype(int)
        df["bed_count"] = df["bed_count"].clip(lower=0)
        df["bed_count_band"] = df["bed_count"].map(self._bed_count_band)
        df["normalized_specialties"] = df["Specialties"].map(self._extract_normalized_specialties)
        df["specialty_count_normalized"] = df["normalized_specialties"].map(len)
        df["has_high_structural_risk_specialty"] = df["normalized_specialties"].map(
            lambda xs: bool(set(xs) & self.config.higher_structural_risk_specialties)
        )
        df["has_acute_specialty"] = df["normalized_specialties"].map(
            lambda xs: bool(set(xs) & self.config.acute_specialties)
        )

        df["outpatient_capable_flag"] = df.apply(self._infer_outpatient_capability, axis=1).astype(int)
        df["inpatient_capable_flag"] = df.apply(self._infer_inpatient_capability, axis=1).astype(int)
        df["dpc_capable_flag"] = df.apply(self._infer_dpc_capability, axis=1).astype(int)
        df["provider_volume_band"] = df.apply(self._assign_volume_band, axis=1)
        df["provider_risk_score"] = self._compute_risk_score(df)
        df["provider_risk_band"] = df["provider_risk_score"].map(self._risk_band)

        df["provider_id"] = [self._synthetic_provider_id(row, i + 1) for i, row in df.iterrows()]
        df["provider_name"] = [self._provider_name(row, i + 1) for i, row in df.iterrows()]
        df["provider_archetype_id"] = df.apply(
            lambda row: "|".join(
                [
                    str(row["provider_type"]),
                    str(row["prefecture"]),
                    str(row["bed_count_band"]),
                    self._specialty_breadth_band(int(row["specialty_count_normalized"])),
                    str(row["provider_volume_band"]),
                ]
            ),
            axis=1,
        )
        df["provider_generation_method"] = generation_method
        return df

    def _synthesize_provider_archetypes(self, source: pd.DataFrame) -> pd.DataFrame:
        """Create de-linked providers from aggregate strata and independent donors."""

        prepared = source.copy().reset_index(drop=True)
        prepared["_provider_type"] = prepared.apply(self._standardize_provider_type, axis=1)
        prepared["_prefecture"] = prepared["Provider_Prefecture"].astype(str).str.strip()
        prepared["_bed_count"] = pd.to_numeric(prepared["Total_Beds"], errors="coerce").fillna(0).round().astype(int).clip(lower=0)
        prepared["_bed_band"] = prepared["_bed_count"].map(self._bed_count_band)
        prepared["_specialties"] = prepared["Specialties"].map(self._extract_normalized_specialties)
        # ``max_providers`` is only a generation-size control.  Avoid signatures
        # from the complete public reference so a small generation sample cannot
        # collide with a source row that happened to be excluded from its donor pool.
        source_signatures = self._source_provider_signatures(self.full_hospital_master)
        pool_indices = self._archetype_pool_indices(prepared)
        cities_by_prefecture = {
            str(prefecture): group["city"].dropna().astype(str).drop_duplicates().tolist()
            for prefecture, group in self.city_reference.groupby("prefecture", sort=False)
        }
        pool_summaries: dict[int, dict[str, object]] = {}
        rows: list[dict[str, object]] = []
        for sequence, base in prepared.iterrows():
            positions = pool_indices[int(sequence)]
            summary_key = id(positions)
            summary = pool_summaries.get(summary_key)
            if summary is None:
                summary = self._summarize_archetype_pool(prepared, positions)
                pool_summaries[summary_key] = summary
            donor_position = int(positions[int(self.rng.integers(0, len(positions)))])
            donor = prepared.iloc[donor_position]
            provider_type = str(base["_provider_type"])
            prefecture = str(base["_prefecture"])
            bed_band = str(base["_bed_band"])
            bed_count = self._jitter_bed_count(summary["bed_counts"], bed_band, int(donor["_bed_count"]))
            city_candidates = cities_by_prefecture.get(prefecture, [])
            city = self._sample_city(
                prefecture,
                str(donor.get("Provider_City", "")),
                candidates=city_candidates,
            )
            specialties = self._sample_specialty_summary(summary, provider_type, bed_count)
            # The source name is intentionally removed.  Resolve the type that
            # will survive the later working-frame standardization before
            # checking public-source signatures; otherwise a named high-bed
            # clinic can be checked as a clinic and then released as a hospital.
            released_provider_type = self._standardize_provider_type(
                pd.Series(
                    {
                        "Provider_Name": "",
                        "Provider_Type": provider_type,
                        "Total_Beds": bed_count,
                    }
                )
            )
            city, bed_count, specialties = self._avoid_exact_source_signature(
                released_provider_type,
                prefecture,
                city,
                bed_count,
                specialties,
                bed_band,
                source_signatures,
                city_candidates=city_candidates,
            )
            rows.append(
                {
                    "Provider_ID": f"ARCHETYPE_SOURCE_{sequence + 1:06d}",
                    "Provider_Name": "",
                    "Provider_Type": released_provider_type,
                    "Provider_Prefecture": prefecture,
                    "Provider_City": city,
                    "Specialties": "|".join(specialties),
                    "Total_Beds": bed_count,
                    "Open_Days_Count": self._sample_open_days_values(summary["open_days"], provider_type),
                    "Provider_Claim_Volume_Band": "",
                }
            )
        return pd.DataFrame(rows)

    def _source_provider_signatures(
        self,
        reference: pd.DataFrame,
    ) -> set[tuple[str, str, str, int, int]]:
        """Return release-relevant signatures for the full public reference."""

        signatures: set[tuple[str, str, str, int, int]] = set()
        for _, row in reference.iterrows():
            signature_prefix = (
                self._standardize_provider_type(row),
                str(row.get("Provider_Prefecture", "")).strip(),
                str(row.get("Provider_City", "")).strip(),
                max(self._safe_int(row.get("Total_Beds", 0)), 0),
            )
            # Treat both raw department breadth and released normalized breadth
            # as observable.  Japanese department labels can collapse into one
            # normalized specialty, while the hard gate uses the raw count.
            signatures.add(
                (
                    *signature_prefix,
                    len(self._extract_normalized_specialties(row.get("Specialties", ""))),
                )
            )
            signatures.add(
                (*signature_prefix, self._source_specialty_count(row.get("Specialties", "")))
            )
        return signatures

    def _avoid_exact_source_signature(
        self,
        provider_type: str,
        prefecture: str,
        city: str,
        bed_count: int,
        specialties: list[str],
        bed_band: str,
        source_signatures: set[tuple[str, str, str, int, int]],
        city_candidates: list[str] | None = None,
    ) -> tuple[str, int, list[str]]:
        signature = (provider_type, prefecture, city, int(bed_count), len(specialties))
        if signature not in source_signatures:
            return city, bed_count, specialties
        candidates = city_candidates
        if candidates is None:
            candidates = self.city_reference.loc[
                self.city_reference["prefecture"].astype(str) == str(prefecture), "city"
            ].dropna().astype(str).drop_duplicates().tolist()
        for candidate_city in candidates:
            candidate = (provider_type, prefecture, candidate_city, int(bed_count), len(specialties))
            if candidate not in source_signatures:
                return candidate_city, bed_count, specialties
        lower, upper = self._bed_band_bounds(bed_band)
        for candidate_bed in [int(bed_count) + 1, int(bed_count) - 1]:
            if lower <= candidate_bed <= upper:
                candidate = (provider_type, prefecture, city, candidate_bed, len(specialties))
                if candidate not in source_signatures:
                    return city, candidate_bed, specialties
        altered = list(specialties)
        if len(altered) > 1:
            altered = altered[:-1]
        elif "general_medicine" not in altered:
            altered.append("general_medicine")
        else:
            altered.append("other_specialty")
        altered = list(dict.fromkeys(altered))
        altered_signature = (provider_type, prefecture, city, int(bed_count), len(altered))
        if altered_signature not in source_signatures:
            return city, bed_count, altered

        # A zero-bed clinic stratum can have neither a bed perturbation nor a
        # spare municipality, and the source may contain both adjacent specialty
        # counts.  Fall back to an explicitly generalized synthetic geography so
        # the no-exact-linkage postcondition remains unconditional.
        suffix = 1
        generalized_city = f"{prefecture}内（合成地域）"
        while (
            provider_type,
            prefecture,
            generalized_city,
            int(bed_count),
            len(altered),
        ) in source_signatures:
            suffix += 1
            generalized_city = f"{prefecture}内（合成地域{suffix}）"
        return generalized_city, bed_count, altered

    def _archetype_pool_indices(self, prepared: pd.DataFrame) -> dict[int, np.ndarray]:
        """Resolve donor pools once instead of rescanning the source for every row."""

        exact = prepared.groupby(
            ["_provider_type", "_prefecture", "_bed_band"],
            sort=False,
            dropna=False,
        ).indices
        type_band = prepared.groupby(
            ["_provider_type", "_bed_band"],
            sort=False,
            dropna=False,
        ).indices
        provider_type = prepared.groupby("_provider_type", sort=False, dropna=False).indices
        minimum = max(int(self.config.minimum_archetype_pool_size), 1)
        result: dict[int, np.ndarray] = {}
        all_rows = np.arange(len(prepared), dtype=int)
        for index, row in prepared.iterrows():
            candidates = [
                exact.get((row["_provider_type"], row["_prefecture"], row["_bed_band"])),
                type_band.get((row["_provider_type"], row["_bed_band"])),
                provider_type.get(row["_provider_type"]),
            ]
            selected = next(
                (np.asarray(values, dtype=int) for values in candidates if values is not None and len(values) >= minimum),
                None,
            )
            if selected is None:
                selected = next(
                    (np.asarray(values, dtype=int) for values in reversed(candidates) if values is not None and len(values)),
                    all_rows,
                )
            result[int(index)] = selected
        return result

    @staticmethod
    def _summarize_archetype_pool(
        prepared: pd.DataFrame,
        positions: np.ndarray,
    ) -> dict[str, object]:
        """Cache reusable donor-pool arrays for large provider masters."""

        pool = prepared.iloc[positions]
        specialty_sets = [
            tuple(str(value) for value in values)
            for values in pool["_specialties"]
            if isinstance(values, list) and values
        ]
        flattened = [specialty for values in specialty_sets for specialty in values]
        if flattened:
            frequency = pd.Series(flattened).value_counts()
            specialty_values = frequency.index.to_numpy(dtype=object)
            specialty_probabilities = frequency.to_numpy(dtype=float)
            specialty_probabilities /= specialty_probabilities.sum()
        else:
            specialty_values = np.asarray(["general_medicine"], dtype=object)
            specialty_probabilities = np.asarray([1.0], dtype=float)
        open_days = pd.to_numeric(
            pool.get("Open_Days_Count", pd.Series(dtype=float)), errors="coerce"
        ).dropna().clip(0, 7).to_numpy(dtype=int)
        return {
            "bed_counts": pool["_bed_count"].to_numpy(dtype=int),
            "specialty_sets": specialty_sets or [("general_medicine",)],
            "specialty_values": specialty_values,
            "specialty_probabilities": specialty_probabilities,
            "specialty_counts": np.asarray([len(values) for values in specialty_sets] or [1], dtype=int),
            "open_days": open_days,
        }

    def _archetype_pool(self, prepared: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
        masks = [
            (prepared["_provider_type"] == base["_provider_type"])
            & (prepared["_prefecture"] == base["_prefecture"])
            & (prepared["_bed_band"] == base["_bed_band"]),
            (prepared["_provider_type"] == base["_provider_type"])
            & (prepared["_bed_band"] == base["_bed_band"]),
            prepared["_provider_type"] == base["_provider_type"],
        ]
        minimum = max(int(self.config.minimum_archetype_pool_size), 1)
        for mask in masks:
            pool = prepared.loc[mask]
            if len(pool) >= minimum:
                return pool
        fallback = prepared.loc[masks[-1]]
        return fallback if not fallback.empty else prepared

    def _jitter_bed_count(self, values: object, band: str, donor_value: int) -> int:
        numeric = np.asarray(values, dtype=float).reshape(-1)
        numeric = numeric[np.isfinite(numeric)].astype(int)
        sampled = int(numeric[int(self.rng.integers(0, len(numeric)))]) if len(numeric) else int(donor_value)
        spread = max(int(round(max(sampled, 10) * float(self.config.bed_count_jitter_fraction))), 1)
        jittered = sampled + int(self.rng.integers(-spread, spread + 1))
        lower, upper = self._bed_band_bounds(band)
        jittered = min(max(jittered, lower), upper)
        if jittered == donor_value and lower < upper:
            jittered = jittered + 1 if jittered < upper else jittered - 1
        return max(int(jittered), 0)

    def _sample_city(
        self,
        prefecture: str,
        donor_city: str,
        *,
        candidates: list[str] | None = None,
    ) -> str:
        cities = candidates
        if cities is None:
            cities = self.city_reference.loc[
                self.city_reference["prefecture"].astype(str) == str(prefecture), "city"
            ].dropna().astype(str).drop_duplicates().tolist()
        if not cities:
            return str(donor_city)
        candidates = [city for city in cities if city != str(donor_city)] or cities
        return str(candidates[int(self.rng.integers(0, len(candidates)))])

    def _sample_specialty_set(self, pool: pd.DataFrame, provider_type: str, bed_count: int) -> list[str]:
        specialty_sets = [list(values) for values in pool["_specialties"] if isinstance(values, list) and values]
        flattened = [specialty for values in specialty_sets for specialty in values]
        if not flattened:
            return ["general_medicine"]
        frequency = pd.Series(flattened).value_counts()
        counts = [len(values) for values in specialty_sets] or [1]
        target_count = int(counts[int(self.rng.integers(0, len(counts)))])
        if provider_type == "clinic":
            target_count = min(target_count, 4)
        elif bed_count >= 200:
            target_count = max(target_count, 3)
        target_count = min(max(target_count, 1), len(frequency))
        probabilities = frequency.to_numpy(dtype=float)
        probabilities /= probabilities.sum()
        selected = self.rng.choice(
            frequency.index.to_numpy(dtype=object),
            size=target_count,
            replace=False,
            p=probabilities,
        ).tolist()
        if self.rng.random() >= float(self.config.specialty_resample_probability):
            selected = list(specialty_sets[int(self.rng.integers(0, len(specialty_sets)))])
        return list(dict.fromkeys(str(value) for value in selected)) or ["general_medicine"]

    def _sample_specialty_summary(
        self,
        summary: dict[str, object],
        provider_type: str,
        bed_count: int,
    ) -> list[str]:
        specialty_sets = summary["specialty_sets"]
        values = np.asarray(summary["specialty_values"], dtype=object)
        probabilities = np.asarray(summary["specialty_probabilities"], dtype=float)
        counts = np.asarray(summary["specialty_counts"], dtype=int)
        target_count = int(counts[int(self.rng.integers(0, len(counts)))])
        if provider_type == "clinic":
            target_count = min(target_count, 4)
        elif bed_count >= 200:
            target_count = max(target_count, 3)
        target_count = min(max(target_count, 1), len(values))
        selected = self.rng.choice(
            values,
            size=target_count,
            replace=False,
            p=probabilities,
        ).tolist()
        if self.rng.random() >= float(self.config.specialty_resample_probability):
            donor_set = specialty_sets[int(self.rng.integers(0, len(specialty_sets)))]
            selected = list(donor_set)
        return list(dict.fromkeys(str(value) for value in selected)) or ["general_medicine"]

    def _sample_open_days(self, pool: pd.DataFrame, provider_type: str) -> int:
        if "Open_Days_Count" not in pool.columns:
            return 6 if provider_type == "clinic" else 7
        values = pd.to_numeric(pool["Open_Days_Count"], errors="coerce").dropna().clip(0, 7).astype(int)
        if values.empty:
            return 6 if provider_type == "clinic" else 7
        return int(values.iloc[int(self.rng.integers(0, len(values)))])

    def _sample_open_days_values(self, values: object, provider_type: str) -> int:
        numeric = np.asarray(values, dtype=int).reshape(-1)
        if not len(numeric):
            return 6 if provider_type == "clinic" else 7
        return int(numeric[int(self.rng.integers(0, len(numeric)))])

    @staticmethod
    def _bed_band_bounds(band: str) -> tuple[int, int]:
        return {
            "0": (0, 0),
            "1-19": (1, 19),
            "20-99": (20, 99),
            "100-199": (100, 199),
            "200-499": (200, 499),
            "500+": (500, 999),
        }.get(str(band), (0, 999))

    @staticmethod
    def _specialty_breadth_band(count: int) -> str:
        if count <= 1:
            return "single"
        if count <= 4:
            return "limited"
        if count <= 9:
            return "broad"
        return "tertiary"

    def _build_provider_specialties(self, working: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for _, row in working.iterrows():
            provider_id = row["provider_id"]
            specialties = row["normalized_specialties"]
            if not specialties:
                specialties = ["general_medicine"]
            for rank, specialty in enumerate(specialties, start=1):
                rows.append(
                    {
                        "provider_id": provider_id,
                        "specialty": specialty,
                        "specialty_rank": rank,
                    }
                )
        out = pd.DataFrame(rows, columns=self.PROVIDER_SPECIALTY_COLUMNS)
        out = out.drop_duplicates(subset=["provider_id", "specialty"], keep="first")
        out["specialty_rank"] = out.groupby("provider_id").cumcount() + 1
        return out[self.PROVIDER_SPECIALTY_COLUMNS].reset_index(drop=True)

    def _load_hospital_master(self) -> pd.DataFrame:
        df = pd.read_csv(self.mhlw_hospital_master_csv, dtype={"Provider_ID": "string"})
        missing = self.REQUIRED_HOSPITAL_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Hospital master is missing required column(s): {sorted(missing)}")
        df = df.dropna(subset=["Provider_ID", "Provider_Name", "Provider_Prefecture", "Provider_City"])
        df["Provider_ID"] = df["Provider_ID"].astype(str).str.strip()
        df = df.drop_duplicates(subset=["Provider_ID"], keep="first").reset_index(drop=True)
        return df

    def _sample_hospital_master(self, full_reference: pd.DataFrame) -> pd.DataFrame:
        """Return the configured generation sample without narrowing linkage scope."""

        df = full_reference.copy(deep=True)
        if self.config.max_providers is not None and len(df) > int(self.config.max_providers):
            dpc_like = df[pd.to_numeric(df.get("Total_Beds", 0), errors="coerce").fillna(0) >= self.config.dpc_min_beds_possible]
            sampled = df.sample(n=int(self.config.max_providers), random_state=self.config.random_seed)
            if not dpc_like.empty:
                sampled = pd.concat(
                    [
                        dpc_like.head(min(len(dpc_like), max(5, int(self.config.max_providers) // 10))),
                        sampled,
                    ],
                    ignore_index=True,
                ).drop_duplicates(subset=["Provider_ID"], keep="first").head(int(self.config.max_providers))
            df = sampled.sort_values("Provider_ID").reset_index(drop=True)
        return df

    def _load_city_reference(self) -> pd.DataFrame:
        df = pd.read_csv(self.city_population_csv)
        required_options = [
            {"Prefecture_Ja", "City_Ja"},
            {"prefecture", "city"},
            {"Provider_Prefecture", "Provider_City"},
        ]
        if not any(cols.issubset(df.columns) for cols in required_options):
            raise ValueError(
                "City population CSV must contain either Prefecture_Ja/City_Ja, "
                "prefecture/city, or Provider_Prefecture/Provider_City."
            )
        if {"Prefecture_Ja", "City_Ja"}.issubset(df.columns):
            out = df[["Prefecture_Ja", "City_Ja"]].rename(
                columns={"Prefecture_Ja": "prefecture", "City_Ja": "city"}
            )
        elif {"prefecture", "city"}.issubset(df.columns):
            out = df[["prefecture", "city"]].copy()
        else:
            out = df[["Provider_Prefecture", "Provider_City"]].rename(
                columns={"Provider_Prefecture": "prefecture", "Provider_City": "city"}
            )
        out["prefecture"] = out["prefecture"].astype(str).str.strip()
        out["city"] = out["city"].astype(str).str.strip()
        return out.drop_duplicates().reset_index(drop=True)

    def _validate_dpc_reference_available(self) -> bool:
        if self.dpc_dir is None:
            return False
        expected_any = [
            "11_dpc_points_table.csv",
            "02_classification_names.csv",
            "04_icd_mapping.csv",
        ]
        return any((self.dpc_dir / name).exists() for name in expected_any)

    def _standardize_provider_type(self, row: pd.Series) -> str:
        name = str(row.get("Provider_Name", ""))
        total_beds = self._safe_int(row.get("Total_Beds", 0))
        raw_type = str(row.get("Provider_Type", "")).strip().lower()

        # Japanese legal distinction is normally hospital >=20 beds, clinic <=19 beds.
        if "クリニック" in name or "診療所" in name:
            return "clinic"
        if "病院" in name or total_beds >= 20:
            return "hospital"
        if raw_type in {"clinic", "2", "診療所"}:
            return "clinic"
        return "hospital" if raw_type in {"hospital", "1", "病院"} else "clinic"

    def _extract_normalized_specialties(self, specialties: object) -> list[str]:
        """Map every listed Japanese department into normalized specialty groups.

        Important: this does not choose a primary specialty. It preserves the first
        appearance of each normalized specialty group from the source string, preventing
        a priority-list specialty from dominating all multi-specialty hospitals.
        """
        raw = str(specialties or "").strip()
        if not raw or raw.lower() in {"nan", "none"}:
            return ["general_medicine"]

        # Hospital master uses pipes, but this also tolerates Japanese commas and slashes.
        for sep in ["，", ",", "、", "/", "／", ";", "；"]:
            raw = raw.replace(sep, "|")
        departments = [x.strip() for x in raw.split("|") if x.strip()]

        normalized: list[str] = []
        seen: set[str] = set()
        canonical_specialties = {mapped for _, mapped in self.SPECIALTY_PATTERNS}
        canonical_specialties.update(
            {
                "general_medicine",
                "other_specialty",
                *self.config.higher_structural_risk_specialties,
                *self.config.acute_specialties,
            }
        )
        for department in departments:
            # Archetype synthesis already emits normalized specialty tokens.  Keep
            # those tokens intact when the working frame is standardized a second
            # time instead of collapsing every English token to other_specialty.
            mapped = department if department in canonical_specialties else self._map_single_specialty(department)
            if mapped not in seen:
                normalized.append(mapped)
                seen.add(mapped)

        return normalized or ["general_medicine"]

    @staticmethod
    def _source_specialty_count(specialties: object) -> int:
        """Count raw source departments using the linkage diagnostic convention."""
        raw = str(specialties or "").strip()
        if not raw or raw.lower() in {"nan", "none"}:
            return 1
        for separator in ["，", ",", "、", "/", "／", ";", "；"]:
            raw = raw.replace(separator, "|")
        return max(len({value.strip() for value in raw.split("|") if value.strip()}), 1)

    def _map_single_specialty(self, department: str) -> str:
        text = str(department or "").strip()
        if not text:
            return "general_medicine"
        if text.startswith("その他"):
            if "内科" in text:
                return "internal_medicine"
            if "外科" in text:
                return "general_surgery"
            return "other_specialty"
        for keyword, mapped in self.SPECIALTY_PATTERNS:
            if keyword in text:
                return mapped
        return "other_specialty"

    def _infer_outpatient_capability(self, row: pd.Series) -> bool:
        open_days = self._safe_int(row.get("Open_Days_Count", 0))
        return open_days > 0 or self._standardize_provider_type(row) in {"hospital", "clinic"}

    def _infer_inpatient_capability(self, row: pd.Series) -> bool:
        provider_type = row.get("provider_type") or self._standardize_provider_type(row)
        beds = self._safe_int(row.get("bed_count", row.get("Total_Beds", 0)))
        return provider_type == "hospital" and beds >= 20

    def _infer_dpc_capability(self, row: pd.Series) -> bool:
        # Important: DPC sheets do not identify DPC-designated hospitals.
        # This remains a conservative proxy based on beds and specialty breadth.
        if not self.dpc_available:
            return False
        if not self._infer_inpatient_capability(row):
            return False
        beds = self._safe_int(row.get("bed_count", row.get("Total_Beds", 0)))
        specialty_count = self._safe_int(row.get("specialty_count_normalized", row.get("Specialty_Count", 0)))
        has_acute_specialty = bool(row.get("has_acute_specialty", False))

        if beds >= self.config.dpc_min_beds_strong:
            return True
        if (
                beds >= self.config.dpc_min_beds_possible
                and has_acute_specialty
                and specialty_count >= self.config.dpc_min_specialty_count_possible
        ):
            return True
        return False

    def _assign_volume_band(self, row: pd.Series) -> str:
        existing = str(row.get("Provider_Claim_Volume_Band", "")).strip().lower()
        mapping = {
            "very_high": "VERY_HIGH",
            "very high": "VERY_HIGH",
            "high": "HIGH",
            "medium": "MEDIUM",
            "low": "LOW",
        }
        if existing in mapping:
            return mapping[existing]

        beds = self._safe_int(row.get("bed_count", row.get("Total_Beds", 0)))
        specialty_count = self._safe_int(row.get("specialty_count_normalized", row.get("Specialty_Count", 0)))
        if beds >= 500 or specialty_count >= 25:
            return "VERY_HIGH"
        if beds >= 200 or specialty_count >= 12:
            return "HIGH"
        if beds >= 20 or specialty_count >= 3:
            return "MEDIUM"
        return "LOW"

    def _compute_risk_score(self, df: pd.DataFrame) -> pd.Series:
        beds = df["bed_count"].astype(float)
        bed_score = np.log1p(beds) / np.log1p(max(float(beds.max()), 1.0))

        volume_score = df["provider_volume_band"].map(
            {"LOW": 0.15, "MEDIUM": 0.40, "HIGH": 0.70, "VERY_HIGH": 0.90}
        ).fillna(0.35)

        max_specialties = max(float(df["specialty_count_normalized"].max()), 1.0)
        specialty_breadth_score = np.log1p(df["specialty_count_normalized"].astype(float)) / np.log1p(max_specialties)
        high_structural_specialty_score = df["has_high_structural_risk_specialty"].astype(float)
        dpc_score = df["dpc_capable_flag"].astype(float)
        inpatient_score = df["inpatient_capable_flag"].astype(float)
        outpatient_score = df["outpatient_capable_flag"].astype(float) * 0.20

        raw = (
                0.28 * bed_score
                + 0.28 * volume_score
                + 0.13 * specialty_breadth_score
                + 0.09 * high_structural_specialty_score
                + 0.12 * dpc_score
                + 0.07 * inpatient_score
                + 0.03 * outpatient_score
        )
        noise = self.rng.normal(0, self.config.risk_noise_std, size=len(df))
        score = np.clip(raw + noise, 0.0, 1.0)
        return pd.Series(np.round(score, 4), index=df.index)

    def _risk_band(self, score: float) -> str:
        if score >= self.config.risk_high_threshold:
            return "HIGH"
        if score >= self.config.risk_low_threshold:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _bed_count_band(beds: int) -> str:
        beds = int(beds)
        if beds <= 0:
            return "0"
        if beds <= 19:
            return "1-19"
        if beds <= 99:
            return "20-99"
        if beds <= 199:
            return "100-199"
        if beds <= 499:
            return "200-499"
        return "500+"

    def _synthetic_provider_id(self, row: pd.Series, sequence_number: int) -> str:
        if self.config.use_real_provider_ids:
            return str(row["Provider_ID"])
        prefix = (
            self.config.synthetic_provider_prefix_clinic
            if row["provider_type"] == "clinic"
            else self.config.synthetic_provider_prefix_hospital
        )
        return f"{prefix}{sequence_number:06d}"

    def _provider_name(self, row: pd.Series, sequence_number: int) -> str:
        if self.config.use_real_provider_names:
            return str(row["Provider_Name"])
        prefix = (
            self.config.synthetic_name_prefix_clinic
            if row["provider_type"] == "clinic"
            else self.config.synthetic_name_prefix_hospital
        )
        return f"{prefix}_{sequence_number:06d}"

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

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _deduplicate_provider_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        if not df["provider_id"].duplicated().any():
            return df
        df = df.copy()
        duplicated = df["provider_id"].duplicated(keep=False)
        for n, idx in enumerate(df.index[duplicated], start=1):
            df.loc[idx, "provider_id"] = f"{df.loc[idx, 'provider_id']}_{n}"
        return df

    def _validate_provider_output(self, df: pd.DataFrame) -> None:
        missing_columns = [c for c in self.PROVIDER_COLUMNS if c not in df.columns]
        if missing_columns:
            raise ValueError(f"providers.csv output is missing column(s): {missing_columns}")
        if "specialty" in df.columns:
            raise ValueError("providers.csv should not contain specialty; use provider_specialties.csv.")
        if df.empty:
            raise ValueError("Provider output is empty.")
        if df["provider_id"].duplicated().any():
            raise ValueError("provider_id must be unique.")
        if df[self.PROVIDER_COLUMNS].isna().any().any():
            null_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Provider output contains null values in: {null_cols}")
        if not df["provider_type"].isin(["hospital", "clinic"]).all():
            raise ValueError("provider_type must be hospital or clinic.")
        if not df["provider_risk_score"].between(0, 1).all():
            raise ValueError("provider_risk_score must be between 0 and 1.")
        if not df["provider_risk_band"].isin({"LOW", "MEDIUM", "HIGH"}).all():
            raise ValueError("provider_risk_band must be LOW, MEDIUM, or HIGH.")
        if not df["provider_volume_band"].isin({"LOW", "MEDIUM", "HIGH", "VERY_HIGH"}).all():
            raise ValueError("provider_volume_band must be LOW, MEDIUM, HIGH, or VERY_HIGH.")

        if not self.config.allow_city_not_in_population_reference:
            valid_pairs = set(map(tuple, self.city_reference[["prefecture", "city"]].to_numpy()))
            output_pairs = set(map(tuple, df[["prefecture", "city"]].to_numpy()))
            invalid_pairs = output_pairs - valid_pairs
            if invalid_pairs:
                sample = sorted(invalid_pairs)[:10]
                raise ValueError(f"Some provider prefecture/city pairs are absent from city reference: {sample}")

    def _validate_provider_specialties(self, df: pd.DataFrame, providers: pd.DataFrame) -> None:
        missing_columns = [c for c in self.PROVIDER_SPECIALTY_COLUMNS if c not in df.columns]
        if missing_columns:
            raise ValueError(f"provider_specialties.csv output is missing column(s): {missing_columns}")
        if df.empty:
            raise ValueError("Provider specialties output is empty.")
        if df[self.PROVIDER_SPECIALTY_COLUMNS].isna().any().any():
            null_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Provider specialties output contains null values in: {null_cols}")
        if df.duplicated(subset=["provider_id", "specialty"]).any():
            raise ValueError("Each provider_id/specialty pair must be unique.")
        provider_ids = set(providers["provider_id"])
        specialty_provider_ids = set(df["provider_id"])
        if not specialty_provider_ids.issubset(provider_ids):
            raise ValueError("provider_specialties.csv contains provider_id values absent from providers.csv.")
        missing_provider_specialties = provider_ids - specialty_provider_ids
        if missing_provider_specialties:
            sample = sorted(missing_provider_specialties)[:10]
            raise ValueError(f"Some providers have no specialty rows: {sample}")
        min_ranks = df.groupby("provider_id")["specialty_rank"].min()
        if not (min_ranks == 1).all():
            raise ValueError("specialty_rank must start from 1 for every provider.")

    def _validate_no_exact_source_signatures(
        self,
        providers: pd.DataFrame,
        provider_specialties: pd.DataFrame,
    ) -> None:
        """Fail closed if release-safe synthesis reproduces a public signature."""

        from japan_claims_anti_fraud.validation.privacy_validation import (
            provider_source_exact_match_count,
        )

        exact_count = provider_source_exact_match_count(
            providers,
            self.full_hospital_master,
            provider_specialties=provider_specialties,
        )
        if exact_count:
            raise ValueError(
                "Release-safe provider synthesis produced "
                f"{exact_count} exact public-source signature match(es)."
            )


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    DPC_DIR = DATA_DIR / "dpc_sheets"
    OUTPUT_DIR = DATA_DIR / "synthetic"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generator = ProviderGenerator(
        mhlw_hospital_master_csv=DATA_DIR / "mhlw_hospital_master.csv",
        city_population_csv=DATA_DIR / "japan_city_population_2020_ja.csv",
        dpc_dir=DPC_DIR,
        medical_action_master_csv=DATA_DIR / "medical_action_master.csv",
        config=ProviderGeneratorConfig(random_seed=42),
    )

    providers, provider_specialties = generator.generate_to_csv(
        providers_csv=OUTPUT_DIR / "providers.csv",
        provider_specialties_csv=OUTPUT_DIR / "provider_specialties.csv",
    )

    print(providers.head())
    print(provider_specialties.head())
    print(f"Generated {len(providers):,} providers")
    print(f"Generated {len(provider_specialties):,} provider-specialty rows")
    print(f"Saved providers to: {OUTPUT_DIR / 'providers.csv'}")
    print(f"Saved provider specialties to: {OUTPUT_DIR / 'provider_specialties.csv'}")
