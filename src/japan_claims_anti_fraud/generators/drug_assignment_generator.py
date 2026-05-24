"""
DrugAssignmentGenerator
=======================

Creates claim_drugs.csv and adds drug points/costs to claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.validation.clinical_plausibility import (
    diagnosis_drug_compatible,
    load_clinical_rule_files,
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
    ]

    def __init__(
        self,
        claims_csv: str | Path,
        claim_diagnoses_csv: str | Path,
        drug_master_csv: str | Path,
        config: Optional[DrugAssignmentConfig] = None,
    ) -> None:
        self.claims_csv = Path(claims_csv)
        self.claim_diagnoses_csv = Path(claim_diagnoses_csv)
        self.drug_master_csv = Path(drug_master_csv)
        self.config = config or DrugAssignmentConfig()
        self.rng = np.random.default_rng(self.config.random_seed)
        self._assert_files_exist([self.claims_csv, self.claim_diagnoses_csv, self.drug_master_csv])
        self.claims = self._load_claims()
        self.primary_diagnoses = self._load_primary_diagnoses()
        self.catalog = self._build_drug_catalog()
        self.clinical_rules = load_clinical_rule_files()

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        ctx = self.claims.merge(self.primary_diagnoses, on="claim_id", how="left")
        if ctx[["icd10_code", "is_chronic"]].isna().any().any():
            raise ValueError("Every claim must have a primary diagnosis before drug assignment.")

        rows: list[tuple[object, ...]] = []
        seq = 1
        for claim in ctx.itertuples(index=False):
            drug_class, fallback_reason = self._drug_class_for_claim(claim)
            if drug_class is None:
                continue
            drug = self.catalog[drug_class]
            rows.append(self._drug_tuple(seq, claim, drug_class, drug, fallback_reason))
            seq += 1

        drugs = pd.DataFrame.from_records(rows, columns=self.CLAIM_DRUG_COLUMNS)
        updated_claims = self._apply_claim_totals(self.claims, drugs)
        self._validate_outputs(updated_claims, drugs)
        return updated_claims, drugs

    def generate_to_csv(self, updated_claims_csv: str | Path, claim_drugs_csv: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        updated_claims_csv = Path(updated_claims_csv)
        claim_drugs_csv = Path(claim_drugs_csv)
        updated_claims_csv.parent.mkdir(parents=True, exist_ok=True)
        claim_drugs_csv.parent.mkdir(parents=True, exist_ok=True)
        updated_claims, drugs = self.generate()
        updated_claims.to_csv(updated_claims_csv, index=False, encoding="utf-8-sig")
        drugs.to_csv(claim_drugs_csv, index=False, encoding="utf-8-sig")
        return updated_claims, drugs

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
            row = candidates.iloc[min(len(candidates) // 3, len(candidates) - 1)]
            catalog[drug_class] = {
                "code": str(row["drug_code"]),
                "name_ja": str(row["drug_name_ja"]),
                "name_en": drug_class.replace("_", " ").title(),
                "unit": str(row["unit_name_ja"]),
                "unit_price_yen": float(row["unit_price_numeric"]),
                "points_per_unit": round(max(float(row["unit_price_numeric"]) / self.config.cost_yen_per_point, 0.1), 2),
            }
        _DRUG_CATALOG_CACHE[cache_key] = {key: value.copy() for key, value in catalog.items()}
        return catalog

    def _drug_class_for_claim(self, claim: object) -> tuple[Optional[str], str]:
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
        if self.rng.random() >= p:
            return None, "none"
        if self._drug_class_compatible(icd10, drug_class):
            return drug_class, "none"
        replacement = self._compatible_drug_class_for_icd(icd10)
        return (replacement, "diagnosis_drug_compatibility_repair") if replacement else (None, "no_compatible_drug_class")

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

    def _drug_tuple(self, seq: int, claim: object, drug_class: str, drug: dict[str, object], fallback_reason: str = "none") -> tuple[object, ...]:
        chronic = int(claim.is_chronic) == 1
        if chronic or str(claim.claim_type) == "followup":
            days_supply = int(self.rng.choice([14, 28, 30, 56], p=[0.18, 0.42, 0.30, 0.10]))
        elif drug_class == "antibiotic":
            days_supply = int(self.rng.choice([3, 5, 7, 10], p=[0.20, 0.35, 0.35, 0.10]))
        else:
            days_supply = int(self.rng.choice([5, 7, 14, 28], p=[0.30, 0.35, 0.25, 0.10]))
        daily_units = 1 if drug_class in {"respiratory", "urology"} else int(self.rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
        quantity = int(max(1, days_supply * daily_units))
        points_per_unit = float(drug["points_per_unit"])
        total_points = round(quantity * points_per_unit, 2)
        route = "inhaled" if drug_class == "respiratory" else "oral"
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
