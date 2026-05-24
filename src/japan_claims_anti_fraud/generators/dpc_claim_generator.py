"""
DPCClaimGenerator
=================

Creates claim_dpc.csv for inpatient DPC claims and adds DPC points to claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DPCClaimConfig:
    dpc_id_prefix: str = "DPC"
    coefficient: float = 1.0
    cost_yen_per_point: int = 10


class DPCClaimGenerator:
    REQUIRED_CLAIM_COLUMNS = {
        "claim_id", "episode_id", "patient_id", "provider_id", "claim_type", "care_setting",
        "primary_diagnosis_code", "total_points", "total_cost_yen",
    }
    REQUIRED_DIAGNOSIS_COLUMNS = {"claim_id", "diagnosis_code", "icd10_code", "diagnosis_role"}
    REQUIRED_EPISODE_COLUMNS = {"episode_id", "episode_start_date", "episode_end_date"}
    CLAIM_DPC_COLUMNS = [
        "claim_dpc_id", "claim_id", "patient_id", "provider_id", "dpc_code",
        "mdc_code", "mdc_name", "classification_code", "primary_diagnosis_code",
        "admission_date", "discharge_date", "length_of_stay", "dpc_period",
        "base_points", "coefficient", "total_dpc_points", "surgery_flag",
        "procedure_1_flag", "procedure_2_flag", "comorbidity_flag", "severity_flag",
        "dpc_code_family", "hospital_coefficient", "valid_dpc_points_table_row",
        "dpc_mdc_compatible_flag", "dpc_mapping_source", "dpc_mapping_confidence",
    ]

    def __init__(
        self,
        claims_csv: str | Path,
        episodes_csv: str | Path,
        claim_diagnoses_csv: str | Path,
        claim_procedures_csv: str | Path,
        dpc_dir: str | Path,
        config: Optional[DPCClaimConfig] = None,
    ) -> None:
        self.claims_csv = Path(claims_csv)
        self.episodes_csv = Path(episodes_csv)
        self.claim_diagnoses_csv = Path(claim_diagnoses_csv)
        self.claim_procedures_csv = Path(claim_procedures_csv)
        self.dpc_dir = Path(dpc_dir)
        self.config = config or DPCClaimConfig()
        self._assert_files_exist(
            [
                self.claims_csv,
                self.episodes_csv,
                self.claim_diagnoses_csv,
                self.claim_procedures_csv,
                self.dpc_dir / "01_mdc_names.csv",
                self.dpc_dir / "02_classification_names.csv",
                self.dpc_dir / "04_icd_mapping.csv",
                self.dpc_dir / "11_dpc_points_table.csv",
                self.dpc_dir / "12_conversion_table.csv",
            ]
        )
        self.claims = self._load_claims()
        self.episodes = self._load_episodes()
        self.primary_diagnoses = self._load_primary_diagnoses()
        self.secondary_counts = self._load_secondary_counts()
        self.procedure_flags = self._load_procedure_flags()
        self.icd_mapping = self._load_icd_mapping()
        self.mdc_names = self._load_mdc_names()
        self.dpc_candidates = self._load_dpc_candidates()

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        dpc_claims = self.claims[(self.claims["claim_type"] == "dpc") & (self.claims["care_setting"] == "inpatient")].copy()
        ctx = (
            dpc_claims.merge(self.primary_diagnoses, on="claim_id", how="left")
            .merge(self.episodes, on="episode_id", how="left")
            .merge(self.procedure_flags, on="claim_id", how="left")
            .merge(self.secondary_counts, on="claim_id", how="left")
        )
        for col in ["has_surgery", "has_test", "secondary_count"]:
            ctx[col] = pd.to_numeric(ctx[col], errors="coerce").fillna(0).astype(int)
        if ctx[["diagnosis_code", "icd10_code", "episode_start_date", "episode_end_date"]].isna().any().any():
            raise ValueError("DPC claims require primary diagnosis and episode date context.")

        rows: list[tuple[object, ...]] = []
        skipped_claim_ids: set[str] = set()
        for seq, claim in enumerate(ctx.itertuples(index=False), start=1):
            row = self._dpc_tuple(seq, claim)
            if row is None:
                skipped_claim_ids.add(str(claim.claim_id))
                continue
            rows.append(row)

        claim_dpc = pd.DataFrame.from_records(rows, columns=self.CLAIM_DPC_COLUMNS)
        updated_claims = self.claims.copy()
        if skipped_claim_ids:
            skipped_mask = updated_claims["claim_id"].astype(str).isin(skipped_claim_ids)
            updated_claims.loc[skipped_mask & updated_claims["claim_type"].astype(str).eq("dpc"), "claim_type"] = "inpatient_fee_for_service"
        updated_claims = self._apply_claim_totals(updated_claims, claim_dpc)
        self._validate_outputs(updated_claims, claim_dpc)
        return updated_claims, claim_dpc

    def generate_to_csv(self, updated_claims_csv: str | Path, claim_dpc_csv: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        updated_claims_csv = Path(updated_claims_csv)
        claim_dpc_csv = Path(claim_dpc_csv)
        updated_claims_csv.parent.mkdir(parents=True, exist_ok=True)
        claim_dpc_csv.parent.mkdir(parents=True, exist_ok=True)
        updated_claims, claim_dpc = self.generate()
        updated_claims.to_csv(updated_claims_csv, index=False, encoding="utf-8-sig")
        claim_dpc.to_csv(claim_dpc_csv, index=False, encoding="utf-8-sig")
        return updated_claims, claim_dpc

    def _load_claims(self) -> pd.DataFrame:
        df = pd.read_csv(self.claims_csv, dtype={"claim_id": "string", "episode_id": "string", "patient_id": "string", "provider_id": "string", "primary_diagnosis_code": "string"})
        missing = self.REQUIRED_CLAIM_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claims.csv is missing required column(s): {sorted(missing)}")
        df["total_points"] = pd.to_numeric(df["total_points"], errors="coerce").fillna(0.0)
        df["total_cost_yen"] = pd.to_numeric(df["total_cost_yen"], errors="coerce").fillna(0.0)
        return df.reset_index(drop=True)

    def _load_episodes(self) -> pd.DataFrame:
        df = pd.read_csv(self.episodes_csv, dtype={"episode_id": "string"})
        missing = self.REQUIRED_EPISODE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"episodes.csv is missing required column(s): {sorted(missing)}")
        df = df[["episode_id", "episode_start_date", "episode_end_date"]].copy()
        df["episode_start_date"] = pd.to_datetime(df["episode_start_date"], errors="raise")
        df["episode_end_date"] = pd.to_datetime(df["episode_end_date"], errors="raise")
        return df.drop_duplicates("episode_id")

    def _load_primary_diagnoses(self) -> pd.DataFrame:
        df = pd.read_csv(self.claim_diagnoses_csv, dtype={"claim_id": "string", "diagnosis_code": "string", "icd10_code": "string"})
        missing = self.REQUIRED_DIAGNOSIS_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"claim_diagnoses.csv is missing required column(s): {sorted(missing)}")
        primary = df[df["diagnosis_role"] == "PRIMARY"][["claim_id", "diagnosis_code", "icd10_code"]].copy()
        if primary["claim_id"].duplicated().any():
            raise ValueError("Every DPC claim must have exactly one primary diagnosis.")
        return primary

    def _load_secondary_counts(self) -> pd.DataFrame:
        df = pd.read_csv(self.claim_diagnoses_csv, dtype={"claim_id": "string"}, usecols=["claim_id", "diagnosis_role"])
        counts = df[df["diagnosis_role"] == "SECONDARY"].groupby("claim_id").size().rename("secondary_count")
        return counts.reset_index()

    def _load_procedure_flags(self) -> pd.DataFrame:
        procedures = pd.read_csv(self.claim_procedures_csv, dtype={"claim_id": "string"})
        for col in ["is_surgery", "is_test"]:
            procedures[col] = pd.to_numeric(procedures[col], errors="coerce").fillna(0).astype(int)
        flags = procedures.groupby("claim_id").agg(has_surgery=("is_surgery", "max"), has_test=("is_test", "max")).reset_index()
        return flags

    def _load_icd_mapping(self) -> pd.DataFrame:
        mapping = pd.read_csv(self.dpc_dir / "04_icd_mapping.csv", dtype={"icd_code": "string"})
        mapping = mapping[["mdc_code", "classification_code", "icd_code"]].dropna().copy()
        mapping["normalized_icd"] = mapping["icd_code"].map(self._normalize_icd10)
        mapping["is_wildcard"] = mapping["normalized_icd"].str.contains("$", regex=False)
        mapping["match_code"] = mapping["normalized_icd"].str.replace("$", "", regex=False)
        return mapping

    def _load_mdc_names(self) -> dict[str, str]:
        mdc = pd.read_csv(self.dpc_dir / "01_mdc_names.csv", dtype={"mdc_code": "string"})
        return dict(zip(mdc["mdc_code"].astype(str), mdc["mdc_name_ja"].astype(str)))

    def _load_dpc_candidates(self) -> pd.DataFrame:
        conv = pd.read_csv(self.dpc_dir / "12_conversion_table.csv", dtype={"dpc_code": "string"})
        points = pd.read_csv(self.dpc_dir / "11_dpc_points_table.csv", dtype={"dpc_code": "string"})
        cols = [
            "dpc_code", "mdc_code", "classification_code", "surgery_flag",
            "procedure_1_flag", "procedure_2_flag", "defined_comorbidity_flag",
        ]
        conv = conv[cols].copy()
        point_cols = [
            "dpc_code", "hospital_days_period_1", "hospital_days_period_2", "hospital_days_period_3",
            "points_period_1", "points_period_2", "points_period_3",
        ]
        candidates = conv.merge(points[point_cols], on="dpc_code", how="inner")
        for col in ["points_period_1", "points_period_2", "points_period_3"]:
            candidates[col] = pd.to_numeric(candidates[col], errors="coerce")
        candidates = candidates.dropna(subset=["points_period_1", "points_period_2", "points_period_3"])
        candidates = candidates[(candidates[["points_period_1", "points_period_2", "points_period_3"]] > 0).all(axis=1)]
        if candidates.empty:
            raise ValueError("No positive DPC point candidates were found.")
        return candidates.reset_index(drop=True)

    def _dpc_tuple(self, seq: int, claim: object) -> tuple[object, ...] | None:
        mapping = self._map_icd_to_dpc_class(str(claim.icd10_code))
        if mapping is None:
            return None
        mdc_code, classification_code, mapping_source, mapping_confidence = mapping
        candidate = self._select_candidate(mdc_code, classification_code, int(claim.has_surgery), int(claim.has_test), int(claim.secondary_count))
        if candidate is None:
            return None
        admission = pd.Timestamp(claim.episode_start_date)
        discharge = pd.Timestamp(claim.episode_end_date)
        los = max(int((discharge - admission).days) + 1, 1)
        p1 = float(candidate.get("hospital_days_period_1", 0) or 0)
        p2 = float(candidate.get("hospital_days_period_2", 0) or 0)
        if p1 and los <= p1:
            period = 1
            base_points = float(candidate["points_period_1"])
        elif p2 and los <= p2:
            period = 2
            base_points = float(candidate["points_period_2"])
        else:
            period = 3
            base_points = float(candidate["points_period_3"])
        total_points = round(base_points * los * self.config.coefficient, 2)
        return (
            f"{self.config.dpc_id_prefix}{seq:012d}",
            str(claim.claim_id),
            str(claim.patient_id),
            str(claim.provider_id),
            str(candidate["dpc_code"]),
            str(mdc_code),
            self.mdc_names.get(str(mdc_code), "Unknown MDC"),
            str(classification_code),
            str(claim.diagnosis_code),
            admission.strftime("%Y-%m-%d"),
            discharge.strftime("%Y-%m-%d"),
            los,
            period,
            base_points,
            self.config.coefficient,
            total_points,
            int(claim.has_surgery),
            int(int(claim.has_test) > 0),
            int(int(claim.has_test) > 0 and int(claim.has_surgery) > 0),
            int(int(claim.secondary_count) > 0),
            0,
            str(candidate["dpc_code"])[:6],
            self.config.coefficient,
            1,
            1,
            mapping_source,
            mapping_confidence,
        )

    def _map_icd_to_dpc_class(self, icd10_code: str) -> tuple[str, str, str, float] | None:
        normalized = self._normalize_icd10(icd10_code)
        exact = self.icd_mapping[(~self.icd_mapping["is_wildcard"]) & (self.icd_mapping["match_code"] == normalized)]
        if not exact.empty:
            row = exact.iloc[0]
            return str(row["mdc_code"]).zfill(2), str(row["classification_code"]), "dpc_icd_mapping_exact", 1.0
        wildcard = self.icd_mapping[self.icd_mapping["is_wildcard"]].copy()
        wildcard["match_len"] = wildcard["match_code"].str.len()
        wildcard = wildcard[wildcard["match_code"].map(lambda prefix: normalized.startswith(str(prefix)))]
        if not wildcard.empty:
            row = wildcard.sort_values("match_len", ascending=False).iloc[0]
            return str(row["mdc_code"]).zfill(2), str(row["classification_code"]), "dpc_icd_mapping_wildcard", 0.95
        compatible_mdcs = self._chapter_mdc_candidates(normalized)
        if not compatible_mdcs:
            return None
        pool = self.dpc_candidates[self.dpc_candidates["mdc_code"].astype(str).str.zfill(2).isin(compatible_mdcs)]
        if pool.empty:
            return None
        row = pool.sort_values(["points_period_1", "points_period_2"], ascending=[False, False]).iloc[0]
        return str(row["mdc_code"]).zfill(2), str(row["classification_code"]), "icd_chapter_to_mdc_prefix", 0.70

    def _select_candidate(self, mdc_code: str, classification_code: str, has_surgery: int, has_test: int, secondary_count: int) -> pd.Series | None:
        candidate_mdc = self.dpc_candidates["mdc_code"].astype(str).str.zfill(2)
        pool = self.dpc_candidates[
            (candidate_mdc == str(mdc_code).zfill(2))
            & (self.dpc_candidates["classification_code"].astype(str) == str(classification_code))
        ]
        if pool.empty:
            pool = self.dpc_candidates[candidate_mdc == str(mdc_code).zfill(2)]
        if pool.empty:
            return None
        if has_surgery:
            preferred = pool[pool["surgery_flag"].astype(str) != "99"]
            if not preferred.empty:
                pool = preferred
        else:
            preferred = pool[pool["surgery_flag"].astype(str) == "99"]
            if not preferred.empty:
                pool = preferred
        if has_test:
            preferred = pool[(pool["procedure_1_flag"].astype(str) != "0") | (pool["procedure_2_flag"].astype(str) != "0")]
            if not preferred.empty:
                pool = preferred
        if secondary_count > 0:
            preferred = pool[pool["defined_comorbidity_flag"].astype(str) == "1"]
            if not preferred.empty:
                pool = preferred
        return pool.sort_values(["points_period_1", "points_period_2"], ascending=[False, False]).iloc[0]

    @staticmethod
    def _chapter_mdc_candidates(normalized_icd10: str) -> list[str]:
        code = str(normalized_icd10).upper().replace(".", "")
        chapter = code[:1]
        chapter_map = {
            "A": ["18"], "B": ["18"],
            "C": ["01", "04", "05", "06", "07", "10", "11", "12", "13"],
            "D": ["10", "13"],
            "E": ["10"],
            "F": ["17"],
            "G": ["01"],
            "H": ["02", "03"],
            "I": ["05", "01"],
            "J": ["04"],
            "K": ["06"],
            "L": ["08"],
            "M": ["07"],
            "N": ["11"],
            "O": ["14"],
            "P": ["15"],
            "Q": ["15"],
            "R": ["04", "05", "06", "10", "11"],
            "S": ["07"],
            "T": ["07", "16"],
        }
        if code.startswith(("I60", "I61", "I62", "I63", "I64", "G")):
            return ["01"]
        return chapter_map.get(chapter, [])

    def _apply_claim_totals(self, claims: pd.DataFrame, claim_dpc: pd.DataFrame) -> pd.DataFrame:
        updated = claims.copy()
        dpc_points = claim_dpc.groupby("claim_id")["total_dpc_points"].sum()
        current_points = pd.to_numeric(updated["total_points"], errors="coerce").fillna(0.0)
        updated["total_points"] = (current_points + updated["claim_id"].map(dpc_points).fillna(0.0)).round(2)
        updated["total_cost_yen"] = (updated["total_points"] * self.config.cost_yen_per_point).round().astype(int)
        return updated

    def _validate_outputs(self, updated_claims: pd.DataFrame, claim_dpc: pd.DataFrame) -> None:
        dpc_claim_ids = set(updated_claims[(updated_claims["claim_type"] == "dpc") & (updated_claims["care_setting"] == "inpatient")]["claim_id"].astype(str))
        if len(claim_dpc) != len(dpc_claim_ids):
            raise ValueError("Every inpatient DPC claim must have exactly one DPC row.")
        if claim_dpc["claim_id"].duplicated().any():
            raise ValueError("DPC claim_id must be unique.")
        if set(claim_dpc["claim_id"].astype(str)) != dpc_claim_ids:
            raise ValueError("claim_dpc must contain only inpatient DPC claims.")
        if claim_dpc[self.CLAIM_DPC_COLUMNS].isna().any().any():
            raise ValueError("claim_dpc contains null values.")
        if (claim_dpc["length_of_stay"] <= 0).any() or (claim_dpc["base_points"] <= 0).any() or (claim_dpc["total_dpc_points"] <= 0).any():
            raise ValueError("DPC length_of_stay, base_points, and total_dpc_points must be positive.")

    @staticmethod
    def _normalize_icd10(code: object) -> str:
        return str(code).strip().upper().replace(".", "")

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    SYNTHETIC_DIR = DATA_DIR / "synthetic"
    generator = DPCClaimGenerator(
        claims_csv=SYNTHETIC_DIR / "claims.csv",
        episodes_csv=SYNTHETIC_DIR / "episodes.csv",
        claim_diagnoses_csv=SYNTHETIC_DIR / "claim_diagnoses.csv",
        claim_procedures_csv=SYNTHETIC_DIR / "claim_procedures.csv",
        dpc_dir=DATA_DIR / "dpc_sheets",
    )
    claims, claim_dpc = generator.generate_to_csv(
        updated_claims_csv=SYNTHETIC_DIR / "claims.csv",
        claim_dpc_csv=SYNTHETIC_DIR / "claim_dpc.csv",
    )
    print(claims.head())
    print(claim_dpc.head())
    print(f"Generated DPC rows: {len(claim_dpc):,}")
