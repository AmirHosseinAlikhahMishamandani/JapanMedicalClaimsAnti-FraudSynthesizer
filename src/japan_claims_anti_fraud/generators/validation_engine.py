"""
ValidationEngine
================

Builds validation_report.csv, distribution_summary.csv, and dataset_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


@dataclass(frozen=True)
class ValidationConfig:
    cost_yen_per_point: int = 10
    min_inpatient_ratio: float = 0.02
    max_inpatient_ratio: float = 0.20


class ValidationEngine:
    def __init__(
        self,
        synthetic_dir: str | Path,
        target_dir: Optional[str | Path] = None,
        output_dir: Optional[str | Path] = None,
        config: Optional[ValidationConfig] = None,
    ) -> None:
        self.synthetic_dir = Path(synthetic_dir)
        candidate_target = self.synthetic_dir / "fraud_injected"
        self.target_dir = Path(target_dir) if target_dir else (candidate_target if candidate_target.exists() else self.synthetic_dir)
        self.output_dir = Path(output_dir) if output_dir else self.synthetic_dir
        self.config = config or ValidationConfig()
        self.required_files = [
            "patients.csv", "providers.csv", "provider_specialties.csv", "episodes.csv",
            "claims.csv", "claim_diagnoses.csv", "claim_procedures.csv", "claim_drugs.csv", "claim_dpc.csv",
        ]
        if (self.target_dir / "fraud_labels.csv").exists():
            self.required_files.append("fraud_labels.csv")
        self._assert_files_exist([self.target_dir / name for name in self.required_files])

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
        tables = self._load_tables()
        checks = self._run_checks(tables)
        report = pd.DataFrame(checks)
        distribution = self._distribution_summary(tables)
        manifest = self._manifest(report, distribution)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report.to_csv(self.output_dir / "validation_report.csv", index=False, encoding="utf-8-sig")
        distribution.to_csv(self.output_dir / "distribution_summary.csv", index=False, encoding="utf-8-sig")
        with open(self.output_dir / "dataset_manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        return report, distribution, manifest

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        tables = {}
        for name in self.required_files:
            key = name.removesuffix(".csv")
            tables[key] = pd.read_csv(self.target_dir / name, dtype=self._dtype_for(key))
        return tables

    @staticmethod
    def _dtype_for(key: str) -> dict[str, str]:
        return {
            "patients": {"patient_id": "string"},
            "providers": {"provider_id": "string"},
            "provider_specialties": {"provider_id": "string"},
            "episodes": {"episode_id": "string", "patient_id": "string", "provider_id": "string"},
            "claims": {
                "claim_id": "string",
                "episode_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "primary_diagnosis_code": "string",
            },
            "claim_diagnoses": {
                "claim_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "diagnosis_code": "string",
            },
            "claim_procedures": {"claim_id": "string", "patient_id": "string", "provider_id": "string"},
            "claim_drugs": {"claim_id": "string", "patient_id": "string", "provider_id": "string"},
            "claim_dpc": {"claim_id": "string", "patient_id": "string", "provider_id": "string"},
            "fraud_labels": {"claim_id": "string", "patient_id": "string", "provider_id": "string"},
        }.get(key, {})

    def _run_checks(self, t: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
        checks: list[dict[str, object]] = []

        def add(category: str, check_name: str, ok: bool, rows_failed: int = 0, details: str = "", severity: str = "high") -> None:
            checks.append(
                {
                    "category": category,
                    "check_name": check_name,
                    "status": "PASS" if ok else "FAIL",
                    "severity": severity,
                    "severity_category": severity,
                    "rows_failed": int(rows_failed),
                    "details": details,
                }
            )

        patients, providers, specs, episodes, claims = t["patients"], t["providers"], t["provider_specialties"], t["episodes"], t["claims"]
        diagnoses, procedures, drugs, dpc = t["claim_diagnoses"], t["claim_procedures"], t["claim_drugs"], t["claim_dpc"]

        primary_keys = {
            "patients.patient_id": (patients, "patient_id"),
            "providers.provider_id": (providers, "provider_id"),
            "episodes.episode_id": (episodes, "episode_id"),
            "claims.claim_id": (claims, "claim_id"),
            "claim_diagnoses.claim_diagnosis_id": (diagnoses, "claim_diagnosis_id"),
            "claim_procedures.claim_procedure_id": (procedures, "claim_procedure_id"),
            "claim_drugs.claim_drug_id": (drugs, "claim_drug_id"),
            "claim_dpc.claim_dpc_id": (dpc, "claim_dpc_id"),
        }
        for name, (df, col) in primary_keys.items():
            dup = int(df[col].duplicated().sum()) if col in df.columns else len(df)
            add("primary_key", name, dup == 0, dup)

        add("foreign_key", "episodes.patient_id in patients", episodes["patient_id"].isin(patients["patient_id"]).all(), (~episodes["patient_id"].isin(patients["patient_id"])).sum())
        add("foreign_key", "episodes.provider_id in providers", episodes["provider_id"].isin(providers["provider_id"]).all(), (~episodes["provider_id"].isin(providers["provider_id"])).sum())
        add("foreign_key", "claims.episode_id in episodes", claims["episode_id"].isin(episodes["episode_id"]).all(), (~claims["episode_id"].isin(episodes["episode_id"])).sum())
        for table_name, table in [("diagnoses", diagnoses), ("procedures", procedures), ("drugs", drugs), ("dpc", dpc)]:
            missing = (~table["claim_id"].isin(claims["claim_id"])).sum()
            add("foreign_key", f"{table_name}.claim_id in claims", missing == 0, missing)

        for table_name, table in t.items():
            columns = [col for col in self._missing_value_columns(table_name) if col in table.columns]
            nulls = int(table[columns].isna().sum().sum()) if columns else 0
            add("missing_values", f"{table_name} critical columns have no null cells", nulls == 0, nulls)

        claim_dates = pd.to_datetime(claims["claim_date"], errors="coerce")
        episode_dates = episodes[["episode_id", "episode_start_date", "episode_end_date"]].copy()
        episode_dates["episode_start_date"] = pd.to_datetime(episode_dates["episode_start_date"], errors="coerce")
        episode_dates["episode_end_date"] = pd.to_datetime(episode_dates["episode_end_date"], errors="coerce")
        joined = claims[["claim_id", "episode_id"]].copy()
        joined["claim_date"] = claim_dates
        joined = joined.merge(episode_dates, on="episode_id", how="left")
        bad_dates = ((joined["claim_date"] < joined["episode_start_date"]) | (joined["claim_date"] > joined["episode_end_date"])).sum()
        add("date", "claim_date within episode window", bad_dates == 0, bad_dates)

        primary = diagnoses[diagnoses["diagnosis_role"] == "PRIMARY"]
        primary_counts = primary.groupby("claim_id").size()
        bad_primary = len(claims) - len(primary_counts) + int((primary_counts != 1).sum())
        add("diagnosis", "every claim has exactly one primary diagnosis", bad_primary == 0, bad_primary)
        primary_claims = claims[["claim_id", "primary_diagnosis_code"]].merge(
            primary[["claim_id", "diagnosis_code"]],
            on="claim_id",
            how="left",
        )
        primary_mismatch = (
            primary_claims["primary_diagnosis_code"].astype(str)
            != primary_claims["diagnosis_code"].astype(str)
        ).sum()
        add("diagnosis", "claims.primary_diagnosis_code matches primary diagnosis row", primary_mismatch == 0, primary_mismatch)
        non_dpc = claims[claims["claim_type"] != "dpc"]
        procedure_claims = set(procedures["claim_id"].astype(str))
        missing_proc = sum(cid not in procedure_claims for cid in non_dpc["claim_id"].astype(str))
        add("procedure", "every non-DPC claim has procedure", missing_proc == 0, missing_proc)
        dpc_claim_ids = set(claims[(claims["claim_type"] == "dpc") & (claims["care_setting"] == "inpatient")]["claim_id"].astype(str))
        add("dpc", "every inpatient DPC claim has DPC row", set(dpc["claim_id"].astype(str)) == dpc_claim_ids, len(dpc_claim_ids.symmetric_difference(set(dpc["claim_id"].astype(str)))))

        numeric_checks = [
            ("claims.total_points non-negative", claims["total_points"]),
            ("claims.total_cost_yen non-negative", claims["total_cost_yen"]),
            ("procedures.total_points positive", procedures["total_points"]),
            ("drugs.total_points positive", drugs["total_points"]),
            ("dpc.total_dpc_points positive", dpc["total_dpc_points"]),
        ]
        for name, series in numeric_checks:
            values = pd.to_numeric(series, errors="coerce")
            failed = int((values < 0).sum() + values.isna().sum())
            add("points_cost", name, failed == 0, failed)

        inpatient_ratio = float((claims["care_setting"] == "inpatient").mean())
        add(
            "distribution",
            "inpatient/outpatient ratio within configured bounds",
            self.config.min_inpatient_ratio <= inpatient_ratio <= self.config.max_inpatient_ratio,
            0 if self.config.min_inpatient_ratio <= inpatient_ratio <= self.config.max_inpatient_ratio else len(claims),
            f"inpatient_ratio={inpatient_ratio:.4f}",
        )
        months_present = claims["claim_month"].nunique()
        add("distribution", "claims cover all 12 months", months_present == 12, 12 - int(months_present))

        if "fraud_labels" in t:
            labels = t["fraud_labels"]
            missing_labels = (~labels["claim_id"].isin(claims["claim_id"])).sum()
            add("fraud", "fraud labels reference existing claims", missing_labels == 0, missing_labels)
            positive_amount = (pd.to_numeric(labels["fraud_amount_points"], errors="coerce") > 0).all()
            add("fraud", "fraud labels have positive amount", bool(positive_amount), int((pd.to_numeric(labels["fraud_amount_points"], errors="coerce") <= 0).sum()))

        return checks

    def _distribution_summary(self, t: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for name, df in t.items():
            rows.append({"metric": "row_count", "dimension": name, "value": len(df)})
        claims = t["claims"]
        for claim_type, count in claims["claim_type"].value_counts().items():
            rows.append({"metric": "claims_by_type", "dimension": claim_type, "value": int(count)})
        for month, count in claims["claim_month"].value_counts().sort_index().items():
            rows.append({"metric": "claims_by_month", "dimension": int(month), "value": int(count)})
        for setting, count in claims["care_setting"].value_counts().items():
            rows.append({"metric": "claims_by_care_setting", "dimension": setting, "value": int(count)})
        rows.append({"metric": "total_claim_points", "dimension": "all", "value": round(float(pd.to_numeric(claims["total_points"], errors="coerce").fillna(0).sum()), 2)})
        if "fraud_labels" in t:
            for fraud_type, count in t["fraud_labels"]["fraud_type"].value_counts().items():
                rows.append({"metric": "fraud_labels_by_type", "dimension": fraud_type, "value": int(count)})
        return pd.DataFrame(rows)

    def _manifest(self, report: pd.DataFrame, distribution: pd.DataFrame) -> dict[str, object]:
        files = []
        for name in self.required_files:
            path = self.target_dir / name
            files.append(
                {
                    "file": str(path.relative_to(self.synthetic_dir.parent)),
                    "rows": int(sum(1 for _ in open(path, "rb")) - 1),
                    "sha256": self._sha256(path),
                }
            )
        return {
            "dataset_name": "japan_synthetic_medical_claims_anti_fraud",
            "target_dir": str(self.target_dir),
            "pipeline_order": [
                "patients", "providers", "provider_specialties", "episodes", "claims",
                "claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc",
                "fraud_labels", "validation_report", "distribution_summary", "dataset_manifest",
            ],
            "files": files,
            "validation_status": "PASS" if (report["status"] == "PASS").all() else "FAIL",
            "validation_checks": int(len(report)),
            "distribution_metrics": int(len(distribution)),
        }

    @staticmethod
    def _missing_value_columns(table_name: str) -> list[str]:
        return {
            "patients": ["patient_id", "age", "sex", "prefecture"],
            "providers": ["provider_id", "prefecture", "provider_type"],
            "provider_specialties": ["provider_id", "specialty"],
            "episodes": ["episode_id", "patient_id", "provider_id", "episode_start_date", "episode_end_date"],
            "claims": [
                "claim_id", "episode_id", "patient_id", "provider_id", "claim_date",
                "primary_diagnosis_code", "total_points", "total_cost_yen",
            ],
            "claim_diagnoses": ["claim_id", "diagnosis_code", "diagnosis_role"],
            "claim_procedures": ["claim_id", "procedure_code", "total_points"],
            "claim_drugs": ["claim_id", "drug_code", "total_points"],
            "claim_dpc": ["claim_id", "dpc_code", "total_dpc_points"],
            "fraud_labels": ["claim_id", "fraud_type", "fraud_amount_points"],
        }.get(table_name, [])

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
    report, distribution, manifest = ValidationEngine(SYNTHETIC_DIR).generate()
    print(report.head())
    print(f"Validation status: {manifest['validation_status']}")
