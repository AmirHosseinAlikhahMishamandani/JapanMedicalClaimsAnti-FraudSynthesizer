"""Provider-patient graph generation from claim history."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProviderPatientGraphConfig:
    cost_yen_per_point: int = 10
    local_distance_proxy: float = 1.0
    cross_prefecture_distance_proxy: float = 5.0
    random_seed: int = 42
    max_edges_per_patient: int = 4
    cross_prefecture_anomaly_rate: float = 0.03
    provider_shopping_rate: float = 0.04
    collusive_cluster_count: int = 1


class ProviderPatientGraphSampler:
    """Sample candidate patient-provider edges before episode generation."""

    EDGE_COLUMNS = [
        "patient_id",
        "provider_id",
        "relationship_type",
        "distance_proxy",
        "continuity_score",
        "edge_weight",
        "preferred_specialty",
        "graph_anomaly_type",
        "cross_prefecture_anomaly_edge",
        "shared_patient_provider_cluster",
        "collusive_provider_edge",
        "provider_shopping_pattern",
    ]

    def __init__(
        self,
        patients_csv: str | Path,
        providers_csv: str | Path,
        provider_specialties_csv: str | Path,
        config: Optional[ProviderPatientGraphConfig] = None,
    ) -> None:
        self.patients_csv = Path(patients_csv)
        self.providers_csv = Path(providers_csv)
        self.provider_specialties_csv = Path(provider_specialties_csv)
        self.config = config or ProviderPatientGraphConfig()
        self.rng = np.random.default_rng(self.config.random_seed)

    def generate(self) -> pd.DataFrame:
        patients = pd.read_csv(self.patients_csv, dtype={"patient_id": "string"})
        providers = pd.read_csv(self.providers_csv, dtype={"provider_id": "string"})
        specialties = pd.read_csv(self.provider_specialties_csv, dtype={"provider_id": "string"})
        if patients.empty or providers.empty:
            return pd.DataFrame(columns=self.EDGE_COLUMNS)
        providers = providers.copy()
        if "capacity_score" in providers.columns:
            capacity = providers["capacity_score"]
        elif "baseline_claim_volume" in providers.columns:
            capacity = providers["baseline_claim_volume"]
        else:
            capacity = pd.Series(1.0, index=providers.index)
        providers["capacity_score"] = pd.to_numeric(capacity, errors="coerce").fillna(1.0).clip(lower=0.01)
        providers["bed_count"] = pd.to_numeric(providers.get("bed_count", 0), errors="coerce").fillna(0)
        specialties = specialties.drop_duplicates(["provider_id", "specialty"]) if not specialties.empty else pd.DataFrame(columns=["provider_id", "specialty"])
        provider_specialty_map = specialties.groupby("provider_id")["specialty"].agg(lambda s: tuple(sorted(set(map(str, s))))).to_dict()
        collusive_providers = set(providers.sort_values("capacity_score", ascending=False).head(min(8, len(providers)))["provider_id"].astype(str))
        rows: list[dict[str, object]] = []
        for patient in patients.itertuples(index=False):
            patient_id = str(patient.patient_id)
            pref = str(getattr(patient, "prefecture", ""))
            chronic = int(getattr(patient, "chronic_condition_flag", 0)) == 1
            risk = float(getattr(patient, "chronic_risk_score", 0.0) or 0.0)
            edge_count = 1 + int(chronic) + int(risk > 0.6)
            if self.rng.random() < self.config.provider_shopping_rate:
                edge_count += 1
            edge_count = min(max(edge_count, 1), self.config.max_edges_per_patient)
            candidates = providers.copy()
            candidates["_same_pref"] = candidates["prefecture"].astype(str).eq(pref).astype(float)
            candidates["_hospital"] = candidates["provider_type"].astype(str).str.contains("hospital|病院", case=False, regex=True, na=False).astype(float)
            candidates["_weight"] = (
                0.2
                + 3.0 * candidates["_same_pref"]
                + 0.7 * candidates["_hospital"]
                + candidates["capacity_score"].astype(float)
                + (candidates["bed_count"].astype(float) / max(float(candidates["bed_count"].max()), 1.0))
            )
            force_cross_pref = self.rng.random() < self.config.cross_prefecture_anomaly_rate
            if force_cross_pref and (~candidates["_same_pref"].astype(bool)).any():
                candidates = candidates[~candidates["_same_pref"].astype(bool)].copy()
            probs = candidates["_weight"].to_numpy(dtype=float)
            probs = probs / probs.sum()
            chosen_idx = self.rng.choice(candidates.index.to_numpy(), size=min(edge_count, len(candidates)), replace=False, p=probs)
            for ordinal, provider_idx in enumerate(chosen_idx):
                provider = candidates.loc[provider_idx]
                provider_id = str(provider["provider_id"])
                same_pref = str(provider["prefecture"]) == pref
                provider_shopping = edge_count >= 3
                collusive = provider_id in collusive_providers and ordinal > 0
                anomaly = (
                    "cross_prefecture_anomaly_edges" if not same_pref and force_cross_pref
                    else "collusive_provider_edges" if collusive
                    else "provider_shopping_patterns" if provider_shopping
                    else ""
                )
                specialties_for_provider = provider_specialty_map.get(provider_id, ("general_medicine",))
                rows.append(
                    {
                        "patient_id": patient_id,
                        "provider_id": provider_id,
                        "relationship_type": "longitudinal" if chronic and ordinal == 0 else ("shopping" if provider_shopping else "candidate"),
                        "distance_proxy": self.config.local_distance_proxy if same_pref else self.config.cross_prefecture_distance_proxy,
                        "continuity_score": round(0.75 if chronic and ordinal == 0 else 1.0 / edge_count, 6),
                        "edge_weight": round(float(provider["capacity_score"]) * (1.5 if same_pref else 0.5), 6),
                        "preferred_specialty": specialties_for_provider[0],
                        "graph_anomaly_type": anomaly,
                        "cross_prefecture_anomaly_edge": int(anomaly == "cross_prefecture_anomaly_edges"),
                        "shared_patient_provider_cluster": int(collusive),
                        "collusive_provider_edge": int(collusive),
                        "provider_shopping_pattern": int(provider_shopping),
                    }
                )
        return pd.DataFrame(rows, columns=self.EDGE_COLUMNS).drop_duplicates(["patient_id", "provider_id"]).reset_index(drop=True)

    def generate_to_csv(self, output_csv: str | Path) -> pd.DataFrame:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df = self.generate()
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        return df


class ProviderPatientGraphGenerator:
    """Build provider-patient edge facts from generated claims.

    The graph is intentionally derived from claims rather than sampled
    independently, so every claim has a corresponding edge and temporal
    relationship statistics remain auditable.
    """

    EDGE_COLUMNS = [
        "patient_id",
        "provider_id",
        "first_visit_date",
        "last_visit_date",
        "visit_count",
        "total_claims",
        "total_points",
        "relationship_type",
        "distance_proxy",
        "continuity_score",
        "cross_prefecture_anomaly_edge",
        "shared_patient_provider_cluster",
        "collusive_provider_edge",
        "provider_shopping_pattern",
    ]

    def __init__(
        self,
        patients_csv: str | Path,
        providers_csv: str | Path,
        claims_csv: str | Path,
        output_csv: Optional[str | Path] = None,
        config: Optional[ProviderPatientGraphConfig] = None,
    ) -> None:
        self.patients_csv = Path(patients_csv)
        self.providers_csv = Path(providers_csv)
        self.claims_csv = Path(claims_csv)
        self.output_csv = Path(output_csv) if output_csv is not None else None
        self.config = config or ProviderPatientGraphConfig()

    def generate(self) -> pd.DataFrame:
        patients = pd.read_csv(
            self.patients_csv,
            dtype={"patient_id": "string"},
            usecols=lambda c: c in {"patient_id", "prefecture", "chronic_condition_flag", "chronic_risk_score"},
        )
        providers = pd.read_csv(
            self.providers_csv,
            dtype={"provider_id": "string"},
            usecols=lambda c: c in {"provider_id", "prefecture", "bed_count", "capacity_score"},
        )
        claims = pd.read_csv(
            self.claims_csv,
            dtype={"claim_id": "string", "patient_id": "string", "provider_id": "string"},
            usecols=lambda c: c in {"claim_id", "patient_id", "provider_id", "claim_date", "total_points"},
        )
        if claims.empty:
            return pd.DataFrame(columns=self.EDGE_COLUMNS)

        claims = claims.copy()
        claims["claim_date"] = pd.to_datetime(claims["claim_date"], errors="coerce")
        claims["total_points"] = pd.to_numeric(claims["total_points"], errors="coerce").fillna(0.0)

        grouped = (
            claims.groupby(["patient_id", "provider_id"], as_index=False)
            .agg(
                first_visit_date=("claim_date", "min"),
                last_visit_date=("claim_date", "max"),
                visit_count=("claim_id", "count"),
                total_claims=("claim_id", "count"),
                total_points=("total_points", "sum"),
            )
        )

        patient_claim_counts = claims.groupby("patient_id")["claim_id"].count()
        grouped["patient_total_claims"] = grouped["patient_id"].map(patient_claim_counts).fillna(grouped["visit_count"])
        grouped["continuity_score"] = (
            grouped["visit_count"].astype(float) / grouped["patient_total_claims"].replace(0, np.nan).astype(float)
        ).fillna(0.0).clip(0, 1)
        grouped["relationship_type"] = np.select(
            [
                grouped["visit_count"] >= 4,
                grouped["visit_count"] >= 2,
            ],
            ["longitudinal", "repeat"],
            default="single",
        )

        patient_pref = patients.set_index("patient_id")["prefecture"] if "prefecture" in patients.columns else pd.Series(dtype=object)
        provider_pref = providers.set_index("provider_id")["prefecture"] if "prefecture" in providers.columns else pd.Series(dtype=object)
        grouped["patient_prefecture"] = grouped["patient_id"].map(patient_pref)
        grouped["provider_prefecture"] = grouped["provider_id"].map(provider_pref)
        same_pref = grouped["patient_prefecture"].astype(str) == grouped["provider_prefecture"].astype(str)
        grouped["distance_proxy"] = np.where(
            same_pref,
            self.config.local_distance_proxy,
            self.config.cross_prefecture_distance_proxy,
        )
        provider_patient_counts = claims.groupby("provider_id")["patient_id"].nunique()
        patient_provider_counts = claims.groupby("patient_id")["provider_id"].nunique()
        provider_patient_threshold = provider_patient_counts.quantile(0.95) if len(provider_patient_counts) else 0
        grouped["cross_prefecture_anomaly_edge"] = (~same_pref).astype(int)
        grouped["provider_shopping_pattern"] = (grouped["patient_id"].map(patient_provider_counts).fillna(0) >= 3).astype(int)
        grouped["shared_patient_provider_cluster"] = (grouped["provider_id"].map(provider_patient_counts).fillna(0) >= provider_patient_threshold).astype(int)
        grouped["collusive_provider_edge"] = ((grouped["shared_patient_provider_cluster"] == 1) & (grouped["provider_shopping_pattern"] == 1)).astype(int)

        out = grouped[self.EDGE_COLUMNS].copy()
        out["first_visit_date"] = pd.to_datetime(out["first_visit_date"]).dt.strftime("%Y-%m-%d")
        out["last_visit_date"] = pd.to_datetime(out["last_visit_date"]).dt.strftime("%Y-%m-%d")
        out["total_points"] = out["total_points"].round(2)
        out["continuity_score"] = out["continuity_score"].round(6)
        return out.sort_values(["patient_id", "provider_id"]).reset_index(drop=True)

    def generate_to_csv(self, output_csv: str | Path | None = None) -> pd.DataFrame:
        output = Path(output_csv) if output_csv is not None else self.output_csv
        if output is None:
            raise ValueError("output_csv is required.")
        df = self.generate()
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output, index=False, encoding="utf-8-sig")
        return df
