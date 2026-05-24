"""Auditable fraud-rule object contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


PRIMARY_KEYS = {
    "claims": "claim_id",
    "episodes": "episode_id",
    "claim_diagnoses": "claim_diagnosis_id",
    "claim_procedures": "claim_procedure_id",
    "claim_drugs": "claim_drug_id",
    "claim_dpc": "claim_dpc_id",
}


@dataclass(frozen=True)
class MutationEvidence:
    fraud_type: str
    evidence_table: str
    evidence_key: str
    before_value: object
    after_value: object
    delta_points: float
    delta_yen: int
    mutation_kind: str

    def to_label_fields(self) -> dict[str, object]:
        return {
            "fraud_type": self.fraud_type,
            "evidence_table": self.evidence_table,
            "evidence_key": self.evidence_key,
            "fraud_amount_points": float(self.delta_points),
            "fraud_amount_yen": int(self.delta_yen),
        }


@dataclass(frozen=True)
class FraudRule:
    name: str
    rule_id: str
    rule_version: str = "v2.0"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return pd.DataFrame()

    def sample_candidates(self, tables: Mapping[str, pd.DataFrame], n: int, rng: np.random.Generator) -> pd.DataFrame:
        candidates = self.eligibility(tables).reset_index(drop=True)
        if candidates.empty or n <= 0:
            return candidates.head(0)
        size = min(int(n), len(candidates))
        selected = rng.choice(candidates.index.to_numpy(), size=size, replace=False)
        return candidates.loc[selected].reset_index(drop=True)

    def mutate(
        self,
        tables: dict[str, pd.DataFrame],
        candidate: pd.Series | Mapping[str, object],
        rng: np.random.Generator | None = None,
        *,
        yen_per_point: int = 10,
    ) -> MutationEvidence:
        raise RuntimeError(f"{self.name} does not define a standalone mutation.")

    def evidence(
        self,
        candidate: pd.Series | Mapping[str, object],
        before: object,
        after: object,
        *,
        evidence_table: str,
        evidence_key: str,
        delta_points: float,
        yen_per_point: int = 10,
        mutation_kind: str = "mutated",
    ) -> MutationEvidence:
        return MutationEvidence(
            fraud_type=self.name,
            evidence_table=evidence_table,
            evidence_key=str(evidence_key),
            before_value=before,
            after_value=after,
            delta_points=max(float(delta_points), 0.0),
            delta_yen=int(round(max(float(delta_points), 0.0) * int(yen_per_point))),
            mutation_kind=mutation_kind,
        )

    def validate_mutation(
        self,
        clean_tables: Mapping[str, pd.DataFrame],
        fraud_tables: Mapping[str, pd.DataFrame],
        label: Mapping[str, object] | pd.Series,
    ) -> dict[str, object]:
        label_map = dict(label)
        table_name = str(label_map.get("evidence_table", ""))
        evidence_key = str(label_map.get("evidence_key", ""))
        if table_name not in fraud_tables:
            return {"status": "FAIL", "reason": f"missing evidence table {table_name}"}
        key_col = PRIMARY_KEYS.get(table_name, "claim_id")
        fraud_row = _find_row(fraud_tables[table_name], key_col, evidence_key)
        if fraud_row.empty and key_col != "claim_id" and "claim_id" in fraud_tables[table_name].columns:
            fraud_row = _find_row(fraud_tables[table_name], "claim_id", evidence_key)
        if fraud_row.empty:
            return {"status": "FAIL", "reason": "evidence row missing in fraud table"}
        clean_row = _find_row(clean_tables.get(table_name, pd.DataFrame()), key_col, evidence_key)
        inserted = clean_row.empty
        changed = inserted or not _rows_equal(clean_row.iloc[0], fraud_row.iloc[0])
        if not changed:
            return {"status": "FAIL", "reason": "evidence row exists but is unchanged"}
        amount = float(label_map.get("fraud_amount_points", label_map.get("delta_points", 0)) or 0)
        if amount < 0:
            return {"status": "FAIL", "reason": "negative fraud amount"}
        return {
            "status": "PASS",
            "reason": "inserted" if inserted else "mutated",
            "fraud_type": self.name,
            "evidence_table": table_name,
            "evidence_key": evidence_key,
        }


def _row_value(row: pd.Series | Mapping[str, object], key: str, default: object = None) -> object:
    if isinstance(row, pd.Series):
        return row.get(key, default)
    return row.get(key, default)


def _find_row(df: pd.DataFrame, key_col: str, key: str) -> pd.DataFrame:
    if df.empty or key_col not in df.columns:
        return df.head(0)
    return df[df[key_col].astype(str) == str(key)]


def _rows_equal(left: pd.Series, right: pd.Series) -> bool:
    common = sorted(set(left.index).intersection(set(right.index)))
    if not common:
        return False
    return left[common].astype(str).equals(right[common].astype(str))


def next_string_id(df: pd.DataFrame, id_col: str, prefix: str) -> str:
    if df.empty or id_col not in df.columns:
        return f"{prefix}000000000001"
    suffixes = df[id_col].astype(str).str.extract(r"(\d+)$", expand=False)
    max_id = pd.to_numeric(suffixes, errors="coerce").fillna(0).astype(int).max()
    return f"{prefix}{int(max_id) + 1:012d}"


def replace_row_by_key(df: pd.DataFrame, key_col: str, key: object, row: pd.Series) -> pd.DataFrame:
    out = df.copy()
    mask = out[key_col].astype(str) == str(key)
    if not mask.any():
        return out
    for column, value in row.items():
        if column in out.columns:
            out.loc[mask, column] = value
    return out

