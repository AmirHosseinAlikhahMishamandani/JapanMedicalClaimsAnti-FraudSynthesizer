"""Concrete fraud-rule objects used for audit and standalone validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.fraud.rules.base import (
    FraudRule,
    MutationEvidence,
    next_string_id,
    replace_row_by_key,
)


@dataclass(frozen=True)
class DuplicateBillingRule(FraudRule):
    name: str = "duplicate_billing"
    rule_id: str = "FRD_DUP_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return tables.get("claim_procedures", pd.DataFrame()).copy()

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        procedures = tables["claim_procedures"]
        row = pd.Series(candidate).copy()
        row["claim_procedure_id"] = next_string_id(procedures, "claim_procedure_id", "CPR")
        tables["claim_procedures"] = pd.concat([procedures, pd.DataFrame([row])], ignore_index=True)
        amount = float(row.get("total_points", 0) or 0)
        return self.evidence(candidate, None, amount, evidence_table="claim_procedures", evidence_key=row["claim_procedure_id"], delta_points=amount, yen_per_point=yen_per_point, mutation_kind="inserted")


@dataclass(frozen=True)
class NearDuplicateClaimRule(FraudRule):
    name: str = "duplicate_near_claim"
    rule_id: str = "FRD_DUP_002"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return tables.get("claims", pd.DataFrame()).copy()

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        claims = tables["claims"]
        row = pd.Series(candidate).copy()
        row["claim_id"] = next_string_id(claims, "claim_id", "CLM")
        tables["claims"] = pd.concat([claims, pd.DataFrame([row])], ignore_index=True)
        amount = float(row.get("total_points", 0) or 0)
        return self.evidence(candidate, None, amount, evidence_table="claims", evidence_key=row["claim_id"], delta_points=amount, yen_per_point=yen_per_point, mutation_kind="inserted")


@dataclass(frozen=True)
class UpcodingRule(FraudRule):
    name: str = "upcoding"
    rule_id: str = "FRD_UP_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        procedures = tables.get("claim_procedures", pd.DataFrame()).copy()
        if procedures.empty:
            return procedures
        return procedures[pd.to_numeric(procedures.get("is_surgery", 0), errors="coerce").fillna(0).astype(int) == 0]

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        row = pd.Series(candidate).copy()
        old = float(row.get("total_points", 0) or 0)
        row["points_per_unit"] = round(float(row.get("points_per_unit", old) or old) * 1.25, 2)
        row["total_points"] = round(max(old + 1.0, float(row["points_per_unit"]) * float(row.get("quantity", 1) or 1)), 2)
        key = row["claim_procedure_id"]
        tables["claim_procedures"] = replace_row_by_key(tables["claim_procedures"], "claim_procedure_id", key, row)
        return self.evidence(candidate, old, row["total_points"], evidence_table="claim_procedures", evidence_key=key, delta_points=float(row["total_points"]) - old, yen_per_point=yen_per_point)


@dataclass(frozen=True)
class ExcessiveTestingRule(DuplicateBillingRule):
    name: str = "excessive_testing"
    rule_id: str = "FRD_TEST_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        procedures = tables.get("claim_procedures", pd.DataFrame()).copy()
        if procedures.empty or "procedure_category" not in procedures.columns:
            return procedures
        return procedures[procedures["procedure_category"].astype(str).isin(["laboratory", "imaging"])]


@dataclass(frozen=True)
class DrugOverprescribingRule(FraudRule):
    name: str = "drug_overprescribing"
    rule_id: str = "FRD_DRUG_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return tables.get("claim_drugs", pd.DataFrame()).copy()

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        row = pd.Series(candidate).copy()
        old = float(row.get("total_points", 0) or 0)
        row["days_supply"] = int(max(int(row.get("days_supply", 1) or 1) * 2, 1))
        row["quantity"] = int(max(int(row.get("quantity", 1) or 1) * 2, 1))
        row["total_points"] = round(max(old + 1.0, float(row.get("points_per_unit", 0) or 0) * float(row["quantity"])), 2)
        key = row["claim_drug_id"]
        tables["claim_drugs"] = replace_row_by_key(tables["claim_drugs"], "claim_drug_id", key, row)
        return self.evidence(candidate, old, row["total_points"], evidence_table="claim_drugs", evidence_key=key, delta_points=float(row["total_points"]) - old, yen_per_point=yen_per_point)


@dataclass(frozen=True)
class DPCSeverityUpcodingRule(FraudRule):
    name: str = "dpc_severity_upcoding"
    rule_id: str = "FRD_DPC_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return tables.get("claim_dpc", pd.DataFrame()).copy()

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        row = pd.Series(candidate).copy()
        old = float(row.get("total_dpc_points", 0) or 0)
        row["base_points"] = round(float(row.get("base_points", old) or old) * 1.15, 2)
        row["total_dpc_points"] = round(max(old + 1.0, float(row["base_points"]) * float(row.get("length_of_stay", 1) or 1)), 2)
        key = row["claim_dpc_id"]
        tables["claim_dpc"] = replace_row_by_key(tables["claim_dpc"], "claim_dpc_id", key, row)
        return self.evidence(candidate, old, row["total_dpc_points"], evidence_table="claim_dpc", evidence_key=key, delta_points=float(row["total_dpc_points"]) - old, yen_per_point=yen_per_point)


@dataclass(frozen=True)
class PhantomBillingRule(NearDuplicateClaimRule):
    name: str = "phantom_billing"
    rule_id: str = "FRD_PHANTOM_001"


@dataclass(frozen=True)
class UnbundlingRule(FraudRule):
    name: str = "unbundling"
    rule_id: str = "FRD_UNBUNDLE_001"

    def eligibility(self, tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        procedures = tables.get("claim_procedures", pd.DataFrame()).copy()
        if procedures.empty or "procedure_category" not in procedures.columns:
            return procedures
        return procedures[procedures["procedure_category"].astype(str).isin(["laboratory", "imaging", "treatment", "surgery"])]

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        procedures = tables["claim_procedures"]
        row = pd.Series(candidate).copy()
        old = float(row.get("total_points", 0) or 0)
        key = row["claim_procedure_id"]
        row["total_points"] = 0.0
        tables["claim_procedures"] = replace_row_by_key(procedures, "claim_procedure_id", key, row)
        components = []
        for multiplier in [0.6, 0.55]:
            component = pd.Series(candidate).copy()
            component["claim_procedure_id"] = next_string_id(tables["claim_procedures"], "claim_procedure_id", "CPR")
            component["total_points"] = round(old * multiplier, 2)
            component["points_per_unit"] = component["total_points"]
            components.append(component)
            tables["claim_procedures"] = pd.concat([tables["claim_procedures"], pd.DataFrame([component])], ignore_index=True)
        component_total = sum(float(item["total_points"]) for item in components)
        return self.evidence(candidate, old, component_total, evidence_table="claim_procedures", evidence_key=key, delta_points=component_total - old, yen_per_point=yen_per_point)


@dataclass(frozen=True)
class ProviderCollusionRule(NearDuplicateClaimRule):
    name: str = "provider_collusion"
    rule_id: str = "FRD_COLLUSION_001"

    def mutate(self, tables: dict[str, pd.DataFrame], candidate, rng: np.random.Generator | None = None, *, yen_per_point: int = 10) -> MutationEvidence:
        claims = tables["claims"]
        row = pd.Series(candidate).copy()
        providers = tables.get("providers", pd.DataFrame())
        current_provider = str(row.get("provider_id", ""))
        candidate_providers = providers.get("provider_id", pd.Series(dtype=str)).astype(str)
        replacements = candidate_providers[candidate_providers != current_provider]
        if replacements.empty:
            raise ValueError(
                "Provider collusion requires a distinct provider from the clean "
                "provider master; simulator-authored provider identifiers are prohibited."
            )
        row["provider_id"] = replacements.iloc[0]
        row["claim_id"] = next_string_id(claims, "claim_id", "CLM")
        tables["claims"] = pd.concat([claims, pd.DataFrame([row])], ignore_index=True)
        amount = float(row.get("total_points", 0) or 0)
        return self.evidence(candidate, None, amount, evidence_table="claims", evidence_key=row["claim_id"], delta_points=amount, yen_per_point=yen_per_point, mutation_kind="inserted")


def get_fraud_rules() -> tuple[FraudRule, ...]:
    return (
        DuplicateBillingRule(),
        NearDuplicateClaimRule(),
        UpcodingRule(),
        ExcessiveTestingRule(),
        DrugOverprescribingRule(),
        DPCSeverityUpcodingRule(),
        PhantomBillingRule(),
        UnbundlingRule(),
        ProviderCollusionRule(),
    )


__all__ = [
    "FraudRule",
    "MutationEvidence",
    "DuplicateBillingRule",
    "NearDuplicateClaimRule",
    "UpcodingRule",
    "ExcessiveTestingRule",
    "DrugOverprescribingRule",
    "DPCSeverityUpcodingRule",
    "PhantomBillingRule",
    "UnbundlingRule",
    "ProviderCollusionRule",
    "get_fraud_rules",
]
