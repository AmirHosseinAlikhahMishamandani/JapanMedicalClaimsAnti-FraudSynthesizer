"""
FraudInjectionEngine
====================

Creates a fraud-injected copy of the clean synthetic dataset and emits
fraud_labels.csv with ground-truth labels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.generators.claim_generator import ClaimGenerator
from japan_claims_anti_fraud.validation.clinical_plausibility import (
    diagnosis_drug_compatible,
    diagnosis_procedure_compatible,
    dpc_mdc_icd_compatible,
    load_clinical_rule_files,
    provider_specialty_procedure_compatible,
)


@dataclass(frozen=True)
class FraudInjectionConfig:
    schema_version: str = "2.0"
    random_seed: int = 3030
    observation_start_date: str | None = None
    observation_end_date: str | None = None
    target_requested_mutation_event_rate: float | None = None
    requested_mutation_event_denominator: int | None = None
    allocation_basis: str = "explicit_mechanism_counts"
    composition_allocation_basis: str = "explicit_mechanism_counts"
    fraud_type_weights: dict[str, float] = field(default_factory=dict)
    fraud_difficulty_scenario: str = "legacy"
    upcoding_max_amount_multiplier: float | None = None
    drug_overprescribing_max_amount_multiplier: float | None = None
    near_duplicate_max_amount_multiplier: float | None = None
    near_duplicate_quantity_perturbation_probability: float | None = None
    overuse_peer_rate_multiplier: float | None = None
    overuse_max_tests_per_claim: int | None = None
    require_clinical_compatibility: bool = False
    duplicate_billing_count: int = 1000
    upcoding_count: int = 1000
    excessive_testing_count: int = 1000
    drug_overprescribing_count: int = 1000
    dpc_severity_upcoding_count: int = 500
    phantom_billing_count: int = 0
    unbundling_count: int = 0
    provider_collusion_count: int = 0
    duplicate_near_claim_count: int = 0
    duplicate_day_window: int = 7
    cost_yen_per_point: int = 10
    max_mutations_per_claim: int = 1
    allow_multi_fraud_claims: bool = False
    experiment_mode: str = "smoke"
    minimum_fraud_labels: int = 0
    minimum_fraud_labels_per_type: int = 0

    def __post_init__(self) -> None:
        normalized_observation_dates: dict[str, pd.Timestamp] = {}
        for name in ("observation_start_date", "observation_end_date"):
            value = getattr(self, name)
            if value is None:
                continue
            try:
                normalized = pd.Timestamp(value).normalize()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a valid date when supplied.") from exc
            if pd.isna(normalized):
                raise ValueError(f"{name} must be a valid date when supplied.")
            normalized_observation_dates[name] = normalized
            object.__setattr__(self, name, normalized.strftime("%Y-%m-%d"))
        if (
            "observation_start_date" in normalized_observation_dates
            and "observation_end_date" in normalized_observation_dates
            and normalized_observation_dates["observation_start_date"]
            > normalized_observation_dates["observation_end_date"]
        ):
            raise ValueError(
                "observation_start_date must be on or before observation_end_date."
            )
        normalized_weights = {
            str(fraud_type): float(weight)
            for fraud_type, weight in dict(self.fraud_type_weights or {}).items()
        }
        object.__setattr__(self, "fraud_type_weights", normalized_weights)
        if any(not np.isfinite(weight) or weight < 0 for weight in normalized_weights.values()):
            raise ValueError("fraud_type_weights must be finite and non-negative.")
        valid_scenarios = {"legacy", "corrected_primary", "harder_challenge"}
        if self.fraud_difficulty_scenario not in valid_scenarios:
            raise ValueError(
                "fraud_difficulty_scenario must be legacy, corrected_primary, or harder_challenge."
            )
        if self.fraud_difficulty_scenario != "legacy":
            object.__setattr__(self, "require_clinical_compatibility", True)
        for name in (
            "upcoding_max_amount_multiplier",
            "drug_overprescribing_max_amount_multiplier",
            "near_duplicate_max_amount_multiplier",
            "overuse_peer_rate_multiplier",
        ):
            value = getattr(self, name)
            if value is not None and float(value) < 1.0:
                raise ValueError(f"{name} must be at least 1.0 when supplied.")
        probability = self.near_duplicate_quantity_perturbation_probability
        if probability is not None and not 0 <= float(probability) <= 1:
            raise ValueError(
                "near_duplicate_quantity_perturbation_probability must be between 0 and 1."
            )
        if self.overuse_max_tests_per_claim is not None and int(self.overuse_max_tests_per_claim) <= 0:
            raise ValueError("overuse_max_tests_per_claim must be positive when supplied.")


class FraudInjectionEngine:
    SCHEMA_VERSION = "2.0"
    DIFFICULTY_PROFILES = {
        "legacy": {
            # Legacy retains its historical soft preference for <=5x
            # upcoding candidates, but has no claimed hard amount ceiling.
            "upcoding_max_amount_multiplier": None,
            "drug_overprescribing_max_amount_multiplier": None,
            "near_duplicate_max_amount_multiplier": None,
            "near_duplicate_quantity_perturbation_probability": 0.35,
            "overuse_peer_rate_multiplier": 1.5,
            "overuse_max_tests_per_claim": None,
        },
        "corrected_primary": {
            "upcoding_max_amount_multiplier": 2.0,
            "drug_overprescribing_max_amount_multiplier": 3.0,
            "near_duplicate_max_amount_multiplier": 1.5,
            "near_duplicate_quantity_perturbation_probability": 0.20,
            "overuse_peer_rate_multiplier": 1.25,
            "overuse_max_tests_per_claim": 2,
        },
        "harder_challenge": {
            "upcoding_max_amount_multiplier": 1.5,
            "drug_overprescribing_max_amount_multiplier": 1.75,
            "near_duplicate_max_amount_multiplier": 1.25,
            "near_duplicate_quantity_perturbation_probability": 0.10,
            "overuse_peer_rate_multiplier": 1.10,
            "overuse_max_tests_per_claim": 1,
        },
    }
    FRAUD_FAMILY_BY_MECHANISM = {
        "duplicate_billing": "duplicate_billing",
        "duplicate_near_claim": "duplicate_billing",
        "upcoding": "upcoding",
        "excessive_testing": "excessive_testing",
        "drug_overprescribing": "drug_overprescribing",
        "dpc_severity_upcoding": "dpc_severity_upcoding",
        "phantom_billing": "phantom_billing",
        "unbundling": "unbundling",
        "provider_collusion": "provider_collusion",
    }
    REQUESTED_UNIT_BY_MECHANISM = {
        "duplicate_billing": "claim_procedure_mutation_event",
        "duplicate_near_claim": "inserted_claim_mutation_event",
        "upcoding": "claim_procedure_mutation_event",
        "excessive_testing": "provider_mutation_event",
        "drug_overprescribing": "claim_or_drug_mutation_event",
        "dpc_severity_upcoding": "claim_dpc_mutation_event",
        "phantom_billing": "inserted_claim_mutation_event",
        "unbundling": "claim_procedure_mutation_event",
        "provider_collusion": "inserted_claim_mutation_event",
    }
    SUBTYPES_BY_MECHANISM = {
        "duplicate_billing": ("exact_duplicate", "same_family_duplicate", "adjacent_month_duplicate"),
        "duplicate_near_claim": ("near_duplicate_claim",),
        "upcoding": ("higher_cost_same_family",),
        "excessive_testing": ("provider_level_peer_outlier",),
        "drug_overprescribing": (
            "excess_days_supply",
            "early_refill",
            "duplicate_therapeutic_class",
            "high_cost_substitution",
            "diagnosis_incompatible_prescribing",
        ),
        "dpc_severity_upcoding": ("valid_dpc_table_transition",),
        "phantom_billing": ("artificial_short_episode",),
        "unbundling": ("bundle_to_components",),
        "provider_collusion": ("shared_patient_cluster",),
    }
    DPC_CODE_COLUMNS = ("classification_code", "dpc_code_family", "dpc_code", "mdc_code")
    FRAUD_LABEL_COLUMNS = [
        "fraud_label_id", "claim_id", "patient_id", "provider_id", "fraud_flag", "is_fraud",
        "fraud_type", "fraud_subtype", "fraud_rule_id", "rule_version", "fraud_severity",
        "fraud_amount_points", "fraud_amount_yen", "mutation_id", "evidence_table",
        "evidence_key", "label_confidence", "injected_at_stage", "explanation",
        "schema_version", "fraud_mechanism", "fraud_family", "mutation_event_id",
        "source_claim_id", "inserted_claim_flag", "affected_entity_type", "affected_entity_id",
        "requested_unit_definition", "clean_total_points", "injected_total_points",
        "independently_recomputed_delta_points", "independently_recomputed_delta_yen",
        "counterfactual_reconciliation_status",
        "fraud_difficulty_scenario", "configured_amount_multiplier_upper_bound",
        "configured_near_duplicate_quantity_perturbation_probability",
        "configured_overuse_peer_rate_multiplier", "configured_overuse_max_tests_per_claim",
        "clinical_compatibility_enforced",
    ]
    MUTATION_AUDIT_COLUMNS = [
        "mutation_id", "fraud_type", "table_name", "primary_key", "claim_id",
        "patient_id", "provider_id", "before_value", "after_value", "delta_points",
        "delta_yen", "changed_column", "before_json", "after_json", "clean_row_hash",
        "fraud_row_hash", "counterfactual_claim_total_before",
        "counterfactual_claim_total_after", "mutation_reason", "rule_version", "seed",
        "subtype_evidence", "baseline_test_rate", "post_injection_test_rate",
        "peer_group_p95", "affected_claim_count", "old_dpc_code", "new_dpc_code",
        "old_points", "new_points", "transition_type", "skip_reason",
        "prior_patient_provider_visits", "episode_duration", "amount_percentile",
        "provider_phantom_count", "component_codes", "original_bundle_code",
        "original_points", "component_total_points", "clean_cluster_density",
        "fraud_cluster_density", "shared_patient_count", "provider_count",
        "repeated_claim_window_days",
        "schema_version", "fraud_mechanism", "fraud_family", "fraud_subtype",
        "mutation_event_id", "source_claim_id", "inserted_claim_flag",
        "affected_entity_type", "affected_entity_id", "requested_unit_definition",
        "clean_total_points", "injected_total_points",
        "independently_recomputed_delta_points", "independently_recomputed_delta_yen",
        "counterfactual_reconciliation_status",
        "fraud_difficulty_scenario", "configured_amount_multiplier_upper_bound",
        "configured_near_duplicate_quantity_perturbation_probability",
        "configured_overuse_peer_rate_multiplier", "configured_overuse_max_tests_per_claim",
        "clinical_compatibility_enforced",
    ]
    PLAN_COLUMNS = [
        "fraud_type", "requested_count", "eligible_count", "planned_count",
        "skipped_count", "skip_reason", "actual_label_count",
        "actual_mutation_count", "actual_unique_claim_count",
        "actual_delta_points_sum", "actual_delta_yen_sum",
        "actual_success_rate", "actual_shortfall_reason",
        "schema_version", "fraud_mechanism", "fraud_family",
        "requested_unit_definition", "allocation_basis",
        "composition_allocation_basis", "fraud_type_weight", "fraud_type_weight_share",
        "attempted_mutation_count",
        "successful_mutation_event_count", "failed_mutation_count",
        "inserted_claim_count", "actual_unique_patient_count",
        "actual_unique_provider_count", "independently_recomputed_delta_points",
        "independently_recomputed_delta_yen", "reconciliation_status",
        "fraud_difficulty_scenario", "configured_amount_multiplier_upper_bound",
        "configured_near_duplicate_quantity_perturbation_probability",
        "configured_overuse_peer_rate_multiplier", "configured_overuse_max_tests_per_claim",
        "clinical_compatibility_enforced",
    ]
    VALID_FRAUD_TYPES = {
        "duplicate_billing",
        "upcoding",
        "excessive_testing",
        "drug_overprescribing",
        "dpc_severity_upcoding",
        "phantom_billing",
        "unbundling",
        "provider_collusion",
        "duplicate_near_claim",
    }

    def __init__(
        self,
        synthetic_dir: str | Path,
        clean_dir: Optional[str | Path] = None,
        fraud_dir: Optional[str | Path] = None,
        config: Optional[FraudInjectionConfig] = None,
    ) -> None:
        self.synthetic_dir = Path(synthetic_dir)
        self.clean_dir = Path(clean_dir) if clean_dir else self.synthetic_dir / "clean"
        self.fraud_dir = Path(fraud_dir) if fraud_dir else self.synthetic_dir / "fraud_injected"
        self.config = config or FraudInjectionConfig()
        self._validate_difficulty_configuration()
        self.rng = np.random.default_rng(self.config.random_seed)
        self.required_files = [
            "patients.csv", "providers.csv", "provider_specialties.csv", "episodes.csv",
            "claims.csv", "claim_diagnoses.csv", "claim_procedures.csv", "claim_drugs.csv", "claim_dpc.csv",
        ]
        self._assert_files_exist([self.synthetic_dir / name for name in self.required_files])

    def generate(self) -> pd.DataFrame:
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        self.fraud_dir.mkdir(parents=True, exist_ok=True)

        tables = self._load_tables()
        self._initialize_patient_birth_year_index(tables)
        self._validate_claim_age_consistency(tables)
        self._validate_all_diagnosis_age_compatibility(tables)
        self._initialize_observation_window(tables)
        self._validate_observation_window(tables, scope="clean")
        self._validate_episode_date_consistency(tables, scope="clean")
        self._validate_procedure_service_dates_within_episode(tables, scope="clean")
        self._validate_drug_prescription_dates_match_claims(tables, scope="clean")
        self._clean_claim_ids = set(tables["claims"]["claim_id"].astype(str))
        self._clean_claim_totals = self._relational_claim_totals(tables)
        self._clean_phantom_procedure_template = (
            self._select_phantom_procedure_template(tables["claim_procedures"])
        )
        self._write_tables(tables, self.clean_dir)
        fraud_tables = {name: df.copy() for name, df in tables.items()}
        injection_plan = self._build_injection_plan(fraud_tables)
        self._planned_counts = dict(zip(injection_plan["fraud_type"], injection_plan["planned_count"]))

        labels: list[dict[str, object]] = []
        audit_rows: list[dict[str, object]] = []
        provider_labels: list[dict[str, object]] = []
        self._audit_rows = audit_rows
        self._candidate_skip_rows: list[dict[str, object]] = []
        self._claim_mutation_counts: dict[str, int] = {}
        self._initialize_id_allocators(fraud_tables)
        self._initialize_child_claim_index(fraud_tables)
        self._initialize_temporal_row_indexes(fraud_tables)
        self._initialize_episode_position_index(fraud_tables)
        self._inject_dpc_severity_upcoding(fraud_tables, labels)
        self._inject_duplicate_billing(fraud_tables, labels)
        self._inject_near_duplicate_claims(fraud_tables, labels)
        self._inject_upcoding(fraud_tables, labels)
        self._inject_excessive_testing(fraud_tables, labels)
        self._inject_drug_overprescribing(fraud_tables, labels)
        self._inject_phantom_billing(fraud_tables, labels)
        self._inject_unbundling(fraud_tables, labels)
        self._inject_provider_collusion(fraud_tables, labels, provider_labels)
        self._recompute_claim_totals(fraud_tables)

        fraud_labels = pd.DataFrame.from_records(labels, columns=self.FRAUD_LABEL_COLUMNS)
        mutation_audit = pd.DataFrame.from_records(audit_rows, columns=self.MUTATION_AUDIT_COLUMNS)
        candidate_skips = pd.DataFrame.from_records(
            getattr(self, "_candidate_skip_rows", []),
            columns=[
                "fraud_type", "claim_id", "patient_id", "provider_id",
                "candidate_table", "candidate_key", "skip_reason", "stage",
            ],
        )
        counterfactual_audit = self._build_counterfactual_delta_audit(tables, fraud_tables, fraud_labels)
        fraud_labels, mutation_audit = self._apply_independent_counterfactual_deltas(
            fraud_labels,
            mutation_audit,
            counterfactual_audit,
        )
        injection_plan = self._reconcile_injection_plan(
            injection_plan,
            fraud_labels,
            mutation_audit,
            counterfactual_audit,
        )
        mechanism_reconciliation = self._build_mechanism_reconciliation(
            injection_plan,
            fraud_labels,
            mutation_audit,
            counterfactual_audit,
        )
        subtype_reconciliation = self._build_subtype_reconciliation(
            injection_plan,
            fraud_labels,
            mutation_audit,
            counterfactual_audit,
        )
        prevalence_reconciliation = self._build_prevalence_reconciliation(
            tables,
            fraud_tables,
            injection_plan,
            fraud_labels,
            mutation_audit,
        )
        provider_fraud_labels = pd.DataFrame.from_records(
            provider_labels,
            columns=["provider_id", "is_fraud", "fraud_type", "fraud_severity", "mutation_count", "label_confidence"],
        )
        self._validate_outputs(
            fraud_tables,
            fraud_labels,
            tables,
            counterfactual_audit=counterfactual_audit,
            mechanism_reconciliation=mechanism_reconciliation,
        )
        self._write_tables(fraud_tables, self.fraud_dir)
        injection_plan.to_csv(self.fraud_dir / "fraud_injection_plan.csv", index=False, encoding="utf-8-sig")
        injection_plan.to_csv(self.synthetic_dir / "fraud_injection_plan.csv", index=False, encoding="utf-8-sig")
        candidate_skips.to_csv(self.fraud_dir / "fraud_candidate_audit.csv", index=False, encoding="utf-8-sig")
        candidate_skips.to_csv(self.synthetic_dir / "fraud_candidate_audit.csv", index=False, encoding="utf-8-sig")
        fraud_labels.to_csv(self.fraud_dir / "fraud_labels.csv", index=False, encoding="utf-8-sig")
        fraud_labels.to_csv(self.synthetic_dir / "fraud_labels.csv", index=False, encoding="utf-8-sig")
        mutation_audit.to_csv(self.fraud_dir / "fraud_mutation_audit.csv", index=False, encoding="utf-8-sig")
        mutation_audit.to_csv(self.synthetic_dir / "fraud_mutation_audit.csv", index=False, encoding="utf-8-sig")
        self._write_reconciliation_artifacts(
            mechanism_reconciliation,
            subtype_reconciliation,
            prevalence_reconciliation,
            counterfactual_audit,
        )
        if not provider_fraud_labels.empty:
            provider_fraud_labels.to_csv(self.fraud_dir / "provider_fraud_labels.csv", index=False, encoding="utf-8-sig")
            provider_fraud_labels.to_csv(self.synthetic_dir / "provider_fraud_labels.csv", index=False, encoding="utf-8-sig")
        return fraud_labels

    def _build_injection_plan(self, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        requested = self._requested_counts()
        eligible = self._eligible_counts(tables)
        resolved_weights = {
            fraud_type: float(
                self.config.fraud_type_weights.get(
                    fraud_type,
                    1.0 if int(requested_count) > 0 else 0.0,
                )
            )
            for fraud_type, requested_count in requested.items()
        }
        weight_total = sum(resolved_weights.values())
        rows = []
        for fraud_type, requested_count in requested.items():
            eligible_count = int(eligible.get(fraud_type, 0))
            planned_count = min(int(requested_count), eligible_count)
            skipped_count = max(int(requested_count) - planned_count, 0)
            if int(requested_count) <= 0:
                reason = "not_requested"
            elif eligible_count <= 0:
                reason = "no_eligible_candidates"
            elif skipped_count > 0:
                reason = "candidate_limited"
            else:
                reason = ""
            rows.append(
                {
                    "fraud_type": fraud_type,
                    "schema_version": str(self.config.schema_version),
                    "fraud_mechanism": fraud_type,
                    "fraud_family": self._fraud_family(fraud_type),
                    "requested_unit_definition": self._requested_unit_definition(fraud_type),
                    "allocation_basis": str(self.config.allocation_basis),
                    "composition_allocation_basis": str(
                        self.config.composition_allocation_basis
                    ),
                    "fraud_type_weight": resolved_weights[fraud_type],
                    "fraud_type_weight_share": (
                        round(resolved_weights[fraud_type] / weight_total, 10)
                        if weight_total > 0
                        else 0.0
                    ),
                    "requested_count": int(requested_count),
                    "eligible_count": eligible_count,
                    "planned_count": int(planned_count),
                    "skipped_count": int(skipped_count),
                    "skip_reason": reason,
                    "actual_label_count": 0,
                    "actual_mutation_count": 0,
                    "actual_unique_claim_count": 0,
                    "actual_delta_points_sum": 0.0,
                    "actual_delta_yen_sum": 0,
                    "actual_success_rate": 0.0,
                    "actual_shortfall_reason": "",
                    "attempted_mutation_count": 0,
                    "successful_mutation_event_count": 0,
                    "failed_mutation_count": 0,
                    "inserted_claim_count": 0,
                    "actual_unique_patient_count": 0,
                    "actual_unique_provider_count": 0,
                    "independently_recomputed_delta_points": 0.0,
                    "independently_recomputed_delta_yen": 0,
                    "reconciliation_status": "PASS",
                    "fraud_difficulty_scenario": str(self.config.fraud_difficulty_scenario),
                    "configured_amount_multiplier_upper_bound": self._amount_multiplier_upper_bound(fraud_type),
                    "configured_near_duplicate_quantity_perturbation_probability": (
                        self._difficulty_value("near_duplicate_quantity_perturbation_probability")
                    ),
                    "configured_overuse_peer_rate_multiplier": self._difficulty_value(
                        "overuse_peer_rate_multiplier"
                    ),
                    "configured_overuse_max_tests_per_claim": self._difficulty_value(
                        "overuse_max_tests_per_claim"
                    ),
                    "clinical_compatibility_enforced": int(self._clinical_compatibility_enforced()),
                }
            )
        return pd.DataFrame(rows, columns=self.PLAN_COLUMNS)

    def _reconcile_injection_plan(
        self,
        plan: pd.DataFrame,
        labels: pd.DataFrame,
        audit: pd.DataFrame,
        counterfactual_audit: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        out = plan.copy()
        counterfactual_audit = counterfactual_audit if counterfactual_audit is not None else pd.DataFrame()
        for idx, row in out.iterrows():
            fraud_type = str(row["fraud_type"])
            planned = int(row.get("planned_count", 0))
            label_subset = self._labels_for_plan_type(labels, fraud_type)
            actual_labels = int(len(label_subset))
            if not audit.empty and not label_subset.empty and "mutation_id" in audit.columns:
                actual_mutations = int(audit["mutation_id"].astype(str).isin(label_subset["mutation_id"].astype(str)).sum())
            else:
                actual_mutations = 0
            event_column = "mutation_event_id" if "mutation_event_id" in label_subset.columns else "mutation_id"
            successful_events = int(label_subset[event_column].dropna().astype(str).nunique()) if not label_subset.empty else 0
            attempted_events = int(planned)
            failed_events = max(attempted_events - successful_events, 0)
            independent_subset = (
                counterfactual_audit[
                    counterfactual_audit.get(
                        "fraud_mechanism",
                        counterfactual_audit.get("fraud_type", pd.Series("", index=counterfactual_audit.index)),
                    ).astype(str).eq(fraud_type)
                ]
                if not counterfactual_audit.empty
                else pd.DataFrame()
            )
            independent_points = float(
                pd.to_numeric(independent_subset.get("independently_recomputed_delta_points", 0), errors="coerce")
                .fillna(0.0)
                .sum()
            ) if not independent_subset.empty else 0.0
            out.loc[idx, "actual_label_count"] = actual_labels
            out.loc[idx, "actual_mutation_count"] = actual_mutations
            out.loc[idx, "actual_unique_claim_count"] = int(label_subset["claim_id"].nunique()) if not label_subset.empty else 0
            out.loc[idx, "actual_unique_patient_count"] = int(label_subset["patient_id"].nunique()) if not label_subset.empty else 0
            out.loc[idx, "actual_unique_provider_count"] = int(label_subset["provider_id"].nunique()) if not label_subset.empty else 0
            out.loc[idx, "inserted_claim_count"] = int(
                label_subset.loc[pd.to_numeric(label_subset.get("inserted_claim_flag", 0), errors="coerce").fillna(0).astype(int).eq(1), "claim_id"].nunique()
            ) if not label_subset.empty else 0
            out.loc[idx, "attempted_mutation_count"] = attempted_events
            out.loc[idx, "successful_mutation_event_count"] = successful_events
            out.loc[idx, "failed_mutation_count"] = failed_events
            out.loc[idx, "actual_delta_points_sum"] = round(independent_points, 2)
            out.loc[idx, "actual_delta_yen_sum"] = int(round(independent_points * self.config.cost_yen_per_point))
            out.loc[idx, "independently_recomputed_delta_points"] = round(independent_points, 2)
            out.loc[idx, "independently_recomputed_delta_yen"] = int(round(independent_points * self.config.cost_yen_per_point))
            out.loc[idx, "actual_success_rate"] = round(successful_events / planned, 6) if planned else 0.0
            if successful_events < planned:
                if int(row.get("eligible_count", 0)) < int(row.get("requested_count", 0)):
                    reason = str(row.get("skip_reason", "candidate_limited") or "candidate_limited")
                else:
                    reason = "mutation_validation_or_label_guardrail"
                out.loc[idx, "actual_shortfall_reason"] = reason
            accounting_ok = (
                int(row.get("requested_count", 0)) == int(row.get("planned_count", 0)) + int(row.get("skipped_count", 0))
                and attempted_events == successful_events + failed_events
                and successful_events <= planned
            )
            if not independent_subset.empty and "reconciliation_status" in independent_subset.columns:
                accounting_ok = accounting_ok and not independent_subset["reconciliation_status"].astype(str).str.startswith("FAIL").any()
            out.loc[idx, "reconciliation_status"] = "PASS" if accounting_ok else "FAIL"
        return out[self.PLAN_COLUMNS]

    @staticmethod
    def _labels_for_plan_type(labels: pd.DataFrame, fraud_type: str) -> pd.DataFrame:
        if labels.empty:
            return labels
        if "fraud_mechanism" in labels.columns:
            return labels[labels["fraud_mechanism"].astype(str) == fraud_type].copy()
        if fraud_type == "duplicate_near_claim" and "fraud_subtype" in labels.columns:
            return labels[labels["fraud_subtype"].astype(str) == "near_duplicate_claim"].copy()
        subset = labels[labels["fraud_type"].astype(str) == fraud_type].copy()
        if fraud_type == "duplicate_billing" and "fraud_subtype" in subset.columns:
            subset = subset[subset["fraud_subtype"].astype(str) != "near_duplicate_claim"].copy()
        return subset

    def _requested_counts(self) -> dict[str, int]:
        return {
            "duplicate_billing": int(self.config.duplicate_billing_count),
            "duplicate_near_claim": int(self.config.duplicate_near_claim_count),
            "upcoding": int(self.config.upcoding_count),
            "excessive_testing": int(self.config.excessive_testing_count),
            "drug_overprescribing": int(self.config.drug_overprescribing_count),
            "dpc_severity_upcoding": int(self.config.dpc_severity_upcoding_count),
            "phantom_billing": int(self.config.phantom_billing_count),
            "unbundling": int(self.config.unbundling_count),
            "provider_collusion": int(self.config.provider_collusion_count),
        }

    def _eligible_counts(self, tables: dict[str, pd.DataFrame]) -> dict[str, int]:
        claims = tables["claims"]
        procedures = tables["claim_procedures"]
        drugs = tables["claim_drugs"]
        dpc = tables["claim_dpc"]
        providers = tables["providers"]
        non_dpc_claims = claims[claims["claim_type"].astype(str) != "dpc"]
        near_duplicate_eligible = claims[
            claims["claim_id"].astype(str).isin(procedures["claim_id"].astype(str))
            | claims["claim_id"].astype(str).isin(drugs["claim_id"].astype(str))
            | claims["claim_id"].astype(str).isin(dpc["claim_id"].astype(str))
        ]
        return {
            "duplicate_billing": int(len(procedures)),
            "duplicate_near_claim": int(len(near_duplicate_eligible)),
            "upcoding": int((pd.to_numeric(procedures.get("is_surgery", 0), errors="coerce").fillna(0).astype(int) == 0).sum()) if not procedures.empty else 0,
            "excessive_testing": int(non_dpc_claims["provider_id"].nunique()) if not non_dpc_claims.empty else 0,
            "drug_overprescribing": int(len(drugs)),
            "dpc_severity_upcoding": int(len(dpc)),
            "phantom_billing": int(len(claims)),
            "unbundling": int(procedures["procedure_category"].astype(str).isin(["laboratory", "imaging", "treatment"]).sum()) if not procedures.empty and "procedure_category" in procedures.columns else 0,
            "provider_collusion": int(max(len(providers) // 3, 0)),
        }

    def _planned_count(self, fraud_type: str) -> int:
        planned = getattr(self, "_planned_counts", None)
        if planned is None:
            return self._requested_counts().get(fraud_type, 0)
        return int(planned.get(fraud_type, 0))

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        return {
            name: pd.read_csv(self.synthetic_dir / f"{name}.csv", dtype=self._dtype_for(name))
            for name in [
                "patients", "providers", "provider_specialties", "episodes", "claims",
                "claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc",
            ]
        }

    def _procedure_master(self) -> pd.DataFrame:
        cached = getattr(self, "_procedure_master_cache", None)
        if cached is not None:
            return cached
        path = Path(__file__).resolve().parents[3] / "data" / "medical_action_master.csv"
        if not path.exists():
            self._procedure_master_cache = pd.DataFrame()
            return self._procedure_master_cache
        master = pd.read_csv(path, dtype={"medical_action_code": "string"}, low_memory=False)
        required = {"medical_action_code", "short_name_ja", "points"}
        if not required.issubset(master.columns):
            self._procedure_master_cache = pd.DataFrame()
            return self._procedure_master_cache
        out = master[["medical_action_code", "short_name_ja", "points"]].copy()
        out["points"] = pd.to_numeric(out["points"], errors="coerce").fillna(0.0)
        out = out[(out["points"] > 0) & out["short_name_ja"].notna()].drop_duplicates("medical_action_code")
        out["procedure_category"] = out["short_name_ja"].map(self._infer_procedure_category)
        out["procedure_family"] = out["procedure_category"].map(self._procedure_family)
        out["care_setting_compatibility"] = out["procedure_category"].map(
            lambda category: "inpatient" if category == "inpatient_base" else "both"
        )
        out = out.rename(
            columns={
                "medical_action_code": "procedure_code",
                "short_name_ja": "procedure_name_ja",
                "points": "points_per_unit",
            }
        )
        out["procedure_name_en"] = out["procedure_category"].astype(str).str.replace("_", " ").str.title()
        self._procedure_master_cache = out.reset_index(drop=True)
        return self._procedure_master_cache

    def _dpc_points_master(self) -> pd.DataFrame:
        cached = getattr(self, "_dpc_points_master_cache", None)
        if cached is not None:
            return cached
        dpc_dir = Path(__file__).resolve().parents[3] / "data" / "dpc_sheets"
        conv_path = dpc_dir / "12_conversion_table.csv"
        points_path = dpc_dir / "11_dpc_points_table.csv"
        if not conv_path.exists() or not points_path.exists():
            self._dpc_points_master_cache = pd.DataFrame()
            return self._dpc_points_master_cache
        conv = pd.read_csv(
            conv_path,
            dtype={
                "dpc_code": "string",
                "mdc_code": "string",
                "classification_code": "string",
                "surgery_flag": "string",
                "procedure_1_flag": "string",
                "procedure_2_flag": "string",
                "defined_comorbidity_flag": "string",
            },
        )
        points = pd.read_csv(points_path, dtype={"dpc_code": "string"})
        conv_cols = [
            "dpc_code", "mdc_code", "classification_code", "surgery_flag",
            "procedure_1_flag", "procedure_2_flag", "defined_comorbidity_flag",
        ]
        point_cols = [
            "dpc_code", "hospital_days_period_1", "hospital_days_period_2", "hospital_days_period_3",
            "points_period_1", "points_period_2", "points_period_3",
        ]
        out = conv[conv_cols].drop_duplicates().merge(points[point_cols], on="dpc_code", how="inner")
        for col in ["points_period_1", "points_period_2", "points_period_3"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=["points_period_1", "points_period_2", "points_period_3"])
        self._dpc_points_master_cache = out.reset_index(drop=True)
        return self._dpc_points_master_cache

    def _drug_master(self) -> pd.DataFrame:
        cached = getattr(self, "_drug_master_cache", None)
        if cached is not None:
            return cached
        path = Path(__file__).resolve().parents[3] / "data" / "drug_master.csv"
        if not path.exists():
            self._drug_master_cache = pd.DataFrame()
            return self._drug_master_cache
        master = pd.read_csv(path, dtype={"drug_code": "string"}, low_memory=False)
        required = {"drug_code", "drug_name_ja", "unit_name_ja", "unit_price_numeric"}
        if not required.issubset(master.columns):
            self._drug_master_cache = pd.DataFrame()
            return self._drug_master_cache
        out = master[["drug_code", "drug_name_ja", "unit_name_ja", "unit_price_numeric"]].copy()
        if "general_name_ja" in master.columns:
            out["general_name_ja"] = master["general_name_ja"]
        out["unit_price_numeric"] = pd.to_numeric(out["unit_price_numeric"], errors="coerce").fillna(0.0)
        out = out[(out["unit_price_numeric"] > 0) & out["drug_name_ja"].notna()].drop_duplicates("drug_code")
        out["search_text"] = out["drug_name_ja"].astype(str) + " " + out.get("general_name_ja", pd.Series("", index=out.index)).fillna("").astype(str)
        out["drug_class"] = out["search_text"].map(self._infer_drug_class)
        out = out[out["drug_class"].astype(str) != ""].copy()
        out["therapeutic_class"] = out["drug_class"].map(self._therapeutic_class)
        out["route"] = out["drug_class"].map(lambda cls: "inhaled" if cls == "respiratory" else "oral")
        out["points_per_unit"] = (out["unit_price_numeric"] / self.config.cost_yen_per_point).clip(lower=0.1).round(2)
        self._drug_master_cache = out.reset_index(drop=True)
        return self._drug_master_cache

    @staticmethod
    def _dtype_for(name: str) -> dict[str, str]:
        id_cols = {
            "patients": {"patient_id": "string"},
            "providers": {"provider_id": "string"},
            "provider_specialties": {"provider_id": "string"},
            "episodes": {"episode_id": "string", "patient_id": "string", "provider_id": "string"},
            "claims": {
                "claim_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "episode_id": "string",
                "primary_diagnosis_code": "string",
            },
            "claim_diagnoses": {
                "claim_diagnosis_id": "string",
                "claim_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "diagnosis_code": "string",
                "icd10_code": "string",
            },
            "claim_procedures": {
                "claim_procedure_id": "string",
                "claim_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "procedure_code": "string",
            },
            "claim_drugs": {"claim_drug_id": "string", "claim_id": "string", "patient_id": "string", "provider_id": "string", "drug_code": "string"},
            "claim_dpc": {
                "claim_dpc_id": "string",
                "claim_id": "string",
                "patient_id": "string",
                "provider_id": "string",
                "classification_code": "string",
                "dpc_code_family": "string",
                "dpc_code": "string",
                "mdc_code": "string",
            },
        }
        return id_cols.get(name, {})

    def _write_tables(self, tables: dict[str, pd.DataFrame], destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(destination / f"{name}.csv", index=False, encoding="utf-8-sig")

    def _initialize_id_allocators(self, tables: dict[str, pd.DataFrame]) -> None:
        claims = tables.get("claims", pd.DataFrame())
        self._allocated_claim_ids = set(claims.get("claim_id", pd.Series(dtype=str)).dropna().astype(str))
        self._claim_id_counter = self._max_prefixed_id(self._allocated_claim_ids, "CL")
        episodes = tables.get("episodes", pd.DataFrame())
        self._allocated_episode_ids = set(
            episodes.get("episode_id", pd.Series(dtype=str)).dropna().astype(str)
        )
        self._episode_id_counter = self._max_prefixed_id(
            self._allocated_episode_ids,
            "E",
        )
        self._allocated_child_ids: dict[str, set[str]] = {}
        self._child_id_counters: dict[str, int] = {}
        for table_name, id_col, prefix in [
            ("claim_diagnoses", "claim_diagnosis_id", "CDX"),
            ("claim_procedures", "claim_procedure_id", "CPR"),
            ("claim_drugs", "claim_drug_id", "CDR"),
            ("claim_dpc", "claim_dpc_id", "DPC"),
        ]:
            table = tables.get(table_name, pd.DataFrame())
            values = set(table.get(id_col, pd.Series(dtype=str)).dropna().astype(str))
            self._allocated_child_ids[id_col] = values
            self._child_id_counters[id_col] = self._max_prefixed_id(values, prefix)

    def _initialize_child_claim_index(self, tables: dict[str, pd.DataFrame]) -> None:
        self._child_claim_index: dict[str, dict[str, pd.Index]] = {}
        for table_name in ["claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc"]:
            table = tables.get(table_name, pd.DataFrame())
            if table.empty or "claim_id" not in table.columns:
                self._child_claim_index[table_name] = {}
                continue
            self._child_claim_index[table_name] = {
                str(claim_id): group.index
                for claim_id, group in table.groupby(table["claim_id"].astype(str), sort=False)
            }

    def _initialize_temporal_row_indexes(
        self,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        """Index parent rows once for constant-time temporal mutations."""

        self._claim_row_index = self._unique_row_index(
            tables.get("claims", pd.DataFrame()),
            "claim_id",
        )
        self._episode_row_index = self._unique_row_index(
            tables.get("episodes", pd.DataFrame()),
            "episode_id",
        )

    @staticmethod
    def _unique_row_index(table: pd.DataFrame, id_column: str) -> dict[str, object]:
        if table.empty or id_column not in table.columns:
            return {}
        identifiers = table[id_column].astype(str)
        if identifiers.duplicated().any() or table.index.duplicated().any():
            raise ValueError(
                f"Temporal row indexing requires unique {id_column} values and row indexes."
            )
        return dict(zip(identifiers, table.index, strict=True))

    def _row_by_id(
        self,
        tables: dict[str, pd.DataFrame],
        table_name: str,
        id_column: str,
        identifier: object,
        index_attribute: str,
    ) -> pd.Series | None:
        table = tables.get(table_name, pd.DataFrame())
        if table.empty or id_column not in table.columns:
            return None
        identifier_text = str(identifier)
        row_index = getattr(self, index_attribute, None)
        if row_index is None:
            matches = table.index[table[id_column].astype(str).eq(identifier_text)]
            if len(matches) != 1:
                return None
            index = matches[0]
        else:
            index = row_index.get(identifier_text)
            if index is None:
                return None
        try:
            row = table.loc[index]
        except KeyError:
            return None
        return row if isinstance(row, pd.Series) else None

    def _claim_row_by_id(
        self,
        tables: dict[str, pd.DataFrame],
        claim_id: object,
    ) -> pd.Series | None:
        return self._row_by_id(
            tables,
            "claims",
            "claim_id",
            claim_id,
            "_claim_row_index",
        )

    def _episode_row_by_id(
        self,
        tables: dict[str, pd.DataFrame],
        episode_id: object,
    ) -> pd.Series | None:
        return self._row_by_id(
            tables,
            "episodes",
            "episode_id",
            episode_id,
            "_episode_row_index",
        )

    @staticmethod
    def _max_prefixed_id(values: Iterable[object], prefix: str) -> int:
        max_seen = 0
        for value in values:
            text = str(value)
            if text.startswith(prefix) and text[len(prefix):].isdigit():
                max_seen = max(max_seen, int(text[len(prefix):]))
        return max_seen

    def _inject_duplicate_billing(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        procedures = tables["claim_procedures"]
        candidates = self._filter_mutable_claims(procedures)
        planned = self._planned_count("duplicate_billing")
        sample = self._sample_unique_claims(candidates, len(candidates))
        if sample.empty:
            return
        duplicate_rows: list[pd.Series] = []
        label_payloads: list[tuple[pd.Series, str, str | None]] = []
        new_claims: list[dict[str, object]] = []
        new_episodes: list[pd.Series] = []
        staged_diagnoses: list[pd.DataFrame] = []
        subtype_cycle = ["exact_duplicate", "same_family_duplicate", "adjacent_month_duplicate"]
        produced = 0
        for _, original in sample.iterrows():
            if produced >= planned:
                break
            row = original.copy()
            subtype = subtype_cycle[produced % len(subtype_cycle)]
            row["claim_procedure_id"] = self._next_child_ids(tables["claim_procedures"], "claim_procedure_id", "CPR", 1)[0]
            if subtype == "same_family_duplicate":
                family = candidates[candidates["procedure_category"].astype(str) == str(original.get("procedure_category"))]
                alternatives = family[family["procedure_code"].astype(str) != str(original.get("procedure_code"))].sort_values("total_points")
                if not alternatives.empty:
                    replacement = alternatives.iloc[-1]
                    for column in ["procedure_code", "procedure_name_ja", "procedure_name_en", "points_per_unit", "total_points"]:
                        if column in row.index:
                            row[column] = replacement[column]
            elif subtype == "adjacent_month_duplicate":
                source_claim_id = str(original.get("claim_id", ""))
                source_service_date = pd.to_datetime(
                    row.get("service_date"), errors="coerce"
                )
                shifted_service_date = source_service_date + pd.DateOffset(months=1)
                if not self._date_within_observation_window(shifted_service_date):
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "claim_procedures",
                        original.get("claim_procedure_id", ""),
                        "adjacent_month_service_date_outside_clean_observation_window",
                    )
                    continue
                parent_claim = self._claim_row_by_id(tables, source_claim_id)
                if parent_claim is None:
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "claims",
                        original.get("claim_id", ""),
                        "adjacent_month_parent_claim_missing",
                    )
                    continue
                if str(parent_claim.get("claim_type", "")) == "dpc":
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "claims",
                        original.get("claim_id", ""),
                        "adjacent_month_source_claim_is_dpc",
                    )
                    continue
                parent_episode = self._episode_row_by_id(
                    tables,
                    str(parent_claim.get("episode_id", "")),
                )
                if parent_episode is None:
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "episodes",
                        parent_claim.get("episode_id", ""),
                        "adjacent_month_parent_episode_missing",
                    )
                    continue

                new_claim_id = self._next_claim_id(tables, new_claims)
                new_episode_id = self._next_episode_id(tables)
                new_claim = parent_claim.to_dict()
                new_claim["claim_id"] = new_claim_id
                new_claim["episode_id"] = new_episode_id
                new_claim["claim_sequence_in_episode"] = 1
                if "base_points" in new_claim:
                    new_claim["base_points"] = 0.0
                self._set_claim_date_fields(new_claim, shifted_service_date, tables)

                diagnoses = self._prepare_copied_child_rows(
                    tables,
                    "claim_diagnoses",
                    source_claim_id,
                    new_claim_id,
                    "claim_diagnosis_id",
                    "CDX",
                    patient_id=parent_claim.get("patient_id", ""),
                    provider_id=parent_claim.get("provider_id", ""),
                )
                if diagnoses.empty or not self._diagnoses_age_compatible(
                    new_claim,
                    diagnoses,
                ):
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "claim_diagnoses",
                        original.get("claim_id", ""),
                        "adjacent_month_copied_diagnosis_invalid",
                    )
                    continue

                shifted_date_text = shifted_service_date.strftime("%Y-%m-%d")
                row["claim_id"] = new_claim_id
                if "patient_id" in row.index:
                    row["patient_id"] = parent_claim.get("patient_id", "")
                if "provider_id" in row.index:
                    row["provider_id"] = parent_claim.get("provider_id", "")
                row["service_date"] = shifted_date_text
                if "episode_position" in row.index:
                    row["episode_position"] = 1
                prepared = {
                    "claim_diagnoses": diagnoses,
                    "claim_procedures": pd.DataFrame([row]),
                }
                valid, amount, reason = self._validate_prepared_inserted_claim(
                    new_claim,
                    prepared,
                )
                if not valid:
                    self._record_candidate_skip(
                        "duplicate_billing",
                        original.get("claim_id", ""),
                        original.get("patient_id", ""),
                        original.get("provider_id", ""),
                        "claims",
                        original.get("claim_id", ""),
                        f"adjacent_month_{reason}",
                    )
                    continue
                new_claim["total_points"] = round(amount, 2)
                new_claim["total_cost_yen"] = int(
                    round(amount * self.config.cost_yen_per_point)
                )
                if "total_yen" in new_claim:
                    new_claim["total_yen"] = new_claim["total_cost_yen"]
                for alias, value in self._detail_point_aliases(prepared).items():
                    if alias in new_claim:
                        new_claim[alias] = value

                new_episode = parent_episode.copy(deep=True)
                new_episode["episode_id"] = new_episode_id
                new_episode["patient_id"] = parent_claim.get("patient_id", "")
                new_episode["provider_id"] = parent_claim.get("provider_id", "")
                self._set_episode_date_fields(
                    new_episode,
                    shifted_service_date,
                    shifted_service_date,
                )
                # Preserve the clean source episode's ordinary clinical type.
                # The adjacent-month mutation semantics belong only in the
                # fraud-label and mutation-audit artifacts below.
                if "expected_claim_count" in new_episode.index:
                    new_episode["expected_claim_count"] = 1
                if "patient_age_at_episode" in new_episode.index:
                    new_episode["patient_age_at_episode"] = self._patient_age_for_date(
                        str(parent_claim.get("patient_id", "")),
                        shifted_service_date,
                        tables,
                    )
                new_claims.append(new_claim)
                new_episodes.append(new_episode)
                staged_diagnoses.append(diagnoses)
                label_payloads.append((row.copy(), subtype, source_claim_id))
                duplicate_rows.append(row)
                produced += 1
                continue

            duplicate_rows.append(row)
            label_payloads.append((row.copy(), subtype, None))
            produced += 1
        duplicate = pd.DataFrame(duplicate_rows)
        if new_episodes:
            tables["episodes"] = pd.concat(
                [tables["episodes"], pd.DataFrame(new_episodes)],
                ignore_index=True,
            )
        if new_claims:
            tables["claims"] = pd.concat(
                [tables["claims"], pd.DataFrame(new_claims)],
                ignore_index=True,
            )
        if staged_diagnoses:
            tables["claim_diagnoses"] = pd.concat(
                [tables["claim_diagnoses"], *staged_diagnoses],
                ignore_index=True,
            )
        if not duplicate.empty:
            tables["claim_procedures"] = pd.concat(
                [procedures, duplicate],
                ignore_index=True,
            )
        self._initialize_child_claim_index(tables)
        for row, subtype, source_claim_id in label_payloads:
            self._append_label(
                labels, row["claim_id"], row["patient_id"], row["provider_id"],
                "duplicate_billing", subtype, "FRD_DUP_001", "moderate",
                float(row["total_points"]), "procedure duplicate row", "claim_procedures",
                row["claim_procedure_id"], "absent", f"duplicate:{row['procedure_code']}",
                source_claim_id=source_claim_id,
            )

    def _inject_near_duplicate_claims(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        if self._planned_count("duplicate_near_claim") <= 0:
            return
        claims = tables["claims"]
        procedures = tables["claim_procedures"]
        dpc = tables["claim_dpc"]
        eligible = claims[
            claims["claim_id"].astype(str).isin(procedures["claim_id"].astype(str))
            | claims["claim_id"].astype(str).isin(tables["claim_drugs"]["claim_id"].astype(str))
            | claims["claim_id"].astype(str).isin(dpc["claim_id"].astype(str))
        ].copy()
        # A near duplicate must be derived from an otherwise clean source
        # claim. Copying a source changed by an earlier mechanism compounds
        # mutations in the inserted claim even though it receives one label.
        eligible = self._filter_pristine_copy_sources(eligible)
        sample = self._sample(eligible, len(eligible))
        if sample.empty:
            return
        source_claim_totals = getattr(self, "_clean_claim_totals", None)
        if source_claim_totals is None:
            source_claim_totals = self._relational_claim_totals(tables)
        new_claims: list[dict[str, object]] = []
        staged_children: dict[str, list[pd.DataFrame]] = {
            "claim_diagnoses": [],
            "claim_procedures": [],
            "claim_drugs": [],
            "claim_dpc": [],
        }
        produced = 0
        for claim in sample.itertuples(index=False):
            new_claim = claim._asdict()
            new_claim_id = self._next_claim_id(tables, new_claims)
            old_claim_id = str(claim.claim_id)
            source_claim_total = float(
                source_claim_totals.get(
                    old_claim_id,
                    float(getattr(claim, "total_points", 0.0) or 0.0),
                )
            )
            new_claim["claim_id"] = new_claim_id
            date = pd.Timestamp(claim.claim_date)
            day_shift = int(self.rng.integers(1, max(self.config.duplicate_day_window, 1) + 1))
            new_date, new_sequence = self._next_episode_claim_position(
                tables,
                new_claims,
                str(claim.episode_id),
                date,
                day_shift,
            )
            if not self._date_within_observation_window(new_date):
                self._record_candidate_skip(
                    "duplicate_near_claim",
                    old_claim_id,
                    claim.patient_id,
                    claim.provider_id,
                    "claims",
                    old_claim_id,
                    "shifted_claim_date_outside_clean_observation_window",
                )
                continue
            self._set_claim_date_fields(new_claim, new_date, tables)
            new_claim["claim_sequence_in_episode"] = new_sequence
            prepared = self._prepare_near_duplicate_children(
                tables,
                old_claim_id,
                new_claim_id,
                str(new_claim["claim_date"]),
                staged_children,
                source_claim_total=source_claim_total,
            )
            valid, amount, reason = self._validate_prepared_inserted_claim(new_claim, prepared)
            if not valid:
                self._record_candidate_skip("duplicate_near_claim", old_claim_id, claim.patient_id, claim.provider_id, "claims", old_claim_id, reason)
                continue
            multiplier_bound = self._difficulty_value("near_duplicate_max_amount_multiplier")
            if multiplier_bound is not None and (
                not np.isfinite(source_claim_total) or source_claim_total <= 0
            ):
                self._record_candidate_skip(
                    "duplicate_near_claim",
                    old_claim_id,
                    claim.patient_id,
                    claim.provider_id,
                    "claims",
                    old_claim_id,
                    "missing_positive_source_claim_total_for_difficulty_bound",
                )
                continue
            if (
                multiplier_bound is not None
                and amount > source_claim_total * float(multiplier_bound) + 1e-9
            ):
                self._record_candidate_skip(
                    "duplicate_near_claim",
                    old_claim_id,
                    claim.patient_id,
                    claim.provider_id,
                    "claims",
                    old_claim_id,
                    "prepared_claim_total_exceeds_amount_multiplier_bound",
                )
                continue
            new_claim["total_points"] = round(amount, 2)
            new_claim["total_cost_yen"] = int(round(amount * self.config.cost_yen_per_point))
            if "total_yen" in new_claim:
                new_claim["total_yen"] = new_claim["total_cost_yen"]
            for alias, value in self._detail_point_aliases(prepared).items():
                if alias in new_claim:
                    new_claim[alias] = value
            self._register_episode_claim_position(
                str(claim.episode_id),
                new_date,
                new_sequence,
            )
            new_claims.append(new_claim)
            for table_name, rows in prepared.items():
                if not rows.empty:
                    staged_children[table_name].append(rows)
            self._extend_episode_to_claim_date(tables, str(claim.episode_id), new_date)
            self._append_label(
                labels, new_claim_id, claim.patient_id, claim.provider_id,
                "duplicate_near_claim", "near_duplicate_claim", "FRD_DUP_002", "moderate",
                amount, f"near duplicate claim within {day_shift} days", "claims",
                new_claim_id, old_claim_id, new_claim_id,
                source_claim_id=old_claim_id,
            )
            produced += 1
            if produced >= self._planned_count("duplicate_near_claim"):
                break
        if new_claims:
            tables["claims"] = pd.concat([claims, pd.DataFrame(new_claims)], ignore_index=True)
        for table_name, frames in staged_children.items():
            if frames:
                tables[table_name] = pd.concat([tables[table_name], *frames], ignore_index=True)

    def _inject_upcoding(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        procedures = tables["claim_procedures"]
        candidates = procedures[procedures["is_surgery"].astype(int) == 0].copy()
        candidates = self._filter_mutable_claims(candidates)
        planned = self._planned_count("upcoding")
        sample = self._sample_unique_claims(candidates, len(candidates))
        if sample.empty:
            return
        master = self._procedure_master()
        produced = 0
        for row in sample.itertuples(index=False):
            if produced >= planned:
                break
            mask = tables["claim_procedures"]["claim_procedure_id"] == row.claim_procedure_id
            replacement = self._select_upcoding_replacement(master, row)
            if replacement is None:
                continue
            new_points = round(float(replacement["points_per_unit"]), 2)
            old_total = float(row.total_points)
            new_total = round(new_points * float(row.quantity), 2)
            for column in ["procedure_code", "procedure_name_ja", "procedure_name_en", "procedure_category", "procedure_family"]:
                if column in tables["claim_procedures"].columns and column in replacement.index:
                    tables["claim_procedures"].loc[mask, column] = replacement[column]
            tables["claim_procedures"].loc[mask, "points_per_unit"] = new_points
            tables["claim_procedures"].loc[mask, "total_points"] = new_total
            if self._append_label(
                labels, row.claim_id, row.patient_id, row.provider_id,
                "upcoding", "higher_cost_same_family", "FRD_UPC_001", "severe",
                new_total - old_total, "procedure points increased within category",
                "claim_procedures", row.claim_procedure_id, old_total, new_total,
            ):
                produced += 1

    def _select_upcoding_replacement(self, master: pd.DataFrame, row: object) -> pd.Series | None:
        if master.empty:
            return None
        old_points = float(getattr(row, "points_per_unit", 0.0) or 0.0)
        category = str(getattr(row, "procedure_category", ""))
        family = str(getattr(row, "procedure_family", ""))
        care_setting = str(getattr(row, "care_setting", ""))
        pool = master[
            (master["procedure_category"].astype(str) == category)
            & (pd.to_numeric(master["points_per_unit"], errors="coerce") > old_points)
            & (master["procedure_code"].astype(str) != str(getattr(row, "procedure_code", "")))
        ].copy()
        if family and "procedure_family" in pool.columns:
            preferred = pool[pool["procedure_family"].astype(str) == family]
            if not preferred.empty:
                pool = preferred
        if care_setting == "outpatient":
            pool = pool[pool["care_setting_compatibility"].astype(str).isin(["both", "outpatient"])]
        if pool.empty:
            return None
        multiplier_bound = self._difficulty_value("upcoding_max_amount_multiplier")
        if multiplier_bound is None:
            # Preserve the historical legacy selection: <=5x was preferred,
            # but a higher candidate was allowed when the preferred pool was
            # empty. Corrected scenarios below treat their bounds as hard.
            preferred_upper = max(old_points * 5.0, old_points + 1)
            plausible = pool[pd.to_numeric(pool["points_per_unit"], errors="coerce") <= preferred_upper]
            if not plausible.empty:
                pool = plausible
        else:
            upper = old_points * float(multiplier_bound)
            pool = pool[pd.to_numeric(pool["points_per_unit"], errors="coerce") <= upper]
            if pool.empty:
                return None
        return pool.sort_values("points_per_unit").iloc[min(len(pool) - 1, max(0, len(pool) // 2))]

    def _inject_excessive_testing(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        procedures = tables["claim_procedures"]
        test_rows = procedures[procedures["is_test"].astype(int) == 1]
        if test_rows.empty:
            return
        claims = tables["claims"]
        planned = self._planned_count("excessive_testing")
        if planned <= 0:
            return
        provider_context = claims[claims["claim_type"].astype(str) != "dpc"].copy()
        if provider_context.empty:
            return
        provider_context["diagnosis_chapter"] = provider_context["primary_diagnosis_code"].astype(str).str[:1]
        provider_context["provider_specialty"] = provider_context.get("selected_specialty", pd.Series("", index=provider_context.index)).astype(str)
        provider_claims = provider_context.groupby("provider_id").agg(
            claim_count=("claim_id", "count"),
            care_setting=("care_setting", lambda v: str(v.mode().iloc[0]) if not v.mode().empty else "outpatient"),
            provider_specialty=("provider_specialty", lambda v: str(v.mode().iloc[0]) if not v.mode().empty else "internal_medicine"),
            diagnosis_chapter=("diagnosis_chapter", lambda v: str(v.mode().iloc[0]) if not v.mode().empty else ""),
        )
        provider_test_counts = test_rows.groupby("provider_id").size().rename("test_count")
        provider_claims = provider_claims.join(provider_test_counts, how="left").fillna({"test_count": 0})
        provider_claims["baseline_test_rate"] = provider_claims["test_count"].astype(float) / provider_claims["claim_count"].clip(lower=1)
        peer = provider_claims.groupby(["provider_specialty", "diagnosis_chapter", "care_setting"])["baseline_test_rate"].agg(
            peer_mean="mean",
            peer_p95=lambda s: float(s.quantile(0.95)),
        ).reset_index()
        provider_claims = provider_claims.reset_index().merge(peer, on=["provider_specialty", "diagnosis_chapter", "care_setting"], how="left")
        eligible = provider_claims[provider_claims["claim_count"] >= 2].sort_values(["baseline_test_rate", "claim_count"], ascending=[True, False])
        if eligible.empty:
            eligible = provider_claims.sort_values("claim_count", ascending=False)
        sampled_providers = self._sample(eligible, min(planned, len(eligible)))
        clinical_rules = load_clinical_rule_files() if self._clinical_compatibility_enforced() else {}
        peer_rate_multiplier = float(self._difficulty_value("overuse_peer_rate_multiplier"))
        max_tests_per_claim_value = self._difficulty_value("overuse_max_tests_per_claim")
        max_tests_per_claim = None if max_tests_per_claim_value is None else int(max_tests_per_claim_value)
        provider_context_by_provider = {
            str(provider_id): group.sort_values("claim_date")
            for provider_id, group in provider_context.groupby(provider_context["provider_id"].astype(str), sort=False)
        }
        templates_unique = test_rows.drop_duplicates("procedure_code")
        new_rows = []
        for provider in sampled_providers.itertuples(index=False):
            provider_claim_rows = provider_context_by_provider.get(str(provider.provider_id), provider_context.head(0))
            affected = provider_claim_rows.head(max(2, min(5, len(provider_claim_rows))))
            affected = self._filter_mutable_claims(affected)
            if affected.empty:
                continue
            baseline_rate = float(getattr(provider, "baseline_test_rate", 0.0))
            peer_p95 = float(getattr(provider, "peer_p95", baseline_rate))
            peer_mean = float(getattr(provider, "peer_mean", baseline_rate))
            target_tests = int(
                np.ceil(
                    max(
                        peer_p95 * float(provider.claim_count),
                        peer_mean * peer_rate_multiplier * float(provider.claim_count),
                        baseline_rate * provider.claim_count + 1,
                    )
                )
            )
            tests_to_add = max(target_tests - int(getattr(provider, "test_count", 0)), len(affected))
            templates = self._sample(templates_unique, min(max(2, tests_to_add), len(templates_unique)))
            if templates.empty:
                continue
            amount_by_claim: dict[str, float] = {}
            additions_by_claim: dict[str, int] = {}
            added_count = 0
            for j in range(tests_to_add):
                claim = affected.iloc[j % len(affected)]
                claim_key = str(claim["claim_id"])
                if max_tests_per_claim is not None and additions_by_claim.get(claim_key, 0) >= max_tests_per_claim:
                    continue
                compatible_templates = self._compatible_test_templates(templates, claim, clinical_rules)
                if compatible_templates.empty:
                    self._record_candidate_skip(
                        "excessive_testing",
                        claim["claim_id"],
                        claim["patient_id"],
                        claim["provider_id"],
                        "claim_procedures",
                        claim["claim_id"],
                        "no_clinically_compatible_test_template",
                    )
                    continue
                template = compatible_templates.iloc[j % len(compatible_templates)]
                row = template.copy()
                row["claim_procedure_id"] = self._next_child_ids(tables["claim_procedures"], "claim_procedure_id", "CPR", 1)[0]
                row["claim_id"] = claim["claim_id"]
                row["patient_id"] = claim["patient_id"]
                row["provider_id"] = claim["provider_id"]
                row["service_date"] = claim["claim_date"]
                row["care_setting"] = claim["care_setting"]
                row["provider_specialty"] = claim.get("selected_specialty", row.get("provider_specialty", ""))
                row["diagnosis_chapter"] = str(claim.get("primary_diagnosis_code", ""))[:1]
                new_rows.append(row)
                amount_by_claim[claim_key] = amount_by_claim.get(claim_key, 0.0) + float(row["total_points"])
                additions_by_claim[claim_key] = additions_by_claim.get(claim_key, 0) + 1
                added_count += 1
            post_rate = (float(getattr(provider, "test_count", 0)) + added_count) / max(float(provider.claim_count), 1.0)
            for claim_id, amount in amount_by_claim.items():
                claim = affected[affected["claim_id"].astype(str) == claim_id].iloc[0]
                self._append_label(
                    labels, claim["claim_id"], claim["patient_id"], claim["provider_id"],
                    "excessive_testing", "provider_level_peer_outlier", "FRD_TEST_001", "moderate",
                    amount, "provider test rate raised above peer baseline across multiple claims", "claim_procedures",
                    str(claim["claim_id"]), baseline_rate, post_rate,
                    affected_entity_type="provider",
                    affected_entity_id=provider.provider_id,
                    mutation_event_id=f"EVT_EXCESSIVE_TESTING_{provider.provider_id}",
                )
                self._annotate_last_audit(
                    baseline_test_rate=round(baseline_rate, 4),
                    post_injection_test_rate=round(post_rate, 4),
                    peer_group_p95=round(peer_p95, 4),
                    affected_claim_count=int(len(amount_by_claim)),
                    subtype_evidence=f"provider_id={provider.provider_id};tests_added={added_count};difficulty={self.config.fraud_difficulty_scenario}",
                )
        tables["claim_procedures"] = pd.concat([procedures, pd.DataFrame(new_rows)], ignore_index=True)

    def _compatible_test_templates(
        self,
        templates: pd.DataFrame,
        claim: pd.Series,
        rules: dict[str, object],
    ) -> pd.DataFrame:
        if templates.empty or not self._clinical_compatibility_enforced():
            return templates
        icd10 = str(claim.get("primary_diagnosis_code", ""))
        specialty = str(claim.get("selected_specialty", ""))
        mask = templates.apply(
            lambda row: diagnosis_procedure_compatible(
                icd10,
                str(row.get("procedure_category", "")),
                rules.get("diagnosis_procedure_compatibility"),
            )
            and provider_specialty_procedure_compatible(
                specialty,
                str(row.get("procedure_category", "")),
                rules.get("provider_specialty_procedure_rules"),
            ),
            axis=1,
        )
        return templates[mask].copy()

    def _inject_drug_overprescribing(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        drugs = tables["claim_drugs"]
        drugs = self._filter_mutable_claims(drugs)
        planned = self._planned_count("drug_overprescribing")
        sample = self._sample_unique_claims(drugs, len(drugs))
        if sample.empty:
            return
        source_claim_totals = getattr(self, "_clean_claim_totals", None)
        if source_claim_totals is None:
            source_claim_totals = self._relational_claim_totals(tables)
        drug_master = self._drug_master()
        primary = tables["claim_diagnoses"]
        primary = primary[primary["diagnosis_role"].astype(str).str.upper() == "PRIMARY"][["claim_id", "icd10_code"]] if not primary.empty else pd.DataFrame(columns=["claim_id", "icd10_code"])
        claim_icd = dict(zip(primary["claim_id"].astype(str), primary["icd10_code"].astype(str)))
        days_peer_p95 = drugs.groupby(["drug_class"])["days_supply"].quantile(0.95).to_dict() if "drug_class" in drugs.columns else {}
        new_rows = []
        new_claims = []
        subtypes = ["excess_days_supply", "early_refill", "duplicate_therapeutic_class", "high_cost_substitution", "diagnosis_incompatible_prescribing"]
        produced = 0
        for row in sample.itertuples(index=False):
            if produced >= planned:
                break
            subtype = subtypes[produced % len(subtypes)]
            mask = tables["claim_drugs"]["claim_drug_id"] == row.claim_drug_id
            old_total = float(row.total_points)
            evidence = {}
            label_claim_id = row.claim_id
            evidence_key = row.claim_drug_id
            if subtype == "early_refill":
                source_claim = self._claim_row_by_id(tables, row.claim_id)
                if source_claim is None:
                    continue
                new_claim = source_claim.copy(deep=True)
                new_claim_id = self._next_claim_id(tables, new_claims)
                refill_gap = max(1, min(int(row.days_supply) - 1, max(int(row.days_supply) // 2, 1)))
                new_claim["claim_id"] = new_claim_id
                refill_date_ts, new_sequence = self._next_episode_claim_position(
                    tables,
                    new_claims,
                    str(new_claim["episode_id"]),
                    pd.Timestamp(row.prescription_date),
                    refill_gap,
                )
                if not self._date_within_observation_window(refill_date_ts):
                    self._record_candidate_skip(
                        "drug_overprescribing",
                        row.claim_id,
                        row.patient_id,
                        row.provider_id,
                        "claim_drugs",
                        row.claim_drug_id,
                        "early_refill_date_outside_clean_observation_window",
                    )
                    continue
                refill_date = refill_date_ts.strftime("%Y-%m-%d")
                self._set_claim_date_fields(new_claim, refill_date_ts, tables)
                new_claim["claim_sequence_in_episode"] = new_sequence
                source_diagnoses = tables["claim_diagnoses"][
                    tables["claim_diagnoses"]["claim_id"].astype(str) == str(row.claim_id)
                ]
                if not self._diagnoses_age_compatible(new_claim, source_diagnoses):
                    self._record_candidate_skip(
                        "drug_overprescribing",
                        row.claim_id,
                        row.patient_id,
                        row.provider_id,
                        "claim_diagnoses",
                        row.claim_id,
                        "early_refill_copied_diagnosis_age_incompatible",
                    )
                    continue
                self._register_episode_claim_position(
                    str(new_claim["episode_id"]),
                    refill_date_ts,
                    new_sequence,
                )
                new_claims.append(new_claim)
                new_row = pd.Series(row._asdict())
                new_row["claim_drug_id"] = self._next_child_ids(tables["claim_drugs"], "claim_drug_id", "CDR", 1)[0]
                new_row["claim_id"] = new_claim_id
                new_row["prescription_date"] = refill_date
                new_rows.append(new_row)
                self._extend_episode_to_claim_date(tables, str(new_claim["episode_id"]), refill_date_ts)
                self._copy_child_rows(tables, "claim_diagnoses", str(row.claim_id), new_claim_id, "claim_diagnosis_id", "CDX", claim_date=refill_date)
                new_total = old_total
                label_claim_id = new_claim_id
                evidence_key = new_row["claim_drug_id"]
                evidence = {"refill_gap_days": refill_gap, "expected_days_supply": int(row.days_supply), "new_claim_id": new_claim_id}
                self._copy_child_rows(tables, "claim_procedures", str(row.claim_id), new_claim_id, "claim_procedure_id", "CPR", claim_date=refill_date)
                self._copy_child_rows(tables, "claim_dpc", str(row.claim_id), new_claim_id, "claim_dpc_id", "DPC", claim_date=refill_date)
            elif subtype == "duplicate_therapeutic_class":
                replacement = self._select_same_therapeutic_drug(
                    drug_master,
                    row,
                    higher_cost=False,
                    icd10=str(claim_icd.get(str(row.claim_id), "")),
                )
                new_row = pd.Series(row._asdict())
                new_row["claim_drug_id"] = self._next_child_ids(tables["claim_drugs"], "claim_drug_id", "CDR", 1)[0]
                if replacement is not None:
                    replacement_row = new_row.copy()
                    self._apply_drug_replacement_to_series(replacement_row, replacement)
                    source_claim_total = float(
                        source_claim_totals.get(str(row.claim_id), 0.0)
                    )
                    multiplier_bound = self._difficulty_value(
                        "drug_overprescribing_max_amount_multiplier"
                    )
                    replacement_total = float(replacement_row["total_points"])
                    if (
                        multiplier_bound is None
                        or (
                            source_claim_total > 0
                            and source_claim_total + replacement_total
                            <= source_claim_total * float(multiplier_bound) + 1e-9
                        )
                    ):
                        new_row = replacement_row
                source_claim_total = float(
                    source_claim_totals.get(str(row.claim_id), 0.0)
                )
                multiplier_bound = self._difficulty_value(
                    "drug_overprescribing_max_amount_multiplier"
                )
                proposed_total = float(new_row["total_points"])
                if multiplier_bound is not None and (
                    not np.isfinite(source_claim_total)
                    or source_claim_total <= 0
                    or source_claim_total + proposed_total
                    > source_claim_total * float(multiplier_bound) + 1e-9
                ):
                    self._record_candidate_skip(
                        "drug_overprescribing",
                        row.claim_id,
                        row.patient_id,
                        row.provider_id,
                        "claim_drugs",
                        row.claim_drug_id,
                        "duplicate_therapeutic_class_exceeds_amount_multiplier_bound",
                    )
                    continue
                new_rows.append(new_row)
                evidence_key = new_row["claim_drug_id"]
                new_total = float(new_row["total_points"])
                evidence = {"therapeutic_class": str(row.therapeutic_class), "second_drug_code": str(new_row["drug_code"])}
            elif subtype == "high_cost_substitution":
                replacement = self._select_same_therapeutic_drug(
                    drug_master,
                    row,
                    higher_cost=True,
                    icd10=str(claim_icd.get(str(row.claim_id), "")),
                )
                if replacement is None:
                    continue
                new_quantity = int(row.quantity)
                self._apply_drug_replacement_to_table(tables["claim_drugs"], mask, replacement, new_quantity)
                new_total = round(new_quantity * float(replacement["points_per_unit"]), 2)
                evidence = {"old_drug_code": str(row.drug_code), "new_drug_code": str(replacement["drug_code"]), "therapeutic_class": str(row.therapeutic_class)}
            elif subtype == "diagnosis_incompatible_prescribing":
                icd = str(claim_icd.get(str(row.claim_id), ""))
                replacement = self._select_incompatible_drug(drug_master, icd, row)
                if replacement is None:
                    continue
                new_quantity = int(row.quantity)
                self._apply_drug_replacement_to_table(tables["claim_drugs"], mask, replacement, new_quantity)
                new_total = round(new_quantity * float(replacement["points_per_unit"]), 2)
                evidence = {"icd10_code": icd, "incompatible_drug_class": str(replacement["drug_class"])}
            else:
                base_days = max(int(row.days_supply), 1)
                peer_p95 = int(days_peer_p95.get(str(row.drug_class), base_days))
                new_days = max(base_days + 1, peer_p95 + 7, 84)
                quantity_multiplier = int(np.ceil(new_days / base_days))
                old_quantity = max(int(row.quantity), 1)
                new_quantity = old_quantity * quantity_multiplier
                multiplier_bound = self._difficulty_value("drug_overprescribing_max_amount_multiplier")
                if multiplier_bound is not None:
                    max_quantity = int(
                        np.floor(
                            (old_total * float(multiplier_bound))
                            / max(float(row.points_per_unit), 1e-9)
                        )
                    )
                    new_quantity = min(new_quantity, max_quantity)
                    if new_quantity <= old_quantity:
                        continue
                    new_days = max(
                        base_days + 1,
                        int(np.floor(base_days * new_quantity / old_quantity)),
                    )
                new_total = round(new_quantity * float(row.points_per_unit), 2)
                tables["claim_drugs"].loc[mask, "days_supply"] = new_days
                tables["claim_drugs"].loc[mask, "quantity"] = new_quantity
                tables["claim_drugs"].loc[mask, "total_points"] = new_total
                evidence = {
                    "old_days_supply": base_days,
                    "new_days_supply": new_days,
                    "peer_p95_days_supply": peer_p95,
                    "configured_amount_multiplier_upper_bound": multiplier_bound,
                }
            if self._append_label(
                labels, label_claim_id, row.patient_id, row.provider_id,
                "drug_overprescribing", subtype, "FRD_DRUG_001", "severe",
                max(new_total - old_total, new_total), "drug prescribing pattern exceeds clinical baseline",
                "claim_drugs", evidence_key, old_total, new_total,
                source_claim_id=row.claim_id,
            ):
                self._annotate_last_audit(subtype_evidence=json.dumps(evidence, ensure_ascii=False, sort_keys=True))
                produced += 1
        if new_claims:
            tables["claims"] = pd.concat([tables["claims"], pd.DataFrame(new_claims)], ignore_index=True)
        if new_rows:
            tables["claim_drugs"] = pd.concat([tables["claim_drugs"], pd.DataFrame(new_rows)], ignore_index=True)

    def _select_same_therapeutic_drug(
        self,
        master: pd.DataFrame,
        row: object,
        *,
        higher_cost: bool,
        icd10: str = "",
    ) -> pd.Series | None:
        if master.empty:
            return None
        therapeutic_class = str(getattr(row, "therapeutic_class", ""))
        route = str(getattr(row, "route", ""))
        old_points = float(getattr(row, "points_per_unit", 0.0) or 0.0)
        pool = master[
            (master["therapeutic_class"].astype(str) == therapeutic_class)
            & (master["drug_code"].astype(str) != str(getattr(row, "drug_code", "")))
        ].copy()
        same_route = pool[pool["route"].astype(str) == route]
        if not same_route.empty:
            pool = same_route
        if self._clinical_compatibility_enforced():
            if not str(icd10).strip():
                return None
            rules = load_clinical_rule_files().get("diagnosis_drug_compatibility")
            pool = pool[
                pool["drug_class"].map(
                    lambda drug_class: diagnosis_drug_compatible(
                        str(icd10),
                        str(drug_class),
                        rules,
                    )
                )
            ]
        if higher_cost:
            pool = pool[pd.to_numeric(pool["points_per_unit"], errors="coerce") > old_points]
        multiplier_bound = self._difficulty_value("drug_overprescribing_max_amount_multiplier")
        if multiplier_bound is not None:
            pool = pool[
                pd.to_numeric(pool["points_per_unit"], errors="coerce")
                <= old_points * float(multiplier_bound)
            ]
        if pool.empty:
            return None
        return pool.sort_values("points_per_unit", ascending=not higher_cost).iloc[0]

    def _select_incompatible_drug(self, master: pd.DataFrame, icd10: str, row: object) -> pd.Series | None:
        if master.empty:
            return None
        code = str(icd10).upper().replace(".", "")
        if not code:
            return None
        incompatible_classes = {
            "I10": ["antidiabetic", "urology", "psychiatric"],
            "E11": ["antihypertensive", "urology", "respiratory"],
        }
        wanted = []
        for prefix, classes in incompatible_classes.items():
            if code.startswith(prefix):
                wanted = classes
                break
        if not wanted:
            wanted = ["urology", "psychiatric"] if str(getattr(row, "drug_class", "")) not in {"urology", "psychiatric"} else ["respiratory"]
        pool = master[master["drug_class"].astype(str).isin(wanted)].copy()
        rules = load_clinical_rule_files().get("diagnosis_drug_compatibility")
        pool = pool[
            ~pool["drug_class"].map(
                lambda drug_class: diagnosis_drug_compatible(
                    code,
                    str(drug_class),
                    rules,
                )
            )
        ]
        old_points = float(getattr(row, "points_per_unit", 0.0) or 0.0)
        # This subtype is part of drug *overprescribing*, so an incompatible
        # substitution must also increase the independently reconstructed
        # bill.  Selecting the cheapest incompatible class could otherwise
        # lower the relational claim total while still emitting a positive
        # fraud label.
        pool = pool[
            pd.to_numeric(pool["points_per_unit"], errors="coerce") > old_points
        ]
        multiplier_bound = self._difficulty_value("drug_overprescribing_max_amount_multiplier")
        if multiplier_bound is not None:
            pool = pool[
                pd.to_numeric(pool["points_per_unit"], errors="coerce")
                <= old_points * float(multiplier_bound)
            ]
        if pool.empty:
            return None
        return pool.sort_values("points_per_unit").iloc[0]

    def _apply_drug_replacement_to_table(self, table: pd.DataFrame, mask: pd.Series, replacement: pd.Series, quantity: int) -> None:
        table.loc[mask, "drug_code"] = str(replacement["drug_code"])
        table.loc[mask, "drug_name_ja"] = str(replacement["drug_name_ja"])
        table.loc[mask, "drug_name_en"] = str(replacement["drug_class"]).replace("_", " ").title()
        table.loc[mask, "drug_class"] = str(replacement["drug_class"])
        table.loc[mask, "therapeutic_class"] = str(replacement["therapeutic_class"])
        table.loc[mask, "route"] = str(replacement["route"])
        table.loc[mask, "points_per_unit"] = float(replacement["points_per_unit"])
        table.loc[mask, "total_points"] = round(quantity * float(replacement["points_per_unit"]), 2)

    def _apply_drug_replacement_to_series(self, row: pd.Series, replacement: pd.Series) -> None:
        row["drug_code"] = str(replacement["drug_code"])
        row["drug_name_ja"] = str(replacement["drug_name_ja"])
        row["drug_name_en"] = str(replacement["drug_class"]).replace("_", " ").title()
        row["drug_class"] = str(replacement["drug_class"])
        row["therapeutic_class"] = str(replacement["therapeutic_class"])
        row["route"] = str(replacement["route"])
        row["points_per_unit"] = float(replacement["points_per_unit"])
        row["total_points"] = round(float(row["quantity"]) * float(replacement["points_per_unit"]), 2)

    def _inject_dpc_severity_upcoding(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        self._coerce_dpc_code_columns(tables)
        dpc = self._filter_mutable_claims(tables["claim_dpc"])
        planned = self._planned_count("dpc_severity_upcoding")
        sample = self._sample_unique_claims(dpc, len(dpc))
        if sample.empty:
            return
        master = self._dpc_points_master()
        primary_icd = self._primary_icd_by_claim(tables)
        produced = 0
        for row in sample.itertuples(index=False):
            if produced >= planned:
                break
            transition = self._select_dpc_transition(master, row, primary_icd.get(str(row.claim_id)))
            if transition is None:
                continue
            mask = tables["claim_dpc"]["claim_dpc_id"] == row.claim_dpc_id
            old_total = float(row.total_dpc_points)
            los = max(int(getattr(row, "length_of_stay", 1) or 1), 1)
            period, new_base = self._dpc_period_points(transition, los)
            new_total = round(float(new_base) * los * float(getattr(row, "coefficient", 1.0) or 1.0), 2)
            if new_total <= old_total:
                continue
            tables["claim_dpc"].loc[mask, "dpc_code"] = str(transition["dpc_code"])
            tables["claim_dpc"].loc[mask, "classification_code"] = str(transition["classification_code"])
            tables["claim_dpc"].loc[mask, "surgery_flag"] = self._numeric_if_possible(transition["surgery_flag"])
            tables["claim_dpc"].loc[mask, "procedure_1_flag"] = self._numeric_if_possible(transition["procedure_1_flag"])
            tables["claim_dpc"].loc[mask, "procedure_2_flag"] = self._numeric_if_possible(transition["procedure_2_flag"])
            tables["claim_dpc"].loc[mask, "dpc_period"] = period
            tables["claim_dpc"].loc[mask, "severity_flag"] = 1
            tables["claim_dpc"].loc[mask, "comorbidity_flag"] = int(str(transition.get("defined_comorbidity_flag", "0")) == "1")
            tables["claim_dpc"].loc[mask, "base_points"] = new_base
            tables["claim_dpc"].loc[mask, "total_dpc_points"] = new_total
            if "dpc_code_family" in tables["claim_dpc"].columns:
                tables["claim_dpc"].loc[mask, "dpc_code_family"] = str(transition["dpc_code"])[:6]
            self._append_label(
                labels, row.claim_id, row.patient_id, row.provider_id,
                "dpc_severity_upcoding", "valid_dpc_table_transition", "FRD_DPC_001", "severe",
                new_total - old_total, "DPC code transitioned to a higher-points valid table row",
                "claim_dpc", row.claim_dpc_id, old_total, new_total,
            )
            self._annotate_last_audit(
                old_dpc_code=str(row.dpc_code),
                new_dpc_code=str(transition["dpc_code"]),
                old_points=old_total,
                new_points=new_total,
                transition_type="same_mdc_family_higher_severity",
            )
            produced += 1

    def _coerce_dpc_code_columns(self, tables: dict[str, pd.DataFrame]) -> None:
        dpc = tables.get("claim_dpc")
        if dpc is None or dpc.empty:
            return
        dpc = dpc.copy()
        for column in self.DPC_CODE_COLUMNS:
            if column in dpc.columns:
                dpc[column] = dpc[column].astype("string")
        tables["claim_dpc"] = dpc

    def _select_dpc_transition(self, master: pd.DataFrame, row: object, primary_icd10: str | None = None) -> pd.Series | None:
        if master.empty:
            return None
        mdc = str(getattr(row, "mdc_code", "")).zfill(2)
        classification = str(getattr(row, "classification_code", ""))
        old_code = str(getattr(row, "dpc_code", ""))
        old_points = float(getattr(row, "total_dpc_points", 0.0) or 0.0)
        los = max(int(getattr(row, "length_of_stay", 1) or 1), 1)
        if primary_icd10 and not self._dpc_transition_icd_compatible(mdc, str(primary_icd10)):
            return None
        pool = master[
            (master["mdc_code"].astype(str).str.zfill(2) == mdc)
            & (master["classification_code"].astype(str) == classification)
            & (master["dpc_code"].astype(str) != old_code)
        ].copy()
        if pool.empty:
            pool = master[
                (master["mdc_code"].astype(str).str.zfill(2) == mdc)
                & (master["dpc_code"].astype(str) != old_code)
            ].copy()
        if pool.empty:
            return None
        old_surgery = str(getattr(row, "surgery_flag", ""))
        same_surgery = pool[pool["surgery_flag"].astype(str) == old_surgery]
        if not same_surgery.empty:
            pool = same_surgery
        for flag_col in ["procedure_1_flag", "procedure_2_flag"]:
            old_flag = str(getattr(row, flag_col, ""))
            same_flag = pool[pool[flag_col].astype(str) == old_flag] if flag_col in pool.columns else pd.DataFrame()
            if not same_flag.empty:
                pool = same_flag
        old_comorbidity = int(getattr(row, "comorbidity_flag", 0) or 0)
        if old_comorbidity == 0:
            higher_branch = pool[pool["defined_comorbidity_flag"].astype(str) == "1"]
            if not higher_branch.empty:
                pool = higher_branch
        pool = pool.assign(
            _candidate_base=pool.apply(lambda r: self._dpc_period_points(r, los)[1], axis=1),
        )
        pool = pool.assign(_candidate_total=pool["_candidate_base"] * los)
        pool = pool[(pool["_candidate_base"] > 0) & (pool["_candidate_total"] > old_points)]
        if pool.empty:
            return None
        return pool.sort_values("_candidate_total").iloc[0]

    @staticmethod
    def _primary_icd_by_claim(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
        diagnoses = tables.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty or not {"claim_id", "icd10_code", "diagnosis_role"}.issubset(diagnoses.columns):
            return {}
        primary = diagnoses[diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"]
        primary = primary.drop_duplicates("claim_id").copy()
        primary["_claim_id_str"] = primary["claim_id"].astype(str)
        return primary.set_index("_claim_id_str")["icd10_code"].astype(str).to_dict()

    @staticmethod
    def _dpc_transition_icd_compatible(mdc_code: str, icd10_code: str) -> bool:
        rules = load_clinical_rule_files().get("dpc_mdc_icd_compatibility")
        return dpc_mdc_icd_compatible(mdc_code, icd10_code, rules)

    @staticmethod
    def _dpc_period_points(row: object, los: int) -> tuple[int, float]:
        getter = row.get if hasattr(row, "get") else lambda key, default=0: getattr(row, key, default)
        p1 = float(getter("hospital_days_period_1", 0) or 0)
        p2 = float(getter("hospital_days_period_2", 0) or 0)
        if p1 and los <= p1:
            return 1, float(getter("points_period_1", 0) or 0)
        if p2 and los <= p2:
            return 2, float(getter("points_period_2", 0) or 0)
        return 3, float(getter("points_period_3", 0) or 0)

    @staticmethod
    def _select_phantom_procedure_template(
        procedures: pd.DataFrame,
    ) -> dict[str, object] | None:
        """Snapshot only the deterministic clean row needed by phantom billing."""

        if procedures.empty:
            return None
        categories = procedures.get(
            "procedure_category",
            pd.Series("", index=procedures.index),
        ).astype(str)
        template_pool = procedures[
            categories.isin(["consultation", "management"])
        ]
        if template_pool.empty:
            template_pool = procedures[categories.ne("inpatient_base")]
        if template_pool.empty:
            return None
        return template_pool.iloc[0].to_dict()

    def _inject_phantom_billing(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        if self._planned_count("phantom_billing") <= 0:
            return
        claims = tables["claims"]
        episodes = tables["episodes"]
        procedures = tables["claim_procedures"]
        candidates = claims[claims["claim_type"].astype(str) != "dpc"].copy()
        # Phantom claims inherit demographic and diagnosis context from their
        # source. Restrict that source to an unmodified clean claim so the new
        # phantom-only label cannot conceal an earlier or inserted mutation.
        candidates = self._filter_pristine_copy_sources(candidates)
        sample = self._sample(candidates, self._planned_count("phantom_billing"))
        if sample.empty:
            return
        new_claims = []
        new_episodes = []
        new_procs = []
        staged_children: dict[str, list[pd.DataFrame]] = {"claim_diagnoses": []}
        template_values = getattr(
            self,
            "_clean_phantom_procedure_template",
            None,
        )
        if template_values is None:
            template_values = self._select_phantom_procedure_template(procedures)
        template_proc = (
            pd.Series(template_values, dtype=object)
            if template_values is not None
            else None
        )
        provider_risk = pd.to_numeric(tables["providers"].get("provider_risk_score", 0), errors="coerce").fillna(0.0)
        fraud_provider_id = str(tables["providers"].assign(_risk=provider_risk).sort_values("_risk", ascending=False).iloc[0]["provider_id"])
        existing_pairs = set(map(tuple, claims[["patient_id", "provider_id"]].astype(str).to_numpy()))
        providers_by_patient = {
            str(patient_id): set(group["provider_id"].astype(str))
            for patient_id, group in claims.groupby(claims["patient_id"].astype(str), sort=False)
        }
        amount_quantiles = pd.to_numeric(claims["total_points"], errors="coerce").fillna(0.0).rank(pct=True)
        amount_percentile_by_claim = dict(zip(claims["claim_id"].astype(str), amount_quantiles))
        provider_phantom_count = 0
        for offset, claim in enumerate(sample.itertuples(index=False)):
            source_episode = self._episode_row_by_id(tables, claim.episode_id)
            source_episode_type = (
                str(source_episode.get("episode_type", "")).strip()
                if source_episode is not None
                else ""
            )
            source_care_setting = (
                str(source_episode.get("care_setting", "")).strip()
                if source_episode is not None
                else ""
            )
            if (
                source_episode is None
                or source_episode_type
                not in ClaimGenerator.CLAIM_TYPE_BY_EPISODE_TYPE
                or source_care_setting
                not in ClaimGenerator.VALID_CARE_SETTINGS
            ):
                self._record_candidate_skip(
                    "phantom_billing",
                    getattr(claim, "claim_id", ""),
                    getattr(claim, "patient_id", ""),
                    getattr(claim, "provider_id", ""),
                    "episodes",
                    getattr(claim, "episode_id", ""),
                    "phantom_source_episode_missing_or_nonclinical",
                )
                continue
            provider_id = fraud_provider_id
            if (str(claim.patient_id), provider_id) in existing_pairs:
                patient_seen = providers_by_patient.get(str(claim.patient_id), set())
                available_providers = tables["providers"][~tables["providers"]["provider_id"].astype(str).isin(patient_seen)]
                if not available_providers.empty:
                    provider_id = str(available_providers.iloc[offset % len(available_providers)]["provider_id"])
            new_episode_id = self._next_episode_id(tables)
            new_claim_id = self._next_claim_id(tables, new_claims)
            date = pd.Timestamp(claim.claim_date)
            ep = source_episode.copy(deep=True)
            ep["episode_id"] = new_episode_id
            ep["patient_id"] = claim.patient_id
            ep["provider_id"] = provider_id
            self._set_episode_date_fields(ep, date, date)
            ep["expected_claim_count"] = 1
            if "patient_age_at_episode" in ep.index:
                ep["patient_age_at_episode"] = self._patient_age_for_date(
                    str(claim.patient_id),
                    date,
                    tables,
                )
            new_episodes.append(ep)

            new_claim = claim._asdict()
            new_claim["claim_id"] = new_claim_id
            new_claim["episode_id"] = new_episode_id
            new_claim["provider_id"] = provider_id
            new_claim["claim_sequence_in_episode"] = 1
            self._set_claim_date_fields(new_claim, date, tables)
            new_claims.append(new_claim)
            amount = max(float(getattr(claim, "total_points", 0.0)) * 0.35, 50.0)
            if template_proc is not None:
                proc = template_proc.copy()
                proc["claim_procedure_id"] = self._next_child_ids(tables["claim_procedures"], "claim_procedure_id", "CPR", 1)[0]
                proc["claim_id"] = new_claim_id
                proc["patient_id"] = claim.patient_id
                proc["provider_id"] = provider_id
                proc["service_date"] = date.strftime("%Y-%m-%d")
                proc["total_points"] = amount
                proc["points_per_unit"] = amount
                proc["quantity"] = 1
                new_procs.append(proc)
            provider_phantom_count += 1
            self._stage_child_rows(
                tables,
                staged_children,
                "claim_diagnoses",
                str(claim.claim_id),
                new_claim_id,
                "claim_diagnosis_id",
                "CDX",
                patient_id=claim.patient_id,
                provider_id=provider_id,
                claim_date=date.strftime("%Y-%m-%d"),
            )
            prior_visits = 1 if (str(claim.patient_id), provider_id) in existing_pairs else 0
            self._append_label(
                labels, new_claim_id, claim.patient_id, provider_id,
                "phantom_billing", "artificial_short_episode", "FRD_PHANTOM_001", "moderate",
                amount, "artificial short episode and low-probability claim",
                "claims", new_claim_id, "absent", new_claim_id,
                source_claim_id=claim.claim_id,
            )
            self._annotate_last_audit(
                prior_patient_provider_visits=prior_visits,
                episode_duration=0,
                amount_percentile=round(float(amount_percentile_by_claim.get(str(claim.claim_id), 0.5)), 4),
                provider_phantom_count=provider_phantom_count,
            )
        if new_episodes:
            tables["episodes"] = pd.concat([episodes, pd.DataFrame(new_episodes)], ignore_index=True)
        if new_claims:
            tables["claims"] = pd.concat([claims, pd.DataFrame(new_claims)], ignore_index=True)
        if new_procs:
            tables["claim_procedures"] = pd.concat([procedures, pd.DataFrame(new_procs)], ignore_index=True)
        if staged_children["claim_diagnoses"]:
            tables["claim_diagnoses"] = pd.concat([tables["claim_diagnoses"], *staged_children["claim_diagnoses"]], ignore_index=True)

    def _inject_unbundling(self, tables: dict[str, pd.DataFrame], labels: list[dict[str, object]]) -> None:
        if self._planned_count("unbundling") <= 0:
            return
        procedures = tables["claim_procedures"]
        candidates = procedures[procedures["procedure_category"].astype(str).isin(["laboratory", "imaging", "treatment"])]
        candidates = self._filter_mutable_claims(candidates)
        planned = self._planned_count("unbundling")
        sample = self._sample_unique_claims(candidates, len(candidates))
        if sample.empty:
            return
        master = self._procedure_master()
        new_rows = []
        produced = 0
        for row in sample.itertuples(index=False):
            if produced >= planned:
                break
            components = self._select_unbundling_components(master, row)
            if components.empty:
                continue
            planned_component_total = float(pd.to_numeric(components["points_per_unit"], errors="coerce").fillna(0.0).sum())
            if planned_component_total <= float(row.total_points):
                continue
            original_mask = tables["claim_procedures"]["claim_procedure_id"].astype(str) == str(row.claim_procedure_id)
            tables["claim_procedures"].loc[original_mask, "total_points"] = 0.0
            tables["claim_procedures"].loc[original_mask, "bundle_replaced_flag"] = 1
            component_total_points = 0.0
            component_codes = []
            for j, (_, component_ref) in enumerate(components.iterrows()):
                component = pd.Series(row._asdict())
                component["claim_procedure_id"] = self._next_child_ids(tables["claim_procedures"], "claim_procedure_id", "CPR", 1)[0]
                component["procedure_code"] = str(component_ref["procedure_code"])
                component["procedure_name_ja"] = str(component_ref["procedure_name_ja"])
                component["procedure_name_en"] = str(component_ref["procedure_name_en"])
                component["procedure_category"] = str(component_ref["procedure_category"])
                component["procedure_family"] = str(component_ref["procedure_family"])
                component["points_per_unit"] = float(component_ref["points_per_unit"])
                component["total_points"] = float(component_ref["points_per_unit"])
                component["bundle_replaced_flag"] = 0
                component_total_points += float(component["total_points"])
                component_codes.append(str(component["procedure_code"]))
                new_rows.append(component)
            delta = component_total_points - float(row.total_points)
            if self._append_label(
                labels, row.claim_id, row.patient_id, row.provider_id,
                "unbundling", "bundle_to_components", "FRD_UNBUNDLE_001", "moderate",
                delta, "bundled procedure represented as separate master-table components",
                "claim_procedures", row.claim_procedure_id, float(row.total_points), component_total_points,
            ):
                self._annotate_last_audit(
                    original_bundle_code=str(row.procedure_code),
                    component_codes="|".join(component_codes),
                    original_points=float(row.total_points),
                    component_total_points=round(component_total_points, 2),
                )
                produced += 1
        if new_rows:
            tables["claim_procedures"] = pd.concat([tables["claim_procedures"], pd.DataFrame(new_rows)], ignore_index=True)
            if "bundle_replaced_flag" in tables["claim_procedures"].columns:
                tables["claim_procedures"]["bundle_replaced_flag"] = tables["claim_procedures"]["bundle_replaced_flag"].fillna(0).astype(int)

    def _select_unbundling_components(self, master: pd.DataFrame, row: object) -> pd.DataFrame:
        if master.empty:
            return master.head(0)
        category = str(getattr(row, "procedure_category", ""))
        family = str(getattr(row, "procedure_family", ""))
        old_code = str(getattr(row, "procedure_code", ""))
        original_points = float(getattr(row, "total_points", 0.0) or 0.0)
        pool = master[
            (master["procedure_category"].astype(str) == category)
            & (master["procedure_code"].astype(str) != old_code)
        ].copy()
        if family:
            preferred = pool[pool["procedure_family"].astype(str) == family]
            if len(preferred) >= 2:
                pool = preferred
        if pool.empty:
            return pool
        pool = pool.sort_values("points_per_unit", ascending=False).drop_duplicates("procedure_code")
        for n_components in range(2, min(5, len(pool)) + 1):
            selected = pool.head(n_components)
            if float(selected["points_per_unit"].sum()) > original_points:
                return selected
        return pool.head(min(5, len(pool)))

    def _inject_provider_collusion(
        self,
        tables: dict[str, pd.DataFrame],
        labels: list[dict[str, object]],
        provider_labels: list[dict[str, object]],
    ) -> None:
        if self._planned_count("provider_collusion") <= 0:
            return
        all_claims = tables["claims"]
        billable_claim_ids = self._billable_claim_ids(tables)
        if not billable_claim_ids:
            return
        claims = all_claims[
            all_claims["claim_id"].astype(str).isin(billable_claim_ids)
        ].copy()
        # Collusion clones all current child rows.  Its source therefore must
        # be an immutable clean claim that has not already been changed by an
        # earlier mechanism; otherwise the new collusion-only label silently
        # inherits an unlabelled compound mutation.
        claims = self._filter_pristine_copy_sources(claims)
        providers = tables["providers"]
        if claims.empty or len(providers) < 3:
            return
        cluster_size = int(min(max(3, self.rng.integers(3, 9)), len(providers)))
        anchor = providers.iloc[int(self.rng.integers(0, len(providers)))]
        regional = providers[providers.get("prefecture", pd.Series("", index=providers.index)).astype(str) == str(anchor.get("prefecture", ""))]
        provider_pool = regional if len(regional) >= cluster_size else providers
        provider_sample = self._sample(provider_pool, cluster_size)
        provider_ids = provider_sample["provider_id"].astype(str).tolist()
        planned_count = self._planned_count("provider_collusion")
        shared_patients = claims[claims["provider_id"].astype(str).isin(provider_ids)]["patient_id"].astype(str).drop_duplicates().head(planned_count)
        if len(shared_patients) < planned_count:
            extra_patients = claims.loc[
                ~claims["patient_id"].astype(str).isin(set(shared_patients)),
                "patient_id",
            ].astype(str).drop_duplicates().head(planned_count - len(shared_patients))
            shared_patients = pd.concat([shared_patients, extra_patients], ignore_index=True)
        candidate_target = min(len(claims), max(planned_count * 3, planned_count + 100))
        candidates = claims[claims["patient_id"].astype(str).isin(set(shared_patients))].head(candidate_target)
        if len(candidates) < candidate_target:
            supplement = claims.loc[
                ~claims["claim_id"].astype(str).isin(set(candidates["claim_id"].astype(str)))
            ].head(candidate_target - len(candidates))
            candidates = pd.concat([candidates, supplement], ignore_index=True)
        new_claims = []
        staged_children: dict[str, list[pd.DataFrame]] = {
            "claim_diagnoses": [],
            "claim_procedures": [],
            "claim_drugs": [],
            "claim_dpc": [],
        }
        clean_density = self._cluster_density(claims, provider_ids)
        for offset, claim in enumerate(candidates.itertuples(index=False)):
            if len(new_claims) >= planned_count:
                break
            target_provider = provider_ids[offset % len(provider_ids)]
            if str(claim.provider_id) == target_provider and len(provider_ids) > 1:
                target_provider = provider_ids[(offset + 1) % len(provider_ids)]
            new_claim = claim._asdict()
            new_claim_id = self._next_claim_id(tables, new_claims)
            window_days = int(self.rng.integers(30, 91))
            new_claim["claim_id"] = new_claim_id
            new_claim["provider_id"] = target_provider
            new_date, new_sequence = self._next_episode_claim_position(
                tables,
                new_claims,
                str(claim.episode_id),
                pd.Timestamp(claim.claim_date),
                window_days,
            )
            if not self._date_within_observation_window(new_date):
                self._record_candidate_skip(
                    "provider_collusion",
                    claim.claim_id,
                    claim.patient_id,
                    target_provider,
                    "claims",
                    claim.claim_id,
                    "shifted_claim_date_outside_clean_observation_window",
                )
                continue
            self._set_claim_date_fields(new_claim, new_date, tables)
            new_claim["claim_sequence_in_episode"] = new_sequence
            new_date_text = new_date.strftime("%Y-%m-%d")
            prepared_children: dict[str, pd.DataFrame] = {}
            for table_name, id_col, prefix in [
                ("claim_diagnoses", "claim_diagnosis_id", "CDX"),
                ("claim_procedures", "claim_procedure_id", "CPR"),
                ("claim_drugs", "claim_drug_id", "CDR"),
                ("claim_dpc", "claim_dpc_id", "DPC"),
            ]:
                rows = self._prepare_copied_child_rows(
                    tables,
                    table_name,
                    str(claim.claim_id),
                    new_claim_id,
                    id_col,
                    prefix,
                    provider_id=target_provider,
                )
                self._shift_child_dates(rows, new_date_text)
                prepared_children[table_name] = rows
            if not self._diagnoses_age_compatible(
                new_claim,
                prepared_children.get("claim_diagnoses", pd.DataFrame()),
            ):
                self._record_candidate_skip(
                    "provider_collusion",
                    claim.claim_id,
                    claim.patient_id,
                    target_provider,
                    "claim_diagnoses",
                    claim.claim_id,
                    "collusion_copied_diagnosis_age_incompatible",
                )
                continue
            if not self._prepared_children_clinically_compatible(prepared_children):
                self._record_candidate_skip(
                    "provider_collusion",
                    claim.claim_id,
                    claim.patient_id,
                    target_provider,
                    "claims",
                    claim.claim_id,
                    "collusion_copied_children_clinically_incompatible",
                )
                continue
            if not self._prepared_inserted_claim_is_auditable(new_claim, prepared_children):
                self._record_candidate_skip(
                    "provider_collusion",
                    claim.claim_id,
                    claim.patient_id,
                    target_provider,
                    "claims",
                    claim.claim_id,
                    "copied_claim_missing_billable_child_rows",
                )
                continue
            self._register_episode_claim_position(
                str(claim.episode_id),
                new_date,
                new_sequence,
            )
            self._extend_episode_to_claim_date(tables, str(claim.episode_id), new_date)
            new_claims.append(new_claim)
            for table_name, rows in prepared_children.items():
                if not rows.empty:
                    staged_children[table_name].append(rows)
            amount = max(float(getattr(claim, "total_points", 0.0)) * 0.25, 25.0)
            self._append_label(
                labels, new_claim_id, claim.patient_id, target_provider,
                "provider_collusion", "shared_patient_cluster", "FRD_COLLUSION_001", "systematic",
                amount, "cross-provider repeated billing pattern",
                "claims", new_claim_id, str(claim.claim_id), new_claim_id,
                source_claim_id=claim.claim_id,
            )
            fraud_density = min(1.0, clean_density + (offset + 1) / max(len(provider_ids) * max(len(shared_patients), 1), 1))
            self._annotate_last_audit(
                clean_cluster_density=round(clean_density, 4),
                fraud_cluster_density=round(fraud_density, 4),
                shared_patient_count=int(len(shared_patients)),
                provider_count=int(len(provider_ids)),
                repeated_claim_window_days=window_days,
            )
        if new_claims:
            tables["claims"] = pd.concat(
                [all_claims, pd.DataFrame(new_claims)],
                ignore_index=True,
            )
        for table_name, frames in staged_children.items():
            if frames:
                tables[table_name] = pd.concat([tables[table_name], *frames], ignore_index=True)
        for provider_id in provider_ids:
            provider_labels.append(
                {
                    "provider_id": provider_id,
                    "is_fraud": 1,
                    "fraud_type": "provider_collusion",
                    "fraud_severity": "systematic",
                    "mutation_count": int(len(new_claims)),
                    "label_confidence": 0.95,
                }
            )

    @staticmethod
    def _cluster_density(claims: pd.DataFrame, provider_ids: list[str]) -> float:
        if claims.empty or not provider_ids:
            return 0.0
        cluster_claims = claims[claims["provider_id"].astype(str).isin(set(provider_ids))]
        if cluster_claims.empty:
            return 0.0
        patient_provider = cluster_claims.groupby("patient_id")["provider_id"].nunique()
        observed = int((patient_provider * (patient_provider - 1) / 2).sum())
        possible = max(len(provider_ids) * (len(provider_ids) - 1) / 2 * max(patient_provider.size, 1), 1)
        return float(observed / possible)

    def _recompute_claim_totals(self, tables: dict[str, pd.DataFrame]) -> None:
        claims = tables["claims"].copy()
        if "base_points" in claims.columns:
            totals = pd.to_numeric(claims["base_points"], errors="coerce").fillna(0.0)
        else:
            totals = pd.Series(0.0, index=claims.index)
        totals.index = claims["claim_id"].astype(str)
        alias_values: dict[str, pd.Series] = {}
        for table_name, points_col in [
            ("claim_procedures", "total_points"),
            ("claim_drugs", "total_points"),
            ("claim_dpc", "total_dpc_points"),
        ]:
            table = tables[table_name]
            if table.empty:
                continue
            agg = table.groupby(table["claim_id"].astype(str))[points_col].sum()
            alias_values[table_name] = agg
            totals = totals.add(agg, fill_value=0.0)
        claim_ids = claims["claim_id"].astype(str)
        if "procedure_points" in claims.columns:
            claims["procedure_points"] = claim_ids.map(alias_values.get("claim_procedures", pd.Series(dtype=float))).fillna(0.0).round(2)
        if "drug_points" in claims.columns:
            claims["drug_points"] = claim_ids.map(alias_values.get("claim_drugs", pd.Series(dtype=float))).fillna(0.0).round(2)
        if "dpc_points" in claims.columns:
            claims["dpc_points"] = claim_ids.map(alias_values.get("claim_dpc", pd.Series(dtype=float))).fillna(0.0).round(2)
        claims["total_points"] = claims["claim_id"].astype(str).map(totals).fillna(0.0).round(2)
        claims["total_cost_yen"] = (claims["total_points"] * self.config.cost_yen_per_point).round().astype(int)
        if "total_yen" in claims.columns:
            claims["total_yen"] = claims["total_cost_yen"]
        tables["claims"] = claims

    @staticmethod
    def _relational_claim_totals(tables: dict[str, pd.DataFrame]) -> pd.Series:
        """Recompute claim totals from base points and billable child tables.

        This intentionally does not read ``claims.total_points`` so the
        counterfactual audit is independent of both the label amount and the
        mutation-audit amount written during injection.
        """

        claims = tables.get("claims", pd.DataFrame())
        if claims.empty or "claim_id" not in claims.columns:
            return pd.Series(dtype=float)
        claim_ids = claims["claim_id"].astype(str)
        base = pd.to_numeric(
            claims.get("base_points", pd.Series(0.0, index=claims.index)),
            errors="coerce",
        ).fillna(0.0)
        totals = pd.Series(base.to_numpy(dtype=float), index=claim_ids.to_numpy()).groupby(level=0).sum()
        for table_name, points_column in [
            ("claim_procedures", "total_points"),
            ("claim_drugs", "total_points"),
            ("claim_dpc", "total_dpc_points"),
        ]:
            table = tables.get(table_name, pd.DataFrame())
            if table.empty or "claim_id" not in table.columns or points_column not in table.columns:
                continue
            points = pd.to_numeric(table[points_column], errors="coerce").fillna(0.0)
            child_totals = points.groupby(table["claim_id"].astype(str)).sum()
            totals = totals.add(child_totals, fill_value=0.0)
        return totals.round(2).sort_index()

    def _build_counterfactual_delta_audit(
        self,
        clean_tables: dict[str, pd.DataFrame],
        fraud_tables: dict[str, pd.DataFrame],
        labels: pd.DataFrame,
    ) -> pd.DataFrame:
        columns = [
            "schema_version", "fraud_mechanism", "fraud_family", "fraud_subtype",
            "mutation_id", "mutation_event_id", "claim_id", "source_claim_id",
            "patient_id", "provider_id", "inserted_claim_flag",
            "affected_entity_type", "affected_entity_id", "requested_unit_definition",
            "clean_total_points", "injected_total_points",
            "independently_recomputed_delta_points", "independently_recomputed_delta_yen",
            "reported_delta_points_before_reconciliation", "delta_correction_points",
            "legacy_delta_corrected_flag", "reconciliation_status",
            "fraud_difficulty_scenario", "configured_amount_multiplier_upper_bound",
            "configured_near_duplicate_quantity_perturbation_probability",
            "configured_overuse_peer_rate_multiplier", "configured_overuse_max_tests_per_claim",
            "clinical_compatibility_enforced", "source_clean_total_points",
            "observed_claim_total_multiplier", "difficulty_bound_status",
        ]
        if labels.empty:
            return pd.DataFrame(columns=columns)

        clean_totals = self._relational_claim_totals(clean_tables)
        injected_totals = self._relational_claim_totals(fraud_tables)
        clean_claim_ids = set(clean_totals.index.astype(str))
        injected_claim_ids = set(injected_totals.index.astype(str))
        event_column = "mutation_event_id" if "mutation_event_id" in labels.columns else "mutation_id"
        event_counts = labels.groupby(labels["claim_id"].astype(str))[event_column].nunique()
        rows: list[dict[str, object]] = []
        for label in labels.itertuples(index=False):
            claim_id = str(label.claim_id)
            clean_total = float(clean_totals.get(claim_id, 0.0))
            injected_total = float(injected_totals.get(claim_id, 0.0))
            independent_delta = round(injected_total - clean_total, 2)
            reported_delta = round(float(getattr(label, "fraud_amount_points", 0.0) or 0.0), 2)
            if claim_id not in injected_claim_ids:
                status = "FAIL_MISSING_INJECTED_CLAIM"
            elif independent_delta <= 0:
                status = "FAIL_NON_POSITIVE_INDEPENDENT_DELTA"
            elif int(event_counts.get(claim_id, 0)) > 1:
                status = "WARN_MULTI_EVENT_CLAIM_ATTRIBUTION"
            else:
                status = "PASS"
            mechanism = str(getattr(label, "fraud_mechanism", getattr(label, "fraud_type", "")))
            inserted_flag = int(getattr(label, "inserted_claim_flag", int(claim_id not in clean_claim_ids)) or 0)
            source_claim_id = str(getattr(label, "source_claim_id", "") or "")
            source_clean_total = float(clean_totals.get(source_claim_id, clean_total))
            raw_multiplier_bound = getattr(
                label,
                "configured_amount_multiplier_upper_bound",
                self._amount_multiplier_upper_bound(mechanism),
            )
            multiplier_bound = (
                None
                if raw_multiplier_bound is None or pd.isna(raw_multiplier_bound)
                else float(raw_multiplier_bound)
            )
            observed_multiplier = (
                round(injected_total / source_clean_total, 6)
                if source_clean_total > 0
                else np.nan
            )
            if multiplier_bound is None:
                difficulty_bound_status = "NOT_APPLICABLE"
            elif pd.isna(observed_multiplier):
                difficulty_bound_status = "FAIL_MISSING_SOURCE_TOTAL"
            elif float(observed_multiplier) <= multiplier_bound + 1e-9:
                difficulty_bound_status = "PASS"
            else:
                difficulty_bound_status = "FAIL_EXCEEDS_BOUND"
            correction = round(independent_delta - reported_delta, 2)
            rows.append(
                {
                    "schema_version": str(getattr(label, "schema_version", self.config.schema_version)),
                    "fraud_mechanism": mechanism,
                    "fraud_family": str(getattr(label, "fraud_family", self._fraud_family(mechanism))),
                    "fraud_subtype": str(getattr(label, "fraud_subtype", "")),
                    "mutation_id": str(label.mutation_id),
                    "mutation_event_id": str(getattr(label, "mutation_event_id", label.mutation_id)),
                    "claim_id": claim_id,
                    "source_claim_id": source_claim_id,
                    "patient_id": str(label.patient_id),
                    "provider_id": str(label.provider_id),
                    "inserted_claim_flag": inserted_flag,
                    "affected_entity_type": str(getattr(label, "affected_entity_type", "claim")),
                    "affected_entity_id": str(getattr(label, "affected_entity_id", claim_id)),
                    "requested_unit_definition": str(
                        getattr(label, "requested_unit_definition", self._requested_unit_definition(mechanism))
                    ),
                    "clean_total_points": round(clean_total, 2),
                    "injected_total_points": round(injected_total, 2),
                    "independently_recomputed_delta_points": independent_delta,
                    "independently_recomputed_delta_yen": int(round(independent_delta * self.config.cost_yen_per_point)),
                    "reported_delta_points_before_reconciliation": reported_delta,
                    "delta_correction_points": correction,
                    "legacy_delta_corrected_flag": int(abs(correction) > 0.005),
                    "reconciliation_status": status,
                    "fraud_difficulty_scenario": str(
                        getattr(label, "fraud_difficulty_scenario", self.config.fraud_difficulty_scenario)
                    ),
                    "configured_amount_multiplier_upper_bound": multiplier_bound,
                    "configured_near_duplicate_quantity_perturbation_probability": getattr(
                        label,
                        "configured_near_duplicate_quantity_perturbation_probability",
                        self._difficulty_value("near_duplicate_quantity_perturbation_probability"),
                    ),
                    "configured_overuse_peer_rate_multiplier": getattr(
                        label,
                        "configured_overuse_peer_rate_multiplier",
                        self._difficulty_value("overuse_peer_rate_multiplier"),
                    ),
                    "configured_overuse_max_tests_per_claim": getattr(
                        label,
                        "configured_overuse_max_tests_per_claim",
                        self._difficulty_value("overuse_max_tests_per_claim"),
                    ),
                    "clinical_compatibility_enforced": int(
                        getattr(
                            label,
                            "clinical_compatibility_enforced",
                            int(self._clinical_compatibility_enforced()),
                        )
                    ),
                    "source_clean_total_points": round(source_clean_total, 2),
                    "observed_claim_total_multiplier": observed_multiplier,
                    "difficulty_bound_status": difficulty_bound_status,
                }
            )
        return pd.DataFrame.from_records(rows, columns=columns)

    def _apply_independent_counterfactual_deltas(
        self,
        labels: pd.DataFrame,
        audit: pd.DataFrame,
        counterfactual: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if labels.empty or counterfactual.empty:
            return labels, audit
        labels = labels.copy()
        audit = audit.copy()
        indexed = counterfactual.set_index("mutation_id", drop=False)
        fields = [
            "clean_total_points",
            "injected_total_points",
            "independently_recomputed_delta_points",
            "independently_recomputed_delta_yen",
        ]
        for field_name in fields:
            values = labels["mutation_id"].astype(str).map(indexed[field_name])
            labels[field_name] = values
            if not audit.empty:
                audit[field_name] = audit["mutation_id"].astype(str).map(indexed[field_name])
        statuses = labels["mutation_id"].astype(str).map(indexed["reconciliation_status"])
        labels["counterfactual_reconciliation_status"] = statuses
        if not audit.empty:
            audit["counterfactual_reconciliation_status"] = audit["mutation_id"].astype(str).map(
                indexed["reconciliation_status"]
            )
        positive = pd.to_numeric(labels["independently_recomputed_delta_points"], errors="coerce").fillna(0.0) > 0
        labels.loc[positive, "fraud_amount_points"] = labels.loc[positive, "independently_recomputed_delta_points"]
        labels.loc[positive, "fraud_amount_yen"] = labels.loc[positive, "independently_recomputed_delta_yen"].astype(int)
        if not audit.empty:
            audit_positive = pd.to_numeric(audit["independently_recomputed_delta_points"], errors="coerce").fillna(0.0) > 0
            audit.loc[audit_positive, "delta_points"] = audit.loc[audit_positive, "independently_recomputed_delta_points"]
            audit.loc[audit_positive, "delta_yen"] = audit.loc[audit_positive, "independently_recomputed_delta_yen"].astype(int)
            audit.loc[:, "counterfactual_claim_total_before"] = audit["clean_total_points"]
            audit.loc[:, "counterfactual_claim_total_after"] = audit["injected_total_points"]
        return labels, audit

    def _build_mechanism_reconciliation(
        self,
        plan: pd.DataFrame,
        labels: pd.DataFrame,
        audit: pd.DataFrame,
        counterfactual: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for plan_row in plan.itertuples(index=False):
            mechanism = str(getattr(plan_row, "fraud_mechanism", plan_row.fraud_type))
            subset = self._labels_for_plan_type(labels, mechanism)
            mutation_ids = set(subset.get("mutation_id", pd.Series(dtype=str)).dropna().astype(str))
            audit_subset = audit[audit["mutation_id"].astype(str).isin(mutation_ids)] if mutation_ids and not audit.empty else audit.head(0)
            counter_subset = counterfactual[counterfactual["mutation_id"].astype(str).isin(mutation_ids)] if mutation_ids and not counterfactual.empty else counterfactual.head(0)
            difficulty_summary = self._counterfactual_difficulty_summary(counter_subset, mechanism)
            reconciliation_status = str(getattr(plan_row, "reconciliation_status", "PASS"))
            if str(difficulty_summary["difficulty_bound_status"]).startswith("FAIL"):
                reconciliation_status = "FAIL"
            rows.append(
                {
                    "schema_version": str(getattr(plan_row, "schema_version", self.config.schema_version)),
                    "fraud_mechanism": mechanism,
                    "fraud_family": self._fraud_family(mechanism),
                    "configured_subtypes": "|".join(self.SUBTYPES_BY_MECHANISM.get(mechanism, ())),
                    "requested_unit_definition": self._requested_unit_definition(mechanism),
                    "allocation_basis": str(self.config.allocation_basis),
                    "composition_allocation_basis": str(
                        getattr(
                            plan_row,
                            "composition_allocation_basis",
                            self.config.composition_allocation_basis,
                        )
                    ),
                    "fraud_type_weight": float(getattr(plan_row, "fraud_type_weight", 0.0)),
                    "fraud_type_weight_share": float(
                        getattr(plan_row, "fraud_type_weight_share", 0.0)
                    ),
                    "requested_count": int(plan_row.requested_count),
                    "eligible_count": int(plan_row.eligible_count),
                    "planned_count": int(plan_row.planned_count),
                    "skipped_count": int(plan_row.skipped_count),
                    "skip_reasons": str(getattr(plan_row, "skip_reason", "") or ""),
                    "attempted_mutation_count": int(getattr(plan_row, "attempted_mutation_count", 0)),
                    "successful_mutation_event_count": int(getattr(plan_row, "successful_mutation_event_count", 0)),
                    "failed_mutation_count": int(getattr(plan_row, "failed_mutation_count", 0)),
                    "audit_row_count": int(len(audit_subset)),
                    "inserted_claim_count": int(getattr(plan_row, "inserted_claim_count", 0)),
                    "unique_affected_claim_count": int(getattr(plan_row, "actual_unique_claim_count", 0)),
                    "unique_affected_patient_count": int(getattr(plan_row, "actual_unique_patient_count", 0)),
                    "unique_affected_provider_count": int(getattr(plan_row, "actual_unique_provider_count", 0)),
                    "final_label_row_count": int(getattr(plan_row, "actual_label_count", 0)),
                    "independently_recomputed_delta_points": round(
                        float(pd.to_numeric(counter_subset.get("independently_recomputed_delta_points", 0), errors="coerce").fillna(0.0).sum()),
                        2,
                    ) if not counter_subset.empty else 0.0,
                    "independently_recomputed_delta_yen": int(
                        pd.to_numeric(counter_subset.get("independently_recomputed_delta_yen", 0), errors="coerce").fillna(0).sum()
                    ) if not counter_subset.empty else 0,
                    "actual_shortfall_reason": str(getattr(plan_row, "actual_shortfall_reason", "") or ""),
                    **difficulty_summary,
                    "reconciliation_status": reconciliation_status,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _allocated_subtype_count(total: int, subtype_index: int, subtype_count: int) -> int:
        if subtype_count <= 0:
            return 0
        base, remainder = divmod(max(int(total), 0), subtype_count)
        return base + int(subtype_index < remainder)

    def _build_subtype_reconciliation(
        self,
        plan: pd.DataFrame,
        labels: pd.DataFrame,
        audit: pd.DataFrame,
        counterfactual: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for plan_row in plan.itertuples(index=False):
            mechanism = str(getattr(plan_row, "fraud_mechanism", plan_row.fraud_type))
            configured = list(self.SUBTYPES_BY_MECHANISM.get(mechanism, ()))
            observed = (
                sorted(set(self._labels_for_plan_type(labels, mechanism).get("fraud_subtype", pd.Series(dtype=str)).astype(str)))
                if not labels.empty
                else []
            )
            subtypes = configured + [value for value in observed if value not in configured]
            for index, subtype in enumerate(subtypes):
                subset = self._labels_for_plan_type(labels, mechanism)
                subset = subset[subset.get("fraud_subtype", pd.Series("", index=subset.index)).astype(str).eq(subtype)]
                event_column = "mutation_event_id" if "mutation_event_id" in subset.columns else "mutation_id"
                successful = int(subset[event_column].dropna().astype(str).nunique()) if not subset.empty else 0
                requested = self._allocated_subtype_count(int(plan_row.requested_count), index, len(configured)) if index < len(configured) else 0
                planned = self._allocated_subtype_count(int(plan_row.planned_count), index, len(configured)) if index < len(configured) else 0
                skipped = self._allocated_subtype_count(int(plan_row.skipped_count), index, len(configured)) if index < len(configured) else 0
                failed = max(planned - successful, 0)
                mutation_ids = set(subset.get("mutation_id", pd.Series(dtype=str)).dropna().astype(str))
                audit_subset = audit[audit["mutation_id"].astype(str).isin(mutation_ids)] if mutation_ids and not audit.empty else audit.head(0)
                counter_subset = counterfactual[counterfactual["mutation_id"].astype(str).isin(mutation_ids)] if mutation_ids and not counterfactual.empty else counterfactual.head(0)
                inserted = int(
                    subset.loc[pd.to_numeric(subset.get("inserted_claim_flag", 0), errors="coerce").fillna(0).astype(int).eq(1), "claim_id"].nunique()
                ) if not subset.empty else 0
                accounting_ok = requested == planned + skipped and planned == successful + failed and successful <= planned
                if not counter_subset.empty:
                    accounting_ok = accounting_ok and not counter_subset["reconciliation_status"].astype(str).str.startswith("FAIL").any()
                difficulty_summary = self._counterfactual_difficulty_summary(counter_subset, mechanism)
                accounting_ok = accounting_ok and not str(
                    difficulty_summary["difficulty_bound_status"]
                ).startswith("FAIL")
                rows.append(
                    {
                        "schema_version": str(self.config.schema_version),
                        "fraud_mechanism": mechanism,
                        "fraud_family": self._fraud_family(mechanism),
                        "fraud_subtype": subtype,
                        "requested_unit_definition": self._requested_unit_definition(mechanism),
                        "allocation_basis": str(self.config.allocation_basis),
                        "composition_allocation_basis": str(
                            getattr(
                                plan_row,
                                "composition_allocation_basis",
                                self.config.composition_allocation_basis,
                            )
                        ),
                        "fraud_type_weight": float(getattr(plan_row, "fraud_type_weight", 0.0)),
                        "fraud_type_weight_share": float(
                            getattr(plan_row, "fraud_type_weight_share", 0.0)
                        ),
                        "requested_count": requested,
                        "eligible_count": int(plan_row.eligible_count),
                        "eligible_count_scope": "mechanism_shared",
                        "planned_count": planned,
                        "skipped_count": skipped,
                        "skip_reasons": str(getattr(plan_row, "skip_reason", "") or ""),
                        "attempted_mutation_count": planned,
                        "successful_mutation_event_count": successful,
                        "failed_mutation_count": failed,
                        "audit_row_count": int(len(audit_subset)),
                        "inserted_claim_count": inserted,
                        "unique_affected_claim_count": int(subset["claim_id"].nunique()) if not subset.empty else 0,
                        "unique_affected_patient_count": int(subset["patient_id"].nunique()) if not subset.empty else 0,
                        "unique_affected_provider_count": int(subset["provider_id"].nunique()) if not subset.empty else 0,
                        "final_label_row_count": int(len(subset)),
                        "independently_recomputed_delta_points": round(
                            float(pd.to_numeric(counter_subset.get("independently_recomputed_delta_points", 0), errors="coerce").fillna(0.0).sum()),
                            2,
                        ) if not counter_subset.empty else 0.0,
                        "independently_recomputed_delta_yen": int(
                            pd.to_numeric(counter_subset.get("independently_recomputed_delta_yen", 0), errors="coerce").fillna(0).sum()
                        ) if not counter_subset.empty else 0,
                        **difficulty_summary,
                        "reconciliation_status": "PASS" if accounting_ok else "FAIL",
                    }
                )
        return pd.DataFrame(rows)

    def _counterfactual_difficulty_summary(
        self,
        counterfactual: pd.DataFrame,
        mechanism: str,
    ) -> dict[str, object]:
        statuses = (
            counterfactual.get("difficulty_bound_status", pd.Series(dtype=str)).astype(str)
            if not counterfactual.empty
            else pd.Series(dtype=str)
        )
        if statuses.str.startswith("FAIL").any():
            bound_status = "FAIL"
        elif statuses.eq("PASS").any():
            bound_status = "PASS"
        else:
            bound_status = "NOT_APPLICABLE"
        observed = pd.to_numeric(
            counterfactual.get("observed_claim_total_multiplier", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        return {
            "fraud_difficulty_scenario": str(self.config.fraud_difficulty_scenario),
            "configured_amount_multiplier_upper_bound": self._amount_multiplier_upper_bound(mechanism),
            "configured_near_duplicate_quantity_perturbation_probability": self._difficulty_value(
                "near_duplicate_quantity_perturbation_probability"
            ),
            "configured_overuse_peer_rate_multiplier": self._difficulty_value(
                "overuse_peer_rate_multiplier"
            ),
            "configured_overuse_max_tests_per_claim": self._difficulty_value(
                "overuse_max_tests_per_claim"
            ),
            "clinical_compatibility_enforced": int(self._clinical_compatibility_enforced()),
            "max_observed_claim_total_multiplier": (
                round(float(observed.max()), 6) if not observed.empty else np.nan
            ),
            "difficulty_bound_status": bound_status,
        }

    def _build_prevalence_reconciliation(
        self,
        clean_tables: dict[str, pd.DataFrame],
        fraud_tables: dict[str, pd.DataFrame],
        plan: pd.DataFrame,
        labels: pd.DataFrame,
        audit: pd.DataFrame,
    ) -> dict[str, object]:
        clean_claim_ids = set(clean_tables.get("claims", pd.DataFrame()).get("claim_id", pd.Series(dtype=str)).astype(str))
        final_claim_ids = set(fraud_tables.get("claims", pd.DataFrame()).get("claim_id", pd.Series(dtype=str)).astype(str))
        labeled_claim_ids = set(labels.get("claim_id", pd.Series(dtype=str)).astype(str)) if not labels.empty else set()
        inserted_claim_ids = labeled_claim_ids - clean_claim_ids
        affected_clean_claim_ids = labeled_claim_ids & clean_claim_ids
        clean_claim_count = len(clean_claim_ids)
        final_claim_count = len(final_claim_ids)
        requested_count = int(pd.to_numeric(plan.get("requested_count", 0), errors="coerce").fillna(0).sum())
        planned_count = int(pd.to_numeric(plan.get("planned_count", 0), errors="coerce").fillna(0).sum())
        event_column = "mutation_event_id" if "mutation_event_id" in labels.columns else "mutation_id"
        successful_events = int(labels[event_column].dropna().astype(str).nunique()) if not labels.empty else 0
        label_rows = int(len(labels))
        labeled_claim_count = int(len(labeled_claim_ids))
        affected_provider_count = int(labels["provider_id"].nunique()) if not labels.empty else 0
        final_provider_count = int(fraud_tables.get("providers", pd.DataFrame()).get("provider_id", pd.Series(dtype=str)).nunique())
        target_rate = self.config.target_requested_mutation_event_rate
        denominator = int(self.config.requested_mutation_event_denominator or clean_claim_count)
        observation_counts = self._observation_window_counts(fraud_tables)
        final_claim_dates = pd.to_datetime(
            fraud_tables.get("claims", pd.DataFrame()).get(
                "claim_date", pd.Series(dtype=object)
            ),
            errors="coerce",
        )

        def rate_payload(numerator: int, denominator_value: int) -> dict[str, object]:
            return {
                "numerator": int(numerator),
                "denominator": int(denominator_value),
                "value": round(float(numerator) / denominator_value, 10) if denominator_value else 0.0,
            }

        return {
            "schema_version": str(self.config.schema_version),
            "allocation_basis": str(self.config.allocation_basis),
            "composition_allocation_basis": str(self.config.composition_allocation_basis),
            "fraud_type_weights": {
                str(row.fraud_mechanism): float(row.fraud_type_weight)
                for row in plan.itertuples(index=False)
                if float(row.fraud_type_weight) > 0
            },
            "requested_unit_definition": "mutation_event",
            "target_requested_mutation_event_rate": None if target_rate is None else float(target_rate),
            "legacy_target_fraud_rate": None if target_rate is None else float(target_rate),
            "legacy_target_fraud_rate_semantics": "deprecated alias for target_requested_mutation_event_rate; not final claim prevalence",
            "fraud_difficulty_scenario": str(self.config.fraud_difficulty_scenario),
            "observation_window_audit": {
                "configured_start_date": pd.Timestamp(
                    self._configured_observation_start
                ).strftime("%Y-%m-%d"),
                "configured_end_date": pd.Timestamp(
                    self._configured_observation_end
                ).strftime("%Y-%m-%d"),
                "clean_observed_start_date": pd.Timestamp(
                    self._clean_observed_start
                ).strftime("%Y-%m-%d"),
                "clean_observed_end_date": pd.Timestamp(
                    self._clean_observed_end
                ).strftime("%Y-%m-%d"),
                "final_claim_date_min": (
                    final_claim_dates.min().strftime("%Y-%m-%d")
                    if not final_claim_dates.empty and final_claim_dates.notna().any()
                    else ""
                ),
                "final_claim_date_max": (
                    final_claim_dates.max().strftime("%Y-%m-%d")
                    if not final_claim_dates.empty and final_claim_dates.notna().any()
                    else ""
                ),
                "out_of_window_counts": observation_counts,
                "status": (
                    "PASS"
                    if all(count == 0 for count in observation_counts.values())
                    else "FAIL"
                ),
                "boundary_semantics": (
                    "All injected claim and service dates remain within the configured "
                    "generation window; manuscript runs additionally require clean claim "
                    "support on the configured end date."
                ),
            },
            "fraud_difficulty_controls": {
                "clinical_compatibility_enforced": self._clinical_compatibility_enforced(),
                "upcoding_max_amount_multiplier": self._json_optional_number(
                    self._difficulty_value("upcoding_max_amount_multiplier")
                ),
                "drug_overprescribing_max_amount_multiplier": self._json_optional_number(
                    self._difficulty_value("drug_overprescribing_max_amount_multiplier")
                ),
                "near_duplicate_max_amount_multiplier": self._json_optional_number(
                    self._difficulty_value("near_duplicate_max_amount_multiplier")
                ),
                "near_duplicate_quantity_perturbation_probability": self._json_optional_number(
                    self._difficulty_value("near_duplicate_quantity_perturbation_probability")
                ),
                "overuse_peer_rate_multiplier": self._json_optional_number(
                    self._difficulty_value("overuse_peer_rate_multiplier")
                ),
                "overuse_max_tests_per_claim": self._json_optional_number(
                    self._difficulty_value("overuse_max_tests_per_claim")
                ),
            },
            "requested_mutation_event_count": requested_count,
            "requested_mutation_event_denominator": denominator,
            "requested_mutation_event_rate": rate_payload(requested_count, denominator),
            "planned_mutation_event_count": planned_count,
            "successful_mutation_event_count": successful_events,
            "successful_mutation_event_rate": rate_payload(successful_events, denominator),
            "unique_affected_clean_claim_count": int(len(affected_clean_claim_ids)),
            "inserted_claim_count": int(len(inserted_claim_ids)),
            "clean_claim_count": clean_claim_count,
            "final_claim_count": final_claim_count,
            "final_unique_labeled_claim_count": labeled_claim_count,
            "final_unique_labeled_claim_prevalence": rate_payload(labeled_claim_count, final_claim_count),
            "label_row_count": label_rows,
            "label_row_rate": rate_payload(label_rows, final_claim_count),
            "inserted_claim_prevalence": rate_payload(len(inserted_claim_ids), final_claim_count),
            "affected_provider_count": affected_provider_count,
            "final_provider_count": final_provider_count,
            "provider_level_prevalence": rate_payload(affected_provider_count, final_provider_count),
            "mutation_audit_row_count": int(len(audit)),
            "by_mechanism": [
                {
                    "fraud_mechanism": str(row.fraud_mechanism),
                    "requested_count": int(row.requested_count),
                    "planned_count": int(row.planned_count),
                    "successful_mutation_event_count": int(row.successful_mutation_event_count),
                    "final_label_row_count": int(row.actual_label_count),
                    "unique_affected_claim_count": int(row.actual_unique_claim_count),
                    "inserted_claim_count": int(row.inserted_claim_count),
                    "fraud_type_weight": float(row.fraud_type_weight),
                    "fraud_type_weight_share": float(row.fraud_type_weight_share),
                    "composition_allocation_basis": str(row.composition_allocation_basis),
                    "fraud_difficulty_scenario": str(row.fraud_difficulty_scenario),
                    "configured_amount_multiplier_upper_bound": self._json_optional_number(
                        self._amount_multiplier_upper_bound(row.fraud_mechanism)
                    ),
                    "clinical_compatibility_enforced": bool(
                        int(row.clinical_compatibility_enforced)
                    ),
                }
                for row in plan.itertuples(index=False)
            ],
        }

    def _write_reconciliation_artifacts(
        self,
        mechanism_reconciliation: pd.DataFrame,
        subtype_reconciliation: pd.DataFrame,
        prevalence_reconciliation: dict[str, object],
        counterfactual_audit: pd.DataFrame,
    ) -> None:
        for destination in [self.synthetic_dir, self.fraud_dir]:
            mechanism_reconciliation.to_csv(
                destination / "fraud_mechanism_reconciliation.csv",
                index=False,
                encoding="utf-8-sig",
            )
            subtype_reconciliation.to_csv(
                destination / "fraud_subtype_reconciliation.csv",
                index=False,
                encoding="utf-8-sig",
            )
            counterfactual_audit.to_csv(
                destination / "fraud_counterfactual_delta_audit.csv",
                index=False,
                encoding="utf-8-sig",
            )
            (destination / "fraud_prevalence_reconciliation.json").write_text(
                json.dumps(prevalence_reconciliation, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _prepare_near_duplicate_children(
        self,
        tables: dict[str, pd.DataFrame],
        old_claim_id: str,
        new_claim_id: str,
        new_claim_date: str,
        staged_children: dict[str, list[pd.DataFrame]],
        source_claim_total: float | None = None,
    ) -> dict[str, pd.DataFrame]:
        prepared: dict[str, pd.DataFrame] = {}
        specs = [
            ("claim_diagnoses", "claim_diagnosis_id", "CDX"),
            ("claim_procedures", "claim_procedure_id", "CPR"),
            ("claim_drugs", "claim_drug_id", "CDR"),
            ("claim_dpc", "claim_dpc_id", "DPC"),
        ]
        for table_name, id_col, prefix in specs:
            rows = self._prepare_copied_child_rows(
                tables,
                table_name,
                old_claim_id,
                new_claim_id,
                id_col,
                prefix,
            )
            if table_name in {"claim_procedures", "claim_drugs", "claim_dpc"}:
                self._shift_child_dates(rows, new_claim_date)
            if table_name == "claim_procedures" and not rows.empty:
                rows = rows.head(2).copy()
                perturbation_probability = float(
                    self._difficulty_value("near_duplicate_quantity_perturbation_probability")
                )
                if self.rng.random() < perturbation_probability and "quantity" in rows.columns and "points_per_unit" in rows.columns:
                    idx = rows.index[0]
                    proposed_quantity = int(rows.loc[idx, "quantity"]) + 1
                    proposed_total = round(proposed_quantity * float(rows.loc[idx, "points_per_unit"]), 2)
                    proposed_claim_total = float(source_claim_total or 0.0) + proposed_total - float(rows.loc[idx, "total_points"])
                    multiplier_bound = self._difficulty_value("near_duplicate_max_amount_multiplier")
                    within_bound = (
                        multiplier_bound is None
                        or not source_claim_total
                        or proposed_claim_total <= float(source_claim_total) * float(multiplier_bound)
                    )
                    if within_bound:
                        rows.loc[idx, "quantity"] = proposed_quantity
                        rows.loc[idx, "total_points"] = proposed_total
            prepared[table_name] = rows
        return prepared

    @staticmethod
    def _table_with_staged_children(table: pd.DataFrame, staged: list[pd.DataFrame]) -> pd.DataFrame:
        frames = [table, *[frame for frame in staged if frame is not None and not frame.empty]]
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else table

    @staticmethod
    def _shift_child_dates(rows: pd.DataFrame, new_claim_date: str) -> None:
        if rows.empty:
            return
        for column in ["service_date", "prescription_date", "admission_date", "discharge_date"]:
            if column in rows.columns:
                rows[column] = new_claim_date

    def _validate_prepared_inserted_claim(
        self,
        new_claim: dict[str, object],
        prepared: dict[str, pd.DataFrame],
    ) -> tuple[bool, float, str]:
        diagnoses = prepared.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty:
            return False, 0.0, "missing_diagnosis_rows"
        primary_count = int(diagnoses["diagnosis_role"].astype(str).str.upper().eq("PRIMARY").sum()) if "diagnosis_role" in diagnoses.columns else 0
        if primary_count != 1:
            return False, 0.0, "diagnosis_primary_count_not_one"
        if not self._diagnoses_age_compatible(new_claim, diagnoses):
            return False, 0.0, "copied_diagnosis_age_incompatible"
        procedure_points = self._sum_points(prepared.get("claim_procedures", pd.DataFrame()), "total_points")
        drug_points = self._sum_points(prepared.get("claim_drugs", pd.DataFrame()), "total_points")
        dpc_points = self._sum_points(prepared.get("claim_dpc", pd.DataFrame()), "total_dpc_points")
        claim_type = str(new_claim.get("claim_type", ""))
        if claim_type == "dpc" and dpc_points <= 0:
            return False, 0.0, "dpc_claim_missing_positive_dpc_detail"
        if claim_type != "dpc" and procedure_points <= 0:
            return False, 0.0, "non_dpc_claim_missing_positive_procedure_detail"
        amount = round(
            float(new_claim.get("base_points", 0.0) or 0.0) + procedure_points + drug_points + dpc_points,
            2,
        )
        if amount <= 0:
            return False, 0.0, "non_positive_recomputed_total_points"
        if procedure_points + drug_points + dpc_points <= 0:
            return False, 0.0, "missing_positive_evidence_rows"
        return True, amount, ""

    def _prepared_inserted_claim_is_auditable(
        self,
        new_claim: dict[str, object],
        prepared: dict[str, pd.DataFrame],
    ) -> bool:
        diagnoses = prepared.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty or "diagnosis_role" not in diagnoses.columns:
            return False
        primary_count = int(diagnoses["diagnosis_role"].astype(str).str.upper().eq("PRIMARY").sum())
        if primary_count != 1:
            return False
        if not self._diagnoses_age_compatible(new_claim, diagnoses):
            return False
        procedure_points = self._sum_points(prepared.get("claim_procedures", pd.DataFrame()), "total_points")
        drug_points = self._sum_points(prepared.get("claim_drugs", pd.DataFrame()), "total_points")
        dpc_points = self._sum_points(prepared.get("claim_dpc", pd.DataFrame()), "total_dpc_points")
        if str(new_claim.get("claim_type", "")) == "dpc":
            return dpc_points > 0
        return procedure_points + drug_points > 0

    def _prepared_children_clinically_compatible(
        self,
        prepared: dict[str, pd.DataFrame],
    ) -> bool:
        """Fail closed when a copied claim bundle adds an unintended signal."""

        if not self._clinical_compatibility_enforced():
            return True
        diagnoses = prepared.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty or not {"diagnosis_role", "icd10_code"}.issubset(diagnoses.columns):
            return False
        primary = diagnoses[
            diagnoses["diagnosis_role"].astype(str).str.upper().eq("PRIMARY")
        ]
        if len(primary) != 1:
            return False
        icd10 = str(primary.iloc[0]["icd10_code"])
        rules = load_clinical_rule_files()

        procedures = prepared.get("claim_procedures", pd.DataFrame())
        if not procedures.empty:
            if "procedure_category" not in procedures.columns:
                return False
            procedure_ok = procedures.apply(
                lambda row: diagnosis_procedure_compatible(
                    icd10,
                    str(row.get("procedure_category", "")),
                    rules.get("diagnosis_procedure_compatibility"),
                )
                and provider_specialty_procedure_compatible(
                    str(row.get("provider_specialty", "")),
                    str(row.get("procedure_category", "")),
                    rules.get("provider_specialty_procedure_rules"),
                ),
                axis=1,
            )
            if not bool(procedure_ok.all()):
                return False

        drugs = prepared.get("claim_drugs", pd.DataFrame())
        if not drugs.empty:
            if "drug_class" not in drugs.columns:
                return False
            drug_ok = drugs["drug_class"].map(
                lambda drug_class: diagnosis_drug_compatible(
                    icd10,
                    str(drug_class),
                    rules.get("diagnosis_drug_compatibility"),
                )
            )
            if not bool(drug_ok.all()):
                return False

        dpc = prepared.get("claim_dpc", pd.DataFrame())
        if not dpc.empty:
            if "mdc_code" not in dpc.columns:
                return False
            dpc_ok = dpc["mdc_code"].map(
                lambda mdc_code: dpc_mdc_icd_compatible(
                    str(mdc_code),
                    icd10,
                    rules.get("dpc_mdc_icd_compatibility"),
                )
            )
            if not bool(dpc_ok.all()):
                return False
        return True

    def _diagnoses_age_compatible(
        self,
        claim: dict[str, object] | pd.Series,
        diagnoses: pd.DataFrame,
    ) -> bool:
        if diagnoses.empty or "icd10_code" not in diagnoses.columns:
            return False
        if "patient_age_at_claim" not in claim:
            return False
        age = pd.to_numeric(claim.get("patient_age_at_claim"), errors="coerce")
        if pd.isna(age) or float(age) < 0:
            return False
        rules = getattr(self, "_icd_age_constraint_rules", None)
        if rules is None:
            rules = load_clinical_rule_files().get("icd_age_sex_constraints", [])
            self._icd_age_constraint_rules = rules
        codes = diagnoses["icd10_code"].astype(str).map(
            lambda value: str(value).strip().upper().replace(".", "")
        )
        for rule in rules:
            if "max_age_years" not in rule and "min_age_years" not in rule:
                continue
            prefixes = tuple(
                str(prefix).strip().upper().replace(".", "")
                for prefix in rule.get("icd10_prefixes", []) or []
            )
            if not prefixes or not codes.str.startswith(prefixes).any():
                continue
            if "max_age_years" in rule and float(age) > float(rule["max_age_years"]):
                return False
            if "min_age_years" in rule and float(age) < float(rule["min_age_years"]):
                return False
        return True

    @staticmethod
    def _sum_points(table: pd.DataFrame, column: str) -> float:
        if table is None or table.empty or column not in table.columns:
            return 0.0
        return float(pd.to_numeric(table[column], errors="coerce").fillna(0.0).sum())

    def _detail_point_aliases(self, prepared: dict[str, pd.DataFrame]) -> dict[str, float]:
        return {
            "procedure_points": round(self._sum_points(prepared.get("claim_procedures", pd.DataFrame()), "total_points"), 2),
            "drug_points": round(self._sum_points(prepared.get("claim_drugs", pd.DataFrame()), "total_points"), 2),
            "dpc_points": round(self._sum_points(prepared.get("claim_dpc", pd.DataFrame()), "total_dpc_points"), 2),
        }

    def _extend_episode_to_claim_date(self, tables: dict[str, pd.DataFrame], episode_id: str, new_date: pd.Timestamp) -> None:
        if "episodes" not in tables or tables["episodes"].empty:
            return
        episode = self._episode_row_by_id(tables, episode_id)
        if episode is None:
            return
        row_index = episode.name
        current_end = pd.to_datetime(
            episode.get("episode_end_date"),
            errors="coerce",
        )
        new_end = pd.Timestamp(new_date).normalize()
        if pd.isna(current_end) or pd.Timestamp(current_end).normalize() >= new_end:
            return
        episodes = tables["episodes"]
        new_end_text = new_end.strftime("%Y-%m-%d")
        episodes.at[row_index, "episode_end_date"] = new_end_text
        if "end_date" in episodes.columns:
            episodes.at[row_index, "end_date"] = new_end_text
        if "duration_days" in episodes.columns:
            start = pd.to_datetime(
                episode.get("episode_start_date"),
                errors="coerce",
            )
            if pd.notna(start):
                episodes.at[row_index, "duration_days"] = int(
                    (new_end - pd.Timestamp(start).normalize()).days
                )

    @staticmethod
    def _set_episode_date_fields(
        episode: dict[str, object] | pd.Series,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> None:
        start = pd.Timestamp(start_date).normalize()
        end = pd.Timestamp(end_date).normalize()
        if end < start:
            raise ValueError("episode_end_date must be on or after episode_start_date.")
        start_text = start.strftime("%Y-%m-%d")
        end_text = end.strftime("%Y-%m-%d")
        episode["episode_start_date"] = start_text
        episode["episode_end_date"] = end_text
        if "start_date" in episode:
            episode["start_date"] = start_text
        if "end_date" in episode:
            episode["end_date"] = end_text
        if "duration_days" in episode:
            episode["duration_days"] = int((end - start).days)

    def _set_claim_date_fields(
        self,
        claim: dict[str, object] | pd.Series,
        claim_date: pd.Timestamp,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        date = pd.Timestamp(claim_date)
        claim["claim_date"] = date.strftime("%Y-%m-%d")
        if "claim_month" in claim:
            claim["claim_month"] = int(date.month)
        if "claim_year" in claim:
            claim["claim_year"] = int(date.year)
        if "service_month" in claim:
            claim["service_month"] = date.strftime("%Y-%m")
        if "submission_month" in claim:
            claim["submission_month"] = (date + pd.DateOffset(months=1)).strftime("%Y-%m")
        if "patient_age_at_claim" in claim:
            patient_id = str(claim.get("patient_id", ""))
            claim["patient_age_at_claim"] = self._patient_age_for_date(
                patient_id,
                date,
                tables,
            )

    def _patient_age_for_date(
        self,
        patient_id: str,
        date: pd.Timestamp,
        tables: dict[str, pd.DataFrame],
    ) -> int:
        if not hasattr(self, "_patient_birth_year_by_id"):
            self._initialize_patient_birth_year_index(tables)
        if str(patient_id) not in self._patient_birth_year_by_id:
            raise ValueError(
                "Date-shifted claims require exactly one matching patient birth year."
            )
        return int(
            ClaimGenerator._calendar_year_age_at_claim(
                pd.Series([pd.Timestamp(date)]),
                pd.Series([self._patient_birth_year_by_id[str(patient_id)]]),
            ).iloc[0]
        )

    def _initialize_patient_birth_year_index(
        self,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        patients = tables.get("patients", pd.DataFrame())
        if not {"patient_id", "birth_year"}.issubset(patients.columns):
            raise ValueError(
                "Fraud claim-date handling requires patient_id and birth_year."
            )
        patient_ids = patients["patient_id"].astype(str)
        birth_years = pd.to_numeric(patients["birth_year"], errors="coerce")
        if (
            patient_ids.duplicated().any()
            or birth_years.isna().any()
            or (birth_years % 1 != 0).any()
        ):
            raise ValueError(
                "Fraud claim-date handling requires unique patients with integral birth_year values."
            )
        self._patient_birth_year_by_id = dict(
            zip(patient_ids, birth_years.astype(int), strict=True)
        )

    def _initialize_episode_position_index(self, tables: dict[str, pd.DataFrame]) -> None:
        claims = tables.get("claims", pd.DataFrame())
        if claims.empty or "episode_id" not in claims.columns:
            self._episode_position_index = {}
            return
        work = claims[["episode_id", "claim_date", "claim_sequence_in_episode"]].copy()
        work["_claim_date"] = pd.to_datetime(work["claim_date"], errors="coerce")
        work["_sequence"] = pd.to_numeric(work["claim_sequence_in_episode"], errors="coerce").fillna(0).astype(int)
        grouped = work.groupby(work["episode_id"].astype(str), sort=False).agg(
            max_claim_date=("_claim_date", "max"),
            max_sequence=("_sequence", "max"),
        )
        self._episode_position_index = {
            str(episode_id): {
                "max_claim_date": pd.Timestamp(row["max_claim_date"]) if pd.notna(row["max_claim_date"]) else pd.NaT,
                "max_sequence": int(row["max_sequence"]) if pd.notna(row["max_sequence"]) else 0,
            }
            for episode_id, row in grouped.iterrows()
        }

    def _next_episode_claim_position(
        self,
        tables: dict[str, pd.DataFrame],
        staged_claims: list[dict[str, object]],
        episode_id: str,
        source_date: pd.Timestamp,
        day_shift: int,
    ) -> tuple[pd.Timestamp, int]:
        shifted_date = source_date + pd.Timedelta(days=day_shift)
        position_index = getattr(self, "_episode_position_index", None)
        if position_index is not None:
            state = position_index.get(
                str(episode_id),
                {"max_claim_date": pd.NaT, "max_sequence": 0},
            )
            max_date = state.get("max_claim_date", pd.NaT)
            if pd.notna(max_date) and shifted_date <= pd.Timestamp(max_date):
                shifted_date = pd.Timestamp(max_date) + pd.Timedelta(days=1)
            next_sequence = int(state.get("max_sequence", 0) or 0) + 1
            return shifted_date, next_sequence

        claims = tables.get("claims", pd.DataFrame())
        if staged_claims:
            claims = pd.concat([claims, pd.DataFrame(staged_claims)], ignore_index=True)
        if claims.empty or "episode_id" not in claims.columns:
            return shifted_date, 1

        episode_claims = claims[claims["episode_id"].astype(str) == str(episode_id)].copy()
        if episode_claims.empty:
            return shifted_date, 1

        claim_dates = pd.to_datetime(episode_claims.get("claim_date", pd.Series(dtype=object)), errors="coerce").dropna()
        if not claim_dates.empty and shifted_date <= claim_dates.max():
            shifted_date = claim_dates.max() + pd.Timedelta(days=1)

        sequence = pd.to_numeric(
            episode_claims.get("claim_sequence_in_episode", pd.Series(dtype=object)),
            errors="coerce",
        ).dropna()
        next_sequence = int(sequence.max()) + 1 if not sequence.empty else 1
        return shifted_date, next_sequence

    def _register_episode_claim_position(
        self,
        episode_id: str,
        claim_date: pd.Timestamp,
        sequence: int,
    ) -> None:
        position_index = getattr(self, "_episode_position_index", None)
        if position_index is None:
            return
        position_index[str(episode_id)] = {
            "max_claim_date": pd.Timestamp(claim_date),
            "max_sequence": int(sequence),
        }

    def _next_claim_id(self, tables: dict[str, pd.DataFrame], staged_claims: list[dict[str, object]] | None = None) -> str:
        allocated = getattr(self, "_allocated_claim_ids", None)
        if allocated is not None and hasattr(self, "_claim_id_counter"):
            while True:
                self._claim_id_counter += 1
                candidate = f"CL{self._claim_id_counter:010d}"
                if candidate not in allocated:
                    allocated.add(candidate)
                    return candidate

        claims = tables.get("claims", pd.DataFrame())
        existing = set(claims.get("claim_id", pd.Series(dtype=str)).dropna().astype(str))
        existing.update(str(row.get("claim_id")) for row in (staged_claims or []) if row.get("claim_id") is not None)
        max_seen = 0
        for value in existing:
            if value.startswith("CL") and value[2:].isdigit():
                max_seen = max(max_seen, int(value[2:]))
        seq = max(max_seen + 1, len(existing) + 1)
        while True:
            candidate = f"CL{seq:010d}"
            if candidate not in existing:
                return candidate
            seq += 1

    def _next_episode_id(self, tables: dict[str, pd.DataFrame]) -> str:
        allocated = getattr(self, "_allocated_episode_ids", None)
        if allocated is not None and hasattr(self, "_episode_id_counter"):
            while True:
                self._episode_id_counter += 1
                candidate = f"E{self._episode_id_counter:08d}"
                if candidate not in allocated:
                    allocated.add(candidate)
                    return candidate

        episodes = tables.get("episodes", pd.DataFrame())
        existing = set(
            episodes.get("episode_id", pd.Series(dtype=str)).dropna().astype(str)
        )
        seq = self._max_prefixed_id(existing, "E") + 1
        while True:
            candidate = f"E{seq:08d}"
            if candidate not in existing:
                return candidate
            seq += 1

    def _record_candidate_skip(
        self,
        fraud_type: str,
        claim_id: object,
        patient_id: object,
        provider_id: object,
        candidate_table: str,
        candidate_key: object,
        skip_reason: str,
    ) -> None:
        rows = getattr(self, "_candidate_skip_rows", None)
        if rows is None:
            rows = []
            self._candidate_skip_rows = rows
        rows.append(
            {
                "fraud_type": fraud_type,
                "claim_id": str(claim_id),
                "patient_id": str(patient_id),
                "provider_id": str(provider_id),
                "candidate_table": candidate_table,
                "candidate_key": str(candidate_key),
                "skip_reason": str(skip_reason),
                "stage": "fraud_injection",
            }
        )

    def _append_label(
        self,
        labels: list[dict[str, object]],
        claim_id: object,
        patient_id: object,
        provider_id: object,
        fraud_type: str,
        fraud_subtype: str,
        rule_id: str,
        severity: str,
        amount_points: float,
        explanation: str,
        evidence_table: str,
        evidence_key: object,
        before_value: object,
        after_value: object,
        *,
        source_claim_id: object | None = None,
        affected_entity_type: str = "claim",
        affected_entity_id: object | None = None,
        mutation_event_id: str | None = None,
    ) -> bool:
        claim_key = str(claim_id)
        existing = self._claim_mutation_counts.get(claim_key, 0)
        if (not self.config.allow_multi_fraud_claims) and existing >= self.config.max_mutations_per_claim:
            return False
        self._claim_mutation_counts[claim_key] = existing + 1
        amount_points = round(max(float(amount_points), 0.0), 2)
        mutation_id = f"MUT{len(getattr(self, '_audit_rows', [])) + 1:012d}"
        mechanism = str(fraud_type)
        family = self._fraud_family(mechanism)
        clean_claim_ids = getattr(self, "_clean_claim_ids", {claim_key})
        inserted_claim_flag = int(claim_key not in clean_claim_ids)
        source_claim_key = (
            str(source_claim_id)
            if source_claim_id is not None
            else ("" if inserted_claim_flag else claim_key)
        )
        entity_id = str(affected_entity_id) if affected_entity_id is not None else claim_key
        event_id = str(mutation_event_id or mutation_id)
        requested_unit = self._requested_unit_definition(mechanism)
        schema_version = str(getattr(self.config, "schema_version", self.SCHEMA_VERSION))
        difficulty_scenario = str(self.config.fraud_difficulty_scenario)
        amount_multiplier_bound = self._amount_multiplier_upper_bound(mechanism)
        near_perturbation_probability = self._difficulty_value(
            "near_duplicate_quantity_perturbation_probability"
        )
        overuse_peer_rate_multiplier = self._difficulty_value("overuse_peer_rate_multiplier")
        overuse_max_tests_per_claim = self._difficulty_value("overuse_max_tests_per_claim")
        compatibility_enforced = int(self._clinical_compatibility_enforced())
        rule_version = "v2.0"
        getattr(self, "_audit_rows").append(
            {
                "mutation_id": mutation_id,
                "fraud_type": mechanism,
                "schema_version": schema_version,
                "fraud_mechanism": mechanism,
                "fraud_family": family,
                "fraud_subtype": fraud_subtype,
                "mutation_event_id": event_id,
                "source_claim_id": source_claim_key,
                "inserted_claim_flag": inserted_claim_flag,
                "affected_entity_type": str(affected_entity_type),
                "affected_entity_id": entity_id,
                "requested_unit_definition": requested_unit,
                "fraud_difficulty_scenario": difficulty_scenario,
                "configured_amount_multiplier_upper_bound": amount_multiplier_bound,
                "configured_near_duplicate_quantity_perturbation_probability": near_perturbation_probability,
                "configured_overuse_peer_rate_multiplier": overuse_peer_rate_multiplier,
                "configured_overuse_max_tests_per_claim": overuse_max_tests_per_claim,
                "clinical_compatibility_enforced": compatibility_enforced,
                "table_name": evidence_table,
                "primary_key": str(evidence_key),
                "claim_id": str(claim_id),
                "patient_id": str(patient_id),
                "provider_id": str(provider_id),
                "before_value": str(before_value),
                "after_value": str(after_value),
                "delta_points": amount_points,
                "delta_yen": int(round(amount_points * self.config.cost_yen_per_point)),
                "changed_column": "total_points",
                "before_json": pd.Series({"value": before_value}).to_json(force_ascii=False),
                "after_json": pd.Series({"value": after_value}).to_json(force_ascii=False),
                "clean_row_hash": self._stable_hash(before_value),
                "fraud_row_hash": self._stable_hash(after_value),
                "counterfactual_claim_total_before": str(before_value),
                "counterfactual_claim_total_after": str(after_value),
                "clean_total_points": np.nan,
                "injected_total_points": np.nan,
                "independently_recomputed_delta_points": np.nan,
                "independently_recomputed_delta_yen": np.nan,
                "counterfactual_reconciliation_status": "PENDING",
                "mutation_reason": explanation,
                "rule_version": rule_version,
                "seed": int(self.config.random_seed),
            }
        )
        labels.append(
            {
                "fraud_label_id": f"FL{len(labels) + 1:012d}",
                "claim_id": str(claim_id),
                "patient_id": str(patient_id),
                "provider_id": str(provider_id),
                "fraud_flag": 1,
                "is_fraud": 1,
                "fraud_type": mechanism,
                "fraud_subtype": fraud_subtype,
                "fraud_rule_id": rule_id,
                "rule_version": rule_version,
                "fraud_severity": severity,
                "fraud_amount_points": amount_points,
                "fraud_amount_yen": int(round(amount_points * self.config.cost_yen_per_point)),
                "mutation_id": mutation_id,
                "evidence_table": evidence_table,
                "evidence_key": str(evidence_key),
                "label_confidence": 0.95,
                "injected_at_stage": "fraud_injection",
                "explanation": explanation,
                "schema_version": schema_version,
                "fraud_mechanism": mechanism,
                "fraud_family": family,
                "mutation_event_id": event_id,
                "source_claim_id": source_claim_key,
                "inserted_claim_flag": inserted_claim_flag,
                "affected_entity_type": str(affected_entity_type),
                "affected_entity_id": entity_id,
                "requested_unit_definition": requested_unit,
                "fraud_difficulty_scenario": difficulty_scenario,
                "configured_amount_multiplier_upper_bound": amount_multiplier_bound,
                "configured_near_duplicate_quantity_perturbation_probability": near_perturbation_probability,
                "configured_overuse_peer_rate_multiplier": overuse_peer_rate_multiplier,
                "configured_overuse_max_tests_per_claim": overuse_max_tests_per_claim,
                "clinical_compatibility_enforced": compatibility_enforced,
                "clean_total_points": np.nan,
                "injected_total_points": np.nan,
                "independently_recomputed_delta_points": np.nan,
                "independently_recomputed_delta_yen": np.nan,
                "counterfactual_reconciliation_status": "PENDING",
            }
        )
        return True

    @classmethod
    def _fraud_family(cls, mechanism: object) -> str:
        return cls.FRAUD_FAMILY_BY_MECHANISM.get(str(mechanism), str(mechanism))

    @classmethod
    def _requested_unit_definition(cls, mechanism: object) -> str:
        return cls.REQUESTED_UNIT_BY_MECHANISM.get(str(mechanism), "mutation_event")

    def _difficulty_value(self, name: str) -> object:
        explicit = getattr(self.config, name, None)
        if explicit is not None:
            return explicit
        profile = self.DIFFICULTY_PROFILES[str(self.config.fraud_difficulty_scenario)]
        return profile.get(name)

    @staticmethod
    def _json_optional_number(value: object) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    def _clinical_compatibility_enforced(self) -> bool:
        return bool(self.config.require_clinical_compatibility) or str(
            self.config.fraud_difficulty_scenario
        ) != "legacy"

    def _validate_difficulty_configuration(self) -> None:
        unknown_weight_types = sorted(
            set(self.config.fraud_type_weights) - self.VALID_FRAUD_TYPES
        )
        if unknown_weight_types:
            raise ValueError(f"Unknown fraud_type_weights key(s): {unknown_weight_types}")
        non_positive_requested = sorted(
            mechanism
            for mechanism, requested_count in self._requested_counts().items()
            if requested_count > 0
            and mechanism in self.config.fraud_type_weights
            and float(self.config.fraud_type_weights[mechanism]) <= 0
        )
        if non_positive_requested:
            raise ValueError(
                "fraud_type_weights must be positive for requested fraud mechanisms: "
                f"{non_positive_requested}"
            )
        valid_composition_bases = {
            "disabled_zero_counts",
            "equal_weights_largest_remainder",
            "fraud_type_weights_largest_remainder",
            "explicit_mechanism_counts",
        }
        if self.config.composition_allocation_basis not in valid_composition_bases:
            raise ValueError(
                "composition_allocation_basis must identify disabled, equal-weight, "
                "weighted largest-remainder, or explicit-count allocation."
            )
        scenario = str(self.config.fraud_difficulty_scenario)
        if scenario not in self.DIFFICULTY_PROFILES:
            raise ValueError(
                "fraud_difficulty_scenario must be legacy, corrected_primary, or harder_challenge."
            )
        for name in (
            "upcoding_max_amount_multiplier",
            "drug_overprescribing_max_amount_multiplier",
            "near_duplicate_max_amount_multiplier",
            "overuse_peer_rate_multiplier",
        ):
            value = getattr(self.config, name, None)
            if value is not None and float(value) < 1.0:
                raise ValueError(f"{name} must be at least 1.0 when supplied.")
        probability = getattr(
            self.config,
            "near_duplicate_quantity_perturbation_probability",
            None,
        )
        if probability is not None and not 0 <= float(probability) <= 1:
            raise ValueError(
                "near_duplicate_quantity_perturbation_probability must be between 0 and 1."
            )
        maximum = getattr(self.config, "overuse_max_tests_per_claim", None)
        if maximum is not None and int(maximum) <= 0:
            raise ValueError("overuse_max_tests_per_claim must be positive when supplied.")

    def _amount_multiplier_upper_bound(self, mechanism: object) -> float | None:
        field = {
            "upcoding": "upcoding_max_amount_multiplier",
            "drug_overprescribing": "drug_overprescribing_max_amount_multiplier",
            "duplicate_near_claim": "near_duplicate_max_amount_multiplier",
        }.get(str(mechanism))
        if field is None:
            return None
        value = self._difficulty_value(field)
        return None if value is None else float(value)

    def _claim_can_receive_label(self, claim_id: object) -> bool:
        if self.config.allow_multi_fraud_claims:
            return True
        return self._claim_mutation_counts.get(str(claim_id), 0) < int(self.config.max_mutations_per_claim)

    def _filter_mutable_claims(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "claim_id" not in df.columns or self.config.allow_multi_fraud_claims:
            return df
        return df[df["claim_id"].map(self._claim_can_receive_label)].copy()

    def _filter_pristine_copy_sources(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return clean claims whose child rows have not been mutated.

        Copy-based mechanisms create a new label for the inserted claim, so a
        source changed by an earlier mechanism cannot be used even when
        multi-fraud labels are otherwise enabled.  Falling back when
        ``_clean_claim_ids`` is absent keeps focused unit helpers usable while
        production runs enforce both clean provenance and zero prior changes.
        """

        if df.empty or "claim_id" not in df.columns:
            return df
        claim_ids = df["claim_id"].astype(str)
        mutation_counts = getattr(self, "_claim_mutation_counts", {})
        mask = claim_ids.map(lambda claim_id: int(mutation_counts.get(claim_id, 0)) == 0)
        clean_claim_ids = getattr(self, "_clean_claim_ids", None)
        if clean_claim_ids is not None:
            clean_ids = {str(claim_id) for claim_id in clean_claim_ids}
            mask &= claim_ids.isin(clean_ids)
        return df.loc[mask].copy()

    def _annotate_last_audit(self, **values: object) -> None:
        audit_rows = getattr(self, "_audit_rows", [])
        if not audit_rows:
            return
        audit_rows[-1].update(values)

    @staticmethod
    def _numeric_if_possible(value: object) -> object:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return value
        return int(numeric) if numeric.is_integer() else numeric

    def _sample(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        if df.empty or n <= 0:
            return df.head(0)
        n = min(n, len(df))
        positions = self.rng.choice(np.arange(len(df)), size=n, replace=False)
        return df.iloc[positions].copy()

    def _sample_unique_claims(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        if df.empty or "claim_id" not in df.columns or self.config.allow_multi_fraud_claims:
            return self._sample(df, n)
        shuffled = self._sample(df, len(df))
        unique = shuffled.drop_duplicates("claim_id", keep="first")
        return self._sample(unique, n)

    @staticmethod
    def _infer_procedure_category(name: object) -> str:
        text = str(name or "")
        if any(token in text for token in ["手術", "整復術", "摘出術", "切除術"]):
            return "surgery"
        if any(token in text for token in ["検査", "判断料", "ＣＲＰ", "血液"]):
            return "laboratory"
        if any(token in text for token in ["撮影", "ＭＲＩ", "ＣＴ", "画像"]):
            return "imaging"
        if any(token in text for token in ["入院料", "入院基本料"]):
            return "inpatient_base"
        if any(token in text for token in ["初診料", "再診料"]):
            return "consultation"
        if any(token in text for token in ["管理", "指導"]):
            return "management"
        if any(token in text for token in ["注射"]):
            return "injection"
        if any(token in text for token in ["処置", "療法"]):
            return "treatment"
        if "救急" in text:
            return "emergency"
        return "treatment"

    @staticmethod
    def _procedure_family(category: object) -> str:
        mapping = {
            "consultation": "evaluation",
            "management": "evaluation",
            "laboratory": "diagnostic_test",
            "imaging": "diagnostic_imaging",
            "treatment": "therapeutic",
            "injection": "therapeutic",
            "surgery": "surgical",
            "inpatient_base": "facility",
            "emergency": "facility",
        }
        return mapping.get(str(category), "other")

    @staticmethod
    def _infer_drug_class(text: object) -> str:
        value = str(text or "")
        patterns = {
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
        for drug_class, tokens in patterns.items():
            if any(token in value for token in tokens):
                return drug_class
        return ""

    @staticmethod
    def _therapeutic_class(drug_class: object) -> str:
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

    def _copy_child_rows(
        self,
        tables: dict[str, pd.DataFrame],
        table_name: str,
        old_claim_id: str,
        new_claim_id: str,
        id_col: str,
        prefix: str,
        *,
        patient_id: object | None = None,
        provider_id: object | None = None,
        claim_date: str | None = None,
    ) -> int:
        rows = self._prepare_copied_child_rows(
            tables,
            table_name,
            old_claim_id,
            new_claim_id,
            id_col,
            prefix,
            patient_id=patient_id,
            provider_id=provider_id,
        )
        if rows.empty:
            return 0
        if claim_date is not None:
            self._shift_child_dates(rows, claim_date)
        table = tables[table_name]
        tables[table_name] = pd.concat([table, rows], ignore_index=True)
        return int(len(rows))

    def _stage_child_rows(
        self,
        tables: dict[str, pd.DataFrame],
        staged_children: dict[str, list[pd.DataFrame]],
        table_name: str,
        old_claim_id: str,
        new_claim_id: str,
        id_col: str,
        prefix: str,
        *,
        patient_id: object | None = None,
        provider_id: object | None = None,
        claim_date: str | None = None,
    ) -> int:
        rows = self._prepare_copied_child_rows(
            tables,
            table_name,
            old_claim_id,
            new_claim_id,
            id_col,
            prefix,
            patient_id=patient_id,
            provider_id=provider_id,
        )
        if rows.empty:
            return 0
        if claim_date is not None:
            self._shift_child_dates(rows, claim_date)
        staged_children.setdefault(table_name, []).append(rows)
        return int(len(rows))

    def _prepare_copied_child_rows(
        self,
        tables: dict[str, pd.DataFrame],
        table_name: str,
        old_claim_id: str,
        new_claim_id: str,
        id_col: str,
        prefix: str,
        *,
        patient_id: object | None = None,
        provider_id: object | None = None,
        table_for_ids: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        table = tables.get(table_name)
        if table is None or "claim_id" not in table.columns or id_col not in table.columns:
            return pd.DataFrame()
        claim_index = getattr(self, "_child_claim_index", {}).get(table_name, {})
        row_index = claim_index.get(str(old_claim_id))
        if row_index is not None:
            rows = table.loc[row_index].copy()
        else:
            rows = table[table["claim_id"].astype(str) == str(old_claim_id)].copy()
        if table_name == "claim_diagnoses":
            rows = self._normalize_copied_diagnoses(
                tables,
                table,
                rows,
                old_claim_id,
                new_claim_id,
                id_col,
                prefix,
                patient_id=patient_id,
                provider_id=provider_id,
            )
        if rows.empty:
            return rows
        id_table = table_for_ids if table_for_ids is not None else table
        rows[id_col] = self._next_child_ids(id_table, id_col, prefix, len(rows))
        rows["claim_id"] = str(new_claim_id)
        if patient_id is not None and "patient_id" in rows.columns:
            rows["patient_id"] = str(patient_id)
        if provider_id is not None and "provider_id" in rows.columns:
            rows["provider_id"] = str(provider_id)
        return rows

    def _normalize_copied_diagnoses(
        self,
        tables: dict[str, pd.DataFrame],
        table: pd.DataFrame,
        rows: pd.DataFrame,
        old_claim_id: str,
        new_claim_id: str,
        id_col: str,
        prefix: str,
        *,
        patient_id: object | None = None,
        provider_id: object | None = None,
    ) -> pd.DataFrame:
        if rows.empty:
            rows = self._fallback_primary_diagnosis_row(
                tables,
                table,
                old_claim_id,
                new_claim_id,
                id_col,
                prefix,
                patient_id=patient_id,
                provider_id=provider_id,
            )
        if rows.empty:
            return rows
        rows = rows.reset_index(drop=True).copy()
        if "diagnosis_role" not in rows.columns:
            rows["diagnosis_role"] = "SECONDARY"
        roles = rows["diagnosis_role"].astype(str).str.upper()
        primary_positions = list(np.flatnonzero(roles.eq("PRIMARY").to_numpy()))
        if not primary_positions:
            rows.loc[rows.index[0], "diagnosis_role"] = "PRIMARY"
        else:
            keep_position = primary_positions[0]
            rows.loc[rows.index[keep_position], "diagnosis_role"] = "PRIMARY"
            for position in primary_positions[1:]:
                rows.loc[rows.index[position], "diagnosis_role"] = "SECONDARY"
        rows.loc[rows["diagnosis_role"].astype(str).str.upper() != "PRIMARY", "diagnosis_role"] = "SECONDARY"
        primary_count = int(rows["diagnosis_role"].astype(str).str.upper().eq("PRIMARY").sum())
        if primary_count != 1:
            raise ValueError(f"Copied diagnoses for {new_claim_id} must contain exactly one PRIMARY row.")
        return rows

    def _fallback_primary_diagnosis_row(
        self,
        tables: dict[str, pd.DataFrame],
        table: pd.DataFrame,
        old_claim_id: str,
        new_claim_id: str,
        id_col: str,
        prefix: str,
        *,
        patient_id: object | None = None,
        provider_id: object | None = None,
    ) -> pd.DataFrame:
        claim = self._claim_row_by_id(tables, old_claim_id)
        if claim is None:
            return table.head(0).copy()
        diagnosis_code = str(claim.get("primary_diagnosis_code", "") or "UNKNOWN")
        claim_date = str(claim.get("claim_date", "") or "")
        row = {column: "" for column in table.columns}
        row[id_col] = self._next_child_ids(table, id_col, prefix, 1)[0]
        row["claim_id"] = str(new_claim_id)
        if "patient_id" in row:
            row["patient_id"] = str(patient_id if patient_id is not None else claim.get("patient_id", ""))
        if "provider_id" in row:
            row["provider_id"] = str(provider_id if provider_id is not None else claim.get("provider_id", ""))
        if "diagnosis_code" in row:
            row["diagnosis_code"] = diagnosis_code
        if "diagnosis_name_ja" in row:
            row["diagnosis_name_ja"] = "Unknown diagnosis"
        if "diagnosis_name_en" in row:
            row["diagnosis_name_en"] = "Unknown diagnosis"
        if "icd10_code" in row:
            row["icd10_code"] = diagnosis_code
        if "diagnosis_role" in row:
            row["diagnosis_role"] = "PRIMARY"
        if "onset_date" in row:
            row["onset_date"] = claim_date
        if "is_chronic" in row:
            row["is_chronic"] = 0
        if "is_suspected" in row:
            row["is_suspected"] = 0
        return pd.DataFrame([row], columns=table.columns)

    def _next_child_ids(self, table: pd.DataFrame, id_col: str, prefix: str, count: int) -> list[str]:
        if count <= 0:
            return []
        allocated_by_col = getattr(self, "_allocated_child_ids", None)
        counters = getattr(self, "_child_id_counters", None)
        if allocated_by_col is not None and counters is not None and id_col in counters:
            allocated = allocated_by_col.setdefault(id_col, set())
            out: list[str] = []
            while len(out) < count:
                counters[id_col] += 1
                candidate = f"{prefix}{counters[id_col]:012d}"
                if candidate not in allocated:
                    allocated.add(candidate)
                    out.append(candidate)
            return out

        existing = set(table[id_col].dropna().astype(str)) if id_col in table.columns else set()
        max_seen = 0
        for value in existing:
            if value.startswith(prefix) and value[len(prefix):].isdigit():
                max_seen = max(max_seen, int(value[len(prefix):]))
        seq = max(max_seen + 1, len(table) + 1)
        out: list[str] = []
        while len(out) < count:
            candidate = f"{prefix}{seq:012d}"
            if candidate not in existing and candidate not in out:
                out.append(candidate)
            seq += 1
        return out

    def _initialize_observation_window(
        self,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        claims = tables.get("claims", pd.DataFrame())
        if claims.empty or "claim_date" not in claims.columns:
            raise ValueError(
                "Fraud injection requires clean claims with claim_date to bind the observation window."
            )
        dates = pd.to_datetime(claims["claim_date"], errors="coerce").dt.normalize()
        if dates.isna().any():
            raise ValueError(
                "Fraud injection requires valid clean claim_date values to bind the observation window."
            )
        observed_start = pd.Timestamp(dates.min())
        observed_end = pd.Timestamp(dates.max())
        configured_start = (
            pd.Timestamp(self.config.observation_start_date)
            if self.config.observation_start_date is not None
            else observed_start
        )
        configured_end = (
            pd.Timestamp(self.config.observation_end_date)
            if self.config.observation_end_date is not None
            else observed_end
        )
        if observed_start < configured_start or observed_end > configured_end:
            raise ValueError(
                "Clean claim dates fall outside the configured fraud-injection observation window."
            )
        if (
            str(self.config.experiment_mode).lower() == "manuscript"
            and observed_end != configured_end
        ):
            raise ValueError(
                "Manuscript fraud injection requires clean claim support on the "
                "configured observation end date."
            )
        self._configured_observation_start = configured_start
        self._configured_observation_end = configured_end
        self._clean_observed_start = observed_start
        self._clean_observed_end = observed_end
        self._observation_start = configured_start
        self._observation_end = configured_end

    def _date_within_observation_window(self, value: object) -> bool:
        start = getattr(self, "_observation_start", None)
        end = getattr(self, "_observation_end", None)
        if start is None or end is None:
            return True
        date = pd.to_datetime(value, errors="coerce")
        return bool(pd.notna(date) and pd.Timestamp(start) <= date <= pd.Timestamp(end))

    @staticmethod
    def _observation_date_specs() -> tuple[tuple[str, str, bool], ...]:
        return (
            ("claims", "claim_date", True),
            ("episodes", "episode_start_date", True),
            ("episodes", "episode_end_date", True),
            ("episodes", "start_date", True),
            ("episodes", "end_date", True),
            ("claim_diagnoses", "onset_date", False),
            ("claim_procedures", "service_date", True),
            ("claim_drugs", "prescription_date", True),
            ("claim_dpc", "admission_date", True),
            ("claim_dpc", "discharge_date", True),
        )

    def _observation_window_counts(
        self,
        tables: dict[str, pd.DataFrame],
    ) -> dict[str, int]:
        start = pd.Timestamp(self._observation_start)
        end = pd.Timestamp(self._observation_end)
        counts: dict[str, int] = {}
        for table_name, column, enforce_lower in self._observation_date_specs():
            table = tables.get(table_name, pd.DataFrame())
            if column not in table.columns:
                continue
            dates = pd.to_datetime(table[column], errors="coerce")
            outside = dates.isna() | dates.gt(end)
            if enforce_lower:
                outside |= dates.lt(start)
            counts[f"{table_name}.{column}"] = int(outside.sum())
        return counts

    def _validate_observation_window(
        self,
        tables: dict[str, pd.DataFrame],
        *,
        scope: str,
    ) -> None:
        counts = self._observation_window_counts(tables)
        failures = {key: value for key, value in counts.items() if value > 0}
        if failures:
            details = "; ".join(
                f"{key}={value}" for key, value in sorted(failures.items())
            )
            raise ValueError(
                f"{scope} data contain dates outside the clean observation window "
                f"{pd.Timestamp(self._observation_start).date()} through "
                f"{pd.Timestamp(self._observation_end).date()}: {details}"
            )

    @staticmethod
    def _validate_episode_date_consistency(
        tables: dict[str, pd.DataFrame],
        *,
        scope: str,
    ) -> None:
        episodes = tables.get("episodes", pd.DataFrame())
        required = {"episode_start_date", "episode_end_date"}
        if episodes.empty or not required.issubset(episodes.columns):
            raise ValueError(
                f"{scope} data require episode_start_date and episode_end_date."
            )
        starts = pd.to_datetime(episodes["episode_start_date"], errors="coerce").dt.normalize()
        ends = pd.to_datetime(episodes["episode_end_date"], errors="coerce").dt.normalize()
        invalid = starts.isna() | ends.isna() | ends.lt(starts)
        if invalid.any():
            raise ValueError(
                f"{scope} data contain invalid or reversed episode date boundaries."
            )
        for alias, canonical in (
            ("start_date", starts),
            ("end_date", ends),
        ):
            if alias not in episodes.columns:
                continue
            alias_dates = pd.to_datetime(episodes[alias], errors="coerce").dt.normalize()
            if alias_dates.isna().any() or not alias_dates.eq(canonical).all():
                raise ValueError(
                    f"{scope} data contain an episode date alias inconsistent with "
                    f"its canonical boundary: {alias}."
                )
        if "duration_days" in episodes.columns:
            duration = pd.to_numeric(episodes["duration_days"], errors="coerce")
            expected_duration = (ends - starts).dt.days.astype(int)
            if (
                duration.isna().any()
                or (duration % 1 != 0).any()
                or not duration.astype(int).eq(expected_duration).all()
            ):
                raise ValueError(
                    f"{scope} data contain duration_days inconsistent with episode boundaries."
                )

    @staticmethod
    def _validate_procedure_service_dates_within_episode(
        tables: dict[str, pd.DataFrame],
        *,
        scope: str,
    ) -> None:
        procedures = tables.get("claim_procedures", pd.DataFrame())
        if procedures.empty or "service_date" not in procedures.columns:
            return
        claims = tables.get("claims", pd.DataFrame())
        episodes = tables.get("episodes", pd.DataFrame())
        if not {"claim_id", "episode_id", "claim_date"}.issubset(claims.columns) or not {
            "episode_id",
            "episode_start_date",
            "episode_end_date",
        }.issubset(episodes.columns):
            raise ValueError(
                f"{scope} data cannot bind procedure service dates to episode boundaries."
            )
        claim_ids = claims["claim_id"].astype(str)
        episode_ids = episodes["episode_id"].astype(str)
        if claim_ids.duplicated().any() or episode_ids.duplicated().any():
            raise ValueError(
                f"{scope} data require unique claim_id and episode_id values for "
                "procedure service-date validation."
            )
        claim_to_episode = pd.Series(
            claims["episode_id"].astype(str).to_numpy(),
            index=claim_ids,
        )
        claim_date_by_id = pd.Series(
            claims["claim_date"].to_numpy(),
            index=claim_ids,
        )
        episode_start_by_id = pd.Series(
            episodes["episode_start_date"].to_numpy(),
            index=episode_ids,
        )
        episode_end_by_id = pd.Series(
            episodes["episode_end_date"].to_numpy(),
            index=episode_ids,
        )
        procedure_episode_ids = procedures["claim_id"].astype(str).map(
            claim_to_episode
        )
        service_dates = pd.to_datetime(
            procedures["service_date"], errors="coerce"
        ).dt.normalize()
        parent_claim_dates = pd.to_datetime(
            procedures["claim_id"].astype(str).map(claim_date_by_id),
            errors="coerce",
        ).dt.normalize()
        episode_starts = pd.to_datetime(
            procedure_episode_ids.map(episode_start_by_id), errors="coerce"
        ).dt.normalize()
        episode_ends = pd.to_datetime(
            procedure_episode_ids.map(episode_end_by_id), errors="coerce"
        ).dt.normalize()
        invalid = (
            service_dates.isna()
            | episode_starts.isna()
            | episode_ends.isna()
            | service_dates.lt(episode_starts)
            | service_dates.gt(episode_ends)
        )
        if invalid.any():
            raise ValueError(
                f"{scope} data contain claim_procedures.service_date values outside "
                "their parent episode boundaries."
            )
        claim_date_mismatch = parent_claim_dates.isna() | service_dates.ne(
            parent_claim_dates
        )
        if claim_date_mismatch.any():
            raise ValueError(
                f"{scope} data contain claim_procedures.service_date values different "
                "from their parent claims.claim_date."
            )

    @staticmethod
    def _validate_drug_prescription_dates_match_claims(
        tables: dict[str, pd.DataFrame],
        *,
        scope: str,
    ) -> None:
        drugs = tables.get("claim_drugs", pd.DataFrame())
        if drugs.empty:
            return
        if not {"claim_id", "prescription_date"}.issubset(drugs.columns):
            raise ValueError(
                f"{scope} data require claim_drugs.claim_id and prescription_date."
            )
        claims = tables.get("claims", pd.DataFrame())
        if not {"claim_id", "claim_date"}.issubset(claims.columns):
            raise ValueError(
                f"{scope} data cannot bind drug prescription dates to parent claims."
            )
        claim_ids = claims["claim_id"].astype(str)
        if claim_ids.duplicated().any():
            raise ValueError(
                f"{scope} data require unique claim_id values for drug date validation."
            )
        claim_date_by_id = pd.Series(
            claims["claim_date"].to_numpy(),
            index=claim_ids,
        )
        prescription_dates = pd.to_datetime(
            drugs["prescription_date"],
            errors="coerce",
        ).dt.normalize()
        parent_claim_dates = pd.to_datetime(
            drugs["claim_id"].astype(str).map(claim_date_by_id),
            errors="coerce",
        ).dt.normalize()
        invalid = (
            prescription_dates.isna()
            | parent_claim_dates.isna()
            | prescription_dates.ne(parent_claim_dates)
        )
        if invalid.any():
            raise ValueError(
                f"{scope} data contain claim_drugs.prescription_date values different "
                "from their parent claims.claim_date."
            )

    def _validate_outputs(
        self,
        fraud_tables: dict[str, pd.DataFrame],
        labels: pd.DataFrame,
        clean_tables: dict[str, pd.DataFrame],
        *,
        counterfactual_audit: pd.DataFrame | None = None,
        mechanism_reconciliation: pd.DataFrame | None = None,
    ) -> None:
        self._validate_observation_window(fraud_tables, scope="fraud-injected")
        self._validate_episode_date_consistency(
            fraud_tables,
            scope="fraud-injected",
        )
        self._validate_procedure_service_dates_within_episode(
            fraud_tables,
            scope="fraud-injected",
        )
        self._validate_drug_prescription_dates_match_claims(
            fraud_tables,
            scope="fraud-injected",
        )
        self._validate_claim_age_consistency(fraud_tables)
        self._validate_all_diagnosis_age_compatibility(fraud_tables)
        if labels.empty:
            if self._configured_mutation_count() == 0 or sum(getattr(self, "_planned_counts", {}).values()) == 0:
                return
            raise ValueError("fraud_labels.csv must contain at least one fraud row.")
        if not labels["fraud_type"].isin(self.VALID_FRAUD_TYPES).all():
            raise ValueError("fraud_labels.csv contains invalid fraud_type values.")
        required_taxonomy = {
            "schema_version", "fraud_mechanism", "fraud_family", "fraud_subtype",
            "mutation_id", "mutation_event_id", "source_claim_id", "inserted_claim_flag",
            "affected_entity_type", "affected_entity_id", "requested_unit_definition",
        }
        missing_taxonomy = required_taxonomy - set(labels.columns)
        if missing_taxonomy:
            raise ValueError(f"fraud_labels.csv is missing V2 accounting columns: {sorted(missing_taxonomy)}")
        if not labels["fraud_type"].astype(str).equals(labels["fraud_mechanism"].astype(str)):
            raise ValueError("fraud_type legacy alias must equal fraud_mechanism.")
        expected_families = labels["fraud_mechanism"].map(self._fraud_family)
        if not labels["fraud_family"].astype(str).equals(expected_families.astype(str)):
            raise ValueError("fraud_family does not match the canonical mechanism taxonomy.")
        near = labels[labels["fraud_subtype"].astype(str).eq("near_duplicate_claim")]
        if not near.empty and not near["fraud_mechanism"].astype(str).eq("duplicate_near_claim").all():
            raise ValueError("Near-duplicate labels must use fraud_mechanism=duplicate_near_claim.")
        inserted = labels[pd.to_numeric(labels["inserted_claim_flag"], errors="coerce").fillna(0).astype(int).eq(1)]
        if not inserted.empty and inserted["source_claim_id"].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Inserted fraud claims must identify source_claim_id.")
        if not (labels["fraud_flag"] == 1).all():
            raise ValueError("fraud_flag must be 1 for injected fraud labels.")
        claim_ids = set(fraud_tables["claims"]["claim_id"].astype(str))
        if not set(labels["claim_id"].astype(str)).issubset(claim_ids):
            raise ValueError("fraud_labels.csv references missing claims.")
        if (labels["fraud_amount_points"] <= 0).any():
            raise ValueError("Every fraud label must have positive fraud_amount_points.")
        if counterfactual_audit is not None and not counterfactual_audit.empty:
            if counterfactual_audit["mutation_id"].duplicated().any():
                raise ValueError("fraud_counterfactual_delta_audit.csv must contain one row per mutation_id.")
            missing_counterfactual = set(labels["mutation_id"].astype(str)) - set(counterfactual_audit["mutation_id"].astype(str))
            if missing_counterfactual:
                raise ValueError("Every fraud label must have independently recomputed counterfactual evidence.")
            failed = counterfactual_audit["reconciliation_status"].astype(str).str.startswith("FAIL")
            if failed.any():
                raise ValueError("Independent counterfactual delta reconciliation failed.")
            if "difficulty_bound_status" in counterfactual_audit.columns:
                difficulty_failed = counterfactual_audit["difficulty_bound_status"].astype(str).str.startswith("FAIL")
                if difficulty_failed.any():
                    raise ValueError("Fraud difficulty amount-multiplier reconciliation failed.")
            independent = pd.to_numeric(counterfactual_audit["independently_recomputed_delta_points"], errors="coerce")
            if independent.isna().any() or (independent <= 0).any():
                raise ValueError("Independent counterfactual deltas must be positive and numeric.")
        if mechanism_reconciliation is not None and not mechanism_reconciliation.empty:
            if mechanism_reconciliation["fraud_mechanism"].duplicated().any():
                raise ValueError("fraud_mechanism_reconciliation.csv must contain one row per mechanism.")
            required_composition = {
                "composition_allocation_basis",
                "fraud_type_weight",
                "fraud_type_weight_share",
            }
            missing_composition = required_composition - set(mechanism_reconciliation.columns)
            if missing_composition:
                raise ValueError(
                    "fraud mechanism reconciliation is missing composition fields: "
                    f"{sorted(missing_composition)}"
                )
            weights = pd.to_numeric(
                mechanism_reconciliation["fraud_type_weight"], errors="coerce"
            )
            shares = pd.to_numeric(
                mechanism_reconciliation["fraud_type_weight_share"], errors="coerce"
            )
            if weights.isna().any() or shares.isna().any() or (weights < 0).any() or (shares < 0).any():
                raise ValueError("Fraud composition weights and shares must be non-negative numeric values.")
            if float(weights.sum()) > 0 and abs(float(shares.sum()) - 1.0) > 1e-8:
                raise ValueError("Fraud composition weight shares must sum to one.")
            if mechanism_reconciliation["reconciliation_status"].astype(str).eq("FAIL").any():
                raise ValueError("Fraud mechanism accounting failed reconciliation.")
        if fraud_tables["claims"]["total_points"].sum() <= clean_tables["claims"]["total_points"].sum():
            raise ValueError("Fraud-injected claims should have higher total points than clean claims.")
        self._validate_no_orphan_child_rows(fraud_tables)
        self._validate_label_evidence(fraud_tables, labels)
        self._validate_inserted_claim_auditability(fraud_tables, labels, clean_tables)
        if str(self.config.experiment_mode).lower() == "manuscript":
            total_labels = len(labels)
            if total_labels < int(self.config.minimum_fraud_labels):
                raise ValueError("Manuscript mode requires minimum_fraud_labels to be met.")
            for fraud_type, planned in getattr(self, "_planned_counts", {}).items():
                if int(planned) <= 0:
                    continue
                actual = int(len(self._labels_for_plan_type(labels, fraud_type)))
                if actual < int(self.config.minimum_fraud_labels_per_type):
                    raise ValueError(f"Manuscript mode fraud type below minimum count: {fraud_type}")
        diagnoses = fraud_tables.get("claim_diagnoses", pd.DataFrame())
        if not diagnoses.empty:
            if diagnoses["claim_diagnosis_id"].duplicated().any():
                raise ValueError("Fraud-injected claim_diagnosis_id values must be unique.")
            primary = diagnoses[diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"]
            counts = primary.groupby(primary["claim_id"].astype(str)).size()
            claim_ids = fraud_tables["claims"]["claim_id"].astype(str)
            missing_or_bad = int((~claim_ids.isin(counts.index)).sum() + (counts != 1).sum())
            if missing_or_bad:
                raise ValueError("Fraud-injected claims must have exactly one PRIMARY diagnosis.")

    @staticmethod
    def _validate_claim_age_consistency(tables: dict[str, pd.DataFrame]) -> None:
        claims = tables.get("claims", pd.DataFrame())
        if claims.empty:
            raise ValueError("Claims are required for age-consistency validation.")
        if "patient_age_at_claim" not in claims.columns:
            raise ValueError("claims.patient_age_at_claim is required.")
        patients = tables.get("patients", pd.DataFrame())
        if not {"patient_id", "birth_year"}.issubset(patients.columns):
            raise ValueError(
                "Claims with patient_age_at_claim require patient birth_year for validation."
            )
        context = claims[["claim_id", "patient_id", "claim_date", "patient_age_at_claim"]].merge(
            patients[["patient_id", "birth_year"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        expected_age = ClaimGenerator._calendar_year_age_at_claim(
            context["claim_date"],
            context["birth_year"],
        )
        observed_age = pd.to_numeric(context["patient_age_at_claim"], errors="coerce")
        if observed_age.isna().any() or not observed_age.eq(expected_age).all():
            raise ValueError(
                "Fraud-injected patient_age_at_claim must equal claim year minus birth year."
            )
        episodes = tables.get("episodes", pd.DataFrame())
        required_episode_columns = {
            "episode_id",
            "patient_id",
            "episode_start_date",
            "patient_age_at_episode",
        }
        if episodes.empty or not required_episode_columns.issubset(episodes.columns):
            raise ValueError(
                "Episode age-consistency validation requires episode start and patient age."
            )
        episode_context = episodes[
            ["episode_id", "patient_id", "episode_start_date", "patient_age_at_episode"]
        ].merge(
            patients[["patient_id", "birth_year"]],
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        expected_episode_age = ClaimGenerator._calendar_year_age_at_claim(
            episode_context["episode_start_date"],
            episode_context["birth_year"],
        )
        observed_episode_age = pd.to_numeric(
            episode_context["patient_age_at_episode"],
            errors="coerce",
        )
        if (
            observed_episode_age.isna().any()
            or not observed_episode_age.eq(expected_episode_age).all()
        ):
            raise ValueError(
                "patient_age_at_episode must equal episode start year minus birth year."
            )

    def _validate_all_diagnosis_age_compatibility(
        self,
        tables: dict[str, pd.DataFrame],
    ) -> None:
        claims = tables.get("claims", pd.DataFrame())
        diagnoses = tables.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty or not {"claim_id", "icd10_code"}.issubset(diagnoses.columns):
            raise ValueError("Diagnosis age validation requires claim_id and icd10_code.")
        context = diagnoses[["claim_id", "icd10_code"]].merge(
            claims[["claim_id", "patient_age_at_claim"]],
            on="claim_id",
            how="left",
            validate="many_to_one",
        )
        age = pd.to_numeric(context["patient_age_at_claim"], errors="coerce")
        if age.isna().any() or (age < 0).any():
            raise ValueError("Every diagnosis requires a valid non-negative claim age.")
        codes = context["icd10_code"].astype(str).map(
            lambda value: str(value).strip().upper().replace(".", "")
        )
        rules = getattr(self, "_icd_age_constraint_rules", None)
        if rules is None:
            rules = load_clinical_rule_files().get("icd_age_sex_constraints", [])
            self._icd_age_constraint_rules = rules
        incompatible = np.zeros(len(context), dtype=bool)
        for rule in rules:
            if "max_age_years" not in rule and "min_age_years" not in rule:
                continue
            prefixes = tuple(
                str(prefix).strip().upper().replace(".", "")
                for prefix in rule.get("icd10_prefixes", []) or []
            )
            if not prefixes:
                continue
            applies = codes.str.startswith(prefixes)
            if "max_age_years" in rule:
                incompatible |= applies & (age > float(rule["max_age_years"]))
            if "min_age_years" in rule:
                incompatible |= applies & (age < float(rule["min_age_years"]))
        if incompatible.any():
            raise ValueError(
                "Fraud-injected diagnoses violate canonical ICD age constraints."
            )

    def _validate_no_orphan_child_rows(self, fraud_tables: dict[str, pd.DataFrame]) -> None:
        claim_ids = set(fraud_tables["claims"]["claim_id"].astype(str))
        orphan_messages = []
        for table_name in ["claim_diagnoses", "claim_procedures", "claim_drugs", "claim_dpc"]:
            table = fraud_tables.get(table_name, pd.DataFrame())
            if table.empty or "claim_id" not in table.columns:
                continue
            orphan_count = int((~table["claim_id"].astype(str).isin(claim_ids)).sum())
            if orphan_count:
                orphan_messages.append(f"{table_name}:{orphan_count}")
        if orphan_messages:
            raise ValueError(f"Fraud mutation left orphan child rows: {';'.join(orphan_messages)}")

    def _validate_inserted_claim_auditability(
        self,
        fraud_tables: dict[str, pd.DataFrame],
        labels: pd.DataFrame,
        clean_tables: dict[str, pd.DataFrame],
    ) -> None:
        clean_claim_ids = set(clean_tables["claims"]["claim_id"].astype(str))
        fraud_claim_ids = set(fraud_tables["claims"]["claim_id"].astype(str))
        inserted = fraud_claim_ids - clean_claim_ids
        if not inserted:
            return
        label_claim_ids = set(labels["claim_id"].astype(str)) if not labels.empty and "claim_id" in labels.columns else set()
        unlabeled = sorted(inserted - label_claim_ids)
        if unlabeled:
            raise ValueError(f"Inserted claims must be fraud-labeled or explicitly audited as non-fraud: {unlabeled[:10]}")
        claims = fraud_tables["claims"].copy()
        new_claims = claims[claims["claim_id"].astype(str).isin(inserted)].copy()
        diagnoses = fraud_tables.get("claim_diagnoses", pd.DataFrame())
        if diagnoses.empty or "diagnosis_role" not in diagnoses.columns:
            raise ValueError("Inserted claims must have diagnosis rows.")
        primary = diagnoses[diagnoses["diagnosis_role"].astype(str).str.upper() == "PRIMARY"]
        primary_counts = primary.groupby(primary["claim_id"].astype(str)).size()
        bad_primary = sorted(cid for cid in inserted if int(primary_counts.get(cid, 0)) != 1)
        if bad_primary:
            raise ValueError(f"Inserted claims must have exactly one PRIMARY diagnosis: {bad_primary[:10]}")
        procs = fraud_tables.get("claim_procedures", pd.DataFrame())
        drugs = fraud_tables.get("claim_drugs", pd.DataFrame())
        dpc = fraud_tables.get("claim_dpc", pd.DataFrame())
        proc_points = self._points_by_claim(procs, "total_points")
        drug_points = self._points_by_claim(drugs, "total_points")
        dpc_points = self._points_by_claim(dpc, "total_dpc_points")
        bad_children: list[str] = []
        bad_totals: list[str] = []
        for row in new_claims.itertuples(index=False):
            claim_id = str(row.claim_id)
            claim_type = str(getattr(row, "claim_type", ""))
            procedure_total = float(proc_points.get(claim_id, 0.0))
            drug_total = float(drug_points.get(claim_id, 0.0))
            dpc_total = float(dpc_points.get(claim_id, 0.0))
            if claim_type == "dpc":
                if dpc_total <= 0:
                    bad_children.append(claim_id)
            elif procedure_total + drug_total <= 0:
                bad_children.append(claim_id)
            if float(getattr(row, "total_points", 0.0) or 0.0) <= 0 or procedure_total + drug_total + dpc_total <= 0:
                bad_totals.append(claim_id)
        if bad_children:
            raise ValueError(f"Inserted claims must have valid billable child rows: {bad_children[:10]}")
        if bad_totals:
            raise ValueError(f"Inserted claims must have positive recomputed totals: {bad_totals[:10]}")

    @staticmethod
    def _points_by_claim(table: pd.DataFrame, column: str) -> pd.Series:
        if table is None or table.empty or "claim_id" not in table.columns or column not in table.columns:
            return pd.Series(dtype=float)
        work = table[["claim_id", column]].copy()
        work[column] = pd.to_numeric(work[column], errors="coerce").fillna(0.0)
        return work.groupby(work["claim_id"].astype(str))[column].sum()

    def _billable_claim_ids(self, tables: dict[str, pd.DataFrame]) -> set[str]:
        billable: set[str] = set()
        for table_name, points_col in [
            ("claim_procedures", "total_points"),
            ("claim_drugs", "total_points"),
            ("claim_dpc", "total_dpc_points"),
        ]:
            points = self._points_by_claim(tables.get(table_name, pd.DataFrame()), points_col)
            if not points.empty:
                billable.update(points[points > 0].index.astype(str))
        return billable

    def _validate_label_evidence(self, fraud_tables: dict[str, pd.DataFrame], labels: pd.DataFrame) -> None:
        if labels.empty:
            return
        for row in labels.itertuples(index=False):
            evidence_table = str(row.evidence_table)
            evidence_key = str(row.evidence_key)
            table = fraud_tables.get(evidence_table)
            if table is None or table.empty:
                raise ValueError(f"Fraud label evidence table is missing: {evidence_table}")
            key_col = self._primary_key_for_table(evidence_table)
            if key_col and key_col in table.columns:
                exists = table[key_col].astype(str).eq(evidence_key).any()
                if not exists and "claim_id" in table.columns:
                    exists = table["claim_id"].astype(str).eq(evidence_key).any()
            else:
                exists = table["claim_id"].astype(str).eq(str(row.claim_id)).any() if "claim_id" in table.columns else False
            if not exists:
                raise ValueError(f"Fraud label evidence row is missing: {evidence_table}:{evidence_key}")

    @staticmethod
    def _primary_key_for_table(table_name: str) -> str:
        return {
            "claims": "claim_id",
            "claim_diagnoses": "claim_diagnosis_id",
            "claim_procedures": "claim_procedure_id",
            "claim_drugs": "claim_drug_id",
            "claim_dpc": "claim_dpc_id",
            "episodes": "episode_id",
        }.get(table_name, "")

    def _configured_mutation_count(self) -> int:
        return int(
            self.config.duplicate_billing_count
            + self.config.duplicate_near_claim_count
            + self.config.upcoding_count
            + self.config.excessive_testing_count
            + self.config.drug_overprescribing_count
            + self.config.dpc_severity_upcoding_count
            + self.config.phantom_billing_count
            + self.config.unbundling_count
            + self.config.provider_collusion_count
        )

    @staticmethod
    def _stable_hash(value: object) -> str:
        import hashlib
        import json

        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @staticmethod
    def _assert_files_exist(paths: Iterable[Path]) -> None:
        missing = [str(p) for p in paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Missing required input file(s): {missing}")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
    engine = FraudInjectionEngine(SYNTHETIC_DIR)
    labels = engine.generate()
    print(labels.head())
    print(f"Generated fraud labels: {len(labels):,}")
