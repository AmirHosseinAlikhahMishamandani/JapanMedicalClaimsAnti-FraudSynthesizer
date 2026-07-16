"""Marginal baseline that weakens patient-provider relational structure.

The baseline starts from a valid clean synthetic run and permutes provider
assignments among episodes within exact episode-type, care-setting, and
specialty strata.  It preserves provider-volume marginals inside every stratum
and all clinical child rows, while weakening longitudinal patient-provider and
projected graph dependencies.  It is therefore a controlled comparator rather
than an intentionally invalid or low-quality generator.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

from japan_claims_anti_fraud.generators.provider_patient_graph_generator import (
    ProviderPatientGraphConfig,
    ProviderPatientGraphGenerator,
)


STRATUM_COLUMNS = ["episode_type", "care_setting", "selected_specialty"]
CLEAN_TABLE_FILES = {
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
}
OPTIONAL_AUDIT_FILES = {
    "provider_linkage_diagnostics.csv",
    "provider_linkage_manifest.json",
    "procedure_simulation_assumptions.json",
    "drug_simulation_assumptions.json",
    "simulation_assumptions.json",
}


def build_marginal_generator_baseline(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    created_at: str = "1980-01-01T00:00:00+00:00",
) -> dict[str, object]:
    """Build an atomically published marginal-generator comparison run."""

    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    required = CLEAN_TABLE_FILES
    missing = sorted(name for name in required if not (source_dir / name).is_file())
    if missing:
        raise FileNotFoundError(f"Marginal baseline source is missing: {missing}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite comparator output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.inprogress-{uuid4().hex[:8]}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        allowed_files = CLEAN_TABLE_FILES | OPTIONAL_AUDIT_FILES
        for path in sorted(source_dir.iterdir()):
            if path.is_file() and path.name in allowed_files:
                shutil.copy2(path, staging / path.name)
        manifest = _rewrite_relations(staging, seed=seed)
        manifest["created_at"] = str(created_at)
        manifest["created_at_semantics"] = (
            "caller-controlled reproducibility field; not independently measured wall-clock time"
        )
        (staging / "marginal_generator_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _rewrite_relations(directory: Path, *, seed: int) -> dict[str, object]:
    episodes = pd.read_csv(directory / "episodes.csv", dtype={"episode_id": "string", "provider_id": "string", "patient_id": "string"})
    claims = pd.read_csv(directory / "claims.csv", dtype={"claim_id": "string", "episode_id": "string", "provider_id": "string", "patient_id": "string"})
    providers = pd.read_csv(directory / "providers.csv", dtype={"provider_id": "string"})
    specialties = pd.read_csv(directory / "provider_specialties.csv", dtype={"provider_id": "string"})
    missing_episode = sorted(set(STRATUM_COLUMNS + ["episode_id", "provider_id", "patient_id"]) - set(episodes.columns))
    if missing_episode:
        raise ValueError(f"episodes.csv lacks comparator columns: {missing_episode}")
    before = episodes.groupby(STRATUM_COLUMNS + ["provider_id"], dropna=False).size().rename("episode_count").reset_index()
    original_provider = episodes.set_index("episode_id")["provider_id"].astype(str)
    rng = np.random.default_rng(seed)
    shuffled = episodes.copy()
    for _, group in episodes.groupby(STRATUM_COLUMNS, dropna=False, sort=True):
        positions = group.index.to_numpy(dtype=int)
        values = group["provider_id"].astype(str).to_numpy()
        if len(values) <= 1 or len(set(values)) <= 1:
            continue
        permutation = rng.permutation(len(values))
        if np.array_equal(permutation, np.arange(len(values))):
            permutation = np.roll(permutation, 1)
        reassigned = values[permutation]
        shuffled.loc[positions, "provider_id"] = reassigned

    provider_columns = [column for column in ["provider_id", "prefecture", "city"] if column in providers.columns]
    provider_geo = providers[provider_columns].drop_duplicates("provider_id").set_index("provider_id")
    for column in ["prefecture", "city"]:
        if column in shuffled.columns and column in provider_geo.columns:
            shuffled[column] = shuffled["provider_id"].astype(str).map(provider_geo[column])
    after = shuffled.groupby(STRATUM_COLUMNS + ["provider_id"], dropna=False).size().rename("episode_count").reset_index()
    marginal_equal = before.sort_values(list(before.columns)).reset_index(drop=True).equals(
        after.sort_values(list(after.columns)).reset_index(drop=True)
    )
    if not marginal_equal:
        raise AssertionError("Within-stratum provider episode marginals changed during permutation.")

    episode_provider = shuffled.set_index("episode_id")["provider_id"].astype(str)
    claims["provider_id"] = claims["episode_id"].astype(str).map(episode_provider)
    if claims["provider_id"].isna().any():
        raise AssertionError("Claims contain episode IDs absent from episodes.csv.")
    for column in ["prefecture", "city"]:
        if column in claims.columns and column in provider_geo.columns:
            claims[column] = claims["provider_id"].astype(str).map(provider_geo[column])
    if "primary_provider_id" in shuffled.columns:
        shuffled["primary_provider_id"] = shuffled["provider_id"]
    if "service_provider_id" in claims.columns:
        claims["service_provider_id"] = claims["provider_id"]

    allowed_specialties = set(
        zip(specialties["provider_id"].astype(str), specialties["specialty"].astype(str))
    ) if {"provider_id", "specialty"}.issubset(specialties.columns) else set()
    invalid_specialties = 0
    if allowed_specialties:
        invalid_specialties = sum(
            (str(provider), str(specialty)) not in allowed_specialties
            for provider, specialty in zip(shuffled["provider_id"], shuffled["selected_specialty"])
        )
    if invalid_specialties:
        raise AssertionError(f"Comparator produced {invalid_specialties} provider-specialty mismatches.")

    shuffled.to_csv(directory / "episodes.csv", index=False, encoding="utf-8-sig")
    claims.to_csv(directory / "claims.csv", index=False, encoding="utf-8-sig")
    child_provider_updates = _rewrite_claim_child_providers(directory, claims)
    ProviderPatientGraphGenerator(
        patients_csv=directory / "patients.csv",
        providers_csv=directory / "providers.csv",
        claims_csv=directory / "claims.csv",
        config=ProviderPatientGraphConfig(random_seed=seed),
    ).generate_to_csv(directory / "provider_patient_edges.csv")
    _write_candidate_edges(directory, shuffled, providers)

    post_provider = shuffled.set_index("episode_id")["provider_id"].astype(str)
    changed_episode_ids = int((original_provider.sort_index() != post_provider.sort_index()).sum())
    return {
        "comparator_name": "clinically_stratified_provider_permutation",
        "schema_version": "marginal-generator-v1",
        "seed": int(seed),
        "source_semantics": "valid clean synthetic run",
        "permutation_strata": STRATUM_COLUMNS,
        "preserved_exactly": [
            "all table schemas except rebuilt graph-edge values",
            "episode and claim row counts",
            "clinical child row identities and clinical values (provider foreign keys follow claims)",
            "provider episode-count marginals within permutation strata",
            "provider-specialty compatibility",
        ],
        "weakened_dependencies": [
            "longitudinal patient-provider continuity",
            "patient-provider bipartite structure",
            "provider projection and graph features",
        ],
        "fraud_injected_during_comparator_build": False,
        "requires_same_downstream_fraud_and_ml_protocol": True,
        "episode_rows": int(len(shuffled)),
        "claim_rows": int(len(claims)),
        "changed_episode_provider_assignments": changed_episode_ids,
        "changed_assignment_fraction": float(changed_episode_ids / max(len(shuffled), 1)),
        "within_stratum_provider_marginals_equal": marginal_equal,
        "provider_specialty_mismatches": int(invalid_specialties),
        "claim_child_provider_rows_updated": child_provider_updates,
        "episodes_sha256": _sha256(directory / "episodes.csv"),
        "claims_sha256": _sha256(directory / "claims.csv"),
        "provider_patient_edges_sha256": _sha256(directory / "provider_patient_edges.csv"),
    }


def _rewrite_claim_child_providers(directory: Path, claims: pd.DataFrame) -> dict[str, int]:
    provider_by_claim = claims.set_index("claim_id")["provider_id"].astype(str)
    updated: dict[str, int] = {}
    for name in ["claim_diagnoses.csv", "claim_procedures.csv", "claim_drugs.csv", "claim_dpc.csv"]:
        path = directory / name
        child = pd.read_csv(path, dtype={"claim_id": "string", "provider_id": "string"})
        if "provider_id" not in child.columns:
            updated[name] = 0
            continue
        mapped = child["claim_id"].astype(str).map(provider_by_claim)
        if mapped.isna().any():
            raise AssertionError(f"{name} contains claim IDs absent from claims.csv")
        changed = int((child["provider_id"].astype(str) != mapped.astype(str)).sum())
        child["provider_id"] = mapped.astype(str)
        child.to_csv(path, index=False, encoding="utf-8-sig")
        updated[name] = changed
    return updated


def _write_candidate_edges(directory: Path, episodes: pd.DataFrame, providers: pd.DataFrame) -> None:
    patient_counts = episodes.groupby("patient_id")["episode_id"].size()
    edges = (
        episodes.groupby(["patient_id", "provider_id"], as_index=False)
        .agg(
            edge_weight=("episode_id", "size"),
            preferred_specialty=("selected_specialty", lambda values: str(pd.Series(values).mode().iloc[0])),
        )
    )
    edges["continuity_score"] = edges["edge_weight"] / edges["patient_id"].map(patient_counts).clip(lower=1)
    edges["relationship_type"] = "marginal_baseline"
    edges["distance_proxy"] = 1.0
    edges["graph_anomaly_type"] = ""
    for column in [
        "cross_prefecture_anomaly_edge",
        "shared_patient_provider_cluster",
        "collusive_provider_edge",
        "provider_shopping_pattern",
    ]:
        edges[column] = 0
    columns = [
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
    edges[columns].to_csv(directory / "candidate_provider_patient_edges.csv", index=False, encoding="utf-8-sig")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
