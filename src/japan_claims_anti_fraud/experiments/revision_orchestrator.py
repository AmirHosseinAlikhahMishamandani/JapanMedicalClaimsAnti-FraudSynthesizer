"""Atomic, resumable, disk-guarded experiment orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
from typing import Callable
from uuid import uuid4


class ResourceGuardError(RuntimeError):
    """Raised before a stage when available disk is below its declared floor."""


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    seed: int
    n_patients: int
    n_episodes: int
    requested_mutation_event_rate: float
    composition_id: str = "equal_allocation"
    generator_mode: str = "corrected_primary"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenario_id or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for character in self.scenario_id
        ):
            raise ValueError(
                "scenario_id may contain only letters, numbers, hyphen, and underscore"
            )
        if self.n_patients <= 0 or self.n_episodes <= 0:
            raise ValueError("Scenario patient and episode counts must be positive")
        if not 0 <= float(self.requested_mutation_event_rate) <= 1:
            raise ValueError("requested_mutation_event_rate must be in [0, 1]")


@dataclass(frozen=True)
class StageContext:
    scenario: ScenarioSpec
    scenario_dir: Path
    stage_name: str
    staging_dir: Path
    completed_stage_dirs: dict[str, Path]


StageRunner = Callable[[StageContext], dict[str, object] | None]


@dataclass(frozen=True)
class StageSpec:
    name: str
    runner: StageRunner
    minimum_free_gb: float = 0.25
    command_description: str = "programmatic stage runner"
    input_fingerprint: str = ""
    seed_offsets: dict[str, int] = field(default_factory=dict)
    external_artifact_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for character in self.name
        ):
            raise ValueError(
                "stage name may contain only letters, numbers, hyphen, and underscore"
            )
        if self.minimum_free_gb < 0:
            raise ValueError("minimum_free_gb must be non-negative")
        if self.input_fingerprint and any(
            character.isspace() for character in self.input_fingerprint
        ):
            raise ValueError("input_fingerprint must not contain whitespace")
        object.__setattr__(
            self,
            "seed_offsets",
            {str(key): int(value) for key, value in self.seed_offsets.items()},
        )
        if any(not key for key in self.seed_offsets):
            raise ValueError("seed_offsets role names must not be empty")
        normalized_external_paths = tuple(
            str(path) for path in self.external_artifact_paths
        )
        for path in normalized_external_paths:
            relative = Path(path)
            if not path or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    "external_artifact_paths must be safe scenario-relative paths"
                )
        object.__setattr__(self, "external_artifact_paths", normalized_external_paths)


class ResumableScenarioOrchestrator:
    """Run sequential deterministic stages without overwriting prior results."""

    def __init__(self, root_dir: str | Path, *, resume: bool = True) -> None:
        self.root_dir = Path(root_dir)
        self.resume = bool(resume)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def run_scenario(
        self, scenario: ScenarioSpec, stages: list[StageSpec]
    ) -> dict[str, object]:
        scenario_dir = self.root_dir / scenario.scenario_id
        checkpoints = scenario_dir / "checkpoints"
        failures = scenario_dir / "failures"
        checkpoints.mkdir(parents=True, exist_ok=True)
        failures.mkdir(parents=True, exist_ok=True)
        self._write_or_verify_scenario_manifest(scenario_dir, scenario, stages)
        completed: dict[str, Path] = {}
        stage_records: list[dict[str, object]] = []
        all_stages_resumed = True
        for stage in stages:
            stage_dir = scenario_dir / stage.name
            checkpoint_path = checkpoints / f"{stage.name}.json"
            prerequisite_bindings = _prerequisite_bindings(scenario_dir, completed)
            if self.resume and self._checkpoint_is_valid(
                checkpoint_path,
                stage_dir,
                expected_input_fingerprint=stage.input_fingerprint,
                expected_prerequisite_bindings=prerequisite_bindings,
                expected_external_artifact_paths=stage.external_artifact_paths,
            ):
                completed[stage.name] = stage_dir
                stage_records.append(
                    json.loads(checkpoint_path.read_text(encoding="utf-8"))
                )
                continue
            all_stages_resumed = False
            if stage_dir.exists():
                raise FileExistsError(
                    f"Stage output exists without a valid checkpoint; refusing overwrite: {stage_dir}"
                )
            try:
                self._guard_disk(stage.minimum_free_gb, scenario_dir)
            except ResourceGuardError as exc:
                _write_json_atomic(
                    checkpoints / f"{stage.name}.failed.json",
                    {
                        "scenario_id": scenario.scenario_id,
                        "stage": stage.name,
                        "status": "FAILED_RESOURCE_GUARD",
                        "failed_at": datetime.now(timezone.utc).isoformat(),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "minimum_free_gb": stage.minimum_free_gb,
                        "completed_stages": list(completed),
                        "failed_artifacts_dir": "",
                    },
                )
                raise
            staging = scenario_dir / f".{stage.name}.inprogress-{uuid4().hex[:8]}"
            staging.mkdir(parents=False, exist_ok=False)
            started = datetime.now(timezone.utc)
            running_record = {
                "scenario_id": scenario.scenario_id,
                "stage": stage.name,
                "status": "RUNNING",
                "started_at": started.isoformat(),
                "command_description": stage.command_description,
                "input_fingerprint": stage.input_fingerprint,
                "deterministic_seeds": _resolved_stage_seeds(scenario.seed, stage),
                "minimum_free_gb": stage.minimum_free_gb,
                "staging_dir": str(staging),
                "completed_prerequisite_stages": list(completed),
                "prerequisite_bindings": prerequisite_bindings,
            }
            _write_json_atomic(
                checkpoints / f"{stage.name}.running.json", running_record
            )
            context = StageContext(
                scenario, scenario_dir, stage.name, staging, dict(completed)
            )
            try:
                result = stage.runner(context) or {}
                if not any(staging.iterdir()):
                    raise RuntimeError(f"Stage {stage.name} produced no artifacts")
                os.replace(staging, stage_dir)
                output_hashes = _tree_hashes(stage_dir)
                if not output_hashes:
                    raise RuntimeError(f"Stage {stage.name} published no files")
                external_artifact_hashes = _external_artifact_hashes(
                    scenario_dir, stage.external_artifact_paths
                )
                finished = datetime.now(timezone.utc)
                record = {
                    **running_record,
                    "status": "COMPLETE",
                    "finished_at": finished.isoformat(),
                    "runtime_seconds": (finished - started).total_seconds(),
                    "output_dir": str(stage_dir),
                    "output_hashes": output_hashes,
                    "external_artifact_hashes": external_artifact_hashes,
                    "process_lifetime_peak_memory_mb_at_stage_end": _process_peak_memory_mb(),
                    "peak_memory_measurement_scope": (
                        "process-lifetime high-water mark sampled after this stage; scenario-specific "
                        "only when the scenario is executed in a fresh process"
                    ),
                    "result": result,
                }
                _write_json_atomic(checkpoint_path, record)
                (checkpoints / f"{stage.name}.running.json").unlink(missing_ok=True)
                completed[stage.name] = stage_dir
                stage_records.append(record)
            except Exception as exc:
                failed_dir = (
                    failures
                    / f"{stage.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:6]}"
                )
                if staging.exists():
                    os.replace(staging, failed_dir)
                failed_record = {
                    **running_record,
                    "status": "FAILED",
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "completed_stages": list(completed),
                    "failed_artifacts_dir": str(failed_dir)
                    if failed_dir.exists()
                    else "",
                }
                _write_json_atomic(
                    checkpoints / f"{stage.name}.failed.json", failed_record
                )
                (checkpoints / f"{stage.name}.running.json").unlink(missing_ok=True)
                raise
        checkpoint_hashes = {
            stage.name: _sha256(checkpoints / f"{stage.name}.json") for stage in stages
        }
        stage_peak_values = [
            float(
                record.get("process_lifetime_peak_memory_mb_at_stage_end", 0.0) or 0.0
            )
            for record in stage_records
        ]
        summary = {
            "scenario_id": scenario.scenario_id,
            "status": "COMPLETE",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "stage_count": len(stages),
            "stages": [record["stage"] for record in stage_records],
            "stage_checkpoint_sha256": checkpoint_hashes,
            "process_lifetime_peak_memory_mb": max(stage_peak_values, default=0.0),
            "peak_memory_measurement_scope": (
                "maximum process-lifetime high-water mark sampled after every stage; scenario-specific "
                "only when the scenario is executed in a fresh process"
            ),
        }
        completion_path = scenario_dir / "scenario_completion.json"
        if all_stages_resumed and completion_path.is_file():
            existing = json.loads(completion_path.read_text(encoding="utf-8"))
            if not _completion_matches(existing, summary):
                raise ValueError(
                    "Existing scenario_completion.json is inconsistent with validated stage checkpoints; "
                    "refusing to rewrite provenance during a pure resume."
                )
            return existing
        _write_json_atomic(completion_path, summary)
        return summary

    def _write_or_verify_scenario_manifest(
        self,
        scenario_dir: Path,
        scenario: ScenarioSpec,
        stages: list[StageSpec],
    ) -> None:
        path = scenario_dir / "scenario_manifest.json"
        payload = {
            "schema_version": "revision-orchestration-v2",
            "scenario": asdict(scenario),
            "stage_order": [stage.name for stage in stages],
            "stage_input_fingerprints": {
                stage.name: stage.input_fingerprint for stage in stages
            },
            "stage_external_artifact_paths": {
                stage.name: list(stage.external_artifact_paths)
                for stage in stages
                if stage.external_artifact_paths
            },
            "deterministic_stage_seeds": {
                stage.name: _resolved_stage_seeds(scenario.seed, stage)
                for stage in stages
                if stage.seed_offsets
            },
            "stages_without_random_sampling": [
                stage.name for stage in stages if not stage.seed_offsets
            ],
            "seed_provenance": {
                "scenario_seed": int(scenario.seed),
                "policy": (
                    "Each named role is the scenario seed plus its declared offset and matches the runner's "
                    "actual configuration; stages without random sampling are listed separately."
                ),
            },
            "scenario_isolation_dir": str(scenario_dir),
        }
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != payload:
                raise ValueError(
                    f"Scenario manifest differs from existing isolated run: {path}"
                )
            return
        _write_json_atomic(path, payload)

    @staticmethod
    def _guard_disk(minimum_free_gb: float, path: Path) -> None:
        free_bytes = shutil.disk_usage(path).free
        required_bytes = int(float(minimum_free_gb) * (1024**3))
        if free_bytes < required_bytes:
            raise ResourceGuardError(
                f"Stage requires at least {minimum_free_gb:.3f} GiB free; "
                f"only {free_bytes / (1024**3):.3f} GiB is available at {path}."
            )

    @staticmethod
    def _checkpoint_is_valid(
        checkpoint_path: Path,
        stage_dir: Path,
        *,
        expected_input_fingerprint: str,
        expected_prerequisite_bindings: dict[str, dict[str, str]],
        expected_external_artifact_paths: tuple[str, ...],
    ) -> bool:
        if not checkpoint_path.is_file() or not stage_dir.is_dir():
            return False
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            checkpoint.get("status") == "COMPLETE"
            and checkpoint.get("input_fingerprint", "") == expected_input_fingerprint
            and checkpoint.get("prerequisite_bindings", {})
            == expected_prerequisite_bindings
            and checkpoint.get("output_hashes") == _tree_hashes(stage_dir)
            and checkpoint.get("external_artifact_hashes", {})
            == _external_artifact_hashes(
                stage_dir.parent,
                expected_external_artifact_paths,
                missing_is_invalid=True,
            )
        )


def primary_seed_scenarios() -> list[ScenarioSpec]:
    """Return the five required complete 50k/150k primary scenarios."""

    return [
        ScenarioSpec(
            scenario_id=f"primary_seed_{seed}",
            seed=seed,
            n_patients=50_000,
            n_episodes=150_000,
            requested_mutation_event_rate=0.03,
            composition_id="equal_allocation",
            generator_mode="corrected_primary",
            metadata={"required_for_manuscript": True, "seed_ordinal": ordinal},
        )
        for ordinal, seed in enumerate(
            [202604, 202605, 202606, 202607, 202608], start=1
        )
    ]


def confirmatory_scenario() -> ScenarioSpec:
    """Return the separately preregistered, non-pooled confirmatory scenario."""

    return ScenarioSpec(
        scenario_id="confirmatory_seed_202609",
        seed=202609,
        n_patients=50_000,
        n_episodes=150_000,
        requested_mutation_event_rate=0.03,
        composition_id="equal_allocation",
        generator_mode="corrected_primary",
        metadata={
            "required_for_manuscript": True,
            "evidence_role": "independent_precommitted_confirmatory",
            "pooling_policy": "excluded_from_primary_multiseed_aggregate",
            "protocol_config": "configs/confirmatory_protocol_202609.yaml",
            "fresh_output_root_required": True,
        },
    )


def sensitivity_scenarios() -> list[ScenarioSpec]:
    """Return the required rate and materially different composition runs."""

    base = {
        "seed": 202604,
        "n_patients": 50_000,
        "n_episodes": 150_000,
        "generator_mode": "corrected_primary",
    }
    return [
        ScenarioSpec(
            "rate_01_seed_202604",
            requested_mutation_event_rate=0.01,
            composition_id="equal_allocation",
            **base,
        ),
        ScenarioSpec(
            "rate_05_seed_202604",
            requested_mutation_event_rate=0.05,
            composition_id="equal_allocation",
            **base,
        ),
        ScenarioSpec(
            "composition_longitudinal_challenge_seed_202604",
            requested_mutation_event_rate=0.03,
            composition_id="longitudinal_and_relational_weighted",
            generator_mode="harder_challenge",
            seed=202604,
            n_patients=50_000,
            n_episodes=150_000,
            metadata={
                "required_for_manuscript": True,
                "composition_requirement": "must differ materially from equal allocation",
            },
        ),
    ]


def _resolved_stage_seeds(scenario_seed: int, stage: StageSpec) -> dict[str, int]:
    return {
        role: int(scenario_seed) + int(offset)
        for role, offset in sorted(stage.seed_offsets.items())
    }


def _prerequisite_bindings(
    scenario_dir: Path,
    completed: dict[str, Path],
) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for stage, stage_dir in completed.items():
        checkpoint_path = scenario_dir / "checkpoints" / f"{stage}.json"
        tree = _tree_hashes(stage_dir)
        canonical_tree = json.dumps(tree, sort_keys=True, separators=(",", ":"))
        bindings[str(stage)] = {
            "checkpoint_sha256": _sha256(checkpoint_path),
            "output_tree_sha256": hashlib.sha256(
                canonical_tree.encode("utf-8")
            ).hexdigest(),
        }
    return bindings


def _external_artifact_hashes(
    scenario_dir: Path,
    relative_paths: tuple[str, ...],
    *,
    missing_is_invalid: bool = False,
) -> dict[str, str] | None:
    """Hash declared stage artifacts that intentionally live outside its stage directory."""

    hashes: dict[str, str] = {}
    for relative_path in relative_paths:
        path = scenario_dir / relative_path
        if not path.is_file():
            if missing_is_invalid:
                return None
            raise FileNotFoundError(
                f"Stage did not publish its declared external artifact: {path}"
            )
        hashes[relative_path] = _sha256(path)
    return hashes


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): _sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _completion_matches(
    existing: dict[str, object], current: dict[str, object]
) -> bool:
    """Compare immutable completion evidence while ignoring its original timestamp."""

    keys = {
        "scenario_id",
        "status",
        "stage_count",
        "stages",
        "stage_checkpoint_sha256",
        "process_lifetime_peak_memory_mb",
        "peak_memory_measurement_scope",
    }
    return all(existing.get(key) == current.get(key) for key in keys)


def _process_peak_memory_mb() -> float:
    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
        return round(max(peak, 0.0), 3)
    except Exception:
        return 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex[:8]}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)
