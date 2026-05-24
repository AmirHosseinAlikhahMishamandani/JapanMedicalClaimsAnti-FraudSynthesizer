from __future__ import annotations

from collections.abc import Mapping


REQUIRED_MANIFEST_FIELDS = {
    "run_id",
    "created_at",
    "seed",
    "n_patients",
    "n_episodes",
    "config_hash",
    "reference_data_hash",
    "table_rows",
    "reference_files",
    "code_version",
    "git_commit",
    "validation_status",
}


def validate_manifest(manifest: Mapping[str, object]) -> None:
    """Validate the required V2 run-manifest contract."""

    missing = sorted(REQUIRED_MANIFEST_FIELDS - set(manifest))
    if missing:
        raise ValueError(f"Manifest is missing required field(s): {missing}")
    if manifest["validation_status"] not in {"PASS", "FAIL"}:
        raise ValueError("Manifest validation_status must be PASS or FAIL.")
    if not isinstance(manifest["table_rows"], Mapping) or not manifest["table_rows"]:
        raise ValueError("Manifest table_rows must be a non-empty mapping.")
    if not isinstance(manifest["reference_files"], Mapping):
        raise ValueError("Manifest reference_files must be a mapping.")
