"""Canonical semantic Definition-of-Done contract for the v13 submission."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping


DEFINITION_OF_DONE_SCHEMA = "v13-semantic-definition-of-done-v1"
DEFINITION_OF_DONE: tuple[str, ...] = (
    "Fraud-mechanism-specific episode categories no longer enter model-visible fields.",
    (
        "Neither phantom_short_episode nor adjacent_month_duplicate_episode "
        "appears in the final feature vocabulary, frozen raw values, transformed "
        "feature names, model attribution, or permutation-importance labels."
    ),
    "All fraud-created model-visible categorical values are provenance-audited.",
    "No simulator-only mechanism descriptor enters X.",
    (
        "Every retained injected-only category has a precommitted domain "
        "justification."
    ),
    "The exact fitted matrix passes field-level and value-level leakage gates.",
    "Missing selection or ablation metrics raise rather than fall back.",
    "A genuinely unused seed was selected.",
    "The corrected protocol was committed before generation.",
    "The code tree was clean at launch.",
    "A new absent output root was used.",
    "Resume was disabled.",
    "Model selection used development data only.",
    (
        "Calibration and thresholding used the pre-final calibration interval "
        "only."
    ),
    "The frozen policy was written before final access.",
    "Final-access count and limit are exactly 1/1.",
    "No evaluation-affecting code changed after freeze.",
    "The new result is reported regardless of direction.",
    "The new run is not pooled with historical aggregates.",
    "The old seed-202609 result is not presented as the principal result.",
    (
        "All manuscript-used historical model analyses were rebuilt with the "
        "corrected feature contract."
    ),
    "Five historical primary seeds are present and complete.",
    (
        "Rate, composition, legacy, and provider-permutation scenarios are "
        "corrected."
    ),
    "Historical results remain labeled diagnostic/supporting.",
    "Multi-seed and scenario aggregates reconcile.",
    (
        "Every affected number, table, figure, caption, and interpretation was "
        "regenerated."
    ),
    (
        "Preregistered was replaced by precommitted unless a real external "
        "registration exists."
    ),
    "PR AUC is defined precisely.",
    "Validation counts are consistent.",
    "The leakage correction is disclosed transparently in the response.",
    "No stale seed-202609 principal value remains.",
    "No stale commit, hash, release URL, or artifact path remains.",
    "Real-claims limitations remain explicit.",
    "No unsupported realism, privacy, or deployment claim remains.",
    "No fictional reference or result exists.",
    "Clean, marked, and response PDFs compile and pass visual QA.",
    (
        "No TODO, PENDING, placeholder, missing citation, or unresolved "
        "reference remains."
    ),
    "A new public release exists and is verifiable.",
    "Its archive and receipt hashes match.",
    "It is aggregate-only and public-safe.",
    "The old release is clearly superseded for current evidence.",
    "The final six journal-upload files exist.",
    "SHA256SUMS.txt verifies every file.",
    "Both ZIPs pass internal integrity and hygiene checks.",
    "UPLOAD_GUIDE.md contains the current upload order and provenance.",
    "Manuscript and response files are not committed to Git.",
    (
        "Repository code/config/test changes are committed and pushed to the "
        "intended branch."
    ),
    "The fully provisioned test suite has zero failures.",
    (
        "The clean-checkout test result and reference-dependent skips are "
        "reported accurately."
    ),
    "Ruff/lint passes.",
    (
        "Leakage, split, freeze, release, LaTeX, checksum, and hygiene gates "
        "all pass."
    ),
)

if len(DEFINITION_OF_DONE) != 51:
    raise RuntimeError("The canonical v13 Definition of Done must have 51 items.")

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def records_sha256(value: object) -> str:
    """Hash a JSON-compatible value using the shared canonical encoding."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def definition_evidence_sha256(
    item_id: int,
    definition: str,
    status: str,
    details: Mapping[str, Any],
) -> str:
    """Hash one item-specific semantic evidence record."""

    return records_sha256(
        {
            "item_id": item_id,
            "definition": definition,
            "status": status,
            "details": dict(details),
        }
    )


def validate_definition_of_done_records(
    value: object,
) -> dict[str, dict[str, Any]]:
    """Validate and normalize the exact 1-to-51 semantic evidence map."""

    if not isinstance(value, dict) or set(value) != {
        str(item_id) for item_id in range(1, 52)
    }:
        raise ValueError(
            "Definition-of-Done evidence must map exact item IDs 1 through 51."
        )
    normalized: dict[str, dict[str, Any]] = {}
    for item_id, expected_definition in enumerate(
        DEFINITION_OF_DONE,
        start=1,
    ):
        key = str(item_id)
        raw_record = value[key]
        if not isinstance(raw_record, dict) or set(raw_record) != {
            "definition",
            "status",
            "details",
            "evidence_sha256",
        }:
            raise ValueError(
                f"Definition-of-Done item {item_id} has an invalid record shape."
            )
        status = raw_record.get("status")
        details = raw_record.get("details")
        permitted_statuses = (
            {"PASS", "FAIL", "DEFERRED"}
            if item_id in {42, 43, 44, 45, 51}
            else {"PASS", "FAIL"}
        )
        if (
            raw_record.get("definition") != expected_definition
            or status not in permitted_statuses
            or not isinstance(details, dict)
            or set(details) != {"summary", "artifact_sha256"}
            or not isinstance(details.get("summary"), str)
            or not details["summary"].strip()
            or not isinstance(details.get("artifact_sha256"), dict)
            or not details["artifact_sha256"]
            or any(
                not isinstance(label, str)
                or not label
                or not isinstance(digest, str)
                or _SHA256_RE.fullmatch(digest) is None
                for label, digest in details["artifact_sha256"].items()
            )
        ):
            raise ValueError(
                f"Definition-of-Done item {item_id} lacks exact semantic "
                "details/artifact hashes."
            )
        expected_digest = definition_evidence_sha256(
            item_id,
            expected_definition,
            status,
            details,
        )
        if raw_record.get("evidence_sha256") != expected_digest:
            raise ValueError(
                f"Definition-of-Done item {item_id} evidence hash is stale."
            )
        normalized[key] = {
            "definition": expected_definition,
            "status": status,
            "details": {
                "summary": details["summary"].strip(),
                "artifact_sha256": dict(details["artifact_sha256"]),
            },
            "evidence_sha256": expected_digest,
        }
    return normalized
