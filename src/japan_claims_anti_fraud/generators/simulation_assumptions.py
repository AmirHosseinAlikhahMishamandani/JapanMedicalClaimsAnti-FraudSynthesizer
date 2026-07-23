"""Utilities for auditable simulation assumptions and stable decisions.

The generators in this package are deterministic simulations, not estimators of
Japanese treatment probabilities.  This module keeps that distinction explicit
and gives each configurable probability a machine-readable audit record.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Iterable


def stable_unit_interval(seed: int, *parts: object) -> float:
    """Return a deterministic value in ``[0, 1)`` for a seed and context key."""

    payload = "|".join([str(int(seed)), *(str(part) for part in parts)]).encode("utf-8")
    value = int.from_bytes(sha256(payload).digest()[:8], "big", signed=False)
    return value / float(2**64)


def first_finite_attribute(
    record: object,
    names: Iterable[str],
    default: float = 0.0,
) -> float:
    """Return the first present finite numeric attribute from ``record``.

    Optional patient/episode joins can legitimately leave a context column as
    ``NaN``.  Treating ``NaN`` as truthy can otherwise turn a missing value into
    a maximal clinical-context score through Python's ``min`` semantics.
    """

    for name in names:
        value = getattr(record, str(name), None)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            return numeric
    return float(default)


def assumption_rows(
    generator: str,
    config: object,
    definitions: Iterable[dict[str, object]],
) -> list[dict[str, object]]:
    """Create normalized assumption rows from config-backed definitions."""

    rows: list[dict[str, object]] = []
    for definition in definitions:
        parameter = str(definition.get("parameter", ""))
        value = getattr(config, parameter) if parameter else definition.get("value")
        rows.append(
            {
                "assumption_id": str(definition["assumption_id"]),
                "generator": generator,
                "parameter": parameter,
                "value": value,
                "source_type": str(definition.get("source_type", "simulation_assumption")),
                "rationale": str(definition.get("rationale", "")),
                "version": str(definition.get("version", "v12")),
            }
        )
    return rows


def write_assumption_manifest(
    path: str | Path,
    *,
    generator: str,
    seed: int,
    assumptions: Iterable[dict[str, object]],
) -> Path:
    """Write a compact JSON manifest without implying empirical calibration."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = list(assumptions)
    payload = {
        "schema_version": "1.0",
        "generator": generator,
        "random_seed": int(seed),
        "interpretation": (
            "Probabilities and heuristics are explicit deterministic simulation assumptions; "
            "they are not estimates of Japanese treatment rates or care pathways."
        ),
        "assumptions": rows,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
