#!/usr/bin/env python3
# ruff: noqa: E402
"""Assemble the fail-closed manuscript-specific v12 release."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.release_builder import (
    build_manuscript_revision_release_twice,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--artifact-registry", required=True)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--release-zip", required=True)
    parser.add_argument("--revision-id", required=True)
    args = parser.parse_args(argv)

    result = build_manuscript_revision_release_twice(
        args.project_root,
        args.output_root,
        args.artifact_registry,
        args.release_dir,
        args.release_zip,
        revision_id=args.revision_id,
    )
    print(
        f"release_id={result['release_id']} "
        f"zip_sha256={result['release_zip_sha256']} "
        f"receipt={result['receipt_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
