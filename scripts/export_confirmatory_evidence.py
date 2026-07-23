#!/usr/bin/env python3
"""Export aggregate-only evidence from the preregistered confirmatory run."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.experiments.confirmatory_export import (  # noqa: E402
    export_confirmatory_evidence,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = export_confirmatory_evidence(
        args.project_root,
        args.output_root,
        args.destination,
        overwrite=args.overwrite,
    )
    print(
        f"scenario_id={manifest['scenario_id']} "
        f"validation_status={manifest['validation_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
