"""Run the core content, provenance, checksum, and determinism release checks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from japan_claims_anti_fraud.release_builder import (  # noqa: E402
    validate_manuscript_release_archive,
    validate_release_archive,
    validate_release_receipt,
)


def invalid_release_zip_entries(zip_path: str | Path) -> list[str]:
    try:
        validate_release_archive(zip_path)
    except (OSError, ValueError) as exc:
        return [str(exc)]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a release ZIP for forbidden local artifacts."
    )
    parser.add_argument("zip_path")
    parser.add_argument("--receipt")
    parser.add_argument("--require-double-build", action="store_true")
    parser.add_argument(
        "--archive-only",
        action="store_true",
        help="Validate only the embedded archive contract; skip the external receipt.",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help=(
            "Validate an aggregate-only archive and its receipt without requiring "
            "the legacy manuscript artifact registry."
        ),
    )
    args = parser.parse_args(argv)
    if args.archive_only and args.aggregate_only:
        parser.error("--archive-only and --aggregate-only are mutually exclusive")
    if args.archive_only and (args.receipt or args.require_double_build):
        parser.error(
            "--archive-only cannot be combined with receipt validation options"
        )
    invalid = invalid_release_zip_entries(args.zip_path)
    if invalid:
        for entry in invalid:
            print(entry)
        return 1
    if args.archive_only:
        print("release zip content/provenance/checksum hygiene PASS (archive only)")
        return 0
    if not args.aggregate_only:
        try:
            validate_manuscript_release_archive(args.zip_path)
        except (OSError, ValueError) as exc:
            print(str(exc))
            return 1
    receipt = (
        Path(args.receipt)
        if args.receipt
        else Path(args.zip_path).with_name(f"{Path(args.zip_path).name}.receipt.json")
    )
    if receipt.is_file():
        try:
            validate_release_receipt(
                args.zip_path,
                receipt,
                require_double_build=args.require_double_build,
            )
        except (OSError, ValueError) as exc:
            print(str(exc))
            return 1
    else:
        print(f"release receipt not found: {receipt}")
        return 1
    profile = "aggregate only" if args.aggregate_only else "manuscript"
    print(f"release zip content/provenance/checksum hygiene PASS ({profile})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
