"""Validate that a release ZIP does not contain local/runtime artifacts."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


DISALLOWED_PARTS = {"__MACOSX", ".git", ".pytest_cache", "__pycache__", "outputs"}
DISALLOWED_SUFFIXES = {".pyc"}
DISALLOWED_NAMES = {".DS_Store"}


def invalid_release_zip_entries(zip_path: str | Path) -> list[str]:
    path = Path(zip_path)
    with zipfile.ZipFile(path) as archive:
        invalid = []
        for name in archive.namelist():
            parts = Path(name).parts
            if any(part in DISALLOWED_PARTS for part in parts):
                invalid.append(name)
                continue
            leaf = Path(name).name
            if leaf in DISALLOWED_NAMES or Path(name).suffix in DISALLOWED_SUFFIXES:
                invalid.append(name)
        return sorted(set(invalid))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a release ZIP for forbidden local artifacts.")
    parser.add_argument("zip_path")
    args = parser.parse_args(argv)
    invalid = invalid_release_zip_entries(args.zip_path)
    if invalid:
        for entry in invalid:
            print(entry)
        return 1
    print("release zip hygiene PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
