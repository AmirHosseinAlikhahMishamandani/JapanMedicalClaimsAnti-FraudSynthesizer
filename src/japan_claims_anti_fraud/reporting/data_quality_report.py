"""Data-quality report writer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_data_quality_report(validation_checks: pd.DataFrame, output_csv: str | Path) -> pd.DataFrame:
    summary = validation_checks.groupby(["family", "status"], as_index=False).size() if not validation_checks.empty else pd.DataFrame(columns=["family", "status", "size"])
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return summary
