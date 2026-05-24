"""Fidelity report writer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from japan_claims_anti_fraud.validation.statistical_fidelity import categorical_fidelity_report


def write_fidelity_report(reference: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str], output_csv: str | Path) -> pd.DataFrame:
    report = categorical_fidelity_report(reference, synthetic, columns)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return report
