"""Table IO helpers used across generation, validation, features, and ML.

The project keeps CSV as the transparent interchange format. Parquet outputs
must be real Parquet files backed by a pandas Parquet engine.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HIGH_CARDINALITY_CATEGORICAL_THRESHOLD = 32
PARQUET_ENGINE_ERROR = (
    "Parquet output requested but pyarrow/fastparquet is not installed. "
    "Install pyarrow or set write_parquet=false."
)


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    """Write a table by file suffix.

    CSV uses UTF-8 with BOM for spreadsheet compatibility. Parquet requires a
    real pandas Parquet engine and never falls back to pickle under a Parquet
    extension.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")
    elif suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
        except ImportError as exc:
            raise RuntimeError(PARQUET_ENGINE_ERROR) from exc
    elif suffix in {".pkl", ".pickle"}:
        df.to_pickle(path)
    else:
        raise ValueError(f"Unsupported table suffix: {path.suffix}")


def read_table(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read CSV, Parquet, or explicit pickle tables."""

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **kwargs)
    if suffix == ".parquet":
        try:
            return pd.read_parquet(path, **kwargs)
        except ImportError as exc:
            raise RuntimeError(PARQUET_ENGINE_ERROR) from exc
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported table suffix: {path.suffix}")


def write_csv_and_parquet(df: pd.DataFrame, csv_path: str | Path) -> None:
    """Write a DataFrame to ``*.csv`` and matching ``*.parquet``."""

    csv_path = Path(csv_path)
    write_table(df, csv_path)
    write_table(df, csv_path.with_suffix(".parquet"))


def write_directory_parquet_copies(directory: str | Path) -> None:
    """Create Parquet companions for every CSV table in a directory."""

    directory = Path(directory)
    if not directory.exists():
        return
    for csv_path in sorted(directory.glob("*.csv")):
        if csv_path.name in {"validation_report.csv", "distribution_summary.csv"}:
            continue
        df = optimize_table_dtypes(pd.read_csv(csv_path))
        write_table(df, csv_path.with_suffix(".parquet"))


def optimize_table_dtypes(df: pd.DataFrame, *, categorical_threshold: int = HIGH_CARDINALITY_CATEGORICAL_THRESHOLD) -> pd.DataFrame:
    """Use compact categorical dtypes for repeated string columns before binary writes."""

    out = df.copy()
    for column in out.select_dtypes(include=["object", "string"]).columns:
        nunique = out[column].nunique(dropna=False)
        if 1 < nunique <= max(categorical_threshold, int(len(out) * 0.5)):
            out[column] = out[column].astype("category")
    return out


def polars_available() -> bool:
    try:
        import polars  # noqa: F401
    except Exception:
        return False
    return True
