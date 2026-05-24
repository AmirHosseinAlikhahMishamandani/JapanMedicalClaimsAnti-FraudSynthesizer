"""Session-local reference table cache for fast tests and repeated generators."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd


@lru_cache(maxsize=64)
def _read_csv_cached(path: str, mtime_ns: int, usecols_key: tuple[str, ...] | None) -> pd.DataFrame:
    usecols = list(usecols_key) if usecols_key is not None else None
    return pd.read_csv(path, usecols=usecols, low_memory=False)


def load_reference_table(path: str | Path, *, usecols: list[str] | tuple[str, ...] | None = None, copy: bool = True) -> pd.DataFrame:
    """Load a reference CSV once per process and return a defensive copy by default."""

    path = Path(path)
    key = tuple(usecols) if usecols is not None else None
    table = _read_csv_cached(str(path.resolve()), path.stat().st_mtime_ns, key)
    return table.copy() if copy else table


def reference_cache_info():
    return _read_csv_cached.cache_info()


def clear_reference_cache() -> None:
    _read_csv_cached.cache_clear()
