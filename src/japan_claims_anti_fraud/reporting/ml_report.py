"""ML report artifact helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_model_comparison(metrics: pd.DataFrame, top_k: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "model_comparison.csv"
    topk_path = output_dir / "top_k_metrics.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    top_k.to_csv(topk_path, index=False, encoding="utf-8-sig")
    return {"model_comparison": metrics_path, "top_k_metrics": topk_path}
