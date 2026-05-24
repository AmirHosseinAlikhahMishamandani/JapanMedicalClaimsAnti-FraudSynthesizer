"""Statistical fidelity metrics for synthetic claims validation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _aligned_probabilities(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    index = reference.index.union(synthetic.index)
    p = reference.reindex(index, fill_value=0).astype(float).to_numpy() + smoothing
    q = synthetic.reindex(index, fill_value=0).astype(float).to_numpy() + smoothing
    return p / p.sum(), q / q.sum()


def jensen_shannon_divergence(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-9) -> float:
    p, q = _aligned_probabilities(reference, synthetic, smoothing)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def total_variation_distance(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-9) -> float:
    p, q = _aligned_probabilities(reference, synthetic, smoothing)
    return float(0.5 * np.abs(p - q).sum())


def population_stability_index(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-6) -> float:
    p, q = _aligned_probabilities(reference, synthetic, smoothing)
    return float(np.sum((q - p) * np.log(q / p)))


def wasserstein_1d(reference_values: pd.Series, synthetic_values: pd.Series) -> float:
    ref = pd.to_numeric(reference_values, errors="coerce").dropna().sort_values().to_numpy(dtype=float)
    syn = pd.to_numeric(synthetic_values, errors="coerce").dropna().sort_values().to_numpy(dtype=float)
    if len(ref) == 0 or len(syn) == 0:
        return float("nan")
    grid = np.linspace(0, 1, max(len(ref), len(syn)))
    return float(np.mean(np.abs(np.quantile(ref, grid) - np.quantile(syn, grid))))


def ks_statistic(reference_values: pd.Series, synthetic_values: pd.Series) -> float:
    values = np.sort(np.unique(np.concatenate([
        pd.to_numeric(reference_values, errors="coerce").dropna().to_numpy(dtype=float),
        pd.to_numeric(synthetic_values, errors="coerce").dropna().to_numpy(dtype=float),
    ])))
    if len(values) == 0:
        return float("nan")
    ref = pd.to_numeric(reference_values, errors="coerce").dropna().to_numpy(dtype=float)
    syn = pd.to_numeric(synthetic_values, errors="coerce").dropna().to_numpy(dtype=float)
    ref_cdf = np.searchsorted(np.sort(ref), values, side="right") / max(len(ref), 1)
    syn_cdf = np.searchsorted(np.sort(syn), values, side="right") / max(len(syn), 1)
    return float(np.max(np.abs(ref_cdf - syn_cdf)))


def chi_square_goodness_of_fit(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-6) -> float:
    index = reference.index.union(synthetic.index)
    observed = synthetic.reindex(index, fill_value=0).astype(float).to_numpy() + smoothing
    expected = reference.reindex(index, fill_value=0).astype(float).to_numpy() + smoothing
    expected = expected * observed.sum() / max(expected.sum(), smoothing)
    return float(((observed - expected) ** 2 / expected).sum())


def correlation_matrix_distance(reference: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]) -> float:
    cols = [c for c in columns if c in reference.columns and c in synthetic.columns]
    if len(cols) < 2:
        return float("nan")
    ref = reference[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    syn = synthetic[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0).to_numpy()
    return float(np.linalg.norm(ref - syn))


def mutual_information_distance(reference: pd.Series, synthetic: pd.Series, smoothing: float = 1e-9) -> float:
    p, q = _aligned_probabilities(reference, synthetic, smoothing)
    entropy_ref = -np.sum(p * np.log2(p))
    entropy_syn = -np.sum(q * np.log2(q))
    return float(abs(entropy_ref - entropy_syn))


def categorical_fidelity_report(reference: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in columns:
        if column not in reference.columns or column not in synthetic.columns:
            rows.append({"column": column, "metric": "missing_column", "value": 1.0})
            continue
        ref_counts = reference[column].astype(str).value_counts()
        syn_counts = synthetic[column].astype(str).value_counts()
        rows.extend(
            [
                {"column": column, "metric": "js_divergence", "value": jensen_shannon_divergence(ref_counts, syn_counts)},
                {"column": column, "metric": "total_variation", "value": total_variation_distance(ref_counts, syn_counts)},
                {"column": column, "metric": "psi", "value": population_stability_index(ref_counts, syn_counts)},
                {"column": column, "metric": "chi_square", "value": chi_square_goodness_of_fit(ref_counts, syn_counts)},
                {"column": column, "metric": "mutual_information_distance", "value": mutual_information_distance(ref_counts, syn_counts)},
            ]
        )
    return pd.DataFrame(rows)
