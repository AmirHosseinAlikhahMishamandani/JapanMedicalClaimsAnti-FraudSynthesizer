#!/usr/bin/env python3
"""Generate the confirmatory Table 4/Table 5 and Figure 2/Figure 7 assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

_CACHE_ROOT = Path(tempfile.gettempdir()) / "jclaims-confirmatory-render-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


SCENARIO_ID = "confirmatory_seed_202610"
PUBLIC_SCOPE = "precommitted_new_seed_single_access_final_interval"
SELECTION_METRIC = "fraud_amount_recovered_at_1pct"
SELECTION_METRIC_UNIT = "JPY"


def generate_assets(
    evidence_dir: str | Path,
    manuscript_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    evidence_dir = Path(evidence_dir).resolve()
    manuscript_dir = Path(manuscript_dir).resolve()
    evidence_manifest = _read_json(evidence_dir / "confirmatory_evidence_manifest.json")
    if (
        evidence_manifest.get("validation_status") != "PASS"
        or evidence_manifest.get("scenario_id") != SCENARIO_ID
        or evidence_manifest.get("public_final_scope") != PUBLIC_SCOPE
    ):
        raise ValueError("Confirmatory evidence manifest is not release-ready.")
    declared = evidence_manifest.get("exported_files")
    if not isinstance(declared, dict):
        raise ValueError("Confirmatory evidence manifest lacks exported-file hashes.")
    for name, record in declared.items():
        path = evidence_dir / name
        if (
            not isinstance(record, dict)
            or not path.is_file()
            or record.get("sha256") != _sha256(path)
            or record.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"Stale confirmatory exported file: {name}")

    result = _one_row(evidence_dir / "confirmatory_result.csv")
    if (
        str(result["scenario_id"]) != SCENARIO_ID
        or str(result["evaluation_scope"]) != PUBLIC_SCOPE
    ):
        raise ValueError("Confirmatory result identity or scope is invalid.")
    comparison = pd.read_csv(
        evidence_dir / "confirmatory_development_model_comparison.csv"
    )
    _validate_selection_metric_contract(result, comparison)
    top_k = pd.read_csv(evidence_dir / "confirmatory_top_k_curve.csv")
    threshold = pd.read_csv(evidence_dir / "confirmatory_threshold_metrics.csv")
    calibration = pd.read_csv(evidence_dir / "confirmatory_calibration_curve.csv")
    if comparison.empty or set(comparison["evaluation_scope"].astype(str)) != {
        "confirmatory_development_nested_temporal_cv"
    }:
        raise ValueError("Confirmatory development comparison has invalid scope.")
    if any(
        frame.empty or set(frame["evaluation_scope"].astype(str)) != {PUBLIC_SCOPE}
        for frame in [top_k, threshold, calibration]
    ):
        raise ValueError("Confirmatory final asset source has invalid scope.")

    table4 = _model_table(comparison, result)
    table5 = _operational_table(top_k, threshold, result)
    targets = {
        manuscript_dir
        / "tables"
        / "source_data"
        / "Table4_temporal_model_evaluation_source.csv": table4.to_csv(
            index=False, lineterminator="\n"
        ).encode(),
        manuscript_dir / "tables" / "Table4_temporal_model_evaluation.tex": _table4_tex(
            table4
        ).encode(),
        manuscript_dir
        / "tables"
        / "source_data"
        / "Table5_operational_thresholds_source.csv": table5.to_csv(
            index=False, lineterminator="\n"
        ).encode(),
        manuscript_dir / "tables" / "Table5_operational_thresholds.tex": _table5_tex(
            table5
        ).encode(),
        manuscript_dir
        / "figures"
        / "source_data"
        / "Fig2_model_comparison_source.csv": comparison.to_csv(
            index=False, lineterminator="\n"
        ).encode(),
        manuscript_dir
        / "figures"
        / "source_data"
        / "Fig7_calibration_curve_source.csv": calibration.to_csv(
            index=False, lineterminator="\n"
        ).encode(),
    }
    for path, content in targets.items():
        _publish_bytes(path, content, overwrite=overwrite)

    figure2_png = manuscript_dir / "figures" / "Fig2_model_comparison.png"
    figure2_pdf = manuscript_dir / "figures" / "Fig2_model_comparison.pdf"
    figure7_png = manuscript_dir / "figures" / "Fig7_calibration_curve.png"
    figure7_pdf = manuscript_dir / "figures" / "Fig7_calibration_curve.pdf"
    _require_replaceable(
        [figure2_png, figure2_pdf, figure7_png, figure7_pdf], overwrite
    )
    _plot_model_comparison(
        comparison, str(result["selected_model"]), figure2_png, figure2_pdf
    )
    _plot_calibration(calibration, figure7_png, figure7_pdf)

    dependencies = {
        path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
        for path in sorted(evidence_dir.iterdir())
        if path.is_file()
    }
    common = {
        "schema_version": "confirmatory-manuscript-caption-v1",
        "scenario_id": SCENARIO_ID,
        "evidence_role": "independent_precommitted_confirmatory",
        "evaluation_scope": PUBLIC_SCOPE,
        "code_commit": str(result["code_commit"]),
        "protocol_sha256": str(result["protocol_sha256"]),
        "freeze_sha256": str(result["freeze_sha256"]),
        "source_dependencies": dependencies,
    }
    captions = {
        manuscript_dir
        / "figures"
        / "captions"
        / "Fig2_model_comparison_caption.json": {
            **common,
            "figure_id": "Fig2_model_comparison",
            "title": "Precommitted confirmatory development model comparison",
            "caption": (
                "Development-only selection on five nested temporal outer folds for the "
                "precommitted seed-202610 confirmatory analysis. The final interval is "
                "excluded."
            ),
            "source_csv": "figures/source_data/Fig2_model_comparison_source.csv",
        },
        manuscript_dir
        / "figures"
        / "captions"
        / "Fig7_calibration_curve_caption.json": {
            **common,
            "figure_id": "Fig7_calibration_curve",
            "title": "Confirmatory final-interval calibration",
            "caption": (
                "Reliability curve for probabilities calibrated before the final interval and "
                "reported on the precommitted, new-seed, single-access confirmatory interval."
            ),
            "source_csv": "figures/source_data/Fig7_calibration_curve_source.csv",
        },
    }
    for path, payload in captions.items():
        _publish_bytes(path, _json_bytes(payload), overwrite=overwrite)

    generated_paths = [
        *targets,
        figure2_png,
        figure2_pdf,
        figure7_png,
        figure7_pdf,
        *captions,
    ]
    manifest = {
        "schema_version": "confirmatory-manuscript-assets-v1",
        "scenario_id": SCENARIO_ID,
        "evaluation_scope": PUBLIC_SCOPE,
        "code_commit": str(result["code_commit"]),
        "execution_fingerprint_sha256": str(result["execution_fingerprint_sha256"]),
        "protocol_sha256": str(result["protocol_sha256"]),
        "freeze_sha256": str(result["freeze_sha256"]),
        "confirmatory_evidence_manifest_sha256": _sha256(
            evidence_dir / "confirmatory_evidence_manifest.json"
        ),
        "generated_files": {
            path.relative_to(manuscript_dir).as_posix(): {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(generated_paths)
        },
        "validation_status": "PASS",
    }
    manifest_path = manuscript_dir / "confirmatory_asset_manifest.json"
    _publish_bytes(manifest_path, _json_bytes(manifest), overwrite=overwrite)
    return manifest


def _validate_selection_metric_contract(
    result: pd.Series,
    comparison: pd.DataFrame,
) -> None:
    result_fields = {"selection_metric", "selection_metric_unit"}
    missing_result = sorted(result_fields.difference(result.index))
    comparison_fields = {
        "selection_metric",
        "selection_metric_unit",
        "selection_objective_requested",
        "selection_mean",
        SELECTION_METRIC,
    }
    missing_comparison = sorted(comparison_fields.difference(comparison.columns))
    if missing_result or missing_comparison or comparison.empty:
        raise ValueError(
            "Resolved selection metric contract is incomplete: "
            f"missing_result={missing_result}, "
            f"missing_comparison={missing_comparison}, "
            f"comparison_rows={len(comparison)}."
        )

    result_metric = str(result["selection_metric"])
    result_unit = str(result["selection_metric_unit"])
    comparison_metrics = set(comparison["selection_metric"].astype(str))
    comparison_units = set(comparison["selection_metric_unit"].astype(str))
    requested_metrics = set(comparison["selection_objective_requested"].astype(str))
    if (
        result_metric != SELECTION_METRIC
        or result_unit != SELECTION_METRIC_UNIT
        or comparison_metrics != {SELECTION_METRIC}
        or comparison_units != {SELECTION_METRIC_UNIT}
        or requested_metrics != {SELECTION_METRIC}
    ):
        raise ValueError(
            "Resolved selection metric contract mismatch: "
            f"expected_metric={SELECTION_METRIC!r}, "
            f"expected_unit={SELECTION_METRIC_UNIT!r}, "
            f"result_metric={result_metric!r}, "
            f"result_unit={result_unit!r}, "
            f"comparison_metrics={sorted(comparison_metrics)!r}, "
            f"comparison_units={sorted(comparison_units)!r}, "
            f"requested_metrics={sorted(requested_metrics)!r}."
        )

    resolved_values = pd.to_numeric(comparison[SELECTION_METRIC], errors="coerce")
    selection_values = pd.to_numeric(comparison["selection_mean"], errors="coerce")
    if (
        resolved_values.isna().any()
        or selection_values.isna().any()
        or not np.array_equal(
            resolved_values.to_numpy(),
            selection_values.to_numpy(),
        )
    ):
        raise ValueError(
            "Resolved selection metric values do not exactly reconcile with "
            "selection_mean."
        )


def _model_table(comparison: pd.DataFrame, result: pd.Series) -> pd.DataFrame:
    required = {
        "model",
        "selection_metric",
        "selection_metric_unit",
        "selection_mean",
        "selection_std",
        "outer_folds",
        "mean_pr_auc",
        "std_pr_auc",
        "evaluation_scope",
    }
    if not required.issubset(comparison.columns):
        raise ValueError("Confirmatory model-comparison columns are incomplete.")
    development = pd.DataFrame(
        {
            "evaluation_phase": "confirmatory_development_nested_temporal_cv",
            "model": comparison["model"].astype(str),
            "selection_metric": comparison["selection_metric"].astype(str),
            "selection_metric_unit": comparison["selection_metric_unit"].astype(str),
            "selection_mean": comparison[SELECTION_METRIC],
            "selection_std": comparison["selection_std"],
            "outer_folds": comparison["outer_folds"],
            "pr_auc": comparison["mean_pr_auc"],
            "pr_auc_std": comparison["std_pr_auc"],
            "roc_auc": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "amount_recovered_at_1pct": np.nan,
            "pr_auc_ci_low": np.nan,
            "pr_auc_ci_high": np.nan,
            "evaluation_scope": "confirmatory_development_nested_temporal_cv",
        }
    ).sort_values("selection_mean", ascending=False, kind="stable")
    final = pd.DataFrame(
        [
            {
                "evaluation_phase": "confirmatory_final_single_access",
                "model": result["selected_model"],
                "selection_metric": result["selection_metric"],
                "selection_metric_unit": result["selection_metric_unit"],
                "selection_mean": np.nan,
                "selection_std": np.nan,
                "outer_folds": np.nan,
                "pr_auc": result["pr_auc"],
                "pr_auc_std": np.nan,
                "roc_auc": result["roc_auc"],
                "precision": result["top_1pct_precision"],
                "recall": result["top_1pct_recall"],
                "amount_recovered_at_1pct": result[
                    "top_1pct_fraud_amount_recovered_yen"
                ],
                "pr_auc_ci_low": result["pr_auc_ci_low"],
                "pr_auc_ci_high": result["pr_auc_ci_high"],
                "evaluation_scope": PUBLIC_SCOPE,
            }
        ]
    )
    return pd.concat([development, final], ignore_index=True)


def _operational_table(
    top_k: pd.DataFrame,
    threshold: pd.DataFrame,
    result: pd.Series,
) -> pd.DataFrame:
    budget = pd.DataFrame(
        {
            "row_type": "predeclared_review_budget",
            "strategy": top_k["k"].map(lambda value: f"top_{float(value):g}"),
            "model": top_k["model"],
            "review_budget": top_k["k"],
            "reviewed_claims": top_k["reviewed_claims"],
            "threshold": np.nan,
            "selected_for_operation": False,
            "derived_on": "predeclared",
            "precision": top_k["precision_at_k"],
            "recall": top_k["recall_at_k"],
            "false_positives": top_k["false_positives_at_k"],
            "fraud_amount_recovered_yen": top_k["fraud_amount_recovered_at_k"],
            "cost_sensitive_utility_yen": top_k["cost_sensitive_utility_at_k"],
            "evaluation_scope": PUBLIC_SCOPE,
        }
    )
    selected = threshold.loc[
        threshold["selected_for_operation"].astype(str).str.lower().isin({"true", "1"})
    ]
    if len(selected) != 1:
        raise ValueError("Expected one frozen confirmatory operating threshold.")
    row = selected.iloc[0]
    operating = pd.DataFrame(
        [
            {
                "row_type": "frozen_operating_threshold",
                "strategy": row["threshold_strategy"],
                "model": result["selected_model"],
                "review_budget": np.nan,
                "reviewed_claims": np.nan,
                "threshold": row["threshold"],
                "selected_for_operation": True,
                "derived_on": row.get("derived_on", "pre_final_calibration_interval"),
                "precision": row["precision"],
                "recall": row["recall"],
                "false_positives": row["false_positives"],
                "fraud_amount_recovered_yen": row["fraud_amount_recovered_yen"],
                "cost_sensitive_utility_yen": np.nan,
                "evaluation_scope": PUBLIC_SCOPE,
            }
        ]
    )
    return pd.concat([budget, operating], ignore_index=True)


def _table4_tex(frame: pd.DataFrame) -> str:
    rows = []
    for _, row in frame.iterrows():
        final = row["evaluation_phase"] == "confirmatory_final_single_access"
        rows.append(
            " & ".join(
                [
                    _tex(str(row["evaluation_phase"])),
                    _tex(str(row["model"])),
                    "--" if final else str(int(row["outer_folds"])),
                    "--" if final else _money(row["selection_mean"]),
                    "--" if final else _money(row["selection_std"]),
                    f"{float(row['pr_auc']):.3f}",
                    "--" if final else f"{float(row['pr_auc_std']):.3f}",
                    f"{float(row['roc_auc']):.3f}" if final else "--",
                    _money(row["amount_recovered_at_1pct"]) if final else "--",
                ]
            )
            + r" \\"
        )
    body = "\n".join(rows)
    return (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Precommitted seed-202610 development selection and separate single-access confirmatory result.}"
        "\\label{tab:model_comparison}\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{llrrrrrrr}\n\\hline\n"
        "Evaluation phase & Model & Folds & Selection mean (JPY) & Selection SD (JPY) & PR AUC & PR AUC SD & ROC AUC & Amount @1\\% \\\\\n\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}%\n}\n"
        "\\begin{minipage}{0.98\\textwidth}\\footnotesize Development rows use only pre-final nested temporal folds. The final row reports the newly generated, precommitted seed-202610 interval after model, calibration, and threshold freeze; PR AUC is accompanied by a predeclared percentile-bootstrap interval in the source CSV. The confirmatory seed is not pooled into the five-seed historical mean.\\end{minipage}\n"
        "\\end{table*}\n"
    )


def _table5_tex(frame: pd.DataFrame) -> str:
    keep = frame.loc[
        frame["row_type"].eq("frozen_operating_threshold")
        | pd.to_numeric(frame["review_budget"], errors="coerce").isin(
            [0.001, 0.01, 0.05, 0.1]
        )
    ]
    rows = []
    for _, row in keep.iterrows():
        budget = row["row_type"] == "predeclared_review_budget"
        rows.append(
            " & ".join(
                [
                    _tex(str(row["row_type"])),
                    _tex(str(row["strategy"])),
                    f"{float(row['review_budget']):.3f}" if budget else "--",
                    "--" if budget else f"{float(row['threshold']):.3f}",
                    f"{float(row['precision']):.3f}",
                    f"{float(row['recall']):.3f}",
                    f"{int(row['false_positives']):,}",
                    _money(row["fraud_amount_recovered_yen"]),
                ]
            )
            + r" \\"
        )
    body = "\n".join(rows)
    return (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Frozen threshold and predeclared review budgets in the precommitted seed-202610 confirmatory analysis.}"
        "\\label{tab:top1}\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{llrrrrrr}\n\\hline\n"
        "Row type & Strategy & Review budget & Threshold & Precision & Recall & False positives & Recovered JPY \\\\\n\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}%\n}\n"
        "\\begin{minipage}{0.98\\textwidth}\\footnotesize The operating threshold was derived only on the pre-final calibration interval. Review budgets were fixed before access and are reported on the new-seed, single-access confirmatory interval with deterministic score ties. Values are synthetic benchmark quantities, not real recoveries or enforcement thresholds.\\end{minipage}\n"
        "\\end{table*}\n"
    )


def _plot_model_comparison(
    frame: pd.DataFrame,
    selected_model: str,
    png: Path,
    pdf: Path,
) -> None:
    ordered = frame.sort_values("selection_mean", ascending=True, kind="stable")
    values = pd.to_numeric(ordered["selection_mean"], errors="raise") / 1_000_000
    errors = pd.to_numeric(ordered["selection_std"], errors="raise") / 1_000_000
    colors = [
        "#b42318" if model == selected_model else "#52789c"
        for model in ordered["model"]
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.barh(ordered["model"], values, xerr=errors, color=colors, alpha=0.9, capsize=3)
    ax.set_xlabel("Development amount recovered at 1% (million JPY; mean ± SD)")
    ax.set_title("Precommitted confirmatory development selection")
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    _save_figure(fig, png, pdf)


def _plot_calibration(frame: pd.DataFrame, png: Path, pdf: Path) -> None:
    predicted = pd.to_numeric(frame["mean_predicted_probability"], errors="raise")
    observed = pd.to_numeric(frame["observed_fraction"], errors="raise")
    counts = pd.to_numeric(frame["count"], errors="raise")
    sizes = 25 + 140 * np.sqrt(counts / counts.max())
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", linewidth=1.2)
    ax.plot(predicted, observed, color="#52789c", linewidth=1.6)
    ax.scatter(
        predicted, observed, s=sizes, color="#b42318", alpha=0.78, edgecolor="white"
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction")
    ax.set_title("Precommitted seed-202610 confirmatory calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.20)
    fig.tight_layout()
    _save_figure(fig, png, pdf)


def _save_figure(fig, png: Path, pdf: Path) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        png,
        dpi=220,
        bbox_inches="tight",
        metadata={"Software": "JapanMedicalClaimsAnti-FraudSynthesizer"},
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        metadata={
            "Creator": "JapanMedicalClaimsAnti-FraudSynthesizer",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def _publish_bytes(path: Path, content: bytes, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite manuscript asset: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.inprogress")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _require_replaceable(paths: list[Path], overwrite: bool) -> None:
    collisions = [str(path) for path in paths if path.exists()]
    if collisions and not overwrite:
        raise FileExistsError("Refusing to overwrite figures: " + ", ".join(collisions))


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _one_row(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError(f"Expected one row: {path}")
    return frame.iloc[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _money(value: object) -> str:
    number = float(value)
    if abs(number) >= 1_000_000:
        return f"{number / 1_000_000:.2f}M"
    return f"{number:,.0f}"


def _tex(value: str) -> str:
    return value.replace("_", r"\_").replace("%", r"\%")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmatory-evidence-dir", required=True)
    parser.add_argument("--manuscript-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = generate_assets(
        args.confirmatory_evidence_dir,
        args.manuscript_dir,
        overwrite=args.overwrite,
    )
    print(
        f"scenario_id={manifest['scenario_id']} "
        f"validation_status={manifest['validation_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
