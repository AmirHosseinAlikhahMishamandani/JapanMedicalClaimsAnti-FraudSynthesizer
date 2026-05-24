# Runbook

This document explains how to install, run, validate, test, and package the Japan Medical Claims Anti-Fraud Synthesizer. It is written to be portable across developer machines and CI environments. Run all commands from the repository root unless a command explicitly says otherwise.

## 1. Repository Layout

```text
configs/                         Run profiles for generation, fraud injection, validation, and ML
data/                            Reference masters and rule files used by the generator
docs/                            Architecture notes, inventories, and runbook
src/japan_claims_anti_fraud/     Installable Python package
tests/                           Pytest suite and lightweight quality runner
benchmarks/                      Optional benchmark scripts
outputs/                         Generated run artifacts; should not be committed
```

Generated datasets, model outputs, validation reports, caches, and local environments are runtime artifacts. Keep them out of version control.

## 2. Supported Python Environment

Use Python 3.10 or newer.

Recommended setup: create the virtual environment **outside the repository** so repository hygiene tests do not fail.

```bash
# from the parent directory of the repository
python3 -m venv .venvs/jclaims
source .venvs/jclaims/bin/activate

cd <repository-root>
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev,parquet,boosting]"
```

If optional boosting dependencies are not needed, install only development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Dependency files:

```text
requirements.txt        Runtime dependencies
requirements-dev.txt    Runtime dependencies plus pytest
pyproject.toml          Package metadata and optional extras
```

Verify the command-line interface:

```bash
jclaims --help
```

Verify optional ML backends when running the manuscript benchmark:

```bash
python - <<'PY'
import xgboost, lightgbm, catboost
print("boosting ok")
PY
```

## 3. Repository Hygiene Rules

The repository must not contain local runtime or operating-system artifacts. These files can cause test failures and should never be committed:

```text
.venv/
.pytest_cache/
__pycache__/
*.pyc
.DS_Store
__MACOSX/
outputs/
data/synthetic/
```

Clean local artifacts before running the final test suite or building a release archive:

```bash
find . -name ".DS_Store" -delete
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
find . -name "*.pyc" -delete
rm -rf .pytest_cache
rm -rf __MACOSX
```

If a virtual environment exists inside the repository, remove it and recreate it outside the repository:

```bash
rm -rf .venv
```

## 4. Command-Line Interface

The main interface is the `jclaims` command.

```bash
jclaims --help
```

Main subcommands:

```text
generate          Generate a synthetic claims run; optionally inject fraud in the same run
inject-fraud      Inject fraud into an existing clean run
validate          Run structural, billing, clinical, temporal, graph, fraud, fidelity, and privacy checks
build-features    Build claim-level and related feature marts
train             Run ML benchmark experiments
report            Generate report artifacts from an ML experiment
readiness         Run final release/manuscript readiness gates
```

`main.py` remains available only as a legacy compatibility wrapper for simple smoke runs.

## 5. Pipeline Dependency Order

The data generation pipeline has a strict dependency order:

```text
1. patients
2. providers
3. provider_specialties
4. episodes
5. claims
6. claim_diagnoses
7. claim_procedures
8. claim_drugs
9. claim_dpc
10. fraud_labels
11. validation reports
12. distribution and fidelity reports
13. dataset and run manifests
```

Important rule:

```text
Do not generate procedures, drugs, or DPC rows before diagnoses.
```

Diagnosis rows are the clinical anchor for procedure, drug, and DPC compatibility.

## 6. Quick Smoke Run

Use the tiny/smoke path after installing dependencies or changing code.

```bash
jclaims generate --config configs/tiny_generation.yaml
jclaims inject-fraud --config configs/v2_fraud.yaml --run-dir outputs/generation_runs/tiny
jclaims validate --run-dir outputs/generation_runs/tiny/fraud_injected
jclaims build-features --run-dir outputs/generation_runs/tiny
jclaims train \
  --config configs/ml_smoke.yaml \
  --feature-mart outputs/generation_runs/tiny/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/tiny
jclaims report --experiment-dir outputs/ml_experiments/tiny
```

Expected main outputs:

```text
outputs/generation_runs/tiny/
outputs/generation_runs/tiny/clean/
outputs/generation_runs/tiny/fraud_injected/
outputs/ml_experiments/tiny/
```

Run the lightweight quality runner:

```bash
python tests/run_quality_checks.py
```

Expected output:

```text
quality checks passed
```

## 7. Standard Development Run

Use the standard V2 run for development-scale validation.

```bash
jclaims generate --config configs/v2_generation.yaml
jclaims inject-fraud --config configs/v2_fraud.yaml --run-dir outputs/generation_runs/v2_small
jclaims validate --run-dir outputs/generation_runs/v2_small/fraud_injected
jclaims build-features --run-dir outputs/generation_runs/v2_small
jclaims train \
  --config configs/v2_ml.yaml \
  --feature-mart outputs/generation_runs/v2_small/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/v2_small
jclaims report --experiment-dir outputs/ml_experiments/v2_small
```

Use this run for regular engineering checks before launching the larger manuscript run.

## 8. Full Manuscript Run

For the manuscript, inject the manuscript fraud plan during generation. This keeps validation, privacy, fidelity, lineage, and ML artifacts aligned to the same final dataset.

```bash
jclaims generate \
  --config configs/manuscript_generation.yaml \
  --fraud-config configs/manuscript_fraud.yaml

jclaims build-features \
  --run-dir outputs/generation_runs/manuscript

python - <<'PY'
import xgboost, lightgbm, catboost
print("boosting ok")
PY

jclaims train \
  --config configs/ml_manuscript.yaml \
  --feature-mart outputs/generation_runs/manuscript/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/manuscript

jclaims report \
  --experiment-dir outputs/ml_experiments/manuscript

jclaims readiness \
  --run-dir outputs/generation_runs/manuscript \
  --mode manuscript
```

The readiness command is the hard manuscript gate. It should pass only when all critical manuscript requirements are met.

## 9. Manuscript Output Checklist

After the full manuscript run, verify these files exist.

Generation and validation artifacts:

```text
outputs/generation_runs/manuscript/readiness_report.md
outputs/generation_runs/manuscript/readiness_report.json
outputs/generation_runs/manuscript/dataset_card.md
outputs/generation_runs/manuscript/dataset_card.json
outputs/generation_runs/manuscript/validation_report.csv
outputs/generation_runs/manuscript/validation_report.json
outputs/generation_runs/manuscript/validation_report_v2.csv
outputs/generation_runs/manuscript/validation_report_v2.json
outputs/generation_runs/manuscript/validation_report_v2.md
outputs/generation_runs/manuscript/reference_fidelity_report.csv
outputs/generation_runs/manuscript/privacy_report.csv
outputs/generation_runs/manuscript/privacy_validation_report.csv
outputs/generation_runs/manuscript/fraud_validation_report.csv
outputs/generation_runs/manuscript/fraud_injection_plan.csv
outputs/generation_runs/manuscript/fraud_candidate_audit.csv
outputs/generation_runs/manuscript/fraud_mutation_audit.csv
outputs/generation_runs/manuscript/dataset_manifest.json
outputs/generation_runs/manuscript/manifest.json
outputs/generation_runs/manuscript/file_hashes.json
```

Core generated tables:

```text
outputs/generation_runs/manuscript/clean/
outputs/generation_runs/manuscript/fraud_injected/
outputs/generation_runs/manuscript/fraud_injected/feature_mart_claim_level.csv
```

ML artifacts:

```text
outputs/ml_experiments/manuscript/primary_benchmark_metrics.csv
outputs/ml_experiments/manuscript/task_metrics.csv
outputs/ml_experiments/manuscript/model_comparison.csv
outputs/ml_experiments/manuscript/metrics_summary.csv
outputs/ml_experiments/manuscript/top_k_metrics.csv
outputs/ml_experiments/manuscript/provider_top_k_metrics.csv
outputs/ml_experiments/manuscript/calibration_curve.csv
outputs/ml_experiments/manuscript/calibration_metrics.csv
outputs/ml_experiments/manuscript/threshold_metrics.csv
outputs/ml_experiments/manuscript/fold_metrics.csv
outputs/ml_experiments/manuscript/nested_cv_summary.csv
outputs/ml_experiments/manuscript/inner_cv_trials.csv
outputs/ml_experiments/manuscript/ablation_metrics.csv
outputs/ml_experiments/manuscript/ablation_topk.csv
outputs/ml_experiments/manuscript/ablation_delta_vs_baseline.csv
outputs/ml_experiments/manuscript/feature_importance.csv
outputs/ml_experiments/manuscript/permutation_importance.csv
outputs/ml_experiments/manuscript/shap_summary.csv
outputs/ml_experiments/manuscript/top_suspicious_claims_explained.csv
outputs/ml_experiments/manuscript/provider_risk_explanations.csv
outputs/ml_experiments/manuscript/best_model.pkl
outputs/ml_experiments/manuscript/best_model_config.yaml
outputs/ml_experiments/manuscript/experiment_manifest.json
outputs/ml_experiments/manuscript/split_manifest.json
```

Benchmark task folders:

```text
outputs/ml_experiments/manuscript/claim_binary/
outputs/ml_experiments/manuscript/fraud_type_multiclass/
outputs/ml_experiments/manuscript/provider_level/
outputs/ml_experiments/manuscript/edge_anomaly/
outputs/ml_experiments/manuscript/heldout_fraud_type/
outputs/ml_experiments/manuscript/heldout_prefecture/
outputs/ml_experiments/manuscript/temporal_drift/
```

Figure-ready output folders:

```text
outputs/ml_experiments/manuscript/pr_curves/
outputs/ml_experiments/manuscript/roc_curves/
outputs/ml_experiments/manuscript/calibration_curves/
outputs/ml_experiments/manuscript/confusion_matrices/
outputs/ml_experiments/manuscript/feature_importance/
```

## 10. Final Output Verification Script

Run this after the manuscript pipeline:

```bash
python - <<'PY'
from pathlib import Path

required = [
    "outputs/generation_runs/manuscript/readiness_report.md",
    "outputs/generation_runs/manuscript/readiness_report.json",
    "outputs/generation_runs/manuscript/dataset_card.md",
    "outputs/generation_runs/manuscript/validation_report_v2.csv",
    "outputs/generation_runs/manuscript/validation_report_v2.md",
    "outputs/generation_runs/manuscript/reference_fidelity_report.csv",
    "outputs/generation_runs/manuscript/privacy_report.csv",
    "outputs/generation_runs/manuscript/fraud_validation_report.csv",
    "outputs/generation_runs/manuscript/fraud_mutation_audit.csv",
    "outputs/generation_runs/manuscript/fraud_injected/feature_mart_claim_level.csv",
    "outputs/ml_experiments/manuscript/primary_benchmark_metrics.csv",
    "outputs/ml_experiments/manuscript/task_metrics.csv",
    "outputs/ml_experiments/manuscript/model_comparison.csv",
    "outputs/ml_experiments/manuscript/top_k_metrics.csv",
    "outputs/ml_experiments/manuscript/calibration_curve.csv",
    "outputs/ml_experiments/manuscript/feature_importance.csv",
    "outputs/ml_experiments/manuscript/permutation_importance.csv",
    "outputs/ml_experiments/manuscript/shap_summary.csv",
    "outputs/ml_experiments/manuscript/best_model.pkl",
    "outputs/ml_experiments/manuscript/experiment_manifest.json",
]

missing = [p for p in required if not Path(p).exists()]
if missing:
    print("Missing required manuscript outputs:")
    for p in missing:
        print(f" - {p}")
    raise SystemExit(1)

print("All required manuscript outputs exist.")
PY
```

## 11. Validation Reports

The validation command writes machine-readable JSON/CSV reports and a Markdown report. It splits checks into report files where the relevant tables exist.

Common report categories:

```text
structural_validation_report
billing_validation_report
clinical_validation_report
temporal_validation_report
graph_validation_report
fraud_validation_report
statistical_validation_report
reference_fidelity_report
privacy_validation_report
```

Inspect validation status counts:

```bash
python - <<'PY'
import pandas as pd

run_dir = "outputs/generation_runs/manuscript"
report = pd.read_csv(f"{run_dir}/validation_report_v2.csv")
print(report["status"].value_counts(dropna=False))
print(report[report["status"].isin(["FAIL", "ERROR"])])
PY
```

Expected final manuscript condition:

```text
No critical FAIL or ERROR rows.
Expected fraud-signal rows may appear when fraud intentionally violates normal clinical or billing patterns.
Warnings must be reviewed and either accepted as intentional fraud signal or fixed.
```

## 12. Readiness Gate

Run:

```bash
jclaims readiness --run-dir outputs/generation_runs/manuscript --mode manuscript
```

The readiness gate should check:

```text
validation severity gates
structural failures
clinical failures
reference fidelity thresholds
external reference availability
privacy hard thresholds
fraud type coverage
fraud label and mutation reconciliation
feature leakage scanner
non-dummy model superiority over dummy baseline
required ML artifacts
benchmark task completeness
primary benchmark/proxy diagnostic separation
task split protocol documentation
```

Open:

```text
outputs/generation_runs/manuscript/readiness_report.md
```

Required final status:

```text
Overall status: PASS
```

Warnings may be acceptable only when they are documented and do not violate hard gates.

## 13. ML Benchmark Outputs

The manuscript benchmark should produce primary and diagnostic outputs separately.

Primary benchmark outputs:

```text
primary_benchmark_metrics.csv
task_metrics.csv
model_comparison.csv
top_k_metrics.csv
provider_top_k_metrics.csv
```

Diagnostics and supporting outputs:

```text
proxy_diagnostics.csv
engineering_diagnostics.csv
calibration_metrics.csv
calibration_curve.csv
threshold_metrics.csv
statistical_tests.csv
bootstrap_confidence_intervals.csv
feature_importance.csv
permutation_importance.csv
shap_summary.csv
```

The primary benchmark should not use leakage columns or label-derived text fields as model features. The feature leakage scanner must pass in the readiness report.

## 14. Recommended Manuscript Figures

The pipeline produces figure-ready CSVs and report artifacts. Use these to create final polished manuscript figures.

Recommended figure set:

```text
Figure 1: End-to-end data generation, validation, fraud injection, and ML benchmark pipeline
Figure 2: Multi-table synthetic claims schema
Figure 3: Fraud type distribution
Figure 4: Validation status summary by category and severity
Figure 5: Reference fidelity summary against external aggregate references
Figure 6: Model comparison across primary benchmark metrics
Figure 7: Precision-recall or top-k fraud recovery curve
Figure 8: Calibration curve
Figure 9: Feature importance or SHAP summary
Figure 10: Provider-risk or graph-based anomaly analysis
```

Recommended source files:

```text
dataset_card.json
validation_report_v2.csv
reference_fidelity_report.csv
fraud_labels.csv
fraud_validation_report.csv
primary_benchmark_metrics.csv
model_comparison.csv
top_k_metrics.csv
calibration_curve.csv
feature_importance.csv
permutation_importance.csv
shap_summary.csv
provider_risk_explanations.csv
top_suspicious_claims_explained.csv
```

## 15. Running Tests

Run the lightweight quality runner first:

```bash
python tests/run_quality_checks.py
```

Run the full pytest suite:

```bash
python -m pytest
```

For faster debugging, run targeted tests:

```bash
python -m pytest tests/test_cli_commands.py -q
python -m pytest tests/test_v2_artifacts.py -q
python -m pytest tests/test_repository_hygiene.py -q
```

Expected final condition:

```text
All tests pass.
```

If tests fail, do not freeze the release archive until the failing tests are resolved or explicitly documented as non-release checks.

## 16. Common Test Failures and Fixes

### Hygiene tests fail because `.venv` is inside the repository

Symptom:

```text
test_no_venv_present
test_no_repository_hygiene_artifacts_present
```

Fix:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
```

Create the virtual environment outside the repository as described in the environment section.

### Hygiene tests fail because `.DS_Store` exists

Symptom:

```text
test_no_ds_store_present
```

Fix:

```bash
find . -name ".DS_Store" -delete
```

### `__pycache__` or `.pyc` files are present

Fix:

```bash
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
find . -name "*.pyc" -delete
```

### CLI smoke test fails

Run the command with full output:

```bash
python -m pytest tests/test_cli_commands.py::test_cli_smoke_all_commands -q -s
```

Common causes:

```text
missing optional ML dependency
wrong feature-mart path
previous stale outputs
ML training exception
```

Recommended reset:

```bash
rm -rf outputs/generation_runs/tiny outputs/ml_experiments/tiny
python tests/run_quality_checks.py
python -m pytest tests/test_cli_commands.py::test_cli_smoke_all_commands -q -s
```

### ML artifact tests fail because of leakage columns or object values

Run:

```bash
python -m pytest tests/test_v2_artifacts.py::test_prepare_xy_matrix_has_no_leakage_columns_or_text_values -q -s
```

Expected behavior:

```text
feature matrix excludes label, fraud, leakage, ID-only, and free-text leakage columns
object/string/categorical values are consistently converted before model training
```

### ML training fails with read-only array errors

Run:

```bash
python -m pytest tests/test_v2_artifacts.py::test_default_ml_experiment_completes_and_writes_calibration -q -s
python -m pytest tests/test_v2_artifacts.py::test_nested_cv_threshold_ablation_explainability_and_tasks_run -q -s
```

Expected behavior:

```text
preprocessed arrays passed to estimators are writable copies
calibration, threshold, ablation, explainability, and task artifacts are written
```

## 17. Programmatic Interface

Use the package programmatically for controlled development runs:

```python
from pathlib import Path
from japan_claims_anti_fraud.pipeline import PipelineConfig, run_pipeline

run_pipeline(
    PipelineConfig(
        project_root=Path("."),
        n_patients=1_000,
        n_episodes=2_000,
        inject_fraud=True,
    )
)
```

Do not hard-code machine-specific absolute paths in documentation, examples, tests, configs, or committed scripts. Use relative paths from the repository root or configurable paths.

## 18. Regeneration Notes

Generated outputs are reproducible runtime artifacts and should not be committed unless explicitly required for a small fixture.

Safe to regenerate:

```text
outputs/generation_runs/
outputs/ml_experiments/
data/synthetic/
```

Reference files should not be overwritten by normal generation:

```text
data/dpc_sheets/
data/ndb_open_data_10/
data/*.csv
```

Before rerunning a full manuscript experiment, remove old outputs if a clean run is required:

```bash
rm -rf outputs/generation_runs/manuscript
rm -rf outputs/ml_experiments/manuscript
```

## 19. Release Packaging

Before creating a release ZIP, run:

```bash
python tests/run_quality_checks.py
python -m pytest
```

Clean local artifacts:

```bash
find . -name ".DS_Store" -delete
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
find . -name "*.pyc" -delete
rm -rf .pytest_cache
rm -rf __MACOSX
rm -rf .venv
```

Create a source-only archive from the parent directory:

```bash
cd ..
zip -r mlAntiFraudWithSynthData-source.zip mlAntiFraudWithSynthData \
  -x "mlAntiFraudWithSynthData/.git/*" \
     "mlAntiFraudWithSynthData/.venv/*" \
     "mlAntiFraudWithSynthData/.pytest_cache/*" \
     "mlAntiFraudWithSynthData/**/__pycache__/*" \
     "mlAntiFraudWithSynthData/**/*.pyc" \
     "mlAntiFraudWithSynthData/**/.DS_Store" \
     "mlAntiFraudWithSynthData/__MACOSX/*" \
     "mlAntiFraudWithSynthData/outputs/*" \
     "mlAntiFraudWithSynthData/data/synthetic/*"
```

Validate the archive by unpacking it in a temporary directory and running:

```bash
python -m pip install -e ".[dev,parquet,boosting]"
python tests/run_quality_checks.py
python -m pytest
```

## 20. Final Manuscript-Readiness Definition

The project is manuscript-ready when all of the following are true:

```text
1. Full pytest suite passes.
2. Lightweight quality runner passes.
3. Manuscript generation completes.
4. Fraud-injected dataset exists and has all enabled fraud types represented.
5. Validation report has no critical failures.
6. Readiness report status is PASS.
7. Privacy hard thresholds pass.
8. Reference fidelity reports are produced for key dimensions.
9. Feature leakage scanner passes.
10. ML benchmark artifacts are complete.
11. Non-dummy models beat the dummy baseline.
12. Primary benchmark metrics are separated from proxy diagnostics.
13. Task split protocols are documented.
14. Dataset card and manifests are generated.
15. Release ZIP contains no local artifacts, generated outputs, caches, or personal paths.
```

When all items pass, the codebase can be frozen for manuscript writing and supplementary-material preparation.
