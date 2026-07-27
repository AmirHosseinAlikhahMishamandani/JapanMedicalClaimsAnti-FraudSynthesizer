# Runbook

This document explains how to install, run, validate, test, and package the Japan Medical Claims Anti-Fraud Synthesizer. It is written to be portable across developer machines and CI environments. Run all commands from the repository root unless a command explicitly says otherwise.

## 1. Repository Layout

```text
configs/                         Run profiles for generation, fraud injection, validation, and ML
data/                            Ignored local references plus tracked project-authored rules
docs/                            Architecture notes, inventories, and runbook
src/japan_claims_anti_fraud/     Installable Python package
tests/                           Pytest suite and lightweight quality runner
benchmarks/                      Optional benchmark scripts
outputs/                         Generated run artifacts; should not be committed
```

Generated datasets, model outputs, validation reports, caches, and local
environments are runtime artifacts. Keep them out of version control. Local
reference masters are not distributable by default; acquire and use them only
under the source, rights, transformation, and checksum controls in
[`DATA_SOURCES_AND_RIGHTS.md`](DATA_SOURCES_AND_RIGHTS.md).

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

## 8. Canonical v13 historical and confirmatory runs

The unversioned single-run commands formerly shown here are development-only.
They are not the v13 evidence workflow. The canonical corrected historical
campaign reuses only hash-verified generation-stage relations from the
superseded campaign and rebuilds features, models, reports, readiness evidence,
and aggregates:

```bash
python scripts/run_revision_experiments.py \
  --output-root outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723 \
  --reuse-generation-root outputs/revision_runs/jdsa-404d6841-v12-20260720-r12
```

Historical resume is permitted only through complete, hash-valid checkpoints.
To run or resume one declared historical scenario, add `--scenario
<scenario-id>` and keep the same two roots.

The seed-202611 confirmation is opt-in, non-pooled, and must use a brand-new
absent output root:

```bash
python scripts/run_revision_experiments.py \
  --output-root outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724 \
  --scenario confirmatory_seed_202611 \
  --no-resume
```

Do not inspect the confirmatory root until the process exits. The final-period
ledger is atomically reserved after development selection, calibration,
threshold fitting, and policy freeze. An existing ledger blocks a second
access, including after a failed evaluation.

## 9. Required v13 evidence

Each complete scenario must contain five complete, hash-bound stages:
`generate`, `features`, `model`, `report`, and `readiness`. The authoritative
records include:

- the scenario manifest, completion record, and stage checkpoints;
- clean and injected dataset manifests and validation reports;
- fraud plan, mutation audit, and clean/injected amount reconciliation;
- raw and fitted feature-contract and categorical-provenance audits;
- split manifest, nested-CV trials, frozen policy, and final-access ledger;
- final metrics, calibration, threshold, top-k, challenge, and ablation outputs;
- a readiness report whose overall status is `PASS`.

The five primary scenarios must produce a `COMPLETE` five-seed aggregate with
five included and zero excluded seeds. The corrected historical aggregate must
contain all ten declared historical scenarios and must explicitly exclude the
confirmatory scenario. The confirmatory evidence export is aggregate-only and
must validate against its source manifest and hashes.

## 10. v13 asset, document, and package workflow

Use the exact workflow in
[`README.md`](../README.md#executable-v13-reporting-qa-and-package-workflow).
It is the single operational authority for:

- exporting sanitized confirmatory evidence;
- generating the historical and v13 overlay assets;
- assembling the canonical eight figures and eight tables;
- collecting test evidence and visual-attestation page hashes;
- building and checking the public aggregate-only release;
- constructing and independently verifying the eight-file journal package.

Every command is fail-closed. Do not bypass a failed export, asset,
provenance, visual, public-release, package, or post-package verification gate.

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

## 12. Readiness and endpoint interpretation

Scenario readiness checks validation severity, structural and clinical
integrity, reference-fidelity evidence, privacy governance, fraud accounting,
raw and fitted-matrix leakage, required artifacts, split documentation, and the
one-access ledger. Required scenario status is `PASS`; every warning must be
classified and must not violate a hard gate.

The selected model is chosen on the development objective
`fraud_amount_recovered_at_1pct` in absolute JPY. A separate development-only
pipeline-health check requires its mean development average precision to
exceed the dummy candidate by the configured margin. That check neither uses
the final period nor supplies a final-period success threshold. The frozen
final result is reported regardless of direction.

Submission readiness is a separate 51-item contract implemented by
`scripts/validate_v13_submission.py`. The generated definition-of-done report,
not a manually maintained checklist in this runbook, is authoritative.

## 13. ML benchmark outputs

Primary and diagnostic outputs remain separate. Primary reporting uses
non-interpolated average precision, ROC AUC, Brier score, calibration error,
frozen-threshold performance, and top-budget absolute JPY recovery. Challenge,
ablation, amount-blind, amount-matched, and comparator results are supporting
diagnostics.

No raw identifier, target, label-derived string, post-outcome field, or
fraud-created category may enter the fitted matrix. Both the raw feature
contract and exact fitted transformed-name audit must pass.

## 14. Canonical manuscript assets

The v13 asset contract contains exactly eight figures and eight tables:

```text
Figure 1  Pipeline flow
Figure 2  Model comparison
Figure 3  Top-1% amount recovery
Figure 4  Feature importance
Figure 5  Permutation importance
Figure 6  Top-k recovery curve
Figure 7  Calibration curve
Figure 8  Temporal ablation

Table 1   Fraud accounting
Table 2   Scale, runtime, and multi-seed results
Table 3   Quantitative validation
Table 4   Temporal model evaluation
Table 5   Operational thresholds
Table 6   Mechanism challenges
Table 7   Sensitivity and comparator results
Table 8   Temporal ablation
```

All numerical content is generated from manifest-bound artifacts. The complete
asset manifest must report `PASS`, list these exact identifiers, and map every
asset to a reproducible plotting or table-generation entry point.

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

The public checkout excludes rights-unresolved reference masters. When the
sentinels in `tests/conftest.py` are absent, collected
`requires_reference_data` tests are skipped and source-only tests still run. A
rights-cleared local reference bundle may enable those tests after its
provenance and checksums are verified. Report collected, passed, skipped, and
failed counts from the exact JUnit/test log; do not hard-code totals or infer a
clean-checkout result from a provisioned run.

If a required test fails, do not freeze or publish the release.

## 16. Common Test Failures and Fixes

### Hygiene tests fail because `.venv` is inside the repository

Symptom:

```text
test_no_venv_present
test_no_repository_hygiene_artifacts_present
```

Fix:

```bash
deactivate || true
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

Generated outputs are runtime artifacts and are not committed as source.
Historical scenarios may resume only from complete checkpoints whose hashes
validate. Never remove or replace a scenario's frozen policy, final-access
ledger, checkpoint, or failure record to force a rerun.

The confirmatory scenario has stricter semantics: use a new absent output root,
`--no-resume`, and the one precommitted seed. A failed confirmatory seed is
preserved and never reused. Do not copy, rename, or clear an existing root to
make it appear new.

Derived asset directories also have explicit overwrite rules. In particular,
`assemble_v13_complete_manuscript_assets.py` requires the final manuscript
directory to be absent. Choose a new path instead of deleting a reviewed
artifact set.

Normal generation must never overwrite local reference families under
`data/dpc_sheets/`, `data/ndb_open_data_10/`, or the ignored master CSVs.

## 19. Release Packaging

Do not create the public companion with a generic `zip` command. Build it only
through the positive allowlist and identity checks in
`scripts/build_submission_release.py`, then validate the adjacent double-build
receipt:

```bash
python scripts/build_submission_release.py \
  --historical-output-root outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723 \
  --confirmatory-output-root outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724 \
  --confirmatory-evidence-dir outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724/confirmatory_public_evidence \
  --release-dir revision_release/jdsa-404d6841-v13-confirmatory-202611-20260727-r5 \
  --release-zip revision_release/jdsa-404d6841-v13-confirmatory-202611-20260727-r5.zip \
  --release-id jdsa-404d6841-v13-confirmatory-202611-20260727-r5 \
  --protocol-commit 12ab002eb45c2f4951742c3edf7bdc09243effb4

python scripts/check_release_zip.py \
  revision_release/jdsa-404d6841-v13-confirmatory-202611-20260727-r5.zip \
  --aggregate-only \
  --receipt revision_release/jdsa-404d6841-v13-confirmatory-202611-20260727-r5.zip.receipt.json \
  --require-double-build
```

The public GitHub release contains exactly that ZIP and its receipt. Manuscript
and response files are journal-portal artifacts, not public release assets.
Build the separate eight-file submission directory only with
`scripts/build_v13_submission_package.py`, and run its `verify` command plus
post-package `scripts/validate_v13_submission.py --verify-package`.

## 20. Final Manuscript-Readiness Definition

The canonical definition of done contains 51 machine-checked requirements and
is evaluated by `scripts/validate_v13_submission.py`. Do not duplicate or
shorten that contract in prose. A final `GO` requires:

- complete and reconciled historical and confirmatory evidence;
- exact eight-figure/eight-table asset closure;
- clean, marked, and reviewer-response PDFs that compile from their sources;
- page-by-page visual inspection with exact rendered-page hashes;
- a live, independently verified two-asset public companion and a supersession
  record for v12;
- passing clean-checkout and provisioned test evidence;
- a passing eight-file package build, independent verification, and
  post-package definition-of-done report.

Any unmet hard gate is a `NO-GO` and must be reported explicitly rather than
worked around.
