# Japan Medical Claims Anti-Fraud Synthesizer

A reproducible, Japan-calibrated synthetic medical claims generation and anti-fraud machine-learning benchmark framework.

This repository generates multi-table synthetic Japanese medical claims data for research on fraud detection, data quality validation, privacy-preserving benchmarking, and reproducible machine-learning experiments. It produces patients, providers, provider specialties, episodes, claims, diagnoses, procedures, drugs, DPC billing rows, provider-patient graph edges, controlled fraud labels, validation reports, feature marts, and multi-task ML benchmark artifacts.

The project is designed for research use, manuscript preparation, and benchmark reproducibility. It is **not** intended for clinical decision-making, payment adjudication, provider ranking in production, or patient/provider identification.

---

## Key Contributions

- **Japan-calibrated synthetic claims generation** using reference-constrained schema design and healthcare-domain rules.
- **Multi-table claims model** covering patients, providers, episodes, claims, diagnoses, procedures, drugs, DPC rows, and fraud labels.
- **Controlled fraud injection** with explicit fraud plans, mutation audits, candidate audits, and label reconciliation.
- **Validation-first pipeline** covering structural, billing, clinical, temporal, graph, fraud, statistical, fidelity, and privacy checks.
- **Leakage-aware feature engineering** for claim-level, provider-level, and graph/edge-aware anti-fraud modeling.
- **Multi-task ML benchmark suite** including claim-level fraud detection, fraud-type classification, provider-level ranking, edge anomaly detection, held-out fraud type evaluation, held-out prefecture evaluation, and temporal drift evaluation.
- **Manuscript readiness gate** that verifies validation status, privacy thresholds, fraud coverage, feature leakage checks, ML artifact completeness, split protocols, and benchmark-vs-dummy performance.

---

## Repository Layout

```text
configs/                         Run profiles for generation, fraud, validation, and ML
data/                            Reference masters, lookup tables, and rule files
docs/                            Runbook, architecture notes, inventories, and process documentation
src/japan_claims_anti_fraud/     Installable Python package
tests/                           Pytest suite and standard-library quality runner
benchmarks/                      Optional runtime benchmark scripts
scripts/                         Utility scripts
main.py                          Legacy compatibility wrapper
pyproject.toml                   Package metadata and optional dependency groups
requirements.txt                 Runtime dependencies
requirements-dev.txt             Runtime + test dependencies
```

Generated datasets and experiment outputs are written under:

```text
outputs/
data/synthetic/
```

These generated artifacts are intentionally excluded from source control.

---

## What the Pipeline Produces

A full run can create the following core tables:

```text
patients.csv / .parquet
providers.csv / .parquet
provider_specialties.csv / .parquet
episodes.csv / .parquet
claims.csv / .parquet
claim_diagnoses.csv / .parquet
claim_procedures.csv / .parquet
claim_drugs.csv / .parquet
claim_dpc.csv / .parquet
fraud_labels.csv / .parquet
provider_fraud_labels.csv / .parquet
provider_patient_edges.csv / .parquet
candidate_provider_patient_edges.csv / .parquet
```

It also writes validation, metadata, and benchmark artifacts such as:

```text
validation_report_v2.md
validation_report_v2.csv
readiness_report.md
readiness_report.json
dataset_card.md
dataset_card.json
reference_fidelity_report.csv
privacy_report.csv
fraud_validation_report.csv
fraud_mutation_audit.csv
feature_mart_claim_level.csv
primary_benchmark_metrics.csv
model_comparison.csv
task_metrics.csv
top_k_metrics.csv
calibration_curve.csv
feature_importance.csv
permutation_importance.csv
shap_summary.csv
```

---

## Installation

Use Python 3.10 or newer.

For development and testing, create the virtual environment **outside the repository** if you want repository hygiene tests to pass.

```bash
python3 -m venv ../.venvs/jclaims
source ../.venvs/jclaims/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
```

Runtime-only installation:

```bash
python -m pip install -r requirements.txt
```

Runtime plus test dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Optional extras:

```bash
python -m pip install -e ".[parquet]"      # native Parquet support through pyarrow
python -m pip install -e ".[performance]"  # optional performance checks
python -m pip install -e ".[boosting]"     # optional XGBoost, LightGBM, CatBoost models
```

For the full manuscript ML benchmark, install all relevant extras:

```bash
python -m pip install -e ".[dev,parquet,boosting]"
python -c "import xgboost, lightgbm, catboost; print('boosting backends ok')"
```

---

## Command-Line Interface

After installation, the main entry point is:

```bash
jclaims --help
```

Main commands:

```text
jclaims generate          Generate synthetic claims data
jclaims inject-fraud      Inject controlled fraud into an existing run
jclaims validate          Validate generated or fraud-injected outputs
jclaims build-features    Build feature marts for ML
jclaims train             Run ML benchmarks
jclaims report            Generate report artifacts from ML outputs
jclaims readiness         Run final manuscript/release readiness gates
```

---

## Quick Smoke Run

Use the smoke run for environment checks and fast development validation.

```bash
jclaims generate --config configs/tiny_generation.yaml

jclaims inject-fraud \
  --config configs/v2_fraud.yaml \
  --run-dir outputs/generation_runs/tiny

jclaims validate \
  --run-dir outputs/generation_runs/tiny/fraud_injected

jclaims build-features \
  --run-dir outputs/generation_runs/tiny

jclaims train \
  --config configs/ml_smoke.yaml \
  --feature-mart outputs/generation_runs/tiny/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/tiny

jclaims report \
  --experiment-dir outputs/ml_experiments/tiny
```

Expected output locations:

```text
outputs/generation_runs/tiny/
outputs/generation_runs/tiny/fraud_injected/
outputs/ml_experiments/tiny/
```

---

## Standard Run

Use the standard run for a moderate end-to-end dataset and benchmark.

```bash
jclaims generate --config configs/v2_generation.yaml

jclaims inject-fraud \
  --config configs/v2_fraud.yaml \
  --run-dir outputs/generation_runs/v2_small

jclaims validate \
  --run-dir outputs/generation_runs/v2_small/fraud_injected

jclaims build-features \
  --run-dir outputs/generation_runs/v2_small

jclaims train \
  --config configs/v2_ml.yaml \
  --feature-mart outputs/generation_runs/v2_small/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/v2_small

jclaims report \
  --experiment-dir outputs/ml_experiments/v2_small
```

---

## Manuscript Reproduction Run

Use this sequence to reproduce the full manuscript-scale artifacts.

```bash
jclaims generate \
  --config configs/manuscript_generation.yaml \
  --fraud-config configs/manuscript_fraud.yaml

jclaims build-features \
  --run-dir outputs/generation_runs/manuscript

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

The final readiness command is the hard manuscript gate. It checks that:

- high-severity validation failures are absent,
- structural failures are absent,
- clinical failures are either absent or explicitly expected fraud signals,
- key fidelity dimensions are backed by reference reports,
- privacy hard thresholds pass,
- fraud counts meet the configured plan,
- fraud labels reconcile with mutation audit rows,
- all enabled fraud types are represented,
- leakage scanning passes on the actual ML feature matrix,
- required ML artifacts exist,
- benchmark tasks are complete,
- proxy diagnostics remain separate from primary benchmark metrics,
- task split protocols and rationales are documented,
- non-dummy models beat the dummy baseline.

A successful manuscript run should produce:

```text
outputs/generation_runs/manuscript/readiness_report.md
outputs/generation_runs/manuscript/readiness_report.json
outputs/generation_runs/manuscript/dataset_card.md
outputs/generation_runs/manuscript/validation_report_v2.md
outputs/ml_experiments/manuscript/primary_benchmark_metrics.csv
outputs/ml_experiments/manuscript/model_comparison.csv
outputs/ml_experiments/manuscript/task_metrics.csv
outputs/ml_experiments/manuscript/top_k_metrics.csv
```

---

## Legacy Wrapper

`main.py` remains available for compatibility and simple smoke runs:

```bash
python main.py --patients 1000 --episodes 2000
```

The preferred interface for new work is `jclaims`.

---

## Pipeline Order

The generator is order-sensitive. Diagnoses must be created before downstream claim-detail rows because diagnoses are the clinical anchor for procedures, drugs, and DPC compatibility.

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
10. fraud labels and fraud audit artifacts
11. validation reports
12. distribution/fidelity/privacy reports
13. feature marts
14. ML experiment artifacts
15. readiness reports
```

Important invariant:

```text
Do not generate procedures, drugs, or DPC rows before diagnoses.
```

---

## Validation Coverage

The validation engine checks multiple dimensions of dataset quality and benchmark safety.

```text
Structural validation:
  primary keys, foreign keys, required columns, row-level integrity

Billing validation:
  point reconciliation, yen conversion, non-negative amounts, claim total consistency

Clinical validation:
  age-diagnosis compatibility, sex-diagnosis compatibility, diagnosis-procedure compatibility,
  diagnosis-drug compatibility, DPC-MDC-diagnosis compatibility

Temporal validation:
  claim dates inside episode windows, non-negative durations, sequence ordering,
  chronic-vs-acute duration sanity

Graph validation:
  provider-patient edge coverage, edge uniqueness, provider relationship integrity

Fraud validation:
  fraud plan reconciliation, mutation audit reconciliation, label coverage,
  fraud amount delta consistency, fraud type representation

Statistical and fidelity validation:
  distribution checks, reference-backed dimensions, internal distribution summaries

Privacy validation:
  small-cell review, hard privacy thresholds, manuscript privacy gates

ML safety validation:
  leakage scanner, split manifest checks, proxy metric separation, dummy baseline comparison
```

---

## ML Benchmark Tasks

The manuscript benchmark can include several tasks:

```text
claim_binary              Claim-level binary fraud detection
fraud_type_multiclass     Fraud-type classification
provider_level            Provider-level risk ranking
edge_anomaly              Suspicious provider-patient edge detection
heldout_fraud_type        Generalization to unseen fraud categories
heldout_prefecture        Geographic generalization across prefectures
temporal_drift            Time-based generalization / drift evaluation
```

Primary benchmark metrics are separated from proxy diagnostics to avoid overstating diagnostic or convenience metrics as main experimental results.

---

## Testing

Run the full test suite:

```bash
python -m pytest
```

Run a specific test module:

```bash
python -m pytest tests/test_v2_artifacts.py -q
```

Run the lightweight quality runner:

```bash
python tests/run_quality_checks.py
```

Expected quality-runner success:

```text
quality checks passed
```

Recent full-suite validation status for the packaged project:

```text
144 passed, 3 warnings
```

Warnings should be reviewed, but the above status is considered a passing test state.

---

## Repository Hygiene

The repository hygiene tests intentionally fail if local runtime artifacts are committed or left in the project root.

Before running final tests or creating a release ZIP, clean local artifacts:

```bash
find . -name ".DS_Store" -delete
find . -name "__pycache__" -type d -prune -exec rm -rf {} +
find . -name "*.pyc" -delete
rm -rf .pytest_cache
rm -rf __MACOSX
rm -rf .venv
```

Recommended release ZIP exclusions:

```text
.git/
.venv/
.DS_Store
__MACOSX/
__pycache__/
.pytest_cache/
*.pyc
outputs/
data/synthetic/
```

Example source-only archive:

```bash
zip -r mlAntiFraudWithSynthData-source.zip . \
  -x "*.git*" \
  -x "*.venv*" \
  -x "*__pycache__*" \
  -x "*.pytest_cache*" \
  -x "*__MACOSX*" \
  -x "*.DS_Store" \
  -x "*.pyc" \
  -x "outputs/*" \
  -x "data/synthetic/*"
```

---

## Manuscript Evidence Checklist

Before writing or submitting a manuscript, freeze the following evidence files:

```text
outputs/generation_runs/manuscript/readiness_report.md
outputs/generation_runs/manuscript/readiness_report.json
outputs/generation_runs/manuscript/dataset_card.md
outputs/generation_runs/manuscript/dataset_card.json
outputs/generation_runs/manuscript/validation_report_v2.md
outputs/generation_runs/manuscript/validation_report_v2.csv
outputs/generation_runs/manuscript/reference_fidelity_report.csv
outputs/generation_runs/manuscript/privacy_report.csv
outputs/generation_runs/manuscript/fraud_validation_report.csv
outputs/generation_runs/manuscript/fraud_mutation_audit.csv
outputs/generation_runs/manuscript/fraud_candidate_audit.csv
outputs/generation_runs/manuscript/fraud_injected/feature_mart_claim_level.csv
outputs/ml_experiments/manuscript/primary_benchmark_metrics.csv
outputs/ml_experiments/manuscript/model_comparison.csv
outputs/ml_experiments/manuscript/task_metrics.csv
outputs/ml_experiments/manuscript/top_k_metrics.csv
outputs/ml_experiments/manuscript/calibration_curve.csv
outputs/ml_experiments/manuscript/feature_importance.csv
outputs/ml_experiments/manuscript/permutation_importance.csv
outputs/ml_experiments/manuscript/shap_summary.csv
outputs/ml_experiments/manuscript/split_manifest.json
```

Recommended manuscript figures can be produced from:

```text
dataset_card.json / dataset_card.md                         Dataset scale and table counts
fraud_labels.csv                                             Fraud-type distribution
validation_report_v2.csv                                     Validation status summary
reference_fidelity_report.csv                                Reference fidelity summaries
model_comparison.csv / metrics_summary.csv                   Model comparison
top_k_metrics.csv                                            Top-k fraud recovery
calibration_curve.csv / calibration_metrics.csv              Calibration analysis
feature_importance.csv / permutation_importance.csv          Feature importance
shap_summary.csv                                             Explainability summary
provider_risk_explanations.csv                               Provider-level examples
top_suspicious_claims_explained.csv                          Claim-level examples
```

---

## Programmatic Interface

The pipeline can also be called from Python.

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

For reproducible experiments and manuscript runs, the command-line configuration files are preferred.

---

## Troubleshooting

### `jclaims` command not found

Install the package in the active environment:

```bash
python -m pip install -e ".[dev]"
```

Then check:

```bash
jclaims --help
```

### Hygiene tests fail because of `.venv`

Create the virtual environment outside the repository:

```bash
python3 -m venv ../.venvs/jclaims
source ../.venvs/jclaims/bin/activate
```

Then remove the in-repository environment:

```bash
rm -rf .venv
```

### Hygiene tests fail because of `.DS_Store`

Remove local OS metadata files:

```bash
find . -name ".DS_Store" -delete
```

### Optional boosting libraries are missing

Install the boosting extras:

```bash
python -m pip install -e ".[boosting]"
```

Verify:

```bash
python -c "import xgboost, lightgbm, catboost; print('ok')"
```

### Manuscript readiness fails on a tiny run

The manuscript readiness gate is intended for the manuscript-scale run. Tiny runs are useful for smoke testing, but they may not satisfy manuscript-level privacy, fidelity, fraud count, or benchmark completeness thresholds.

### Validation includes expected fraud signals

Some validation checks may report expected fraud signals after fraud injection. These should be interpreted separately from unexpected structural, billing, or clinical failures. The readiness gate distinguishes expected fraud signals from true blockers.

---

## Research Use and Limitations

This project generates synthetic data. It does not contain real patient records or real provider-level fraud labels. Outputs are calibrated to available aggregate references and rule-based constraints, not to confidential claim microdata.

Appropriate uses:

```text
synthetic anti-fraud ML benchmarking
data quality validation research
privacy-aware synthetic data experiments
graph/temporal fraud detection experiments
educational and reproducibility studies
```

Inappropriate uses:

```text
clinical decision-making
payment adjudication
real provider ranking
real patient or provider identification
production fraud enforcement
```

Manuscript claims should describe the dataset as:

```text
Japan-calibrated
synthetic
reference-constrained
research benchmark
controlled fraud-injection framework
```

Avoid claiming that the generated data directly represents real fraud prevalence or real provider behavior.

---

## Documentation

Additional documentation:

```text
docs/RUNBOOK.md
docs/ARCHITECTURE_AND_ML_PROCESS.md
docs/data_inventory.csv
docs/schema_inventory.csv
```

The runbook contains operational details. The architecture document describes the generation pipeline, validation design, and ML benchmarking process.
