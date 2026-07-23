# Japan Medical Claims Anti-Fraud Synthesizer

A reproducible, reference-constrained simulator and evaluation framework for research on synthetic Japanese medical claims and controlled anti-fraud benchmarks.

This repository contains no real claim microdata and no observed provider-level fraud labels. It is not a clinical, payment, enforcement, or provider-ranking system. The v13 correction workflow is designed to make simulation assumptions, fraud accounting, temporal and target-proxy leakage controls, and evidence limits inspectable. Empirical conclusions require the generated run artifacts; those artifacts are intentionally excluded from source control.

## Scientific scope

The pipeline can generate patients, providers, specialties, episodes, claims, diagnoses, procedures, drugs, DPC rows, provider-patient edges, controlled fraud mutations, validation reports, feature marts, and machine-learning evaluation artifacts.

The project uses four distinct kinds of evidence:

| Evidence class | What it supports | What it does not support |
| --- | --- | --- |
| Directly calibrated external | Agreement with a named aggregate that directly constrains generation | Held-out validation or claim-level realism |
| Indirectly constrained external | Agreement with another available reference asset | Independence from the generator |
| Held-out/non-targeted fidelity | A diagnostic not directly targeted during generation | Equivalence to real Japanese claim microdata |
| Internal integrity / privacy governance | Software invariants, reconciliation, and release-risk checks | External clinical validity or a formal privacy guarantee |

Every manuscript claim should preserve these distinctions. “Japan-calibrated” in this project means constrained by documented aggregate references and rules; it does not mean that synthetic joint distributions or fraud prevalence have been validated against confidential Japanese claims.

## v13 scientific correction contract

The corrected workflow is built around these invariants:

- Fraud requests are counted as mutation events against the clean-claim denominator. They are not presented as final fraud prevalence.
- Fraud mechanism, family, and subtype are separate fields. `duplicate_near_claim` is a distinct mechanism rather than an alias for exact duplicate billing.
- Amount deltas are recomputed from clean and injected counterfactual claim totals and reconciled independently of the label amount.
- Historical features use strictly earlier dates. Claims on the same date do not update one another’s history.
- Graph features are derived from prior-only bipartite and projected graphs. PageRank, betweenness, clustering, connected-component identifiers, and component density are calculated graph quantities; the bridge/collusion score remains explicitly described as a heuristic.
- Fraud-mechanism-specific episode categories are never created in model-visible clinical fields. For hash-valid historical relational tables, source clinical episode semantics are restored from the non-target `fraud_mutation_audit.csv` lineage and clean source rows—not from `fraud_labels` or the evaluation target—before features are built. The private row audit and a public aggregate-only summary are hash-bound through the feature contract, freeze, final-access ledger, readiness gate, and release. Every model-visible categorical value is checked against clean-data provenance and a committed fail-closed policy; the exact fitted transformed names are scanned again after preprocessing.
- Within each corrected historical execution, the final temporal interval is isolated before candidate training. Development nested cross-validation selects the model and hyperparameters; a preceding interval fits calibration and thresholds; the frozen policy is written before one audited post-freeze access. Before that durable reservation, only aggregate date-boundary/count evidence and an identifier-set hash are written—the exact final indices, identifiers, label summaries, and development-versus-final entity-overlap audit remain sealed. Deterministic versions of the same seeded intervals were examined in earlier diagnostic campaigns, so this is run-scoped isolation, not a campaign-wide never-seen holdout.
- The corrected five-seed and ten-scenario historical campaign is diagnostic/supporting evidence because those final periods were accessed previously. A separate seed-202611 confirmatory scenario is generated only after the v13 protocol and evaluation-affecting code are committed, uses a fresh output root and a one-access ledger, and is never pooled into either historical aggregate. These controls document the committed process; they are not cryptographic proof of human blinding.
- The first v13 attempt, seed 202610, failed closed during the fitted transformed-name audit because the legitimate prior-only graph ratio `shared_patient_cluster_score` reused a canonical fraud-subtype name. It failed before calibration, policy freeze, or final-test reservation; its failed record is preserved and the seed is never reused. The graph ratio now has the neutral observable definition `max_projected_edge_weight_per_provider_degree_prior`, and the newly committed seed-202611 protocol is the only candidate for principal confirmatory evidence.
- The model-selection objective resolves exactly to `fraud_amount_recovered_at_1pct` in JPY. Missing or mismatched selection, trial, or ablation metrics raise an error; there is no PR-AUC fallback.
- PR AUC is the non-interpolated average precision returned by `sklearn.metrics.average_precision_score`. The withdrawn v12 reports used a legacy trapezoidal precision–recall integral, so those reported values are retained only as noncomparable audit fields. For the direct overall correction comparison, average precision is recomputed from both versions' calibrated score files under the common v13 definition; mechanism and ablation PR-derived deltas without equivalent score evidence remain withheld and are not attributed to leakage removal.
- The prior seed-202609 analysis and v12 release are superseded for current evidence because a fraud-created `episode_type` category entered the model matrix. They remain preserved only as transparent historical audit records.
- The primary estimand permits recurring providers across time but excludes raw entity IDs from predictors; provider and patient overlap is measured without target labels and is not used for model selection.
- Ties in claim ranking are resolved with stable claim IDs.
- Generalization challenges and feature ablations are development-only. They do not influence the corrected final evaluation within the isolated execution.
- Multi-seed summaries require five independent, complete generation-and-model runs. Model bootstrap resampling is not a substitute for generation seeds.
- Failed or partial stages are retained as auditable failures and are not silently treated as completed results.

## Scale profiles

The manuscript profile and library scalability defaults are intentionally different:

| Profile | Patients | Episodes | Purpose |
| --- | ---: | ---: | --- |
| `configs/manuscript_generation_v12.yaml` | 50,000 | 150,000 | One complete v12 manuscript scenario; repeat for five independent seeds |
| `GenerationConfig()` / `PipelineConfig()` defaults | 500,000 | 1,000,000 | Scalability-oriented constructor defaults, not the manuscript sample size and not evidence that a run completed |
| `configs/tiny_generation.yaml` | 50 | 100 | Fast command and environment smoke test |
| `configs/v2_generation.yaml` | 2,000 | 5,000 | Legacy/moderate development profile |

Do not describe the 500,000/1,000,000 defaults as the v12 experimental cohort. Do not combine the five 50,000/150,000 runs into one pseudo-cohort; retain per-seed values and report variation across independent runs.

## Repository layout

```text
configs/                         Generation, fraud, validation, and ML profiles
data/                            Locally acquired reference inputs (ignored) plus tracked project-authored rules
docs/                            Runbook, architecture notes, and inventories
src/japan_claims_anti_fraud/     Installable Python package
tests/                           Pytest suite and lightweight quality runner
benchmarks/                      Optional engineering benchmarks
scripts/                         Revision runner and release-hygiene utilities
outputs/                         Generated runs; excluded from source control
main.py                          Legacy compatibility wrapper
pyproject.toml                   Package metadata and exact dependency declarations
requirements*.txt               Exact revision environments
```

## Installation and exact revision environment

The package supports Python 3.10 or newer. The v12 revision environment used Python 3.12.12 with the exact package pins below.

```text
Python 3.12.12
pip 26.1.1
macOS 27.0, arm64
```

Runtime pins:

```text
numpy==2.2.6
pandas==2.3.3
pyarrow==23.0.1
PyYAML==6.0.3
scikit-learn==1.7.2
scipy==1.16.3
matplotlib==3.10.7
networkx==3.6
joblib==1.5.2
psutil==7.1.3
```

Optional manuscript model backends:

```text
xgboost==3.2.0
lightgbm==4.6.0
catboost==1.2.10
```

Development pins:

```text
pytest==9.0.3
hypothesis==6.152.7
```

Create the virtual environment outside the repository so hygiene checks do not inspect it:

```bash
python3.12 -m venv ../.venvs/jclaims-v12
source ../.venvs/jclaims-v12/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev,boosting]"
python -c "import numpy, pandas, sklearn, xgboost, lightgbm, catboost; print('environment imports ok')"
```

The equivalent requirements-file installation is:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install xgboost==3.2.0 lightgbm==4.6.0 catboost==1.2.10
```

## Command-line interface

The supported entry point is `jclaims`:

```text
jclaims generate          Generate a clean run and optionally inject fraud
jclaims inject-fraud      Inject fraud into an existing clean run
jclaims validate          Rebuild modular validation artifacts
jclaims build-features    Build claim, provider, patient, label, and lineage marts
jclaims train             Run the configured legacy or v12 ML protocol
jclaims report            Render plots from an ML experiment directory
jclaims readiness         Apply smoke or manuscript readiness gates
```

Use `jclaims --help` or `jclaims <command> --help` for the exact arguments.

## Fast smoke workflow

This checks command wiring; it is not a manuscript experiment:

```bash
jclaims generate \
  --config configs/tiny_generation.yaml \
  --fraud-config configs/v2_fraud.yaml

jclaims build-features \
  --run-dir outputs/generation_runs/tiny

jclaims train \
  --config configs/ml_smoke.yaml \
  --feature-mart outputs/generation_runs/tiny/fraud_injected/feature_mart_claim_level.csv \
  --output-dir outputs/ml_experiments/tiny

jclaims report \
  --experiment-dir outputs/ml_experiments/tiny

jclaims readiness \
  --run-dir outputs/generation_runs/tiny \
  --mode smoke
```

The unversioned manuscript profiles and `configs/v2_fraud.yaml`, `configs/v2_generation.yaml`, `configs/v2_ml.yaml`, and `configs/ml_smoke.yaml` remain compatibility/development profiles. They are not substitutes for the explicit v12 configs.

## Direct single-config manuscript workflow

The exact checked-in primary configs are:

- generation: `configs/manuscript_generation_v12.yaml`
- fraud: `configs/manuscript_fraud_v12.yaml`
- ML: `configs/ml_manuscript_v12.yaml`
- validation thresholds and gates: `configs/validation_config_v12.yaml`

Run the exact checked-in YAML values once as follows:

```bash
jclaims generate \
  --config configs/manuscript_generation_v12.yaml \
  --fraud-config configs/manuscript_fraud_v12.yaml

jclaims build-features \
  --run-dir outputs/revision_runs/jdsa-404d6841-v12-20260716/manual_primary

jclaims train \
  --config configs/ml_manuscript_v12.yaml \
  --feature-mart outputs/revision_runs/jdsa-404d6841-v12-20260716/manual_primary/feature_mart_claim_level.csv \
  --output-dir outputs/revision_runs/jdsa-404d6841-v12-20260716/manual_primary/model

jclaims report \
  --experiment-dir outputs/revision_runs/jdsa-404d6841-v12-20260716/manual_primary/model

jclaims readiness \
  --run-dir outputs/revision_runs/jdsa-404d6841-v12-20260716/manual_primary \
  --mode manuscript
```

Treat a nonzero exit from any command as a failed stage. The readiness gate is necessary but does not convert synthetic evaluation into real-world validation. This direct sequence uses the literal seeds in each YAML. The canonical isolated multi-seed runner overrides stage seeds from each scenario specification; use that runner, described below, for manuscript-level variability claims.

## Fraud accounting and prevalence

`target_fraud_rate` is retained as a compatibility alias. Its v12 meaning is the requested mutation-event rate, not the final share of fraudulent claims.

The intended quantities are:

```text
requested mutation-event rate
    = requested mutation events / clean claim count

realized mutation-event success rate
    = successful mutation events / attempted mutation events

final unique labeled-claim prevalence
    = unique labeled claim IDs / final claim count after inserted claims

label-row rate
    = fraud label rows / final claim count

provider-level prevalence
    = affected provider IDs / final provider count
```

These values can differ because eligibility limits cause shortfalls, some mechanisms insert claims, and the configured minimum total/per-mechanism counts can dominate a small requested rate. `fraud_injection_plan.csv` is the authority for the actual requested and planned counts used in a run.

The corrected fraud outputs include:

```text
fraud_injection_plan.csv
fraud_labels.csv
fraud_mutation_audit.csv
fraud_candidate_audit.csv
fraud_mechanism_reconciliation.csv
fraud_subtype_reconciliation.csv
fraud_counterfactual_delta_audit.csv
fraud_prevalence_reconciliation.json
```

Labels and audit rows carry `schema_version`, `fraud_mechanism`, `fraud_family`, `fraud_subtype`, mutation/event IDs, source-claim lineage for insertions, affected-entity fields, the request unit, clean and injected totals, independently recomputed deltas, and reconciliation status. Manuscript results must report requested counts, eligible and planned counts, attempts, successful events, failed events, inserted claims, unique affected claims/patients/providers, and delta reconciliation by mechanism and subtype.

Sensitivity profiles are explicit:

```text
configs/revision_fraud_rate_01.yaml          1% requested event-rate scenario
configs/manuscript_fraud_v12.yaml            3% corrected primary scenario
configs/revision_fraud_rate_05.yaml          5% requested event-rate scenario
configs/revision_fraud_challenge.yaml        harder, weighted composition scenario
configs/revision_fraud_legacy_compatible.yaml legacy-compatible diagnostic
```

The harder scenario changes both composition and bounded mutation difficulty. It must be evaluated as a separate scenario, not pooled into the primary result.

## Clinical generation, provider de-linking, and validation

Diagnoses remain the clinical anchor; procedures, drugs, and DPC rows must be generated after diagnoses. Procedure and drug assignments now record patient-history context, compatible continuation/switching/discontinuation decisions, heterogeneity context, and legitimate hard-negative flags. The relevant probabilities are simulation assumptions, not estimated Japanese treatment rates. The generator APIs can write JSON assumption manifests when an `assumption_manifest_path` is supplied.

Provider generation defaults to aggregate-archetype resampling with independent attribute donors, bounded bed-count perturbation, city/specialty resampling, synthetic IDs, and synthetic names. `provider_linkage_diagnostics.csv` measures exact source-signature matches and nearest-source distance. The manuscript privacy gate requires both exact-match count and exact-match rate to be zero. This is still a release-risk diagnostic, not a proof of anonymity.

Validation is quantitative and keeps evidence roles explicit:

- strict age/diagnosis and sex/diagnosis rules;
- diagnosis/procedure, diagnosis/drug, provider-specialty/procedure, and DPC compatibility;
- structural, billing, temporal, graph, and fraud reconciliation;
- named-reference fidelity metrics with numerator, denominator, source, evidence class, targeting status, threshold, and interpretation;
- patient small-cell/k-anonymity diagnostics and provider source-linkage diagnostics.

Expected violations are only reclassified as injected fraud signals when an explicit fraud policy and matching label evidence justify them. Internal validation passing does not establish external realism.

## Leakage-safe feature and graph contract

`feature_mart_claim_level.csv` is accompanied by `feature_lineage.csv`. The lineage identifies exact source columns, formulas, time windows, same-day policy, missing-value behavior, aliases, and prior-only status.

For history-dependent features:

- only rows with `claim_date < current claim_date` contribute;
- all claims on the same date see the same pre-day history;
- patient/provider recurrence is grouped on the named entity or event, not inferred from an unrelated prior claim;
- peer statistics use documented specialty/diagnosis/DPC peer groups and prior observations;
- constant and deprecated placeholder columns are excluded from model features;
- label, post-outcome, raw identifier, free-text leakage, and prohibited future-derived columns are blocked by the leakage scanner.

Graph features use the prior patient-provider bipartite graph and lagged projected-provider snapshots. `suspicious_bridge_score_prior` / `provider_collusion_score` is a documented heuristic based on graph quantities; it is not represented as a learned collusion label or a standard graph centrality.

## Frozen temporal ML protocol

`configs/ml_manuscript_v12.yaml` selects `protocol_version: v12_frozen_temporal`. The protocol performs these stages in order:

1. Reserve the latest 20% of unique claim dates as the sealed final interval.
2. Leave a 30-day embargo before the final interval.
3. Reserve the preceding calibration interval and leave another 30-day embargo before it.
4. Run nested blocked temporal cross-validation only within the development partition.
5. Select the model family and hyperparameters from development metrics only.
6. Fit Platt calibration and all candidate operational thresholds on the calibration interval.
7. Serialize the model, calibrator, feature list, selected parameters, thresholds, code hashes, split hashes, and comparator specification into `frozen_policy.json` and related frozen artifacts.
8. Open the final-test vault once and evaluate the frozen selected model plus the predeclared frozen simple comparator and amount-blind diagnostic; no candidate selection occurs on this interval.

The checked-in manuscript config uses `provider_guard_mode: identity_feature_exclusion` and leaves `cv.group_col` blank. This estimates future claims from the observed mix of recurring and new providers. Raw claim, patient, provider, episode, and mutation identifiers are excluded from model predictors; the frozen feature artifact records the guard result. Provider and patient overlap counts/fractions are computed without target labels and never used for model selection. Before final-access reservation, `split_manifest.json` records development-only overlap plus a `SEALED` final-overlap status; only after durable reservation does `entity_overlap_audit.csv` record full development-versus-final overlap. This primary protocol is not provider-disjoint. The optional `drop_overlap` mode is rejected for this confirmatory design because excluding recurring providers would require transductive access to sealed final identities.

Model candidates in the checked-in manuscript profile are DummyClassifier, LogisticRegression, RandomForest, ExtraTrees, HistGradientBoosting, IsolationForest, XGBoost, LightGBM, and CatBoost. With `optional_model_policy: fail`, a missing configured backend fails the manuscript run rather than silently changing the comparison set.

Key v12 ML artifacts include:

```text
split_manifest.json
fold_assignment.csv
entity_overlap_audit.csv
fold_metrics.csv
inner_cv_trials.csv
outer_fold_predictions.csv
nested_cv_summary.csv
model_comparison.csv                         development nested-CV comparison
frozen_policy.json
frozen_model.pkl
frozen_calibrator.pkl
frozen_feature_list.json
final_test_access.json
final_test_partition_evidence.json
metrics_summary.csv                          selected model, final interval
top_k_metrics.csv
calibration_metrics.csv
calibration_curve.csv
threshold_metrics.csv
bootstrap_confidence_intervals.csv
per_mechanism_metrics.csv
amount_blind_metrics.csv
amount_matched_metrics.csv
ablation_metrics.csv
permutation_importance.csv
selected_claim_explanations.csv
provider_risk_explanations.csv
statistical_tests.csv
```

`model_comparison.csv` is a development estimate. `metrics_summary.csv` contains the single selected model’s final-interval evaluation. Candidate models are not ranked on the final interval.

## Comparators and development challenges

The frozen protocol includes a label-free `AuditableRuleComparator`. Its thresholds are estimated from development features without target labels; the score is the unweighted fraction of declared high-utilization rules triggered. The frozen rule specification and final comparison are written separately from the ML model.

It also runs two predeclared development-only challenges:

- unseen fraud types on a later development fold, when class support is sufficient;
- a deterministic covariate-shift stress test with declared feature scaling and missingness.

Skipped challenge rows retain a specific reason; they are not imputed as successful results.

The generator comparator starts from a valid clean synthetic run and permutes episode-provider assignments inside exact episode-type, care-setting, and specialty strata. It preserves clinical child rows and within-stratum provider volume while weakening longitudinal patient-provider and projected-graph structure:

```python
from japan_claims_anti_fraud.comparators import build_marginal_generator_baseline

build_marginal_generator_baseline(
    "outputs/generation_runs/manuscript/clean",
    "outputs/generation_runs/manuscript_marginal_clean",
    seed=202604,
)
```

The comparator function alone does not inject fraud or train models. The `marginal_comparator_seed_202604` scenario in the revision runner applies the same corrected fraud configuration, feature builder, frozen ML protocol, report path, and readiness criteria after constructing the comparator. It requires a complete `primary_seed_202604` scenario as its clean source.

## Independent seeds, sensitivity runs, and aggregation

`japan_claims_anti_fraud.experiments.revision_orchestrator` provides atomic stage publication, SHA-256 checkpoints, resume validation, failure retention, isolated scenario directories, and a free-disk guard. `primary_seed_scenarios()` declares five 50,000-patient/150,000-episode scenarios with seeds 202604–202608. `sensitivity_scenarios()` declares the 1%, 5%, and harder-composition scenarios. `confirmatory_scenario()` separately declares seed 202611 as precommitted confirmatory evidence; it is never added to either historical aggregate.

The executable revision runner wires generation, feature construction, frozen modeling, report rendering, and manuscript readiness into those APIs. It runs the five primary seeds, 1% and 5% rate sensitivities, the harder composition, the legacy-compatible diagnostic, and the clinically stratified provider-permutation comparator by default. Legacy API and scenario names containing `marginal` are retained for execution provenance; the comparator is not an independently sampled marginal generator:

```bash
python scripts/run_revision_experiments.py \
  --output-root outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723 \
  --reuse-generation-root outputs/revision_runs/jdsa-404d6841-v12-20260720-r12
```

The v13 correction command verifies every declared historical generation-stage hash, clone-copies only those relational generation artifacts, and rebuilds features, categorical provenance, model selection, calibration, thresholds, diagnostic final evaluation, reporting, readiness, and aggregates. It does not reuse any historical feature or model artifact. Resume is enabled by default and validates hashes before reusing a completed corrected stage. To run or resume one named scenario only:

```bash
python scripts/run_revision_experiments.py \
  --output-root outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723 \
  --scenario primary_seed_202604 \
  --reuse-generation-root outputs/revision_runs/jdsa-404d6841-v12-20260720-r12
```

Available scenario IDs are written to `orchestration_plan.json`. Use `--no-resume` only with a new output root; the orchestrator refuses to overwrite existing uncheckpointed stage outputs. The runner records that the 500,000/1,000,000 constructor-default scale is not run by this script.

The confirmatory scenario is opt-in and fail-closed. Its protocol fixes the scenario, inputs, endpoints, temporal selection/calibration/threshold rules, one-access policy, failure policy, and non-pooling rule before execution. The launcher requires the scenario to be the sole selection, requires a brand-new absent output root, checks prior scenario manifests for the master seed, and records a clean-commit pre-access attestation before generation:

```bash
python scripts/run_revision_experiments.py \
  --output-root outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724 \
  --scenario confirmatory_seed_202611 \
  --no-resume
```

Do not inspect that root until the scenario command completes. The model-stage vault atomically reserves the final interval only after development selection, calibration, threshold fitting, and policy freeze. The ledger audits model-code access; it is not represented as cryptographic proof of human blinding. Export only aggregate evidence with `scripts/export_confirmatory_evidence.py` after completion.

The checked-in runner requires at least 25 GiB free before generation, 10 GiB before feature construction and modeling, and 1 GiB before report/readiness stages. These are pre-stage safety floors, not estimates of actual disk use.

After all five primary scenarios report `COMPLETE`, the runner automatically invokes the fail-closed five-seed aggregator and writes `aggregate_primary/`. After all ten corrected historical scenarios report `COMPLETE`, the reuse workflow also writes `aggregate_corrected_historical/`, including an old-versus-corrected leakage audit. If primary scenarios were produced through another driver and `aggregate_primary/` does not yet exist, invoke the same aggregation once with:

```python
from japan_claims_anti_fraud.experiments.aggregate_revision import aggregate_primary_seed_results

root = "outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723"
scenario_dirs = [f"{root}/primary_seed_{seed}" for seed in range(202604, 202609)]
aggregate_primary_seed_results(scenario_dirs, f"{root}/aggregate_primary")
```

The aggregator writes per-seed values, mean, sample standard deviation, minimum, maximum, median, per-mechanism summaries, exclusions, and hashes. It raises instead of publishing a `COMPLETE` manifest when a required seed, readiness pass, final-test access record, or input artifact is missing.

## Executable v13 reporting, QA, and package workflow

Run this sequence only after the corrected historical campaign and the isolated seed-202611 confirmatory run both report `COMPLETE`. The paths below are the canonical v13 layout; change the dated run roots together if a new immutable run ID is declared. The complete-asset assembler requires a new, absent `jdsa_manuscript_v13_final/` directory and refuses accidental overwrite.

```bash
V13_HISTORICAL_ROOT=outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723
V13_CONFIRMATORY_ROOT=outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724
V13_CONFIRMATORY_EXPORT="$V13_CONFIRMATORY_ROOT/confirmatory_public_evidence"
V13_HISTORICAL_ASSETS=revision_work/v13/corrected_historical_assets
V13_HISTORICAL_MANIFEST="$V13_HISTORICAL_ROOT/manuscript_assets/manuscript_asset_manifest.json"
V13_OVERLAY_ASSETS=revision_work/v13/v13_overlay_assets
V13_MANUSCRIPT_DIR=jdsa_manuscript_v13_final
V13_COMPLETE_MANIFEST="$V13_MANUSCRIPT_DIR/v13_complete_asset_manifest.json"
V13_RESPONSE_DIR=revision_response_v13
V13_QA_DIR=revision_work/v13_submission_qa
V13_TEST_EVIDENCE="$V13_QA_DIR/v13_submission_test_evidence.json"
V13_PROVENANCE_POLICY=revision_work/v13_provenance_policy.json
V13_PUBLISHED_RELEASE_SPEC=revision_work/v13_published_release_spec.json
V13_VISUAL_ATTESTATION=revision_work/v13_visual_inspection_attestation.json
V13_PACKAGE_SPEC=revision_work/v13_submission_package_spec.json
V13_SUBMISSION_DIR=submission_ready_v13
V13_BUILD_RECEIPT="${V13_SUBMISSION_DIR}_BUILD_RECEIPT.json"
```

Export only the manifest-bound aggregate confirmatory evidence:

```bash
python scripts/export_confirmatory_evidence.py \
  --output-root "$V13_CONFIRMATORY_ROOT" \
  --destination "$V13_CONFIRMATORY_EXPORT"
```

Regenerate the corrected historical 8-figure/8-table base, then generate the v13 confirmatory and corrected-explainability overlay:

```bash
python scripts/generate_v12_manuscript_assets.py \
  --project-root . \
  --output-root "$V13_HISTORICAL_ROOT" \
  --manuscript-dir "$V13_HISTORICAL_ASSETS" \
  --manifest-path "$V13_HISTORICAL_MANIFEST" \
  --allow-incomplete-supporting-evidence

python scripts/generate_v13_manuscript_assets.py \
  --project-root . \
  --historical-aggregate-dir "$V13_HISTORICAL_ROOT/aggregate_corrected_historical" \
  --primary-diagnostic-scenario-dir "$V13_HISTORICAL_ROOT/primary_seed_202604" \
  --confirmatory-evidence-dir "$V13_CONFIRMATORY_EXPORT" \
  --confirmatory-scenario-dir "$V13_CONFIRMATORY_ROOT/confirmatory_seed_202611" \
  --output-dir "$V13_OVERLAY_ASSETS"
```

Assemble the exact canonical Figure 1–8 and Table 1–8 set. This step retains corrected historical Figures 1, 3, and 6 and Tables 1, 2, 3, 6, and 7; it overlays confirmatory or corrected Figure 2, 4, 5, 7, and 8 and Table 4, 5, and 8. It rejects missing provenance, non-reproducible plotting entry points, and stale revision semantics anywhere in the staged output.

```bash
python scripts/assemble_v13_complete_manuscript_assets.py \
  --project-root . \
  --historical-run-root "$V13_HISTORICAL_ROOT" \
  --historical-asset-dir "$V13_HISTORICAL_ASSETS" \
  --historical-manifest "$V13_HISTORICAL_MANIFEST" \
  --v13-overlay-dir "$V13_OVERLAY_ASSETS" \
  --output-dir "$V13_MANUSCRIPT_DIR"

python - "$V13_COMPLETE_MANIFEST" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
assert manifest["validation_status"] == "PASS"
assert manifest["figure_ids"] == [
    "Fig1_pipeline_flow",
    "Fig2_model_comparison",
    "Fig3_top1pct_amount",
    "Fig4_feature_importance",
    "Fig5_permutation_importance",
    "Fig6_topk_recovery_curve",
    "Fig7_calibration_curve",
    "Fig8_ablation",
]
assert manifest["table_ids"] == [
    "Table1_fraud_accounting",
    "Table2_scale_runtime_multiseed",
    "Table3_quantitative_validation",
    "Table4_temporal_model_evaluation",
    "Table5_operational_thresholds",
    "Table6_mechanism_challenge",
    "Table7_sensitivity_comparator",
    "Table8_temporal_ablation",
]
assert set(manifest["regeneration_map"]) == {
    *manifest["figure_ids"],
    *manifest["table_ids"],
}
PY
```

After the clean manuscript, marked manuscript, reviewer response, provenance policy, published-release specification, and exact page-hash visual attestation exist, collect the fixed test profile and run prepackage QA:

```bash
python scripts/validate_v13_submission.py \
  --project-root . \
  --manuscript-dir "$V13_MANUSCRIPT_DIR" \
  --response-dir "$V13_RESPONSE_DIR" \
  --output-dir "$V13_QA_DIR" \
  --collect-test-evidence

python scripts/validate_v13_submission.py \
  --project-root . \
  --manuscript-dir "$V13_MANUSCRIPT_DIR" \
  --response-dir "$V13_RESPONSE_DIR" \
  --asset-root "$V13_MANUSCRIPT_DIR" \
  --asset-manifest "$V13_COMPLETE_MANIFEST" \
  --test-evidence "$V13_TEST_EVIDENCE" \
  --provenance-policy "$V13_PROVENANCE_POLICY" \
  --release-spec "$V13_PUBLISHED_RELEASE_SPEC" \
  --visual-attestation "$V13_VISUAL_ATTESTATION" \
  --output-dir "$V13_QA_DIR"
```

The visual attestation must be created from inspection of every exact rendered page hash; the validator does not infer human visual inspection. Build and independently verify the deterministic journal package only after prepackage QA reports `PASS`:

```bash
python scripts/build_v13_submission_package.py build \
  --spec "$V13_PACKAGE_SPEC" \
  --output-dir "$V13_SUBMISSION_DIR"

python scripts/build_v13_submission_package.py verify \
  --output-dir "$V13_SUBMISSION_DIR"
```

Finally, bind post-package QA to the installed eight-file package and its canonical sibling double-build receipt:

```bash
python scripts/validate_v13_submission.py \
  --project-root . \
  --submission-dir "$V13_SUBMISSION_DIR" \
  --build-receipt "$V13_BUILD_RECEIPT" \
  --output-dir "$V13_QA_DIR" \
  --verify-package
```

Every command is fail-closed. A nonzero exit stops the workflow; do not package or upload around a failed export, asset, visual-inspection, provenance, release, build, or post-package gate.

## Testing and quality checks

Run the complete suite:

```bash
python -m pytest
```

The public tree intentionally excludes redistribution-unresolved reference
masters. In a clean checkout, pytest reports the source-only suite and marks
reference-dependent integration tests as `requires_reference_data` skips.
After a locally acquired reference bundle has been provenance- and
rights-cleared and restored under `data/`, the same command runs all 420 tests.
See [Data sources and rights](docs/DATA_SOURCES_AND_RIGHTS.md).

Run the revision-focused tests:

```bash
python -m pytest -q tests/test_v12_*.py tests/test_v13_*.py
```

Run the standard-library quality runner:

```bash
python tests/run_quality_checks.py
```

Test counts are deliberately not hard-coded here. Use the JUnit/test output from the exact revision environment as the authority.

## Manuscript and release evidence

Before reporting a result, retain at least:

- generation/fraud/ML configs and random seeds;
- environment and dependency versions;
- input and output SHA-256 hashes;
- performance and resource reports;
- validation, fidelity, privacy, and readiness reports;
- fraud plan, label/audit reconciliation, and prevalence JSON;
- feature lineage and the exact frozen feature list;
- split/fold assignments, nested-CV trials, frozen policy, and final-access audit;
- per-seed values, exclusions, and aggregate summaries.

Generated artifacts belong under `outputs/` or an isolated revision-run directory and should not be committed as source. A manuscript table or figure must be traceable to a named artifact and scenario ID.

## Public-safe release workflow

`build_revision_release` accepts an explicit allowlist, refuses overwrite, publishes through a staging directory, hashes released files, filters common runtime artifacts, and validates ZIP paths. Never allowlist the repository root or a broad raw output directory. The manuscript and reviewer response are journal-portal artifacts and must not be placed in the public code/evidence archive.

The submission companion uses a stricter positive allowlist for code, public-safe documentation, historical aggregate diagnostics, sanitized provenance, and the independently validated confirmatory export:

The designated v13 evidence tag is
[`jdsa-404d6841-v13-confirmatory-202611-20260724`](https://github.com/AmirHosseinAlikhahMishamandani/JapanMedicalClaimsAnti-FraudSynthesizer/releases/tag/jdsa-404d6841-v13-confirmatory-202611-20260724).
Publication is complete only after that public asset and its receipt verify; the
preserved v12 release is superseded for current manuscript evidence.

```bash
python scripts/build_submission_release.py \
  --historical-output-root outputs/revision_runs/jdsa-404d6841-v13-corrected-historical-20260723 \
  --confirmatory-output-root outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724 \
  --confirmatory-evidence-dir outputs/revision_runs/jdsa-404d6841-v13-confirmatory-202611-20260724/confirmatory_public_evidence \
  --release-dir revision_release/jdsa-404d6841-v13-confirmatory-202611-20260724 \
  --release-zip revision_release/jdsa-404d6841-v13-confirmatory-202611-20260724.zip \
  --release-id jdsa-404d6841-v13-confirmatory-202611-20260724
```

That builder rejects unexpected files in the confirmatory export and excludes manuscript/article text, the reviewer response, row-level synthetic data, scores, predictions, fold assignments, identifiers, real claims, and rights-unresolved third-party reference tables.

Validate the aggregate-only archive and its adjacent receipt with:

```bash
python scripts/check_release_zip.py revision_release/jdsa-404d6841-v13-confirmatory-202611-20260724.zip \
  --aggregate-only \
  --receipt revision_release/jdsa-404d6841-v13-confirmatory-202611-20260724.zip.receipt.json \
  --require-double-build
```

```python
from pathlib import Path
from japan_claims_anti_fraud.release_builder import (
    ReleaseItem,
    build_revision_release,
    validate_release_archive,
)

items = [
    ReleaseItem(Path("README.md"), "code/README.md"),
    ReleaseItem(Path("LICENSE"), "code/LICENSE"),
    ReleaseItem(Path("pyproject.toml"), "code/pyproject.toml"),
    ReleaseItem(Path("requirements.txt"), "code/requirements.txt"),
    ReleaseItem(Path("requirements-dev.txt"), "code/requirements-dev.txt"),
    ReleaseItem(Path("src"), "code/src"),
    ReleaseItem(Path("configs"), "code/configs"),
    ReleaseItem(Path("scripts"), "code/scripts"),
    ReleaseItem(Path("tests"), "code/tests"),
]

manifest = build_revision_release(
    "revision_release/jclaims-v12",
    "revision_release/jclaims-v12.zip",
    items,
    release_id="jclaims-v12",
    metadata={"real_claim_microdata_included": False},
)
validate_release_archive("revision_release/jclaims-v12.zip")
```

Apply the independent embedded-archive hygiene check as a second control when no external receipt is being created:

```bash
python scripts/check_release_zip.py revision_release/jclaims-v12.zip --archive-only
```

Automated filename/path checks do not inspect scientific validity, licensing, secrets, or confidential content. A human must review the allowlist and final archive contents before public release.

The conservative builder rejects `data/`, `outputs/`, and core generated patient/claim-table filenames. The example is therefore a code/config/test package, not a standalone data bundle. Reproduction starts from the recorded code commit and may obtain only public reference assets whose exact source, version, acquisition terms, and redistribution rights have been cleared, with recorded checksums verified locally. [Data sources and rights](docs/DATA_SOURCES_AND_RIGHTS.md) records the present gaps; acquisition and redistribution remain blocked where those fields are unresolved. Reference masters or selected aggregate result tables require a separately reviewed release policy, provenance/licensing check, and safe destination names.

## Repository hygiene

The hygiene tests reject `.DS_Store`, `__MACOSX`, in-repository virtual environments, Python bytecode/caches, profiling outputs, and other runtime artifacts. Inspect before testing or packaging:

```bash
find . \( -name '.DS_Store' -o -name '__MACOSX' -o -name '__pycache__' -o -name '*.pyc' \) -print
git status --short
```

Do not commit `outputs/`, `data/synthetic/`, local revision workspaces, compiled manuscript auxiliaries, or generated release archives unless a release policy explicitly calls for a reviewed artifact.

## Limitations and prohibited uses

- No authorized real labeled Japanese claims are available in this repository. Real-data discrimination, calibration, transportability, and workflow utility remain unvalidated.
- Injected labels represent programmed counterfactual mutations, not observed fraud or legal determinations.
- Aggregate-reference agreement does not establish realistic high-dimensional dependencies.
- Directly targeted reference dimensions are calibration evidence, not held-out validation.
- Small-cell, k-anonymity, and source-linkage diagnostics are governance checks, not differential privacy or a guarantee against re-identification.
- Provider de-linking and the clinically stratified provider-permutation comparator reduce specified source/relational linkages but cannot prove the absence of every linkage attack.
- Operational threshold costs are declared scenario assumptions, not measured investigation costs.
- A single seed, a smoke run, or a successful unit test cannot support multi-seed manuscript claims.

Appropriate uses include synthetic benchmark development, software validation, controlled fraud-injection experiments, leakage research, and reproducibility education. Prohibited uses include clinical decision-making, payment adjudication, real provider or patient identification, real provider ranking, and production fraud enforcement.

## Legacy wrapper and documentation

`main.py` remains a compatibility wrapper:

```bash
python main.py --patients 1000 --episodes 2000
```

Use `jclaims` plus checked-in configs for auditable experiments. Additional operational documentation is available in `docs/RUNBOOK.md`, `docs/ARCHITECTURE_AND_ML_PROCESS.md`, `docs/DATA_SOURCES_AND_RIGHTS.md`, `docs/data_inventory.csv`, and `docs/schema_inventory.csv`. The two checked-in inventories describe repository reference inputs only; they intentionally exclude generated tables. Exact clean and injected manuscript-run counts and hashes are recorded in each scenario's `clean_row_inventory.json` and `injected_row_inventory.json`. The executable config, run-bound manifests, reconciliation artifacts, and frozen-policy evidence are authoritative for manuscript results.
