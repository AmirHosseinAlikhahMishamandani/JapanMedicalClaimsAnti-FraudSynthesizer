# JDSA Major Revision — Integrated Task Map and Definition of Done

## Objective

Revise the code, experiments, manuscript evidence, and response letter for submission ID `404d6841-2545-4cd8-8142-bff6a08e3b1d` without fabricating results, without using unavailable confidential claim-level data, and without committing the manuscript or response files. The revised scientific claims must be generated from the corrected code and exact rerun artifacts.

## Non-negotiable scientific constraints

1. Do not claim access to, use of, authorization for, or validation against company claim-level data. The authors do not have authorization to use or disclose employer-held claim-level data for this study. A real-versus-synthetic performance comparison is therefore unavailable and must be acknowledged as an unresolved external-validation limitation, not simulated or implied.
2. Do not invent expert review, clinical adjudication, citations, datasets, experiments, measurements, or successful gates. If an analysis is not run, it may only be described as future work or an unavailable validation.
3. Every new external factual statement in the manuscript must be supported by a verified bibliographic reference in `references.bib`. Simulation assumptions must be labeled as assumptions rather than cited as empirical facts.
4. The final manuscript numbers, tables, captions, and response-letter claims must be populated from generated artifacts, never typed from memory.
5. Preserve the current submission snapshot. Write corrected runs to new run-ID/seed directories and create a new manuscript revision directory; never overwrite the prior run or `jdsa_manuscript_v11_final`.
6. Commit only code/configuration/test/reproducibility changes. Do not stage or commit the revised manuscript, point-by-point response, generated datasets, generated reports, figures, PDFs, experiment outputs, or release archives.

## Dependency-safe execution order

### WP0 — Preflight, provenance, and isolation

**Purpose:** prevent loss of current work and establish a reproducible starting point.

**Tasks**

- Record `git status`, branch, HEAD SHA, Python version, package versions, disk space, and available memory.
- Do not reset, clean, checkout over, or stash user work.
- If the tree is clean, create `revision/jdsa-major-revision`; if dirty, remain on the current branch and touch only files required by the revision.
- Copy `jdsa_manuscript_v11_final` to `jdsa_manuscript_v12_revision`; leave v11 unchanged.
- Create `revision_workspace/` and unique output root `outputs/revision_runs/<revision_id>/`.
- Run the existing test suite and save the baseline result before modification.

**Definition of done**

- A preflight report identifies the exact starting commit and dirty files.
- The original manuscript and existing outputs are byte-preserved.
- Baseline test results are saved.

---

### WP1 — Fraud mechanism identity, accounting, and prevalence semantics

**Addresses:** Reviewer 1 comments 1–2; confirmed audit findings on near-duplicate labels and 3% semantics.

**Code and logic tasks**

- Make the exact configured path the canonical `fraud_type`, including `duplicate_near_claim` as a distinct mechanism.
- Add a broader `fraud_family` field so both ordinary and near-duplicate mechanisms can be grouped under `duplicate_billing` when analytically useful.
- Preserve `fraud_subtype` for exact mutation behavior.
- Update validators, feature attachment, held-out-type tasks, reports, and backward-compatibility loaders.
- Replace ambiguous rate language with explicit quantities:
  - requested mutation-event target and denominator;
  - eligible candidate count;
  - planned mutation events;
  - successful mutation events;
  - unique affected clean claims;
  - inserted claims;
  - final unique labeled claims;
  - final claim-level prevalence using final claim count;
  - label-row rate;
  - mutation-event rate.
- Keep a deprecated reader for `target_fraud_rate`, but emit and document unambiguous semantics such as `target_requested_mutation_event_rate` and `allocation_basis`.
- Make fraud-plan reconciliation independent of label-row multiplicity.
- Recompute fraud amounts by comparing clean and injected tables/child rows, not solely by comparing two values written from the same mutation argument.
- Add tests for near-duplicate classification, plan-to-label reconciliation, unique-claim prevalence, inserted-claim denominator changes, multi-row mechanisms, and independently recomputed deltas.

**Required artifacts**

- `fraud_mechanism_reconciliation.csv`
- `fraud_subtype_reconciliation.csv`
- `fraud_prevalence_reconciliation.json/csv`
- requested/eligible/planned/successful/unique/final counts for every mechanism and subtype.

**Definition of done**

- Every label maps to exactly one configured mechanism, family, subtype, mutation ID, and evidence record.
- Near-duplicate labels are no longer silently counted as ordinary duplicate billing.
- Requested, planned, mutation, unique-claim, label-row, and prevalence quantities reconcile exactly.
- Table 1 can be regenerated directly from the reconciliation artifact.

---

### WP2 — Longitudinal and patient-specific clinical generation

**Addresses:** Reviewer 2 comment 1; Reviewer 1 comment 5; audit concern that procedures/drugs are template-heavy.

**Code and logic tasks**

- Introduce explicit patient/episode history state for procedure and drug assignment.
- Condition choices on primary diagnosis/ICD group, comorbidity, age, sex, care setting, specialty, episode type, previous procedures, previous drug class, chronic medication continuity, episode position, and prior utilization.
- Add controlled within-diagnosis heterogeneity rather than assigning one fixed template per broad class.
- Add persistence, switching, escalation, and discontinuation probabilities as clearly labeled simulation assumptions.
- Use existing public masters, NDB aggregates, DPC tables, and YAML compatibility rules; do not invent empirical Japanese treatment rates.
- Add assumption manifests recording every new probability, source type (`external_reference`, `derived`, or `simulation_assumption`), and rationale.
- Keep diagnosis first in the dependency order and preserve billing/clinical validation.

**Definition of done**

- Two patients with the same diagnosis/provider can receive different clinically compatible care based on history and episode context.
- Chronic medication/procedure continuity is measurable and deterministic by seed.
- All new assumptions are explicit and auditable.
- Clean-data clinical validation passes with strict age and sex checks enabled.

---

### WP3 — Provider de-linking and privacy-safe provider synthesis

**Addresses:** audit concern on one-to-one linkage to public provider rows; editor request for limitations and accurate claims.

**Code and logic tasks**

- Remove one-to-one copying of public facility rows into synthetic provider records.
- Generate provider archetypes from aggregated strata (provider type, prefecture or broader geography, bed band, specialty breadth, DPC-capability proxy, and volume band).
- Sample/jitter attributes within strata and independently sample compatible specialty sets so synthetic rows are not direct aliases of public facilities.
- Retain only the granularity needed by the benchmark; avoid exact names, IDs, addresses, coordinates, and unnecessarily identifying combinations.
- Add exact-match and nearest-neighbor linkage-risk diagnostics against the source provider master.
- Keep provider-type, bed-band, regional, specialty, and DPC-proxy fidelity metrics.

**Definition of done**

- Synthetic provider IDs/names and attribute combinations are not one-to-one source rows.
- Linkage-risk report is generated and passes a documented release threshold.
- Provider distribution fidelity remains within configured bounds or is transparently reported as a limitation.

---

### WP4 — Feature semantics, temporal leakage, and graph correctness

**Addresses:** Reviewer 1 comment 8 and confirmed audit defects.

**Code and logic tasks**

- Correct `days_since_same_procedure` to use the preceding matching procedure signature.
- Correct `days_since_same_provider` to use the preceding claim for the same patient-provider pair.
- Compute `claim_amount_zscore_by_diagnosis` from a documented diagnosis group (for example primary ICD chapter or configured peer group), not `episode_type`.
- Compute `claim_amount_zscore_by_specialty` from actual specialty peer groups, not provider type.
- Implement prior-only DPC LOS/points peer z-scores and provider prior rates; remove constant placeholder features from model input.
- Ensure all temporal/peer/graph features use only records strictly before the claim date; same-day claims must not see one another.
- Either implement the named graph metrics or rename existing heuristics with `_proxy`. Do not call a degree heuristic PageRank, betweenness, community ID, or clustering.
- Prefer lagged weekly/monthly graph snapshots using the existing graph algorithms where computationally feasible; document approximation and cadence.
- Regenerate feature-lineage descriptions from executable definitions.
- Add tests for exact values on hand-constructed timelines, same-day leakage, future leakage, constant columns, and semantic names.

**Definition of done**

- Every feature name, lineage description, formula, and manuscript interpretation agree.
- No model feature is a known constant placeholder.
- Leakage tests pass on the exact matrix used by each experiment.

---

### WP5 — Strict model-development protocol and untouched final test

**Addresses:** Reviewer 1 comments 3–4; confirmed audit finding that test data were used for model selection and thresholds.

**Code and logic tasks**

- Create chronological train, validation, and final-test periods with documented boundaries, provider grouping/guarding, and a 30-day embargo.
- Hyperparameter search and model-family selection must use only pre-test data through inner temporal folds and/or the validation period.
- Calibration must be fitted only on validation or cross-fitted pre-test predictions.
- Thresholds and top-k operating policies must be selected only on validation data.
- Freeze model, hyperparameters, calibration, tie-breaking, and threshold policy before loading final-test labels.
- Evaluate the final test exactly once and write an immutable test-evaluation manifest.
- Do not select the preferred model from final-test amount recovery.
- Use stable deterministic score tie-breaking (`score desc`, then stable row/claim key) and document it.
- Make the relationship between outer nested temporal CV and the separate final temporal holdout explicit.
- Output fold dates, row counts, positive counts, provider overlap, embargo drops, selected hyperparameters, and fold estimates.

**Definition of done**

- The experiment manifest proves no final-test labels/scores were used for selection, calibration, hyperparameter tuning, or threshold choice.
- Table 4 contains nested-CV mean/variation and a clearly separate untouched holdout result.
- All candidate model families are compared under the same selection protocol.

---

### WP6 — Correct ablation, explainability, uncertainty, and per-mechanism evaluation

**Addresses:** Reviewer 1 comments 5 and 7; audit findings on ablation metric mismatch and invalid feature attribution.

**Code and logic tasks**

- Fix the ablation objective-name mismatch. Use the actual selected objective, not silent PR-AUC fallback.
- Run ablations with the same temporal train/validation/test protocol and fixed model-selection rules as the main benchmark.
- Define normalized recovered amount as recovered injected amount divided by total injected amount in the relevant held-out population.
- Obtain transformed feature names from the preprocessing pipeline. Never resize transformed importances onto raw names.
- Report real coefficient/gain/impurity importance with correct transformed names or aggregate one-hot columns back to source features explicitly.
- Use repeated permutation importance with uncertainty.
- Do not call any artifact SHAP unless actual SHAP values are computed by the SHAP method. Otherwise rename/remove SHAP artifacts and claims.
- Local explanations must be model-derived; remove median-distance proxies from scientific interpretation.
- Report one-vs-rest metrics, recall, precision, PR-AUC, amount recovery, and top-k capture for each fraud mechanism and subtype.
- Add amount-blind and/or amount-matched challenge evaluations to quantify dependence on obvious amount signals.

**Definition of done**

- Figure 8 and its source CSV contain the stated metric under the stated temporal protocol.
- Feature-importance names map correctly to model inputs.
- No SHAP claim exists without SHAP computation.
- Per-mechanism results identify easy and difficult fraud paths.

---

### WP7 — Harder fraud challenge set and simple-generator comparator

**Addresses:** Reviewer 1 comment 5; Reviewer 2 comments 1 and 3.

**Code and logic tasks**

- Add a challenge scenario with subtler, bounded mutations: peer-range amount changes, delayed/near duplicates, diagnosis-compatible higher-cost substitutions, longitudinal overuse, coordinated provider patterns without extreme claim amounts, and hard negative controls.
- Keep these as designed challenge mechanisms, not claims of empirical fraud realism.
- Build a simple comparator generator or `marginal_shuffled` benchmark that preserves major marginals and schema size while deliberately removing longitudinal, relational, and graph dependencies.
- Apply the same fraud configuration and ML protocol to full and simple variants.
- Compare discrimination, per-mechanism metrics, top-k amount recovery, calibration, and robustness.

**Definition of done**

- The paper can quantify whether episodes, longitudinal state, clinical conditioning, and graph structure add measurable benchmark value beyond a marginal baseline.
- Strong performance is discussed as synthetic separability, not realism.

---

### WP8 — Validation evidence hierarchy and non-targeted fidelity

**Addresses:** Reviewer 1 comment 6; Reviewer 2 comment 2; audit finding that strict age checks were disabled.

**Code and logic tasks**

- Rename structural/billing/temporal/graph/fraud checks as `internal_integrity` or `software_validation`.
- Separate evidence roles in reports:
  - directly calibrated external marginals;
  - indirectly constrained/joint fidelity;
  - held-out/non-targeted fidelity;
  - internal integrity;
  - privacy/release governance.
- Run clean and injected validation separately.
- Enable strict age/sex diagnosis validation for clean data. On injected data, classify only explicitly allowed fraud-rule violations as expected signals.
- Report quantitative values, thresholds, warnings, failures, denominators, and source strength; do not use PASS-only tables.
- Add held-out/non-targeted metrics for joint age-sex-prefecture, diagnosis-procedure, diagnosis-drug, episode duration/claim count, longitudinal utilization, provider variation, continuity, month-by-procedure, DPC LOS/MDC, and other relationships not directly fit by the same target.
- Do not claim expert validation unless an actual independent expert review is conducted. A review rubric may be provided without fabricated scores.

**Definition of done**

- Table 3 is quantitative and explicitly distinguishes internal consistency from external realism evidence.
- Clean and injected reports are separately auditable.
- The limitations state which dimensions remain unvalidated against claim microdata.

---

### WP9 — Multi-seed and scenario robustness

**Addresses:** Reviewer 1 comments 2 and 7.

**Experiment tasks**

- Implement resumable orchestration for five full primary seeds, each regenerating clean data, fraud injection, feature marts, and ML evaluation. Five completed seeds are the manuscript completion gate.
- Use explicit generation and fraud seed pairs and record stage-level seeds.
- Report mean, standard deviation, range, and per-seed values for row counts, fraud composition, final prevalence, fidelity metrics, PR-AUC, ROC-AUC, precision/recall at the preselected review capacity, recovered amount, Brier score, and ECE for all leading models.
- Run fraud-rate sensitivity at 1%, 3%, and 5% on a documented basis.
- Run at least one alternative mechanism composition, including an amount-light/challenge composition.
- Keep scenario outputs isolated and resumable.

**Definition of done**

- A multi-seed summary and sensitivity analysis are generated from five completed primary runs.
- Abstract and conclusions no longer highlight one seed without variability.
- Any incomplete seed/scenario is listed as incomplete and excluded from aggregate claims; fewer than five primary seeds means the reviewer-resolution gate remains open.

---

### WP10 — Exact manuscript-specific reproducibility release and scale rationale

**Addresses:** Reviewer 1 comment 8 and the 50,000-versus-500,000 question.

**Tasks**

- Regenerate inventories, manifests, hashes, validation summaries, experiment results, and figure sources from the exact revised manuscript profile.
- Remove stale 500,000-patient/1,000,000-episode inventory artifacts from the manuscript-specific release.
- Explain that 500,000/1,000,000 is a larger/default scalability profile, not the manuscript evidence run.
- Measure and report actual runtime, peak memory where available, and output/archive size for the revised 50,000/150,000 manuscript run.
- Run a larger-scale benchmark only if actually feasible; otherwise provide clearly labeled measured scaling data or estimates derived from measured runs. Never claim a 500,000 run occurred unless it completed.
- Explain that the manuscript profile was selected to make multi-seed, multi-scenario reruns and artifact distribution computationally and storage-manageable while remaining above the predeclared ML sample minimum.
- Produce an exact dependency lock, runbook, command log, figure-generation scripts, source CSVs, hashes, and release manifest.
- Prepare a manuscript-specific release archive outside Git tracking.

**Definition of done**

- Every manuscript number traces to a file in the release manifest.
- Inventory scale matches manuscript scale exactly.
- The 50k-versus-500k explanation uses measured evidence and contains no unsupported size/runtime claim.

---

### WP11 — Manuscript revision, literature, figures, and point-by-point response

**Addresses:** Editor; all reviewer comments; Reviewer 1 minor comments.

**Manuscript tasks**

- Rewrite title/abstract/claims so `Japan-calibrated` means calibration to specified public/aggregate Japanese reference distributions and coding/billing assets, not equivalence to real microdata.
- State that fraud labels and prevalence are created by design.
- Remove or correct all old numerical results after rerun.
- Remove neutralization failures such as `reviewer-facing evidence`, `A reviewer should interpret`, and references to the review process.
- Combine redundant Tables 4 and 5 unless distinct roles are justified.
- Document exact preprocessing, encoding, model settings, calibration, split boundaries, embargo, provider grouping, tie handling, and threshold selection.
- Add nested-CV results, final holdout results, per-mechanism results, multi-seed robustness, sensitivity, simple-generator comparison, and quantitative validation/fidelity evidence.
- Expand related work using verified independent methodological literature. Repository references may document implementation but must not replace external literature.
- Correct repeated Data Availability language.
- Explain why real company claim data cannot be used: the authors lack authorization to use or disclose employer-held claim-level records for this study. State that this prevents real-versus-synthetic external performance validation and is a limitation.
- Explain the 50k/150k manuscript scale using the scale-rationale artifact and correct the stale 500k/1m inventory mismatch.
- Update every table/figure and its source CSV from the rerun. Figures must be generated by code, not manually edited.
- Add every new external claim to `references.bib` using verified bibliographic metadata.

**Response-letter tasks**

- Write `revision_response/response_to_reviewers.tex` and compile it to PDF.
- Include submission ID and manuscript title.
- Address editor, Reviewer 1 major/minor comments, and Reviewer 2 comments individually.
- Quote each comment, then provide `Response` and `Changes in manuscript/code` with exact revised section/table/figure references and line numbers.
- For the real-data comparison request, agree that it would be stronger, explain the authorization/privacy constraint, state what was done instead, and explicitly say the substitute does not establish empirical equivalence.
- For any disagreement, provide a respectful evidence-based rebuttal and disclose the remaining limitation.
- Do not claim a task is completed unless the corresponding artifact exists and passes validation.

**Definition of done**

- Revised clean manuscript PDF compiles without missing references/figures.
- Response PDF compiles and every reviewer comment has a specific, truthful answer.
- A manuscript claim-to-artifact audit finds no stale or unsupported numbers.

---

### WP12 — Final gates and code-only commit

**Tasks**

- Run unit, integration, manuscript acceptance, reproducibility, leakage, clinical, release-hygiene, and full pytest suites.
- Compile manuscript and response twice with bibliography; check unresolved references and overfull/missing figures.
- Run source-data checks for all figures and tables.
- Generate `revision_workspace/FINAL_REVISION_REPORT.md` with completed tasks, artifacts, tests, unresolved limitations, and exact commit content.
- Stage only the allowlisted code paths:
  - `src/`
  - `tests/`
  - `configs/`
  - `scripts/`
  - `benchmarks/`
  - `pyproject.toml`
  - `requirements*.txt` or lock files
- Do not use `git add -A` or `git add .`.
- Fail the commit gate if any staged path contains `jdsa_manuscript`, `revision_response`, `revision_workspace`, `outputs`, generated CSV/PDF/PNG/Parquet, or release archives.
- Commit code-only changes with a descriptive message.

**Definition of done**

- Full tests pass or documented pre-existing failures are clearly separated from new failures; no new failure is accepted.
- Revised manuscript and response are present locally but uncommitted.
- `git show --name-only --stat HEAD` contains code/config/test/reproducibility files only.
- `git status` clearly lists uncommitted manuscript/response/generated artifacts for manual submission.

## Required final deliverables

1. Code-only Git commit on the revision branch/current branch.
2. `jdsa_manuscript_v12_revision/manuscript.tex` and compiled manuscript PDF, uncommitted.
3. `revision_response/response_to_reviewers.tex` and PDF, uncommitted.
4. Corrected tables, figures, and source CSVs in the v12 manuscript directory, uncommitted.
5. Exact manuscript release bundle with hashes/manifests/configs/results, uncommitted.
6. `revision_workspace/FINAL_REVISION_REPORT.md` and a reviewer-comment-to-artifact matrix, uncommitted.
