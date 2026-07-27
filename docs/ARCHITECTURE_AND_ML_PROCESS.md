# Architecture and machine-learning process

## Purpose and evidence boundary

This project is a reproducible simulator and controlled anti-fraud benchmark.
It contains no real claim microdata, observed provider fraud labels, or evidence
that any real person or provider committed fraud. Its fraud outcomes are
programmed counterfactual mutations of synthetic claims. The software supports
method development, leakage analysis, validation engineering, and
reproducibility research; it is not a clinical, payment, enforcement, or
provider-ranking system.

Four evidence classes remain separate throughout the pipeline:

1. directly calibrated external aggregates constrain named generation margins;
2. indirectly constrained references guide other available dimensions;
3. held-out or non-targeted diagnostics test dimensions not directly optimized;
4. internal integrity and privacy-governance checks test software invariants.

Agreement with an aggregate reference is not claim-level validation. Internal
privacy checks are not a formal privacy guarantee. Synthetic benchmark
performance is not evidence of performance on real Japanese claims.

## Pipeline and dependency order

The dependency graph is intentionally one-way:

```text
rights-reviewed local references + project-authored rules
                         |
                         v
patients -> providers -> episodes -> clinical children -> clean claims
                                                        |
                                                        v
                         mutation plan -> injected claims + private row audit
                                                        |
                                                        v
                       validation + clean/injected reconciliation
                                                        |
                                                        v
                       prior-only feature mart + provenance audits
                                                        |
                                                        v
                   development selection and diagnostic challenges
                                                        |
                                                        v
                   calibration/threshold interval -> frozen policy
                                                        |
                                                        v
                     one reserved final-period evaluation
                                                        |
                                                        v
              aggregate evidence -> figures/tables -> public companion
```

Each revision scenario publishes stages atomically. A stage is first written to
an in-progress directory, validated and hashed, then moved to its final
location. Checkpoints bind the published files. Failed and partial stages are
retained as failures; they are never relabeled as complete.

## Clean-versus-injected accounting

Fraud configuration requests mutation events against the clean-claim
denominator. A request rate is not the final labeled-claim prevalence, because a
mutation can add, replace, or alter claims and some planned candidates may be
ineligible.

For every accepted mutation, amount effects are derived from the clean and
injected counterfactual totals. The pipeline independently reconciles:

- planned, attempted, accepted, skipped, and failed events;
- source, replacement, and created claim relationships;
- mechanism, family, and subtype;
- clean total, injected total, and net amount delta;
- claim labels against the non-target mutation lineage.

Reported absolute recovery is a JPY sum over recovered synthetic fraud amount.
No denominator enters that absolute endpoint. Any separately reported recovery
fraction must name its denominator and must not be called an absolute amount.

## Categorical provenance and leakage controls

Model-visible clinical categories must originate in the clean dataset or be
explicitly allowed by a committed policy. Fraud-mechanism categories are never
permitted to leak through episode or other clinical fields.

Where older, hash-valid relational tables contain mutation-specific episode
semantics, remediation restores the clean source semantics from the private
mutation lineage and clean rows before features are built. The target label is
not consulted for that restoration.

Leakage checks operate at two layers:

1. the raw feature contract rejects target, post-outcome, identifier-only, and
   policy-blocked columns and audits categorical values against clean
   provenance;
2. after preprocessing is fitted, the exact transformed feature names are
   scanned again, so one-hot expansion or name normalization cannot silently
   reintroduce a blocked proxy.

The private value-level audits remain local. The public release contains only
aggregate counts, hashes, and pass/fail evidence.

## Temporal and graph features

Historical features use strictly earlier dates. Claims sharing a service date
do not update one another's history. Rolling utilization, provider histories,
patient histories, and amount summaries therefore cannot see the current claim
or a later claim.

Graph features are derived from strictly prior provider-patient and projected
provider graphs. Calculated graph quantities include degree, edge weight,
PageRank, betweenness, clustering, component membership, and component density.
The bridge/collusion score is a heuristic and is labeled accordingly. Raw
provider and patient identifiers are excluded from predictors; overlap across
time is measured as a diagnostic rather than used for selection.

## Selection, freeze, and one-access evaluation

Within a scenario, temporal intervals have distinct roles:

1. development data support nested cross-validation, candidate comparison,
   hyperparameter selection, ablations, and challenge diagnostics;
2. a later calibration interval fits the calibrator and operational threshold;
3. the final interval remains sealed while the policy, features, model,
   calibrator, threshold, and input fingerprints are frozen;
4. an atomic ledger reservation is created before final indices or labels are
   exposed;
5. the frozen policy evaluates the final interval once.

The model-selection objective resolves exactly to absolute
`fraud_amount_recovered_at_1pct` in JPY. Missing or mismatched trial metrics
fail closed; PR AUC is not a fallback objective. PR AUC means non-interpolated
average precision from `sklearn.metrics.average_precision_score`.

A separate development-only health check requires the selected non-dummy
candidate's mean development average precision to exceed the dummy candidate
by the configured margin. That check does not use the final interval, select
the winner, or impose a directional success threshold on the final endpoint.
The final result is reported regardless of its direction.

## Historical and confirmatory evidence

The corrected historical campaign comprises five primary seeds and five
declared sensitivity/comparator scenarios. Its final periods were examined in
earlier diagnostic campaigns, so it is supporting diagnostic evidence even
though each corrected execution has its own freeze and one-access ledger.

The principal confirmation uses the separately precommitted seed-202611
scenario. It was generated after the protocol and evaluation-affecting code
were committed, used a new output root, and is not pooled into either
historical aggregate. The first candidate seed, 202610, failed closed before
calibration, freeze, or final access and is preserved but never reused. These
controls document a committed process; they are not cryptographic proof of
human blinding.

## Identity, integrity, and post-execution changes

Every execution records its Git commit, Git tree, protocol hash, input-file
hashes, stage hashes, frozen-policy hash, and final-access ledger. Historical
and confirmatory evidence must reconcile to the same immutable execution
identity where the protocol requires it.

Derived aggregation, sanitized export, release validation, tests, and public
documentation may be corrected after execution only under a separate,
fail-closed public-release identity:

- the execution commit and tree remain unchanged;
- every recorded execution input is verified against the blob at that commit;
- the public commit must be a clean descendant of the execution commit;
- the complete descendant diff must equal the sealed, non-evaluation path set;
- each changed blob's base and public SHA-256 values are recorded;
- configuration, generation, features, preprocessing, splitting, calibration,
  threshold, metric, model, and frozen-protocol changes are forbidden.

The public Git tag and packaged code identify the public commit, while evidence
manifests continue to identify the execution commit. A release that cannot
reconcile both identities fails closed.

## Resume and failure policy

Historical scenarios may resume only from complete, hash-valid checkpoints.
Uncheckpointed outputs are not overwritten. The confirmatory launcher requires
a brand-new absent output root and disables resume. An existing final-access
ledger blocks a second access even if evaluation later fails.

Derived aggregates are reproducible functions of complete scenario artifacts.
An incomplete aggregate is retained for diagnosis, then replaced only by a new
deterministic build whose manifest and inputs validate. Source scenario
artifacts, freezes, checkpoints, and ledgers are never edited to repair an
aggregate.

## Public and private artifact boundary

The aggregate-only companion may contain:

- source, configuration, tests, and verification tooling;
- corrected historical aggregate diagnostics;
- the sanitized confirmatory evidence export;
- aggregate provenance, manifests, and cryptographic hashes.

It excludes real claims, third-party reference masters with unresolved rights,
row-level synthetic data, features, labels, scores, predictions, identifiers,
fold assignments, private mutation/value audits, manuscript text, and reviewer
responses. Manuscript PDFs and portal-upload files are separately packaged for
the journal and are not public release assets.

Full regeneration requires locally acquired reference assets. Each asset needs
an exact publisher, edition, URL, retrieval date, original checksum,
transformation record, applicable terms, and redistribution decision. See
`docs/DATA_SOURCES_AND_RIGHTS.md`.

## Limitations

- There is no external validation on authorized real labeled Japanese claims.
- Programmed fraud prevalence and investigation costs are scenario assumptions.
- Aggregate agreement cannot establish realistic high-dimensional dependence.
- Repeated providers across time limit the estimand to temporal rather than
  new-provider generalization.
- Synthetic privacy and linkage diagnostics are governance controls, not
  differential privacy or proof against every re-identification attack.
- The access ledger audits software behavior; it cannot prove what a human knew.
- DPC MDC is currently modeled numerically rather than through the string
  categorical provenance path; this is disclosed semantic modeling debt, not
  evidence of an injected target proxy.
