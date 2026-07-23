"""Command line interface for the V2 benchmark framework."""

from __future__ import annotations

import argparse
from pathlib import Path

from japan_claims_anti_fraud.config import FraudConfig, GenerationConfig, MLConfig
from japan_claims_anti_fraud.features.feature_mart_builder import FeatureMartBuilder
from japan_claims_anti_fraud.fraud import FraudInjectionEngine
from japan_claims_anti_fraud.ml.experiment_runner import run_experiment
from japan_claims_anti_fraud.pipeline import (
    _enrich_v2_tables,
    _fraud_injection_config_from_v2,
    _generate_provider_patient_edges,
    _output_file_hashes,
    _write_json,
    _write_parquet_artifacts,
    run_pipeline_from_generation_config,
)
from japan_claims_anti_fraud.generators.validation_engine import ValidationEngine
from japan_claims_anti_fraud.reporting.plots import write_experiment_report_pngs
from japan_claims_anti_fraud.validation.validation_report import build_validation_report
from japan_claims_anti_fraud.validation.readiness import build_readiness_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jclaims")
    sub = parser.add_subparsers(dest="command", required=True)

    p_generate = sub.add_parser("generate")
    p_generate.add_argument("--config", required=True)
    p_generate.add_argument("--project-root", default=Path.cwd())
    p_generate.add_argument("--fraud-config", default=None, help="Optional fraud config to inject during generation.")

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--run-dir", required=True)

    p_inject = sub.add_parser("inject-fraud")
    p_inject.add_argument("--config", required=True)
    p_inject.add_argument("--run-dir", default=None)

    p_features = sub.add_parser("build-features")
    p_features.add_argument("--run-dir", required=True)
    p_features.add_argument("--output-dir", default=None)

    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--feature-mart", default=None)
    p_train.add_argument("--output-dir", default="outputs/ml_experiments/exp_cli")

    p_report = sub.add_parser("report")
    p_report.add_argument("--experiment-dir", required=True)

    p_readiness = sub.add_parser("readiness")
    p_readiness.add_argument("--run-dir", required=True)
    p_readiness.add_argument("--mode", default="smoke", choices=["smoke", "manuscript"])

    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            config = GenerationConfig.from_yaml(args.config)
            fraud_config = FraudConfig.from_yaml(args.fraud_config) if args.fraud_config else None
            run_pipeline_from_generation_config(
                config,
                project_root=args.project_root,
                fraud_config=fraud_config,
                inject_fraud=False if fraud_config is None else None,
                write_inventory=False,
            )
        elif args.command == "validate":
            requested = Path(args.run_dir)
            target = requested / "fraud_injected" if (requested / "fraud_injected").is_dir() else requested
            build_validation_report(target, requested / "validation_report_v2.json")
        elif args.command == "inject-fraud":
            config = FraudConfig.from_yaml(args.config)
            run_dir = Path(args.run_dir) if args.run_dir else Path("data/synthetic")
            n_claims = sum(1 for _ in open(run_dir / "claims.csv", "rb")) - 1
            FraudInjectionEngine(run_dir, config=_fraud_injection_config_from_v2(config, n_claims)).generate()
            target = run_dir / "fraud_injected"
            _enrich_v2_tables(target)
            _generate_provider_patient_edges(target)
            ValidationEngine(run_dir, target_dir=target, output_dir=run_dir).generate()
            build_validation_report(target, run_dir / "validation_report_v2.json")
            _write_parquet_artifacts(run_dir, target)
            _write_json(run_dir / "file_hashes.json", _output_file_hashes(run_dir, artifact_files=False))
            _write_json(run_dir / "file_hashes_data.json", _output_file_hashes(run_dir, artifact_files=False))
            _write_json(run_dir / "file_hashes_artifacts.json", _output_file_hashes(run_dir, artifact_files=True))
        elif args.command == "build-features":
            FeatureMartBuilder(args.run_dir, output_dir=args.output_dir).build()
        elif args.command == "train":
            config = MLConfig.from_yaml(args.config)
            feature_mart = Path(args.feature_mart) if args.feature_mart else _resolve_feature_mart()
            run_experiment(feature_mart, args.output_dir, config)
        elif args.command == "report":
            exp_dir = Path(args.experiment_dir)
            written = write_experiment_report_pngs(exp_dir)
            if not written:
                raise RuntimeError(f"No report plots were written for {exp_dir}")
        elif args.command == "readiness":
            report = build_readiness_report(args.run_dir, mode=args.mode)
            if report.get("readiness_status") != "PASS":
                raise RuntimeError("readiness gate failed")
    except Exception as exc:
        parser.exit(status=1, message=f"jclaims {args.command} failed: {exc}\n")
    return 0


def _resolve_feature_mart() -> Path:
    candidates = [
        Path("feature_mart_claim_level.csv"),
        Path("data/synthetic/fraud_injected/feature_mart_claim_level.csv"),
        Path("data/synthetic/feature_mart_claim_level.csv"),
    ]
    candidates.extend(sorted(Path("outputs/generation_runs").glob("**/feature_mart_claim_level.csv")))
    existing = [path for path in candidates if path.exists()]
    if not existing:
        raise FileNotFoundError("No feature_mart_claim_level.csv found; pass --feature-mart or run build-features first.")
    return max(existing, key=lambda path: path.stat().st_mtime)


if __name__ == "__main__":
    raise SystemExit(main())
