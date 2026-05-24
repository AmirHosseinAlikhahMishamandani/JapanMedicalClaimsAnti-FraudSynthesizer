from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from japan_claims_anti_fraud.pipeline import PipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Japan medical claims anti-fraud synthetic data pipeline end to end."
    )
    parser.add_argument("--patients", type=int, default=500_000, help="Number of synthetic patients to generate.")
    parser.add_argument("--episodes", type=int, default=1_000_000, help="Number of synthetic episodes to generate.")
    parser.add_argument("--no-fraud", action="store_true", help="Skip fraud injection and validate the clean dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        PipelineConfig(
            project_root=PROJECT_ROOT,
            n_patients=args.patients,
            n_episodes=args.episodes,
            inject_fraud=not args.no_fraud,
        )
    )


if __name__ == "__main__":
    main()
