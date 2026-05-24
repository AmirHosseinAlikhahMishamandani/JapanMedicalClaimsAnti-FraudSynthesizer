"""Training runtime benchmark."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from japan_claims_anti_fraud.ml.experiment_runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-mart", required=True)
    parser.add_argument("--output-dir", default="outputs/benchmarks/training")
    args = parser.parse_args()
    start = time.perf_counter()
    run_experiment(args.feature_mart, Path(args.output_dir))
    elapsed = time.perf_counter() - start
    output_dir = Path(args.output_dir)
    output_bytes = sum(path.stat().st_size for path in output_dir.glob("**/*") if path.is_file())
    print(
        json.dumps(
            {
                "runtime_seconds": round(elapsed, 3),
                "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3),
                "model_training_time_seconds": round(elapsed, 3),
                "output_file_bytes": int(output_bytes),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
