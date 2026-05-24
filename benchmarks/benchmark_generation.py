"""Generation runtime benchmark."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from japan_claims_anti_fraud.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", type=int, default=2_000)
    parser.add_argument("--episodes", type=int, default=5_000)
    parser.add_argument("--output-dir", default="outputs/benchmarks/generation")
    args = parser.parse_args()
    start = time.perf_counter()
    run_pipeline(n_patients=args.patients, n_episodes=args.episodes, output_dir=Path(args.output_dir), inject_fraud=False, write_inventory=False)
    elapsed = time.perf_counter() - start
    output_dir = Path(args.output_dir)
    bytes_written = sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
    print(json.dumps({
        "runtime_seconds": round(elapsed, 3),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3),
        "patients": args.patients,
        "episodes": args.episodes,
        "rows_per_second": round((args.patients + args.episodes) / max(elapsed, 1e-9), 3),
        "output_file_bytes": bytes_written,
    }))


if __name__ == "__main__":
    main()
