"""Feature mart runtime benchmark."""

from __future__ import annotations

import argparse
import json
import resource
import time

from japan_claims_anti_fraud.features.feature_mart_builder import FeatureMartBuilder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    marts = FeatureMartBuilder(args.run_dir).build()
    elapsed = time.perf_counter() - start
    print(json.dumps({
        "runtime_seconds": round(elapsed, 3),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3),
        "claim_rows": len(marts["claim"]),
        "rows_per_second": round(len(marts["claim"]) / max(elapsed, 1e-9), 3),
    }))


if __name__ == "__main__":
    main()
