"""Provider-patient graph validation."""

from __future__ import annotations

import pandas as pd


def validate_graph_edges(edges: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = set(map(tuple, edges[["patient_id", "provider_id"]].astype(str).to_numpy())) if not edges.empty else set()
    claim_pairs = set(map(tuple, claims[["patient_id", "provider_id"]].astype(str).to_numpy())) if not claims.empty else set()
    missing = claim_pairs - pairs
    rows.append({"family": "graph", "check": "every claim has provider-patient edge", "status": "PASS" if not missing else "FAIL", "severity": "high", "severity_category": "high", "rows_failed": len(missing)})
    dup = int(edges.duplicated(["patient_id", "provider_id"]).sum()) if not edges.empty else 0
    rows.append({"family": "graph", "check": "edges unique by patient-provider", "status": "PASS" if dup == 0 else "FAIL", "severity": "medium", "severity_category": "medium", "rows_failed": dup})
    return pd.DataFrame(rows)
