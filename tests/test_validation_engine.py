import json

import pandas as pd


def test_validation_report_passes(synthetic_dir):
    report = pd.read_csv(synthetic_dir / "validation_report.csv")
    assert not report.empty
    assert set(report["status"]) == {"PASS"}


def test_manifest_and_distribution_outputs_exist(synthetic_dir):
    distribution = pd.read_csv(synthetic_dir / "distribution_summary.csv")
    with open(synthetic_dir / "dataset_manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)

    assert manifest["validation_status"] == "PASS"
    assert manifest["validation_checks"] > 0
    assert not distribution.empty
    assert "claim_diagnoses" in set(distribution["dimension"].astype(str))


def test_claim_totals_equal_detail_sums(synthetic_dir):
    claims = pd.read_csv(synthetic_dir / "fraud_injected" / "claims.csv", dtype={"claim_id": "string"}, usecols=["claim_id", "total_points"])
    procedures = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_procedures.csv", dtype={"claim_id": "string"}, usecols=["claim_id", "total_points"])
    drugs = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_drugs.csv", dtype={"claim_id": "string"}, usecols=["claim_id", "total_points"])
    dpc = pd.read_csv(synthetic_dir / "fraud_injected" / "claim_dpc.csv", dtype={"claim_id": "string"}, usecols=["claim_id", "total_dpc_points"])
    detail_points = (
        procedures.groupby("claim_id")["total_points"].sum()
        .add(drugs.groupby("claim_id")["total_points"].sum(), fill_value=0)
        .add(dpc.groupby("claim_id")["total_dpc_points"].sum(), fill_value=0)
    )
    expected = claims["claim_id"].map(detail_points).fillna(0).round(2)
    assert (expected == claims["total_points"].round(2)).all()
