def test_only_inpatient_dpc_claims_have_dpc_rows(claims, claim_dpc):
    expected = claims[(claims["claim_type"] == "dpc") & (claims["care_setting"] == "inpatient")]
    assert len(claim_dpc) == len(expected)
    assert claim_dpc["claim_id"].is_unique
    assert set(claim_dpc["claim_id"]) == set(expected["claim_id"])


def test_dpc_points_and_los_are_positive(claim_dpc):
    assert (claim_dpc["length_of_stay"] > 0).all()
    assert (claim_dpc["base_points"] > 0).all()
    assert (claim_dpc["total_dpc_points"] > 0).all()


def test_no_outpatient_claim_appears_in_dpc(claims, claim_dpc):
    outpatient_claims = set(claims[claims["care_setting"] == "outpatient"]["claim_id"])
    assert outpatient_claims.isdisjoint(set(claim_dpc["claim_id"]))


def test_dpc_mapping_confidence_column_exists(claim_dpc):
    assert {"dpc_mdc_compatible_flag", "dpc_mapping_source", "dpc_mapping_confidence"}.issubset(claim_dpc.columns)
    assert (claim_dpc["dpc_mdc_compatible_flag"].astype(int) == 1).all()


def test_dpc_generator_selects_mdc_compatible_with_primary_icd(claim_dpc, claim_diagnoses):
    if claim_dpc.empty:
        return
    from japan_claims_anti_fraud.validation.clinical_plausibility import _dpc_mdc_icd_compatible

    primary = claim_diagnoses[claim_diagnoses["diagnosis_role"] == "PRIMARY"][["claim_id", "icd10_code"]]
    ctx = claim_dpc.merge(primary, on="claim_id")
    assert ctx.apply(lambda row: _dpc_mdc_icd_compatible(str(row["mdc_code"]), str(row["icd10_code"])), axis=1).all()


def test_dpc_mdc_validation_detects_forced_bad_mapping(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, claim_dpc):
    if claim_dpc.empty:
        return
    from japan_claims_anti_fraud.validation.clinical_plausibility import validate_clinical_plausibility

    bad = claim_dpc.copy()
    bad["mdc_code"] = bad["mdc_code"].astype(str).str.zfill(2)
    bad.loc[bad.index[0], "mdc_code"] = "05" if str(bad.loc[bad.index[0], "mdc_code"]).zfill(2) != "05" else "06"
    bad.loc[bad.index[0], "dpc_mdc_compatible_flag"] = 0
    report = validate_clinical_plausibility(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, bad)
    row = report[report["check"] == "DPC-MDC-diagnosis compatibility"].iloc[0]
    assert row["status"] == "FAIL"
    assert row["rows_failed"] >= 1


def test_dpc_mdc_diagnosis_validation_passes_on_generated_dataset(synthetic_dir):
    import pandas as pd

    report = pd.read_csv(synthetic_dir / "validation_report_v2.csv")
    row = report[report["check"] == "DPC-MDC-diagnosis compatibility"].iloc[0]
    assert row["status"] in {"PASS", "EXPECTED_FRAUD_SIGNAL"}
    assert row["rows_failed"] == 0
