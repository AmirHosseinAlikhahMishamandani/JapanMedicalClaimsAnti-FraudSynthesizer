import numpy as np

from japan_claims_anti_fraud.validation.clinical_plausibility import validate_clinical_plausibility


def test_every_non_dpc_claim_has_procedure(claims, claim_procedures):
    non_dpc = claims[claims["claim_type"] != "dpc"]
    assert non_dpc["claim_id"].isin(claim_procedures["claim_id"]).all()
    assert claim_procedures["claim_procedure_id"].is_unique
    assert claim_procedures["claim_id"].isin(claims["claim_id"]).all()


def test_procedure_points_are_consistent(claim_procedures):
    assert (claim_procedures["points_per_unit"] > 0).all()
    assert (claim_procedures["quantity"] > 0).all()
    expected = (claim_procedures["quantity"] * claim_procedures["points_per_unit"]).round(2)
    assert np.allclose(expected, claim_procedures["total_points"])


def test_claim_type_procedure_templates(claims, claim_procedures):
    ctx = claim_procedures.merge(claims[["claim_id", "claim_type", "care_setting"]], on="claim_id")
    consultation_claims = set(claims[claims["claim_type"] == "consultation"]["claim_id"])
    diagnostic_claims = set(claims[claims["claim_type"] == "diagnostic"]["claim_id"])

    has_consultation = set(ctx[ctx["is_consultation"] == 1]["claim_id"])
    has_test = set(ctx[ctx["is_test"] == 1]["claim_id"])

    assert consultation_claims.issubset(has_consultation)
    assert diagnostic_claims.issubset(has_test)
    assert ctx[(ctx["care_setting_x"] == "outpatient") & (ctx["procedure_category"] == "inpatient_base")].empty


def test_clean_procedure_generation_passes_clinical_compatibility(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, claim_dpc):
    report = validate_clinical_plausibility(patients, claims, claim_diagnoses, claim_procedures, claim_drugs, claim_dpc)
    rows = report[report["check"].isin(["diagnosis-procedure compatibility", "provider-specialty-procedure compatibility"])]
    assert not rows.empty
    assert set(rows["status"]) == {"PASS"}


def test_procedure_generation_records_compatibility_fallback_reason_column(claim_procedures):
    assert "compatibility_fallback_reason" in claim_procedures.columns
    assert claim_procedures["compatibility_fallback_reason"].fillna("").map(lambda value: isinstance(value, str)).all()
