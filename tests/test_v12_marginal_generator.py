import json

import pandas as pd

from japan_claims_anti_fraud.comparators import build_marginal_generator_baseline


def test_marginal_generator_preserves_compatible_stratum_marginals(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "P3", "P4"],
            "prefecture": ["A", "A", "B", "B"],
        }
    ).to_csv(source / "patients.csv", index=False)
    pd.DataFrame(
        {
            "provider_id": ["V1", "V2"],
            "prefecture": ["A", "B"],
            "city": ["a", "b"],
            "capacity_score": [1.0, 1.0],
        }
    ).to_csv(source / "providers.csv", index=False)
    pd.DataFrame(
        {
            "provider_id": ["V1", "V2"],
            "specialty": ["internal_medicine", "internal_medicine"],
        }
    ).to_csv(source / "provider_specialties.csv", index=False)
    episodes = pd.DataFrame(
        {
            "episode_id": ["E1", "E2", "E3", "E4"],
            "patient_id": ["P1", "P2", "P3", "P4"],
            "provider_id": ["V1", "V1", "V2", "V2"],
            "episode_type": ["chronic_followup"] * 4,
            "care_setting": ["outpatient"] * 4,
            "selected_specialty": ["internal_medicine"] * 4,
            "prefecture": ["A", "A", "B", "B"],
            "city": ["a", "a", "b", "b"],
        }
    )
    episodes.to_csv(source / "episodes.csv", index=False)
    pd.DataFrame(
        {
            "claim_id": ["C1", "C2", "C3", "C4"],
            "episode_id": ["E1", "E2", "E3", "E4"],
            "patient_id": ["P1", "P2", "P3", "P4"],
            "provider_id": ["V1", "V1", "V2", "V2"],
            "claim_date": ["2024-01-01"] * 4,
            "total_points": [10, 20, 30, 40],
            "prefecture": ["A", "A", "B", "B"],
            "city": ["a", "a", "b", "b"],
        }
    ).to_csv(source / "claims.csv", index=False)
    for name, id_column in [
        ("claim_diagnoses.csv", "claim_diagnosis_id"),
        ("claim_procedures.csv", "claim_procedure_id"),
        ("claim_drugs.csv", "claim_drug_id"),
        ("claim_dpc.csv", "claim_dpc_id"),
    ]:
        pd.DataFrame(
            {
                id_column: [f"{name}-1", f"{name}-2", f"{name}-3", f"{name}-4"],
                "claim_id": ["C1", "C2", "C3", "C4"],
                "provider_id": ["V1", "V1", "V2", "V2"],
                "clinical_value": [1, 2, 3, 4],
            }
        ).to_csv(source / name, index=False)
    for name in [
        "provider_linkage_manifest.json",
        "procedure_simulation_assumptions.json",
        "drug_simulation_assumptions.json",
    ]:
        (source / name).write_text(json.dumps({"artifact": name}), encoding="utf-8")

    output = tmp_path / "baseline"
    manifest = build_marginal_generator_baseline(source, output, seed=9)
    revised_episodes = pd.read_csv(output / "episodes.csv")
    revised_claims = pd.read_csv(output / "claims.csv")

    assert manifest["within_stratum_provider_marginals_equal"] is True
    assert manifest["changed_episode_provider_assignments"] > 0
    assert revised_episodes["provider_id"].value_counts().to_dict() == episodes["provider_id"].value_counts().to_dict()
    expected = revised_episodes.set_index("episode_id")["provider_id"]
    assert revised_claims.set_index("episode_id")["provider_id"].to_dict() == expected.to_dict()
    provider_by_claim = revised_claims.set_index("claim_id")["provider_id"]
    for name in ["claim_diagnoses.csv", "claim_procedures.csv", "claim_drugs.csv", "claim_dpc.csv"]:
        child = pd.read_csv(output / name).set_index("claim_id")
        assert child["provider_id"].to_dict() == provider_by_claim.to_dict()
        assert child["clinical_value"].tolist() == [1, 2, 3, 4]
    for name in [
        "provider_linkage_manifest.json",
        "procedure_simulation_assumptions.json",
        "drug_simulation_assumptions.json",
    ]:
        assert json.loads((output / name).read_text(encoding="utf-8"))["artifact"] == name
