import pandas as pd

from japan_claims_anti_fraud.generators.claim_generator import ClaimGenerator


def test_claims_expand_episode_expected_counts(claims, episodes):
    assert len(claims) == int(pd.to_numeric(episodes["expected_claim_count"]).sum())
    assert claims["claim_id"].is_unique
    assert claims["episode_id"].isin(episodes["episode_id"]).all()


def test_claims_referential_and_temporal_integrity(claims, episodes, patients, providers):
    assert claims["patient_id"].isin(patients["patient_id"]).all()
    assert claims["provider_id"].isin(providers["provider_id"]).all()

    episode_dates = episodes[["episode_id", "episode_start_date", "episode_end_date"]].copy()
    episode_dates["episode_start_date"] = pd.to_datetime(episode_dates["episode_start_date"])
    episode_dates["episode_end_date"] = pd.to_datetime(episode_dates["episode_end_date"])
    ctx = claims[["episode_id", "claim_date", "claim_month", "claim_year"]].merge(episode_dates, on="episode_id")
    claim_dates = pd.to_datetime(ctx["claim_date"])

    assert ((claim_dates >= ctx["episode_start_date"]) & (claim_dates <= ctx["episode_end_date"])).all()
    assert (pd.to_numeric(ctx["claim_month"]) == claim_dates.dt.month).all()
    assert (pd.to_numeric(ctx["claim_year"]) == claim_dates.dt.year).all()


def test_claim_types_and_care_settings_are_valid(claims):
    assert set(claims["care_setting"]).issubset({"outpatient", "inpatient"})
    assert set(claims["claim_type"]).issubset(
        {"consultation", "followup", "diagnostic", "emergency", "dpc", "inpatient_fee_for_service"}
    )


def test_claim_age_matches_claim_year_and_patient_birth_year(claims, patients):
    ctx = claims[["patient_id", "claim_year", "patient_age_at_claim"]].merge(
        patients[["patient_id", "birth_year"]],
        on="patient_id",
        how="left",
        validate="many_to_one",
    )
    expected = pd.to_numeric(ctx["claim_year"]) - pd.to_numeric(ctx["birth_year"])

    assert pd.to_numeric(ctx["patient_age_at_claim"]).equals(expected)


def test_claim_age_advances_across_calendar_year_boundary():
    ages = ClaimGenerator._calendar_year_age_at_claim(
        pd.Series(["2024-12-31", "2025-01-01"]),
        pd.Series([1960, 1960]),
    )

    assert ages.tolist() == [64, 65]
