"""Temporal validation helpers."""

from __future__ import annotations

import pandas as pd


def validate_temporal_consistency(claims: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def add(check: str, passed: bool, rows_failed: int, severity: str = "critical") -> None:
        rows.append(
            {
                "family": "temporal",
                "check": check,
                "status": "PASS" if passed else "FAIL",
                "severity": severity,
                "severity_category": severity,
                "rows_failed": int(rows_failed),
            }
        )

    episode_dates = episodes[["episode_id", "episode_start_date", "episode_end_date"]].copy()
    episode_dates["episode_start_date"] = pd.to_datetime(episode_dates["episode_start_date"], errors="coerce")
    episode_dates["episode_end_date"] = pd.to_datetime(episode_dates["episode_end_date"], errors="coerce")
    joined = claims[["claim_id", "episode_id", "claim_date"]].merge(episode_dates, on="episode_id", how="left")
    joined["claim_date"] = pd.to_datetime(joined["claim_date"], errors="coerce")
    bad = joined["claim_date"].isna() | (joined["claim_date"] < joined["episode_start_date"]) | (joined["claim_date"] > joined["episode_end_date"])
    add("claim dates inside episode", not bad.any(), int(bad.sum()))
    episode_bad = episode_dates["episode_start_date"].isna() | episode_dates["episode_end_date"].isna() | (episode_dates["episode_start_date"] > episode_dates["episode_end_date"])
    add("episode_start_date <= episode_end_date", not episode_bad.any(), int(episode_bad.sum()))
    if {"episode_id", "claim_sequence_in_episode", "claim_date"}.issubset(claims.columns):
        ordered = claims.copy()
        ordered["claim_date"] = pd.to_datetime(ordered["claim_date"], errors="coerce")
        ordered["_sequence"] = pd.to_numeric(ordered["claim_sequence_in_episode"], errors="coerce")
        bad_sequence = 0
        for _, group in ordered.sort_values(["episode_id", "claim_date", "_sequence"]).groupby("episode_id"):
            seq = group["_sequence"].dropna().to_numpy()
            if len(seq) and (pd.Series(seq).diff().dropna() < 0).any():
                bad_sequence += 1
        add("claim_sequence_in_episode monotonic", bad_sequence == 0, bad_sequence, "high")
    if {"duration_days", "episode_type"}.issubset(episodes.columns):
        duration = pd.to_numeric(episodes["duration_days"], errors="coerce")
        negative = int((duration < 0).sum())
        add("no negative episode duration", negative == 0, negative)
        chronic = episodes["episode_type"].astype(str).str.contains("chronic", case=False, na=False)
        acute = episodes["episode_type"].astype(str).str.contains("acute", case=False, na=False)
        if chronic.any() and acute.any():
            plausible = float(duration[chronic].median()) >= float(duration[acute].median())
            add("chronic episode duration at least acute median", plausible, 0 if plausible else int(chronic.sum()), "medium")
    return pd.DataFrame(rows)
