from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from japan_claims_anti_fraud.config.serialization import SerializableConfig


TEST_PROFILES: dict[str, dict[str, object]] = {
    "tiny": {"n_patients": 50, "n_episodes": 100},
    "small": {"n_patients": 300, "n_episodes": 700},
    "medium": {"n_patients": 2_000, "n_episodes": 5_000},
    "tiny_test": {
        "n_patients": 30,
        "n_episodes": 60,
        "fast_test_mode": True,
        "max_providers": 100,
        "max_actions": 500,
        "max_drugs": 500,
        "write_parquet": False,
    },
    "small_test": {
        "n_patients": 300,
        "n_episodes": 700,
        "fast_test_mode": True,
        "write_parquet": True,
    },
    "medium_smoke": {
        "n_patients": 2_000,
        "n_episodes": 5_000,
        "fast_test_mode": False,
        "write_parquet": True,
    },
    "manuscript_ml": {
        "n_patients": 100_000,
        "n_episodes": 250_000,
        "fast_test_mode": False,
        "write_parquet": True,
    },
}


@dataclass(frozen=True)
class GenerationConfig(SerializableConfig):
    """Top-level clean synthetic generation settings."""

    n_patients: int = 500_000
    n_episodes: int = 1_000_000
    start_date: str = "2024-04-01"
    end_date: str = "2025-03-31"
    seed: int = 42
    inpatient_ratio: float = 0.055
    dpc_claim_ratio: float = 0.045
    drug_claim_ratio: float = 0.65
    output_dir: Path = Path("data/synthetic")
    fast_test_mode: bool = False
    max_providers: int | None = None
    max_actions: int | None = None
    max_drugs: int | None = None
    write_parquet: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.n_patients <= 0:
            raise ValueError("n_patients must be a positive integer.")
        if self.n_episodes <= 0:
            raise ValueError("n_episodes must be a positive integer.")
        for name in ("inpatient_ratio", "dpc_claim_ratio", "drug_claim_ratio"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        for name in ("max_providers", "max_actions", "max_drugs"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer when provided.")
        if _parse_date(self.start_date) > _parse_date(self.end_date):
            raise ValueError("start_date must be on or before end_date.")

    @classmethod
    def for_profile(cls, profile: str, **overrides):
        """Create a config from one of the supported test/runtime profiles."""

        if profile not in TEST_PROFILES:
            raise ValueError(f"Unknown generation profile: {profile!r}")
        data = {**TEST_PROFILES[profile], **overrides}
        return cls(**data)


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date: {value!r}") from exc
