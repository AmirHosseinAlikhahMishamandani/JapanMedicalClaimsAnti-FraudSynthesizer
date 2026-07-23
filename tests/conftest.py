# ruff: noqa: E402
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DATA_SENTINELS = (
    DATA_DIR / "japan_city_population_2020_ja.csv",
    DATA_DIR / "mhlw_hospital_master.csv",
    DATA_DIR / "disease_name_master.csv",
    DATA_DIR / "icd10_2019_master_bilingual_complete.csv",
    DATA_DIR / "medical_action_master.csv",
    DATA_DIR / "drug_master.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__入院.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by sex and age__外来.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__入院.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_patient_count"
    / "Medical practice — Initial_follow-up consultation fees — number of patients by prefecture__外来.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__入院.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__入院（加算）.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__外来.csv",
    DATA_DIR
    / "ndb_open_data_10"
    / "medical_procedure_billed_count"
    / "Medical procedures —Initial_follow-up consultation fees — by month__外来（加算）.csv",
    DATA_DIR / "dpc_sheets" / "01_mdc_names.csv",
    DATA_DIR / "dpc_sheets" / "02_classification_names.csv",
    DATA_DIR / "dpc_sheets" / "04_icd_mapping.csv",
    DATA_DIR / "dpc_sheets" / "11_dpc_points_table.csv",
    DATA_DIR / "dpc_sheets" / "12_conversion_table.csv",
)
REFERENCE_DATA_AVAILABLE = all(path.is_file() for path in REFERENCE_DATA_SENTINELS)
REFERENCE_DATA_SKIP_REASON = (
    "external reference assets are intentionally absent from the public tree; "
    "install the locally cleared reference bundle to run integration tests"
)


def pytest_collection_modifyitems(items) -> None:
    if REFERENCE_DATA_AVAILABLE:
        return
    skip = pytest.mark.skip(reason=REFERENCE_DATA_SKIP_REASON)
    for item in items:
        if "requires_reference_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def generated_dataset(tmp_path_factory) -> Path:
    if not REFERENCE_DATA_AVAILABLE:
        pytest.skip(REFERENCE_DATA_SKIP_REASON)

    from japan_claims_anti_fraud.pipeline import run_pipeline

    output_dir = tmp_path_factory.mktemp("synthetic")
    run_pipeline(
        n_patients=50,
        n_episodes=100,
        output_dir=output_dir,
        seed=42,
        project_root=PROJECT_ROOT,
        write_inventory=False,
    )
    return output_dir


@pytest.fixture(scope="session")
def synthetic_dir(generated_dataset) -> Path:
    return generated_dataset


@pytest.fixture(scope="session")
def patients(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(synthetic_dir / "patients.csv", dtype={"patient_id": "string"})


@pytest.fixture(scope="session")
def providers(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(synthetic_dir / "providers.csv", dtype={"provider_id": "string"})


@pytest.fixture(scope="session")
def provider_specialties(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(synthetic_dir / "provider_specialties.csv", dtype={"provider_id": "string", "specialty": "string"})


@pytest.fixture(scope="session")
def episodes(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "episodes.csv",
        dtype={"episode_id": "string", "patient_id": "string", "provider_id": "string"},
    )


@pytest.fixture(scope="session")
def claims(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "claims.csv",
        dtype={
            "claim_id": "string",
            "episode_id": "string",
            "patient_id": "string",
            "provider_id": "string",
            "primary_diagnosis_code": "string",
        },
    )


@pytest.fixture(scope="session")
def claim_diagnoses(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "claim_diagnoses.csv",
        dtype={
            "claim_diagnosis_id": "string",
            "claim_id": "string",
            "patient_id": "string",
            "provider_id": "string",
            "diagnosis_code": "string",
            "icd10_code": "string",
        },
    )


@pytest.fixture(scope="session")
def claim_procedures(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "claim_procedures.csv",
        dtype={"claim_procedure_id": "string", "claim_id": "string", "patient_id": "string", "provider_id": "string"},
    )


@pytest.fixture(scope="session")
def claim_drugs(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "claim_drugs.csv",
        dtype={"claim_drug_id": "string", "claim_id": "string", "patient_id": "string", "provider_id": "string", "drug_code": "string"},
    )


@pytest.fixture(scope="session")
def claim_dpc(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "claim_dpc.csv",
        dtype={"claim_dpc_id": "string", "claim_id": "string", "patient_id": "string", "provider_id": "string"},
    )


@pytest.fixture(scope="session")
def fraud_labels(synthetic_dir) -> pd.DataFrame:
    return pd.read_csv(
        synthetic_dir / "fraud_labels.csv",
        dtype={"fraud_label_id": "string", "claim_id": "string", "patient_id": "string", "provider_id": "string"},
    )
