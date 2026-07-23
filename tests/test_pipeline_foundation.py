from pathlib import Path

import pandas as pd
import pytest

from japan_claims_anti_fraud.pipeline import run_pipeline, write_data_inventory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TABLES = {
    "patients.csv",
    "providers.csv",
    "provider_specialties.csv",
    "episodes.csv",
    "claims.csv",
    "claim_diagnoses.csv",
    "claim_procedures.csv",
    "claim_drugs.csv",
    "claim_dpc.csv",
    "fraud_labels.csv",
}


def test_pipeline_generates_all_expected_tables(synthetic_dir):
    assert EXPECTED_TABLES.issubset({path.name for path in synthetic_dir.glob("*.csv")})
    assert (synthetic_dir / "clean").is_dir()
    assert (synthetic_dir / "fraud_injected").is_dir()


def test_pipeline_runs_from_clean_checkout(generated_dataset):
    assert (generated_dataset / "patients.csv").exists()
    assert (generated_dataset / "validation_report.csv").exists()


@pytest.mark.requires_reference_data
def test_pipeline_respects_output_dir(tmp_path):
    output_dir = tmp_path / "custom-output"
    returned = run_pipeline(
        n_patients=80,
        n_episodes=150,
        output_dir=output_dir,
        seed=123,
        project_root=PROJECT_ROOT,
        inject_fraud=False,
        write_inventory=False,
    )
    assert returned == output_dir
    assert (output_dir / "patients.csv").exists()
    assert (output_dir / "manifest.json").exists()


@pytest.mark.requires_reference_data
def test_pipeline_respects_random_seed(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    third = tmp_path / "third"
    kwargs = {
        "n_patients": 80,
        "n_episodes": 150,
        "project_root": PROJECT_ROOT,
        "inject_fraud": False,
        "write_inventory": False,
    }
    run_pipeline(output_dir=first, seed=777, **kwargs)
    run_pipeline(output_dir=second, seed=777, **kwargs)
    run_pipeline(output_dir=third, seed=778, **kwargs)

    first_patients = pd.read_csv(first / "patients.csv")
    second_patients = pd.read_csv(second / "patients.csv")
    third_patients = pd.read_csv(third / "patients.csv")

    pd.testing.assert_frame_equal(first_patients, second_patients)
    assert not first_patients.equals(third_patients)


@pytest.mark.requires_reference_data
def test_pipeline_works_without_existing_synthetic_folder(tmp_path):
    output_dir = tmp_path / "missing-parent" / "synthetic"
    assert not output_dir.exists()
    run_pipeline(
        n_patients=80,
        n_episodes=150,
        output_dir=output_dir,
        seed=42,
        project_root=PROJECT_ROOT,
        inject_fraud=False,
        write_inventory=False,
    )
    assert output_dir.exists()
    assert (output_dir / "claims.csv").exists()


def test_checked_in_inventory_excludes_generated_run_tables_by_default(tmp_path):
    project_root = tmp_path / "project"
    data_dir = project_root / "data"
    synthetic_dir = data_dir / "synthetic"
    docs_dir = project_root / "docs"
    synthetic_dir.mkdir(parents=True)
    docs_dir.mkdir()
    (data_dir / "reference.csv").write_text(
        'code,value\nA,"first line\nsecond line"\n\nB,2\n',
        encoding="utf-8",
    )
    (data_dir / "data_inventory.csv").write_text(
        "file_path,layer,rows,columns,column_list\n",
        encoding="utf-8",
    )
    (data_dir / "schema_inventory.csv").write_text(
        "file_path,layer,ordinal,column_name\n",
        encoding="utf-8",
    )
    (synthetic_dir / "patients.csv").write_text("patient_id\nP1\n", encoding="utf-8")

    write_data_inventory(project_root, docs_dir)

    inventory = pd.read_csv(docs_dir / "data_inventory.csv")
    assert inventory["file_path"].tolist() == ["data/reference.csv"]
    assert inventory["rows"].tolist() == [2]
    schema = pd.read_csv(docs_dir / "schema_inventory.csv")
    assert set(schema["file_path"]) == {"data/reference.csv"}
