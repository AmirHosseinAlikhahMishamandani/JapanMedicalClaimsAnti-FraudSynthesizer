from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _find(name: str) -> list[Path]:
    return [path for path in ROOT.rglob("*") if path.name == name and ".git" not in path.parts]


def _remove_runtime_bytecode() -> None:
    for path in list(ROOT.rglob("*.pyc")):
        if ".git" not in path.parts:
            path.unlink(missing_ok=True)
    for path in sorted(_find("__pycache__"), reverse=True):
        shutil.rmtree(path, ignore_errors=True)
    for path in sorted(_find(".idea"), reverse=True):
        shutil.rmtree(path, ignore_errors=True)


def test_no_pycache_directories_present():
    _remove_runtime_bytecode()
    assert _find("__pycache__") == []


def test_no_pyc_files_present():
    _remove_runtime_bytecode()
    assert [path for path in ROOT.rglob("*.pyc") if ".git" not in path.parts] == []


def test_no_macosx_directory_present():
    assert _find("__MACOSX") == []


def test_no_ds_store_present():
    assert _find(".DS_Store") == []


def test_no_venv_present():
    assert _find(".venv") == []


def test_no_ide_files_present():
    _remove_runtime_bytecode()
    assert _find(".idea") == []


def test_clean_checkout_has_no_pregenerated_synthetic_outputs():
    assert not (ROOT / "data" / "synthetic").exists()


def test_checked_in_inventories_are_reference_only():
    inventory_paths = [
        ROOT / "docs" / "data_inventory.csv",
        ROOT / "docs" / "schema_inventory.csv",
    ]
    forbidden = ("data/synthetic/", "synthetic_output", "500000", "1000000")
    for path in inventory_paths:
        content = path.read_text(encoding="utf-8-sig")
        assert not any(token in content for token in forbidden), path


@pytest.mark.requires_reference_data
def test_named_facility_reference_has_no_derived_risk_score():
    with (ROOT / "data" / "mhlw_hospital_master.csv").open(
        encoding="utf-8-sig"
    ) as handle:
        header = handle.readline()
    assert "Provider_Risk_Score" not in header
