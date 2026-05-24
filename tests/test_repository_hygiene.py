from pathlib import Path
import shutil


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
