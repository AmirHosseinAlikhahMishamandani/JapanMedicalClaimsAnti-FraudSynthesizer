import importlib.util
import zipfile
from pathlib import Path

from japan_claims_anti_fraud.release_builder import ReleaseItem, build_revision_release


ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    path = ROOT / "scripts" / "check_release_zip.py"
    spec = importlib.util.spec_from_file_location("check_release_zip", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_release_zip_checker_rejects_runtime_artifacts(tmp_path):
    checker = _load_checker()
    archive_path = tmp_path / "release.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("mlAntiFraudWithSynthData/src/app.py", "print('ok')\n")
        archive.writestr("mlAntiFraudWithSynthData/.git/config", "")
        archive.writestr("mlAntiFraudWithSynthData/.pytest_cache/README.md", "")
        archive.writestr("mlAntiFraudWithSynthData/__pycache__/app.cpython-312.pyc", "")
        archive.writestr("mlAntiFraudWithSynthData/.DS_Store", "")
        archive.writestr(
            "mlAntiFraudWithSynthData/outputs/generation_runs/tiny/claims.csv", ""
        )

    invalid = checker.invalid_release_zip_entries(archive_path)
    details = "\n".join(invalid)
    assert "mlAntiFraudWithSynthData/src/app.py" not in details
    assert ".git/config" in details
    assert ".pytest_cache/README.md" in details
    assert "__pycache__/app.cpython-312.pyc" in details
    assert ".DS_Store" in details
    assert "outputs/generation_runs/tiny/claims.csv" in details


def test_release_zip_checker_accepts_clean_archive(tmp_path):
    checker = _load_checker()
    source = tmp_path / "app.py"
    source.write_text("print('ok')\n", encoding="utf-8")
    config = tmp_path / "v2_generation.yaml"
    config.write_text("n_patients: 1\n", encoding="utf-8")
    release_dir = tmp_path / "release"
    archive_path = tmp_path / "release.zip"
    build_revision_release(
        release_dir,
        archive_path,
        [
            ReleaseItem(source, "mlAntiFraudWithSynthData/src/app.py"),
            ReleaseItem(config, "mlAntiFraudWithSynthData/configs/v2_generation.yaml"),
        ],
        release_id="clean-checker-fixture",
    )

    assert checker.invalid_release_zip_entries(archive_path) == []
