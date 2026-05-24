from pathlib import Path


def test_no_test_silently_runs_medium_or_full_pipeline_unmarked():
    tests_dir = Path(__file__).resolve().parent
    offenders = []
    for path in tests_dir.glob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        if "n_patients=2000" in text or "n_episodes=5000" in text or "500_000" in text or "1_000_000" in text:
            if "pytest.mark.medium" not in text:
                offenders.append(path.name)
    assert offenders == []
