import pandas as pd
import pytest

from japan_claims_anti_fraud.io_utils import PARQUET_ENGINE_ERROR, read_table, write_table


def test_parquet_outputs_are_real_parquet(tmp_path):
    path = tmp_path / "claims.parquet"
    write_table(pd.DataFrame({"claim_id": ["CL1"], "total_points": [12.5]}), path)

    data = path.read_bytes()
    assert data[:4] == b"PAR1" or data[-4:] == b"PAR1"
    assert read_table(path).to_dict("records") == [{"claim_id": "CL1", "total_points": 12.5}]


def test_parquet_write_requires_real_engine(monkeypatch, tmp_path):
    def raise_missing_engine(self, *args, **kwargs):
        raise ImportError("missing parquet engine")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", raise_missing_engine)

    with pytest.raises(RuntimeError, match=PARQUET_ENGINE_ERROR):
        write_table(pd.DataFrame({"x": [1]}), tmp_path / "x.parquet")
