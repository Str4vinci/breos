"""The tables of a Monte Carlo study as Parquet files."""

import hashlib
import json

import pandas as pd
import pytest

from breos import cli
from tests.test_montecarlo_restart import BASE


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    weather = write_multiyear_weather(tmp_path / "weather.csv", years=(2020, 2021))
    config = tmp_path / "config.toml"
    config.write_text(
        "".join(f"{key} = {value!r}\n" for key, value in BASE.items())
        + f'[montecarlo]\nweather_file = "{weather.as_posix()}"\nn_runs = 2\nyears_per_run = 2\nseed = 1\ncollect_yearly = true\n'
    )
    return lambda *arguments: cli.main(["montecarlo", "--config", str(config), *map(str, arguments)])


def test_parquet_holds_what_the_csv_holds(study, tmp_path):
    pytest.importorskip("pyarrow")
    assert study("--output", tmp_path / "a.csv") == 0
    assert study("--output", tmp_path / "new" / "b.parquet") == 0
    for name, other in (("a.csv", "b.parquet"), ("a_yearly.csv", "b_yearly.parquet")):
        text = pd.read_csv(tmp_path / name, float_precision="round_trip")
        table = pd.read_parquet(tmp_path / "new" / other)
        assert list(table) == list(text) and (table["currency"] == "EUR").all()
        numbers = list(text.select_dtypes("number").columns.intersection(table.select_dtypes("number").columns))
        assert len(numbers) > 15
        pd.testing.assert_frame_equal(table[numbers], text[numbers], check_exact=True, check_dtype=False)
    provenance = json.loads((tmp_path / "new" / "b.provenance.json").read_text())
    assert provenance["runs_csv"].endswith("b.parquet") and provenance["yearly_csv"].endswith("b_yearly.parquet")
    written = (tmp_path / "new" / "b_yearly.parquet").read_bytes()
    assert provenance["yearly_csv_sha256"] == hashlib.sha256(written).hexdigest()


def test_each_table_has_its_own_format(study, tmp_path):
    pytest.importorskip("pyarrow")
    assert study("--output", tmp_path / "runs.csv", "--yearly-output", tmp_path / "years.PARQUET") == 0
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 2
    assert len(pd.read_parquet(tmp_path / "years.PARQUET")) == 4


@pytest.mark.parametrize("option", ["--output", "--yearly-output"])
def test_a_missing_pyarrow_is_reported_before_the_study(study, tmp_path, monkeypatch, capsys, option):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr("breos.montecarlo.run_montecarlo", lambda *_, **__: pytest.fail("the study ran"))
    monkeypatch.chdir(tmp_path)
    assert study(option, tmp_path / "x.parquet") != 0
    assert 'pip install "breos[parquet]"' in capsys.readouterr().err
    assert not list(tmp_path.glob("*.parquet"))
