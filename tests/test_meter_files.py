"""The adaptors that turn a grid operator's meter file into the plain meter CSV. All readings are made up."""

import sys

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from breos import meter_files
from breos.cli import main
from breos.load_profiles import load_meter_readings

STEP = pd.Timedelta(minutes=15)
CPE, METER = "PT0002000000000000XX", "MADEUP0001"
TITLES = ["Consumo medido na IC", "Injeção na rede medida na IC", "Consumo registado", "Injeção registada"]
HEADER = ["Contador", "Data", "Hora"] + [cell for title in TITLES for cell in (f"{title}, Ativa (kW)", "Estado")]


def write(path, rows, header=HEADER, sheet="Dados de Energia"):
    book = Workbook(write_only=True)
    page = book.create_sheet(sheet)
    for row in (["Dados"], [], ["CPE", CPE], [], header, *rows):
        page.append(row)
    book.save(path)
    return path


def reading(day="2026/01/01", time="00:15", imported="1,5", status="Real"):
    return [METER, day, time, imported, status, "0", "Real", "9", "Real", "9", "Real"]


def truth(starts):
    """Export from 09:00 to 16:00 UTC and import otherwise, in kW, different in neighbouring intervals."""
    level = (1 + np.arange(len(starts)) % 997) / 1000
    hour = starts.tz_convert("UTC").hour
    night = (hour < 9) | (hour >= 16)
    return pd.DataFrame({"import_kw": np.where(night, level, 0), "export_kw": np.where(night, 0, level)}, index=starts)


def export(first="2025-12-20", end="2026-12-21"):
    """The truth and the workbook rows of an export, with the repeated autumn hour listed twice."""
    ends = pd.date_range(first, end, freq="15min", tz="Europe/Lisbon")[1:]
    readings = truth(ends - STEP)
    text = readings.map(lambda kw: f"{kw:.3f}".replace(".", ","))
    rows = [
        [METER, f"{stamp:%Y/%m/%d}", f"{stamp:%H:%M}", imported, "Real", exported, "Real", "9", "-", "9", "Real"]
        for stamp, imported, exported in zip(ends, text["import_kw"], text["export_kw"], strict=True)
    ]
    return readings, rows


@pytest.mark.parametrize("listed", [1, 2])
def test_an_eredes_export_becomes_a_year_that_breos_reads(tmp_path, capsys, listed):
    expected, rows = export()
    rows[5][4], rows[-1][4], rows[-2][6], rows[-3][6] = ["Estimada"] * 4  # The first is in the day that is cut.
    autumn = pd.date_range("2026-10-25 00:45", periods=4, freq="15min", tz="UTC").tz_convert("Europe/Lisbon")
    if listed == 1:
        places = expected.index.get_indexer(autumn)
        rows = [row for place, row in enumerate(rows) if place not in places]
        expected.loc[autumn] = expected.loc[autumn - pd.Timedelta(hours=1)].to_numpy()
    source, output = write(tmp_path / f"Consumos_{CPE}.xlsx", rows), tmp_path / "house.csv"
    assert main(["convert-meter", "--source", "eredes", str(source), str(output)]) == 0

    written = pd.read_csv(output)
    year = expected.loc["2025-12-21":]
    assert list(written) == ["timestamp", "import_kw", "export_kw"]
    assert list(written["timestamp"]) == [stamp.isoformat() for stamp in year.index]
    np.testing.assert_array_equal(written[["import_kw", "export_kw"]], year)

    printed = capsys.readouterr().out
    assert "Period: 2025-12-21 to 2026-12-20, 35040 quarter-hours" in printed
    assert f"Import: {year['import_kw'].sum() / 4:.1f} kWh, 1 readings estimated" in printed
    assert f"Export: {year['export_kw'].sum() / 4:.1f} kWh, 2 readings estimated" in printed
    assert f"Filled: {4 if listed == 1 else 0} quarter-hours" in printed
    assert all((stamp.isoformat() in printed) == (listed == 1) for stamp in autumn)
    assert not any(name in text for name in (CPE, METER) for text in (printed, output.read_text()))

    read = load_meter_readings(output, "import_kw", "export_kw", "kW", "2026-01-01", "Europe/Lisbon")
    np.testing.assert_allclose(read.sum() / 1000, year.sum(), rtol=1e-12)


def test_a_year_with_a_gap_is_refused(tmp_path):
    _, rows = export()
    rows[10_000][6] = "-"
    del rows[9000]
    with pytest.raises(ValueError, match=r"no reading for 2 quarter-hours .*first at 2026-03-23 18:00:00\+00:00"):
        meter_files.read_eredes(write(tmp_path / "gap.xlsx", rows))


@pytest.mark.parametrize("end, first_day", [("2028-02-29", "2027-02-28"), ("2028-03-01", "2027-03-01")])
def test_a_year_that_ends_around_a_leap_day_is_one_breos_reads(tmp_path, monkeypatch, end, first_day):
    expected, rows = export("2027-02-01", end)
    frame = expected.assign(import_kw_estimated=False, export_kw_estimated=False)
    frame["end"] = [f"{row[1]} {row[2]}" for row in rows]
    monkeypatch.setattr(meter_files, "_eredes_rows", lambda file: frame.reset_index(drop=True))
    year = meter_files.read_eredes("unused")
    assert str(year.readings.index[0].date()) == first_day
    year.write_csv(tmp_path / "house.csv")
    load_meter_readings(tmp_path / "house.csv", "import_kw", "export_kw", "kW", "2027-01-01", "Europe/Lisbon")


@pytest.mark.parametrize(
    "rows, changes, match",
    [
        ([reading(status="Anulada")], {}, "Row 6 .*unknown status 'Anulada'"),
        ([reading(imported="1.234,5")], {}, "Row 6 .*'1.234,5' where a power"),
        ([reading(imported=-1)], {}, "Row 6 .*'-1' where a power"),
        ([reading(imported=None)], {}, "Row 6 .*'None' where a power"),
        ([reading(day="01-01-2026")], {}, "not YYYY/MM/DD"),
        ([reading("2026/03/29", "01:15")], {}, "spring change skips"),
        ([reading(), reading()], {}, "more than one reading"),
        ([], {}, "no readings"),
        ([reading()[:3] + ["1", "Real"]], {"header": [*HEADER[:3], *HEADER[7:9]]}, "no column 'Consumo medido na IC"),
        ([reading()], {"sheet": "Outra"}, "no sheet 'Dados de Energia'"),
    ],
)
def test_an_unexpected_eredes_file_is_refused(tmp_path, rows, changes, match):
    with pytest.raises(ValueError, match=match):
        meter_files.read_eredes(write(tmp_path / "odd.xlsx", rows, **changes))


@pytest.mark.parametrize("name", ["text.xlsx", "text.csv"])
def test_the_command_explains_what_it_cannot_do(tmp_path, capsys, monkeypatch, name):
    source, output = tmp_path / name, tmp_path / "house.csv"
    source.write_text("Contador;Data;Hora")
    command = ["convert-meter", "--source", "eredes", str(source), str(output)]
    assert main(command) == 1
    assert "not an Excel workbook" in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert main(command) == 1
    assert 'pip install "breos[excel]"' in capsys.readouterr().err
    output.write_text("kept")
    assert main(command) == 1
    assert "exists already" in capsys.readouterr().err
    assert output.read_text() == "kept"
