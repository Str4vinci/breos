"""The adaptors that turn a grid operator's meter file into the plain meter CSV. All readings are made up."""

import sys
import zipfile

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

    study = pd.date_range("2026", "2027", freq="15min", inclusive="left", tz="Europe/Lisbon")
    read = load_meter_readings(output, "import_kw", "export_kw", "kW", study, "Europe/Lisbon")
    # 21 to 31 December 2025 stand for the same dates of 2026; the rest of the year is in its place.
    np.testing.assert_allclose(read / 1000, np.roll(year, -11 * 96, axis=0), rtol=1e-12)


def as_rows(expected, rows):
    """What the workbook reader returns for these rows, without the workbook."""
    frame = expected.assign(import_kw_estimated=False, export_kw_estimated=False)
    frame["end"] = [f"{row[1]} {row[2]}" for row in rows]
    return frame.set_axis(range(6, 6 + len(frame)))


def test_only_the_repeated_hour_that_the_file_leaves_out_is_filled(monkeypatch):
    frame = as_rows(*export())
    monkeypatch.setattr(meter_files, "_eredes_rows", lambda file: frame.copy())
    second = frame.index[frame["end"] == "2026/10/25 01:15"][1]
    frame.loc[second, "export_kw"] = np.nan
    with pytest.raises(ValueError, match=r"no reading for 1 quarter-hours .*first at 2026-10-25 01:00:00\+00:00"):
        meter_files.read_eredes("unused")
    frame.drop(index=[second, 9000], inplace=True)
    with pytest.raises(ValueError, match=r"no reading for 1 quarter-hours .*first at 2026-03-23"):
        meter_files.read_eredes("unused")


@pytest.mark.parametrize(
    "end, first",
    [
        ("2028-02-29", "2027-02-28 00:00"),
        ("2028-03-01", "2027-03-01 00:00"),
        ("2026-03-30", "2025-03-29 23:00"),
        ("2026-10-26", "2025-10-26 00:00"),
    ],
)
def test_a_year_to_any_day_is_one_breos_reads(tmp_path, monkeypatch, end, first):
    expected, rows = export(pd.Timestamp(end) - pd.Timedelta(days=370), end)
    frame = as_rows(expected, rows).drop_duplicates("end")
    monkeypatch.setattr(meter_files, "_eredes_rows", lambda file: frame)
    year = meter_files.read_eredes("unused")
    assert year.readings.index[0] == pd.Timestamp(first, tz="UTC")
    # A year from the autumn change day on holds the repeated hour of both years, or part of it.
    assert len(year.filled) == (8 if end == "2026-10-26" else 4)
    expected.loc[year.filled] = expected.loc[year.filled - pd.Timedelta(hours=1)].to_numpy()
    pd.testing.assert_frame_equal(year.readings, expected.loc[year.readings.index], check_freq=False)
    year.write_csv(tmp_path / "house.csv")
    study = pd.date_range("2027", "2028", freq="15min", inclusive="left", tz="Europe/Lisbon")
    load_meter_readings(tmp_path / "house.csv", "import_kw", "export_kw", "kW", study, "Europe/Lisbon")


@pytest.mark.parametrize(
    "rows, changes, match",
    [
        ([reading(status=CPE)], {}, "Row 6 .*unknown status in import_kw"),
        ([reading()[:5]], {}, "Row 6 .*unknown status in export_kw"),
        ([reading(imported="1.234,5")], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(imported="1.234")], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(imported=-1)], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(imported=None)], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(imported=True)], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(imported="9" * 310)], {}, "Row 6 .*no power in kW in import_kw"),
        ([reading(), reading(day=CPE)], {}, "Row 7 .*no date and time"),
        ([reading(), reading(time="12:07")], {}, "Row 7 .*not end on a quarter-hour"),
        ([reading("2026/03/29", "01:15")], {}, "Row 6 .*spring clock change skips"),
        ([reading(), reading()], {}, "Row 7 .*repeats a quarter-hour"),
        (
            [reading(), [*reading(time="00:30")[:5], 0.5, *reading()[6:]], reading("2026/01/02", "00:00")],
            {},
            "Row 7 .*at once",
        ),
        ([reading(imported=0.5), reading("2026/01/02", "00:00")], {}, "no reading for 35038 quarter-hours"),
        ([], {}, "no readings"),
        ([reading()[:3] + ["1", "Real"]], {"header": [*HEADER[:3], *HEADER[7:9]]}, "no column 'Consumo medido na IC"),
        ([reading()], {"sheet": "Outra"}, "no sheet 'Dados de Energia'"),
    ],
)
def test_an_unexpected_eredes_file_is_refused(tmp_path, rows, changes, match):
    with pytest.raises(ValueError, match=match) as refusal:
        meter_files.read_eredes(write(tmp_path / "odd.xlsx", rows, **changes))
    assert not any(name in str(refusal.value) for name in (CPE, METER))


def damaged(path):
    """A workbook whose sheet ends in the middle of a row."""
    whole = write(path.with_suffix(".whole"), [reading()])
    with zipfile.ZipFile(whole) as old, zipfile.ZipFile(path, "w") as new:
        for name in old.namelist():
            new.writestr(name, old.read(name)[: -40 if "sheet1" in name else None])


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda path: None, "cannot be opened: No such file"),
        (lambda path: path.mkdir(), "cannot be opened: Is a directory"),
        (lambda path: path.write_text("Contador;Data;Hora"), "not a readable Excel workbook"),
        (damaged, "not a readable Excel workbook"),
    ],
    ids=["missing", "folder", "text", "damaged"],
)
def test_the_command_explains_a_file_it_cannot_read_without_its_name(tmp_path, capsys, make, message):
    source = tmp_path / f"Consumos_{CPE}.xlsx"
    make(source)
    assert main(["convert-meter", "--source", "eredes", str(source), str(tmp_path / "house.csv")]) == 1
    printed = capsys.readouterr()
    assert message in printed.err
    assert CPE not in printed.err + printed.out


def test_a_meter_number_formatted_as_a_date_is_not_shown_in_a_warning(tmp_path, recwarn):
    book = Workbook()
    page = book.active
    page.title = "Dados de Energia"
    for row in (HEADER, [123456789, *reading()[1:]], reading("2026/01/02", "00:00")):
        page.append(row)
    page["A2"].number_format = "yyyy-mm-dd"
    book.save(tmp_path / "meter.xlsx")
    with pytest.raises(ValueError, match="no reading for"):
        meter_files.read_eredes(tmp_path / "meter.xlsx")
    assert not list(recwarn)


def test_the_command_names_the_missing_extra(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert main(["convert-meter", "--source", "eredes", "in.xlsx", "out.csv"]) == 1
    assert 'pip install "breos[excel]"' in capsys.readouterr().err


def test_a_whole_number_too_large_for_a_power_is_not_one():
    assert np.isnan(meter_files._eredes_power(10**309))


def test_an_existing_file_is_not_overwritten(tmp_path):
    output = tmp_path / "house.csv"
    output.write_text("kept")
    index = pd.date_range("2026", periods=4, freq="15min", tz="UTC")
    with pytest.raises(FileExistsError):
        meter_files.MeterYear(truth(index), {"import_kw": 0, "export_kw": 0}, index[:0]).write_csv(output)
    assert output.read_text() == "kept"
