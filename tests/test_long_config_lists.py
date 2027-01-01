"""Long lists of numbers in a configuration, as shading tables, take shortcuts that change nothing."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from breos.app_config import copy_config, normalize_config_keys
from breos.app_results import _infinity_as_text
from breos.pv.shading import ShadingTable

CONFIG = {
    "numbers": [0.0, -0.0, 1, True, None, "text"],
    "nested": [[1.5, 2], [], [{"a-key": [1, 2]}, 3.0]],
    "pair": (1.0, "x"),
    "mixed": ([1], {"b-key": 2}),
    "array": np.arange(3.0),
    "empty": {},
}


def _same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.tobytes() == b.tobytes()
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    return repr(a) == repr(b)


def test_a_copied_configuration_is_equal_and_shares_nothing():
    copied = copy_config(CONFIG)
    assert _same(copied, deepcopy(CONFIG))
    copied["nested"][0][0] = 9.0
    copied["nested"][2][0]["a-key"].append(3)
    copied["mixed"][1]["b-key"] = 3
    copied["array"][0] = 7.0
    assert CONFIG["nested"] == [[1.5, 2], [], [{"a-key": [1, 2]}, 3.0]]
    assert CONFIG["mixed"][1] == {"b-key": 2} and CONFIG["array"][0] == 0.0


def test_normalised_keys_reach_tables_inside_lists_and_lists_are_new():
    normalized = normalize_config_keys({k: v for k, v in CONFIG.items() if k != "array"})
    assert normalized["nested"][2][0] == {"a_key": [1, 2]} and normalized["mixed"] == ([1], {"b_key": 2})
    assert _same(normalized["numbers"], CONFIG["numbers"]) and normalized["numbers"] is not CONFIG["numbers"]


def test_infinite_numbers_in_a_list_become_text():
    given = {"a": [1.0, math.inf], "b": (-math.inf, 2), "c": [1.0, 2], "d": (3, 4), "e": [np.float64(math.inf)]}
    assert _infinity_as_text(given) == {"a": [1.0, "inf"], "b": ["-inf", 2], "c": [1.0, 2], "d": [3, 4], "e": ["inf"]}
    assert json.dumps(_infinity_as_text({"nan": [math.nan]})) == '{"nan": [NaN]}'


@pytest.mark.parametrize("bad", [True, "0.5", None, math.nan, math.inf, -0.1, 1.1, np.float64(1.5)])
def test_a_wrong_value_anywhere_in_a_table_is_refused(bad):
    for column in range(3):
        row = [0.0, 0.5, 1]
        row[column] = bad
        with pytest.raises(ValueError, match="'beam_shaded_fraction' values must be numbers from 0 to 1"):
            ShadingTable((0, 10, 20), (0,), [row])
        axis = [0.0, 10, 20.0]
        axis[column] = -1.0 if isinstance(bad, float) and bad < 0 else bad if not isinstance(bad, float) else math.nan
        with pytest.raises(ValueError, match="'azimuth_deg'"):
            ShadingTable(axis, (0,), [[0.0, 0.0, 0.0]])


def test_a_table_holds_floats_whatever_numbers_it_was_given():
    table = ShadingTable([0, np.float64(10.0)], (0,), [[0, 1]])
    other = ShadingTable([0, 10], [0.0], [[np.float32(0.0), np.int64(1)]])
    assert table == other
    assert all(type(v) is float for t in (table, other) for v in (*t.azimuth_deg, *t.beam_shaded_fraction[0]))
