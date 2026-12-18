"""Tariff sums do not depend on how many BLAS threads the process runs."""

from __future__ import annotations

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from breos.battery import weighted_column_sums

# Long enough for OpenBLAS to split a dot product across threads: one year
# at 15-minute steps.
STEPS_15MIN = 35_040


def _blas_threads() -> set[int]:
    return {library["num_threads"] for library in threadpool_info() if library["user_api"] == "blas"}


def test_tariff_sums_do_not_depend_on_the_blas_thread_count():
    if not _blas_threads():
        pytest.skip("threadpoolctl finds no BLAS library to limit")
    rng = np.random.default_rng(7)
    columns = {"Grid_Import": rng.random(STEPS_15MIN) * 3000.0}
    weights = {"Import_Cost": ("Grid_Import", rng.random(STEPS_15MIN) * 0.3)}

    with threadpool_limits(limits=1, user_api="blas"):
        one_thread = float(np.dot(columns["Grid_Import"], weights["Import_Cost"][1]))

    with threadpool_limits(limits=2, user_api="blas"):
        assert weighted_column_sums(columns, weights) == {"Import_Cost": one_thread}
