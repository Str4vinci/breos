"""Public discovery, metadata, and configuration semantics for BLAST models."""

import pytest

from breos.app_config import resolve_app_config


def _base_config(**overrides):
    return {
        "location": "porto",
        "n_modules": 10,
        "annual_consumption_kwh": 4000,
        "battery_kwh": 5.0,
        **overrides,
    }


def test_a_blast_model_without_the_blast_engine_is_refused():
    with pytest.raises(ValueError, match="requires.*degradation_engine=blast"):
        resolve_app_config(_base_config(blast_model="lfp_gr_250ah_prismatic"))
