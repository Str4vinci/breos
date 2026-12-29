"""The optimizer benchmark builds a config that the optimizer accepts."""

from breos.optimization_config import resolve_optimization_config
from tools.benchmark_optimization import study_config


def test_the_benchmark_config_resolves():
    # Building it already resolves the App config the optimizer config is taken from.
    optimizer_config = study_config("h", 3, latitude=41.15, longitude=-8.61, annual_consumption_kwh=4000.0)
    assert None not in optimizer_config["costs"].values()
    assert resolve_optimization_config(optimizer_config)["costs"]
