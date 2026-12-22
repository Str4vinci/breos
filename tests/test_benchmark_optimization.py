"""The optimizer benchmark builds configs that the optimizer accepts."""

from breos.optimization_config import resolve_optimization_config
from tools.benchmark_optimization import study_configs


def test_the_benchmark_configs_resolve():
    # Building them already resolves the App config the optimizer config is taken from.
    _, optimizer_config = study_configs("h", 3, latitude=41.15, longitude=-8.61, annual_consumption_kwh=4000.0)
    assert None not in optimizer_config["costs"].values()
    assert resolve_optimization_config(optimizer_config)["costs"]
