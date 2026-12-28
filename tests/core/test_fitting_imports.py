"""The public fitting package and empty plugin scan stay lightweight."""

import subprocess
import sys


def test_fitting_api_and_empty_plugin_scan_load_owners_only_on_access(tmp_path):
    script = """
import sys
from asymmetry.core import fitting, plugins

plugins.importlib.metadata.entry_points = lambda **kwargs: ()
assert plugins.load_user_functions(sys.argv[1]).sources == []
assert "ParameterSet" in dir(fitting)
assert {"numpy", "scipy", "iminuit"}.isdisjoint(sys.modules)

from asymmetry.core.fitting import ParameterSet
from asymmetry.core.fitting.parameters import ParameterSet as Owner

assert ParameterSet is Owner
assert fitting.ParameterSet is Owner
assert "asymmetry.core.fitting.composite" not in sys.modules
assert "asymmetry.core.fitting.global_fit_wizard" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_polynomial_solver_loads_only_for_extrema():
    script = """
import sys
from asymmetry.core.fitting.polynomial_extrema import polynomial_extrema
from asymmetry.core.fitting.parameter_models import ParameterCompositeModel
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.trend_result import ParameterModelFitResult

model = ParameterCompositeModel.from_expression("Quadratic")
result = ParameterModelFitResult(
    parameters=ParameterSet([Parameter(name, c) for name, c in zip(model.param_names, [1, -1, 1])]),
    success=True,
)
assert "scipy.optimize" not in sys.modules
(point,) = polynomial_extrema(model, result, [(0, 1)])
assert point.kind == "minimum" and abs(point.x - 0.5) < 1e-12
assert "scipy.optimize" in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
