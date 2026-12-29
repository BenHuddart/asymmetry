"""The public fitting package and empty plugin scan stay lightweight."""

import subprocess
import sys

import pytest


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


def test_models_transforms_and_readers_import_without_numerical_libraries():
    script = """
import sys
import numpy as np
import asymmetry.core.fitting.parameter_models
import asymmetry.core.fitting.sc.kernel
import asymmetry.core.io.nexus_writer
import asymmetry.core.transform.scalar_observation
import asymmetry.core.transform.scoped_counts
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.models import bessel_oscillation
from asymmetry.core.io.nexus import NexusLoader

curve = MuonDataset(np.arange(3.0), np.arange(3.0), np.ones(3), metadata={})
assert curve.time_range(0.5, None).n_points == 2
loaded = {name.partition(".")[0] for name in sys.modules}
assert not loaded & {"h5py", "iminuit", "scipy"}, loaded & {"h5py", "iminuit", "scipy"}
assert bessel_oscillation([0.0], 1.0)[0] == 1.0
assert "scipy.special" in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_nexus_files_explain_a_missing_h5py(tmp_path, monkeypatch):
    from asymmetry.core.data.dataset import Run
    from asymmetry.core.io.nexus import NexusLoader
    from asymmetry.core.io.nexus_writer import write_nexus_v1

    monkeypatch.setitem(sys.modules, "h5py", None)
    path = tmp_path / "run.nxs"
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    with pytest.raises(ImportError, match=r"h5py is required for NeXus support\. Install with"):
        NexusLoader().load(str(path))
    with pytest.raises(ImportError, match=r"h5py is required to write NeXus files\. Install with"):
        write_nexus_v1(Run(run_number=1, histograms=[], metadata={}, grouping={}), path)
