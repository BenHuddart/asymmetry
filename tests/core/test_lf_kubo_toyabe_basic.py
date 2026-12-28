"""Basic tests for the longitudinal-field Kubo-Toyabe depolarization function.

Reference: Hayano et al., Phys. Rev. B 20, 850 (1979)
"""

from __future__ import annotations

import numpy as np

from asymmetry.core.fitting.models import MODELS, longitudinal_field_kubo_toyabe


class TestLFKuboToyabeBasic:
    """Core functionality tests for the LF-KT depolarization function."""

    def test_lf_kt_physically_reasonable_bounds(self) -> None:
        """Verify results are within physical bounds."""
        t = np.linspace(0, 100, 100)
        result = longitudinal_field_kubo_toyabe(t, A0=1.0, Delta=0.5, B_L=5000.0, baseline=0.0)

        assert np.all(np.isfinite(result))
        # Depolarization should not exceed initial amplitude
        assert np.all(result <= 1.0)
        # Should not go significantly negative
        assert np.all(result >= -0.5)

    def test_lf_kt_available_in_model_registry(self) -> None:
        """Verify LF-KT can be accessed through the MODELS registry."""
        model_def = MODELS["LFKuboToyabe"]
        fn = model_def.function

        t = np.array([0.0, 1.0, 2.0])
        result = fn(t, A0=0.2, Delta=0.3, B_L=1000.0, baseline=0.01)

        assert result.shape == (3,)
        assert np.all(np.isfinite(result))
