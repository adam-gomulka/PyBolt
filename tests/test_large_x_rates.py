"""Number rates of the lepton processes deep in the Boltzmann tail.

<sigma v> divided by kn(2, x), which underflows to 0 beyond x ~ 700 together with the
integral above it, so number_rate returned NaN for, e.g., a tau run down to 2.5 MeV.
The Bessel functions are now taken as kve(n, z) = kn(n, z) e^z with the exponentials
combined analytically.
"""

import numpy as np
import pytest

from PyBolt.processes import LeptonAnnihilationToAxionMB, PrimakoffScatteringMB

M_TAU = 1.77686
G_TAU = 2.0
COUPLING = 1e-7

PROCESSES = [
    (LeptonAnnihilationToAxionMB, "sigmaV_ann"),
    (PrimakoffScatteringMB, "sigmaV_prim"),
]


@pytest.mark.parametrize("process_cls, sigma_v", PROCESSES)
@pytest.mark.parametrize("x", [700.0, 800.0, 5000.0])
def test_sigma_v_stays_finite_and_positive_at_large_x(process_cls, sigma_v, x):
    value = getattr(process_cls(M_TAU, G_TAU, COUPLING), sigma_v)(x)

    assert np.isfinite(value) and value > 0.0


@pytest.mark.parametrize("process_cls, sigma_v", PROCESSES)
@pytest.mark.parametrize("x", [700.0, 800.0, 5000.0])
def test_number_rate_is_not_nan_at_large_x(process_cls, sigma_v, x):
    """The lepton density is below double precision here, so the rate is 0."""

    rate = process_cls(M_TAU, G_TAU, COUPLING).number_rate(M_TAU / x, 0.0)

    assert np.isfinite(rate) and rate >= 0.0


@pytest.mark.parametrize("process_cls, sigma_v", PROCESSES)
def test_sigma_v_is_smooth_across_the_old_underflow(process_cls, sigma_v):
    """Non-relativistic leptons: <sigma v> is close to a power of x here (x^0 for
    annihilation, about x^-2 for Primakoff), so its log-slope is the same either side
    of 700 instead of jumping to NaN or 0. The old code was already 0 at x = 690 for
    Primakoff."""

    process = process_cls(M_TAU, G_TAU, COUPLING)
    x = np.array([670.0, 690.0, 710.0, 730.0])
    log_s = np.log([getattr(process, sigma_v)(x_i) for x_i in x])
    slopes = np.diff(log_s) / np.diff(np.log(x))

    np.testing.assert_allclose(slopes, slopes[0], rtol=0, atol=0.01)
