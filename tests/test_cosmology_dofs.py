"""Behaviour of the dof splines outside the tabulated range.

``dof_arr`` covers log10(T/MeV) in [0, 5.45], i.e. 1 MeV to 282 GeV. ``CubicSpline``
extrapolates past that by default, cubically and unphysically -- and every reheating
run lives above 282 GeV. Above the table we clamp to the asymptotic SM plateau
instead, which leaves the tabulated range untouched.

The below-1-MeV extrapolation is deliberately not changed here: it is equally
unphysical, but fixing it would move existing electron results, and BBN puts
reheating above roughly 5 MeV so runs do not reach there.
"""

import numpy as np

from PyBolt import cosmology

# Top of the tabulated range, log10(T/GeV).
LOG10_T_MAX = cosmology.dof_arr[-1, 0] - 3.0
T_TABLE_MAX = 10.0**LOG10_T_MAX  # ~282 GeV

# All SM species relativistic.
G_PLATEAU = 106.75


def test_table_covers_up_to_about_282_GeV():
    assert 280.0 < T_TABLE_MAX < 285.0


def test_g_rho_is_the_raw_spline_inside_the_table():
    """Nothing inside the tabulated range may move: existing results depend on it."""

    T = np.logspace(-2.9, LOG10_T_MAX - 0.01, 40)
    np.testing.assert_allclose(
        cosmology.g_rho(T), cosmology.gy_spline(np.log10(T)), rtol=0, atol=0
    )


def test_h_s_is_the_raw_spline_inside_the_table():
    T = np.logspace(-2.9, LOG10_T_MAX - 0.01, 40)
    np.testing.assert_allclose(
        cosmology.h_s(T), cosmology.hy_spline(np.log10(T)), rtol=0, atol=0
    )


def test_g_rho_is_flat_above_the_table():
    T = np.array([300.0, 1e3, 1e6, 1e10, 1e16])
    np.testing.assert_allclose(cosmology.g_rho(T), G_PLATEAU, rtol=0, atol=0)


def test_h_s_is_flat_above_the_table():
    T = np.array([300.0, 1e3, 1e6, 1e10, 1e16])
    np.testing.assert_allclose(cosmology.h_s(T), G_PLATEAU, rtol=0, atol=0)


def test_gtilda_vanishes_above_the_table():
    """Constant h_s means dlog h_s/dlog T is zero, so the plasma redshifts adiabatically."""

    T = np.array([300.0, 1e3, 1e6, 1e10, 1e16])
    np.testing.assert_allclose(cosmology.gtilda(T), 0.0, rtol=0, atol=0)


def test_gtilda_is_the_log_derivative_of_h_s_itself():
    """gtilda = (1/3) dln h_s/dln T of the same h_s that s_ent uses. Taken from a
    separate spline it differed by up to 0.03 near the QCD transition, and the fBE then
    failed to conserve the comoving number of a decoupled species."""

    T = np.logspace(-2.9, LOG10_T_MAX - 0.01, 400)
    step = 1e-5  # in ln T
    numerical = (np.log(cosmology.h_s(T * np.exp(step)))
                 - np.log(cosmology.h_s(T * np.exp(-step)))) / (6 * step)
    np.testing.assert_allclose(cosmology.gtilda(T), numerical, rtol=0, atol=1e-7)


def test_no_cubic_blowup_far_above_the_table():
    """The bug being fixed: unclamped cubic extrapolation runs away with log10(T)."""

    assert cosmology.g_rho(1e16) < 200.0
    assert cosmology.g_rho(1e16) > 50.0


def test_step_at_the_table_edge_stays_below_two_percent():
    """The table ends at 104.98, short of the 106.75 plateau, so clamping leaves a step.

    It is documented rather than smoothed: at 1.7% in g_rho it is 0.85% in H, far
    below the O(1) discontinuity deliberately accepted at T_rh.
    """

    below = cosmology.g_rho(T_TABLE_MAX * 0.999)
    above = cosmology.g_rho(T_TABLE_MAX * 1.001)
    assert abs(above - below) / below < 0.02
