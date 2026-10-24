"""Behaviour of the dof interpolants inside and outside the tabulated range.

``dof_arr`` covers log10(T/MeV) in [0, 5.45], i.e. 1 MeV to 282 GeV, and ends at
g_rho = 104.98, short of the 106.75 SM plateau. Two extra nodes join it to the
plateau at 10 TeV (log10(T/MeV) = 7) and hold it flat to 100 TeV; above that the
dofs are clamped to the plateau.

The interpolants are monotone (PCHIP). The cubic splines used before overshot
between nodes, so h_s fell with T and gtilda went negative near 10 MeV and 250 GeV,
and clamping straight to the plateau at 282 GeV left a 1.7% step there.

The below-1-MeV extrapolation is deliberately not changed here: it is unphysical,
but BBN puts reheating above roughly 5 MeV so runs do not reach there.
"""

import numpy as np
import pytest

from PyBolt import cosmology

# Top of the tabulated range, log10(T/GeV).
LOG10_T_MAX = cosmology.dof_arr[-1, 0] - 3.0
T_TABLE_MAX = 10.0**LOG10_T_MAX  # ~282 GeV

# All SM species relativistic.
G_PLATEAU = 106.75

# Above this the dofs are clamped to the plateau: the last node, 100 TeV.
T_PLATEAU = 10.0**cosmology.LOG10_T_TABLE_MAX

# 1 MeV up to well past the clamp.
T_SCAN = np.logspace(-3.0, 6.0, 20001)


def test_table_covers_up_to_about_282_GeV():
    assert 280.0 < T_TABLE_MAX < 285.0


def test_plateau_is_clamped_from_100_TeV():
    np.testing.assert_allclose(T_PLATEAU, 1e5, rtol=1e-12)


def test_dofs_pass_through_the_table():
    T = 10.0 ** (cosmology.dof_arr[:, 0] - 3.0)
    g_rho, ratio = cosmology.dof_arr[:, 1], cosmology.dof_arr[:, 2]

    np.testing.assert_allclose(cosmology.g_rho(T), g_rho, rtol=1e-12)
    np.testing.assert_allclose(cosmology.h_s(T), g_rho / ratio, rtol=1e-12)


@pytest.mark.parametrize("dof", ["g_rho", "h_s"])
def test_dofs_never_decrease_with_T(dof):
    """The cubic splines overshot between nodes; the entropy dofs then fell with T."""

    values = getattr(cosmology, dof)(T_SCAN)
    assert np.all(np.diff(values) >= 0.0)


def test_gtilda_is_never_negative():
    """gtilda < 0 flipped the fBE onto its coeff < 0 branch: a different upwind
    stencil and a Maxwell-Boltzmann edge condition at small q, wrong for a boson."""

    assert np.all(cosmology.gtilda(T_SCAN) >= 0.0)


@pytest.mark.parametrize("dof", ["g_rho", "h_s"])
def test_no_step_where_the_table_ends(dof):
    """Clamping straight to the plateau at 282 GeV made a 1.7% step in g_rho and h_s."""

    function = getattr(cosmology, dof)
    below = function(T_TABLE_MAX * (1.0 - 1e-9))
    above = function(T_TABLE_MAX * (1.0 + 1e-9))
    np.testing.assert_allclose(above, below, rtol=1e-7)


@pytest.mark.parametrize("dof", ["g_rho", "h_s"])
def test_no_step_at_the_plateau_clamp(dof):
    function = getattr(cosmology, dof)
    np.testing.assert_allclose(function(T_PLATEAU * (1.0 - 1e-9)), G_PLATEAU, rtol=1e-12)


def test_gtilda_is_continuous_at_the_plateau():
    """The last node is flat, so the interpolant meets the plateau with zero slope."""

    np.testing.assert_allclose(cosmology.gtilda(T_PLATEAU * (1.0 - 1e-6)), 0.0, atol=1e-9)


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


def test_g_rho_is_flat_above_the_plateau_clamp():
    T = np.array([2e5, 1e6, 1e10, 1e16])
    np.testing.assert_allclose(cosmology.g_rho(T), G_PLATEAU, rtol=0, atol=0)


def test_h_s_is_flat_above_the_plateau_clamp():
    T = np.array([2e5, 1e6, 1e10, 1e16])
    np.testing.assert_allclose(cosmology.h_s(T), G_PLATEAU, rtol=0, atol=0)


def test_gtilda_vanishes_above_the_plateau_clamp():
    """Constant h_s means dlog h_s/dlog T is zero, so the plasma redshifts adiabatically."""

    T = np.array([2e5, 1e6, 1e10, 1e16])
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
