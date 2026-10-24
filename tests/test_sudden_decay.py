"""Tier 1: the piecewise-analytic reheating background.

Above T_rh the bath is sourced by the decaying field and sits on the reheating
attractor, rho_R = (2/5) Gamma rho_phi / H, which gives H ~ T^4 and w = 3/8. Below
T_rh it is the standard cosmology. The switch is hard, and the resulting O(1) step in
H is kept rather than smoothed -- measuring it against tier 2 is the point.

Tests run above 100 TeV wherever an exact number is wanted, because the dof clamp
makes g_rho constant and gtilda exactly zero there.
"""

import numpy as np
import pytest

from PyBolt import cosmology
from PyBolt.background import (
    StandardCosmology,
    SuddenDecayReheating,
    dln_g_rho_dln_T,
)
from PyBolt.constants import MPL

T_RH = 1e3  # GeV, above the dof table, where g_rho is within 1.7% of the plateau


@pytest.fixture
def bg():
    return SuddenDecayReheating(T_rh=T_RH)


def test_gamma_is_three_times_the_hubble_rate_at_T_rh(bg):
    np.testing.assert_allclose(bg.Gamma, 3.0 * cosmology.H(T_RH), rtol=1e-12)


def test_gamma_factor_is_configurable():
    bg = SuddenDecayReheating(T_rh=T_RH, gamma_factor=1.0)

    np.testing.assert_allclose(bg.Gamma, cosmology.H(T_RH), rtol=1e-12)


# -- above T_rh ---------------------------------------------------------------


def test_w_is_three_eighths_where_the_dofs_do_not_change(bg):
    """T ~ a^(-3/8) when the bath is replenished and g_rho holds still.

    These temperatures are above the plateau clamp, where g_rho is flat, so the
    dof correction below is switched off and 3/8 is exact.
    """

    T = np.array([2e5, 1e6, 1e8])
    np.testing.assert_allclose(bg.w(T), 3.0 / 8.0, rtol=1e-12)


# The dof features sit near the QCD transition, so these need a T_rh low enough that
# those temperatures are still inside the reheating era.
LOW_T_RH = 5.0e-3


@pytest.fixture
def low_bg():
    return SuddenDecayReheating(T_rh=LOW_T_RH)


def test_w_follows_the_dofs_where_they_change(low_bg):
    """3/8 is (3/2)/4, where the 4 is the exponent on T^4 in rho_R.

    Once g_rho varies, rho_R ~ g_rho(T) T^4 ~ a^(-3/2) gives

        w = (3/2) / (4 + dln g_rho/dln T)

    so w drops below 3/8 wherever species are disappearing from the bath. Hard-coding
    3/8 while H(T) carried g_rho(T) made the two disagree with each other.
    """

    T = np.array([1.0, 0.3, 0.2, 0.15, 0.1])
    expected = 1.5 / (4.0 + dln_g_rho_dln_T(T))

    np.testing.assert_allclose(low_bg.w(T), expected, rtol=1e-10)


def test_w_dips_by_a_third_at_the_qcd_transition(low_bg):
    """The size of the effect the old constant missed: 0.375 -> about 0.25."""

    assert low_bg.w(0.15) == pytest.approx(0.254, abs=0.01)


def test_w_agrees_with_the_numerical_background_through_the_transition():
    """The analytic tier should now track the integrated one to a few percent."""

    from PyBolt.background import PerturbativeReheating

    T_rh = 5.0e-3
    sudden = SuddenDecayReheating(T_rh=T_rh)
    numerical = PerturbativeReheating(T_rh=T_rh, T_start=1000.0 * 0.10565)

    T = np.array([1.0, 0.3, 0.2, 0.15, 0.1, 0.05])
    np.testing.assert_allclose(sudden.w(T), numerical.w(T), rtol=0.05)


def test_H_scales_as_T_to_the_fourth_during_reheating(bg):
    """On the plateau g_rho is constant, so the attractor is a pure quartic."""

    T = np.array([2e5, 4e5, 8e5])
    H = bg.H(T)

    np.testing.assert_allclose(H[1] / H[0], 2.0**4, rtol=1e-10)
    np.testing.assert_allclose(H[2] / H[1], 2.0**4, rtol=1e-10)


def test_H_matches_the_closed_form_attractor(bg):
    T = 5e3
    expected = 2.0 * np.pi**3 * cosmology.g_rho(T) * T**4 / (9.0 * bg.Gamma * MPL**2)

    np.testing.assert_allclose(bg.H(T), expected, rtol=1e-12)


def test_entropy_dilution_is_five_during_reheating(bg):
    """3/w - 3 - 3*gtilda with w = 3/8 and gtilda = 0 on the plateau."""

    np.testing.assert_allclose(bg.dln_sa3_dlnx(1e6), 5.0, rtol=1e-12)


def test_expansion_is_faster_than_radiation_domination_above_T_rh(bg):
    """The whole reason for the scenario: reheating speeds the early universe up."""

    T = 1e5
    assert bg.H(T) > 10.0 * StandardCosmology().H(T)


# -- below T_rh ---------------------------------------------------------------


def test_recovers_the_standard_cosmology_below_T_rh(bg):
    T = np.array([1.0, 10.0, 100.0])
    standard = StandardCosmology()

    np.testing.assert_allclose(bg.H(T), standard.H(T), rtol=1e-12)
    np.testing.assert_allclose(bg.w(T), standard.w(T), rtol=1e-12)
    np.testing.assert_allclose(bg.dln_sa3_dlnx(T), 0.0, atol=1e-12)


# -- the deliberate discontinuity ---------------------------------------------


def test_H_steps_by_exactly_five_sixths_at_T_rh(bg):
    """Gamma = 3 H_rad(T_rh) is a convention, not a matching condition, so H jumps.

    The size is exactly 5/6 and is independent of T_rh and of g_rho: the 2/5 of the
    attractor against the 3 of the Gamma convention. Documented, not smoothed.
    """

    below = bg.H(T_RH * (1.0 - 1e-9))
    above = bg.H(T_RH * (1.0 + 1e-9))

    np.testing.assert_allclose(above / below, 5.0 / 6.0, rtol=1e-6)


def test_step_size_does_not_depend_on_T_rh():
    for T_rh in (5e2, 1e3, 1e5):
        bg = SuddenDecayReheating(T_rh=T_rh)
        ratio = bg.H(T_rh * (1.0 + 1e-9)) / bg.H(T_rh * (1.0 - 1e-9))
        np.testing.assert_allclose(ratio, 5.0 / 6.0, rtol=1e-6)
