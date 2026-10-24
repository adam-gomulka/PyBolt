"""Tier 2: reheating solved numerically instead of matched by hand.

Integrates the coupled inflaton/radiation system in ln a and splines H(T) and w(T)
off the result, so the transition at T_rh is resolved rather than switched. Its job
is to say how wrong tier 1 is, so the tests are mostly about the two agreeing in the
limits where they must and differing only near the transition.
"""

import numpy as np
import pytest

from PyBolt.background import (
    PerturbativeReheating,
    StandardCosmology,
    SuddenDecayReheating,
)

T_RH = 1e3  # GeV, above the dof table, where g_rho is within 1.7% of the plateau
T_START = 1e5  # GeV, where a run using this background would begin


@pytest.fixture
def bg():
    return PerturbativeReheating(T_rh=T_RH, T_start=T_START)


@pytest.fixture
def tier1():
    return SuddenDecayReheating(T_rh=T_RH)


def test_gamma_matches_the_tier_one_convention(bg, tier1):
    """Both tiers must be driven by the same Gamma or the comparison is meaningless."""

    np.testing.assert_allclose(bg.Gamma, tier1.Gamma, rtol=1e-12)


# -- limits -------------------------------------------------------------------


def test_w_approaches_three_eighths_deep_in_reheating(bg):
    np.testing.assert_allclose(bg.w(0.5 * T_START), 3.0 / 8.0, rtol=1e-2)


def test_H_approaches_the_tier_one_attractor_deep_in_reheating(bg, tier1):
    """Tier 1 is the scaling limit of tier 2, so far above T_rh they must converge."""

    T = 0.5 * T_START
    np.testing.assert_allclose(bg.H(T), tier1.H(T), rtol=0.05)


def test_recovers_the_standard_cosmology_well_below_T_rh(bg):
    """Once the inflaton has decayed away the universe is ordinary again."""

    standard = StandardCosmology()
    T = np.array([1.0, 10.0])

    np.testing.assert_allclose(bg.H(T), standard.H(T), rtol=1e-2)
    np.testing.assert_allclose(bg.w(T), standard.w(T), rtol=1e-2)


def test_entropy_dilution_vanishes_well_below_T_rh(bg):
    np.testing.assert_allclose(bg.dln_sa3_dlnx(1.0), 0.0, atol=1e-2)


def test_entropy_dilution_approaches_five_deep_in_reheating(bg):
    np.testing.assert_allclose(bg.dln_sa3_dlnx(0.5 * T_START), 5.0, rtol=5e-2)


# -- the attractor has no free normalisation ----------------------------------


def test_H_of_T_does_not_depend_on_the_initial_inflaton_density():
    """The curve is fixed by Gamma alone; start_factor only sets where we come in.

    This is what makes tier 2 parameter-free given (T_rh, T_start), so it is worth
    pinning rather than assuming.
    """

    near = PerturbativeReheating(T_rh=T_RH, T_start=T_START, start_factor=3.0)
    far = PerturbativeReheating(T_rh=T_RH, T_start=T_START, start_factor=30.0)

    T = np.array([2e3, 1e4, 5e4])
    np.testing.assert_allclose(near.H(T), far.H(T), rtol=1e-3)


# -- the transition is where the tiers part company ---------------------------


def test_the_two_tiers_differ_near_the_transition(bg, tier1):
    """If they agreed here there would be no reason to have written tier 2."""

    ratio = bg.H(T_RH) / tier1.H(T_RH)

    assert not np.isclose(ratio, 1.0, rtol=0.02)


def test_H_is_continuous_across_T_rh(bg):
    """Unlike tier 1, the numerical background has no step to apologise for."""

    below = bg.H(T_RH * 0.99)
    above = bg.H(T_RH * 1.01)

    np.testing.assert_allclose(above / below, 1.0, rtol=0.1)


# -- the bath is sourced with entropy, not energy ------------------------------
#
# Evolving rho_R as -4 rho_R + source assumes a constant g_rho. Sourcing entropy
# instead, ds/dlna = -3s + Gamma rho_phi/(H T), is right for any g: with the source
# off it reduces to s a^3 = const, which is exactly StandardCosmology, and deep in
# reheating it still gives w = 3/8.
#
# These run with T_rh = 1 GeV so the bottom of the integrated range lands near the
# QCD transition, where gtilda ~ 0.14 and the two formulations visibly disagree.

QCD_T_RH = 1.0
QCD_T_START = 1e3


@pytest.fixture
def qcd_bg():
    return PerturbativeReheating(T_rh=QCD_T_RH, T_start=QCD_T_START)


def bottom_of_range(bg):
    """A temperature inside the integrated range where the source has died away."""

    return bg.T_range[0] * 1.02


def test_w_is_adiabatic_where_the_source_has_died(qcd_bg):
    """Once nothing is being injected the bath must redshift adiabatically, through
    the dof features and all. The energy form gives 4/(4+3*gtilda) here instead of
    1/(1+gtilda), which is 4.5% off at the QCD transition."""

    T = bottom_of_range(qcd_bg)

    np.testing.assert_allclose(qcd_bg.w(T), StandardCosmology().w(T), rtol=1e-3)


def test_no_spurious_entropy_dilution_where_the_source_has_died(qcd_bg):
    """dln(s a^3)/dlnx must be zero once injection stops, whatever g_rho is doing.

    The energy form leaves -0.75*gtilda here, about -0.15 at the QCD transition,
    which quietly eats several percent of Y.
    """

    T = bottom_of_range(qcd_bg)

    np.testing.assert_allclose(qcd_bg.dln_sa3_dlnx(T), 0.0, atol=1e-2)


def test_w_tracks_the_dof_features_across_the_adiabatic_tail(qcd_bg):
    """Not just at one point: the whole tail where injection has stopped.

    The range stops at 1.3 T_lo rather than running to T_rh because above that the
    source is still live and w is legitimately non-adiabatic -- that is the reheating
    era, not an error. gtilda moves over this span, so matching it is a real check
    and not just agreement on a constant.
    """

    T_lo, _ = qcd_bg.T_range
    T = np.linspace(T_lo * 1.02, T_lo * 1.3, 10)

    np.testing.assert_allclose(qcd_bg.w(T), StandardCosmology().w(T), rtol=5e-3)


# -- T_max as an explicit parameter -------------------------------------------
#
# T_max is a second, independent input of a reheating scenario: it is fixed by the
# initial inflaton density, not by T_rh. Without it the background silently assumes
# the attractor extends as high as you care to start, which lets a run begin at a
# temperature the universe never reached.


def test_T_max_sets_the_top_of_the_integrated_range():
    bg = PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=3e5)

    assert bg.T_max == pytest.approx(3e5)
    assert bg.T_range[1] == pytest.approx(3e5, rel=1e-6)


def test_starting_above_T_max_is_rejected():
    """The universe never got that hot, so there is nothing to integrate from."""

    with pytest.raises(ValueError, match="T_max"):
        PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=0.5 * T_START)


def test_starting_exactly_at_T_max_is_allowed():
    """T_max is the earliest representable point, so it must be a legal start."""

    bg = PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=T_START)

    assert bg.H(0.9 * T_START) > 0.0


def test_the_top_of_the_x_grid_is_not_rejected_by_rounding():
    """The solver's first point is x = m/T_max, and asking it for m/x gives back a
    value a few ulps *above* T_max. Rejecting that makes the natural usage -- start
    the run at the hottest the bath ever was -- fail on a 1e-16 relative error.
    """

    m = 0.10565  # muon mass, the scale the x grid is built from
    bg = PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=T_START)

    x0 = m / T_START
    assert bg.H(m / x0) > 0.0
    assert bg.w(m / x0) > 0.0


def test_T_max_does_not_move_the_attractor():
    """H(T) on the falling branch is fixed by Gamma alone.

    So making T_max explicit is about refusing impossible starts, not about changing
    results -- worth pinning, because if this ever stopped holding the parameter would
    silently become physical rather than a guard.
    """

    near = PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=2.0 * T_START)
    far = PerturbativeReheating(T_rh=T_RH, T_start=T_START, T_max=50.0 * T_START)

    T = np.array([2e3, 1e4, 5e4])
    np.testing.assert_allclose(near.H(T), far.H(T), rtol=1e-3)


def test_omitting_T_max_keeps_the_start_factor_behaviour():
    bg = PerturbativeReheating(T_rh=T_RH, T_start=T_START, start_factor=10.0)

    assert bg.T_max == pytest.approx(10.0 * T_START)


# -- range guard --------------------------------------------------------------


def test_querying_above_the_integrated_range_raises(bg):
    with pytest.raises(ValueError, match="above"):
        bg.H(1e3 * T_START)
