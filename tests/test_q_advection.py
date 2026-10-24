"""The q-derivative in the fBE, checked against an exact solution.

The fBE slides the distribution along the q axis at

    dln q / dln x = -(1 - w) / w = -redshift_coeff

Under the standard cosmology redshift_coeff is gtilda, at most about 0.3, so the term
barely acts and almost any derivative will do. Under reheating it is 5/3, and larger
where reheating overlaps the QCD transition.

With the collision term switched off the equation can be solved by hand. Along a
characteristic q shrinks by

    s = exp(-integral of redshift_coeff dln x)

and F = q^2 f is damped by s^2, so the answer at the end of the run is

    F(q) = s^2 * F_0(q / s)

The initial bump is deliberately wide and centred at high q: advection compresses it
by 1/s, and a narrow bump would end up spanning only a few grid points, so the test
would be measuring resolution rather than the scheme.

A centred stencil has no damping at the grid scale. It grows a sawtooth alternating
between neighbouring points, which drives f negative and gets worse as the grid is
refined -- the failure these tests exist to catch.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from PyBolt import boltzmann_solver as bz
from PyBolt.background import PerturbativeReheating, StandardCosmology

M_MU = 0.10565
T_START = 1000.0 * M_MU
Q_MAX = 20.0
SOLVER = {"method": "LSODA", "rtol": 1e-8, "atol": 1e-30, "lband": 2, "uband": 2}

# Reheating ending at x = 20 (T_rh = 5.3 MeV) is where the sawtooth is worst.
LOW_T_RH = M_MU / 20.0

# Two windows. X_ACCURATE compresses by about 8x and stays well resolved, so the
# answer can be checked against the exact solution. X_STRESS compresses by about 20x,
# which is where the centred stencil visibly rings.
X_0 = 1.0
X_ACCURATE = 3.0
X_STRESS = 5.0
X_1 = X_ACCURATE


@pytest.fixture
def reheating():
    return PerturbativeReheating(T_rh=LOW_T_RH, T_start=T_START)


def initial_bump(q):
    """Wide, smooth, strictly positive, and clear of both grid edges."""
    return np.exp(-(((q - 12.0) / 4.0) ** 2))


def advect(background, n_q=250, n_x=200, x_1=X_1):
    """Evolve the bump with the collision term switched off."""
    q = np.linspace(1e-2, Q_MAX, n_q)
    model = bz.Model(M_MU, 1e-10, 1.0, "b", background=background)
    model.changeGrid(np.linspace(X_0, x_1, n_x), q)
    model.add_collision(lambda T, q, f, f_eq: 0.0 * q)
    # initial_bump is the q^2 f shape; f_init takes the physical f
    result = model.solve_fBE(f_init=initial_bump(q) / q**2, solver_options=dict(SOLVER))
    return q, result.q2f[-1, :]


def shrink_factor(background, x_1=X_1):
    integral, _ = quad(
        lambda lnx: float(background.redshift_coeff(M_MU / np.exp(lnx))),
        np.log(X_0), np.log(x_1), limit=400,
    )
    return float(np.exp(-integral))


def exact(background, q, x_1=X_1):
    s = shrink_factor(background, x_1)
    F0 = CubicSpline(q, initial_bump(q), extrapolate=False)
    return np.nan_to_num(s**2 * F0(q / s), nan=0.0)


def relative_error(f, ref):
    return float(np.max(np.abs(f - ref)) / np.max(np.abs(ref)))


# -- the physical requirement -------------------------------------------------


def test_advected_distribution_stays_non_negative(reheating):
    """A phase-space density cannot be negative. The centred stencil reached -1.6%."""

    _, f = advect(reheating, n_q=500, x_1=X_STRESS)

    assert np.min(f) / np.max(f) > -1e-3


def test_refining_the_q_grid_cures_the_negativity(reheating):
    """The tell-tale of a scheme with no damping at the grid scale is that refining
    makes the negative excursion grow: the centred stencil went -0.7% -> -1.6% ->
    -1.8% across N_q 250, 500, 1000. Refinement must help, not hurt.

    Nothing is asserted at N_q = 250, where the compressed bump spans only about 2.6
    grid points. No linear scheme above first order can stay positive on a feature
    that far under-resolved, so demanding it there would be asking for the impossible.
    """

    excursions = [float(np.min(f) / np.max(f))
                  for _, f in (advect(reheating, n_q=n, x_1=X_STRESS)
                               for n in (250, 500, 1000))]

    assert excursions[1] >= excursions[0]
    assert excursions[2] >= excursions[0]
    assert min(excursions[1], excursions[2]) > -1e-9


# -- against the exact solution -----------------------------------------------


def test_matches_the_exact_solution_under_reheating(reheating):
    q, f = advect(reheating, x_1=X_ACCURATE)

    assert relative_error(f, exact(reheating, q, X_ACCURATE)) < 0.05


def test_error_shrinks_when_the_q_grid_is_refined(reheating):
    """A consistent scheme converges. The centred one drifted the wrong way."""

    coarse_q, coarse_f = advect(reheating, n_q=250, x_1=X_STRESS)
    fine_q, fine_f = advect(reheating, n_q=500, x_1=X_STRESS)

    coarse = relative_error(coarse_f, exact(reheating, coarse_q, X_STRESS))
    fine = relative_error(fine_f, exact(reheating, fine_q, X_STRESS))

    assert fine < coarse


# -- the case that already worked must keep working ---------------------------


def test_a_decoupled_thermal_population_keeps_its_comoving_number():
    """Without collisions Y = n/s is conserved, also while h_s changes through the QCD
    transition. redshift_coeff must be the log-derivative of the h_s in s; with gtilda
    taken from a separate spline Y drifted by 1.2%, independently of the grid."""

    q = np.linspace(1e-2, 25.0, 250)
    model = bz.Model(1.0, 0.0, 1.0, "b")
    model.changeGrid(np.geomspace(0.05, 20.0, 300), q)  # T from 20 GeV to 50 MeV
    model.add_collision(lambda T, q, f, f_eq: 0.0 * q)
    result = model.solve_fBE(f_init=model.species.f_eq(1.0, q), solver_options=dict(SOLVER))

    Y = result.density()
    assert np.max(np.abs(Y / Y[0] - 1)) < 2e-3


def test_standard_background_still_matches_the_exact_solution():
    standard = StandardCosmology()
    q, f = advect(standard)

    assert np.min(f) / np.max(f) > -1e-6
    assert relative_error(f, exact(standard, q)) < 0.05
