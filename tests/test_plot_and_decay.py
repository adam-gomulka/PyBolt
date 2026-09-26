"""plotFinalPDF normalisation and DecayToX at large x."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.processes import DecayToX


@pytest.mark.parametrize("g_dof, p_type", [(1.0, "b"), (2.0, "f"), (3.0, "m")])
def test_equilibrium_curve_has_the_same_density_as_the_solution(g_dof, p_type):
    q = np.linspace(0.1, 15.0, 60)
    model = bz.Model(1.0, 1e-10, g_dof, p_type, np.linspace(1.0, 2.0, 3), q)
    model._f = np.outer(np.ones(3), 0.3 * q**2 * np.exp(-0.7 * q))

    _, ax, lines = model.plotFinalPDF(show=False)

    eq = lines["Equilibrium"].get_ydata()
    assert np.trapezoid(eq, q) == pytest.approx(np.trapezoid(model._f[-1], q))
    assert len(ax.get_legend().get_texts()) == 2


def test_decay_term_survives_large_x():
    """exp(-E) is far below machine epsilon here, but the term must not vanish."""
    decay = DecayToX(0.10565, 2.0, 1e-8, 0.000511, 1.0)
    q = np.linspace(1.0, 10.0, 10)
    feq = q**2 / np.expm1(q)

    C = decay.collisionTerm(50.0, q, np.zeros_like(q), feq)

    assert np.all(np.isfinite(C))
    assert np.all(C > 0.0)  # production when f < f_eq
