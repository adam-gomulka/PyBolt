"""The Model evolves X against the equilibrium of its own species."""

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.background import StandardCosmology
from PyBolt.processes import DecayToX, LeptonAnnihilationToAxionMB, PrimakoffScatteringMB
from PyBolt.results import q2_f_eq
from PyBolt.species import Species

M_MU = 0.10565
M_E = 0.000511
Q = np.linspace(0.01, 20.0, 250)


def test_the_fbe_tracks_a_massive_equilibrium():
    """A strong relaxation towards the f_eq the solver passes in pins Y to Y_eq(T),
    which falls with T for a massive X. This fails if f_eq is the massless one."""

    mass, g = 0.3, 1.0
    x = np.linspace(0.5, 10.0, 40)
    model = bz.Model(1.0, mass, g, "b", x=x, q=Q)
    H_t = StandardCosmology().H_t
    strength = 1e5  # relaxation rate per unit ln x

    model.add_collision(lambda T, q, f, f_eq: strength * 2 * g
                        * np.sqrt(q**2 + (mass / T) ** 2) * H_t(T) * (f_eq - f))
    result = model.solve_fBE(f_init=model.species.f_eq(1.0 / x[0], Q),
                             solver_options={"method": "LSODA", "rtol": 1e-8,
                                             "atol": 1e-30})

    Y_eq = np.array([model.species.Y_eq(T) for T in result.T])
    np.testing.assert_allclose(result.density(), Y_eq, rtol=1e-3)


def test_a_massive_equilibrium_function_needs_the_temperature():
    model = bz.Model(1.0, 0.3, 1.0, "b", q=Q)
    with pytest.raises(ValueError, match="T"):
        model.equilibriumFunction(Q)
    np.testing.assert_allclose(model.equilibriumFunction(Q, T=0.5),
                               Q**2 * model.species.f_eq(0.5, Q), rtol=1e-15)


def test_the_massless_equilibrium_function_is_unchanged():
    model = bz.Model(1.0, 0.0, 1.0, "b", q=Q)
    np.testing.assert_array_equal(model.equilibriumFunction(Q), q2_f_eq(Q, "b"))


def test_a_mass_negligible_over_the_whole_grid_needs_no_temperature():
    """mDM/T stays below MASSLESS_LIMIT on the default grid, so f_eq is the massless
    one and equilibriumFunction(q) falls back to it."""
    model = bz.Model(M_MU, 1e-10, 1.0, "b")
    np.testing.assert_array_equal(model.equilibriumFunction(Q), q2_f_eq(Q, "b"))


def decay():
    mu = M_E / M_MU
    return DecayToX(M_MU, 2.0, 1e-7, M_E, M_MU**4 * (1 - mu**2) ** 2 / 4)


@pytest.mark.parametrize("make", [decay, lambda: LeptonAnnihilationToAxionMB(M_MU, 2.0, 1e-7),
                                  lambda: PrimakoffScatteringMB(M_MU, 2.0, 1e-7)])
def test_built_in_rates_vanish_at_the_bound_species_equilibrium(make):
    """g = 2: the old massless g = 1 Y_x_eq would leave the rate at minus its
    production value."""

    process = make().bind_species(Species(0.0, 2.0, "b"))
    T = 0.05
    production = process.number_rate(T, 0.0)
    assert abs(process.number_rate(T, process.species.Y_eq(T))) < 1e-12 * abs(production)
