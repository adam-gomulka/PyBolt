"""Number-density freeze-out of a thermal relic."""

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.constants import CM3_PER_S_IN_GEV_MINUS2, MPL
from PyBolt.cosmology import g_rho
from PyBolt.processes import SelfAnnihilationNBE, s_p_wave
from PyBolt.species import Species

MASS = 100.0
G = 2.0
SIGMA_V = 2.2e-26 / CM3_PER_S_IN_GEV_MINUS2  # s-wave 2.2e-26 cm^3/s, in GeV^-2
X = np.linspace(1.0, 1000.0, 2000)


def test_the_cross_section_conversion():
    assert SIGMA_V == pytest.approx(1.8846e-9, rel=1e-4)


def test_s_p_wave():
    assert s_p_wave(1e-9, 2e-9, 100.0)(5.0) == pytest.approx(1e-9 + 6 * 2e-9 * 5.0 / 100.0)


def test_the_rate_vanishes_in_equilibrium():
    process = SelfAnnihilationNBE(s_p_wave(SIGMA_V, 0.0, MASS)).bind_species(
        Species(MASS, G, "f"))
    T = MASS / 10.0
    production = process.number_rate(T, 0.0)
    assert abs(process.number_rate(T, process.species.Y_eq(T))) < 1e-12 * production


def test_the_rate_needs_a_massive_species():
    with pytest.raises(ValueError, match="massive"):
        SelfAnnihilationNBE(s_p_wave(SIGMA_V, 0.0, MASS)).number_rate(1.0, 0.0)


def test_the_phase_space_term_is_not_implemented():
    process = SelfAnnihilationNBE(s_p_wave(SIGMA_V, 0.0, MASS))
    q = np.linspace(0.1, 10.0, 5)
    with pytest.raises(NotImplementedError, match="solve_nBE"):
        process.collision(1.0, q, np.zeros_like(q), np.zeros_like(q))


def test_the_legacy_x_based_wrappers_are_refused():
    """The process has no m1 to turn x into T; rate(x, Y) used to give NaN."""
    process = SelfAnnihilationNBE(s_p_wave(SIGMA_V, 0.0, MASS)).bind_species(
        Species(MASS, G, "f"))
    q = np.linspace(0.1, 10.0, 5)
    with pytest.raises(NotImplementedError, match="number_rate"):
        process.rate(10.0, 0.0)
    with pytest.raises(NotImplementedError, match="solve_nBE"):
        process.collisionTerm(10.0, q, np.zeros_like(q), np.zeros_like(q))


def test_a_p_wave_rate_grows_linearly_with_T():
    """With a = 0, <sigma v> = 6 b T / m, so number_rate(T, 0) = <sigma v> n_eq^2 is
    T n_eq(T)^2 times the same constant at every T."""
    sigma_v = s_p_wave(0.0, SIGMA_V, MASS)
    process = SelfAnnihilationNBE(sigma_v).bind_species(Species(MASS, G, "f"))
    temperatures = (MASS / 10.0, MASS / 20.0)
    for T in temperatures:
        assert process.number_rate(T, 0.0) / (
            sigma_v(T) * process.species.n_eq(T) ** 2) == pytest.approx(1.0, rel=1e-12)
    T1, T2 = temperatures
    assert sigma_v(T1) / T1 == pytest.approx(sigma_v(T2) / T2, rel=1e-12)


def freeze_out():
    model = bz.Model(MASS, MASS, G, "f")
    model.add_process(SelfAnnihilationNBE(s_p_wave(SIGMA_V, 0.0, MASS)))
    return model, model.solve_nBE(X, Y0=model.species.Y_eq(MASS / X[0]))


def test_Y_tracks_equilibrium_before_freeze_out():
    model, result = freeze_out()
    i = int(np.argmin(np.abs(X - 5.0)))  # compare on the grid itself
    assert result.Y[i] == pytest.approx(model.species.Y_eq(MASS / X[i]), rel=1e-3)


def test_the_relic_density_matches_the_semi_analytic_estimate():
    """Kolb & Turner: x_f = ln(0.038 g M_Pl m <sv> / sqrt(g* x_f)) and
    Omega h^2 = 1.07e9 GeV^-1 x_f / (sqrt(g*) M_Pl <sv>). For a 100 GeV Majorana
    fermion annihilating with 2.2e-26 cm^3/s the literature value is about 0.11
    (Steigman, Dasgupta and Beacom 2012)."""

    _, result = freeze_out()
    x_f = 20.0
    for _ in range(20):
        x_f = np.log(0.038 * G * MPL * MASS * SIGMA_V / np.sqrt(g_rho(MASS / x_f) * x_f))
    estimate = 1.07e9 * x_f / (np.sqrt(g_rho(MASS / x_f)) * MPL * SIGMA_V)

    assert result.omega_h2() == pytest.approx(estimate, rel=0.03)
