"""Species: the equilibrium distribution, number density and abundance of X."""

import numpy as np
import pytest
from scipy.integrate import quad

from PyBolt.cosmology import Y_x_eq, s_ent
from PyBolt.species import Species

Q = np.linspace(0.01, 20.0, 50)
STATISTICS = ("b", "f", "m")


def f_direct(q, z, statistics):
    """Equilibrium distribution at E/T = sqrt(q^2 + z^2), written independently."""
    E = np.sqrt(q * q + z * z)
    return {"b": 1.0 / np.expm1(E), "f": 1.0 / (np.exp(E) + 1.0), "m": np.exp(-E)}[statistics]


def n_direct(z, g, statistics, T=1.0):
    integral = quad(lambda q: q * q * f_direct(q, z, statistics), 0.0, np.inf,
                    epsabs=0.0, epsrel=1e-12, limit=200)[0]
    return g * T**3 * integral / (2 * np.pi**2)


@pytest.mark.parametrize("T", [0.01, 1.0, 100.0])
def test_the_massless_boson_reproduces_Y_x_eq(T):
    assert Species().Y_eq(T) == pytest.approx(float(Y_x_eq(T)), rel=1e-12)


def test_the_massless_boson_f_eq_is_bose_einstein():
    np.testing.assert_allclose(Species().f_eq(1.0, Q), 1.0 / np.expm1(Q), rtol=1e-12)


@pytest.mark.parametrize("statistics", STATISTICS)
def test_f_eq_of_a_massive_species(statistics):
    species = Species(mass=3.0, g=2.0, statistics=statistics)
    np.testing.assert_allclose(species.f_eq(2.0, Q), f_direct(Q, 1.5, statistics),
                               rtol=1e-12)


@pytest.mark.parametrize("z", [0.01, 0.5, 1.0, 3.0, 30.0])
@pytest.mark.parametrize("statistics", STATISTICS)
def test_n_eq_matches_direct_quadrature(statistics, z):
    species = Species(mass=z, g=2.0, statistics=statistics)
    assert species.n_eq(1.0) == pytest.approx(n_direct(z, 2.0, statistics), rel=1e-8)


@pytest.mark.parametrize("statistics", ["b", "f"])
def test_series_and_quadrature_agree_at_the_crossover(statistics):
    """m/T = 1 separates the Bessel series (above) from quadrature (below)."""
    species = Species(mass=1.0, g=2.0, statistics=statistics)
    below, above = species.n_eq(1.0 / (1.0 - 1e-9)), species.n_eq(1.0 / (1.0 + 1e-9))
    assert above == pytest.approx(below, rel=1e-8)


@pytest.mark.parametrize("statistics", STATISTICS)
def test_a_tiny_mass_matches_the_massless_species(statistics):
    """Below MASSLESS_LIMIT the closed massless forms are used; just above, quadrature."""
    massless = Species(0.0, 2.0, statistics).n_eq(1.0)
    assert Species(1e-7, 2.0, statistics).n_eq(1.0) == pytest.approx(massless, rel=1e-12)
    assert Species(1e-5, 2.0, statistics).n_eq(1.0) == pytest.approx(massless, rel=1e-9)


@pytest.mark.parametrize("statistics", STATISTICS)
def test_the_non_relativistic_limit(statistics):
    """n -> g (mT/2pi)^{3/2} e^{-m/T} (1 + 15/(8 m/T)) at m/T = 30."""
    z = 30.0
    expected = 2.0 * (z / (2 * np.pi)) ** 1.5 * np.exp(-z) * (1 + 15 / (8 * z))
    assert Species(z, 2.0, statistics).n_eq(1.0) == pytest.approx(expected, rel=2e-3)


def test_Y_eq_is_n_eq_over_the_entropy_density():
    species = Species(5.0, 2.0, "f")
    assert species.Y_eq(1.3) == pytest.approx(species.n_eq(1.3) / float(s_ent(1.3)),
                                              rel=1e-14)


@pytest.mark.parametrize("kwargs", [{"mass": -1.0}, {"g": 0.0}, {"statistics": "B"}])
def test_invalid_fields_are_refused(kwargs):
    with pytest.raises(ValueError):
        Species(**kwargs)


def test_species_compare_by_value_and_hash():
    assert Species(1.0, 2.0, "f") == Species(1.0, 2.0, "f")
    assert Species(1.0, 2.0, "f") != Species(1.0, 2.0, "b")
    assert len({Species(1.0, 2.0, "f"), Species(1.0, 2.0, "f")}) == 1
