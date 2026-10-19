"""DecayToX for an X of any mass and statistics: exact kinematics."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from PyBolt import boltzmann_solver as bz
from PyBolt.processes import DecayToX, kallen
from PyBolt.species import Species

M_TAU = 1.77686
M_MU = 0.10565
M_E = 0.000511
COUPLING = 1e-7
MSQ = 1.0
X_VALUES = (0.1, 1.0, 5.0, 20.0)
Q_VALUES = np.array([0.05, 0.5, 2.0, 10.0])


def tau_decay(mu_X=None, statistics="b"):
    process = DecayToX(M_TAU, 2.0, COUPLING, M_MU, MSQ)
    if mu_X is not None:
        process.bind_species(Species(mu_X * M_TAU, 1.0, statistics))
    return process


def f_FD(E):
    return expit(-E)


def gain_direct(x, q, mu, mu_X):
    """int f1 (1 - f2) dE1 over the parent energies kinematics allows, by quad, in
    units of T, with the limits written in their textbook (cancelling) form."""
    E_X = np.sqrt(q * q + (mu_X * x) ** 2)
    Delta = 1 + mu_X**2 - mu**2
    if mu_X == 0.0:
        lo, hi = Delta * x * x / (4 * q) + q / Delta, np.inf
    else:
        root = np.sqrt(Delta**2 - 4 * mu_X**2)
        lo = (Delta * E_X - q * root) / (2 * mu_X**2)
        hi = (Delta * E_X + q * root) / (2 * mu_X**2)
    # The integrand lives within O(1) of lo and is below e^-800 beyond lo + 800, so
    # capping the (huge, for small mu_X) upper limit leaves the result unchanged.
    hi = min(hi, lo + 800.0)
    points = [p for p in (lo + 1.0, lo + 10.0) if p < hi]
    return quad(lambda E: f_FD(E) * (1 - f_FD(E - E_X)), lo, hi, points=points,
                epsabs=0.0, epsrel=1e-12, limit=200)[0]


def prefactor(x, q):
    """The prefactor of DecayToX.collision, unchanged from the massless code."""
    return 2 * 2.0 * COUPLING**2 * MSQ * x / M_TAU / 8 / np.pi / q


@pytest.mark.parametrize("statistics", ["b", "f", "m"])
@pytest.mark.parametrize("mu_X", [0.0, 0.01, 0.3])
def test_production_matches_the_direct_energy_integral(mu_X, statistics):
    """At f = 0 the gain is prefactor * int f1 (1 - f2), whatever X's statistics."""
    process = tau_decay(mu_X, statistics)
    mu = M_MU / M_TAU
    for x in X_VALUES:
        T = M_TAU / x
        f_eq = process.species.f_eq(T, Q_VALUES)
        got = process.collision(T, Q_VALUES, np.zeros_like(Q_VALUES), f_eq)
        for q, value in zip(Q_VALUES, got):
            expected = prefactor(x, q) * gain_direct(x, q, mu, mu_X)
            if expected < 1e-280:
                continue
            # The capped reference agrees to ~5e-12 (worst case statistics "f",
            # mu_X = 0.01, x = 20, q = 10); 1e-9 leaves margin for quad and libm.
            assert value == pytest.approx(expected, rel=1e-9), (x, q)


@pytest.mark.parametrize("statistics", ["b", "f", "m"])
def test_the_collision_vanishes_in_equilibrium(statistics):
    process = tau_decay(0.3, statistics)
    f_eq = process.species.f_eq(0.4, Q_VALUES)
    np.testing.assert_array_equal(process.collision(0.4, Q_VALUES, f_eq, f_eq), 0.0)


@pytest.mark.parametrize("statistics", ["b", "f", "m"])
def test_the_collision_is_linear_in_the_distribution(statistics):
    """The exact bracket is (1 +- f) - e^E f = 1 - f/f_eq."""
    process = tau_decay(0.3, statistics)
    f_eq = process.species.f_eq(0.4, Q_VALUES)
    empty = process.collision(0.4, Q_VALUES, np.zeros_like(Q_VALUES), f_eq)
    np.testing.assert_allclose(process.collision(0.4, Q_VALUES, 0.3 * f_eq, f_eq),
                               0.7 * empty, rtol=1e-12)


def test_a_tiny_mass_is_continuous_with_the_massless_decay():
    massless, tiny = tau_decay(), tau_decay(1e-6)
    for x in (0.1, 1.0, 5.0):
        T = M_TAU / x
        f_eq = 1.0 / np.expm1(Q_VALUES)
        np.testing.assert_allclose(
            tiny.collision(T, Q_VALUES, np.zeros_like(Q_VALUES), tiny.species.f_eq(T, Q_VALUES)),
            massless.collision(T, Q_VALUES, np.zeros_like(Q_VALUES), f_eq), rtol=1e-5)


def test_the_width_follows_the_kallen_function():
    mu = M_MU / M_TAU
    msq = COUPLING**2 * MSQ
    assert tau_decay()._width() == pytest.approx(msq * (1 - mu**2) / M_TAU / 16 / np.pi,
                                                 rel=1e-14)
    assert tau_decay(0.3)._width() == pytest.approx(
        msq * np.sqrt(kallen(1.0, mu**2, 0.09)) / M_TAU / 16 / np.pi, rel=1e-14)


def test_a_kinematically_closed_decay_is_refused():
    with pytest.raises(ValueError, match="closed"):
        DecayToX(M_MU, 2.0, COUPLING, M_E, MSQ).bind_species(Species(0.2))


def test_the_kinematic_threshold_itself_is_closed():
    # m2 + m_X must not round below m1, or this would bind a barely open decay
    # rather than probe the threshold itself.
    assert M_E + (M_MU - M_E) >= M_MU
    with pytest.raises(ValueError, match="closed"):
        DecayToX(M_MU, 2.0, COUPLING, M_E, MSQ).bind_species(Species(M_MU - M_E))


def test_the_massive_rate_vanishes_at_equilibrium_and_scales_with_the_width():
    p = tau_decay(0.3)
    T = M_TAU / 3
    assert abs(p.number_rate(T, p.species.Y_eq(T))) < 1e-12 * p.number_rate(T, 0.0)
    assert p.number_rate(T, 0.0) / tau_decay().number_rate(T, 0.0) == pytest.approx(
        p._width() / tau_decay()._width(), rel=1e-12)


def test_massive_X_number_and_phase_space_yields_agree():
    """Same tolerance as the massless test_nbe_and_fbe_yields_agree_roughly."""
    mu = M_E / M_MU
    x = np.linspace(0.01, 20.0, 500)
    q = np.linspace(0.01, 20.0, 250)

    def model():
        m = bz.Model(M_MU, 0.3 * M_MU, 1.0, "b", x=x, q=q)
        m.add_process(DecayToX(M_MU, 2.0, 1e-8, M_E, M_MU**4 * (1 - mu**2) ** 2 / 4))
        return m

    Y_fbe = model().solve_fBE(solver_options={"method": "LSODA", "rtol": 1e-6,
                                              "atol": 1e-24, "lband": 2,
                                              "uband": 2}).density()[-1]
    Y_nbe = model().solve_nBE(x).Y[-1]
    assert Y_fbe == pytest.approx(Y_nbe, rel=0.2)


@pytest.mark.parametrize("z", [300.0, 600.0])
def test_the_massive_rate_is_linear_in_Y_deep_in_the_non_relativistic_regime(z):
    """At m_X/T = 600, Y_eq has not underflowed yet; the scaled form must give
    the same rate as 1 - Y/Y_eq. (At z = 600 the production factor e^{-m1/T}
    itself underflows, so z = 300 is where both sides are non-zero.)"""
    process = DecayToX(M_TAU, 2.0, COUPLING, M_MU, MSQ).bind_species(Species(1.0))
    T = 1.0 / z
    Y_eq = process.species.Y_eq(T)
    assert Y_eq > 0.0
    assert process.number_rate(T, 0.5 * Y_eq) == pytest.approx(
        0.5 * process.number_rate(T, 0.0), rel=1e-10)


def test_the_massive_rate_stays_finite_once_Y_eq_underflows():
    """At m_X/T = 1000, n_eq underflows to 0; the inverse decays, which per X go
    like e^{-(m1 - m_X)/T}, must stay finite rather than give -inf * 0 = NaN."""
    process = DecayToX(M_TAU, 2.0, COUPLING, M_MU, MSQ).bind_species(Species(1.0))
    T = 1.0 / 1000.0
    assert process.species.n_eq(T) == 0.0
    assert np.isfinite(process.number_rate(T, 1e-20))


def test_a_massive_X_nbe_stays_finite_far_into_the_non_relativistic_regime():
    """T_end = 1.2 MeV stays above the dof table; m_X/T_end ~ 833 underflowed
    Y_eq in the old 1 - Y/Y_eq form."""
    x = np.linspace(0.1, M_TAU / 1.2e-3, 400)
    model = bz.Model(M_TAU, 1.0, 1.0, "b", x=x, q=np.linspace(0.1, 20.0, 10))
    model.add_process(DecayToX(M_TAU, 2.0, 1e-8, M_MU, 1.0))
    result = model.solve_nBE(x)
    assert np.all(np.isfinite(result.Y))
