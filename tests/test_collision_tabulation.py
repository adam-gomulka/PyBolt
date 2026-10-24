"""Precomputing the f-independent part of the collision term.

The ``ek`` integral inside ``LeptonAnnihilationToAxionMB.collisionTerm`` and
``PrimakoffScatteringMB.collisionTerm`` runs over the *bath* particle's energy, and
the bath is held at equilibrium. So the integral depends on ``x`` and ``q`` only --
never on ``f``, and never on the coupling, which sits outside it in the prefactor.
The distribution enters afterwards, through the ``(1 - f/feq)`` factor.

That makes the expensive part cacheable. ``tabulate`` precomputes it on a log-spaced
``x`` grid and interpolates, and the tests below are pinning tests: they compare the
tabulated collision term against the live adaptive-quadrature one in the same
interpreter, which is a far stronger check than a stored array.

Tolerance is ``rtol=1e-6``, matching the ``rtol`` the fBE itself is solved at in
``fBE_LFC.py`` -- interpolating more accurately than the ODE solver integrates would
buy nothing.

The companion ``atol`` is not slack, it is a statement about the reference. Re-running
the adaptive quadrature with ``epsabs=epsrel=1e-13`` instead of the default moves the
answer by up to 5.6e-8 of the peak collision term, so the thing being pinned against
is itself only self-consistent at that level and no test can honestly demand better.
Two effects contribute: ``quad``'s default ``epsrel`` of 1.49e-8, and -- at the
smallest ``q`` -- the cancellation documented in
``test_primakoff_small_q_is_cancellation_limited``. The floor is set at 1e-7 of the
peak, which clears both while leaving ``rtol`` in charge of every point that carries
weight in the comoving density.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from PyBolt.processes import LeptonAnnihilationToAxionMB, PrimakoffScatteringMB


M_MUON = 0.10565  # GeV
G_LEPTON = 2.0
COUPLING = 1e-8  # 1/f_a

# The production grids from fBE_LFC.py, shortened in q so the adaptive reference
# stays affordable to compute inside a test.
Q = np.linspace(1e-2, 20.0, 40)
X_RANGE = np.array([1e-3, 30.0])  # ratio=1000 start, X_FIN

# x values deliberately off the tabulation nodes, spanning the full solve range.
X_PROBE = [1.7e-3, 8.3e-3, 0.047, 0.31, 1.4, 6.8, 23.0]


def feq_boson(q):
    """The p_type='b' equilibrium function the solver passes in."""

    return q**2 / (np.exp(q) - 1.0)


def assert_matches(got, expected, where):
    """Agree to 1e-6 relatively, or to 1e-7 of the peak, whichever is looser.

    See the module docstring: 1e-7 of the peak is the level at which the adaptive
    reference agrees with itself.
    """

    floor = 1e-7 * np.max(np.abs(expected))
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=floor,
                               err_msg=f"mismatch at {where}")


@pytest.mark.parametrize("process_cls", [LeptonAnnihilationToAxionMB, PrimakoffScatteringMB])
def test_tabulated_collision_term_matches_adaptive_quadrature(process_cls):
    reference = process_cls(M_MUON, G_LEPTON, COUPLING, False)
    tabulated = process_cls(M_MUON, G_LEPTON, COUPLING, False)
    tabulated.tabulate(X_RANGE, Q)

    feq = feq_boson(Q)
    f = 0.3 * feq  # partially populated, so the (1 - f/feq) factor is not trivial

    for x in X_PROBE:
        expected = reference.collisionTerm(x, Q, f, feq)
        got = tabulated.collisionTerm(x, Q, f, feq)
        assert_matches(got, expected, f"x={x}")


@pytest.mark.parametrize("process_cls", [LeptonAnnihilationToAxionMB, PrimakoffScatteringMB])
def test_a_table_built_at_one_coupling_serves_another(process_cls):
    """The coupling sits in the prefactor, outside the integral, so one table does
    for a whole f_a scan -- which is the point, since fBE_LFC.py sweeps 100 of them
    on a fixed grid."""

    donor = process_cls(M_MUON, G_LEPTON, COUPLING, False).tabulate(X_RANGE, Q)

    borrowed = process_cls(M_MUON, G_LEPTON, 4.7e-9, False).adopt_table(donor)
    reference = process_cls(M_MUON, G_LEPTON, 4.7e-9, False)

    feq = feq_boson(Q)
    f = 0.3 * feq

    for x in X_PROBE:
        assert_matches(borrowed.collisionTerm(x, Q, f, feq),
                       reference.collisionTerm(x, Q, f, feq), f"x={x}")


def test_tabulation_preserves_the_f_dependence():
    """Only the kernel is cached, never the whole collision term.

    Caching ``collisionTerm`` itself would freeze the ``(1 - f/feq)`` factor and
    quietly turn the run into pure freeze-in with no back-reaction, which is exactly
    the approximation ``simplify=True`` makes deliberately. This is the guard
    against making it by accident.
    """

    process = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False)
    process.tabulate(X_RANGE, Q)

    feq = feq_boson(Q)
    x = 1.4

    empty = process.collisionTerm(x, Q, np.zeros_like(Q), feq)
    half = process.collisionTerm(x, Q, 0.5 * feq, feq)
    equilibrated = process.collisionTerm(x, Q, feq, feq)

    np.testing.assert_allclose(half, 0.5 * empty, rtol=1e-12)
    np.testing.assert_allclose(equilibrated, np.zeros_like(Q), atol=1e-300)


@pytest.mark.parametrize("process_cls", [LeptonAnnihilationToAxionMB, PrimakoffScatteringMB])
def test_the_simplified_collision_term_is_tabulated_too(process_cls):
    """simplify=True selects a Maxwell-Boltzmann bath, a different integrand."""

    reference = process_cls(M_MUON, G_LEPTON, COUPLING, True)
    tabulated = process_cls(M_MUON, G_LEPTON, COUPLING, True).tabulate(X_RANGE, Q)

    feq = feq_boson(Q)
    f = np.zeros_like(Q)

    for x in X_PROBE:
        assert_matches(tabulated.collisionTerm(x, Q, f, feq),
                       reference.collisionTerm(x, Q, f, feq), f"x={x}")


def test_a_table_is_refused_for_the_q_grid_it_was_not_built_for():
    """The table is one spline per q node, so it is meaningless on another grid."""

    process = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False)
    process.tabulate(X_RANGE, Q)

    other_q = np.linspace(1e-2, 20.0, 41)

    with pytest.raises(ValueError, match="different q grid"):
        process.collisionTerm(1.0, other_q, np.zeros_like(other_q), feq_boson(other_q))


def collision_at(process, x):
    return process.collision(M_MUON / x, Q, np.zeros_like(Q), feq_boson(Q))


@pytest.mark.parametrize("x", [1e-4, 40.0])
def test_a_table_is_refused_outside_its_x_range(x):
    """The spline would extrapolate log I silently, e.g. on a grid extended after
    tabulate() or a table built on a model's x for a process of another mass."""

    process = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False)
    process.tabulate(X_RANGE, Q)

    with pytest.raises(ValueError, match="outside the kernel table"):
        collision_at(process, x)


def test_a_table_serves_the_margin_past_its_x_range():
    """LSODA steps slightly past the end of the interval; the margin is for that."""

    process = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False)
    process.tabulate(X_RANGE, Q)

    assert np.all(np.isfinite(collision_at(process, 1.01 * X_RANGE[-1])))


def test_an_adopted_table_keeps_its_x_range():
    donor = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False).tabulate(X_RANGE, Q)
    borrower = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, 2 * COUPLING, False)
    borrower.adopt_table(donor)

    with pytest.raises(ValueError, match="outside the kernel table"):
        collision_at(borrower, 40.0)


def test_a_table_is_refused_across_different_simplify_settings():
    donor = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, True).tabulate(X_RANGE, Q)
    borrower = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False)

    with pytest.raises(ValueError, match="simplify"):
        borrower.adopt_table(donor)


def test_a_table_is_refused_across_different_processes():
    donor = LeptonAnnihilationToAxionMB(M_MUON, G_LEPTON, COUPLING, False).tabulate(X_RANGE, Q)
    borrower = PrimakoffScatteringMB(M_MUON, G_LEPTON, COUPLING, False)

    with pytest.raises(TypeError, match="integrands differ"):
        borrower.adopt_table(donor)


def test_primakoff_small_q_is_cancellation_limited():
    """A precision defect in the Primakoff integrand, recorded rather than fixed.

    ``s_integral(b + r) - s_integral(b - r)`` is a difference of two nearly equal
    numbers: at ``q = 0.01`` the ratio ``r/b`` is about 1e-11, so the subtraction
    throws away eleven of the sixteen digits available and the result carries ~1e-5
    relative noise. It is what forces the ``atol`` floor in ``assert_matches``.

    This is pre-existing -- the expression is unchanged from before the kernel was
    factored out -- and harmless in practice, because the affected points sit
    several orders of magnitude below the peak and carry no weight in the comoving
    density. If this test ever fails because the spread collapsed, someone has
    rewritten the difference stably (``log1p`` on ``2r/(b - r)`` and friends): that
    is a good thing, and the floor in ``assert_matches`` can come down with it.
    """

    process = PrimakoffScatteringMB(M_MUON, G_LEPTON, COUPLING, False)
    x = 6.8

    def reduced_integral(q_i, eps):
        return quad(process._reduced_integrand, 0.0, np.inf,
                    args=(q_i, x * x, x), epsabs=eps, epsrel=eps)[0]

    def sensitivity(q_i):
        return abs(reduced_integral(q_i, 1e-12) / reduced_integral(q_i, 1.49e-8) - 1.0)

    assert sensitivity(Q[0]) > 1e-6, "the small-q cancellation appears to be gone"
    assert sensitivity(Q[10]) < 1e-10, "a healthy q should be insensitive to quad's tolerance"
