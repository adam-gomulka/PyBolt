"""Model with T-based processes: same answers as the legacy path, processes of any
mass, and warnings on the deprecated entry points."""

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.processes import (
    DecayToX,
    LeptonAnnihilationToAxionMB,
    PrimakoffScatteringMB,
    Process,
)

M_MU = 0.10565
M_E = 0.000511
X = np.linspace(0.01, 20.0, 60)
Q = np.linspace(0.03, 15.0, 30)
SOLVER_OPTIONS = {"method": "LSODA", "rtol": 1e-8, "atol": 1e-24, "lband": 2, "uband": 2}
# LSODA amplifies last-bit differences in the right-hand side up to its own rtol, so
# two mathematically identical setups agree to about that, not to machine precision.
SAME_SOLVE_RTOL = 1e-6


def decay(coupling=1e-7):
    mu = M_E / M_MU
    return DecayToX(M_MU, 2.0, coupling, M_E, M_MU**4 * (1 - mu**2) ** 2 / 4)


def model(m=M_MU, x=X):
    return bz.Model(m, 1e-10, 1.0, "b", x=x, q=Q)


def final_q2f(m):
    return m.solve_fBE(solver_options=SOLVER_OPTIONS).q2f[-1]


@pytest.fixture(scope="module")
def tabulated_pair():
    """Annihilation + Primakoff donors, tabulated once for this module."""
    return tuple(cls(M_MU, 2.0, 1e-7).tabulate(X, Q)
                 for cls in (LeptonAnnihilationToAxionMB, PrimakoffScatteringMB))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_decay_gives_the_same_fbe_solution_both_ways():
    legacy, new = model(), model()
    legacy.addCollisionTerm(decay().collisionTerm)
    new.add_process(decay())

    np.testing.assert_allclose(final_q2f(new), final_q2f(legacy), rtol=SAME_SOLVE_RTOL)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_tabulated_scattering_gives_the_same_fbe_solution_both_ways(tabulated_pair):
    legacy, new = model(), model()
    for donor in tabulated_pair:
        legacy.addCollisionTerm(donor.collisionTerm)
        new.add_process(type(donor)(M_MU, 2.0, 1e-7).adopt_table(donor))

    np.testing.assert_allclose(final_q2f(new), final_q2f(legacy), rtol=SAME_SOLVE_RTOL)


class OldStyleDecay(Process):
    """A user subclass written against the legacy interface, delegating to DecayToX."""

    def __init__(self):
        super().__init__(M_MU, 2.0, 1e-7)
        self._inner = decay()

    def collisionTerm(self, x, q, f, feq):
        return self._inner.collision(self._m1 / x, q, f / q**2, feq / q**2)

    def rate(self, x, Y):
        return self._inner.number_rate(self._m1 / x, Y)


def test_an_old_style_process_works_through_add_process():
    old, new = model(), model()
    old.add_process(OldStyleDecay())
    new.add_process(decay())

    with pytest.warns(DeprecationWarning, match="collisionTerm"):
        got = final_q2f(old)

    np.testing.assert_allclose(got, final_q2f(new), rtol=SAME_SOLVE_RTOL)


def test_processes_need_not_share_the_model_mass():
    """x = m/T only sets the integration variable: m = 1 GeV with muon processes
    matches m = m_mu when both runs cover the same temperatures."""

    native = model(m=M_MU, x=X)
    rescaled = model(m=1.0, x=X / M_MU)  # T = 1/x' = m_mu/x
    native.add_process(decay())
    rescaled.add_process(decay())

    np.testing.assert_allclose(final_q2f(rescaled), final_q2f(native), rtol=1e-4)


def test_add_process_refuses_a_plain_function():
    with pytest.raises(TypeError, match="add_collision"):
        model().add_process(lambda T, q, f, f_eq: np.zeros_like(q))


def test_add_collision_takes_the_physical_distribution():
    seen = {}

    def term(T, q, f, f_eq):
        seen.update(T=T, f_eq=f_eq)
        return np.zeros_like(q)

    m = model()
    m.add_collision(term)
    m.solve_fBE(solver_options=SOLVER_OPTIONS)

    # LSODA may evaluate slightly past the end of the interval, hence the margin.
    assert 0.9 * M_MU / X[-1] <= seen["T"] <= M_MU / X[0]
    np.testing.assert_allclose(seen["f_eq"], m.species.f_eq(seen["T"], Q), rtol=1e-14)


def test_add_collision_term_is_deprecated():
    with pytest.warns(DeprecationWarning, match="add_process"):
        model().addCollisionTerm(lambda x, q, f, feq: np.zeros_like(q))


X_NBE = np.linspace(0.01, 20.0, 40)


def test_decay_gives_the_same_yield_both_ways():
    """Both paths evaluate the rate at the same T. They still differ at the solver's
    tolerance: the legacy process is unbound (a massless X) and the added one carries
    the model's mDM = 1e-10, which is enough to change Radau's step sequence. The
    difference scales with rtol (5e-7 at 1e-6, 7e-11 at 1e-10), so it is checked at a
    tight rtol."""
    legacy, new = model(x=X_NBE), model(x=X_NBE)
    new.add_process(decay())
    options = {"rtol": 1e-10}

    with pytest.warns(DeprecationWarning):
        Y_legacy = legacy.solve_nBE(X_NBE, decay().rate, 0.0, solver_options=options).Y
    Y_new = new.solve_nBE(X_NBE, Y0=0.0, solver_options=options).Y

    np.testing.assert_allclose(Y_new, Y_legacy, rtol=1e-9)


def test_the_yield_does_not_depend_on_the_model_mass():
    native = model(m=M_MU, x=X_NBE)
    rescaled = model(m=1.0, x=X_NBE / M_MU)
    native.add_process(decay())
    rescaled.add_process(decay())

    np.testing.assert_allclose(rescaled.solve_nBE(X_NBE / M_MU).Y,
                               native.solve_nBE(X_NBE).Y, rtol=1e-4)


def test_solve_nbe_sums_every_registered_process():
    one, two = model(x=X_NBE), model(x=X_NBE)
    one.add_process(decay(coupling=2e-7))      # rate ~ coupling^2: 4x
    two.add_process(decay())
    two.add_process(decay())
    two.add_process(decay())
    two.add_process(decay())

    # 4 x rate vs rate summed four times: equal up to rounding, which Radau's
    # adaptive steps amplify a little.
    np.testing.assert_allclose(two.solve_nBE(X_NBE).Y, one.solve_nBE(X_NBE).Y, rtol=1e-5)


def test_solve_nbe_without_processes_or_rate_is_refused():
    with pytest.raises(ValueError, match="add_process"):
        model().solve_nBE(X_NBE)


def test_passing_a_rate_is_deprecated():
    with pytest.warns(DeprecationWarning, match="add_process"):
        model().solve_nBE(X_NBE, lambda x_, Y_: 0.0 * Y_, 1e-10)


def test_registering_an_old_style_process_warns_at_the_callers_line():
    """The per-call warnings are attributed to PyBolt, which Python hides by default;
    this one must land on the user's own line."""
    with pytest.warns(DeprecationWarning, match="OldStyleDecay") as record:
        model().add_process(OldStyleDecay())

    ours = [w for w in record if "OldStyleDecay" in str(w.message)]
    assert ours and ours[0].filename == __file__
    assert "collision(T, q, f, f_eq)" in str(ours[0].message)
    assert "number_rate(T, Y)" in str(ours[0].message)


def test_registering_a_new_style_process_does_not_warn(recwarn):
    model().add_process(decay())
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_renamed_collision_is_refused_by_the_legacy_entry_point():
    with pytest.raises(TypeError, match="add_process"):
        model().addCollisionTerm(decay().collision)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_renamed_rate_is_refused_by_the_legacy_entry_point():
    with pytest.raises(TypeError, match="add_process"):
        model(x=X_NBE).solve_nBE(X_NBE, decay().number_rate, 0.0)


def test_a_legacy_method_is_refused_by_add_collision():
    with pytest.raises(TypeError, match="add_process"):
        model().add_collision(decay().collisionTerm)


def test_solve_nbe_docs_say_registered_processes_are_not_used_with_rate():
    assert "not used" in bz.Model.solve_nBE.__doc__
    with pytest.warns(DeprecationWarning, match="not used") as record:
        m = model()
        m.add_process(decay())
        m.solve_nBE(X_NBE, lambda x_, Y_: 0.0 * Y_, 1e-10)
    assert record


def test_the_three_registration_kinds_add_up_on_one_model():
    zeros = lambda *args: np.zeros(Q.size)
    mixed, plain = model(), model()
    plain.add_process(decay())
    mixed.add_process(decay())
    mixed.add_collision(zeros)
    with pytest.warns(DeprecationWarning, match="add_process"):
        mixed.addCollisionTerm(zeros)

    np.testing.assert_allclose(final_q2f(mixed), final_q2f(plain), rtol=SAME_SOLVE_RTOL)


def test_an_old_style_process_with_another_mass_matches_the_new_style():
    old = model(m=1.0, x=X / M_MU)
    new = model(m=1.0, x=X / M_MU)
    with pytest.warns(DeprecationWarning):
        old.add_process(OldStyleDecay())
        got = final_q2f(old)
    new.add_process(decay())

    np.testing.assert_allclose(got, final_q2f(new), rtol=1e-4)
