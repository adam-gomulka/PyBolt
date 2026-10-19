"""Result objects of solve_fBE and solve_nBE: self-contained and immutable."""

import dataclasses

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from PyBolt.background import StandardCosmology
from PyBolt.results import FBEResult, SolverInfo, q2_f_eq

X = np.linspace(1.0, 2.0, 3)
Q = np.linspace(0.1, 15.0, 60)
INFO = SolverInfo(method="LSODA", options={"method": "LSODA"}, status=0,
                  message="ok", nfev=1, njev=0, nlu=0, elapsed=0.0)


def fbe_result(q2f=None, g_dof=1.0, p_type="b", m=1.0):
    if q2f is None:
        q2f = np.outer(np.ones(X.size), 0.3 * Q**2 * np.exp(-0.7 * Q))
    return FBEResult(x=X, q=Q, q2f=q2f, m=m, mDM=1e-10, g_dof=g_dof, p_type=p_type,
                     background=StandardCosmology(), info=INFO)


# -- q2_f_eq and FBEResult ----------------------------------------------------


@pytest.mark.parametrize("p_type, expected", [
    ("b", Q**2 / (np.exp(Q) - 1.0)),
    ("f", Q**2 / (np.exp(Q) + 1.0)),
    ("m", Q**2 * np.exp(-Q)),
])
def test_q2_f_eq_matches_each_spin_type(p_type, expected):
    np.testing.assert_array_equal(q2_f_eq(Q, p_type), expected)


def test_q2_f_eq_rejects_an_unknown_type():
    with pytest.raises(ValueError, match="p_type"):
        q2_f_eq(Q, "B")


def test_fbe_result_exposes_physical_f_and_temperature():
    r = fbe_result(m=2.0)
    np.testing.assert_allclose(r.f * Q**2, r.q2f, rtol=1e-15)
    np.testing.assert_array_equal(r.T, 2.0 / X)
    np.testing.assert_allclose(r.f_eq,
                               np.broadcast_to(1.0 / (np.exp(Q) - 1.0), (X.size, Q.size)),
                               rtol=1e-15)


def test_fbe_result_cannot_be_changed():
    r = fbe_result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.q2f = np.zeros_like(r.q2f)
    for name in ("x", "q", "q2f"):
        with pytest.raises(ValueError):
            getattr(r, name)[0] = 1.0


def test_fbe_result_copies_its_inputs():
    q2f = np.ones((X.size, Q.size))
    r = fbe_result(q2f=q2f)
    q2f[:] = 7.0
    assert np.all(r.q2f == 1.0)


def test_fbe_result_rejects_a_mismatched_shape():
    with pytest.raises(ValueError, match="shape"):
        fbe_result(q2f=np.ones((X.size, Q.size - 1)))


def test_density_is_the_trapezoid_of_q2f():
    from PyBolt.cosmology import s_ent

    r = fbe_result(g_dof=2.0)
    T = r.T
    expected = 2.0 * np.trapezoid(r.q2f, Q, axis=1) * T**3 / 2 / np.pi**2 / s_ent(T)
    np.testing.assert_array_equal(r.density(), expected)


@pytest.mark.parametrize("g_dof, p_type", [(1.0, "b"), (2.0, "f"), (3.0, "m")])
def test_plot_final_equilibrium_curve_has_the_solution_density(g_dof, p_type):
    r = fbe_result(g_dof=g_dof, p_type=p_type)

    _, ax, lines = r.plot_final(show=False)

    eq = lines["Equilibrium"].get_ydata()
    assert np.trapezoid(eq, Q) == pytest.approx(np.trapezoid(r.q2f[-1], Q))
    assert len(ax.get_legend().get_texts()) == 2


def test_plot_2d_draws_q2f_on_the_given_axes():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    out_fig, out_ax, mesh = fbe_result().plot_2d(ax=ax, show=False)

    assert out_fig is fig and out_ax is ax
    np.testing.assert_array_equal(np.asarray(mesh.get_array()).ravel(),
                                  fbe_result().q2f.ravel())


def test_solver_info_reads_a_solve_ivp_solution():
    from scipy.integrate import solve_ivp

    options = {"method": "LSODA", "rtol": 1e-6}
    sol = solve_ivp(lambda t, y: -y, [0.0, 1.0], [1.0], **options)

    info = SolverInfo.from_solution(sol, options, 0.25)

    assert info.method == "LSODA"
    assert info.options == options and info.options is not options
    assert (info.status, info.elapsed) == (0, 0.25)
    assert info.nfev == sol.nfev > 0
    with pytest.raises(TypeError):
        info.options["rtol"] = 1.0


def test_solver_info_defaults_the_method_to_rk45():
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, y: -y, [0.0, 1.0], [1.0])
    assert SolverInfo.from_solution(sol, {}, 0.0).method == "RK45"


# -- NBEResult ------------------------------------------------------------------

from PyBolt.results import NBEResult

Y_VALUES = np.array([1e-10, 2e-10, 3e-10])


def nbe_result():
    return NBEResult(x=X, Y=Y_VALUES, Y0=1e-10, m=2.0,
                     background=StandardCosmology(), info=INFO)


def test_nbe_result_fields_do_not_warn(recwarn):
    r = nbe_result()
    np.testing.assert_array_equal(r.Y, Y_VALUES)
    np.testing.assert_array_equal(r.T, 2.0 / X)
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_nbe_result_cannot_be_changed():
    r = nbe_result()
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.Y = Y_VALUES
    with pytest.raises(ValueError):
        r.Y[0] = 0.0


@pytest.mark.parametrize("use, expected", [
    (lambda r: r[-1], Y_VALUES[-1]),
    (lambda r: len(r), Y_VALUES.size),
    (lambda r: list(r), list(Y_VALUES)),
    (lambda r: np.asarray(r), Y_VALUES),
    (lambda r: r * 2, Y_VALUES * 2),
    (lambda r: 1.0 - r, 1.0 - Y_VALUES),
    (lambda r: np.log(r), np.log(Y_VALUES)),
    (lambda r: r.shape, Y_VALUES.shape),
    (lambda r: r.size, Y_VALUES.size),
])
def test_using_the_nbe_result_as_an_array_warns_at_the_callers_line(use, expected):
    r = nbe_result()

    with pytest.warns(DeprecationWarning, match=r"use result\.Y") as record:
        value = use(r)

    np.testing.assert_array_equal(np.asarray(value), np.asarray(expected))
    assert all(w.filename == __file__ for w in record
               if issubclass(w.category, DeprecationWarning))


def test_assert_allclose_accepts_the_nbe_result_with_a_warning():
    with pytest.warns(DeprecationWarning, match=r"use result\.Y"):
        np.testing.assert_allclose(nbe_result(), Y_VALUES)


def test_the_array_view_of_the_nbe_result_is_a_writable_copy():
    r = nbe_result()
    with pytest.warns(DeprecationWarning):
        a = np.asarray(r)
    a[0] = 0.0
    assert r.Y[0] == Y_VALUES[0]


# -- Model returns results; the old readers are deprecated aliases ---------------

from PyBolt import boltzmann_solver as bz

QM = np.linspace(0.1, 15.0, 30)
XM = np.linspace(1.0, 10.0, 20)
FBE_OPTIONS = {"method": "LSODA", "rtol": 1e-8, "atol": 1e-12}
A_COLL = 1e-18


class Nothing(bz.Process):
    """A process that produces nothing, for solves that should leave Y alone."""

    massive_X_supported = True  # no kinematics, so no massless-X assumption to warn about

    def __init__(self):
        super().__init__(1.0, 1.0, 0.0)

    def collision(self, T, q, f, f_eq):
        return np.zeros_like(q)

    def number_rate(self, T, Y):
        return np.zeros_like(np.atleast_1d(Y))


def relaxing_model():
    model = bz.Model(1.0, 0.1, 1.0, "m", x=XM, q=QM)
    model.add_collision(lambda T, q, f, f_eq: A_COLL * q**2 * (f_eq - f))
    return model


def zero_number_rate_model():
    model = bz.Model(1.0, 0.1, 1.0, "m", x=XM, q=QM)
    model.add_process(Nothing())
    return model


def test_solve_fbe_returns_a_result_that_outlives_changes_to_the_model(recwarn):
    model = relaxing_model()

    result = model.solve_fBE(solver_options=FBE_OPTIONS)
    q2f = result.q2f.copy()
    model.changeGrid(np.linspace(1.0, 3.0, 5), np.linspace(0.2, 10.0, 12))
    model.solve_fBE(solver_options=FBE_OPTIONS)

    np.testing.assert_array_equal(result.q2f, q2f)
    np.testing.assert_array_equal(result.x, XM)
    np.testing.assert_array_equal(result.q, QM)
    assert (result.m, result.mDM, result.g_dof, result.p_type) == (1.0, 0.1, 1.0, "m")
    assert result.background is model.getBackground()
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_solve_fbe_fills_in_the_solver_info():
    info = relaxing_model().solve_fBE(solver_options=FBE_OPTIONS).info
    assert info.method == "LSODA" and info.status == 0
    assert info.nfev > 0 and info.elapsed >= 0.0
    assert info.options["rtol"] == 1e-8


def test_f_init_is_the_physical_f_and_f0_the_deprecated_q2f():
    g = 0.2 * np.exp(-QM)

    new = relaxing_model().solve_fBE(f_init=g, solver_options=FBE_OPTIONS)
    with pytest.warns(DeprecationWarning, match="f_init") as record:
        old = relaxing_model().solve_fBE(QM**2 * g, FBE_OPTIONS)

    assert record[0].filename == __file__
    np.testing.assert_allclose(new.q2f, old.q2f, rtol=1e-6)
    np.testing.assert_allclose(new.q2f[0], QM**2 * g, rtol=1e-12)


def test_no_initial_condition_starts_from_zero():
    """LSODA reports x[0] after its first internal step, so not exactly zero."""
    q2f = relaxing_model().solve_fBE(solver_options=FBE_OPTIONS).q2f
    np.testing.assert_allclose(q2f[0], 0.0, atol=1e-12 * q2f[-1].max())


def test_f0_and_f_init_together_are_refused():
    with pytest.raises(TypeError, match="f_init"):
        relaxing_model().solve_fBE(np.zeros(QM.size), FBE_OPTIONS, f_init=np.zeros(QM.size))


def test_a_wrong_shaped_initial_condition_is_refused():
    with pytest.raises(ValueError, match="q grid"):
        relaxing_model().solve_fBE(f_init=np.zeros(QM.size + 1))


def test_solve_nbe_returns_a_result_with_y_and_info():
    result = zero_number_rate_model().solve_nBE(XM, Y0=1e-10)

    assert isinstance(result, NBEResult)
    np.testing.assert_allclose(result.Y, 1e-10, rtol=1e-12)
    assert result.Y0 == 1e-10 and result.m == 1.0
    assert result.info.method == "Radau" and result.info.nfev > 0


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_old_readers_warn_at_the_callers_line_and_return_the_last_result():
    model = relaxing_model()
    fbe = model.solve_fBE(solver_options=FBE_OPTIONS)

    with pytest.warns(DeprecationWarning, match="q2f") as record:
        np.testing.assert_array_equal(model.getSolution(), fbe.q2f)
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning, match="density"):
        np.testing.assert_array_equal(model.getDensity(), fbe.density())
    with pytest.warns(DeprecationWarning, match="plot_final"):
        _, _, lines = model.plotFinalPDF(show=False)
    np.testing.assert_array_equal(lines["fBE"].get_ydata(), fbe.q2f[-1])
    with pytest.warns(DeprecationWarning, match="plot_2d"):
        model.plot2D()


def test_get_abundance_warns_and_returns_the_last_y():
    model = zero_number_rate_model()
    nbe = model.solve_nBE(XM, Y0=1e-10)

    with pytest.warns(DeprecationWarning, match=r"result\.Y") as record:
        assert model.getAbundance() is nbe.Y
    assert record[0].filename == __file__


def test_the_old_readers_before_any_solve_behave_as_before():
    model = bz.Model(1.0, 0.1, 1.0, "m", x=XM, q=QM)
    with pytest.warns(DeprecationWarning):
        assert model.getAbundance() is None
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(model.getSolution(), np.zeros((XM.size, QM.size)))
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(model.getDensity(), np.zeros(XM.size))


def test_change_grid_resets_the_stored_fbe_result():
    model = relaxing_model()
    model.solve_fBE(solver_options=FBE_OPTIONS)
    model.changeGrid(np.linspace(1.0, 3.0, 5), np.linspace(0.2, 10.0, 12))
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(model.getSolution(), np.zeros((5, 12)))


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_plot_aliases_need_a_solve_first():
    model = bz.Model(1.0, 0.1, 1.0, "m", x=XM, q=QM)
    with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError, match="solve_fBE"):
        model.plotFinalPDF(show=False)
    with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError, match="solve_fBE"):
        model.plot2D()

# -- species, relic density and mean momentum ---------------------------------

from scipy.special import zeta

from PyBolt.constants import RHO_CRIT_OVER_H2, S0_TODAY
from PyBolt.species import Species


def massive_fbe_result(mDM, q=Q, q2f=None):
    if q2f is None:
        q2f = np.outer(np.ones(X.size), 0.3 * q**2 * np.exp(-0.7 * q))
    return FBEResult(x=X, q=q, q2f=q2f, m=1.0, mDM=mDM, g_dof=2.0, p_type="f",
                     background=StandardCosmology(), info=INFO)


def test_the_fbe_result_species_comes_from_its_fields():
    assert massive_fbe_result(0.4).species == Species(0.4, 2.0, "f")


def test_f_eq_is_the_species_equilibrium_at_each_temperature():
    r = massive_fbe_result(1.0)
    assert r.f_eq.shape == (X.size, Q.size)
    for row, T in zip(r.f_eq, r.T):
        np.testing.assert_allclose(row, Species(1.0, 2.0, "f").f_eq(T, Q), rtol=1e-15)


def test_the_density_coefficient_of_omega_h2():
    assert S0_TODAY / RHO_CRIT_OVER_H2 == pytest.approx(2.7439e8, rel=1e-4)


def test_omega_h2_of_an_fbe_result():
    r = massive_fbe_result(2.0)
    expected = 2.0 * r.density()[-1] * S0_TODAY / RHO_CRIT_OVER_H2
    assert r.omega_h2() == pytest.approx(expected, rel=1e-14)


def test_omega_h2_of_a_massless_species_is_refused():
    with pytest.raises(ValueError, match="massless"):
        massive_fbe_result(0.0).omega_h2()


def test_omega_h2_of_an_nbe_result():
    r = NBEResult(x=X, Y=np.array([1e-3, 1e-4, 1e-5]), Y0=1e-3, m=2.0,
                  background=StandardCosmology(), info=INFO,
                  species=Species(5.0, 2.0, "f"))
    assert r.omega_h2() == pytest.approx(5.0 * 1e-5 * S0_TODAY / RHO_CRIT_OVER_H2,
                                         rel=1e-14)


def test_omega_h2_of_an_nbe_result_needs_its_species():
    with pytest.raises(ValueError, match="no species"):
        nbe_result().omega_h2()


def test_mean_q_of_a_thermal_boson():
    """<q> = pi^4 / (30 zeta(3)), about 2.701, for a massless Bose-Einstein spectrum."""
    q = np.linspace(1e-4, 60.0, 20000)
    q2f = np.outer(np.ones(X.size), q**2 / np.expm1(q))
    r = massive_fbe_result(0.0, q=q, q2f=q2f)
    np.testing.assert_allclose(r.mean_q(), np.pi**4 / (30 * zeta(3)), rtol=1e-3)


def test_solve_nbe_puts_the_model_species_on_its_result():
    from PyBolt.processes import DecayToX

    model = bz.Model(0.10565, 0.01, 1.0, "b")
    model.add_process(DecayToX(0.10565, 2.0, 1e-7, 0.000511, 1e-4))
    assert model.solve_nBE(np.linspace(0.1, 5.0, 10)).species == model.species
