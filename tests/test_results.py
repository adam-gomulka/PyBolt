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
    np.testing.assert_allclose(r.f_eq, 1.0 / (np.exp(Q) - 1.0), rtol=1e-15)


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
