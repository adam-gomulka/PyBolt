"""The solvers must read the background through the injected object, and must not
change what they compute when that object is the standard cosmology.

GOLDEN_Y and GOLDEN_F_FINAL were first recorded from the solver *before* the Background
wiring existed, as proof that the refactor was a no-op. That claim still holds: the
substitution is exact as algebra, and the identities in test_background.py pin the
right-hand side to ~1e-16.

They were re-recorded once, when the q derivative changed from a centred stencil to an
upwind-biased one (see tests/test_q_advection.py for why it had to). That is a genuine
change of discretisation, so the numbers did move -- but only slightly:

    comoving density Y   +0.061%
    mean momentum <q>    -0.061%
    f(q)                 unchanged except at q = 0.1, the first grid point

Almost all of the difference sits at that first point. The old code assumed the
distribution kept its equilibrium shape at both q edges; the upwind scheme needs no
such assumption at small q, because that is where the distribution flows out. The 1%
of peak that moved there is the old guess being dropped, not new error.

They were re-recorded a second time when the fBE began passing the species' own
equilibrium. This model has MDM = 0.1 GeV with m = 1 GeV and Maxwell-Boltzmann
statistics, so f_eq is now the massive distribution exp(-sqrt(q^2 + (MDM/T)^2)) at
each T instead of the massless exp(-q) that the goldens used before. The measured
max relative change is 18.4% in Y (at x = 10) and 41.2% in f(q) (at q = 0.6138). That
shift is the physical effect of a massive X, not a numerical one.

They were re-recorded a third time, with GOLDEN_*_MASSLESS, when gtilda began to be
taken from the h_s spline itself instead of a separate spline of log h_s (see
test_q_advection.py). The run crosses the QCD transition, where the two differed by up
to 0.03, so the redshift term moved: max relative change 0.058% in Y and 0.23% in
f(q), the latter at q = 0.1; with the old gtilda the solver still reproduced the
previous goldens to 6e-8.

They were re-recorded a fourth time when g_rho and h_s moved from cubic splines to
monotone PCHIP interpolants (see test_cosmology_dofs.py). The run crosses the QCD
transition, where h_s itself moved by up to 3.1% (at T = 123 MeV, between the 100
and 141 MeV nodes), so Y = n/s moved by up to 3.0% at x = 8.1 (T = 123 MeV) while
the final Y moved by only 0.04%. f(q) moved by at most 0.16% (0.56% for the massless
species, at q = 0.1).

On tolerance: GOLDEN_* are checked at 1e-6 rather than exactly, because LSODA's
adaptive step selection amplifies last-bit differences to the level of its own
rtol=1e-8. The exactness claim rests on test_background.py, not on these.
"""

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.background import Background, StandardCosmology

M = 1.0
MDM = 0.1
G_DOF = 1.0
A_COLL = 1e-18  # GeV, sized so CI/(2 g e H_t) is O(1) across this x range

X = np.linspace(1.0, 10.0, 20)
Q = np.linspace(0.1, 15.0, 30)
SOLVER_OPTIONS = {"method": "LSODA", "rtol": 1e-8, "atol": 1e-12}

GOLDEN_Y = np.array([
    -7.964875946135277e-20,
    0.0017187039217090964,
    0.002829354528429103,
    0.003536248938231041,
    0.004024205500509193,
    0.004391541437146667,
    0.004718118361243456,
    0.005087572346277454,
    0.005539726882342252,
    0.006073701559930808,
    0.006686883035519942,
    0.007377550819286138,
    0.008249647666268218,
    0.00909153470473899,
    0.009612415785346612,
    0.010051998936048853,
    0.010404772894602739,
    0.010665923353525232,
    0.010834173488304368,
    0.010911747650497948,
])

GOLDEN_F_FINAL = np.array([
    0.006549600131026445,
    0.1193620959799257,
    0.2834281668910668,
    0.39504736830130244,
    0.431947279925888,
    0.41196323663021994,
    0.36019239878080667,
    0.2966125688180771,
    0.23380916441902855,
    0.17827478835223484,
    0.13242423090638458,
    0.09631487440356822,
    0.06884718536845282,
    0.04850328150217625,
    0.033751850096352724,
    0.02323892605110029,
    0.01585367399538694,
    0.010728314961574255,
    0.007208215000539746,
    0.004812366715604481,
    0.0031945645850075415,
    0.002109751566202725,
    0.0013868447450606574,
    0.0009077852650118117,
    0.0005919098793972069,
    0.00038457766010471816,
    0.0002490524732540241,
    0.00016079938107189349,
    0.00010352946978975867,
    6.648291280732882e-05,
])


# The same model with a massless species (MDM = 0), recorded from the pre-branch
# solver at commit 0b6e0fc, before species existed; see
# test_a_massless_species_reproduces_the_pre_branch_solver.
GOLDEN_F_FINAL_MASSLESS = np.array([
    0.00952380222268052,
    0.20354904515915231,
    0.4110768945226492,
    0.5211139678309008,
    0.5374673573600527,
    0.4931075801922313,
    0.419496731391408,
    0.33851589230315243,
    0.2627147912655976,
    0.19785985016992672,
    0.14551079217599264,
    0.10496263225793681,
    0.0745101320995476,
    0.05218375037584627,
    0.03612864977348156,
    0.024765466743746124,
    0.016829490509406173,
    0.01134951237023317,
    0.007602222807544311,
    0.005061464739501131,
    0.0033515916707348398,
    0.0022084803778805564,
    0.0014487726574363036,
    0.0009465463141462214,
    0.0006161230868612,
    0.000399675952846723,
    0.0002584515360377826,
    0.00016664159848316562,
    0.00010715574130434704,
    6.873076893139886e-05,
])
GOLDEN_Y_MASSLESS = np.array([
    -1.2485617705082127e-19,
    0.0017261014098407155,
    0.002850047566900726,
    0.0035771143149811334,
    0.00409249458351401,
    0.004494673663082419,
    0.004865078635984143,
    0.00529115476971444,
    0.005816917603230851,
    0.006445129703157374,
    0.0071771869523198145,
    0.008015704362860223,
    0.0090816364919041,
    0.010142341543067373,
    0.010874687912821047,
    0.011541018422972529,
    0.012131405005509733,
    0.01263653634026961,
    0.013050599099848341,
    0.01337146903026707,
])


def make_model(background=None, m=M, x=X, q=Q):
    kwargs = {} if background is None else {"background": background}
    model = bz.Model(m, MDM, G_DOF, "m", **kwargs)
    model.changeGrid(x, q)
    return model


def zero_rate(x, Y):
    return np.zeros_like(np.atleast_1d(Y))


# -- grid --------------------------------------------------------------------


def test_constructor_accepts_differently_sized_x_and_q_grids():
    """__init__ built the solution array with np.zeros_like([x, q]), which is only
    an Nx*Nq matrix by accident when Nx == Nq, and raises otherwise. Every driver
    happened to call changeGrid straight after, which hid it."""

    model = bz.Model(M, MDM, G_DOF, "m", np.linspace(1.0, 10.0, 20), np.linspace(0.1, 15.0, 30))

    with pytest.warns(DeprecationWarning, match="getSolution"):
        assert model.getSolution().shape == (20, 30)


# -- wiring -------------------------------------------------------------------


def test_model_defaults_to_the_standard_cosmology():
    assert isinstance(make_model().getBackground(), StandardCosmology)


def test_model_accepts_an_injected_background():
    bg = StandardCosmology()
    assert make_model(background=bg).getBackground() is bg


# -- golden values on the standard cosmology ----------------------------------


def test_solve_fBE_reproduces_the_pre_refactor_distribution():
    model = make_model()
    model.addCollisionTerm(lambda x_, q_, f_, feq_: A_COLL * (feq_ - f_))
    result = model.solve_fBE(solver_options=SOLVER_OPTIONS)

    np.testing.assert_allclose(result.q2f[-1, :], GOLDEN_F_FINAL, rtol=1e-6)


def test_solve_fBE_reproduces_the_pre_refactor_comoving_density():
    model = make_model()
    model.addCollisionTerm(lambda x_, q_, f_, feq_: A_COLL * (feq_ - f_))
    result = model.solve_fBE(solver_options=SOLVER_OPTIONS)

    np.testing.assert_allclose(result.density(), GOLDEN_Y, rtol=1e-6, atol=1e-20)


def test_a_massless_species_reproduces_the_pre_branch_solver():
    """GOLDEN_F_FINAL_MASSLESS and GOLDEN_Y_MASSLESS come from commit 0b6e0fc, the
    solver before species existed, run on this module's model, collision lambda,
    solver options, X and Q but with MDM = 0. For a massless X the species'
    equilibrium is the old massless one, so the new solver must give the same
    numbers (it reproduced them bit for bit when they were recorded). They were
    re-recorded with the h_s-consistent gtilda; see the module docstring."""

    model = bz.Model(M, 0.0, G_DOF, "m")
    model.changeGrid(X, Q)
    model.addCollisionTerm(lambda x_, q_, f_, feq_: A_COLL * (feq_ - f_))
    result = model.solve_fBE(solver_options=SOLVER_OPTIONS)

    np.testing.assert_allclose(result.q2f[-1, :], GOLDEN_F_FINAL_MASSLESS, rtol=1e-6)
    np.testing.assert_allclose(result.density(), GOLDEN_Y_MASSLESS, rtol=1e-6,
                               atol=1e-20)

def test_solve_nBE_holds_Y_fixed_when_nothing_is_produced():
    """Entropy is conserved on the standard background, so the new dilution term
    must contribute exactly nothing."""

    Y = make_model().solve_nBE(X, zero_rate, 1e-10).Y

    np.testing.assert_allclose(Y, 1e-10, rtol=1e-12)


# -- the dilution term actually bites on a non-adiabatic background -----------


class ConstantWBackground(Background):
    """A background with a fixed w, for exercising the generic machinery.

    Used above 100 TeV where the clamp makes gtilda exactly zero, so
    dln_sa3_dlnx = 3/w - 3 is an exact constant and the zero-rate solution of the
    number-density equation is an exact power law.
    """

    def __init__(self, w_value):
        self._w = w_value

    def H(self, T):
        return StandardCosmology().H(T)

    def w(self, T):
        return self._w


def test_zero_rate_Y_falls_as_a_power_law_when_entropy_is_injected():
    """With w = 3/8 and gtilda = 0, dlnY/dlnx = -(3/w - 3) = -5 exactly."""

    m = 1e7  # keeps T in [1e6, 1e7] GeV, above the plateau clamp, so gtilda == 0
    x = np.linspace(1.0, 10.0, 20)
    model = make_model(background=ConstantWBackground(3.0 / 8.0), m=m, x=x)

    # Y0 = 1 keeps this a pure test of the exponent; the small-abundance case is
    # test_solve_nBE_resolves_a_realistically_small_abundance.
    Y = model.solve_nBE(x, zero_rate, 1.0).Y

    # 1e-4, not tighter: Radau runs at rtol=1e-6 here and Y decays through five
    # decades, so accumulated integration error reaches ~3e-5. The exponent is what
    # this test is about.
    np.testing.assert_allclose(Y, x ** (-5.0), rtol=1e-4)


def test_dilution_exponent_is_five_for_reheating_scaling():
    bg = ConstantWBackground(3.0 / 8.0)

    np.testing.assert_allclose(bg.dln_sa3_dlnx(1e6), 5.0, rtol=1e-12)


def test_solve_nBE_resolves_a_realistically_small_abundance():
    """Freeze-in yields for weak couplings sit far below 1e-8, so the default
    absolute tolerance must not swamp them."""

    m = 1e7
    x = np.linspace(1.0, 10.0, 20)
    model = make_model(background=ConstantWBackground(3.0 / 8.0), m=m, x=x)

    Y = model.solve_nBE(x, zero_rate, 1e-10).Y

    np.testing.assert_allclose(Y, 1e-10 * x ** (-5.0), rtol=1e-4)


def test_solve_nBE_passes_solver_options_through(monkeypatch):
    seen = {}
    real_solve_ivp = bz.solve_ivp

    def recording_solve_ivp(*args, **kwargs):
        seen.update(kwargs)
        return real_solve_ivp(*args, **kwargs)

    monkeypatch.setattr(bz, "solve_ivp", recording_solve_ivp)
    make_model().solve_nBE(X, zero_rate, 1e-10, {"method": "LSODA", "atol": 1e-30})

    assert seen["method"] == "LSODA"
    assert seen["atol"] == 1e-30
    assert seen["rtol"] == 1e-6  # defaults fill in what the caller leaves out


def test_add_collision_reproduces_the_pre_refactor_distribution():
    """The golden lambda, rewritten for the physical f: q^2 C on the old interface is
    q^2 * (q^2 f_eq - q^2 f), i.e. C_new = A q^2 (f_eq - f)."""

    model = make_model()
    model.add_collision(lambda T_, q_, f_, feq_: A_COLL * q_**2 * (feq_ - f_))
    result = model.solve_fBE(solver_options=SOLVER_OPTIONS)

    np.testing.assert_allclose(result.q2f[-1, :], GOLDEN_F_FINAL, rtol=1e-6)
