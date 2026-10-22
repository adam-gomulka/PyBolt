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
    -1.3918806801508557e-19,
    0.0017528132127540563,
    0.0028663843408242365,
    0.0035569290935181966,
    0.004028596394971354,
    0.004393112134653112,
    0.00472045332118087,
    0.00508008561116125,
    0.005508476780564302,
    0.006018441302622364,
    0.006625807690763822,
    0.007354197201057852,
    0.008224402110695039,
    0.009120896723480421,
    0.009848607576476582,
    0.010364092114125685,
    0.010686208873843072,
    0.010854629943608318,
    0.010916328323786851,
    0.010916309194795441,
])

GOLDEN_F_FINAL = np.array([
    0.006557914061844239,
    0.11955731703209477,
    0.28361153670525885,
    0.3952231261630584,
    0.43210882385416943,
    0.4121036092766799,
    0.3603084820462139,
    0.29670477046275884,
    0.2338800571216769,
    0.17832787966262512,
    0.1324631398656734,
    0.0963428807157277,
    0.06886704039531225,
    0.048517176653929676,
    0.033761466462404674,
    0.02324551693085704,
    0.015858152957905575,
    0.010731335901161185,
    0.007210238936278926,
    0.004813714577879282,
    0.0031954573717713104,
    0.0021103400387720876,
    0.0013872309108348844,
    0.0009080376469829712,
    0.0005920742132204881,
    0.00038468429742541095,
    0.00024912145282577405,
    0.000160843870270407,
    0.00010355794945865034,
    6.650118281447607e-05,
])


# The same model with a massless species (MDM = 0), recorded from the pre-branch
# solver at commit 0b6e0fc, before species existed; see
# test_a_massless_species_reproduces_the_pre_branch_solver.
GOLDEN_F_FINAL_MASSLESS = np.array([
    0.009470942624544945,
    0.2036384907870161,
    0.41121762717275,
    0.5212785163121642,
    0.5376304988346637,
    0.4932538026847561,
    0.41961922225804715,
    0.33861366102625207,
    0.2627900497047208,
    0.19791617188232774,
    0.14555200350747494,
    0.10499223706019353,
    0.07453107563496464,
    0.05219837579516509,
    0.03613875030986584,
    0.02477237556093644,
    0.016834176594120308,
    0.011352667338644522,
    0.007604332977953971,
    0.005062867811595372,
    0.003352519652038198,
    0.002209091200751497,
    0.0014491729689979763,
    0.0009468076222446325,
    0.0006162930379367608,
    0.00039978611649901064,
    0.00025852272442492973,
    0.00016668746840441947,
    0.00010718507620346925,
    6.874957162062893e-05,
])
GOLDEN_Y_MASSLESS = np.array([
    1.2927165059215307e-20,
    0.0017603595731608313,
    0.002887324054352626,
    0.0035979604481074824,
    0.004096880310534634,
    0.0044962716335753645,
    0.004867476157100653,
    0.005283230746095234,
    0.00578380436270989,
    0.0063861661618076545,
    0.007111538296173662,
    0.007990827805711774,
    0.00905338694770304,
    0.010176991868943013,
    0.011144231064636877,
    0.011900481762064083,
    0.012459192291207044,
    0.012858562176062377,
    0.01314752413738299,
    0.013375492380018046,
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

    Used above 282 GeV where the clamp makes gtilda exactly zero, so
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

    m = 1e4  # keeps T in [1e3, 1e4] GeV, above the dof table, so gtilda == 0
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

    np.testing.assert_allclose(bg.dln_sa3_dlnx(1e3), 5.0, rtol=1e-12)


def test_solve_nBE_resolves_a_realistically_small_abundance():
    """Freeze-in yields for weak couplings sit far below 1e-8, so the default
    absolute tolerance must not swamp them."""

    m = 1e4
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
