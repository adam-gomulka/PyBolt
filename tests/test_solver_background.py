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
    2.267709012783211e-19,
    0.0017527932856342303,
    0.002866501006562881,
    0.0035567493371332602,
    0.004027986882043776,
    0.004392258143655898,
    0.004720743057162031,
    0.00508303005233321,
    0.005510756746772486,
    0.006018562697213147,
    0.00662418908749716,
    0.0073519747983477185,
    0.00822373336990791,
    0.009123456821150422,
    0.009852025919983147,
    0.010366041532761041,
    0.010685736824464647,
    0.010852001367392658,
    0.01091257386867698,
    0.010912715440531635,
])

GOLDEN_F_FINAL = np.array([
    0.006549889652613425,
    0.11943876303126451,
    0.2834770670787375,
    0.39508473356689916,
    0.4319770059635091,
    0.4119865966260491,
    0.36021032979958695,
    0.2966260123091758,
    0.23381903454108605,
    0.17828190537442315,
    0.13242928414951155,
    0.09631841511043729,
    0.06884963806523216,
    0.04850496370886243,
    0.03375299384786928,
    0.023239697746889117,
    0.01585419112087669,
    0.010728659387970518,
    0.0072084431481666345,
    0.004812517093717441,
    0.003194663258633531,
    0.0021098160481129186,
    0.0013868867253922937,
    0.0009078125019026457,
    0.0005919274946934324,
    0.0003845890192858782,
    0.0002490597782871098,
    0.0001608040669267257,
    0.0001035324542393192,
    6.64848182404122e-05,
])


# The same model with a massless species (MDM = 0), recorded from the pre-branch
# solver at commit 0b6e0fc, before species existed; see
# test_a_massless_species_reproduces_the_pre_branch_solver.
GOLDEN_F_FINAL_MASSLESS = np.array([
    0.009492956300393544,
    0.20357785856751964,
    0.4111106509264355,
    0.5211470202755089,
    0.5374963961562637,
    0.493131407749703,
    0.4195153872104366,
    0.3385300068215564,
    0.2627251936485208,
    0.19786735925541515,
    0.14551612203201755,
    0.10496636272211722,
    0.07451271243223201,
    0.05218551719256164,
    0.03612984898795604,
    0.02476627447425315,
    0.01683003087817952,
    0.011349871699406678,
    0.007602460462054186,
    0.005061621156101268,
    0.003351694165471726,
    0.002208547269842634,
    0.0014488161534398363,
    0.000946574501782667,
    0.0006161412971611607,
    0.00039968768362248525,
    0.0002584590727027724,
    0.00016664642847155357,
    0.00010715881464888004,
    6.873272950961624e-05,
])
GOLDEN_Y_MASSLESS = np.array([
    3.0819820758408014e-19,
    0.0017603387856702385,
    0.0028874396627901985,
    0.003597780565741924,
    0.004096271916993257,
    0.004495420442462538,
    0.004867773465491604,
    0.005286168197352498,
    0.005786035644876055,
    0.006386240381160658,
    0.007109926449809103,
    0.007988680126706877,
    0.009052821857312014,
    0.010179551492316741,
    0.011147520826390147,
    0.011902273687160193,
    0.01245863577224914,
    0.01285597969277759,
    0.013143947747450363,
    0.013372161179939853,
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
    numbers (it reproduced them bit for bit when they were recorded)."""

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
