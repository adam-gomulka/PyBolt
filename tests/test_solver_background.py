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
    2.05816880349929271e-19, 1.75819171524310702e-03, 2.88266767420320954e-03, 3.59070346490239804e-03,
    4.08772083779873879e-03, 4.48634653065362737e-03, 4.85890349198649703e-03, 5.27779412163384941e-03,
    5.77806743323370283e-03, 6.37832206829252839e-03, 7.10161668156868674e-03, 7.97964951176370618e-03,
    9.04307711339421248e-03, 1.01700520181327338e-02, 1.11393399084655700e-02, 1.18957153225227926e-02,
    1.24536426269295421e-02, 1.28523312010148175e-02, 1.31413521538667252e-02, 1.33703093054045596e-02,
])

GOLDEN_F_FINAL = np.array([
    1.01904071448029286e-02, 2.03222778508605512e-01, 4.10903042942842356e-01, 5.21019261635554343e-01,
    5.37418667396333705e-01, 4.93084442447286331e-01, 4.19487114539340733e-01, 3.38513022334957281e-01,
    2.62715003135422676e-01, 1.97861249889583340e-01, 1.45512461300404905e-01, 1.04964170009238605e-01,
    7.45113993776860134e-02, 5.21847310510187914e-02, 3.61293783833559062e-02, 2.47659927894218305e-02,
    1.68298622876956079e-02, 1.13497708037043604e-02, 7.60240008274992198e-03, 5.06158502478162246e-03,
    3.35167254509319409e-03, 2.20853433297174507e-03, 1.44880841267547322e-03, 9.46569870206143225e-04,
    6.16138525975487897e-04, 3.99686025580304268e-04, 2.58458080527888595e-04, 1.66645835816062535e-04,
    1.07158813820059363e-04, 6.87327290309853388e-05,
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
