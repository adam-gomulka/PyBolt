"""The pluggable expansion history.

The whole point of the design is that one quantity, ``w = -dlnT/dlna``, generates
the three background symbols the solvers use. Substituting the adiabatic value
``w = 1/(1+gtilda)`` has to reproduce ``cosmology.py`` exactly, so the tests below
are identities rather than golden numbers: they compare the new code against the
old code in the same interpreter, which is a far stronger check than a stored array.

Tolerances are ``rtol=1e-12`` rather than exact equality because the generic path
reaches the same value by a different arithmetic route -- ``w * H`` instead of
``H / (1 + gtilda)``, say -- and float multiplication by a reciprocal is not
bit-identical to division.
"""

import numpy as np
import pytest

from PyBolt import cosmology
from PyBolt.background import StandardCosmology


# Sample temperatures strictly inside the tabulated dof range (1 MeV .. 282 GeV),
# so these tests are about the background algebra and not about the dof clamp.
T_IN_TABLE = np.logspace(-2.5, 2.3, 25)  # [GeV]


@pytest.fixture
def standard():
    return StandardCosmology()


def test_H_matches_the_radiation_dominated_hubble_rate(standard):
    np.testing.assert_allclose(standard.H(T_IN_TABLE), cosmology.H(T_IN_TABLE), rtol=1e-12)


def test_w_is_the_adiabatic_value(standard):
    """w = -dlnT/dlna is 1/(1+gtilda) when entropy is conserved."""

    expected = 1.0 / (1.0 + cosmology.gtilda(T_IN_TABLE))
    np.testing.assert_allclose(standard.w(T_IN_TABLE), expected, rtol=1e-12)


def test_H_t_reproduces_the_old_reduced_hubble_rate(standard):
    """The dt -> dx Jacobian used by both solvers must not move."""

    np.testing.assert_allclose(standard.H_t(T_IN_TABLE), cosmology.H_t(T_IN_TABLE), rtol=1e-12)


def test_redshift_coeff_reproduces_gtilda(standard):
    """(1-w)/w is the coefficient of (q df/dq - 2f) in the fBE, and equals gtilda here."""

    # gtilda passes close to zero between the QCD and electroweak features, where a
    # pure relative tolerance is meaningless. The round trip through (1-w)/w is
    # accurate to ~1e-16 absolute, which is what atol pins here.
    np.testing.assert_allclose(
        standard.redshift_coeff(T_IN_TABLE),
        cosmology.gtilda(T_IN_TABLE),
        rtol=1e-12,
        atol=1e-14,
    )


def test_entropy_dilution_vanishes_when_entropy_is_conserved(standard):
    """3/w - 3 - 3*gtilda collapses to zero identically, so solve_nBE is unperturbed."""

    np.testing.assert_allclose(
        standard.dln_sa3_dlnx(T_IN_TABLE), np.zeros_like(T_IN_TABLE), atol=1e-12
    )


def test_scalar_input_gives_scalar_output(standard):
    """The solvers call these with a float per step, not with an array."""

    assert np.isscalar(standard.H_t(1.0)) or np.ndim(standard.H_t(1.0)) == 0
    assert np.ndim(standard.redshift_coeff(1.0)) == 0
    assert np.ndim(standard.dln_sa3_dlnx(1.0)) == 0
