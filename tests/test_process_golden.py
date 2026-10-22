"""The built-in processes reproduce outputs recorded before the T-based interface.

tests/data/process_golden.npz was written by make_process_golden.py from the code as it
stood before collision()/number_rate() existed. Old and new methods must both
reproduce it.

The Primakoff collision terms (C_pri_*) have since been doubled exactly: the recorded
code counted one lepton charge, while its number rate counted both (see
test_rate_consistency.py), and then re-recorded when the ek integrand was rewritten
to avoid cancellation at small q (test_primakoff_small_q.py); they moved by at most
6e-9, inside the 1e-6 accuracy of the quadrature itself. Everything else is the
original recording.

Tolerance: x -> T = m1/x -> m1/T round-trips through one division each way, which
costs an ulp, and DecayToX's log1p difference can cancel. Hence rtol 1e-12 plus an
atol of 1e-12 of each row's largest value, instead of exact equality.
"""

import os

import numpy as np
import pytest

import process_cases as pc

GOLDEN = np.load(os.path.join(os.path.dirname(__file__), "data", "process_golden.npz"))
NAMES = sorted(pc.cases())


def assert_matches_golden(got, golden):
    for row_got, row_golden in zip(np.atleast_2d(got), np.atleast_2d(golden)):
        np.testing.assert_allclose(
            row_got, row_golden, rtol=1e-12, atol=1e-12 * np.abs(row_golden).max()
        )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("name", NAMES)
def test_legacy_methods_reproduce_the_golden_values(name):
    C, R = pc.legacy_outputs(pc.cases()[name])

    assert_matches_golden(C, GOLDEN["C_" + name])
    assert_matches_golden(R, GOLDEN["R_" + name])


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("name", NAMES)
def test_new_methods_reproduce_the_golden_values_without_deprecation(name):
    process = pc.cases()[name]
    T = pc.M_MU / pc.X
    f_eq = pc.feq(pc.Q)

    C = np.array([process.collision(T_i, pc.Q, pc.F_FRACTION * f_eq, f_eq) for T_i in T])
    R = np.array([float(process.number_rate(T_i, pc.Y)) for T_i in T])

    assert_matches_golden(C, GOLDEN["C_" + name])
    assert_matches_golden(R, GOLDEN["R_" + name])
