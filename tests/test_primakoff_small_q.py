"""The Primakoff ek integrand at small q, where it used to cancel catastrophically.

The integrand is S(s+) - S(s-) with s+- = x^2 + 2 ek q +- 2 q sqrt(ek^2 - x^2). For
small q both terms are ~x^4 while their difference is tiny, and S'(x^2) = 0 cancels
the leading order too: at x = 30, q = 1e-3 the reduced integral came out negative,
so tabulate() failed on the log for a q grid starting at 1e-4. The reference here is
the same difference in 50-digit mpmath.
"""

import mpmath as mp
import numpy as np
import pytest

from PyBolt.processes import PrimakoffScatteringMB

M_MU = 0.10565


def s_difference(ek, q, x2):
    with mp.workdps(50):
        ek, q, x2 = mp.mpf(ek), mp.mpf(q), mp.mpf(x2)

        def S(s):
            return 2 * s * mp.log(s / x2) + 4 * x2 * mp.log(s) - 5 * s + x2**2 / s

        root = 2 * q * mp.sqrt(ek**2 - x2)
        return float(S(x2 + 2 * ek * q + root) - S(x2 + 2 * ek * q - root))


@pytest.mark.parametrize("x", [0.04, 1.0, 10.0, 30.0])
@pytest.mark.parametrize("q", [1e-4, 1e-3, 1e-2, 1.0, 25.0])
def test_the_integrand_matches_the_high_precision_difference(x, q):
    process = PrimakoffScatteringMB(M_MU, 2.0, 1.0, simplify=True)
    for t in (1e-2, 1.0, 10.0):
        expected = s_difference(x + t, q, x * x) * np.exp(-t)
        got = process._reduced_integrand(t, q, x * x, x)
        assert got / expected == pytest.approx(1.0, rel=1e-9), t


def test_the_reduced_integral_is_positive_down_to_tiny_q():
    process = PrimakoffScatteringMB(M_MU, 2.0, 1.0)
    q = np.array([1e-4, 1e-3, 1e-2])
    for x in (0.04, 1.0, 10.0, 30.0):
        assert np.all(process._reduced_integral(x, q) > 0.0), x


def test_tabulate_works_on_a_grid_starting_at_q_1e_4():
    q = np.linspace(1e-4, 25.0, 40)
    process = PrimakoffScatteringMB(M_MU, 2.0, 1.0).tabulate(np.array([0.04, 30.0]), q,
                                                             n_points=30)
    for x in (0.05, 1.0, 29.0):
        C = process.collision(M_MU / x, q, np.zeros_like(q), 1.0 / np.expm1(q))
        assert np.all(np.isfinite(C)) and np.all(C > 0.0), x
