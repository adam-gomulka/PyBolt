"""DecayToX at large x."""

import numpy as np

from PyBolt.processes import DecayToX


def test_decay_term_survives_large_x():
    """exp(-E) is far below machine epsilon here, but the term must not vanish."""
    decay = DecayToX(0.10565, 2.0, 1e-8, 0.000511, 1.0)
    q = np.linspace(1.0, 10.0, 10)
    feq = q**2 / np.expm1(q)

    C = decay.collisionTerm(50.0, q, np.zeros_like(q), feq)

    assert np.all(np.isfinite(C))
    assert np.all(C > 0.0)  # production when f < f_eq
