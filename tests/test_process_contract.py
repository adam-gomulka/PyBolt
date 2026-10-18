"""Process: the T-based contract, with the x-based legacy methods as converting
wrappers in both directions."""

import numpy as np
import pytest

from PyBolt.processes import Process

M = 0.5
Q = np.linspace(0.1, 10.0, 7)
F_EQ = 1.0 / np.expm1(Q)
F = 0.3 * F_EQ
T = 0.2
X = M / T


class OldStyle(Process):
    """Implements only the legacy, x-based and q^2 f-based methods."""

    def collisionTerm(self, x, q, f, feq):
        return x * (feq - f) / q**3  # (q^2 f_eq - q^2 f)/q^3 = (f_eq - f)/q

    def rate(self, x, Y):
        return x * (1.0 - Y)


class NewStyle(Process):
    """The same physics on the new interface."""

    def collision(self, T, q, f, f_eq):
        return (self._m1 / T) * (f_eq - f) / q

    def number_rate(self, T, Y):
        return (self._m1 / T) * (1.0 - Y)


def test_an_old_style_process_answers_the_new_methods_with_a_warning():
    old, new = OldStyle(M, 2.0, 1.0), NewStyle(M, 2.0, 1.0)

    with pytest.warns(DeprecationWarning, match="collisionTerm"):
        got = old.collision(T, Q, F, F_EQ)
    np.testing.assert_allclose(got, new.collision(T, Q, F, F_EQ), rtol=1e-14)

    with pytest.warns(DeprecationWarning, match="rate"):
        assert old.number_rate(T, 0.25) == pytest.approx(new.number_rate(T, 0.25), rel=1e-14)


def test_a_new_style_process_answers_the_legacy_methods_with_a_warning():
    old, new = OldStyle(M, 2.0, 1.0), NewStyle(M, 2.0, 1.0)

    with pytest.warns(DeprecationWarning, match=r"use collision\(T"):
        got = new.collisionTerm(X, Q, Q**2 * F, Q**2 * F_EQ)
    np.testing.assert_allclose(got, old.collisionTerm(X, Q, Q**2 * F, Q**2 * F_EQ),
                               rtol=1e-14)

    with pytest.warns(DeprecationWarning, match=r"use number_rate\(T"):
        assert new.rate(X, 0.25) == pytest.approx(old.rate(X, 0.25), rel=1e-14)


def test_a_subclass_without_a_collision_method_is_refused():
    with pytest.raises(TypeError, match=r"must implement collision\b"):
        class NoCollision(Process):
            def number_rate(self, T, Y):
                return 0.0


def test_a_subclass_without_a_rate_method_is_refused():
    with pytest.raises(TypeError, match=r"must implement number_rate\b"):
        class NoRate(Process):
            def collision(self, T, q, f, f_eq):
                return np.zeros_like(q)


def test_the_base_class_cannot_be_instantiated():
    with pytest.raises(TypeError, match="base class"):
        Process(M, 2.0, 1.0)
