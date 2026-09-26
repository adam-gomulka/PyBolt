"""Model rejects inputs that would otherwise give silently wrong results."""

import warnings

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.processes import DecayToX, LeptonAnnihilationToAxionMB

M = 0.10565
Q = np.linspace(0.1, 15.0, 30)


def model(**kwargs):
    return bz.Model(M, 1e-10, 1.0, "b", **kwargs)


@pytest.mark.parametrize("q", [
    np.logspace(-1, 1, 30),          # not uniform
    np.linspace(0.0, 15.0, 30),      # contains q = 0
    np.linspace(15.0, 0.1, 30),      # decreasing
    np.linspace(0.1, 15.0, 3),       # too short for the stencil
])
def test_bad_q_grid_is_rejected(q):
    with pytest.raises(ValueError):
        model().changeGrid(np.linspace(1.0, 2.0, 5), q)
    with pytest.raises(ValueError):
        model(q=q)


def test_uniform_q_grid_is_accepted():
    model().changeGrid(np.linspace(1.0, 2.0, 5), Q)


def test_unknown_p_type_raises():
    with pytest.raises(ValueError, match="p_type"):
        bz.Model(M, 1e-10, 1.0, "B")


def test_process_with_other_mass_is_rejected():
    process = LeptonAnnihilationToAxionMB(2 * M, 2.0, 1e-7)

    with pytest.raises(ValueError, match="m1"):
        model().addCollisionTerm(process.collisionTerm)
    with pytest.raises(ValueError, match="m1"):
        model().solve_nBE(np.linspace(1.0, 2.0, 5), process.rate, 0.0)


def test_process_with_same_mass_is_accepted():
    decay = DecayToX(M, 2.0, 1e-7, 0.000511, 1.0)
    model().addCollisionTerm(decay.collisionTerm)


def test_plain_function_is_trusted():
    model().addCollisionTerm(lambda x, q, f, feq: np.zeros_like(q))


def test_run_below_dof_table_warns():
    m = model()
    with pytest.warns(UserWarning, match="dof table"):
        m._warn_below_dof_table(np.linspace(1.0, 1000.0, 5))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m._warn_below_dof_table(np.linspace(1.0, 30.0, 5))
