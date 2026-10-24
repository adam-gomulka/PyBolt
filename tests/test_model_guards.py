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


def test_list_grids_are_stored_as_arrays_the_solver_can_use():
    m = model(x=[1.0, 1.5, 2.0], q=list(Q))
    assert isinstance(m.getX(), np.ndarray)
    assert isinstance(m.getQ(), np.ndarray)

    m.changeGrid([1.0, 1.5, 2.0], list(Q))
    m.addCollisionTerm(lambda x, q, f, feq: np.zeros_like(q))
    result = m.solve_fBE(solver_options={"method": "LSODA"})

    assert result.q2f.shape == (3, Q.size)


@pytest.mark.parametrize("x", [
    np.linspace(2.0, 1.0, 5),        # decreasing: would integrate backwards in time
    np.array([1.0, 2.0, 2.0, 3.0]),  # repeated point
    np.linspace(0.0, 2.0, 5),        # contains x = 0
    np.array([1.0]),                 # nothing to integrate over
    np.ones((2, 3)),                 # not 1D
])
def test_bad_x_grid_is_rejected(x):
    with pytest.raises(ValueError, match="x grid"):
        model(x=x)
    with pytest.raises(ValueError, match="x grid"):
        model().changeGrid(x, Q)
    with pytest.raises(ValueError, match="x grid"):
        model().solve_nBE(x, lambda x_, Y_: 0.0 * Y_, 0.0)


def test_solve_fBE_warns_when_nothing_was_added():
    """Without collision terms f_init only redshifts. That is a valid run, but far
    more often add_process was forgotten, and Y = 0 looked like a real result."""

    with pytest.warns(UserWarning, match="no collision terms"):
        model(x=np.linspace(1.0, 2.0, 5), q=Q).solve_fBE(solver_options={"method": "LSODA"})


def test_solve_fBE_does_not_warn_with_a_zero_collision():
    m = model(x=np.linspace(1.0, 2.0, 5), q=Q)
    m.add_collision(lambda T, q, f, f_eq: 0.0 * q)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.solve_fBE(solver_options={"method": "LSODA"})
