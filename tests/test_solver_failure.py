"""A failed fBE integration must raise, not leave a solution of zeros behind.

Otherwise getSolution() returns the zeros changeGrid allocated, and fBE_LFC would
write them as a valid part file that part_is_valid (width only) never retries.

solve_ivp is replaced here rather than driven into a real failure, because which
inputs make a given scipy integrator give up is scipy's business, not ours.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import fBE_LFC
from PyBolt import axion_grid
from PyBolt import boltzmann_solver as bz


def failing_solve_ivp(*args, **kwargs):
    return SimpleNamespace(success=False, message="Required step size is too small",
                           y=None)


@pytest.fixture
def integration_fails(monkeypatch):
    monkeypatch.setattr(bz, "solve_ivp", failing_solve_ivp)


def small_model():
    model = bz.Model(1.0, 0.1, 1.0, "b")
    model.changeGrid(np.linspace(1.0, 2.0, 5), np.linspace(0.1, 15.0, 30))
    model.addCollisionTerm(lambda x, q, f, feq: np.zeros_like(q))
    return model


def test_solve_fbe_raises_when_the_integration_fails(integration_fails):
    model = small_model()

    with pytest.raises(RuntimeError, match="Required step size is too small"):
        model.solve_fBE(np.zeros(30), {"method": "LSODA"})


def test_solve_nbe_raises_when_the_integration_fails(integration_fails):
    model = small_model()

    with pytest.raises(RuntimeError, match="Required step size is too small"):
        model.solve_nBE(np.linspace(1.0, 2.0, 5), lambda x, Y: 0.0 * Y, 1.0)
    assert model.getAbundance() is None


def test_solve_nbe_stores_the_abundance():
    model = small_model()

    Y = model.solve_nBE(np.linspace(1.0, 2.0, 5), lambda x, Y: 0.0 * Y, 1.0)

    assert model.getAbundance() is Y


def test_fbe_lfc_marks_a_failed_integration_as_failed_not_solved(
        tmp_path, integration_fails):
    args = fBE_LFC.parse_args(["--lepton", "muon", "--ratio", "1000", "--f_num", "5",
                               "--q_num", "30"])
    config = fBE_LFC.build_config(args)

    outcome = fBE_LFC.process_index(3, 1.0e8, str(tmp_path), config)

    assert outcome == "failed"
    assert not (tmp_path / axion_grid.part_filename(3)).exists()
    assert (tmp_path / axion_grid.fail_filename(3)).exists()
