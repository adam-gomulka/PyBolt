"""Processes learn the species X from the Model they are added to."""

import warnings

import numpy as np
import pytest

from PyBolt import boltzmann_solver as bz
from PyBolt.processes import DecayToX, LeptonAnnihilationToAxionMB, Process
from PyBolt.species import Species

M_MU = 0.10565
M_E = 0.000511
X = np.linspace(0.01, 20.0, 30)  # T_end = m_mu / 20, about 5 MeV
Q = np.linspace(0.1, 15.0, 20)
T_END = M_MU / X[-1]


def decay():
    mu = M_E / M_MU
    return DecayToX(M_MU, 2.0, 1e-7, M_E, M_MU**4 * (1 - mu**2) ** 2 / 4)


def test_an_unbound_process_reports_the_massless_boson():
    assert decay().species == Species()


def test_bind_species_binds_and_returns_the_process():
    process = decay()
    species = Species(0.01, 1.0, "b")
    assert process.bind_species(species) is process
    assert process.species == species


def test_rebinding_an_equal_species_is_a_no_op():
    process = decay().bind_species(Species(0.01))
    process.bind_species(Species(0.01))
    assert process.species == Species(0.01)


def test_binding_a_different_species_is_refused():
    process = decay().bind_species(Species(0.01))
    with pytest.raises(ValueError, match="already bound"):
        process.bind_species(Species(0.02))


def test_bind_species_takes_only_a_species():
    with pytest.raises(TypeError, match="Species"):
        decay().bind_species(0.01)


def test_the_model_builds_its_species_from_its_arguments():
    assert bz.Model(M_MU, 0.01, 2.0, "f").species == Species(0.01, 2.0, "f")


def test_add_process_binds_the_model_species():
    model = bz.Model(M_MU, 0.01, 1.0, "b")
    process = decay()
    model.add_process(process)
    assert process.species == model.species


def test_a_process_cannot_serve_two_different_species():
    process = decay()
    bz.Model(M_MU, 0.01, 1.0, "b").add_process(process)
    with pytest.raises(ValueError, match="already bound"):
        bz.Model(M_MU, 0.02, 1.0, "b").add_process(process)


def model_with(mass, process):
    model = bz.Model(M_MU, mass, 1.0, "b", x=X, q=Q)
    model.add_process(process)
    return model


def test_a_massless_only_process_warns_when_the_mass_matters():
    model = model_with(0.5 * T_END, LeptonAnnihilationToAxionMB(M_MU, 2.0, 1e-7))
    with pytest.warns(UserWarning, match=r"LeptonAnnihilationToAxionMB.*0\.5"):
        model.solve_nBE(X)


class MasslessToy(Process):
    """A toy process that treats X as massless and does nothing, cheap to solve."""

    def collision(self, T, q, f, f_eq):
        return np.zeros_like(q)

    def number_rate(self, T, Y):
        return 0.0 * Y


def test_a_massless_only_process_warns_on_solve_fBE():
    model = model_with(0.5 * T_END, MasslessToy(M_MU, 2.0, 1e-7))
    with pytest.warns(UserWarning, match="MasslessToy"):
        model.solve_fBE(solver_options={"method": "LSODA"})


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_deprecated_rate_path_does_not_warn_about_unused_processes():
    model = model_with(0.5 * T_END, LeptonAnnihilationToAxionMB(M_MU, 2.0, 1e-7))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.solve_nBE(X, lambda x_, Y_: 0.0 * Y_, 0.0)


def test_a_massless_only_process_is_silent_for_a_negligible_mass():
    model = model_with(1e-6 * T_END, LeptonAnnihilationToAxionMB(M_MU, 2.0, 1e-7))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.solve_nBE(X)


class MassiveReady(Process):
    """A toy process that declares it handles a massive X."""

    massive_X_supported = True

    def collision(self, T, q, f, f_eq):
        return np.zeros_like(q)

    def number_rate(self, T, Y):
        return 0.0 * Y


def test_a_process_that_supports_a_massive_X_never_warns():
    model = model_with(0.5 * T_END, MassiveReady(M_MU, 2.0, 1e-7))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.solve_nBE(X)


class NoSuperInit(Process):
    """A toy process whose __init__ skips Process.__init__, as some user code does."""

    def __init__(self, rate):
        self._rate = rate

    def collision(self, T, q, f, f_eq):
        return np.zeros_like(q)

    def number_rate(self, T, Y):
        return self._rate * (1.0 - Y)


def test_a_process_that_skips_the_base_init_can_still_be_bound():
    process = NoSuperInit(0.0)
    assert process.species == Species()
    model = bz.Model(M_MU, 0.0, 2.0, "f", x=X, q=Q)
    model.add_process(process)
    assert process.species == model.species
    np.testing.assert_array_equal(model.solve_nBE(X).Y, 0.0)
