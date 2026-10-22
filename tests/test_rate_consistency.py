"""The fBE collision term and the nBE rate of a process describe the same production.

With no axions yet (f = 0), integrating the phase-space source over momenta gives the
number rate,

    R = int d^3p/(2 pi)^3 C/(2E) = T^3/(4 pi^2) int q (C/T) dq,

and with simplify=True every particle is Maxwell-Boltzmann, so R must equal the rate
built from the class's own <sigma v> and MB densities. The nBE's number_rate uses
Fermi-Dirac leptons and Bose-Einstein photons instead, so it is not compared directly.

g_1 counts the spin states of one charge. Annihilation pairs l+ with l-; Primakoff
scattering happens on both l+ and l-, so its rate carries a factor 2. The fBE term
used to count one charge only, half the production of the nBE.
"""

import numpy as np
import pytest

from PyBolt.cosmology import nmeq_MB
from PyBolt.processes import LeptonAnnihilationToAxionMB, PrimakoffScatteringMB

M_MU = 0.10565
G_MU = 2.0
Q = np.linspace(1e-3, 60.0, 1500)
X = (1.0, 3.0)


def integrated_collision(process, T):
    """T^3/(4 pi^2) int q (C/T) dq at f = 0 [GeV^4]."""
    C = process.collision(T, Q, np.zeros_like(Q), np.exp(-Q))
    return T**3 / (4 * np.pi**2) * np.trapezoid(Q * C, Q)


def photon_density_MB(T):
    return 2 * T**3 / np.pi**2


@pytest.mark.parametrize("x", X)
def test_annihilation_collision_integrates_to_its_number_rate(x):
    process = LeptonAnnihilationToAxionMB(M_MU, G_MU, 1e-7, simplify=True)
    T = M_MU / x
    expected = nmeq_MB(x, G_MU, M_MU) ** 2 * process.sigmaV_ann(x)

    # A ratio: the rates are ~1e-26 GeV^4, inside approx's default absolute tolerance.
    assert integrated_collision(process, T) / expected == pytest.approx(1.0, rel=5e-3)


@pytest.mark.parametrize("x", X)
def test_primakoff_collision_counts_both_lepton_charges(x):
    process = PrimakoffScatteringMB(M_MU, G_MU, 1e-7, simplify=True)
    T = M_MU / x
    expected = 2 * nmeq_MB(x, G_MU, M_MU) * photon_density_MB(T) * process.sigmaV_prim(x)

    # A ratio: the rates are ~1e-26 GeV^4, inside approx's default absolute tolerance.
    assert integrated_collision(process, T) / expected == pytest.approx(1.0, rel=5e-3)
