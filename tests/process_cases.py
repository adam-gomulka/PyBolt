"""The built-in processes at fixed parameters, shared by the golden-value tests.

make_process_golden.py records their outputs; test_process_golden.py checks them.
"""

import functools

import numpy as np

from PyBolt.processes import (
    DecayToX,
    LeptonAnnihilationToAxionMB,
    PrimakoffScatteringMB,
)

M_MU = 0.10565
G_MU = 2.0
M_E = 0.000511
COUPLING = 1e-7

X = np.array([0.5, 3.0, 12.0])  # x = m_mu / T
Q = np.linspace(0.1, 15.0, 8)
Y = 1e-3
# f = 0.3 f_eq: partly equilibrated, so (1 - f/f_eq) and (f - f_eq) both matter.
F_FRACTION = 0.3


def feq(q):
    """Physical Bose-Einstein f_eq, the axion's."""
    return 1.0 / np.expm1(q)


@functools.lru_cache(maxsize=None)
def cases():
    """name -> process. Built once: tabulating takes a few seconds."""
    mu = M_E / M_MU
    out = {
        "decay": DecayToX(M_MU, G_MU, COUPLING, M_E, M_MU**4 * (1 - mu**2) ** 2 / 4),
    }
    for simplify, tag in ((False, "full"), (True, "simple")):
        out["ann_" + tag] = LeptonAnnihilationToAxionMB(M_MU, G_MU, COUPLING, simplify)
        out["pri_" + tag] = PrimakoffScatteringMB(M_MU, G_MU, COUPLING, simplify)
        out["ann_tab_" + tag] = LeptonAnnihilationToAxionMB(
            M_MU, G_MU, COUPLING, simplify).tabulate(X, Q)
        out["pri_tab_" + tag] = PrimakoffScatteringMB(
            M_MU, G_MU, COUPLING, simplify).tabulate(X, Q)
    return out


def legacy_outputs(process):
    """(collisionTerm rows over X, rate over X), on the legacy (x, q^2 f) interface."""
    q2feq = Q**2 * feq(Q)
    C = np.array([process.collisionTerm(x, Q, F_FRACTION * q2feq, q2feq) for x in X])
    R = np.array([float(process.rate(x, Y)) for x in X])
    return C, R
