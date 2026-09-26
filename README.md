# PyBolt
PyBolt is a Python framework for the computation of dark matter relic density and energy distribution. The framework allows to construct models with the parameters and processes provided by the user (or selected from the library of classes) and to solve number density Boltzmann equation or the Boltzmann equation for the phase-space density for the given models.

Authors: Maxim Laletin, Michał Łukawski, Adam Gomułka

## Current version

The current version includes:
1) 2-body decay process that produce one dark matter particle (which is the case of some dark radiation models like axions from lepton flavor-violating decays);
2) Simplified treatment of the lepton annihilation into an axion and photon (assuming Maxwell-Boltzmann distribution for leptons)
3) Simplified treatment of the Primakoff scattering on leptons (assuming Maxwell-Boltzmann distribution for leptons)
4) Expansion histories: standard radiation domination, and early matter domination ending in reheating (`PyBolt.background`)

## Installation

Requires Python 3.10 or newer. From the repository root:

```bash
pip install -e .
```

## Quickstart

Axion production from muons, for one value of the decay constant $f_a$.

```python
import numpy as np
from PyBolt.boltzmann_solver import Model
from PyBolt.processes import LeptonAnnihilationToAxionMB, PrimakoffScatteringMB

m_mu, g_mu = 0.10565, 2.0          # muon mass [GeV] and internal dof
f_a = 1e7                          # axion decay constant [GeV]

x = np.linspace(1e-3, 30.0, 500)   # x = m_mu / T, from T = 105 GeV down to 3.5 MeV
q = np.linspace(1e-2, 20.0, 250)   # q = p / T; must be positive and uniform

model = Model(m_mu, 1e-10, 1.0, "b")   # m sets x = m/T; massless boson axion, g = 1
model.changeGrid(x, q)

ann = LeptonAnnihilationToAxionMB(m_mu, g_mu, 1 / f_a)
pri = PrimakoffScatteringMB(m_mu, g_mu, 1 / f_a)

# Number-density equation: final comoving abundance Y = n/s. Takes seconds.
Y = model.solve_nBE(x, lambda x_, Y_: ann.rate(x_, Y_) + pri.rate(x_, Y_), 0.0)
print("Y (nBE) =", Y[-1])

# Phase-space equation: the full spectrum. Tabulating the collision kernels
# first makes it much faster; still expect minutes.
for process in (ann, pri):
    model.addCollisionTerm(process.tabulate(x, q).collisionTerm)

model.solve_fBE(
    np.zeros(q.size),
    {"method": "LSODA", "rtol": 1e-6, "atol": 1e-24, "lband": 2, "uband": 2},
)
print("Y (fBE) =", model.getDensity()[-1])
model.plotFinalPDF()
```

To use a reheating history instead, pass a background to the model, e.g.
`Model(..., background=SuddenDecayReheating(T_rh=0.1))` from `PyBolt.background`.

## Conventions

- Energies and temperatures are in GeV.
- `x = m/T`, with `m` the model's mass. Every process must be built with the same mass, since processes read `x` as `m1/T`.
- The phase-space solver evolves `q^2 f(q)`, not `f(q)`. `getSolution()`, `equilibriumFunction()` and the `f`, `feq` arguments of collision terms all carry that factor.

## Scanning over the decay constant

`fBE_LFC.py` solves a grid of $f_a$ values from the command line and writes the final
spectra (or yields) to a file. See `python fBE_LFC.py --help`.

`fBE_LFV.py` does the same for lepton flavour-violating decays, $\tau \to \mu a$ and
$\mu \to e a$, e.g. `python fBE_LFV.py --lepton muon --ratio 100 --output fa_mu_dec.dat`.

## Tests

```bash
pytest tests
```

Slow physics checks run only with `PYBOLT_SLOW=1`.

`Background_comparison.ipynb` compares the expansion histories. Its plotting uses
`figkit`, a separate plotting helper that is not part of this repository.
