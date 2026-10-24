# PyBolt
PyBolt is a Python framework for the computation of dark matter relic density and energy distribution. The framework allows to construct models with the parameters and processes provided by the user (or selected from the library of classes) and to solve number density Boltzmann equation or the Boltzmann equation for the phase-space density for the given models.

Authors: Maxim Laletin, Michał Łukawski, Adam Gomułka

## Current version

The current version includes:
1) 2-body decay process that produce one dark matter particle (which is the case of some dark radiation models like axions from lepton flavor-violating decays);
2) Simplified treatment of the lepton annihilation into an axion and photon (assuming Maxwell-Boltzmann distribution for leptons)
3) Simplified treatment of the Primakoff scattering on leptons (assuming Maxwell-Boltzmann distribution for leptons)
4) Expansion histories: standard radiation domination, and early matter domination ending in reheating (`PyBolt.background`)
5) A dark-matter species of any mass and statistics (`PyBolt.species.Species`, built by the `Model` from `mDM`, `g_dof` and `p_type`), with exact massive-X kinematics in `DecayToX`
6) Observables on the results: `omega_h2()` (Omega h^2 today) and `mean_q()` (the mean momentum p/T)
7) Number-density freeze-out of a thermal relic: `SelfAnnihilationNBE` with `<sigma v>` from `s_p_wave(a, b, mass)`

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

model = Model(m_mu, 1e-10, 1.0, "b")   # m sets the variable x = m/T; massless boson axion, g = 1
model.changeGrid(x, q)

ann = LeptonAnnihilationToAxionMB(m_mu, g_mu, 1 / f_a)
pri = PrimakoffScatteringMB(m_mu, g_mu, 1 / f_a)

# Tabulating the collision kernels makes the phase-space solve fast; building the
# tables takes about half a minute.
for process in (ann, pri):
    model.add_process(process.tabulate(x, q))

# Number-density equation: final comoving abundance Y = n/s. Takes seconds.
nbe = model.solve_nBE(x, Y0=0.0)
print("Y (nBE) =", nbe.Y[-1])

# Phase-space equation: the full spectrum, starting from f = 0.
fbe = model.solve_fBE(
    solver_options={"method": "LSODA", "rtol": 1e-6, "atol": 1e-24, "lband": 2, "uband": 2},
)
print("Y (fBE) =", fbe.density()[-1])
fbe.plot_final()
```

To use a reheating history instead, pass a background to the model, e.g.
`Model(..., background=SuddenDecayReheating(T_rh=0.1))` from `PyBolt.background`.

## Conventions

- Energies and temperatures are in GeV.
- The solvers integrate in `x = m/T`, with `m` the model's mass. It only sets the variable: processes added with `add_process` may have any mass. A process's `tabulate(x, q)` takes its own `x = m1/T`, so with `m1 != m` pass `x * m1 / m`, where `x = m/T` is the model's grid.
- `mDM`, `g_dof` and `p_type` define the species X the model evolves (`model.species`). Every built-in rate uses its `Y_eq`, and the fBE its temperature-dependent `f_eq`. `DecayToX` supports any mass and statistics; the annihilation and Primakoff kinematics treat X as massless, and the `Model` warns (`UserWarning`) when `mDM/T` exceeds 0.1 at the end of a run. For a massless species with `g_dof = 1` and `p_type = "b"` the numbers are unchanged from earlier versions, apart from the exact `DecayToX` kinematic limits, which shift lepton flavor-violating yields by at most about 1e-4 (tau -> mu by +8.5e-5, mu -> e by -8.0e-6). Models with `g_dof != 1` or `p_type` `"f"` or `"m"` now use their own equilibrium and statistics, which changes their results relative to earlier versions.
- `PrimakoffScatteringMB.collision` counts scattering on both lepton charges, as its `number_rate` and arXiv:2410.18186 do. It used to count one, so earlier phase-space Primakoff yields were half as large; combined muon yields move by +11% at $f_a = 10^7$ GeV and +18% at $10^9$ GeV. `cosmology.gtilda` is now the log-derivative of the same $h_s$ spline that the entropy density uses, so the phase-space equation conserves $n/s$ for a decoupled species; this moves phase-space yields by about 0.2%.
- $g_\rho$ and $h_s$ are monotone (PCHIP) interpolants of the arXiv:1606.07494 table, and two added nodes join its last point (104.98 at 282 GeV) to the 106.75 plateau at 10 TeV; above 100 TeV they are clamped flat. The cubic splines used before overshot, so $h_s$ fell with $T$ and `gtilda` was negative near 10 MeV and 250 GeV, and the clamp at 282 GeV left a 1.7% step. Between the table nodes the dofs move by up to 3.1% (near 123 MeV); final yields at $f_a = 10^7$ GeV move by +0.27% (muon annihilation), +0.24% (muon Primakoff) and −1.5% ($\tau \to \mu a$).
- A process implements `collision(T, q, f, f_eq)`, returning `C[f]/T` for the physical distribution `f(q)`, and `number_rate(T, Y)`. `add_collision(func)` takes a plain function with the same signature as `collision`.
- The solvers return results that do not change when the model does. `solve_fBE` returns an `FBEResult` with `x`, `T`, `q`, `q2f` (`q^2 f`), `f` (the physical f), `density()`, `plot_final()`, `plot_2d()` and solver diagnostics in `info`; `solve_nBE` returns an `NBEResult` with `x`, `T`, `Y`, `species` and `info`. Both have `omega_h2()`; `FBEResult` also has `mean_q()`. The initial condition `f_init` is the physical f; `equilibriumFunction(q, T)` returns `q^2 f_eq` at temperature `T`, which may be omitted when `mDM/T` stays at or below `MASSLESS_LIMIT` (1e-6) over the whole x grid.
- Deprecated, still working: `addCollisionTerm`, `solve_nBE(x, Rate, Y0)` and `Process.collisionTerm(x, q, q^2 f, q^2 f_eq)`/`rate(x, Y)` use `x = m1/T` and the `q^2 f` form, and need every process mass to equal `m`. Also `solve_fBE(f0)` with `f0 = q^2 f`; `getSolution()`, `getDensity()`, `getAbundance()`, `plotFinalPDF()` and `plot2D()`, which read the last result; and using the `solve_nBE` result as an array.

## Notebooks

`notebooks/` walks through every feature, one topic per notebook: the quickstart,
species and thermodynamics, expansion histories, decays and massive species,
freeze-out, custom processes and the API, and parameter scans. See
[`notebooks/README.md`](notebooks/README.md).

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
