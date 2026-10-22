# PyBolt notebooks

A tour of everything the current version of PyBolt does, one topic per notebook. They
are committed with their outputs; to re-run one, start Jupyter in this directory (the
notebooks add the repository root to `sys.path`, so `pip install -e .` is optional).

| notebook | covers | runtime |
|---|---|---|
| [01_quickstart](01_quickstart.ipynb) | axions from muons: `Model`, annihilation and Primakoff processes, their cross sections, `tabulate`, `solve_nBE` / `solve_fBE` and their results, initial conditions, channels, `simplify`, `omega_h2`, Delta N_eff | ~1 min |
| [02_species_and_thermodynamics](02_species_and_thermodynamics.ipynb) | `Species`: `f_eq`, `n_eq`, `n_eq_scaled`, `Y_eq` for any mass and statistics; `equilibriumFunction`; the dof tables, `H`, `s_ent` and the other `cosmology` functions; constants | seconds |
| [03_expansion_histories](03_expansion_histories.ipynb) | `StandardCosmology`, `SuddenDecayReheating`, `PerturbativeReheating`; what they do to yields and spectra; writing your own `Background` | ~1 min |
| [04_decays_and_massive_species](04_decays_and_massive_species.ipynb) | `DecayToX`: lepton flavour-violating decays, several masses in one model, `bind_species`, massive freeze-in and its relic density, the massless-kinematics warning | seconds |
| [05_thermal_freeze_out](05_thermal_freeze_out.ipynb) | `SelfAnnihilationNBE` and `s_p_wave`: a WIMP against the semi-analytic estimate, the cross section for Omega h^2 = 0.12, mass, partial-wave and statistics dependence, freeze-out during reheating | seconds |
| [06_custom_processes_and_api](06_custom_processes_and_api.ipynb) | `add_collision`, subclassing `Process`, the input checks, `SolverInfo` and logging, the deprecated interface and its replacements | seconds |
| [07_parameter_scans](07_parameter_scans.ipynb) | scanning f_a with `adopt_table`; `fBE_LFC.py` and `fBE_LFV.py` in serial and parts mode; `axion_grid`; `run_layout.py` | ~1 min |
