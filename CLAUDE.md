# PyBolt (Phase-Space & Number-Density Boltzmann Solver)

Standalone git repository (`PyBolt`, local branch `fix/monotone-dofs`, installed in `/opt/homebrew/Caskroom/miniforge/base/envs/axions/bin/python`). Computes thermal axion momentum spectra `f(q)` (`fBE_LFC.py`, `fBE_LFV.py`) across standard and continuous two-fluid reheating histories (`PyBolt.background`).

## Critical reproducibility & cluster invariants

- **Deployed kruk commit (`009de59` vs local `59d5e89`):** kruk's live `~/Workplace/PyBolt` is intentionally pinned at commit **`009de59`** (includes the 2026-10-22 two-charge Primakoff and entropy-conserving `gtilda` fixes used for both muon `late_reh_prod_v2` and tau `tau_reh_prod[_ext]` tables). Local `HEAD` (`59d5e89`) has three un-deployed commits (`07094d6` PCHIP dof interpolants, `4ad6c85` large-x rate guards, `59d5e89` refactor) that shift yields by ~0.2–1.5%. **Do not deploy newer PyBolt commits to kruk/Helios without explicit user approval.**
- **`submit_axion.sh --dry-run` trap:** on kruk, `./submit_axion.sh ... --dry-run` submits a **real PBS job** that writes all-zero part files into `distributions/<Channel>/<study>/<run>/parts/` and merges an all-zero `fa.dat` with `partial = False` (`2_late_reheating/docs/runs.md` L138). Never run `--dry-run` pointing `--output` at a real production study directory!
- **No heavy runs locally:** full 500-node kernel tabulations (`--tabulate True`) and `f_a` grids (~1 h on kruk) belong on the cluster, not the laptop.

## Running tests locally

```bash
/opt/homebrew/Caskroom/miniforge/base/envs/axions/bin/python -m pytest tests
```
Pass `PYBOLT_SLOW=1` only when explicitly running slow physics integration checks. See `docs/WORKFLOW.md` for cluster chunking, `run_layout.py`, and `meta.json` resume semantics.
