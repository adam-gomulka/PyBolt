"""Record the built-in processes' outputs on the pre-change (x, q^2 f) interface.

Run once, before processes.py changes, from the repository root:

    python tests/make_process_golden.py

The stored file is that recording with the Primakoff collision terms (C_pri_*)
doubled, once they were made to count both lepton charges, and then re-recorded
with the cancellation-free ek integrand. It was re-recorded again when g_rho and
h_s became monotone PCHIP interpolants: the collision terms did not move, and the
rates moved by at most 0.095% through s in their inverse terms. Re-running this script
reproduces it to rounding (the x -> T round trip costs an ulp), not bit for bit.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repository root, for PyBolt

import numpy as np

import process_cases


def main():
    arrays = {}
    for name, process in process_cases.cases().items():
        C, R = process_cases.legacy_outputs(process)
        arrays["C_" + name] = C
        arrays["R_" + name] = R

    path = os.path.join(HERE, "data", "process_golden.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)
    print("wrote", path)


if __name__ == "__main__":
    main()
