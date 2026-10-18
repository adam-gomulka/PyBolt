"""Record the built-in processes' outputs on the pre-change (x, q^2 f) interface.

Run once, before processes.py changes, from the repository root:

    python tests/make_process_golden.py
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
