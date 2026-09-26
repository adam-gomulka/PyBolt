"""Put the repository root on the import path.

The generation script ``fBE_LFC.py`` lives at the repository root rather than
inside the ``PyBolt`` package, so the tests need the root importable to reach it.
"""

import os
import sys

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

import pytest

# Tests that run vegas integrals or full Boltzmann solves take minutes. They run
# only when PYBOLT_SLOW=1 is set, so the default suite stays fast.
slow = pytest.mark.skipif(
    os.environ.get("PYBOLT_SLOW") != "1",
    reason="slow physics check; set PYBOLT_SLOW=1 to run",
)
