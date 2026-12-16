"""Baseline for tests/test_gas_director.py::test_off_matches_baseline: a short discharge of the axial (vane) model
with no gas director, made with the code from before the gas director was added (2026-12-15).

Run:  python tests/make_gas_director_baseline.py [code root]
(code root: the folder holding the thermal package to use; default this repository). The model inputs come from
gas_director_case() in test_gas_director.py (tinless_model_input.yaml with fixed overrides), so an edit to the
pinned keys of that input file needs a new baseline.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = sys.argv[1] if len(sys.argv) > 1 else ROOT
sys.path.insert(0, CODE)
sys.path.insert(1, HERE)

import numpy as np  # noqa: E402

import thermal  # noqa: E402
assert os.path.abspath(thermal.__file__).startswith(os.path.abspath(CODE)), thermal.__file__
from test_gas_director import short_run, BASELINE  # noqa: E402

if __name__ == '__main__':
    np.savez(BASELINE, **short_run({}))
    print('saved', BASELINE, 'with', thermal.__file__)
