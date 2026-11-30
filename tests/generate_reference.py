"""Regenerate ``reference_v072.npz`` from the 0.7.2 implementation.

The module source is read from git history (commit ``REFERENCE_COMMIT``, the
minimal port of 0.7.1 to modern NumPy) so the reference stays fixed even when
the package itself changes. Run from the repository root::

    python tests/generate_reference.py

Only needed if the cases in ``reference_cases.py`` change.
"""
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference_cases import CASES  # noqa: E402

REFERENCE_COMMIT = "c2423df"
MODULE_PATH = "scikits/datasmooth/regularsmooth.py"


def load_reference_module():
    src = subprocess.run(
        ["git", "show", f"{REFERENCE_COMMIT}:{MODULE_PATH}"],
        cwd=HERE.parent, check=True, capture_output=True, text=True,
    ).stdout
    mod = types.ModuleType("reference_regularsmooth")
    exec(compile(src, "reference_regularsmooth.py", "exec"), mod.__dict__)
    return mod


def main():
    ref = load_reference_module()
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, case in CASES.items():
            res = getattr(ref, case["func"])(*case["args"](),
                                             **case.get("kwargs", {}))
            if isinstance(res, tuple):
                out[f"{name}__y"] = np.asarray(res[0], dtype=float).ravel()
                out[f"{name}__lmbd"] = np.asarray(float(np.asarray(res[1]).item()))
            else:
                out[f"{name}__y"] = np.asarray(res, dtype=float)
            print(f"{name}: ok")
    np.savez(HERE / "reference_v072.npz", **out)


if __name__ == "__main__":
    main()
