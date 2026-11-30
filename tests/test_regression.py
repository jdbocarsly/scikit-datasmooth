"""Pin results to those of the 0.7.2 implementation (see generate_reference.py)."""
from pathlib import Path

import numpy as np
import pytest

from scikits import datasmooth as ds

from reference_cases import CASES

REF = np.load(Path(__file__).with_name("reference_v072.npz"))


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_reference(name):
    case = CASES[name]
    if case.get("requires"):
        pytest.importorskip(case["requires"])
    res = getattr(ds, case["func"])(*case["args"](), **case.get("kwargs", {}))
    if f"{name}__lmbd" in REF:
        yhat, lmbd = res
        assert float(np.asarray(lmbd)) == pytest.approx(
            float(REF[f"{name}__lmbd"]), rel=1e-6)
    else:
        yhat = res
    ref = REF[f"{name}__y"]
    yhat = np.asarray(yhat)
    assert yhat.shape == ref.shape
    tol = 1e-5 if case["func"] == "smooth_data_constr" else 1e-8
    np.testing.assert_allclose(yhat, ref, rtol=tol,
                               atol=tol * np.max(np.abs(ref)))
