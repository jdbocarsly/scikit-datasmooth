"""Pin results to those of the 0.7.2 implementation (see generate_reference.py)."""
from pathlib import Path

import numpy as np
import pytest

from scikits import datasmooth as ds
from scikits.datasmooth import regularsmooth as rs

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
    tol = 1e-8
    if case["func"] == "smooth_data":
        # The normal equations are ill-conditioned for d=4 (cond up to ~1e12
        # here), so results differ between BLAS builds by ~eps * cond.
        kw = case.get("kwargs", {})
        x, y = case["args"]()
        data = rs.Data(x, y, kw.get("xhat"))
        mats = rs.RegularizationMatrices(
            data, kw.get("d", 2) + kw.get("derivative", 0), kw.get("weights"),
            kw.get("relative", False),
            kw.get("midpointrule", False) and kw.get("xhat") is None)
        A, _ = mats.build_linear_system(float(np.asarray(lmbd)) if f"{name}__lmbd"
                                        in REF else kw["lmbd"], data)
        tol += 1e-15 * np.linalg.cond(np.asarray(A))
    elif case["func"] == "smooth_data_constr":
        tol = 1e-5  # interior-point solver tolerance
    np.testing.assert_allclose(yhat, ref, rtol=tol,
                               atol=tol * np.max(np.abs(ref)))
