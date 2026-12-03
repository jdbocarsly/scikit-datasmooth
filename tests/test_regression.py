"""Check results against the 0.7.2 code (the minimal port of 0.7.1).

The linear algebra is compared at the regularization parameter chosen by
0.7.2. The parameter itself is compared only where the 0.7.2 optimizer did
not stall at its starting guess (lmbd_guess=1.0), which it did in several of
these cases.
"""
from pathlib import Path

import numpy as np
import pytest

from scikits import datasmooth as ds
from scikits.datasmooth.regularsmooth import _RegularizationProblem

from reference_cases import CASES

REF = np.load(Path(__file__).with_name("reference_v072.npz"))

#: cases in which the 0.7.2 Nelder-Mead search actually moved off the guess
LEGACY_OPTIMIZER_CONVERGED = ["gcv_d2", "deriv1_gcv", "weights_gcv"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_v072_at_same_lambda(name):
    case = CASES[name]
    if case.get("requires"):
        pytest.importorskip(case["requires"])
    kwargs = dict(case.get("kwargs", {}))
    if f"{name}__lmbd" in REF:
        kwargs.pop("stdev", None)
        kwargs["lmbd"] = float(REF[f"{name}__lmbd"])
    yhat = getattr(ds, case["func"])(*case["args"](), **kwargs)
    ref = REF[f"{name}__y"]
    assert yhat.shape == ref.shape
    # 0.7.2 solved the normal equations directly, so its own error grows
    # with their condition number (up to ~1e-4 for the d=4 cases here; see
    # test_solution_accuracy_high_precision), so scale the tolerance by it.
    tol = 1e-8
    if case["func"] == "smooth_data":
        x, y = case["args"]()
        p = _RegularizationProblem(x, y, kwargs.get("xhat"),
                                   kwargs["d"] + kwargs.get("derivative", 0),
                                   kwargs.get("weights"),
                                   kwargs.get("relative", False),
                                   kwargs.get("midpointrule", False))
        tol += 1e-15 * np.linalg.cond(p.MtWM + kwargs["lmbd"] * p.DtUD)
    elif case["func"] == "smooth_data_constr":
        tol = 1e-5  # interior-point solver tolerance
    np.testing.assert_allclose(yhat, ref, rtol=tol,
                               atol=tol * np.max(np.abs(ref)))


def test_legacy_stalled_cases_are_identified():
    stalled = {k[:-6] for k in REF.files
               if k.endswith("__lmbd") and abs(float(REF[k]) - 1) < 1e-3}
    expected = {k[:-6] for k in REF.files if k.endswith("__lmbd")}
    assert stalled == expected - set(LEGACY_OPTIMIZER_CONVERGED)


@pytest.mark.parametrize("name", LEGACY_OPTIMIZER_CONVERGED)
def test_lambda_agrees_with_v072_where_it_converged(name):
    case = CASES[name]
    _, lmbd = ds.smooth_data(*case["args"](), **case["kwargs"])
    assert np.log10(lmbd) == pytest.approx(
        np.log10(float(REF[f"{name}__lmbd"])), abs=0.05)


@pytest.mark.parametrize("name", ["gcv_d4_jitter", "stdev_midpoint_d4",
                                  "scattered_gcv_d4", "weights_fixed"])
def test_solution_accuracy_high_precision(name):
    """The QR solve should agree with a 50-digit solve to ~1e-9.

    QR error scales with sqrt(cond) of the normal equations (~2e6 for the
    worst case here), i.e. ~1e-10; 0.7.x's normal-equation solve was ~7e-7.
    """
    mp = pytest.importorskip("mpmath")

    case = CASES[name]
    x, y = case["args"]()
    kw = case["kwargs"]
    lmbd = float(REF[f"{name}__lmbd"]) if f"{name}__lmbd" in REF else kw["lmbd"]
    p = _RegularizationProblem(x, y, kw.get("xhat"), kw["d"], kw.get("weights"),
                               kw.get("relative", False),
                               kw.get("midpointrule", False))
    with mp.workdps(50):
        WhM, UhD = mp.matrix(p._WhM.tolist()), mp.matrix(p._UhD.tolist())
        A = WhM.T * WhM + mp.mpf(lmbd) * (UhD.T * UhD)
        b = WhM.T * mp.matrix(p._Why.tolist())
        exact = np.array(mp.lu_solve(A, b).tolist(), dtype=float).ravel()
    np.testing.assert_allclose(p.solve(lmbd), exact, rtol=0, atol=1e-9)
