"""Deterministic inputs shared by the reference generator and regression tests."""
import numpy as np


def ordered(n=100, jitter=False, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, n)
    if jitter:
        x = x + 2 * np.pi / n * (rng.random(n) - 0.5)
    y = np.sin(x) + noise * rng.standard_normal(n)
    return x, y


def scattered(n=50, seed=1, noise=0.1):
    rng = np.random.default_rng(seed)
    x = 2 * np.pi * rng.random(n)
    y = np.sin(x) + noise * rng.standard_normal(n)
    return x, y


def _xhat_for_scattered():
    x, _ = scattered()
    return np.linspace(x.min() - 0.1, x.max() + 0.1, 200)


def _positive():
    rng = np.random.default_rng(2)
    x = np.linspace(0, 1, 80)
    yt = 1.0 + 4 * x / (1 + 4 * x)
    return x, yt * (1 + 0.03 * rng.standard_normal(x.size))


def _weights():
    return np.random.default_rng(3).uniform(0.2, 2.0, 100)


def _constrained():
    rng = np.random.default_rng(4)
    n = 60
    x = np.linspace(0, 1, n)
    y = 4 * x / (1 + 4 * x) + 0.05 * rng.standard_normal(n)
    return x, y


def _constraints(x):
    n = x.size
    Aeq = np.zeros((1, n))
    Aeq[0, 0] = 1.0
    beq = np.array([0.0])
    D1 = _dmat(x, 1)
    D2 = _dmat(x, 2)
    Ain = np.vstack((-D1, D2))
    bin_ = np.zeros((2 * n - 3, 1))
    return (Ain, bin_), (Aeq, beq)


def _dmat(x, d):
    # independent copy of the derivative matrix so the constraints do not
    # depend on the code under test
    D = np.identity(x.size)
    for k in range(1, d + 1):
        D = k * np.diff(D, axis=0) / (x[k:] - x[:-k])[:, None]
    return D


def _nonuniform():
    return np.cumsum(np.random.default_rng(5).uniform(0.5, 1.5, 15)), 3


def _constr_args():
    x, y = _constrained()
    ineq, eq = _constraints(x)
    return x, y, 4, 1e-2, ineq, eq


CASES = {
    "gcv_d2": dict(func="smooth_data", args=lambda: ordered(), kwargs=dict(d=2)),
    "gcv_d4_jitter": dict(func="smooth_data",
                          args=lambda: ordered(jitter=True, seed=6),
                          kwargs=dict(d=4)),
    "stdev_midpoint_d4": dict(func="smooth_data",
                              args=lambda: ordered(jitter=True, seed=7),
                              kwargs=dict(d=4, stdev=0.1, midpointrule=True)),
    "midpoint_d3_fixed": dict(func="smooth_data",
                              args=lambda: ordered(jitter=True, seed=8),
                              kwargs=dict(d=3, lmbd=1e-3, midpointrule=True)),
    "scattered_gcv_d4": dict(func="smooth_data", args=lambda: scattered(),
                             kwargs=dict(d=4, xhat=_xhat_for_scattered())),
    "deriv1_gcv": dict(func="smooth_data", args=lambda: ordered(seed=9),
                       kwargs=dict(d=2, derivative=1)),
    "deriv2_fixed": dict(func="smooth_data", args=lambda: ordered(seed=10),
                         kwargs=dict(d=2, derivative=2, lmbd=1e-4)),
    "weights_fixed": dict(func="smooth_data", args=lambda: ordered(seed=11),
                          kwargs=dict(d=3, lmbd=1e-2, weights=_weights())),
    "weights_gcv": dict(func="smooth_data", args=lambda: ordered(seed=11),
                        kwargs=dict(d=2, weights=_weights())),
    "relative_stdev": dict(func="smooth_data", args=_positive,
                           kwargs=dict(d=2, stdev=0.03, relative=True)),
    "derivative_matrix_d3": dict(func="derivative_matrix", args=_nonuniform),
    "constrained": dict(func="smooth_data_constr", args=_constr_args,
                        requires="cvxopt"),
}
