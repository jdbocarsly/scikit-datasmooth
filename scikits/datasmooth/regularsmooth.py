"""
Smooth data by regularization.

Implementation Notes
--------------------
    Smooth data by regularization as described in [1]. Optimal values
    for the regularization parameter, lambda, can be calculated using
    the generalized cross-validation method described in [2] or by
    constraining the standard deviation between the smoothed and
    measured data as described in [3]. Both methods for calculating
    lambda are reviewed in [1].

    Smoothing with constraints is also implemented, but without the
    features for determining an optimal value for the regularization
    parameter. Requires the optional ``cvxopt`` package.

References
----------
    [1] Comput. Chem. Eng. (2010) 34, 467
    [2] Anal. Chem. (2003) 75, 3631
    [3] AIChE J. (2006) 52, 325
"""

# Copyright (c) 2010, Jonathan Stickel
#
# All rights reserved.
#
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
#   Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
#   Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the
#   distribution.
#
#   Neither the name of Jonathan Stickel nor the names of any
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import operator
import warnings

import numpy as np
from scipy import linalg, optimize

try:  # constrained smoothing is optional
    import cvxopt
    from cvxopt import solvers as _cvxsolvers
except ImportError:  # pragma: no cover - depends on environment
    cvxopt = None
    _cvxsolvers = None

__all__ = [
    "smooth_data",
    "smooth_data_constr",
    "calc_derivative",
    "derivative_matrix",
    "derivative_points",
    "lambda_search",
    "fmin_options",
]

#: Settings for the search for the optimal regularization parameter. The
#: search covers ``lmbd_guess * 10**[-span, +span]`` with a grid of
#: ``points_per_decade`` points per decade, then refines the best grid point
#: to within ``xtol`` decades. Modify this dict in place to change them.
lambda_search = dict(span=8.0, points_per_decade=1, xtol=1e-2)

#: Deprecated and unused since 0.8 (the Nelder-Mead search it configured has
#: been replaced; see ``lambda_search``). Kept so that old imports still work.
fmin_options = dict(disp=False, maxfun=50, xtol=1e-2, ftol=1e-6)


# ---------------------------------------------------------------------------
# Derivative helpers
# ---------------------------------------------------------------------------

def _as_order(d, name="d"):
    try:
        d = operator.index(d)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {d!r}") from None
    if d < 0:
        raise ValueError(f"{name} must be non-negative, got {d}")
    return d


def _as_1d_float(a, name):
    arr = np.asarray(a, dtype=float)
    if arr.ndim != 1:
        arr = arr.ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def derivative_matrix(x, d=1):
    """Return the order-`d` finite-difference derivative matrix for grid `x`.

    The matrix has shape ``(len(x) - d, len(x))``. Row ``i`` is ``d!`` times
    the divided difference over ``x[i], ..., x[i+d]``, which is exact for
    polynomials of degree ``d`` on any (possibly non-uniform) grid. The
    estimate is located approximately at ``derivative_points(x, d)[i]``.
    """
    x = _as_1d_float(x, "x")
    d = _as_order(d)
    n = x.size
    if d >= n:
        raise ValueError(f"need more than d={d} points, got {n}")
    D = np.identity(n)
    for k in range(1, d + 1):
        dx = x[k:] - x[:-k]
        D = k * np.diff(D, axis=0) / dx[:, np.newaxis]
    return D


def calc_derivative(x, y, d=1):
    """Return the order-`d` finite-difference derivative of `y` w.r.t. `x`.

    The result has length ``len(x) - d``; see :func:`derivative_points` for
    the corresponding x-locations.
    """
    return derivative_matrix(x, d=d) @ _as_1d_float(y, "y")


def derivative_points(x, d=1):
    """Return the x-locations of the values returned by :func:`calc_derivative`.

    Each order-`d` difference uses the points ``x[i], ..., x[i+d]``; the
    location reported is their mean (exactly the midpoint/centre for a
    uniform grid). The result has length ``len(x) - d``.
    """
    x = _as_1d_float(x, "x")
    d = _as_order(d)
    if d >= x.size:
        raise ValueError(f"need more than d={d} points, got {x.size}")
    return np.convolve(x, np.full(d + 1, 1.0 / (d + 1)), mode="valid")


# ---------------------------------------------------------------------------
# Regularization problem
# ---------------------------------------------------------------------------

class _RegularizationProblem:
    """Pre-assembled matrices for the Tikhonov smoothing problem.

    Minimizes ``(y - M yhat)' W (y - M yhat) + lmbd/delta * yhat' D' U D yhat``
    where ``M`` linearly interpolates the smooth curve at ``xhat`` onto the
    data points ``x``, ``D`` is the order-`d` derivative matrix on ``xhat``,
    and ``W`` and ``U`` are diagonal weight/integration matrices.
    """

    def __init__(self, x, y, xhat=None, d=2, weights=None, relative=False,
                 midpointrule=False):
        x = _as_1d_float(x, "x")
        y = _as_1d_float(y, "y")
        if x.size != y.size:
            raise ValueError("x and y must be equal length 1D arrays")
        if xhat is None:
            if not np.all(np.diff(x) > 0):
                raise ValueError("x must be monotonically increasing if a "
                                 "separate xhat is not provided")
            xhat = x
        else:
            xhat = _as_1d_float(xhat, "xhat")
            if not np.all(np.diff(xhat) > 0):
                raise ValueError("xhat must be monotonically increasing")
        d = _as_order(d)
        if xhat.size < 2 or xhat.size <= d:
            raise ValueError(f"need at least max(2, d+1) = {max(2, d + 1)} "
                             f"smoothing points, got {xhat.size}")
        if relative and np.any(y == 0):
            raise ValueError("relative=True requires all y values to be "
                             "non-zero")

        self.x, self.y, self.xhat, self.d = x, y, xhat, d
        self.N, self.Nhat = x.size, xhat.size

        self.D = derivative_matrix(xhat, d)
        self.M = self._mapping_matrix()
        w, u = self._weight_vectors(weights, relative, midpointrule)
        self.w = w

        # Scale lambda so that it is roughly independent of N and x-range.
        delta = np.sum(self.D ** 2) / float(self.Nhat) ** (2 + d)
        # Least-squares blocks: minimize ||Wh (M yhat - y)||^2 + lmbd ||Uh D yhat||^2
        self._WhM = np.sqrt(w)[:, np.newaxis] * self.M
        self._Why = np.sqrt(w) * y
        self._UhD = np.sqrt(u / delta)[:, np.newaxis] * self.D

    # normal-equation matrices (used by the constrained QP and in tests)
    @property
    def MtWM(self):
        return self._WhM.T @ self._WhM

    @property
    def DtUD(self):
        return self._UhD.T @ self._UhD

    @property
    def MtWy(self):
        return self._WhM.T @ self._Why

    # -- construction helpers ------------------------------------------------
    def _mapping_matrix(self):
        """Linear interpolation matrix that maps `yhat` (at xhat) onto `x`."""
        x, xhat = self.x, self.xhat
        idx = np.searchsorted(xhat, x, side="right") - 1
        # allow "extrapolation", i.e. data beyond the ends of xhat
        idx = np.clip(idx, 0, self.Nhat - 2)
        frac = (x - xhat[idx]) / (xhat[idx + 1] - xhat[idx])
        rows = np.arange(self.N)
        M = np.zeros((self.N, self.Nhat))
        M[rows, idx] = 1.0 - frac
        M[rows, idx + 1] = frac
        return M

    def _weight_vectors(self, weights, relative, midpointrule):
        """Return the diagonals of the fit (W) and roughness (U) matrices."""
        if weights is None:
            w = np.ones(self.N)
        else:
            w = _as_1d_float(weights, "weights")
            if w.size != self.N:
                raise ValueError("weights must have the same length as y")
            if np.any(w < 0):
                raise ValueError("weights must be non-negative")
        if relative:
            w = w / self.y ** 2
        if midpointrule:
            # midpoint-rule integration weights; xhat is x here
            x = self.x
            b = np.empty(self.N)
            b[1:-1] = (x[2:] - x[:-2]) / 2.0
            b[0] = (x[1] - x[0]) / 2.0
            b[-1] = (x[-1] - x[-2]) / 2.0
            w = w * b
            start = self.d // 2
            u = b[start:start + self.Nhat - self.d]
        else:
            u = np.ones(self.Nhat - self.d)
        return w, u

    # -- solving -------------------------------------------------------------
    def _qr(self, lmbd):
        """QR-factorize the stacked least-squares system for `lmbd`.

        Working with the stacked system instead of the normal equations
        keeps the condition number at the square root of that of
        ``M'WM + lmbd D'UD``, which matters for large lambda or large d.
        """
        S = np.vstack((self._WhM, np.sqrt(lmbd) * self._UhD))
        Q, R = linalg.qr(S, mode="economic", check_finite=False)
        return Q, R

    def _solve_qr(self, Q, R):
        rhs = Q[:self.N].T @ self._Why
        try:
            return linalg.solve_triangular(R, rhs, check_finite=False)
        except linalg.LinAlgError:  # singular, e.g. lmbd = 0 with xhat
            return linalg.lstsq(R, rhs, check_finite=False)[0]

    def solve(self, lmbd):
        return self._solve_qr(*self._qr(lmbd))

    def residuals(self, yhat):
        return self.M @ yhat - self.y

    # -- criteria for choosing lambda ---------------------------------------
    def gcv(self, lmbd):
        """Generalized cross-validation variance estimate."""
        Q, R = self._qr(lmbd)
        r = self.residuals(self._solve_qr(Q, R))
        # H = M A^-1 M' W is similar to (W^1/2 M R^-1)(...)' = Q_top Q_top',
        # so trace(H) = ||Q_top||_F^2
        tr_H = np.sum(Q[:self.N] ** 2)
        return float(r @ r) / self.N / (1.0 - tr_H / self.N) ** 2

    def stdev_mismatch(self, lmbd, stdev, relative):
        """Squared difference between std(y - yhat) and the target `stdev`."""
        r = self.residuals(self.solve(lmbd))
        if relative:
            r = r / self.y
        return (np.std(r, ddof=1) - stdev) ** 2


def _minimize_log10(func, lmbd_guess):
    """Minimize ``func(lmbd)`` over log10(lmbd).

    A coarse scan over ``lmbd_guess * 10**[-span, span]`` locates the global
    minimum on the grid; it is then refined with a bounded Brent search to
    within ``xtol`` decades. Settings are in the module-level dict
    ``lambda_search``.
    """
    if not lmbd_guess > 0:
        raise ValueError("lmbd_guess must be positive")
    span = float(lambda_search["span"])
    npts = int(round(2 * span * lambda_search["points_per_decade"])) + 1
    center = np.log10(lmbd_guess)
    grid = np.linspace(center - span, center + span, npts)
    vals = np.array([func(10.0 ** p) for p in grid])
    vals[~np.isfinite(vals)] = np.inf
    i = int(np.argmin(vals))
    if i in (0, npts - 1):
        # Only warn if the criterion is still changing at the edge. At the
        # upper edge the fit converges to the least-squares polynomial of
        # degree d-1 (the lambda -> inf limit), so a slowly flattening
        # criterion there is not a problem; at the lower edge it may be.
        j, rtol = (1, 1e-3) if i == 0 else (npts - 2, 1e-2)
        if abs(vals[j] - vals[i]) > rtol * abs(vals[i]):
            warnings.warn(
                f"optimal lambda is at the edge of the search range "
                f"[{10 ** grid[0]:.3g}, {10 ** grid[-1]:.3g}]; the result may "
                f"not be optimal. Adjust lmbd_guess or lambda_search['span'].",
                RuntimeWarning, stacklevel=3)
        return float(10.0 ** grid[i])
    res = optimize.minimize_scalar(
        lambda p: func(10.0 ** p), bounds=(grid[i - 1], grid[i + 1]),
        method="bounded", options=dict(xatol=lambda_search["xtol"]))
    best = res.x if res.fun <= vals[i] else grid[i]
    return float(10.0 ** best)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def smooth_data(x, y, d=2, lmbd=None, derivative=0, xhat=None, stdev=None,
                lmbd_guess=1.0, weights=None, relative=False,
                midpointrule=False):
    """Return smoothed y-values and optimal regularization parameter.

    Smooths the `y`-values of 1D data by Tikhonov regularization. Also, return
    scaled regularization parameter `lmbd` used for smoothing when not provided.

    If neither the regularization parameter, `lmbd`, nor the standard deviation
    `stdev` are provided, then use generalized cross-validation to determine the
    optimal value for the regularization parameter.

    Parameters
    ----------
    x : array_like, 1D
        Data x-values. Must be strictly increasing unless `xhat` is given, in
        which case `x` may be scattered (unordered, repeated).
    y : array_like, 1D
        Data y-values.
    d : int, optional
        Derivative used to calculate roughness. When ``d = 2``, the 2nd
        derivative (i.e. the curvature) of the data is used to calculate
        roughness.
    lmbd : float, optional
        Scaled regularization parameter; larger values give smoother results.
        If given, only the smoothed values are returned.
    derivative : int, optional
        Return derivative of given order. The given value is added to the
        smoothing derivative, `d`, such that the returned derivative has the
        smoothness given by the input to `d`. The returned array has
        ``len(xhat) - derivative`` points located at
        ``derivative_points(xhat, derivative)``.
    xhat : array_like, 1D, optional
        A vector of x-values to use for the smooth curve; must be strictly
        increasing. Defaults to `x`.
    stdev : float, optional
        When provided, determine optimal value for lambda by matching the
        provided value with the standard deviation of yhat-y; if the option
        `relative` is True, then a relative standard deviation is inferred.
    lmbd_guess : float, optional
        Centre (in log scale) of the range searched for the optimal lambda;
        by default ``1e-8`` to ``1e8`` is searched (see ``lambda_search``).
    weights : array_like, 1D, optional
        A vector of non-negative weighting values for fitting each data point.
    relative : bool, optional
        Use relative differences for the goodness of fit term.
    midpointrule : bool, optional
        Use the midpoint rule for the integration terms rather than a
        direct sum; this option is ignored if `xhat` is provided.

    Returns
    -------
    y_smooth : ndarray
        The smooth y-values (or their derivative, if `derivative` > 0).
    lmbd : float
        'Optimal' scaled regularization parameter. Only returned when `lmbd`
        is not provided as an input parameter.

    Examples
    --------
    >>> import numpy as np
    >>> from scikits import datasmooth as ds
    >>> rng = np.random.default_rng(0)
    >>> x = np.linspace(0, 2*np.pi, 100)
    >>> y = np.sin(x) + 0.1*rng.standard_normal(x.size)
    >>> yh, lmbd = ds.smooth_data(x, y, d=4, stdev=0.1)
    >>> dydx = ds.smooth_data(x, y, d=2, lmbd=lmbd, derivative=1)
    """
    if xhat is not None and midpointrule:
        warnings.warn("midpointrule is not used when xhat is provided "
                      "(since x, y may be scattered)", UserWarning,
                      stacklevel=2)
        midpointrule = False
    derivative = _as_order(derivative, "derivative")
    return_lambda = lmbd is None
    problem = _RegularizationProblem(x, y, xhat, _as_order(d) + derivative,
                                     weights, relative, midpointrule)
    if lmbd is None:
        if stdev is None:
            lmbd = _minimize_log10(problem.gcv, lmbd_guess)
        else:
            lmbd = _minimize_log10(
                lambda lm: problem.stdev_mismatch(lm, stdev, relative),
                lmbd_guess)
            achieved = stdev + np.sqrt(problem.stdev_mismatch(lmbd, stdev,
                                                              relative))
            if abs(achieved - stdev) > 0.01 * stdev:
                warnings.warn(f"could not match stdev={stdev:.3g}; the closest "
                              f"is about {achieved:.3g}", RuntimeWarning,
                              stacklevel=2)
    elif lmbd < 0:
        raise ValueError("lmbd must be non-negative")
    y_smooth = problem.solve(lmbd)
    if derivative:
        y_smooth = calc_derivative(problem.xhat, y_smooth, derivative)
    if return_lambda:
        return y_smooth, lmbd
    return y_smooth


def smooth_data_constr(x, y, d, lmbd, inequality=None, equality=None,
                       xhat=None, weights=None, relative=False,
                       midpointrule=False):
    """Smooth `y` vs. `x` by Tikhonov regularization subject to constraints.

    Linear constraints on the smooth solution are enforced by solving a
    quadratic program with ``cvxopt`` (an optional dependency). Determination
    of the optimal regularization parameter is not implemented, so `d` and
    `lmbd` are required.

    Parameters
    ----------
    x, y, d, lmbd, xhat, weights, relative, midpointrule
        As for :func:`smooth_data`.
    inequality : tuple of array_like (Ain, bin), optional
        Inequality constraints, i.e. ``Ain @ yhat <= bin``.
    equality : tuple of array_like (Aeq, beq), optional
        Equality constraints, i.e. ``Aeq @ yhat == beq``.

    Returns
    -------
    yhat : ndarray
        The smooth y-values.
    """
    if cvxopt is None:
        raise ImportError("smooth_data_constr requires the optional 'cvxopt' "
                          "package (pip install cvxopt)")
    if xhat is not None and midpointrule:
        warnings.warn("midpointrule is not used when xhat is provided "
                      "(since x, y may be scattered)", UserWarning,
                      stacklevel=2)
        midpointrule = False
    if lmbd < 0:
        raise ValueError("lmbd must be non-negative")
    problem = _RegularizationProblem(x, y, xhat, d, weights, relative,
                                     midpointrule)
    A = problem.MtWM + lmbd * problem.DtUD

    def _mat(a, ncols=None):
        a = np.asarray(a, dtype=float)
        a = a.reshape(-1, 1) if ncols is None else np.atleast_2d(a)
        return cvxopt.matrix(np.ascontiguousarray(a))

    G = h = Aeq = beq = None
    if inequality is not None:
        G, h = _mat(inequality[0], problem.Nhat), _mat(inequality[1])
    if equality is not None:
        Aeq, beq = _mat(equality[0], problem.Nhat), _mat(equality[1])

    sol = _cvxsolvers.qp(_mat(A, problem.Nhat), _mat(-problem.MtWy), G, h,
                         Aeq, beq, options={"show_progress": False})
    if sol["status"] != "optimal":
        warnings.warn("the constrained solution did not fully converge "
                      f"(status: {sol['status']})", RuntimeWarning,
                      stacklevel=2)
    return np.asarray(sol["x"]).ravel()
