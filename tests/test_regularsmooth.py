"""Behavioural tests for scikits.datasmooth.

Tests marked ``xfail(strict=True)`` document known bugs in the current
implementation; they must start passing (and lose the marker) when fixed.
"""
import numpy as np
import pytest

from scikits import datasmooth as ds
from scikits.datasmooth import regularsmooth as rs

from reference_cases import ordered, scattered


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def diff_points(x, d):
    """x-locations of an order-d finite difference: mean of x[i..i+d]."""
    return np.convolve(x, np.full(d + 1, 1.0 / (d + 1)), mode="valid")


def gcv(x, y, lmbd, d=2, xhat=None):
    data = rs.Data(np.asarray(x), np.asarray(y), xhat)
    matrices = rs.RegularizationMatrices(data, d, None, False, False)
    return np.asarray(rs.variance_gcv(np.log10([lmbd]), data, matrices)).item()


# ---------------------------------------------------------------------------
# derivative_matrix / calc_derivative
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [0, 1, 2, 3, 4])
def test_derivative_matrix_exact_for_polynomials(d):
    """d! times the d-th divided difference is exact for degree-d polys."""
    rng = np.random.default_rng(d)
    x = np.sort(rng.uniform(-2, 3, 25))
    coeffs = rng.standard_normal(d + 1)
    y = np.polyval(coeffs, x)
    expected = np.polyval(np.polyder(coeffs, d), diff_points(x, d))
    np.testing.assert_allclose(ds.calc_derivative(x, y, d), expected,
                               rtol=1e-6, atol=1e-8)


def test_derivative_matrix_shape_and_identity():
    x = np.linspace(0, 1, 7)
    np.testing.assert_array_equal(ds.derivative_matrix(x, 0), np.eye(7))
    assert ds.derivative_matrix(x, 1).shape == (6, 7)
    assert ds.derivative_matrix(x, 3).shape == (4, 7)


# ---------------------------------------------------------------------------
# smooth_data: limits of lambda
# ---------------------------------------------------------------------------

def test_small_lambda_reproduces_data():
    x, y = ordered()
    np.testing.assert_allclose(ds.smooth_data(x, y, d=2, lmbd=1e-14), y,
                               atol=1e-6)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_moderately_large_lambda_gives_least_squares_polynomial(d):
    """As lambda -> inf only the null space of D (degree d-1 polys) remains."""
    x, y = ordered(jitter=True)
    expected = np.polyval(np.polyfit(x, y, d - 1), x)
    np.testing.assert_allclose(ds.smooth_data(x, y, d=d, lmbd=1e4), expected,
                               atol=0.02)


@pytest.mark.xfail(strict=True, reason="normal equations are ill-conditioned "
                   "(cond ~ lmbd * N**(d+1)); solution is wrong at large lmbd")
@pytest.mark.parametrize("d", [2, 3, 4])
def test_large_lambda_is_numerically_stable(d):
    x, y = ordered(jitter=True)
    expected = np.polyval(np.polyfit(x, y, d - 1), x)
    for lmbd in (1e6, 1e10):
        np.testing.assert_allclose(ds.smooth_data(x, y, d=d, lmbd=lmbd),
                                   expected, atol=1e-3)


def test_polynomial_data_is_unchanged():
    """A degree d-1 polynomial has zero roughness, so is never altered."""
    x = np.linspace(-1, 2, 40)
    y = 1 - 2 * x + 0.5 * x ** 2
    np.testing.assert_allclose(ds.smooth_data(x, y, d=3, lmbd=1e-1), y,
                               atol=1e-8)


def test_larger_lambda_is_smoother():
    x, y = ordered()
    rough = [np.sum(ds.calc_derivative(x, ds.smooth_data(x, y, lmbd=lm), 2) ** 2)
             for lm in (1e-6, 1e-3, 1e0)]
    assert rough[0] > rough[1] > rough[2]


# ---------------------------------------------------------------------------
# smooth_data: automatic lambda
# ---------------------------------------------------------------------------

def test_gcv_improves_on_raw_data():
    x, y = ordered(n=200, seed=2)
    yh, lmbd = ds.smooth_data(x, y, d=2)
    assert lmbd > 0
    assert rms(yh - np.sin(x)) < 0.5 * rms(y - np.sin(x))


def test_gcv_lambda_is_local_minimum_of_gcv_curve():
    x, y = ordered(seed=12)
    _, lmbd = ds.smooth_data(x, y, d=2)
    g = gcv(x, y, lmbd)
    assert g <= gcv(x, y, lmbd * 3) and g <= gcv(x, y, lmbd / 3)


@pytest.mark.xfail(strict=True, reason="Nelder-Mead starts at log10(1)=0 with "
                   "a 0.00025-wide simplex, inside its own xtol, so it often "
                   "stops immediately and returns lmbd_guess")
@pytest.mark.parametrize("seed", [6, 7])
def test_default_guess_is_not_returned_unchanged(seed):
    x, y = ordered(jitter=True, seed=seed)
    _, lmbd = ds.smooth_data(x, y, d=4)
    assert lmbd != 1.0
    assert gcv(x, y, lmbd, d=4) < gcv(x, y, 1.0, d=4)


def test_stdev_matching_from_good_guess():
    x, y = ordered(n=200, seed=13, noise=0.1)
    yh, _ = ds.smooth_data(x, y, d=4, stdev=0.1, lmbd_guess=1e-3)
    assert np.std(y - yh, ddof=1) == pytest.approx(0.1, rel=0.02)


@pytest.mark.xfail(strict=True, reason="lambda search stalls at lmbd_guess=1")
@pytest.mark.parametrize("stdev", [0.05, 0.1, 0.2])
def test_stdev_matching(stdev):
    x, y = ordered(n=200, seed=13, noise=stdev)
    yh, _ = ds.smooth_data(x, y, d=4, stdev=stdev)
    assert np.std(y - yh, ddof=1) == pytest.approx(stdev, rel=0.02)


@pytest.mark.xfail(strict=True, reason="lambda search stalls at lmbd_guess=1")
def test_relative_stdev_matching():
    rng = np.random.default_rng(14)
    x = np.linspace(0, 3, 150)
    yt = np.exp(x)  # spans > an order of magnitude
    y = yt * (1 + 0.02 * rng.standard_normal(x.size))
    yh, _ = ds.smooth_data(x, y, d=3, stdev=0.02, relative=True)
    assert np.std((y - yh) / y, ddof=1) == pytest.approx(0.02, rel=0.02)


# ---------------------------------------------------------------------------
# smooth_data: derivatives
# ---------------------------------------------------------------------------

def test_first_derivative_of_noisy_sine():
    x, y = ordered(n=200, seed=16, noise=0.05)
    dy, _ = ds.smooth_data(x, y, d=2, derivative=1)
    xd = diff_points(x, 1)
    assert dy.shape == xd.shape
    naive = ds.calc_derivative(x, y, 1)
    assert rms(dy - np.cos(xd)) < 0.15
    assert rms(dy - np.cos(xd)) < 0.1 * rms(naive - np.cos(xd))


def test_second_derivative_of_noisy_sine():
    x, y = ordered(n=200, seed=17, noise=0.02)
    d2y, _ = ds.smooth_data(x, y, d=2, derivative=2, lmbd_guess=1e-3)
    xd = diff_points(x, 2)
    interior = slice(10, -10)  # boundaries are less accurate
    assert rms((d2y + np.sin(xd))[interior]) < 0.15


def test_derivative_equals_derivative_of_smooth_curve():
    """derivative=k is the k-th difference of a smooth with order d+k."""
    x, y = ordered(seed=18)
    dy = ds.smooth_data(x, y, d=2, derivative=1, lmbd=1e-3)
    yh = ds.smooth_data(x, y, d=3, lmbd=1e-3)
    np.testing.assert_allclose(dy, ds.calc_derivative(x, yh, 1), atol=1e-10)


# ---------------------------------------------------------------------------
# smooth_data: scattered data / xhat
# ---------------------------------------------------------------------------

def test_scattered_data_with_xhat():
    x, y = scattered(n=120)
    xhat = np.linspace(0, 2 * np.pi, 150)
    yh = ds.smooth_data(x, y, d=4, xhat=xhat, lmbd=1e-2)
    assert yh.shape == xhat.shape
    assert rms(yh - np.sin(xhat)) < 0.05


def test_scattered_with_duplicates_and_extrapolation():
    rng = np.random.default_rng(19)
    x = np.repeat(np.linspace(0.5, 5.5, 30), 3)  # repeated x values
    y = np.sin(x) + 0.05 * rng.standard_normal(x.size)
    xhat = np.linspace(1, 5, 50)  # data extends beyond xhat on both sides
    yh = ds.smooth_data(x, y, d=3, xhat=xhat, lmbd=1e-2)
    assert rms(yh - np.sin(xhat)) < 0.1


def test_mapping_matrix_interpolates_linearly():
    x = np.array([0.0, 0.25, 1.0, 1.5, 3.0, -0.5])
    xhat = np.array([0.0, 1.0, 2.0])
    data = rs.Data(x, np.ones_like(x), xhat)
    M = np.asarray(rs.RegularizationMatrices(data, 1, None, False, False).M)
    np.testing.assert_allclose(M @ (2 * xhat + 1), 2 * x + 1)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)


def test_xhat_equal_to_x_gives_same_result():
    x, y = ordered(jitter=True, seed=20)
    np.testing.assert_allclose(ds.smooth_data(x, y, lmbd=1e-2),
                               ds.smooth_data(x, y, lmbd=1e-2, xhat=x),
                               atol=1e-10)


# ---------------------------------------------------------------------------
# smooth_data: weights, midpoint rule
# ---------------------------------------------------------------------------

def test_zero_weight_ignores_outlier():
    x, y = ordered(seed=21)
    y_out = y.copy()
    y_out[40] += 50
    w = np.ones_like(y)
    w[40] = 0
    np.testing.assert_allclose(ds.smooth_data(x, y_out, lmbd=1e-2, weights=w),
                               ds.smooth_data(x, y, lmbd=1e-2, weights=w),
                               atol=1e-10)


def test_uniform_weights_scale_like_lambda():
    x, y = ordered(seed=22)
    np.testing.assert_allclose(
        ds.smooth_data(x, y, lmbd=1e-2, weights=np.full(x.size, 4.0)),
        ds.smooth_data(x, y, lmbd=0.25e-2), atol=1e-10)


@pytest.mark.parametrize("d", [
    pytest.param(0, marks=pytest.mark.xfail(
        strict=True, reason="integration submatrix slice is empty for d=0")),
    1, 2, 3, 4])
def test_midpointrule_all_orders(d):
    x, y = ordered(jitter=True, seed=23)
    yh = ds.smooth_data(x, y, d=d, lmbd=1e-3, midpointrule=True)
    assert yh.shape == y.shape and np.all(np.isfinite(yh))


def test_midpointrule_ignored_with_xhat():
    x, y = ordered()
    a = ds.smooth_data(x, y, lmbd=1e-2, xhat=x, midpointrule=True)
    np.testing.assert_allclose(a, ds.smooth_data(x, y, lmbd=1e-2), atol=1e-10)


def test_return_types():
    x, y = ordered()
    out = ds.smooth_data(x, y, lmbd=1.0)
    assert isinstance(out, np.ndarray) and out.ndim == 1
    yh, lmbd = ds.smooth_data(x, y)
    assert np.ndim(lmbd) == 0 and yh.ndim == 1


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    (dict(y=np.ones(5)), "equal length"),
    (dict(x=np.r_[0.0, 2.0, 1.0, 3.0, 4.0, 5.0]), "x must be monotonically"),
    (dict(xhat=np.r_[0.0, 2.0, 1.0]), "xhat must be monotonically"),
])
def test_validation(kwargs, match):
    args = dict(x=np.arange(6.0), y=np.arange(6.0) ** 2, d=2, lmbd=1.0)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        ds.smooth_data(**args)


# ---------------------------------------------------------------------------
# constrained smoothing
# ---------------------------------------------------------------------------

def test_constrained_without_constraints_matches_unconstrained():
    pytest.importorskip("cvxopt")
    x, y = ordered(seed=24)
    np.testing.assert_allclose(ds.smooth_data_constr(x, y, 2, 1e-2),
                               ds.smooth_data(x, y, d=2, lmbd=1e-2),
                               atol=1e-6)


def test_constrained_enforces_constraints():
    pytest.importorskip("cvxopt")
    rng = np.random.default_rng(25)
    x = np.linspace(0, 1, 60)
    y = 4 * x / (1 + 4 * x) + 0.05 * rng.standard_normal(x.size)
    D1 = ds.derivative_matrix(x, 1)
    Aeq = np.zeros((1, x.size))
    Aeq[0, 0] = 1
    yh = ds.smooth_data_constr(x, y, 4, 1e-3,
                               inequality=(-D1, np.zeros((59, 1))),
                               equality=(Aeq, np.array([0.0])))
    assert yh[0] == pytest.approx(0, abs=1e-7)
    assert np.all(D1 @ yh >= -1e-6)  # monotone increasing
    yu = ds.smooth_data(x, y, d=4, lmbd=1e-3)
    assert abs(yu[0]) > 1e-3 or np.any(D1 @ yu < 0)
