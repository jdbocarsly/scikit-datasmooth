"""Behavioural tests for scikits.datasmooth."""
import numpy as np
import pytest

from scikits import datasmooth as ds
from scikits.datasmooth import regularsmooth as rs

from reference_cases import ordered, scattered


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


diff_points = ds.derivative_points


def gcv(x, y, lmbd, d=2, xhat=None):
    return rs._RegularizationProblem(x, y, xhat, d).gcv(lmbd)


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
    assert ds.derivative_matrix(list(x), 2).shape == (5, 7)  # accepts lists


def test_derivative_points_uniform_grid():
    x = np.arange(6.0)
    np.testing.assert_allclose(ds.derivative_points(x, 1), x[:-1] + 0.5)
    np.testing.assert_allclose(ds.derivative_points(x, 2), x[1:-1])
    np.testing.assert_allclose(ds.derivative_points(x, 0), x)


@pytest.mark.parametrize("d", [-1, 1.5, 10])
def test_derivative_matrix_rejects_bad_order(d):
    with pytest.raises((ValueError, TypeError)):
        ds.derivative_matrix(np.arange(10.0), d)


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


def test_gcv_trace_matches_explicit_hat_matrix():
    x, y = scattered(n=30)
    xhat = np.linspace(x.min(), x.max(), 45)
    p = rs._RegularizationProblem(x, y, xhat, d=3,
                                  weights=np.linspace(0.5, 1.5, 30))
    lmbd = 1e-2
    A = p.M.T @ np.diag(p.w) @ p.M + lmbd * p.DtUD
    np.testing.assert_allclose(p.MtWM + lmbd * p.DtUD, A)
    H = p.M @ np.linalg.solve(A, p.M.T @ np.diag(p.w))
    r = H @ y - y
    expected = (r @ r) / p.N / (1 - np.trace(H) / p.N) ** 2
    assert p.gcv(lmbd) == pytest.approx(expected, rel=1e-10)


def test_gcv_lambda_is_local_minimum_of_gcv_curve():
    x, y = ordered(seed=12)
    _, lmbd = ds.smooth_data(x, y, d=2)
    g = gcv(x, y, lmbd)
    assert g <= gcv(x, y, lmbd * 3) and g <= gcv(x, y, lmbd / 3)


@pytest.mark.parametrize("seed", [6, 7])
def test_default_guess_is_not_returned_unchanged(seed):
    x, y = ordered(jitter=True, seed=seed)
    _, lmbd = ds.smooth_data(x, y, d=4)
    assert lmbd != 1.0
    assert gcv(x, y, lmbd, d=4) < gcv(x, y, 1.0, d=4)


def test_edge_of_search_range_warns():
    x, y = ordered(n=200, seed=13, noise=0.1)
    # unreachable target: even the interpolant has std > 0
    with pytest.warns(RuntimeWarning) as record:
        ds.smooth_data(x, y, d=2, stdev=1e-9)
    messages = " ".join(str(w.message) for w in record)
    assert "edge of the search range" in messages
    assert "could not match stdev" in messages


def test_unreachable_large_stdev_warns():
    x, y = ordered(n=100, seed=13, noise=0.1)
    with pytest.warns(RuntimeWarning, match="could not match stdev"):
        ds.smooth_data(x, y, d=2, stdev=10.0)


def test_no_warning_when_gcv_is_flat_at_large_lambda():
    """A quarter sine with d=3 and heavy noise: GCV is minimized in the flat
    large-lambda limit (the least-squares quadratic). That is a legitimate
    answer, so no edge-of-range warning (which would raise under -W error)."""
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 1, 100))
    y = np.sin(0.5 * np.pi * x) + 0.3 * rng.standard_normal(x.size)
    yh, lmbd = ds.smooth_data(x, y, d=3)
    assert lmbd >= 1e7
    np.testing.assert_allclose(yh, np.polyval(np.polyfit(x, y, 2), x),
                               atol=1e-3)


def test_number_of_criterion_evaluations(monkeypatch):
    calls = []
    orig = rs._RegularizationProblem.gcv
    monkeypatch.setattr(rs._RegularizationProblem, "gcv",
                        lambda self, lm: calls.append(lm) or orig(self, lm))
    ds.smooth_data(*ordered(seed=28), d=2)
    assert len(calls) <= 35  # 17-point grid + Brent refinement


def test_lambda_search_settings(monkeypatch):
    x, y = ordered(seed=26)
    monkeypatch.setitem(ds.lambda_search, "span", 1.0)
    # grid is [1, 10, 100]; the optimum (~1e-3) lies well below it
    with pytest.warns(RuntimeWarning, match="edge"):
        _, lmbd = ds.smooth_data(x, y, d=2, lmbd_guess=10.0)
    assert lmbd == pytest.approx(1.0)


def test_lmbd_guess_does_not_change_answer_much():
    x, y = ordered(seed=15)
    _, l1 = ds.smooth_data(x, y, lmbd_guess=1e-3)
    _, l2 = ds.smooth_data(x, y, lmbd_guess=1e1)
    assert abs(np.log10(l1) - np.log10(l2)) < 0.1


def test_stdev_matching_from_good_guess():
    x, y = ordered(n=200, seed=13, noise=0.1)
    yh, _ = ds.smooth_data(x, y, d=4, stdev=0.1, lmbd_guess=1e-3)
    assert np.std(y - yh, ddof=1) == pytest.approx(0.1, rel=0.02)


@pytest.mark.parametrize("stdev", [0.05, 0.1, 0.2])
def test_stdev_matching(stdev):
    x, y = ordered(n=200, seed=13, noise=stdev)
    yh, _ = ds.smooth_data(x, y, d=4, stdev=stdev)
    assert np.std(y - yh, ddof=1) == pytest.approx(stdev, rel=0.02)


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
    M = rs._RegularizationProblem(x, np.ones_like(x), xhat, d=1).M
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


@pytest.mark.parametrize("d", [0, 1, 2, 3, 4])
def test_midpointrule_all_orders(d):
    x, y = ordered(jitter=True, seed=23)
    yh = ds.smooth_data(x, y, d=d, lmbd=1e-3, midpointrule=True)
    assert yh.shape == y.shape and np.all(np.isfinite(yh))


def test_midpointrule_ignored_with_xhat():
    x, y = ordered()
    with pytest.warns(UserWarning, match="midpointrule"):
        a = ds.smooth_data(x, y, lmbd=1e-2, xhat=x, midpointrule=True)
    np.testing.assert_allclose(a, ds.smooth_data(x, y, lmbd=1e-2), atol=1e-10)


def test_return_types():
    x, y = ordered()
    out = ds.smooth_data(x, y, lmbd=1.0)
    assert isinstance(out, np.ndarray) and out.ndim == 1
    yh, lmbd = ds.smooth_data(list(x), list(y))  # lists are accepted
    assert isinstance(lmbd, float) and yh.ndim == 1


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    (dict(y=np.ones(5)), "equal length"),
    (dict(x=np.r_[0.0, 2.0, 1.0, 3.0, 4.0, 5.0]), "x must be monotonically"),
    (dict(xhat=np.r_[0.0, 2.0, 1.0]), "xhat must be monotonically"),
    (dict(d=6), "smoothing points"),
    (dict(weights=np.ones(3)), "same length"),
    (dict(weights=-np.ones(6)), "non-negative"),
    (dict(y=np.r_[0.0, 1, 2, 3, 4, 5], relative=True), "non-zero"),
    (dict(y=np.r_[np.nan, 1, 2, 3, 4, 5]), "finite"),
    (dict(lmbd=-1.0), "non-negative"),
    (dict(lmbd=None, lmbd_guess=0.0), "positive"),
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


def test_constrained_missing_cvxopt(monkeypatch):
    monkeypatch.setattr(rs, "cvxopt", None)
    with pytest.raises(ImportError, match="cvxopt"):
        ds.smooth_data_constr(np.arange(5.0), np.arange(5.0), 2, 1.0)
