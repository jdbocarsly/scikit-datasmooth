# datasmooth

Smoothing and numerical differentiation of noisy 1D data by Tikhonov
regularization, with automatic selection of the regularization parameter
by generalized cross-validation (GCV) or by matching a known noise level.

The method is described in J. J. Stickel, *Comput. Chem. Eng.* **34**, 467
(2010), [doi:10.1016/j.compchemeng.2009.10.007](https://doi.org/10.1016/j.compchemeng.2009.10.007).

The smooth curve `yhat` (defined at points `xhat`) minimizes

    sum_i w_i (y_i - yhat(x_i))^2  +  lambda/delta * sum_j (D_d yhat)_j^2

where `D_d` is the order-`d` finite-difference derivative operator on the
(possibly non-uniform) grid `xhat` and `delta` scales `lambda` so that it is
roughly independent of the number of points and the x-range.

## Installation

This updated version is not on PyPI (`pip install scikit.datasmooth` gives
the old 0.7.1, which does not run on current NumPy). Install it from the
`upgrades` branch of this fork on GitHub:

```bash
pip install "git+https://github.com/jdbocarsly/scikit-datasmooth.git@upgrades"

# with the optional cvxopt dependency, for smooth_data_constr
pip install "scikit.datasmooth[constrained] @ git+https://github.com/jdbocarsly/scikit-datasmooth.git@upgrades"
```

On Apple Silicon Macs, cvxopt 1.3.3 has no prebuilt wheel and fails to
build from source. Add `--only-binary cvxopt` to the second command so that
pip uses cvxopt 1.3.2, which has wheels for Python up to 3.12. On Python
3.13+, install cvxopt from conda-forge instead. The `[constrained]` extra is
only needed for `smooth_data_constr`.

With uv, use `uv pip install` with the same arguments, or
`uv add "git+https://github.com/jdbocarsly/scikit-datasmooth.git" --branch upgrades`
in a uv project. To pin an exact version for reproducibility, replace
`@upgrades` with a commit hash.

For development, clone the repository and install it in editable mode:

```bash
git clone -b upgrades https://github.com/jdbocarsly/scikit-datasmooth.git
cd scikit-datasmooth
pip install -e ".[test]"        # + pytest, mpmath; add ,constrained for cvxopt
```

Requires Python ≥ 3.9, NumPy ≥ 1.24 (including 2.x) and SciPy ≥ 1.10.

## Usage

```python
import numpy as np
from scikits import datasmooth as ds

rng = np.random.default_rng(0)
x = np.linspace(0, 2 * np.pi, 200)
y = np.sin(x) + 0.05 * rng.standard_normal(x.size)

# lambda chosen by generalized cross-validation
yhat, lmbd = ds.smooth_data(x, y, d=2)

# lambda chosen so that std(y - yhat) matches a known noise level
yhat, lmbd = ds.smooth_data(x, y, d=4, stdev=0.05)

# fixed lambda: only the smoothed values are returned
yhat = ds.smooth_data(x, y, d=2, lmbd=1e-3)

# derivatives: the penalty is placed on derivative d + k, so the returned
# k-th derivative has smoothness d. Output has len(x) - k points.
dydx, lmbd = ds.smooth_data(x, y, d=2, derivative=1)
x_dydx = ds.derivative_points(x, 1)

# scattered / unordered data, smoothed onto a chosen grid
xs = rng.uniform(0, 2 * np.pi, 80)
ys = np.sin(xs) + 0.05 * rng.standard_normal(xs.size)
xhat = np.linspace(0, 2 * np.pi, 150)
yhat, lmbd = ds.smooth_data(xs, ys, d=3, xhat=xhat)
```

Other options of `smooth_data`: `weights` (per-point weights; zero ignores a
point), `relative=True` (relative residuals, e.g. for data spanning orders of
magnitude), `midpointrule=True` (trapezoid-like integration weights for
non-uniform `x`), and `lmbd_guess` (centre of the lambda search range).

`smooth_data_constr(x, y, d, lmbd, inequality=(A, b), equality=(Aeq, beq))`
enforces linear constraints on `yhat` (e.g. monotonicity via
`derivative_matrix`) with a quadratic program; it needs `cvxopt`, and
lambda must be given.

See `examples/` for complete scripts with plots.

### Choosing lambda

The search evaluates the criterion at `lmbd_guess * 10**[-8, -7, ..., 8]`
(17 points) and refines the best one with a bounded Brent search, about 23
evaluations in total. Because lambda is scaled, its optimum does not depend
on the units of x or y and only weakly on N. In tests covering d = 1–4,
N = 30–1000, noise 0.5–30 % and signals with 0.25–20 periods, the optimum
was between about 1e-7 and 1e4, or in the flat lambda → ∞ limit (where the
fit becomes the least-squares polynomial of degree d-1). A `RuntimeWarning`
is raised if the optimum is at the low edge of the range, or at the high edge
while the criterion is still decreasing, and also if `stdev` cannot be
matched. The settings are in `ds.lambda_search`.

GCV needs no knowledge of the noise, but its minimum can be shallow and it
sometimes undersmooths. If you know the noise level, `stdev=` is usually more
robust. For derivatives it can help to check results over a range of lambda.

### Limitations

Matrices are dense, so memory is O(N²) and each lambda evaluation is O(N³).
A GCV search takes about 0.05 s for N=200, 3 s for N=1000 and 20 s for
N=2000 on a laptop.

## Testing

```bash
pip install -e ".[test]"
pytest
```

`tests/test_regression.py` checks results against the 0.7.2 code, a minimal
port of 0.7.1 to current NumPy. Its reference values are in
`tests/reference_v072.npz`, regenerated by `tests/generate_reference.py`
from git history.

## Credits

- Jonathan J. Stickel wrote the initial code to implement smoothing by
  regularization.
- Tony S. Yu rewrote the code using object classes.

## References

1. J. J. Stickel, *Comput. Chem. Eng.* **34**, 467 (2010)
2. P. H. C. Eilers, *Anal. Chem.* **75**, 3631 (2003)
3. *AIChE J.* **52**, 325 (2006)

License: BSD 3-clause (see `LICENSE.txt`).
