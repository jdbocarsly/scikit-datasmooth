#!/usr/bin/env python
"""
Numerical differentiation of noisy data by regularization.

With ``derivative=k`` the smoothing penalty is applied to derivative ``d+k``
so that the returned k-th derivative has the smoothness set by ``d``.
The result has ``len(x) - k`` points, located at ``derivative_points(x, k)``.
"""
import matplotlib.pyplot as plt
import numpy as np

from scikits import datasmooth as ds

rng = np.random.default_rng()

npts = 200
x = np.sort(rng.uniform(0, 2 * np.pi, npts))  # non-uniform spacing is fine
y = np.sin(x) + 0.05 * rng.standard_normal(npts)

dy, lmbd1 = ds.smooth_data(x, y, d=2, derivative=1)
d2y, lmbd2 = ds.smooth_data(x, y, d=2, derivative=2)
x1 = ds.derivative_points(x, 1)
x2 = ds.derivative_points(x, 2)

print("lambda (1st derivative) =", lmbd1)
print("lambda (2nd derivative) =", lmbd2)

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 8))
axes[0].plot(x, y, "o", mfc="none", ms=3, label="data")
axes[0].plot(x, np.sin(x), "-r", label="true")
axes[1].plot(x1, ds.calc_derivative(x, y, 1), ".", color="0.7",
             label="finite difference")
axes[1].plot(x1, dy, "-b", label="regularized")
axes[1].plot(x1, np.cos(x1), "-r", label="true")
axes[1].set_ylim(-2, 2)
axes[2].plot(x2, d2y, "-b", label="regularized")
axes[2].plot(x2, -np.sin(x2), "-r", label="true")
for ax, lab in zip(axes, ["y", "dy/dx", "d2y/dx2"]):
    ax.set_ylabel(lab)
    ax.legend(loc="best", fontsize="small")
axes[-1].set_xlabel("x")
plt.tight_layout()
plt.show()
