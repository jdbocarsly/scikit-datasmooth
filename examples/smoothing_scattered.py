#!/usr/bin/env python
"""
Smoothing by regularization of scattered data using
generalized-cross-validation
"""
import matplotlib.pyplot as plt
import numpy as np

from scikits import datasmooth as ds

rng = np.random.default_rng()

# create simulated data
npts = 50
xmin = 0
xspan = 2 * np.pi
x = xmin + xspan * rng.random(npts)

yt = np.sin(x)
stdev = 1e-1 * np.max(yt)
y = yt + stdev * rng.standard_normal(npts)

# perform the smoothing
d = 4
Nhat = 200
xh = np.linspace(np.min(x) - 0.1, np.max(x) + 0.1, Nhat)

yh, lmbd = ds.smooth_data(x, y, d, xhat=xh)

print("scaled regularization parameter =", lmbd)

plt.plot(x, y, "o", mfc="none", label="scattered")
plt.plot(xh, yh, "-b", label="smoothed")
plt.plot(xh, np.sin(xh), "-r", label="true")
plt.legend(loc="best")
plt.show()
