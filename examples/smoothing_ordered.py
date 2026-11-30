#!/usr/bin/env python
"""
Smoothing by regularization of ordered data using midpoint-rule
integration and matching standard deviation
"""
import matplotlib.pyplot as plt
import numpy as np

from scikits import datasmooth as ds

rng = np.random.default_rng()

# create simulated data
npts = 100
xmin = 0
xspan = 2 * np.pi
x = np.linspace(xmin, xmin + xspan, npts)
# give variability to x if desired
x = x + xspan / npts * (rng.random(npts) - 0.5)

yt = np.sin(x)
stdev = 1e-1 * np.max(yt)
y = yt + stdev * rng.standard_normal(npts)

# perform the smoothing
d = 4
yh, lmbd = ds.smooth_data(x, y, d, stdev=stdev, midpointrule=True)

print("scaled regularization parameter =", lmbd)
print("standard deviation =", np.std(y - yh, ddof=1))

plt.plot(x, y, "o", mfc="none", label="data")
plt.plot(x, yh, "-b", label="smoothed")
plt.plot(x, yt, "-r", label="true")
plt.legend(loc="best")
plt.show()
