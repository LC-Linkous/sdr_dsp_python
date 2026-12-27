"""Automatic decision levels for the slicing demods (OOK, N-ASK, N-FSK).

A slicer that places its levels from the extremes of the data (min..max)
is wrong as soon as there is noise: the max is a noise peak, it grows with
the noise and with the record length, and the threshold rises with it.
Measured on OOK at one sample per symbol, the min/max midpoint cost 4-6 dB
against noncoherent theory (BER 1.4e-2 at 12 dB Eb/N0 where theory gives
1.8e-4). Placing the levels at the cluster means instead (1-D k-means,
Lloyd's algorithm) puts the 2-level threshold where the two clusters meet,
and OOK then lands on theory (tests/test_ber_theory.py).
"""

from __future__ import annotations

import numpy as np


def cluster_levels(x: np.ndarray, n_levels: int, iters: int = 30) -> np.ndarray:
    """Centers of ``n_levels`` clusters of the 1-D data ``x``, ascending.

    Starts from centers spread evenly between the 1st and 99th percentiles
    (robust to outliers), then runs Lloyd's iterations: assign each sample
    to its nearest center, move each center to the mean of its samples. A
    center that loses all its samples stays where it was.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(n_levels)
    if x.size > 200_000:                    # the means converge long before
        x = x[:: x.size // 200_000 + 1]
    lo, hi = np.percentile(x, [1.0, 99.0])
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    c = np.linspace(lo, hi, n_levels)
    for _ in range(iters):
        edges = 0.5 * (c[1:] + c[:-1])
        idx = np.searchsorted(edges, x)
        sums = np.bincount(idx, weights=x, minlength=n_levels)
        cnt = np.bincount(idx, minlength=n_levels)
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1), c)
        new.sort()
        if np.allclose(new, c, rtol=0, atol=1e-12 * (abs(hi) + abs(lo) + 1e-30)):
            c = new
            break
        c = new
    return c
