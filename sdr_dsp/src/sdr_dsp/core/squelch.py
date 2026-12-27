"""Squelch: pass the signal only while something is there.

A receiver tuned to an idle channel otherwise outputs full-volume noise
(the FM "hiss") between transmissions. A squelch watches the smoothed power
and gates the output: open above a threshold, closed below it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from scipy.signal import lfilter

from ._validate import numeric, positive


class SquelchResult(NamedTuple):
    """output: the input with closed stretches set to zero (same dtype policy
    as the input: complex64 for IQ, float64 for real). open: boolean mask,
    True where the squelch was open. power_dbfs: the smoothed power the
    decision was made on (float64, per sample)."""

    output: np.ndarray
    open: np.ndarray
    power_dbfs: np.ndarray


def squelch(
    iq: Any,
    threshold_dbfs: float,
    time_constant: int = 256,
    hysteresis_db: float = 3.0,
    hang: int = 0,
) -> SquelchResult:
    """Gate a signal on its smoothed power. OUR code.

    threshold_dbfs: open when the smoothed power rises above this (dBFS:
                    a full-scale complex sinusoid, |x| = 1, is 0 dBFS).
    time_constant:  samples of the one-pole power smoother. Longer = steadier
                    decision on noisy power, slower to open (a squelch on
                    FM audio usually wants ~10-50 ms).
    hysteresis_db:  close only when the power falls this far BELOW the
                    threshold, so a signal hovering at the threshold does
                    not chatter open and shut.
    hang:           samples to stay open after the power drops (bridges
                    gaps between syllables or packets).
    Whole-record and causal: the decision at sample n uses samples <= n.
    """
    x = numeric(iq)
    tc = positive("time_constant", time_constant)
    if hysteresis_db < 0 or hang < 0:
        raise ValueError("hysteresis_db and hang must be >= 0")
    n = len(x)
    complex_in = np.iscomplexobj(x)
    out_dtype = np.complex64 if complex_in else np.float64
    if n == 0:
        z = np.zeros(0)
        return SquelchResult(z.astype(out_dtype), z.astype(bool), z)
    a = 1.0 - np.exp(-1.0 / tc)
    p = lfilter([a], [1.0, -(1.0 - a)], np.abs(x).astype(np.float64) ** 2)
    pdb = 10 * np.log10(p + 1e-20)
    # hysteresis: +1 opens, -1 closes, 0 keeps the last state
    ev = np.where(pdb > threshold_dbfs, 1, np.where(pdb < threshold_dbfs - hysteresis_db, -1, 0))
    idx = np.where(ev != 0, np.arange(n), -1)
    last = np.maximum.accumulate(idx)
    state = np.where(last >= 0, ev[np.maximum(last, 0)] > 0, False)
    if hang:
        last_open = np.maximum.accumulate(np.where(state, np.arange(n), -1))
        state = (last_open >= 0) & (np.arange(n) - last_open <= int(hang))
    out = np.where(state, x, 0).astype(out_dtype)
    return SquelchResult(out, state, pdb)
