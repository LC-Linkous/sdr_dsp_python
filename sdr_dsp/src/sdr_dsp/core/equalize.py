"""Adaptive equalizers: undo a channel's intersymbol interference.

Multipath, a filter with ripple, or a transmitter's own response smear
each symbol into its neighbours (ISI). An equalizer is an adaptive FIR
on the symbol stream that learns the inverse.

* ``lms_equalize``: trained on known symbols (a preamble), then follows
  its own decisions. Normalized LMS, so the step size does not depend on
  the signal level.
* ``cma_equalize``: blind, needs no preamble. Drives every output toward a
  constant modulus, which is right for PSK (and good enough to open the
  eye of QAM). It cannot see phase: follow it with carrier_recovery.

Both take symbol-spaced input (one sample per symbol: after matched
filtering and symbol_sync). The QAM-16 demod's docstring explains why this
matters: over the air it is not usable without one.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ._validate import numeric, positive, positive_int

_CONST = {
    "bpsk": np.array([-1, 1], dtype=np.complex128),
    "qpsk": np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2),
    "8psk": np.exp(1j * np.pi / 4 * np.arange(8)),
    "16qam": (np.array([i + 1j * q for i in (-3, -1, 1, 3) for q in (-3, -1, 1, 3)])
              / np.sqrt(10)),
}


def _constellation(c: Any) -> np.ndarray:
    if isinstance(c, str):
        if c not in _CONST:
            raise ValueError(f"constellation must be one of {sorted(_CONST)} "
                             f"or an array, got {c!r}")
        return _CONST[c]
    pts = np.asarray(c, dtype=np.complex128).ravel()
    if pts.size < 2:
        raise ValueError("constellation needs at least 2 points")
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


class EqualizerResult(NamedTuple):
    """output: equalized symbols (complex64), one per input symbol, aligned
    with the input (the centre tap is the reference). taps: the final
    weights. error: |error| per symbol (float64): it falls as the equalizer
    converges; its tail is the residual (noise + unremoved ISI)."""

    output: np.ndarray
    taps: np.ndarray
    error: np.ndarray


def _regressor(x: np.ndarray, num_taps: int) -> tuple[np.ndarray, int]:
    d = num_taps // 2
    return np.r_[np.zeros(d, x.dtype), x, np.zeros(num_taps - 1 - d, x.dtype)], d


def lms_equalize(
    symbols: Any,
    training: Any | None = None,
    num_taps: int = 11,
    mu: float = 0.05,
    constellation: Any = "qpsk",
) -> EqualizerResult:
    """Normalized-LMS decision-feedback-free linear equalizer. OUR code.

    training: known transmitted symbols for the START of the stream (in the
        constellation's unit-power scale). The equalizer adapts toward them,
        then toward its own nearest-point decisions. Without training it is
        decision-directed from the first symbol, which works only when the
        eye is already open.
    num_taps: odd is natural (the centre tap is the reference); span at
        least the channel's delay spread in symbols, with room to spare.
    mu:       normalized step, 0 < mu < 2; 0.01-0.1 trades tracking speed
        for residual noise.
    constellation: "bpsk", "qpsk", "8psk", "16qam" (Gray conventions as in
        the demods), or an array of points.
    The input is scaled to unit rms first; the output is in the
    constellation's unit-power scale, ready for the demod (qam16_demod with
    normalize=True rescales by rms anyway).
    """
    x = numeric(symbols).astype(np.complex128)
    num_taps = positive_int("num_taps", num_taps)
    mu = positive("mu", mu)
    if mu >= 2:
        raise ValueError(f"mu must be < 2 for normalized LMS to converge, got {mu}")
    pts = _constellation(constellation)
    train = (np.zeros(0, np.complex128) if training is None
             else numeric(training).astype(np.complex128).ravel())
    n = len(x)
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2))) if n else 1.0
    x = x / (rms if rms > 0 else 1.0)
    xp, d = _regressor(x, num_taps)
    w = np.zeros(num_taps, np.complex128)
    w[d] = 1.0
    out = np.empty(n, np.complex128)
    err = np.empty(n, np.float64)
    for i in range(n):
        u = xp[i: i + num_taps][::-1]
        y = np.dot(w, u)
        ref = train[i] if i < len(train) else pts[np.argmin(np.abs(pts - y))]
        e = ref - y
        w += mu * e * np.conj(u) / (1e-9 + np.real(np.vdot(u, u)))
        out[i] = y
        err[i] = abs(e)
    return EqualizerResult(out.astype(np.complex64), w, err)


def cma_equalize(
    symbols: Any,
    num_taps: int = 11,
    mu: float = 1e-3,
    modulus: float | None = None,
) -> EqualizerResult:
    """Constant-modulus (Godard p=2) blind equalizer. OUR code.

    Adapts so that |output|^2 approaches ``modulus`` (default 1, right for
    any PSK; for 16-QAM use E|s|^4 / E|s|^2 = 1.32 in unit-power scale).
    Phase-blind: the output can be rotated by any constant, so follow with
    carrier_recovery (or resolve against a known preamble). The input is
    scaled to unit rms first. mu around 1e-3..1e-2; too large diverges.
    """
    x = numeric(symbols).astype(np.complex128)
    num_taps = positive_int("num_taps", num_taps)
    mu = positive("mu", mu)
    r2 = 1.0 if modulus is None else positive("modulus", modulus)
    n = len(x)
    rms = float(np.sqrt(np.mean(np.abs(x) ** 2))) if n else 1.0
    x = x / (rms if rms > 0 else 1.0)
    xp, d = _regressor(x, num_taps)
    w = np.zeros(num_taps, np.complex128)
    w[d] = 1.0
    out = np.empty(n, np.complex128)
    err = np.empty(n, np.float64)
    for i in range(n):
        u = xp[i: i + num_taps][::-1]
        y = np.dot(w, u)
        e = y * (r2 - abs(y) ** 2)
        w += mu * e * np.conj(u)
        out[i] = y
        err[i] = abs(r2 - abs(y) ** 2)
    return EqualizerResult(out.astype(np.complex64), w, err)
