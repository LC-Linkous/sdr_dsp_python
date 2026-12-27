"""Resampling: sdr_dsp's own rational resampler + decimation/interpolation.

Changing sample rate is fundamental to SDR work -- decimate a wide capture down
to a channel's bandwidth, or upsample a baseband signal to an audio rate. The
*operation* here is the library's own; we use scipy only to DESIGN the
anti-alias filter taps (firwin), consistent with the implementation rule. The
own resampler is verified against ``scipy.signal.resample_poly`` in the tests
and benchmarked against it in an example.
"""

from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy import signal as _sig

from .filters import fir_apply
from ._validate import positive_int


def _antialias_taps(up: int, down: int, half_len: int = 10, window: str = "hamming") -> np.ndarray:
    """Design the anti-alias / interpolation FIR for a rational resample.

    The filter runs at the UP-sampled rate and must cut at the lower of the two
    Nyquists: 1 / max(up, down) of that rate. (scipy designs the taps.)
    """
    max_rate = max(up, down)
    f_c = 1.0 / max_rate                       # normalized to upsampled Nyquist
    n = 2 * half_len * max_rate + 1            # odd length, scaled to rate
    taps = _sig.firwin(n, f_c, window=window)
    return taps * up                           # compensate insert-zeros gain


def _resample_poly_direct(iq: Any, up: int, down: int, taps: np.ndarray) -> np.ndarray:
    """The textbook form: zero-stuff, lowpass at the high rate, decimate.

    Kept as the readable statement of what a rational resample IS, and as the
    oracle the polyphase form is tested against. Not called by the library:
    it filters ``up`` times more samples than it keeps, most of them zeros.
    """
    iq = np.asarray(iq)
    n = len(iq)
    cplx = np.iscomplexobj(iq)
    dtype = np.complex64 if cplx else np.float64
    ups = np.zeros(n * up, dtype=dtype)
    ups[::up] = iq
    delay = (len(taps) - 1) // 2
    ups = np.concatenate([ups, np.zeros(delay, dtype=dtype)])
    filt = fir_apply(ups, taps)[delay:]
    out = filt[::down][:int(np.ceil(n * up / down))]
    return out.astype(dtype)


def resample_poly(
    iq: Any,
    up: int,
    down: int,
    half_len: int = 10,
    window: str = "hamming",
    compensate_delay: bool = True,
) -> np.ndarray:
    """Rational resample by up/down. OUR implementation (polyphase).

    A rational resample is: insert (up-1) zeros between samples, lowpass at the
    upsampled rate, keep every down-th sample. Doing it literally filters
    ``up`` times more samples than it keeps and multiplies mostly by zeros
    (``_resample_poly_direct`` -- 300x slower than this at 24/125). The
    polyphase form computes only the outputs that survive: every output sample
    sits at one of ``up`` phases of the zero-stuffed grid, and at phase p only
    the taps h[p], h[p+up], h[p+2*up], ... ever meet a non-zero input, so each
    phase is an ordinary convolution of the INPUT with that short sub-filter,
    evaluated at a stride of ``down``. The result is the same filter and the
    same samples as the direct form (tested to 1e-12), at ``1/up`` of the work.

    The anti-alias filter is designed by scipy (firwin, our implementation
    rule); its group delay is compensated so output aligns with input, and the
    output length is ceil(n * up / down), both matching
    ``scipy.signal.resample_poly`` (verified in tests).

    up, down:  resampling ratio, as positive INTEGERS (reduced internally).
               A non-integer is an error, not rounded: resample_poly(x, 2.7, 1)
               once silently became a 2x resample. For an arbitrary ratio pick
               an integer pair (e.g. 27/10) or use decimate()/interpolate().
    half_len:  controls filter length / quality.
    compensate_delay: True (default) removes the anti-alias filter's group
               delay, so output sample m lines up with input time
               m * down / up. False gives the causal filter's output instead,
               as a real-time filter would produce it: the same samples, later
               by half_len * max(up, down) / up INPUT samples (for decimate by
               D that is half_len * D input samples, i.e. half_len output
               samples). The output length is the same either way, so with
               False the last part of the signal falls off the end.
    """
    for name, v in (("up", up), ("down", down)):
        if isinstance(v, bool) or v != int(v):
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    up = int(up)
    down = int(down)
    if up < 1 or down < 1:
        raise ValueError("up and down must be >= 1")
    g = gcd(up, down)
    up //= g
    down //= g
    if up == 1 and down == 1:
        return np.asarray(iq, dtype=np.complex64 if np.iscomplexobj(iq)
                          else np.float64)

    iq = np.asarray(iq)
    n = len(iq)
    cplx = np.iscomplexobj(iq)
    dtype = np.complex64 if cplx else np.float64
    out_len = int(np.ceil(n * up / down))
    taps = _antialias_taps(up, down, half_len=half_len, window=window)
    delay = (len(taps) - 1) // 2 if compensate_delay else 0

    # Output m is the zero-stuffed/filtered sample at high-rate index
    #     j = m*down + delay      (delay compensation folded in; 0 = causal)
    # and that sample is  sum_k taps[k] * ups[j - k], where ups[i] is non-zero
    # only when i % up == 0, with ups[i] = iq[i // up]. Writing j = q*up + p
    # (p = j % up is the output's PHASE), the surviving terms are k = p + i*up:
    #     out[m] = sum_i taps[p + i*up] * iq[q - i]        (0 <= q - i < n)
    # i.e. the full convolution of iq with sub-filter taps[p::up], read at
    # index q. Outputs sharing a phase are m = m0 + r*up (up and down are
    # coprime after reduction), with q advancing by `down` per step.
    x = iq.astype(np.complex64 if cplx else np.float64)
    out = np.empty(out_len, dtype=dtype)
    m = np.arange(out_len)
    j = m * down + delay
    phase = j % up
    q = j // up
    for p in range(up):
        sel = np.nonzero(phase == p)[0]
        if sel.size == 0:
            continue
        sub = taps[p::up]
        if cplx:
            conv = (np.convolve(x.real, sub, mode="full")
                    + 1j * np.convolve(x.imag, sub, mode="full"))
        else:
            conv = np.convolve(x, sub, mode="full")
        qi = q[sel]
        valid = qi < len(conv)          # past the end: the filter sees zeros
        vals = np.zeros(sel.size, dtype=dtype)
        vals[valid] = conv[qi[valid]]
        out[sel] = vals
    return out


def decimate(
    iq: Any, factor: int, half_len: int = 10, compensate_delay: bool = True
) -> np.ndarray:
    """Lowpass then keep every ``factor``-th sample. OUR code (via resample).

    Delay: compensated by default -- output sample m is input time
    m * factor. With compensate_delay=False the output is the causal
    filter's, later by half_len output samples (see resample_poly).
    """
    factor = positive_int("factor", factor)
    return resample_poly(iq, 1, factor, half_len=half_len,
                         compensate_delay=compensate_delay)


def interpolate(
    iq: Any, factor: int, half_len: int = 10, compensate_delay: bool = True
) -> np.ndarray:
    """Upsample by ``factor`` with interpolation filtering. OUR code.

    Delay: compensated by default -- output sample m * factor is input
    sample m. With compensate_delay=False the output is the causal filter's,
    later by half_len input samples (see resample_poly).
    """
    factor = positive_int("factor", factor)
    return resample_poly(iq, factor, 1, half_len=half_len,
                         compensate_delay=compensate_delay)


def resample_fractional(iq: Any, ratio: float, antialias: bool = True) -> np.ndarray:
    """Resample by any real ratio (out rate = ratio * in rate). OUR code.

    A cubic Lagrange (Farrow) interpolator evaluates the signal at
    t_k = k / ratio input samples, so the ratio need not be rational with
    small terms: 2.4 Msps -> 2.048 Msps is ratio 0.85333..., which
    resample_poly would only manage as 128/150 with a 6,000-tap filter.

    antialias: for ratio < 1, lowpass to 0.45 * ratio of the input rate
        first (a cubic interpolator alone rejects little, so a decimating
        call would alias). Turn off if the signal is already band-limited.
    The cubic interpolator itself is accurate to ~-50 dB for content below
    ~1/8 of the sample rate and droops toward Nyquist: oversample the
    input (resample_poly up by 2-4 first) when content reaches Nyquist.
    Output sample 0 is input time 0.
    """
    from .filters import design_lowpass, fir_apply_centered
    if not ratio > 0:
        raise ValueError(f"ratio must be > 0, got {ratio!r}")
    x = np.asarray(iq)
    complex_in = np.iscomplexobj(x)
    x = x.astype(np.complex128 if complex_in else np.float64)
    n = len(x)
    out_dtype = np.complex64 if complex_in else np.float64
    if n == 0:
        return np.zeros(0, dtype=out_dtype)
    if antialias and ratio < 1:
        ntaps = int(min(4001, max(31, 8 / ratio))) | 1
        x = fir_apply_centered(x, design_lowpass(1.0, 0.45 * ratio, num_taps=ntaps)).astype(x.dtype)
    m = int(np.floor((n - 1) * ratio)) + 1
    t = np.arange(m) / ratio
    i = np.floor(t).astype(np.int64)
    mu = t - i
    xp = np.concatenate([x[:1], x, x[-1:], x[-1:]])        # edge hold for n-1, n+1, n+2
    xm1, x0, x1, x2 = xp[i], xp[i + 1], xp[i + 2], xp[i + 3]
    # cubic Lagrange through (-1, 0, 1, 2) in Farrow form
    c0 = x0
    c1 = -xm1 / 3 - x0 / 2 + x1 - x2 / 6
    c2 = (xm1 + x1) / 2 - x0
    c3 = (x2 - xm1) / 6 + (x0 - x1) / 2
    y = ((c3 * mu + c2) * mu + c1) * mu + c0
    return y.astype(out_dtype)


def cic_decimate(iq: Any, factor: int, stages: int = 3, delay: int = 1) -> np.ndarray:
    """Cascaded integrator-comb decimator, unity DC gain. OUR code.

    The multiplier-free decimator that FPGAs and SDR firmware use for large
    rate changes: ``stages`` moving sums of length factor*delay, then keep
    every ``factor``-th sample. Its response is |sinc|^stages: nulls at
    every multiple of the output rate (where aliases would land), but a
    passband droop (-0.7 dB at 1/8 of the output rate, -2.7 dB at 1/4 for 3
    stages). Use it for the big first step and a short FIR (decimate, or
    frequency_response to design a droop compensator) for the last 2-4x.
    Computed as running sums in float64 (no integer wrap to manage).
    Causal: delay of stages*(factor*delay - 1)/2 input samples.
    """
    factor = positive_int("factor", factor)
    stages = positive_int("stages", stages)
    delay = positive_int("delay", delay)
    x = np.asarray(iq)
    complex_in = np.iscomplexobj(x)
    y = x.astype(np.complex128 if complex_in else np.float64)
    L = factor * delay
    for _ in range(stages):
        c = np.cumsum(np.concatenate([np.zeros(L, y.dtype), y]))
        y = (c[L:] - c[:-L]) / L
    out = y[factor - 1::factor] if len(y) else y
    return out.astype(np.complex64 if complex_in else np.float64)
