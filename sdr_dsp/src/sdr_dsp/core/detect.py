"""Detection: finding known patterns in a signal. OUR code.

Correlation-based detection -- the matched filter and its relatives. The matched
filter is the optimal detector for a known pattern in white noise; its output
peaks where the pattern best aligns. Used for sync-word detection, ranging, and
pulse detection.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ._validate import numeric as _numeric


def matched_filter(signal: Any, template: Any) -> np.ndarray:
    """Correlate a known template against a signal. OUR code.

    Returns the correlation magnitude; its peak marks where the template best
    aligns with the signal.

    NOTE: np.correlate already conjugates its second argument for complex
    input, so the template is passed directly -- conjugating it ourselves would
    double-conjugate and destroy the match. (Matched filtering for complex
    baseband is correlation with the conjugated template, which is exactly what
    np.correlate computes.)
    """
    signal = _numeric(signal)
    template = _numeric(template)
    if len(template) == 0 or len(template) > len(signal):
        raise ValueError("template must be non-empty and no longer than signal")
    corr = np.correlate(signal, template, mode="valid")
    return np.abs(corr).astype(np.float64)       # a measurement: library real dtype


def detect_peak(
    signal: Any, template: Any, threshold: float | None = None
) -> tuple[int | None, float]:
    """Run a matched filter and return the best-match index (and its value).

    threshold: if given, returns (index, value) only when the peak exceeds it,
    else (None, value). Without a threshold, always returns the argmax.
    """
    mf = matched_filter(signal, template)
    idx = int(np.argmax(mf))
    val = float(mf[idx])
    if threshold is not None and val < threshold:
        return None, val
    return idx, val


def correlate(
    a: Any, b: Any, mode: Literal["full", "same", "valid"] = "full"
) -> np.ndarray:
    """Cross-correlation of two signals, conjugation handled correctly. OUR code.

    np.correlate already conjugates its second argument for complex input -- a
    well-known footgun (conjugating it yourself double-conjugates and breaks the
    result). This wrapper exists so that subtlety lives in ONE place. Returns
    the complex cross-correlation; take np.abs for a magnitude.

    mode: "full", "same", or "valid" (as numpy). Integer input is promoted to
    float64 first, so int8/int16 samples cannot overflow.
    """
    a = _numeric(a)
    b = _numeric(b)
    return np.correlate(a, b, mode=mode)


def convolve(
    a: Any, b: Any, mode: Literal["full", "same", "valid"] = "full"
) -> np.ndarray:
    """Convolution of two signals. OUR code (thin, for a uniform API).

    Unlike correlate, convolution does NOT conjugate -- it's the filtering
    operation. Provided alongside correlate so the distinction is explicit and
    both are first-class. Integer input is promoted to float64 first.
    """
    a = _numeric(a)
    b = _numeric(b)
    return np.convolve(a, b, mode=mode)
