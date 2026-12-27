"""Small numeric primitives used throughout: dB conversion and normalization.

Centralizes two things that were previously hand-rolled inconsistently across
the codebase: dB/linear conversion (with one canonical epsilon) and amplitude
normalization. Normalization is EXPLICIT and user-controlled -- the library
never silently rescales data, because a hidden gain change can quietly corrupt
an analysis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _validate as _v

# one canonical floor for log conversions, so dB readings are consistent
# everywhere instead of each call site picking its own 1e-9/1e-12/1e-20.
DB_EPSILON = 1e-20


def analytic_signal(x: Any) -> np.ndarray:
    """Analytic signal x + j*H(x) of a real signal (H = Hilbert transform).

    Built with the FFT the standard way: negative frequencies zeroed, positive
    ones doubled, and DC (plus, for an even length, the Nyquist bin) kept at
    1x, since they belong to neither side -- the same weighting as
    ``scipy.signal.hilbert``. Internal: used by ``fm_stereo_decode`` (pilot
    phase) and ``ssb_modulate``. Returns complex128.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.complex128)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[1:n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(np.fft.fft(x) * h)


def to_db(x: Any, *, power: bool = True, epsilon: float = DB_EPSILON) -> np.ndarray:
    """Convert linear values to dB.

    power=True  : x is a power quantity      -> 10*log10(x)
    power=False : x is an amplitude/voltage  -> 20*log10(x)
    epsilon floors the input so zeros don't produce -inf.
    Negative and complex values are taken by magnitude (|x|): pass an FFT
    bin or a complex sample straight in. (Until 2026-12-24 a complex input
    was cast to float first, which silently dropped its imaginary part:
    to_db(0.5j) read -200 dB.)
    """
    x = np.abs(np.asarray(x))
    x = x.astype(np.float64)
    factor = 10.0 if power else 20.0
    return factor * np.log10(np.abs(x) + epsilon)


def from_db(db: Any, *, power: bool = True) -> np.ndarray:
    """Inverse of to_db: dB back to a linear value."""
    db = np.asarray(db, dtype=np.float64)
    factor = 10.0 if power else 20.0
    return 10.0 ** (db / factor)


def normalize(iq: Any, mode: str = "peak", target: float = 1.0) -> np.ndarray:
    """Rescale a signal's amplitude. EXPLICIT -- you choose if and how.

    The library never normalizes silently; call this when you want it.

    mode:
      "peak" : scale so max|x| == target (headroom-friendly; good before WAV
               output or display).
      "rms"  : scale so the RMS amplitude == target (good before a demod or
               detector that assumes a consistent level across captures).
      "none" : return unchanged (so a pipeline can be parameterized).
    target: the desired peak or RMS level.

    Returns a new array (does not modify the input). A zero/empty signal is
    returned unchanged (nothing sensible to scale to).
    """
    _v.one_of("mode", mode, ("peak", "rms", "none"))
    iq = np.asarray(iq)
    if np.iscomplexobj(iq):
        iq = iq.astype(np.complex64, copy=False)      # library IQ dtype
    else:
        iq = iq.astype(np.float64, copy=False)        # library real dtype
    if len(iq) == 0 or mode == "none":
        return iq
    mag = np.abs(iq)
    if mode == "peak":
        ref = float(mag.max())
    else:
        ref = float(np.sqrt(np.mean(mag ** 2)))
    if ref == 0.0:
        return iq
    return (iq * (target / ref)).astype(iq.dtype)
