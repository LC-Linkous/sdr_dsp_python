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

# one canonical floor for log conversions, so dB readings are consistent
# everywhere instead of each call site picking its own 1e-9/1e-12/1e-20.
DB_EPSILON = 1e-20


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
    if mode not in ("peak", "rms", "none"):
        raise ValueError(f"mode must be one of 'peak', 'rms', 'none', got {mode!r}")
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
