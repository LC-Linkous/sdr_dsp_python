"""I/Q imbalance correction: the inverse of the impairment model.

An imbalanced receiver delivers ``r = alpha*s + beta*conj(s)``
(``add_iq_imbalance``'s model). The ``beta`` term puts a mirror image of
every signal at the opposite frequency: a station at +200 kHz shows a ghost
at -200 kHz, typically 25-40 dB down on an SDR, which is enough to hide a
weak signal sitting there.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._validate import numeric


def correct_iq_imbalance(
    iq: Any, gain_db: float | None = None, phase_deg: float | None = None
) -> np.ndarray:
    """Remove I/Q gain and phase imbalance. OUR code.

    Known imbalance (gain_db and phase_deg given, in add_iq_imbalance's
    convention): the exact inverse,
    ``s = (conj(alpha)*r - beta*conj(r)) / (|alpha|^2 - |beta|^2)``.

    Blind (both None): ``y = r + w*conj(r)`` with w chosen so that
    ``E[y^2] = 0``, the smaller root of
    ``conj(c)*w^2 + 2*P*w + c = 0`` (``c = E[r^2]``, ``P = E[|r|^2]``).
    For a proper signal (``E[s^2] = 0``: QPSK, M-PSK for M > 2, QAM, FSK,
    noise, any mix of signals at different frequencies) that removes the
    image completely, whatever the carrier phase. The result is the true
    signal times a complex constant close to 1 (an amplitude and rotation
    that the rest of a receiver absorbs anyway).

    Blind correction is WRONG for an improper signal: BPSK, OOK, AM, a lone
    tone at 0 Hz -- their E[s^2] is not zero, and the correction would
    "remove" part of the signal. A wideband capture with several signals is
    proper even if one of them is BPSK. Remove DC first (remove_dc): a DC
    offset is improper too.
    """
    r = numeric(iq).astype(np.complex128)
    if r.size == 0:
        return r.astype(np.complex64)
    if (gain_db is None) != (phase_deg is None):
        raise ValueError("give both gain_db and phase_deg (known imbalance) or neither (blind)")
    if gain_db is not None and phase_deg is not None:
        g = 10.0 ** (float(gain_db) / 20.0)
        phi = np.deg2rad(float(phase_deg))
        alpha = (1 + g * np.exp(-1j * phi)) / 2
        beta = (1 - g * np.exp(1j * phi)) / 2
        den = abs(alpha) ** 2 - abs(beta) ** 2
        if abs(den) < 1e-12:
            raise ValueError("this imbalance is not invertible (|alpha| == |beta|)")
        return ((np.conj(alpha) * r - beta * np.conj(r)) / den).astype(np.complex64)
    c = np.mean(r * r)
    p = float(np.mean(np.abs(r) ** 2))
    if p == 0 or abs(c) < 1e-15 * p:
        return r.astype(np.complex64)
    disc = np.sqrt(max(p * p - abs(c) ** 2, 0.0))
    w = -c / (p + disc)
    return (r + w * np.conj(r)).astype(np.complex64)
