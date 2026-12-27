"""Pulse shaping: the transmit-side counterpart to matched filtering.

A raw digital signal made of hard rectangular symbols has wide spectral
sidelobes -- it splatters energy into neighboring channels. Pulse shaping
replaces each symbol with a smooth pulse that's bandlimited, so the transmitted
signal is spectrally well-behaved. The classic choice is the raised-cosine (or
root-raised-cosine) pulse. This is the inverse-direction partner of the matched
filter used on receive.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from .._validate import positive_int


def rrc_taps(sps: int, span_symbols: int = 8, beta: float = 0.35) -> np.ndarray:
    """Root-raised-cosine filter taps. OUR code.

    sps:          samples per symbol (the upsampling factor).
    span_symbols: how many symbols wide the pulse is (longer = sharper spectrum).
    beta:         roll-off factor in [0, 1]; larger = more bandwidth, gentler.

    Returns the normalized tap array. Used on BOTH ends: shape on transmit,
    matched-filter with the same taps on receive (root * root = raised cosine,
    the zero-ISI pulse).

    The tap count is always odd, so there is a tap at t = 0 and shaped symbols
    land on the sampling grid: sps * span_symbols + 1 taps, or one more when
    sps * span_symbols is odd.
    """
    if sps != int(sps) or int(sps) < 1:
        # rrc_taps(0.35, 8, 8) -- beta in the sps slot -- used to become
        # sps=0 and return an all-NaN filter without a word
        raise ValueError(f"sps must be a positive integer, got {sps!r} "
                         "(signature is rrc_taps(sps, span_symbols, beta))")
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta!r}")
    if int(span_symbols) < 1:
        raise ValueError(f"span_symbols must be >= 1, got {span_symbols!r}")
    sps = int(sps)
    N = int(span_symbols) * sps
    N += N % 2       # odd sps*span would give an even tap count with no t=0 tap
    t = (np.arange(N + 1) - N / 2) / sps   # in symbol periods
    taps = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8:
            taps[i] = 1.0 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1.0 / (4 * beta)) < 1e-8:
            taps[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = (np.sin(np.pi * ti * (1 - beta))
                   + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            taps[i] = num / den
    taps /= np.sqrt(np.sum(taps ** 2))
    return taps.astype(np.float64)


def upsample(symbols: Any, sps: int) -> np.ndarray:
    """Insert sps-1 zeros between symbols (zero-stuffing). OUR code.

    The first step of pulse shaping: place each symbol on the output grid, then
    filter to spread it into a pulse. Returns a complex64 array sps times longer.
    """
    sps = positive_int("sps", sps)
    symbols = np.asarray(symbols, dtype=np.complex64)
    out = np.zeros(len(symbols) * sps, dtype=np.complex64)
    out[::sps] = symbols
    return out


def pulse_shape(symbols: Any, sps: int, span_symbols: int = 8, beta: float = 0.35) -> np.ndarray:
    """Upsample symbols and shape them with an RRC pulse. OUR code.

    The standard transmit-side digital chain: take complex symbols (e.g. PSK
    constellation points), upsample by sps, and convolve with a root-raised-cosine
    pulse so the result is bandlimited and ISI-free when matched-filtered on
    receive. Returns the shaped complex64 baseband signal.
    """
    taps = rrc_taps(sps, span_symbols, beta)
    up = upsample(symbols, sps)
    # centered convolution, cut to exactly len(up) (numpy's "same" would return
    # the filter's length for an input shorter than the filter)
    start = (len(taps) - 1) // 2
    shaped = np.convolve(up, taps, mode="full")[start:start + len(up)]
    return shaped.astype(np.complex64)


def gaussian_taps(sps: int, bt: float = 0.5, span_symbols: int = 4) -> np.ndarray:
    """Gaussian pulse-shaping filter for GFSK/GMSK, unit DC gain.

    bt: the 3 dB bandwidth times the symbol period (GSM 0.3, Bluetooth 0.5).
    The taps sum to 1, so a long run of equal bits reaches the full
    deviation. Odd length, centred.
    """
    sps = int(sps)
    if sps < 1:
        raise ValueError(f"sps must be >= 1, got {sps}")
    if not bt > 0:
        raise ValueError(f"bt must be > 0, got {bt}")
    n = sps * int(span_symbols) + 1
    t = (np.arange(n) - (n - 1) / 2) / sps                     # in symbols
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    g = np.exp(-t ** 2 / (2 * sigma ** 2))
    return (g / g.sum()).astype(np.float64)
