"""Symbol-timing helpers: edge/run detection and crude symbol-rate recovery.

These are the simple, deterministic timing tools (distinct from the closed-loop
recovery in core.sync). Good for clean bursts where pulse widths are reliable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from .._validate import bits as _bits, positive, positive_int
from .. import _validate as _v


def edges(bits: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices where a 0/1 stream transitions, and the run lengths. OUR code.

    Returns (transition_indices, run_lengths, run_values): the sample index of
    each transition, how many samples each run lasted, and whether that run was
    0 or 1. The building block for recovering symbol timing from a sliced
    on/off stream.
    """
    bits = _bits("bits", bits)
    if len(bits) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), \
            np.array([], dtype=np.uint8)
    change = np.nonzero(np.diff(bits))[0] + 1
    bounds = np.concatenate([[0], change, [len(bits)]])
    run_lengths = np.diff(bounds)
    run_values = bits[bounds[:-1]]
    return change, run_lengths, run_values


def estimate_symbol_rate(bits: Any, sample_rate: float, min_run: int = 2) -> tuple[float, float]:
    """Estimate samples-per-symbol from the run lengths in a sliced stream.

    The shortest on/off run is (usually) one symbol period. OUR code. Returns
    (samples_per_symbol, symbol_rate_hz).

    Robustness: a single glitch sample (from noise or a demod transient at a
    symbol boundary) creates a spurious 1-sample run that would fool a naive
    "minimum run" estimate. So we DISCARD runs shorter than min_run, then take a
    low percentile of what remains as the symbol period -- stable against a few
    outliers while still finding the shortest real symbol. Raise min_run if your
    capture is very noisy; lower it (to 1) only for pristine synthetic data.
    """
    _v.positive("sample_rate", sample_rate)
    _, run_lengths, _ = edges(bits)
    # ignore the leading/trailing idle runs (often huge)
    interior = run_lengths[1:-1] if len(run_lengths) > 2 else run_lengths
    if len(interior) == 0:
        return 0.0, 0.0
    # drop glitch-length runs that aren't real symbols
    real = interior[interior >= min_run]
    if len(real) == 0:
        real = interior
    # the symbol period is the shortest *robust* run: use a low percentile so a
    # couple of surviving short outliers don't drag it down.
    spb = float(np.percentile(real, 5))
    # snap to the nearest run that's actually near this estimate (cleaner than
    # the raw percentile, which can land between integer sample counts)
    near = real[np.abs(real - spb) <= 0.5 * spb]
    if len(near):
        spb = float(np.median(near))
    return spb, (sample_rate / spb if spb else 0.0)


def slice_to_symbols(bits: Any, samples_per_symbol: float) -> np.ndarray:
    """Collapse an over-sampled 0/1 stream into one bit per symbol. OUR code.

    Given the samples-per-symbol, walk each run and emit its value repeated
    round(run_length / spb) times. Returns a uint8 array of symbol bits.
    """
    spb = positive("samples_per_symbol", samples_per_symbol)
    _, run_lengths, run_values = edges(bits)
    out = []
    for length, val in zip(run_lengths, run_values, strict=True):
        count = max(1, int(round(length / spb)))
        out.extend([int(val)] * count)
    return np.array(out, dtype=np.uint8)



def sample_symbols(bits: Any, samples_per_symbol: int, active: Any | None = None) -> np.ndarray:
    """Decimate an over-sampled 0/1 stream to symbols at the RIGHT phase. OUR code.

    A per-sample bit stream (from fsk_demod / ook_slice) carries each symbol
    samples_per_symbol times, but a real capture arrives with an arbitrary
    delay -- so a fixed stride like bits[sps//2::sps] samples at an arbitrary
    point in each symbol, sometimes right on the transitions. This estimates
    the symbol phase FROM the stream itself: transitions can only occur at
    symbol boundaries, so the circular mean of (transition_index mod sps) is
    the boundary phase, and boundary + sps/2 is the symbol center.

    Contrast with slice_to_symbols, which is run-length based: robust to
    unknown phase but a single glitch sample inserts/deletes a bit and shifts
    everything after it. This keeps the fixed-stride robustness (a glitch
    corrupts one bit, not the alignment) while removing the phase assumption.
    Use this one on hardware captures.

    bits:               per-sample 0/1 stream (uint8).
    samples_per_symbol: the (integer) oversampling factor.
    active:             optional boolean mask, same length as bits (or 1 less,
                        e.g. from a len-1 instantaneous-frequency chain).
                        Transitions outside the mask are ignored when
                        estimating the phase -- pass envelope > threshold so
                        garbage flicker in silence between bursts doesn't
                        pollute the estimate.

    Returns a uint8 array with one entry per symbol period.
    """
    bits = _bits("bits", bits)
    sps = positive_int("samples_per_symbol", samples_per_symbol)
    if sps <= 1 or len(bits) == 0:
        return bits
    phase = sps // 2
    trans = np.flatnonzero(np.diff(bits))
    if active is not None:
        act = np.asarray(active, dtype=bool)
        if len(act) and len(trans):
            trans = trans[act[np.minimum(trans, len(act) - 1)]]
    if len(trans):
        # circular mean of the boundary phases (handles the 0/sps wraparound
        # that breaks a plain median)
        ang = (trans % sps) * (2.0 * np.pi / sps)
        mean = np.angle(np.mean(np.exp(1j * ang))) % (2.0 * np.pi)
        phase = int(round(mean * sps / (2.0 * np.pi) + sps / 2.0)) % sps
    return bits[phase::sps]
