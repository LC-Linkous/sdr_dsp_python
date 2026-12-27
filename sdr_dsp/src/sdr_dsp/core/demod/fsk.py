"""Frequency-shift-keying demodulation, built on instantaneous frequency."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._levels import cluster_levels
from .phase import instantaneous_frequency
from .._validate import positive_int
from .. import _validate as _v


def _band_limit(iq: Any, sample_rate: float, channel_bw_hz: float | None) -> Any:
    """Lowpass IQ to +/- channel_bw_hz/2 (group delay removed), or pass it
    through untouched when channel_bw_hz is None."""
    if channel_bw_hz is None:
        return iq
    from ..filters import design_lowpass, fir_apply_centered
    bw = _v.positive("channel_bw_hz", channel_bw_hz)
    if bw >= sample_rate:
        return iq                           # nothing to remove
    cut = bw / 2.0
    # ~4 samples per period of the cutoff: enough skirt for the
    # discriminator, short enough not to smear symbols
    ntaps = int(min(1023, max(31, 4 * sample_rate / cut))) | 1
    return fir_apply_centered(np.asarray(iq, dtype=np.complex64),
                              design_lowpass(sample_rate, cut, num_taps=ntaps))


def fsk_demod(
    iq: Any,
    sample_rate: float,
    threshold_hz: float | str | None = 0.0,
    smooth_samples: int = 0,
    channel_bw_hz: float | None = None,
) -> np.ndarray:
    """Demodulate 2-level frequency-shift keying. OUR code.

    FSK encodes bits as two frequencies (a "mark" and a "space"). Demod is the
    instantaneous frequency, then a threshold: above threshold_hz -> 1, below
    -> 0. With the default threshold 0, it splits on the sign of the frequency
    deviation (correct when the two tones straddle the center frequency, which
    is the common case after tuning to baseband).

    threshold_hz: the mark/space decision frequency. Two real radios never
        share an oscillator, so a carrier frequency offset (crystal ppm --
        easily +/-10-20 kHz at 433 MHz between two SDRs) shifts BOTH tones and
        biases the fixed 0 Hz split. Pass None (the library's spelling of
        "decide it from the data", as in ook_slice / find_bursts; the string
        "auto" is accepted as a synonym) to threshold at the
        amplitude^2-weighted mean of the instantaneous frequency instead: with
        roughly balanced mark/space time (any frame with an alternating
        preamble qualifies) that mean IS the offset, so the split self-centers.
        The weighting means silence around a burst contributes ~nothing.
        NOTE: do not use estimate_cfo for this -- it finds the strongest
        spectral tone, which for FSK is +/-deviation, not the offset.
    smooth_samples: if > 1, moving-average the instantaneous frequency over
        this many samples before slicing (a cheap matched-filter stand-in;
        ~samples_per_symbol/2 is a good value). The raw per-sample frequency
        is noisy, and this is the difference between decoding and not at
        moderate SNR. Off by default -- the per-sample output stays exact.
    channel_bw_hz: if given, lowpass the IQ to +/- channel_bw_hz/2 before
        the discriminator. The discriminator sees all the noise in the
        sample rate otherwise, and smoothing its output cannot undo that.
        Use the signal's Carson bandwidth, 2*(deviation + symbol_rate/2).
        Measured against noncoherent-FSK theory at 8 samples/symbol with
        smooth_samples=8 (tests/test_ber_theory.py): about 6 dB worse
        without the filter (BER 6e-3 at 14 dB Eb/N0, theory 2e-6), on theory
        with it (BER 1.8e-4 at 12 dB, theory 1.8e-4).

    Returns a uint8 per-sample bit stream (length len(iq)-1); feed to the
    timing helpers (sample_symbols for hardware captures with unknown delay,
    or estimate_symbol_rate / slice_to_symbols) to get symbols. Covers
    GFSK/MSK well enough for typical ISM-band sensors and pagers.
    """
    _v.positive("sample_rate", sample_rate)
    iq = _band_limit(iq, sample_rate, channel_bw_hz)
    inst = instantaneous_frequency(iq, sample_rate=sample_rate)
    # clamp: np.convolve(mode="same") returns max(M, N) samples, so a window
    # longer than the signal would LENGTHEN the output
    k = min(int(smooth_samples), inst.size)
    if k > 1:
        inst = np.convolve(inst, np.ones(k) / k, mode="same")
    if threshold_hz is None or isinstance(threshold_hz, str):
        if threshold_hz not in (None, "auto"):
            raise ValueError(
                f"threshold_hz must be a number, None (auto) or 'auto', got {threshold_hz!r}")
        w = (np.abs(np.asarray(iq)) ** 2)[: len(inst)]
        total = float(w.sum())
        thr = float(np.average(inst, weights=w)) if total > 0 else 0.0
    else:
        thr = float(threshold_hz)
    return (inst > thr).astype(np.uint8)




def fsk_demod_nlevel(
    iq: Any,
    sample_rate: float,
    n_levels: int = 4,
    thresholds: Any | None = None,
    smooth_samples: int = 0,
    channel_bw_hz: float | None = None,
) -> np.ndarray:
    """Demodulate N-level FSK (4-FSK, etc.) and CPFSK. OUR code.

    Generalizes 2-FSK: instead of a single 0-threshold on instantaneous
    frequency, it slices the frequency into n_levels bands. Used by 4-FSK
    (DMR, P25, some pagers). CPFSK recovers the same way -- the continuous
    phase is a transmit-side property; the receiver still reads instantaneous
    frequency.

    thresholds: explicit frequency band centers (Hz); when given they define
        the level count and n_levels is ignored. If None, the centers are
        the means of n_levels clusters of the instantaneous frequency (1-D
        k-means), so noise excursions do not stretch them as an evenly
        spread range would.
    smooth_samples: if > 1, moving-average the instantaneous frequency over
        this many samples before slicing -- the same cheap matched-filter
        stand-in fsk_demod offers for the 2-level case, and it matters MORE
        here: N-level slicing packs the decision bands closer together, so the
        per-sample discriminator noise that a 2-level sign test shrugs off
        will scatter symbols across adjacent bands. ~samples_per_symbol/2 is a
        good value. When None thresholds are used, the band centers are
        computed from the SMOOTHED frequency too, so the bands match what
        is being sliced. Off by default -- the per-sample output stays exact.
    channel_bw_hz: lowpass the IQ to +/- channel_bw_hz/2 first, as in
        fsk_demod (Carson: 2*(max deviation + symbol_rate/2)).

    Returns per-sample symbol indices 0..n_levels-1.
    """
    _v.positive("sample_rate", sample_rate)
    iq = _band_limit(iq, sample_rate, channel_bw_hz)
    inst = instantaneous_frequency(iq, sample_rate=sample_rate)
    if len(inst) == 0:
        return np.zeros(0, dtype=np.uint8)
    # clamp: np.convolve(mode="same") returns max(M, N) samples, so a window
    # longer than the signal would LENGTHEN the output
    k = min(int(smooth_samples), inst.size)
    if k > 1:
        inst = np.convolve(inst, np.ones(k) / k, mode="same")
    if thresholds is None:
        n_levels = positive_int("n_levels", n_levels, minimum=2)
        centers = cluster_levels(inst, n_levels)
    else:
        # explicit centers DEFINE the level count; n_levels is not consulted
        centers = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
        if centers.ndim != 1 or len(centers) < 2:
            raise ValueError("thresholds must be a 1-D sequence of >= 2 frequencies, "
                             f"got {thresholds!r}")
    idx = np.argmin(np.abs(inst[:, None] - centers[None, :]), axis=1)
    return idx.astype(np.uint8)
