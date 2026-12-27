"""Filtering: scipy designs the coefficients, sdr_dsp applies them.

This module embodies the library's implementation rule. Designing optimal filter
taps (windowed-sinc, Butterworth, Parks-McClellan) is solved, hard, and stable
math -- so we use ``scipy.signal`` for it. *Applying* the filter -- the
convolution that actually processes the signal -- is sdr_dsp's own code, because
that is the operation we want to own, understand, and keep stable regardless of
scipy's API. The own FIR application is verified against ``scipy.signal.lfilter``
in the tests (scipy as oracle).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from scipy import signal as _sig

from ._validate import positive, positive_int, one_of

# the scipy.signal.firwin window names this module accepts by string
_WINDOWS = ("hamming", "hann", "blackman", "boxcar", "bartlett", "blackmanharris",
            "kaiser", "flattop", "nuttall")


def _check_design(sample_rate: float, num_taps: int, window: Any) -> tuple[float, int]:
    sample_rate = positive("sample_rate", sample_rate)
    num_taps = positive_int("num_taps", num_taps)
    if isinstance(window, str):
        one_of("window", window, _WINDOWS)
    return sample_rate, num_taps


# --------------------------------------------------------------------------
# DESIGN (scipy) -- produce filter coefficients
# --------------------------------------------------------------------------
def design_lowpass(
    sample_rate: float, cutoff_hz: float, num_taps: int = 101, window: Any = "hamming"
) -> np.ndarray:
    """Design a lowpass FIR. Returns tap coefficients (numpy array).

    sample_rate: Hz. First, as everywhere in the library: the sample rate
                 comes before any frequency argument.
    cutoff_hz:   passband edge in Hz.
    num_taps:    filter length (odd recommended for a linear-phase Type-I FIR).
    """
    sample_rate, num_taps = _check_design(sample_rate, num_taps, window)
    nyq = sample_rate / 2.0
    if not 0 < cutoff_hz < nyq:
        raise ValueError(f"cutoff_hz must be in (0, {nyq}) -- 0 < cutoff < sample_rate/2 -- "
                         f"got {cutoff_hz}")
    return _sig.firwin(num_taps, cutoff_hz / nyq, window=window).astype(
        np.float64)


def design_bandpass(
    sample_rate: float,
    low_hz: float,
    high_hz: float,
    num_taps: int = 101,
    window: Any = "hamming",
) -> np.ndarray:
    """Design a bandpass FIR passing low_hz..high_hz. Returns tap coefficients."""
    sample_rate, num_taps = _check_design(sample_rate, num_taps, window)
    nyq = sample_rate / 2.0
    if not 0 < low_hz < high_hz < nyq:
        raise ValueError(f"need 0 < low_hz < high_hz < sample_rate/2, got low_hz={low_hz}, "
                         f"high_hz={high_hz}, sample_rate/2={nyq}")
    return _sig.firwin(num_taps, [low_hz / nyq, high_hz / nyq],
                       window=window, pass_zero=False).astype(np.float64)


def design_highpass(
    sample_rate: float, cutoff_hz: float, num_taps: int = 101, window: Any = "hamming"
) -> np.ndarray:
    """Design a highpass FIR. Returns tap coefficients."""
    sample_rate, num_taps = _check_design(sample_rate, num_taps, window)
    nyq = sample_rate / 2.0
    if not 0 < cutoff_hz < nyq:
        raise ValueError(f"cutoff_hz must be in (0, {nyq}) -- 0 < cutoff < sample_rate/2 -- "
                         f"got {cutoff_hz}")
    n = num_taps
    if n % 2 == 0:
        n += 1  # highpass needs odd length (Type-I)
    return _sig.firwin(n, cutoff_hz / nyq, window=window,
                       pass_zero=False).astype(np.float64)


# --------------------------------------------------------------------------
# APPLY (sdr_dsp's own) -- the convolution that processes the signal
# --------------------------------------------------------------------------
def _real_taps(taps: Any) -> np.ndarray:
    """Taps as a non-empty 1-D float64 array. Complex taps are refused: these
    functions filter I and Q with the same real coefficients, and casting a
    complex filter to float would silently drop its imaginary part."""
    if np.iscomplexobj(taps):
        raise TypeError("taps must be real; for a filter centred off 0 Hz, "
                        "shift the signal (frequency_shift) and use real taps")
    taps = np.asarray(taps, dtype=np.float64)
    if taps.ndim != 1 or taps.size == 0:
        raise ValueError("taps must be a non-empty 1-D array")
    return taps


def fir_apply(iq: Any, taps: Any) -> np.ndarray:
    """Apply an FIR filter to a signal by direct convolution. OUR code.

    Equivalent to ``scipy.signal.lfilter(taps, [1.0], iq)`` but implemented
    here as a full convolution (then truncated to the input length) so the
    filtering operation is the library's own. Works on real or complex input;
    complex IQ is filtered as a whole (numpy.convolve handles complex).

    Returns an array the same length as ``iq`` (the causal 'full' convolution
    truncated to the first len(iq) samples -- matching lfilter's output).

    Delay: NOT compensated. This is the causal filter, so a linear-phase FIR
    delays the signal by (len(taps) - 1) / 2 samples and the last that many
    samples of the response fall off the end. Use ``fir_apply_centered`` for
    output time-aligned with the input. (Two functions rather than a flag,
    because the causal form is the one a streaming chain can reproduce:
    ``StreamingFIR`` matches this function, not the centered one.)
    """
    iq = np.asarray(iq)
    taps = _real_taps(taps)
    # 'full' convolution then keep the first N samples => identical to the
    # causal FIR (lfilter with a=[1]). For complex input, convolve the real
    # and imaginary parts (np.convolve is real-only per call).
    if np.iscomplexobj(iq):
        re = np.convolve(iq.real, taps, mode="full")[:len(iq)]
        im = np.convolve(iq.imag, taps, mode="full")[:len(iq)]
        return (re + 1j * im).astype(np.complex64)
    return np.convolve(iq, taps, mode="full")[:len(iq)].astype(np.float64)


def fir_apply_centered(iq: Any, taps: Any) -> np.ndarray:
    """Apply an FIR with the group delay removed (zero-phase alignment).

    A linear-phase FIR of length L delays the signal by (L-1)/2 samples. For
    analysis where you want the output time-aligned with the input, this
    returns the centered part of the convolution, trimming the delay.

    The output always has exactly len(iq) samples. (numpy's mode="same"
    returns max(len(iq), len(taps)) samples, so an input shorter than the
    filter would come back longer than it went in.)
    """
    iq = np.asarray(iq)
    taps = _real_taps(taps)
    n = len(iq)
    start = (len(taps) - 1) // 2
    if n == 0:
        return np.zeros(0, dtype=np.complex64 if np.iscomplexobj(iq) else np.float64)
    if np.iscomplexobj(iq):
        re = np.convolve(iq.real, taps, mode="full")[start:start + n]
        im = np.convolve(iq.imag, taps, mode="full")[start:start + n]
        return (re + 1j * im).astype(np.complex64)
    return np.convolve(iq, taps, mode="full")[start:start + n].astype(np.float64)


def design_bandstop(
    sample_rate: float,
    low_hz: float,
    high_hz: float,
    num_taps: int = 101,
    window: Any = "hamming",
) -> np.ndarray:
    """Design a bandstop FIR rejecting low_hz..high_hz. Returns tap coefficients.

    Real taps, so on complex IQ it rejects the band at BOTH +f and -f. To
    remove a single interferer at one frequency of a complex signal, use
    ``notch`` instead. The length is made odd if it is not (a bandstop must
    pass Nyquist, which an even-length linear-phase FIR cannot).
    """
    sample_rate, num_taps = _check_design(sample_rate, num_taps, window)
    nyq = sample_rate / 2.0
    if not 0 < low_hz < high_hz < nyq:
        raise ValueError(f"need 0 < low_hz < high_hz < sample_rate/2, got low_hz={low_hz}, "
                         f"high_hz={high_hz}, sample_rate/2={nyq}")
    n = num_taps | 1
    return _sig.firwin(n, [low_hz / nyq, high_hz / nyq], window=window,
                       pass_zero=True).astype(np.float64)


_IIR_TYPES = ("butter", "cheby1", "cheby2", "ellip", "bessel")
_IIR_BANDS = ("lowpass", "highpass", "bandpass", "bandstop")


def design_iir(
    sample_rate: float,
    cutoff_hz: Any,
    order: int = 4,
    btype: str = "lowpass",
    ftype: str = "butter",
    ripple_db: float = 1.0,
    stop_db: float = 60.0,
) -> np.ndarray:
    """Design an IIR filter as second-order sections. Returns an (n, 6) SOS array.

    cutoff_hz: one edge (lowpass/highpass) or [low, high] (bandpass/bandstop).
               What the edge means depends on the type (scipy's convention):
               the -3 dB point for "butter" and "bessel"; the end of the
               ripple band (-ripple_db) for "cheby1" and "ellip"; the START
               of the stopband (-stop_db) for "cheby2", whose passband
               therefore ends below cutoff_hz.
    order:     filter order (per edge for band filters, as in scipy).
    ftype:     "butter" (maximally flat), "cheby1" (passband ripple_db),
               "cheby2" (stopband stop_db down), "ellip" (both: the sharpest
               for an order), "bessel" (flattest group delay).

    Second-order sections, not (b, a) polynomials: a high-order filter in
    polynomial form loses its poles to rounding (an 8th-order Butterworth
    at 1 % of the sample rate is already unstable as (b, a)). Apply with
    ``iir_apply`` / ``iir_apply_zero_phase``, inspect with
    ``frequency_response``.

    An IIR does far more per tap than an FIR, at the price of a nonlinear
    phase (a delay that varies with frequency). Prefer an FIR when the
    signal's phase matters (digital symbols, stereo) and an IIR for cheap,
    sharp audio or envelope filtering.
    """
    sample_rate = positive("sample_rate", sample_rate)
    order = positive_int("order", order)
    one_of("btype", btype, _IIR_BANDS)
    one_of("ftype", ftype, _IIR_TYPES)
    nyq = sample_rate / 2.0
    edges = np.atleast_1d(np.asarray(cutoff_hz, dtype=np.float64))
    want = 2 if btype in ("bandpass", "bandstop") else 1
    if edges.size != want:
        raise ValueError(f"{btype} needs {want} cutoff frequenc{'ies' if want == 2 else 'y'}, "
                         f"got {cutoff_hz!r}")
    if not (np.all(edges > 0) and np.all(edges < nyq) and np.all(np.diff(edges) > 0)):
        raise ValueError(f"cutoff_hz must be in (0, sample_rate/2 = {nyq}) and ascending, "
                         f"got {cutoff_hz!r}")
    wn = edges / nyq if want == 2 else float(edges[0] / nyq)
    kw: dict[str, Any] = {}
    if ftype in ("cheby1", "ellip"):
        kw["rp"] = positive("ripple_db", ripple_db)
    if ftype in ("cheby2", "ellip"):
        kw["rs"] = positive("stop_db", stop_db)
    if ftype == "bessel":                   # -3 dB at the cutoff, like the rest
        sos = _sig.bessel(order, wn, btype=btype, output="sos", norm="mag")
    else:
        sos = _sig.iirfilter(order, wn, btype=btype, ftype=ftype, output="sos", **kw)
    return np.asarray(sos, dtype=np.float64)


def _sos(sos: Any) -> np.ndarray:
    s = np.asarray(sos, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 6 or s.shape[0] == 0:
        raise ValueError(f"sos must be an (n, 6) array of second-order sections, "
                         f"got shape {s.shape}")
    return s


def iir_apply(iq: Any, sos: Any) -> np.ndarray:
    """Apply an IIR (second-order sections) causally. Starts from rest.

    The recursion is scipy's ``sosfilt``: a per-sample feedback loop is the
    one filtering operation that numpy cannot vectorize, and a Python loop
    would be ~1000x slower. ``StreamingIIR`` carries the same filter's state
    across blocks. Complex IQ is filtered as a whole (real coefficients).
    """
    s = _sos(sos)
    iq = np.asarray(iq)
    if np.iscomplexobj(iq):
        return _sig.sosfilt(s, iq.astype(np.complex128)).astype(np.complex64)
    return _sig.sosfilt(s, iq.astype(np.float64))


def iir_apply_zero_phase(iq: Any, sos: Any) -> np.ndarray:
    """Apply an IIR forward and backward: zero phase, squared magnitude.

    The phase distortion of the forward pass is undone by the backward
    pass, so nothing is delayed or smeared in time, and the magnitude
    response is applied twice (a -3 dB cutoff becomes -6 dB, stopband
    attenuation doubles in dB). Needs the whole record: for analysis, not
    for streaming.
    """
    s = _sos(sos)
    iq = np.asarray(iq)
    pad = min(3 * (2 * s.shape[0] + 1), max(0, len(iq) - 1))
    if np.iscomplexobj(iq):
        return _sig.sosfiltfilt(s, iq.astype(np.complex128), padlen=pad).astype(np.complex64)
    return _sig.sosfiltfilt(s, iq.astype(np.float64), padlen=pad)


def notch(iq: Any, sample_rate: float, freq_hz: float, bandwidth_hz: float) -> np.ndarray:
    """Remove a narrow interferer (a spur, a carrier, a hum line). OUR code.

    Complex IQ: removes ONLY freq_hz (negative frequencies are distinct in
    IQ), by shifting it to 0 Hz, applying a DC blocker
    ``y[n] = g*(x[n] - x[n-1]) + r*y[n-1]`` and shifting back. A real-tap
    notch would also cut the mirror frequency -freq_hz, which in IQ is a
    different, possibly wanted, signal.
    Real input: a standard second-order notch (both +/- freq_hz, as a real
    signal's spectrum is symmetric).

    bandwidth_hz: the -3 dB width of the notch. Narrower = less of the
    neighbouring signal lost, but a longer settling time (~sample_rate /
    (pi * bandwidth_hz) samples) and a slower response to a drifting spur.

    Causal (starts from rest), so the first few time constants still hold
    the interferer.
    """
    sample_rate = positive("sample_rate", sample_rate)
    bw = positive("bandwidth_hz", bandwidth_hz)
    if not -sample_rate / 2 <= freq_hz <= sample_rate / 2:
        raise ValueError(f"freq_hz must be within +/- sample_rate/2, got {freq_hz}")
    if bw >= sample_rate / 4:
        raise ValueError(f"bandwidth_hz must be < sample_rate/4 for a notch, got {bw}")
    iq = np.asarray(iq)
    if not np.iscomplexobj(iq):
        if not 0 < freq_hz < sample_rate / 2:
            raise ValueError("a real signal's notch frequency must be in (0, sample_rate/2)")
        b, a = _sig.iirnotch(freq_hz, freq_hz / bw, fs=sample_rate)
        return _sig.lfilter(b, a, iq.astype(np.float64))
    r = 1.0 - np.pi * bw / sample_rate      # -3 dB half-width bw/2 per side
    g = (1.0 + r) / 2.0                     # unity gain far from the notch
    n = np.arange(len(iq))
    rot = np.exp(-2j * np.pi * freq_hz / sample_rate * n)
    y = _sig.lfilter([g, -g], [1.0, -r], iq.astype(np.complex128) * rot)
    return (y * np.conj(rot)).astype(np.complex64)


class FrequencyResponse(NamedTuple):
    """A filter's response on a frequency grid.

    freqs_hz:            the grid (0..sample_rate/2 for real taps; the full
                         -fs/2..fs/2 for complex taps).
    magnitude_db:        20*log10|H|.
    phase_rad:           unwrapped phase.
    group_delay_samples: -d(phase)/d(omega), in samples (a linear-phase FIR
                         reads (len(taps)-1)/2 everywhere).
    """

    freqs_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_rad: np.ndarray
    group_delay_samples: np.ndarray


def frequency_response(filt: Any, sample_rate: float, n: int = 1024) -> FrequencyResponse:
    """Response of FIR taps (1-D) or IIR second-order sections ((n, 6)).

    For checking a design before using it: where the passband ends, how far
    down the stopband is, how much the delay varies across the band.
    """
    sample_rate = positive("sample_rate", sample_rate)
    n = positive_int("n", n)
    f = np.asarray(filt)
    whole = np.iscomplexobj(f)
    if f.ndim == 2:
        s = _sos(f)
        w, h = _sig.sosfreqz(s, worN=n, whole=False, fs=sample_rate)
        b, a = _sig.sos2tf(s)
    else:
        if f.ndim != 1 or f.size == 0:
            raise ValueError("filt must be 1-D FIR taps or an (n, 6) SOS array")
        b, a = f, np.array([1.0])
        w, h = _sig.freqz(b, a, worN=n, whole=whole, fs=sample_rate)
        if whole:
            w = np.where(w >= sample_rate / 2, w - sample_rate, w)
            order = np.argsort(w)
            w, h = w[order], h[order]
    mag = 20 * np.log10(np.abs(h) + 1e-300)
    ph = np.unwrap(np.angle(h))
    wr = 2 * np.pi * np.asarray(w) / sample_rate
    with np.errstate(all="ignore"):
        if f.ndim == 2:
            gd = -np.gradient(ph, wr)
        else:
            _, gd = _sig.group_delay((b, a), w=wr)
    return FrequencyResponse(np.asarray(w, dtype=np.float64), mag, ph,
                             np.asarray(gd, dtype=np.float64))
