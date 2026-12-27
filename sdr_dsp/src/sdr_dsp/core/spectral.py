"""Spectral analysis: numpy does the FFT, sdr_dsp owns everything around it.

The FFT itself is standardized and deep -- we use ``numpy.fft`` and do not
reinvent it. What sdr_dsp owns is the radio-useful framing: window application,
power scaling to a proper PSD, frame averaging (Welch-style), spectrogram
assembly, and dB conversion. That surrounding logic is where the practical
correctness lives, and it is the library's own code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from . import _validate as _v


def get_window(window: str | np.ndarray | None, n: int) -> np.ndarray:
    """Window vector of length n by name. sdr_dsp's own small set (hann,
    hamming, blackman, boxcar/rect), matching what psd()/spectrogram() use.
    Public so examples and callers don't reach for the underscore alias.

    Deliberately numpy-based rather than scipy.signal.get_window: these use
    the symmetric np.* windows the spectral functions are calibrated against,
    not scipy's periodic default, so a window pulled from here matches the
    one psd() applies internally.
    """
    if window is None:
        return np.ones(n)
    if not isinstance(window, (str, np.ndarray)):
        window = np.asarray(window, dtype=np.float64)   # a list of weights
    if isinstance(window, np.ndarray):
        if window.ndim != 1 or len(window) != n:
            raise ValueError(f"window array must have length {n} (the frame "
                             f"length), got shape {window.shape}")
        return window
    table = {
        "hann": np.hanning,
        "hanning": np.hanning,
        "hamming": np.hamming,
        "blackman": np.blackman,
        "rect": lambda m: np.ones(m),
        "boxcar": lambda m: np.ones(m),
    }
    if window not in table:
        raise ValueError(f"window must be one of {sorted(table)} or an array, got {window!r}")
    return table[window](n)


# internal callers predate the public name; keep the alias
_get_window = get_window


def psd(
    iq: Any,
    sample_rate: float,
    nfft: int = 1024,
    window: str | np.ndarray | None = "hann",
    center_freq: float = 0.0,
    scaling: str = "density",
    average: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of a complex signal via Welch averaging. OUR code.

    Splits the signal into nfft-length frames, windows each, FFTs (numpy),
    accumulates |X|^2, averages, and scales. Returns (freqs_hz, psd_db).

    scaling:   "density" (default) -> dB relative to 1 (unit^2)/Hz: the
               averaged |FFT|^2 divided by sample_rate * sum(window^2). The
               level of a tone then depends on nfft and sample_rate (it is a
               density), which is right for comparing noise floors and for
               integrating power over a band.
               "dbfs" -> dB relative to full scale PER BIN: divided by
               sum(window)^2, so a full-scale complex tone (|x| = 1, the level
               a HackRF/RTL-SDR int8 sample of +/-127 lands on after /128)
               sitting on a bin reads 0 dBFS, independent of nfft and
               sample_rate. This is what a spectrum display wants. A tone
               between bins reads lower by the window's scalloping loss (up to
               1.4 dB for Hann).
    average:   how the frames combine. "mean" (default): Welch, the
               estimate of the power spectrum. "max": peak hold, the
               highest level each bin reached in any frame (catches bursts
               and hoppers that a mean dilutes). "min": the quietest frame
               per bin (the noise floor under intermittent signals).
               "median": robust to a few loud frames. Only "mean" is an
               unbiased power estimate; max and min of noise sit above and
               below the true density by an amount that grows with the
               number of frames.
    freqs_hz:  frequency axis centered on center_freq, fftshifted (low->high).
    psd_db:    10*log10 of the averaged, scaled power spectrum.

    Raises ValueError if the signal is shorter than one frame (len(iq) < nfft):
    there is no full frame to transform. Pass a smaller nfft, or pad the signal
    yourself if that is what you mean. (An earlier version silently returned a
    flat -200 dB floor here, which made every downstream measurement --
    occupied_bandwidth, snr_db -- confidently wrong on short inputs.)
    """
    _v.positive("sample_rate", sample_rate)
    if scaling not in ("density", "dbfs"):
        raise ValueError(f"scaling must be 'density' or 'dbfs', got {scaling!r}")
    _v.one_of("average", average, ("mean", "max", "min", "median"))
    iq = np.asarray(iq)
    nfft = _v.positive_int("nfft", nfft)
    if len(iq) < nfft:
        raise ValueError(
            f"psd needs at least one full frame: len(iq)={len(iq)} < nfft={nfft}. "
            "Use a smaller nfft or pad the signal.")
    win = _get_window(window, nfft).astype(np.float64)
    win_power = np.sum(win ** 2)  # for power normalization

    nframes = len(iq) // nfft
    if average == "mean":
        acc = np.zeros(nfft, dtype=np.float64)
        for k in range(nframes):
            seg = iq[k * nfft:(k + 1) * nfft]
            spec = np.fft.fftshift(np.fft.fft(seg * win))
            acc += (np.abs(spec) ** 2)
        acc /= nframes
    else:
        frames = np.asarray(iq[: nframes * nfft]).reshape(nframes, nfft) * win
        pw = np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2
        if average == "max":
            acc = pw.max(axis=0)
        elif average == "min":
            acc = pw.min(axis=0)
        else:
            acc = np.median(pw, axis=0)
    if scaling == "density":
        # window power and sample rate -> power per Hz
        acc /= (sample_rate * win_power)
    else:
        # coherent gain of the window -> a full-scale on-bin tone is 1.0
        acc /= float(np.sum(win)) ** 2
    psd_db = 10.0 * np.log10(acc + 1e-20)

    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / sample_rate))
    freqs = freqs + center_freq
    return freqs, psd_db


def spectrogram(
    iq: Any,
    sample_rate: float,
    nfft: int = 1024,
    overlap: float = 0.5,
    window: str | np.ndarray | None = "hann",
    center_freq: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-frequency spectrogram. OUR code (numpy FFT per frame).

    Returns (freqs_hz, times_s, sxx_db) where sxx_db has shape
    (n_frames, nfft): one spectrum row per hop.
    """
    _v.positive("sample_rate", sample_rate)
    iq = np.asarray(iq)
    nfft = _v.positive_int("nfft", nfft)
    if not 0.0 <= overlap < 1.0:
        # overlap=1 would mean a hop of zero samples (it used to be clamped
        # to a hop of 1: one spectrum row per input sample)
        raise ValueError(f"overlap must be in [0, 1), got {overlap!r}")
    win = _get_window(window, nfft).astype(np.float64)
    win_power = np.sum(win ** 2)
    hop = max(1, int(nfft * (1.0 - overlap)))

    rows = []
    times = []
    for start in range(0, len(iq) - nfft + 1, hop):
        seg = iq[start:start + nfft]
        spec = np.fft.fftshift(np.fft.fft(seg * win))
        power = (np.abs(spec) ** 2) / (sample_rate * win_power)
        rows.append(10.0 * np.log10(power + 1e-20))
        times.append((start + nfft / 2) / sample_rate)

    sxx_db = np.array(rows) if rows else np.zeros((0, nfft))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / sample_rate)) + center_freq
    return freqs, np.array(times), sxx_db
