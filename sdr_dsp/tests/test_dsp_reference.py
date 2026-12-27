"""The spectral estimators and filter designs against SciPy and against
absolute calibration.

psd() is our own Welch; scipy.signal.welch is the oracle for its shape and
density scaling. The filter designs are scipy's firwin, so the tests here
check the delivered responses against their specifications rather than
against scipy itself.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sig

from sdr_dsp.core import (design_bandpass, design_highpass, design_lowpass,
                          fir_apply, fir_apply_centered, psd, spectrogram)


def _noise(n, sigma2=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def test_psd_matches_scipy_welch():
    fs, nfft = 1e6, 256
    x = _noise(nfft * 400, seed=1) + 0.3 * np.exp(2j * np.pi * 123e3 * np.arange(nfft * 400) / fs)
    f, p = psd(x, fs, nfft=nfft, window="hann")
    fw, pw = sig.welch(x, fs, window=sig.get_window("hann", nfft, fftbins=False),
                       nperseg=nfft, noverlap=0, return_onesided=False,
                       detrend=False, scaling="density")
    fw, pw = np.fft.fftshift(fw), np.fft.fftshift(pw)
    assert np.allclose(f, fw)
    assert np.max(np.abs(p - 10 * np.log10(pw))) < 1e-6


@pytest.mark.parametrize("window", ["hann", "hamming", "blackman", "boxcar"])
def test_psd_density_reads_the_true_noise_density(window):
    """White complex noise of variance s2 has density s2 / fs."""
    fs, s2 = 2e6, 0.01
    f, p = psd(_noise(1 << 20, s2, seed=2), fs, nfft=1024, window=window)
    assert np.median(p) == pytest.approx(10 * np.log10(s2 / fs), abs=0.15)


def test_psd_power_integrates_to_the_signal_power():
    fs = 1e6
    x = _noise(1 << 18, 0.5, seed=3) + 0.7 * np.exp(2j * np.pi * 50e3 * np.arange(1 << 18) / fs)
    f, p = psd(x, fs, nfft=512)
    total = np.sum(10 ** (p / 10)) * (fs / 512)
    assert total == pytest.approx(np.mean(np.abs(x) ** 2), rel=0.02)


def test_psd_dbfs_reads_a_full_scale_tone_as_zero():
    fs, nfft = 1e6, 1024
    on_bin = 37 * fs / nfft
    _, p = psd(np.exp(2j * np.pi * on_bin * np.arange(nfft * 8) / fs), fs, nfft=nfft,
               scaling="dbfs")
    assert np.max(p) == pytest.approx(0.0, abs=1e-6)


def test_spectrogram_rows_match_psd_frames():
    fs, nfft = 1e6, 256
    x = _noise(nfft * 16, seed=4)
    _, _, sxx = spectrogram(x, fs, nfft=nfft, overlap=0.0)
    _, p0 = psd(x[:nfft], fs, nfft=nfft)
    assert np.allclose(sxx[0], p0, atol=1e-9)


def _resp_db(taps, fs, freqs):
    _, h = sig.freqz(taps, worN=np.asarray(freqs, dtype=float), fs=fs)
    return 20 * np.log10(np.abs(h) + 1e-300)


def test_lowpass_meets_its_specification():
    """Hamming windowed sinc: unity passband, -6 dB at the cutoff, >= 50 dB
    stopband beyond the transition (3.3 fs / N for Hamming)."""
    fs, fc, n = 1e6, 100e3, 101
    t = design_lowpass(fs, fc, num_taps=n)
    trans = 3.3 * fs / n
    assert np.max(np.abs(_resp_db(t, fs, np.linspace(0, fc - trans, 50)))) < 0.05
    assert _resp_db(t, fs, [fc])[0] == pytest.approx(-6.0, abs=0.1)
    assert np.max(_resp_db(t, fs, np.linspace(fc + trans, fs / 2, 200))) < -50
    assert np.allclose(t, t[::-1])                       # linear phase


def test_highpass_and_bandpass_meet_their_specification():
    fs, n = 1e6, 101
    trans = 3.3 * fs / n
    hp = design_highpass(fs, 200e3, num_taps=n)
    assert np.max(_resp_db(hp, fs, np.linspace(0, 200e3 - trans, 50))) < -50
    assert np.max(np.abs(_resp_db(hp, fs, np.linspace(200e3 + trans, fs / 2, 50)))) < 0.05
    bp = design_bandpass(fs, 100e3, 300e3, num_taps=n)
    assert np.max(np.abs(_resp_db(bp, fs, np.linspace(100e3 + trans, 300e3 - trans, 50)))) < 0.05
    assert np.max(_resp_db(bp, fs, np.linspace(0, 100e3 - trans, 50))) < -50
    assert np.max(_resp_db(bp, fs, np.linspace(300e3 + trans, fs / 2, 50))) < -50


def test_fir_apply_is_lfilter_and_centered_removes_the_delay():
    x = _noise(5000, seed=5)
    t = design_lowpass(1.0, 0.1, num_taps=63)
    ref = sig.lfilter(t, [1.0], x)
    assert np.allclose(fir_apply(x, t), ref, atol=1e-5)
    # centered = the causal output advanced by the group delay (L-1)/2
    c = fir_apply_centered(x, t)
    assert len(c) == len(x)
    assert np.allclose(c[: len(x) - 31], ref[31:], atol=1e-5)
