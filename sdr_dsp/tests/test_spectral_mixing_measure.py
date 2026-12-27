"""Spectral, mixing, and measure tests: a known tone lands in the right FFT
bin, frequency shifts move it predictably, and measurements are sane.
"""

import numpy as np
import pytest

from sdr_dsp.core import spectral, mixing, measure
from helpers.signals import tone, noise
from sdr_dsp.core.spectral import spectrogram
from sdr_dsp.core.measure import snr_db
import sdr_dsp as S
from sdr_dsp.core import remove_dc
from helpers.signals import awgn


def test_psd_peak_at_tone_frequency():
    fs = 1_000_000
    x = tone(100_000, fs, 16384)
    freqs, psd_db = spectral.psd(x, fs, nfft=1024)
    peak_freq = freqs[np.argmax(psd_db)]
    assert abs(peak_freq - 100_000) < fs / 1024   # within one bin


def test_psd_center_freq_offset():
    fs = 1_000_000
    x = tone(0, fs, 8192)             # DC tone
    freqs, psd_db = spectral.psd(x, fs, nfft=1024, center_freq=2.4e9)
    peak_freq = freqs[np.argmax(psd_db)]
    assert abs(peak_freq - 2.4e9) < fs / 1024


def test_spectrogram_shape():
    fs = 1_000_000
    x = tone(50_000, fs, 8192)
    freqs, times, sxx = spectral.spectrogram(x, fs, nfft=512, overlap=0.5)
    assert sxx.shape[1] == 512
    assert sxx.shape[0] == len(times)
    assert len(freqs) == 512


def test_frequency_shift_moves_tone():
    fs = 1_000_000
    x = tone(100_000, fs, 8192)
    shifted = mixing.frequency_shift(x, fs, 50_000)   # 100k -> 150k
    freqs, psd_db = spectral.psd(shifted, fs, nfft=1024)
    peak = freqs[np.argmax(psd_db)]
    assert abs(peak - 150_000) < fs / 1024


def test_tune_to_baseband():
    fs = 1_000_000
    x = tone(100_000, fs, 8192)
    based = mixing.tune_to_baseband(x, fs, 100_000)   # 100k -> 0
    freqs, psd_db = spectral.psd(based, fs, nfft=1024)
    peak = freqs[np.argmax(psd_db)]
    assert abs(peak) < fs / 1024


def test_power_dbfs_known():
    # amplitude 0.5 tone -> power 0.25 -> ~ -6 dBFS
    x = tone(1000, 48_000, 1000, amp=0.5)
    assert abs(measure.power_dbfs(x) - (-6.02)) < 0.1


def test_power_dbfs_empty():
    assert measure.power_dbfs(np.array([], dtype=np.complex64)) == float("-inf")


def test_snr_high_for_clean_tone():
    fs = 1_000_000
    x = tone(0, fs, 16384) + 0.001 * noise(16384, seed=4)
    snr = measure.snr_db(x, fs, signal_band_hz=(-20_000, 20_000))
    assert snr > 20      # clean tone -> high SNR


def test_occupied_bandwidth_of_a_tone_and_of_band_limited_noise():
    fs = 1_000_000
    # a tone: the Hann window's main lobe, a few 977 Hz bins
    assert measure.occupied_bandwidth(tone(0, fs, 16384), fs) < 4 * fs / 1024
    # white noise through a 100 kHz lowpass: 99 % of it within +-100 kHz
    from sdr_dsp import design_lowpass, fir_apply
    x = fir_apply(noise(1 << 18, seed=5), design_lowpass(fs, 100e3, num_taps=255))
    assert 185e3 < measure.occupied_bandwidth(x[1000:], fs) < 215e3


def test_mixing_roundtrip_identity():
    # shift up by f then down by f recovers the original within precision
    fs = 1_000_000
    x = tone(100_000, fs, 8192)
    up = mixing.frequency_shift(x, fs, 200_000)
    back = mixing.frequency_shift(up, fs, -200_000)
    assert np.allclose(back, x, atol=1e-5)


def test_psd_rejects_input_shorter_than_one_frame():
    # regression: psd() used to return a flat -200 dB floor when len(iq) < nfft
    # (no full frame, loop broke out, acc stayed zero). Every measurement built
    # on it then reported nonsense with a straight face -- occupied_bandwidth
    # of 100 samples of pure DC came back as 99% of the sample rate, snr_db as
    # -3 dB. Too-short input must be an error, not a silent floor.
    import pytest
    short = tone(1000, 1e6, 100)
    with pytest.raises(ValueError, match="full frame"):
        spectral.psd(short, 1e6, nfft=1024)
    with pytest.raises(ValueError, match="nfft"):
        spectral.psd(short, 1e6, nfft=0)
    with pytest.raises(ValueError):
        measure.occupied_bandwidth(short, 1e6, nfft=1024)
    with pytest.raises(ValueError):
        measure.snr_db(short, 1e6, (-10e3, 10e3), nfft=1024)
    # exactly one frame is fine, and a short record with a matching nfft works
    spectral.psd(tone(1000, 1e6, 1024), 1e6, nfft=1024)
    freqs, p = spectral.psd(short, 1e6, nfft=64)
    assert len(freqs) == 64 and p.max() > -100


def test_spectrogram_time_alignment():
    # a burst that starts partway through should appear in the right time rows,
    # not at the start.
    fs = 1_000_000
    n = 20480
    x = np.zeros(n, dtype=np.complex64)
    start = n // 2
    x[start:start + 4096] = tone(100_000, fs, 4096)   # burst in the 2nd half
    freqs, times, sxx = spectral.spectrogram(x, fs, nfft=512, overlap=0.5)
    # find the row with the most energy; its time should be in the 2nd half
    row_energy = np.sum(10 ** (sxx / 10), axis=1)
    peak_row = int(np.argmax(row_energy))
    peak_time = times[peak_row]
    assert start / fs <= peak_time <= (start + 4096) / fs     # inside the burst


def test_mixing_empty_and_single():
    # edge cases shouldn't crash
    assert len(mixing.frequency_shift(np.array([], dtype=np.complex64), 1e6,
                                      1e3)) == 0
    out = mixing.frequency_shift(np.array([1 + 0j], dtype=np.complex64), 1e6, 1e3)
    assert len(out) == 1


def test_measure_occupied_bandwidth_wider_for_wider_signal():
    # a wider-band signal should report a larger occupied bandwidth
    fs = 1_000_000
    narrow = tone(0, fs, 16384) + 0.01 * noise(16384, seed=10)
    wide = noise(16384, seed=11)        # full-band noise
    bw_narrow = measure.occupied_bandwidth(narrow, fs)
    bw_wide = measure.occupied_bandwidth(wide, fs)
    assert bw_wide > bw_narrow


# ---------------------------------------------------------------------------
# psd(scaling="dbfs")
# ---------------------------------------------------------------------------

def test_psd_dbfs_full_scale_tone_reads_zero_at_any_nfft():
    # a full-scale (|x| = 1) complex tone sitting on a bin is 0 dBFS per bin,
    # whatever nfft and sample_rate are -- the display scale; the default
    # "density" scale is untouched and still depends on both
    fs, n = 1e6, 1024 * 8
    t = np.arange(n) / fs
    x = np.exp(2j * np.pi * (fs / 1024 * 37) * t).astype(np.complex64)
    for nfft in (1024, 4096):
        _, p = spectral.psd(x, fs, nfft=nfft, scaling="dbfs")
        assert p.max() == pytest.approx(0.0, abs=1e-5)
    _, p2 = spectral.psd(x, 2 * fs, nfft=1024, scaling="dbfs")
    assert p2.max() == pytest.approx(0.0, abs=1e-5)
    _, d1 = spectral.psd(x, fs, nfft=1024)
    _, d2 = spectral.psd(x, fs, nfft=1024, scaling="density")
    np.testing.assert_array_equal(d1, d2)
    assert d1.max() != pytest.approx(0.0, abs=1.0)        # density is a density


def test_psd_dbfs_scalloping_and_half_scale():
    fs, n = 1e6, 1024 * 8
    t = np.arange(n) / fs
    half_bin = np.exp(2j * np.pi * (fs / 1024 * 37.5) * t).astype(np.complex64)
    _, p = spectral.psd(half_bin, fs, nfft=1024, scaling="dbfs")
    assert p.max() == pytest.approx(-1.42, abs=0.1)        # Hann scalloping loss
    on_bin = 0.5 * np.exp(2j * np.pi * (fs / 1024 * 37) * t).astype(np.complex64)
    _, p = spectral.psd(on_bin, fs, nfft=1024, scaling="dbfs")
    assert p.max() == pytest.approx(-6.02, abs=0.1)        # half amplitude
    with pytest.raises(ValueError, match="scaling"):
        spectral.psd(on_bin, fs, scaling="watts")


def test_occupied_bandwidth_is_position_independent_and_narrow_for_a_tone():
    # the old implementation integrated outward from 0 Hz: a tone at +100 kHz
    # read 203 kHz, and an FM station tuned off centre read 1.47 MHz
    fs = 1e6
    t = np.arange(400_000) / fs
    tone = np.exp(2j * np.pi * 100e3 * t).astype(np.complex64)
    assert measure.occupied_bandwidth(tone, fs) < 6 * fs / 1024        # a few bins
    rng = np.random.default_rng(0)
    from sdr_dsp.core import fm_modulate, frequency_shift, fir_apply, design_lowpass
    msg = fir_apply(rng.standard_normal(len(t)), design_lowpass(fs, 15e3))
    fm = fm_modulate(msg / np.abs(msg).max(), deviation_hz=75e3, sample_rate=fs)
    at_dc = measure.occupied_bandwidth(fm, fs)
    shifted = measure.occupied_bandwidth(frequency_shift(fm, fs, 300e3), fs)
    assert shifted == pytest.approx(at_dc, rel=0.05)
    assert 50e3 < at_dc < 200e3
    with pytest.raises(ValueError, match="fraction"):
        measure.occupied_bandwidth(tone, fs, fraction=1.5)


FS = 1_000_000.0


def test_spectrogram_nfft_larger_than_input_yields_no_frames():
    f, t, sxx = spectrogram(tone(1e3, FS, 100), FS, nfft=256)
    assert sxx.shape[0] == 0


@pytest.mark.parametrize("band", [(-FS, FS), (2 * FS, 3 * FS)])
def test_snr_db_rejects_band_covering_all_or_none(band):
    with pytest.raises(ValueError, match="signal_band"):
        snr_db(tone(1e3, FS, 4096), FS, band)


# ----------------------------------------------------------- PSD and PLL
def test_psd_hold_modes():
    rng = np.random.default_rng(20)
    fs, nfft = 1e6, 256
    x = awgn(rng, nfft * 200, 1e-3)
    x[nfft * 50: nfft * 51] += tone(200e3, fs, nfft, amp=0.5)      # one-frame burst
    f, mean = S.psd(x, fs, nfft=nfft)
    _, mx = S.psd(x, fs, nfft=nfft, average="max")
    _, mn = S.psd(x, fs, nfft=nfft, average="min")
    _, md = S.psd(x, fs, nfft=nfft, average="median")
    k = np.argmin(np.abs(f - 200e3))
    assert np.all(mx >= mean - 1e-9) and np.all(mn <= mean + 1e-9)
    # the burst is in 1 of 200 frames and >> the noise: the mean dilutes it
    # by 10*log10(200) = 23.0 dB, the peak hold not at all
    assert mx[k] - mean[k] == pytest.approx(10 * np.log10(200), abs=0.2)
    assert abs(md[k] - np.median(md)) < 3                        # the median ignores it
    # a noise bin's power per frame is exponential (mean mu); the min of N
    # is exponential with mean mu/N, median (mu/N)*ln 2. So across bins the
    # median of mean - min is 10*log10(N) - 10*log10(ln 2) = 24.6 dB
    noise_bins = np.abs(f - 200e3) > 20e3
    assert np.median(mean[noise_bins] - mn[noise_bins]) == pytest.approx(
        10 * np.log10(200) - 10 * np.log10(np.log(2)), abs=0.5)


# --- mutation audit: spectrogram axes, squelch timing, small utilities ------
def test_spectrogram_axes_and_hop():
    """Frames start every nfft*(1 - overlap) samples; times[k] is the frame
    centre (start + nfft/2) / fs; freqs carry center_freq."""
    fs, nfft, n = 1e6, 256, 10_000
    x = tone(100e3, fs, n)
    f, t, sxx = S.spectrogram(x, fs, nfft=nfft, overlap=0.5, center_freq=915e6)
    hop = nfft // 2
    assert sxx.shape[0] == (n - nfft) // hop + 1 == len(t)
    assert np.allclose(t, (np.arange(len(t)) * hop + nfft / 2) / fs)
    assert f[np.argmax(sxx[0])] == pytest.approx(915e6 + 100e3, abs=fs / nfft)
    assert f[0] == pytest.approx(915e6 - fs / 2)


def test_remove_dc_empty():
    out = remove_dc(np.array([], dtype=np.complex64))
    assert len(out) == 0


def test_remove_dc_preserves_ac():
    # the AC (non-DC) content should be essentially unchanged
    ac = (0.3 * np.exp(2j * np.pi * 0.05 * np.arange(1000))).astype(np.complex64)
    x = ac + (0.5 + 0.2j)
    out = remove_dc(x)
    assert np.allclose(out, ac, atol=1e-4)


def test_snr_db_is_minus_inf_without_a_signal():
    noise_only = S.snr_db(noise(16384, seed=2), FS, (-1e3, 1e3))
    assert noise_only < -20 or noise_only == float("-inf")
