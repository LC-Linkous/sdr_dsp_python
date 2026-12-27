"""Tests for channelization: single-channel extraction and the polyphase bank.

The headline test is the oracle: the efficient polyphase bank must agree with
the naive single-channel approach (channelize called per channel). Same
discipline as resampler-vs-scipy -- implement the fast version, prove it matches
the obvious one.
"""

import numpy as np
import pytest

from sdr_dsp.core import channelize, channelize_bank
from helpers.signals import tone
import sdr_dsp as S
from helpers.signals import noise


# -- single channel ---------------------------------------------------------

def test_channelize_extracts_offset_channel():
    fs = 2e6
    # a tone at +300 kHz; extract that channel, it should come to baseband
    sig = tone(300e3, fs, 80000)
    ch, rate = channelize(sig, fs, 300e3, 100e3)
    # after tuning to baseband the tone sits near DC -> low instantaneous freq
    inst = np.angle(ch[1:] * np.conj(ch[:-1]))
    assert abs(np.mean(inst)) < 0.1            # near 0 rad/sample (at baseband)


def test_channelize_reduces_rate():
    fs = 2e6
    sig = tone(0, fs, 80000)
    ch, rate = channelize(sig, fs, 0, 100e3)
    assert rate < fs
    assert len(ch) < len(sig)


# -- polyphase bank: channel routing ---------------------------------------

@pytest.mark.parametrize("freq_mhz", [0, 1, 2, 3, -1, -2, -3])
def test_bank_routes_tone_to_correct_channel(freq_mhz):
    fs = 8e6
    N = 8
    sig = tone(freq_mhz * 1e6, fs, 80000)
    chans, rate, freqs = channelize_bank(sig, fs, N)
    power = np.array([np.mean(np.abs(c) ** 2) for c in chans])
    peak = int(np.argmax(power))
    assert abs(freqs[peak] - freq_mhz * 1e6) < 1.0


def test_bank_center_freqs_ascending():
    fs = 8e6
    N = 8
    _, _, freqs = channelize_bank(tone(0, fs, 80000), fs, N)
    assert np.all(np.diff(freqs) > 0)          # low -> high
    assert freqs[N // 2] == pytest.approx(0.0)  # middle channel at DC


def test_bank_rejects_other_channels():
    fs = 8e6
    N = 8
    sig = tone(2e6, fs, 80000)                        # only one channel occupied
    chans, rate, freqs = channelize_bank(sig, fs, N)
    power = np.array([np.mean(np.abs(c) ** 2) for c in chans])
    peak = int(np.argmax(power))
    others = np.delete(power, peak)
    # the occupied channel should dominate by a wide margin
    assert power[peak] > 100 * others.max()


# -- the oracle: bank == naive loop ----------------------------------------


def test_bank_recovers_modulation():
    # the bank's channel output must carry the actual modulation, not just power
    fs = 8e6
    N = 8
    t = np.arange(80000) / fs
    msg = 1 + 0.5 * np.cos(2 * np.pi * 5e3 * t)
    sig = (msg * np.exp(2j * np.pi * 2e6 * t)).astype(np.complex64)
    chans, rate, freqs = channelize_bank(sig, fs, N)
    ch = chans[int(np.argmin(np.abs(freqs - 2e6)))]
    env = np.abs(ch) - np.mean(np.abs(ch))
    sp = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    f = np.fft.rfftfreq(len(env), 1 / rate)
    assert abs(f[np.argmax(sp)] - 5e3) < 200    # recovers the 5 kHz AM tone


# -- options and edges ------------------------------------------------------

def test_oversampled_doubles_rate():
    fs = 8e6
    N = 8
    crit, rate_c, _ = channelize_bank(tone(0, fs, 80000), fs, N, decim=N)
    over, rate_o, _ = channelize_bank(tone(0, fs, 80000), fs, N, decim=N // 2)
    assert rate_o == pytest.approx(2 * rate_c)
    assert over.shape[1] > crit.shape[1]


def test_bank_invalid_decim_raises():
    with pytest.raises(ValueError):
        channelize_bank(tone(0, 8e6, 80000), 8e6, 8, decim=3)   # 3 doesn't divide 8


def test_bank_invalid_nchannels_raises():
    with pytest.raises(ValueError):
        channelize_bank(tone(0, 8e6, 80000), 8e6, 0)


def test_bank_empty_input():
    chans, rate, freqs = channelize_bank(
        np.zeros(0, dtype=np.complex64), 8e6, 8)
    assert chans.shape == (8, 0)


def test_bank_two_channels_simultaneously():
    # two occupied channels both recovered in the one pass
    fs = 8e6
    N = 8
    sig = (tone(2e6, fs, 80000) + tone(-3e6, fs, 80000, amp=0.7))
    chans, rate, freqs = channelize_bank(sig, fs, N)
    power = np.array([np.mean(np.abs(c) ** 2) for c in chans])
    top2 = sorted(np.argsort(power)[-2:])
    got = sorted(freqs[i] for i in top2)
    assert abs(got[0] - (-3e6)) < 1 and abs(got[1] - 2e6) < 1


# ---------------------------------------------------------------------------
# oversampled (decim = N//2) mode is a real polyphase bank, not interpolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_ch", [2, 5])
def test_oversampled_bank_equals_direct_mix_filter_decimate(k_ch):
    # channel k of the oversampled bank must be exactly "mix down by the
    # channel center, lowpass with the prototype, keep every (N/2)-th sample"
    # -- the definition of a channelizer output -- up to a constant phase
    from sdr_dsp.core import design_lowpass, fir_apply, frequency_shift
    fs, N, L = 2e6, 8, 12
    _, _, cf = channelize_bank(np.zeros(N * L * 4, dtype=np.complex64), fs, N)
    x = tone(cf[k_ch] + 37e3, fs, 160_000)
    chans, rate, _ = channelize_bank(x, fs, N, decim=N // 2, taps_per_channel=L)
    assert rate == fs / (N // 2)
    y = chans[k_ch]
    proto = design_lowpass(fs, fs / (2 * N), num_taps=N * L)
    ref = fir_apply(frequency_shift(x, fs, -cf[k_ch]), proto)[N - 1::N // 2][:len(y)]
    yy, rr = y[50:len(ref) - 50], ref[50:len(ref) - 50]
    corr = abs(np.vdot(rr, yy)) / np.sqrt(np.vdot(rr, rr).real * np.vdot(yy, yy).real)
    assert corr > 0.9999
    assert np.mean(np.abs(yy)) == pytest.approx(np.mean(np.abs(rr)), rel=1e-3)


def test_oversampled_bank_carries_the_transition_band_unaliased():
    # A tone 1.3x beyond the critically-sampled channel Nyquist (in the
    # prototype's transition band) FOLDS in the critically-sampled output and
    # reads at its true offset in the oversampled one. Interpolating the
    # critically-sampled output (what this mode used to do) cannot do this:
    # the fold has already happened.
    fs, N = 2e6, 8
    _, _, cf = channelize_bank(np.zeros(2000, dtype=np.complex64), fs, N)
    off = 1.3 * fs / (2 * N)                       # +162.5 kHz
    x = tone(cf[3] + off, fs, 160_000)

    def peak_hz(y, rate):
        y = y[200:]
        spec = np.abs(np.fft.fft(y * np.hanning(len(y))))
        return np.fft.fftfreq(len(y), 1 / rate)[np.argmax(spec)]

    crit, r_crit, _ = channelize_bank(x, fs, N, decim=N)
    over, r_over, _ = channelize_bank(x, fs, N, decim=N // 2)
    assert peak_hz(over[3], r_over) == pytest.approx(off, abs=r_over / 2000)
    folded = peak_hz(crit[3], r_crit)
    assert abs(folded - off) > fs / (2 * N)        # it is NOT at +162.5 kHz
    assert folded == pytest.approx(off - r_crit, abs=r_crit / 2000)   # it is at the fold


def test_oversampled_bank_isolates_neighbours():
    fs, N = 2e6, 8
    _, _, cf = channelize_bank(np.zeros(2000, dtype=np.complex64), fs, N)
    chans, _, _ = channelize_bank(tone(cf[4] + 10e3, fs, 160_000), fs, N, decim=N // 2)
    levels = 20 * np.log10(np.mean(np.abs(chans[:, 200:]), axis=1) + 1e-12)
    assert np.argmax(levels) == 4
    others = np.delete(levels, 4)
    leak = np.round(others - levels[4], 1)
    assert np.all(others < levels[4] - 80), f"neighbour leakage: {leak} dB"


def test_critically_sampled_output_unchanged_by_the_general_path():
    # the D = N path must be the bank it always was: same shape, same routing
    fs, N = 1e6, 4
    x = tone(130e3, fs, 40_000)
    chans, rate, cf = channelize_bank(x, fs, N)
    assert chans.shape == (N, len(x) // N) and rate == fs / N
    assert np.argmax(np.mean(np.abs(chans), axis=1)) == int(np.argmin(np.abs(cf - 130e3)))


# --- mutation audit 2026-12-24: the filter's width, the decimation policy and
# --- the causal bank's gain/phase were not pinned by any test --------------
def test_channelize_passband_and_adjacent_channel_rejection():
    """channel_bw_hz is the full width: +/- bw/2 kept. 201-tap Hamming at
    1 Msps: passband flat to ~bw/2 - 8 kHz, >50 dB down beyond bw/2 + 17 kHz."""
    fs, off, bw, n = 1e6, 200e3, 50e3, 200_000
    for delta, lo, hi in ((0.3 * bw, -0.1, 0.1),          # in band: flat
                          (-0.3 * bw, -0.1, 0.1),
                          (bw / 2 + 20e3, -200, -50),     # adjacent: rejected
                          (-(bw / 2 + 20e3), -200, -50)):
        ch, rate = channelize(tone(off + delta, fs, n), fs, off, bw)
        lvl = 20 * np.log10(np.sqrt(np.mean(np.abs(ch[200:-200]) ** 2)))
        assert lo <= lvl <= hi, (delta, lvl)


def test_channelize_decimation_is_the_largest_keeping_2_5x_bandwidth():
    fs = 2.4e6
    for bw in (12.5e3, 25e3, 200e3, 900e3):
        _, rate = channelize(np.zeros(4096, np.complex64), fs, 0.0, bw)
        d = round(fs / rate)
        assert rate >= 2.5 * bw * (1 - 1e-12)               # comfortably inside
        assert d == 1 or fs / (d + 1) < 2.5 * bw            # and the largest such


@pytest.mark.parametrize("decim", [8, 4, 2])   # 2: the per-frame phase is not +-1
@pytest.mark.parametrize("k_ch", [1, 2, 5])
def test_causal_bank_is_mix_causal_filter_decimate(decim, k_ch):
    """compensate_delay=False, per the docstring's timing table: frame m is
    referenced to input sample m*decim + N - 1, and row k is the input mixed
    down by channel k's centre, causally filtered by the prototype and sampled
    there -- up to the documented constant per-channel phase. Gain must match
    (the ifft's *N and the oversampled bank's per-frame phase were unpinned)."""
    from sdr_dsp.core import design_lowpass, fir_apply, frequency_shift
    fs, N, L = 2e6, 8, 12
    _, _, cf = channelize_bank(np.zeros(N * L * 4, dtype=np.complex64), fs, N)
    x = tone(cf[k_ch] + 37e3, fs, 40_000) + 0.5 * tone(cf[k_ch] - 61e3, fs, 40_000)
    chans, rate, _ = channelize_bank(x, fs, N, decim=decim, taps_per_channel=L,
                                     compensate_delay=False)
    assert rate == fs / decim
    proto = design_lowpass(fs, fs / (2 * N), num_taps=N * L)
    ref = fir_apply(frequency_shift(x, fs, -cf[k_ch]), proto)[N - 1::decim][: chans.shape[1]]
    y = chans[k_ch][20:-20]
    r = ref[20:-20]
    ph = np.vdot(r, y) / np.vdot(r, r)                    # the constant phase
    assert abs(abs(ph) - 1) < 1e-3, abs(ph)               # gain 1
    assert np.max(np.abs(y - ph * r)) < 1e-3 * np.max(np.abs(r))


FS = 1_000_000.0


def test_channelize_bank_always_returns_the_triple():
    # the return_freqs flag that changed the arity is gone (0.3.0)
    iq = tone(50e3, FS, 8192)
    result = channelize_bank(iq, FS, n_channels=4)
    assert len(result) == 3
    channels, new_rate, cf = result
    assert channels.shape[0] == 4 and new_rate == pytest.approx(FS / 4) and len(cf) == 4
    with pytest.raises(TypeError):
        channelize_bank(iq, FS, n_channels=4, return_freqs=False)


def test_channelize_bank_oversampled_short_input_and_shape():
    ones = lambda n: np.ones(n, dtype=np.complex64)   # noqa: E731
    # the causal bank (compensate_delay=False) needs a full block of N samples
    # per frame. Fewer than N: no frame at all, at the oversampled rate
    chans, rate, cf = channelize_bank(ones(3), FS, 4, decim=2, compensate_delay=False)
    assert chans.shape == (4, 0) and rate == pytest.approx(FS / 2) and len(cf) == 4
    # exactly N samples: one frame; N + decim: two
    assert channelize_bank(ones(4), FS, 4, decim=2, compensate_delay=False)[0].shape == (4, 1)
    assert channelize_bank(ones(6), FS, 4, decim=2, compensate_delay=False)[0].shape == (4, 2)
    # the delay-compensated bank (the default) has one frame per `decim`
    # input samples, like decimate: ceil(n / decim)
    chans, rate, cf = channelize_bank(ones(3), FS, 4, decim=2)
    assert chans.shape == (4, 2) and rate == pytest.approx(FS / 2) and len(cf) == 4
    assert channelize_bank(ones(0), FS, 4, decim=2)[0].shape == (4, 0)
    assert channelize_bank(ones(6), FS, 4, decim=2)[0].shape == (4, 3)


def test_channelizer_argument_errors_name_the_argument():
    with pytest.raises(ValueError, match="channel_bw_hz"):
        S.channelize(noise(8192), FS, 0.0, 2 * FS)
    with pytest.raises(ValueError, match="n_channels"):
        S.channelize_bank(noise(8192), FS, 1)
