"""Timing and width conventions that every channel-extracting function shares.

Delay: channelize, channelize_bank, decimate, interpolate and resample_poly
remove their filters' group delay by default (output sample m is input time
m * down / up) and reproduce the causal, real-time result with
compensate_delay=False. The numbers documented in their docstrings are the
ones asserted here.

Width: channel_bw_hz is the FULL width of a channel everywhere it appears.
"""

import numpy as np
import pytest

import sdr_dsp as S
from sdr_dsp.core import capture_health, estimate_fm_cfo

FS = 1_000_000.0
RNG = np.random.default_rng(7)
NOISE = (RNG.standard_normal(5000) + 1j * RNG.standard_normal(5000)).astype(np.complex64)


def _impulse(at=1000, n=4000):
    x = np.zeros(n, np.complex64)
    x[at] = 1
    return x


def _peak(y):
    return int(np.argmax(np.abs(y)))


# ---------------------------------------------------------------------------
# delay
# ---------------------------------------------------------------------------
def test_resamplers_are_delay_compensated_by_default():
    assert _peak(S.decimate(_impulse(), 4)) == 250           # 1000 / 4
    assert _peak(S.interpolate(_impulse(), 3)) == 3000       # 1000 * 3
    assert _peak(S.resample_poly(_impulse(), 3, 4)) == 750   # 1000 * 3 / 4


def test_resamplers_causal_mode_is_the_same_signal_later():
    """compensate_delay=False: later by half_len output samples (decimate),
    half_len input samples (interpolate); same length either way."""
    half_len = 10
    for comp_true, comp_false, lag in (
            (S.decimate(NOISE, 4), S.decimate(NOISE, 4, compensate_delay=False), half_len),
            (S.interpolate(NOISE, 3), S.interpolate(NOISE, 3, compensate_delay=False),
             half_len * 3)):
        assert len(comp_true) == len(comp_false)
        np.testing.assert_allclose(comp_false[lag:], comp_true[:-lag], atol=1e-6)
    assert _peak(S.decimate(_impulse(), 4, compensate_delay=False)) == 250 + half_len
    assert _peak(S.decimate(_impulse(), 4, half_len=6, compensate_delay=False)) == 250 + 6


def test_channelize_is_aligned_with_its_input_by_default():
    y, rate = S.channelize(_impulse(), FS, 0.0, 200e3, decim=2)
    assert rate == FS / 2 and _peak(y) == 500                # 1000 / 2
    # causal: 100 input samples (201-tap channel filter) + 10 output samples
    y, _ = S.channelize(_impulse(), FS, 0.0, 200e3, decim=2, compensate_delay=False)
    assert _peak(y) == (1000 + 100) // 2 + 10


@pytest.mark.parametrize("n_ch, decim, taps", [(8, 8, 12), (8, 4, 12), (16, 8, 6),
                                               (5, 5, 12), (6, 3, 7)])
def test_bank_default_equals_mix_filter_decimate(n_ch, decim, taps):
    """The delay-compensated bank is, row for row, 'mix down by the channel
    centre, filter with the prototype centred, keep every decim-th sample':
    the convention channelize and decimate use."""
    from sdr_dsp.core.filters import design_lowpass, fir_apply_centered
    chans, rate, cf = S.channelize_bank(NOISE, FS, n_ch, decim=decim, taps_per_channel=taps)
    assert rate == FS / decim
    assert chans.shape == (n_ch, -(-len(NOISE) // decim))    # ceil(n / decim)
    proto = design_lowpass(FS, FS / (2 * n_ch), num_taps=n_ch * taps)
    for k in range(n_ch):
        ref = fir_apply_centered(S.frequency_shift(NOISE, FS, -cf[k]), proto)[::decim]
        np.testing.assert_allclose(chans[k], ref, atol=1e-5)


def test_bank_causal_mode_keeps_the_block_convention():
    """compensate_delay=False: frame m is referenced to input sample
    m*decim + N - 1 and lags it by the prototype's group delay."""
    n_ch, taps = 8, 12
    x = _impulse(4000, 8000)
    for decim in (8, 4):
        chans, _, _ = S.channelize_bank(x, FS, n_ch, decim=decim, taps_per_channel=taps,
                                        compensate_delay=False)
        assert chans.shape[1] == (len(x) - n_ch) // decim + 1
        ref_sample = _peak(chans[n_ch // 2]) * decim + n_ch - 1
        assert abs((ref_sample - 4000) - (n_ch * taps - 1) / 2) <= decim / 2
        aligned, _, _ = S.channelize_bank(x, FS, n_ch, decim=decim, taps_per_channel=taps)
        assert abs(_peak(aligned[n_ch // 2]) * decim - 4000) <= decim / 2


def test_fir_pair_causal_versus_centered():
    """fir_apply delays by (len(taps) - 1) / 2; fir_apply_centered does not.
    Documented as two functions rather than a flag."""
    taps = S.design_lowpass(FS, 100e3, num_taps=101)
    assert _peak(S.fir_apply(_impulse(), taps)) == 1000 + 50
    assert _peak(S.fir_apply_centered(_impulse(), taps)) == 1000


# ---------------------------------------------------------------------------
# channel_bw_hz is the full width
# ---------------------------------------------------------------------------
def _tone_in_noise(offset_hz, n=200_000, fs=2e6):
    t = np.arange(n) / fs
    noise = 0.05 * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))
    return (0.5 * np.exp(2j * np.pi * offset_hz * t) + noise).astype(np.complex64)


def test_capture_health_channel_bw_is_the_full_width():
    """A carrier 60 kHz off centre is inside a 200 kHz channel (+/-100 kHz)
    and outside a 100 kHz one (+/-50 kHz)."""
    iq = _tone_in_noise(60e3)
    inside = capture_health(iq, 2e6, channel_bw_hz=200e3)["channel_excess_db"]
    outside = capture_health(iq, 2e6, channel_bw_hz=100e3)["channel_excess_db"]
    assert inside > 10 and outside < 3


def test_estimate_fm_cfo_channel_bw_is_the_full_width():
    """Default 200 kHz (a broadcast FM channel); the rate must exceed twice
    the full width, and the default click trim is 0.75 x the width = 150 kHz."""
    import inspect
    assert inspect.signature(estimate_fm_cfo).parameters["channel_bw_hz"].default == 200e3
    msg = np.sin(2 * np.pi * 1e3 * np.arange(100_000) / 480e3)
    iq = S.frequency_shift(S.fm_modulate(msg, 480e3, 75e3), 480e3, 5e3)
    assert estimate_fm_cfo(iq, 480e3) == pytest.approx(5e3, abs=100)
    assert estimate_fm_cfo(iq, 480e3, channel_bw_hz=300e3) is None      # 480k <= 2 * 300k
    assert estimate_fm_cfo(iq, 400e3) is None                           # 400k <= 2 * 200k
