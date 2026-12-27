"""Demod tests: recover known messages/bits from synthetic signals we built,
so correctness is checked against ground truth we control.
"""

import numpy as np

from sdr_dsp.core import demod
from helpers.signals import fm_signal, ook_burst
import pytest
from sdr_dsp.core import deemphasis


def test_fm_demod_short_input():
    assert len(demod.fm_demod(np.ones(1, dtype=np.complex64))) == 0


def test_ook_recovers_bits_with_noise():
    pattern = [1, 1, 0, 1, 0, 1, 0, 0, 1, 1]
    spb = 200
    iq, bits = ook_burst(pattern, spb, sample_rate=100_000, amp=1.0,
                         noise_sigma=0.1, seed=3)
    env = demod.ook_envelope(iq)
    sliced = demod.ook_slice(env)
    recovered = [1 if sliced[i*spb:(i+1)*spb].mean() > 0.5 else 0
                 for i in range(len(pattern))]
    assert recovered == list(pattern)


def test_ook_slice_custom_threshold():
    env = np.array([0.0, 0.1, 0.9, 1.0])
    out = demod.ook_slice(env, threshold=0.5)
    assert list(out) == [0, 0, 1, 1]


def test_fm_demod_linearity_across_frequencies():
    # the demod must track the message frequency across a RANGE, not just at
    # one lucky point. Sweep several message tones; each must be recovered.
    fs = 200_000
    for msg_hz in (500, 1000, 2500, 5000, 10_000):
        iq, _ = fm_signal(msg_hz, deviation_hz=20_000, sample_rate=fs, n=40_000)
        out = demod.fm_demod(iq, deviation_hz=20_000, sample_rate=fs)
        spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
        freqs = np.fft.rfftfreq(len(out), 1.0 / fs)
        peak = freqs[np.argmax(spec)]
        assert abs(peak - msg_hz) < 100, f"failed at {msg_hz} Hz (got {peak})"


def test_fm_demod_absolute_scale_in_hz():
    # The discriminator's absolute scale, pinned without sample_data: a pure
    # tone at f0 Hz off center IS a constant instantaneous frequency of f0, so
    # fm_demod(..., deviation_hz=D, sample_rate=fs) must read exactly f0/D and
    # the raw form exactly 2*pi*f0/fs rad/sample. The spectral-peak tests above
    # pass with the output inverted or scaled by 2x; this one does not.
    fs, f0, dev = 200_000, 12_500, 75_000
    t = np.arange(20_000) / fs
    iq = np.exp(2j * np.pi * f0 * t).astype(np.complex64)
    scaled = demod.fm_demod(iq, deviation_hz=dev, sample_rate=fs)
    assert np.allclose(scaled[10:-10], f0 / dev, rtol=1e-3)
    raw = demod.fm_demod(iq)
    assert np.allclose(raw[10:-10], 2 * np.pi * f0 / fs, rtol=1e-3)
    # and the sign is the sign of the offset
    neg = demod.fm_demod(np.conj(iq), deviation_hz=dev, sample_rate=fs)
    assert np.allclose(neg[10:-10], -f0 / dev, rtol=1e-3)


def test_fm_demod_rejects_half_specified_scaling():
    # deviation_hz without sample_rate (or vice versa) used to fall through to
    # the raw rad/sample path silently -- audio ~1e5x too quiet, no error
    import pytest
    iq = np.exp(2j * np.pi * 0.01 * np.arange(100)).astype(np.complex64)
    with pytest.raises(ValueError, match="BOTH"):
        demod.fm_demod(iq, deviation_hz=75e3)
    with pytest.raises(ValueError, match="BOTH"):
        demod.fm_demod(iq, sample_rate=200e3)
    with pytest.raises(ValueError):
        demod.fm_demod(iq, deviation_hz=0, sample_rate=200e3)
    # the two documented forms still work
    assert len(demod.fm_demod(iq)) == 99
    assert len(demod.fm_demod(iq, deviation_hz=75e3, sample_rate=200e3)) == 99


def test_empty_input_is_handled_not_crashed():
    # siblings return empty arrays for empty input; these three used to raise
    # a raw numpy "zero-size array" error or return NaN with a RuntimeWarning
    import warnings
    empty = np.zeros(0, dtype=np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env = demod.am_demod(empty)
        assert env.dtype == np.float64 and env.size == 0
        out = demod.ook_slice(np.zeros(0))
        assert out.dtype == np.uint8 and out.size == 0


def test_fm_demod_deviation_scaling():
    # doubling the deviation should double the recovered amplitude (the
    # discriminator output is proportional to instantaneous frequency).
    fs = 200_000
    msg_hz = 1000
    iq1, _ = fm_signal(msg_hz, deviation_hz=10_000, sample_rate=fs, n=40_000)
    iq2, _ = fm_signal(msg_hz, deviation_hz=20_000, sample_rate=fs, n=40_000)
    # demod WITHOUT the deviation normalization to see the raw scaling
    out1 = demod.fm_demod(iq1)
    out2 = demod.fm_demod(iq2)
    amp1 = np.std(out1)
    amp2 = np.std(out2)
    ratio = amp2 / amp1
    assert abs(ratio - 2.0) < 0.2, f"deviation scaling off: ratio {ratio}"


def test_edges_finds_runs():
    bits = np.array([1, 1, 0, 0, 0, 1], dtype=np.uint8)
    _, runs, vals = demod.edges(bits)
    assert list(runs) == [2, 3, 1]
    assert list(vals) == [1, 0, 1]


def test_edges_empty():
    ch, runs, vals = demod.edges(np.array([], dtype=np.uint8))
    assert len(ch) == 0 and len(runs) == 0 and len(vals) == 0


def test_estimate_symbol_rate():
    # known pattern at 100 samples/symbol
    pattern = [1, 0, 1, 1, 0, 0, 0, 1]
    bits = np.repeat(pattern, 100).astype(np.uint8)
    spb, rate = demod.estimate_symbol_rate(bits, 1_000_000)
    assert abs(spb - 100) < 1
    assert abs(rate - 10_000) < 200


def test_slice_to_symbols_recovers_pattern():
    pattern = [1, 0, 1, 1, 0, 0, 0, 1]
    bits = np.repeat(pattern, 100).astype(np.uint8)
    syms = demod.slice_to_symbols(bits, 100)
    assert list(syms) == pattern


def test_ook_full_chain():
    # envelope -> slice -> timing -> symbols, on a synthetic burst
    from helpers.signals import ook_burst
    pattern = [1, 0, 1, 1, 0, 1, 0, 0]
    iq, _ = ook_burst(pattern, 80, sample_rate=2e6, amp=1.0)
    env = demod.ook_envelope(iq)
    bits = demod.ook_slice(env)
    spb, _ = demod.estimate_symbol_rate(bits, 2e6)
    syms = demod.slice_to_symbols(bits, spb)
    assert list(syms) == pattern


def test_estimate_symbol_rate_robust_to_glitches():
    # boundary transients (brief spurious runs at symbol edges) shouldn't
    # collapse the estimate to ~1, which the old min()-based code did. Model
    # them as short 1-2 sample runs inserted at transitions.
    pattern = [1, 0, 1, 1, 0, 0, 0, 1]
    bits = list(np.repeat(pattern, 100).astype(np.uint8))
    # insert a few 1-sample opposite-value glitches AT transitions (index near
    # a boundary), the realistic transient pattern
    for idx in (100, 300, 600):
        bits[idx] ^= 1   # single flipped sample right at a run boundary
    bits = np.array(bits, dtype=np.uint8)
    spb, rate = demod.estimate_symbol_rate(bits, 1_000_000, min_run=3)
    # should stay near 100 (the real symbol), not collapse toward 1
    assert spb > 50, f"estimate collapsed to {spb}"


def test_deemphasis_coefficients_validate():
    from sdr_dsp.core.demod.analog import deemphasis_coefficients
    with pytest.raises(ValueError, match="> 0"):
        deemphasis_coefficients(48_000, tau_us=0)
    with pytest.raises(ValueError, match="Nyquist"):
        deemphasis_coefficients(2_000, tau_us=75.0)      # corner 2122 Hz > 1 kHz
    b, a = deemphasis_coefficients(48_000, 75.0)
    assert len(b) == 2 and len(a) == 2 and a[0] == 1.0


def test_deemphasis_attenuates_highs():
    # de-emphasis is a lowpass: a high-frequency tone should be attenuated
    # more than a low-frequency one.
    fs = 48_000
    n = 10_000
    t = np.arange(n) / fs
    low = np.cos(2 * np.pi * 500 * t)
    high = np.cos(2 * np.pi * 10_000 * t)
    lo_out = deemphasis(low, fs)
    hi_out = deemphasis(high, fs)
    # compare output amplitude (std) -- high should be reduced more
    assert np.std(hi_out) < np.std(lo_out)


def test_deemphasis_length_preserved():
    out = deemphasis(np.ones(500), 48_000)
    assert len(out) == 500


@pytest.mark.parametrize("tau_us,corner_hz", [(75.0, 2122.1), (50.0, 3183.1)])
def test_deemphasis_time_constant_is_pinned(tau_us, corner_hz):
    # The -3 dB corner of the one-pole network is 1/(2*pi*tau): 2122 Hz for the
    # 75 us Americas/Korea standard, 3183 Hz for 50 us elsewhere. The other
    # de-emphasis tests only check "highs are attenuated", which any lowpass
    # -- and either constant -- satisfies. Measure a tone AT the corner: it
    # must come out 3 dB down (+/-0.3 dB), and a tone at the OTHER standard's
    # corner must not.
    from sdr_dsp.core import deemphasis
    fs = 48_000
    t = np.arange(int(fs * 0.5)) / fs

    def gain_db(f_hz):
        x = np.sin(2 * np.pi * f_hz * t)
        y = deemphasis(x, fs, tau_us=tau_us)[len(t) // 2:]       # steady state
        return 20 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(0.5))

    assert gain_db(corner_hz) == pytest.approx(-3.01, abs=0.3)
    assert gain_db(100.0) == pytest.approx(0.0, abs=0.1)       # passband flat
    other = 3183.1 if tau_us == 75.0 else 2122.1
    assert abs(gain_db(other) + 3.01) > 1.0                     # distinguishes the constants
