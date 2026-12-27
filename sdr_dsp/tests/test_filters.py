"""Filter tests: our FIR application is verified against scipy.signal.lfilter
(the oracle), and the designed filters actually attenuate what they should.
"""

import numpy as np
from scipy import signal as sig

from sdr_dsp.core import filters
from helpers.signals import tone, noise
from sdr_dsp.core.filters import design_bandpass
import pytest
from sdr_dsp.core.filters import design_highpass
import sdr_dsp as S
from sdr_dsp.stream import StreamingIIR
from sdr_dsp.core import design_lowpass
from sdr_dsp.core import fir_apply
from sdr_dsp.core import fir_apply_centered
from helpers.signals import awgn, level_db


def test_fir_apply_matches_scipy_lfilter_real():
    fs = 1_000_000
    taps = filters.design_lowpass(fs, 50_000, num_taps=48)
    x = np.real(noise(4000, seed=2)).astype(np.float64)
    ours = filters.fir_apply(x, taps)
    ref = sig.lfilter(taps, [1.0], x)
    assert np.allclose(ours, ref, atol=1e-6)


def test_highpass_forced_odd_length():
    fs = 1_000_000
    taps = filters.design_highpass(fs, 100_000, num_taps=50)  # even -> bumped
    assert len(taps) % 2 == 1


def test_design_rejects_bad_cutoff():
    import pytest
    with pytest.raises(ValueError):
        filters.design_lowpass(1_000_000, 600_000)  # above Nyquist


def test_fir_apply_rejects_empty_taps():
    import pytest
    with pytest.raises(ValueError):
        filters.fir_apply(np.ones(10), np.array([]))


def test_fir_apply_taps_longer_than_signal():
    # a long filter on a short signal should not crash, returns signal-length
    import numpy as np
    x = np.ones(20, dtype=np.complex64)
    taps = filters.design_lowpass(1_000_000, 100_000, num_taps=201)
    out = filters.fir_apply(x, taps)
    assert len(out) == len(x)


def test_fir_apply_single_sample():
    import numpy as np
    out = filters.fir_apply(np.array([1 + 0j], dtype=np.complex64),
                            np.array([0.5, 0.5]))
    assert len(out) == 1


FS = 1_000_000.0


@pytest.mark.parametrize("lo,hi", [(0.0, 1e3), (2e3, 1e3), (1e3, FS)])
def test_design_bandpass_rejects_bad_band(lo, hi):
    with pytest.raises(ValueError, match="need 0 <"):
        design_bandpass(FS, lo, hi)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, FS / 2, FS])
def test_design_highpass_rejects_cutoff_outside_nyquist(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        design_highpass(FS, cutoff)


# ---------------------------------------------------------------- filters
def test_notch_removes_only_the_target_frequency_of_complex_iq():
    fs, n = 1e6, 200_000
    x = tone(100e3, fs, n) + tone(-100e3, fs, n, amp=0.5) + tone(160e3, fs, n, amp=0.5)
    y = S.notch(x, fs, 100e3, 2e3)[20_000:]               # past the settling
    assert level_db(y, 100e3, fs) < -40
    assert level_db(y, -100e3, fs) == pytest.approx(20 * np.log10(0.5), abs=0.1)
    assert level_db(y, 160e3, fs) == pytest.approx(20 * np.log10(0.5), abs=0.1)
    assert y.dtype == np.complex64


def test_notch_width_is_the_3db_width():
    fs, n = 1e6, 400_000
    for off in (1e3, -1e3):                                # bw 2 kHz -> +/-1 kHz is -3 dB
        y = S.notch(tone(50e3 + off, fs, n), fs, 50e3, 2e3)[50_000:]
        assert level_db(y, 50e3 + off, fs) == pytest.approx(-3.0, abs=0.3)


def test_notch_on_a_real_signal():
    fs, n = 48e3, 96_000
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 60 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)
    y = S.notch(x, fs, 60.0, 2.0)
    assert y.dtype == np.float64
    tail = y[48_000:]
    assert np.std(tail - 0.3 * np.sin(2 * np.pi * 1000 * t[48_000:])) < 0.01


def test_bandstop_meets_its_specification():
    fs, n = 1e6, 151
    t = S.design_bandstop(fs, 200e3, 300e3, num_taps=n - 1)
    assert len(t) % 2 == 1
    trans = 3.3 * fs / len(t)
    r = S.frequency_response(t, fs, n=4096)
    stop = (r.freqs_hz > 200e3 + trans) & (r.freqs_hz < 300e3 - trans)
    pas = (r.freqs_hz < 200e3 - trans) | (r.freqs_hz > 300e3 + trans)
    assert r.magnitude_db[stop].max() < -50
    assert np.abs(r.magnitude_db[pas]).max() < 0.05


@pytest.mark.parametrize("ftype", ["butter", "cheby1", "cheby2", "ellip", "bessel"])
def test_iir_designs_are_stable_and_meet_their_cutoff(ftype):
    fs = 48e3
    sos = S.design_iir(fs, 3e3, order=6, ftype=ftype, ripple_db=0.5, stop_db=60)
    poles = np.concatenate([np.roots(s[3:]) for s in sos])
    assert np.all(np.abs(poles) < 1)
    r = S.frequency_response(sos, fs, n=8192)
    at = np.interp(3e3, r.freqs_hz, r.magnitude_db)
    want = {"butter": -3.01, "bessel": -3.01, "cheby1": -0.5, "cheby2": -60.0, "ellip": -0.5}
    assert at == pytest.approx(want[ftype], abs=0.1)
    assert np.interp(100.0, r.freqs_hz, r.magnitude_db) > -0.6


def test_iir_band_filters_and_validation():
    sos = S.design_iir(1e6, [100e3, 200e3], order=4, btype="bandpass")
    r = S.frequency_response(sos, 1e6, n=8192)
    assert np.interp(150e3, r.freqs_hz, r.magnitude_db) > -0.1
    assert np.interp(20e3, r.freqs_hz, r.magnitude_db) < -40
    with pytest.raises(ValueError, match="needs 2"):
        S.design_iir(1e6, 100e3, btype="bandstop")
    with pytest.raises(ValueError, match="cutoff_hz"):
        S.design_iir(1e6, 600e3)


def test_iir_apply_is_sosfilt_and_streams_bit_exact():
    rng = np.random.default_rng(1)
    x = awgn(rng, 20_000, 1.0).astype(np.complex64)
    sos = S.design_iir(1.0, 0.1, order=8, ftype="ellip")
    whole = S.iir_apply(x, sos)
    assert whole.dtype == np.complex64
    assert np.allclose(whole, sig.sosfilt(sos, x.astype(np.complex128)), atol=1e-5)
    st = StreamingIIR(sos)
    parts = [st(x[i:i + 1234]) for i in range(0, len(x), 1234)]
    assert np.allclose(np.concatenate(parts), whole, atol=1e-6)
    st.reset()
    assert np.allclose(st(x[:500]), whole[:500], atol=1e-6)


def test_zero_phase_iir_does_not_delay():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(10_000)
    sos = S.design_iir(1.0, 0.05, order=4)
    y = S.iir_apply_zero_phase(x, sos)
    lag = np.argmax(np.correlate(y, x, "full")) - (len(x) - 1)
    assert lag == 0
    assert np.argmax(np.correlate(S.iir_apply(x, sos), x, "full")) - (len(x) - 1) > 3


def test_frequency_response_group_delay_of_a_linear_phase_fir():
    t = S.design_lowpass(1e6, 100e3, num_taps=61)
    r = S.frequency_response(t, 1e6)
    pas = r.freqs_hz < 80e3
    assert np.allclose(r.group_delay_samples[pas], 30.0, atol=1e-6)


# --- mutation audit: filter paths no test reached ---------------------------
def test_frequency_response_of_sos_group_delay_and_complex_taps():
    sos = S.design_iir(1e6, 100e3, order=4)
    r = S.frequency_response(sos, 1e6, n=2048)
    b, a = sig.sos2tf(sos)
    _, gd = sig.group_delay((b, a), w=2 * np.pi * r.freqs_hz / 1e6)
    pas = r.freqs_hz < 80e3
    assert np.allclose(r.group_delay_samples[pas], gd[pas], rtol=0.02, atol=0.05)
    # complex taps (a lowpass shifted to -200 kHz): the full -fs/2..fs/2 axis,
    # with the passband where the shift put it
    lp = S.design_lowpass(1e6, 50e3, num_taps=101)
    ct = lp * np.exp(-2j * np.pi * 200e3 * np.arange(101) / 1e6)
    rc = S.frequency_response(ct, 1e6, n=4096)
    assert rc.freqs_hz.min() < -0.49e6 and np.all(np.diff(rc.freqs_hz) > 0)
    assert abs(rc.freqs_hz[np.argmax(rc.magnitude_db)] + 200e3) < 30e3
    assert np.interp(200e3, rc.freqs_hz, rc.magnitude_db) < -50     # not mirrored


@pytest.mark.parametrize("btype,edges", [("highpass", 100e3), ("bandpass", [100e3, 250e3]),
                                         ("bandstop", [100e3, 250e3])])
def test_butterworth_band_edges_are_at_minus_3_db(btype, edges):
    sos = S.design_iir(1e6, edges, order=5, btype=btype)
    r = S.frequency_response(sos, 1e6, n=16384)
    for e in np.atleast_1d(edges):
        assert np.interp(e, r.freqs_hz, r.magnitude_db) == pytest.approx(-3.01, abs=0.05)


def test_real_notch_has_the_requested_3db_width():
    fs, f0, bw = 48e3, 1000.0, 40.0
    b_notch = S.notch
    n = 480_000
    t = np.arange(n) / fs
    for off in (-bw / 2, bw / 2):
        y = b_notch(np.sin(2 * np.pi * (f0 + off) * t), fs, f0, bw)[96_000:]
        lvl = 20 * np.log10(np.sqrt(2) * np.std(y))
        assert lvl == pytest.approx(-3.0, abs=0.3), off


def test_centered_filter_matches_numpy_same_for_long_signals():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1000)
    taps = rng.standard_normal(31)
    assert np.allclose(S.fir_apply_centered(x, taps), np.convolve(x, taps, "same"))


def test_fir_apply_is_lfilter_and_centered_removes_the_delay():
    x = noise(5000, seed=5)
    t = design_lowpass(1.0, 0.1, num_taps=63)
    ref = sig.lfilter(t, [1.0], x)
    assert np.allclose(fir_apply(x, t), ref, atol=1e-5)
    # centered = the causal output advanced by the group delay (L-1)/2
    c = fir_apply_centered(x, t)
    assert len(c) == len(x) and c.dtype == np.complex64
    assert np.allclose(c[: len(x) - 31], ref[31:], atol=1e-5)
