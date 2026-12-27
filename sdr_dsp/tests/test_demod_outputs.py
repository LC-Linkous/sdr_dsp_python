"""Demod behaviours the mutation audit (2026-12-24) found unpinned.

Each test checks a documented property that a plausible bug would break and
that no earlier test noticed: the AM envelope with the carrier out of phase,
SSB's rejection of the other sideband, the BFO of DSB-SC, BPSK's phase
normalization, the decision points QPSK and QAM return, the DSSS despread
amplitude, and FSK smoothing with a non-zero threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

import sdr_dsp as S
from sdr_dsp.core.demod.analog import ssb_demod
from helpers.signals import tone

FS = 48_000.0


def _t(n, fs=FS):
    return np.arange(n) / fs


def test_am_envelope_ignores_carrier_phase_and_offset():
    """am_demod returns |iq|: the message must come out the same whatever the
    carrier's phase, and with a small residual frequency offset (an envelope
    detector needs no carrier lock -- that is AM's point)."""
    n = 48_000
    msg = 0.5 * np.cos(2 * np.pi * 400 * _t(n))
    for ph, df in ((0.0, 0.0), (1.3, 0.0), (2.9, 37.0)):
        iq = ((1 + msg) * np.exp(1j * (ph + 2 * np.pi * df * _t(n)))).astype(np.complex64)
        out = S.am_demod(iq)
        assert np.allclose(out, msg - msg.mean(), atol=1e-5), (ph, df)
        assert out.dtype == np.float64


def test_ssb_keeps_one_sideband_and_rejects_the_other():
    n = 48_000
    upper = np.exp(2j * np.pi * 1500 * _t(n))
    lower = np.exp(-2j * np.pi * 2500 * _t(n))
    usb = S.ssb_demod((upper + lower).astype(np.complex64), FS, "usb")
    lsb = S.ssb_demod((upper + lower).astype(np.complex64), FS, "lsb")
    assert np.allclose(usb, np.cos(2 * np.pi * 1500 * _t(n)), atol=1e-4)
    assert np.allclose(lsb, np.cos(2 * np.pi * 2500 * _t(n)), atol=1e-4)


def test_dsb_sc_bfo_removes_a_carrier_offset():
    """bfo_hz multiplies by exp(+j 2 pi bfo t): a capture whose suppressed
    carrier sits at +120 Hz is corrected by bfo_hz = -120."""
    n = 48_000
    msg = np.cos(2 * np.pi * 700 * _t(n))
    iq = (msg * np.exp(2j * np.pi * 120 * _t(n))).astype(np.complex64)
    assert np.allclose(S.dsb_sc_demod(iq, FS, bfo_hz=-120.0), msg, atol=1e-4)
    assert not np.allclose(S.dsb_sc_demod(iq, FS), msg, atol=0.1)


@pytest.mark.parametrize("theta", [0.6, -1.2, 1.5])
def test_bpsk_phase_normalization_removes_a_constant_rotation(theta):
    """normalize_phase rotates by -angle(mean(iq^2))/2: any constant offset in
    (-pi/2, pi/2) is removed exactly, so the soft output is +/-1 again."""
    b = np.random.default_rng(1).integers(0, 2, 400).astype(np.uint8)
    r = S.bpsk_demod(S.bpsk_modulate(b) * np.exp(1j * theta))
    assert np.array_equal(r.bits, b)
    assert np.allclose(np.abs(r.soft), 1.0, atol=1e-5)
    off = S.bpsk_demod(S.bpsk_modulate(b) * np.exp(1j * theta), normalize_phase=False)
    assert np.allclose(np.abs(off.soft), abs(np.cos(theta)), atol=1e-5)


def test_qpsk_decisions_are_the_nearest_unit_power_points():
    rng = np.random.default_rng(2)
    s = (rng.standard_normal(500) + 1j * rng.standard_normal(500)).astype(np.complex64)
    d = S.qpsk_demod(s).soft
    want = (np.sign(s.real) + 1j * np.sign(s.imag)) / np.sqrt(2)
    assert np.allclose(d, want, atol=1e-6)


def test_qam16_points_are_the_decided_grid_levels():
    """Returns the chosen points on the {-3,-1,1,3} grid (I first, then Q),
    after scaling to RMS sqrt(10) when normalize=True."""
    rng = np.random.default_rng(3)
    lv = np.array([-3, -1, 1, 3])
    i, q = lv[rng.integers(0, 4, 800)], lv[rng.integers(0, 4, 800)]
    grid = (i + 1j * q).astype(np.complex64)
    noisy = grid + 0.2 * (rng.standard_normal(800) + 1j * rng.standard_normal(800))
    pts = S.qam16_demod(noisy, normalize=False).soft   # P(cross) ~ 2Q(5) per axis
    assert np.array_equal(pts, grid)
    scaled = S.qam16_demod(0.01 * grid).soft                  # normalize=True rescales
    assert np.array_equal(scaled, grid)


def test_dsss_despread_returns_the_data_symbols_at_unit_scale():
    code = np.where(S.lfsr_sequence(31, taps=(5, 3)) == 1, 1.0, -1.0)
    data = np.array([1, -1, -1, 1, 1j, -1j], dtype=np.complex64)
    for spc in (1, 4):
        chips = np.repeat(code, spc)
        tx = np.concatenate([d * chips for d in data]).astype(np.complex64)
        out = S.dsss_despread(tx, code, samples_per_chip=spc)
        assert np.allclose(out, data, atol=1e-6)


def test_fsk_smoothing_keeps_the_frequency_scale_for_a_nonzero_threshold():
    """smooth_samples averages instantaneous frequency (Hz in, Hz out), so an
    explicit threshold_hz still means Hz: tones at +5 and +15 kHz (a 10 kHz
    carrier offset) slice correctly at threshold_hz = 10 kHz."""
    fs, sps = 400e3, 40
    b = np.random.default_rng(4).integers(0, 2, 300).astype(np.uint8)
    iq = S.fsk_modulate(b, fs, sps, 5e3) * np.exp(2j * np.pi * 10e3 * np.arange(300 * sps) / fs)
    for k in (0, sps // 2, sps):
        got = S.fsk_demod(iq.astype(np.complex64), fs, threshold_hz=10e3,
                          smooth_samples=k)[sps // 2::sps][: len(b)]
        assert np.array_equal(got, b), k


@pytest.mark.parametrize("delay", [0, 3, 7, 11])
def test_sample_symbols_samples_the_symbol_centre(delay):
    """Real transitions are ragged: the samples near each boundary flicker.
    Corrupt the outer 3 samples on each side of every 12-sample symbol at
    random; only the middle of each symbol is clean, so sample_symbols must
    find the centre (boundary + sps/2) from the transitions themselves."""
    rng = np.random.default_rng(delay)
    sps, nsym = 12, 400
    sym = rng.integers(0, 2, nsym).astype(np.uint8)
    x = np.repeat(sym, sps)
    off = np.tile(np.arange(sps), nsym)
    edge = (off < 3) | (off >= sps - 3)
    flip = edge & (rng.random(len(x)) < 0.5)
    x = np.where(flip, 1 - x, x).astype(np.uint8)
    x = np.r_[np.zeros(delay, np.uint8), x]
    got = S.sample_symbols(x, sps)
    # the centre phase is (delay + sps/2) mod sps; when that wraps below the
    # delay, the first sample taken lies in the lead-in, before symbol 0
    first = int((delay + sps // 2) % sps < delay)
    assert np.array_equal(got[first:first + nsym - 1], sym[: nsym - 1])


def test_sample_symbols_ignores_transitions_outside_the_active_mask():
    """Junk before a burst whose transitions sit half a symbol off the
    burst's (a neighbour, a decoder idling on noise) outvotes the burst's
    own transitions; with active= only the burst's count. The burst's
    symbol edges are ragged (outer 3 of 12 samples random), so only centre
    sampling decodes it."""
    rng = np.random.default_rng(9)
    sps, nsym = 12, 300
    sym = rng.integers(0, 2, nsym).astype(np.uint8)
    burst = np.repeat(sym, sps)
    off = np.tile(np.arange(sps), nsym)
    ragged = ((off < 3) | (off >= sps - 3)) & (rng.random(len(burst)) < 0.5)
    burst = np.where(ragged, 1 - burst, burst).astype(np.uint8)
    # alternating junk: one transition per symbol, 3000 of them half a symbol
    # off -- more than the burst's ~1000 (its ragged edges add several each)
    junk = np.repeat(np.arange(3001) % 2, sps)[sps // 2: sps // 2 + 3000 * sps].astype(np.uint8)
    x = np.r_[junk, burst]                                     # len(junk) = 3000 * sps
    act = np.r_[np.zeros(len(junk), bool), np.ones(len(burst), bool)]
    k0 = len(junk) // sps                  # the first burst symbol's index in the output
    masked = S.sample_symbols(x, sps, active=act)
    assert np.array_equal(masked[k0:k0 + nsym], sym)
    # control: without the mask the junk wins and the burst is sampled at its edges
    unmasked = S.sample_symbols(x, sps)
    assert np.count_nonzero(unmasked[k0:k0 + nsym] != sym) > 10


EMPTY = np.zeros(0, dtype=np.complex64)


def test_ssb_demod_empty_input_returns_empty_float():
    out = ssb_demod(EMPTY, 1_000_000.0)
    assert out.size == 0 and out.dtype == np.float64


def test_ssb_demod_bfo_shifts_the_recovered_tone():
    # A 2 kHz baseband tone demodulated with a +1 kHz BFO lands at 3 kHz.
    iq = tone(2e3, 1_000_000.0, 16384)
    audio = ssb_demod(iq, 1_000_000.0, sideband="usb", bfo_hz=1e3)
    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    f_peak = np.argmax(spec) * 1_000_000.0 / len(audio)
    assert f_peak == pytest.approx(3e3, abs=1_000_000.0 / len(audio) * 2)
