"""The 2026-12-24 additions, each against a measurable property: filters by
their responses, codes by the errors they correct, equalizers and IQ
correction by the BER / image rejection they recover, resamplers by their
error against the analytic signal."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sig

import sdr_dsp as S
from sdr_dsp.stream import StreamingIIR

RNG = np.random.default_rng


def _tone(f, fs, n, a=1.0, ph=0.0):
    return (a * np.exp(1j * (2 * np.pi * f * np.arange(n) / fs + ph))).astype(np.complex64)


def _level_db(x, f, fs):
    """Amplitude (dB) of the component at f, by projection."""
    n = np.arange(len(x))
    return 20 * np.log10(abs(np.mean(x * np.exp(-2j * np.pi * f * n / fs))) + 1e-30)


def _noise(rng, n, s2):
    return np.sqrt(s2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


# ---------------------------------------------------------------- filters
def test_notch_removes_only_the_target_frequency_of_complex_iq():
    fs, n = 1e6, 200_000
    x = _tone(100e3, fs, n) + _tone(-100e3, fs, n, 0.5) + _tone(160e3, fs, n, 0.5)
    y = S.notch(x, fs, 100e3, 2e3)[20_000:]               # past the settling
    assert _level_db(y, 100e3, fs) < -40
    assert _level_db(y, -100e3, fs) == pytest.approx(20 * np.log10(0.5), abs=0.1)
    assert _level_db(y, 160e3, fs) == pytest.approx(20 * np.log10(0.5), abs=0.1)
    assert y.dtype == np.complex64


def test_notch_width_is_the_3db_width():
    fs, n = 1e6, 400_000
    for off in (1e3, -1e3):                                # bw 2 kHz -> +/-1 kHz is -3 dB
        y = S.notch(_tone(50e3 + off, fs, n), fs, 50e3, 2e3)[50_000:]
        assert _level_db(y, 50e3 + off, fs) == pytest.approx(-3.0, abs=0.3)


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
    rng = RNG(1)
    x = _noise(rng, 20_000, 1.0).astype(np.complex64)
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
    rng = RNG(2)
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


# ------------------------------------------------------------ IQ correction
def _qpsk(rng, n):
    return (rng.choice([1, -1], n) + 1j * rng.choice([1, -1], n)) / np.sqrt(2)


def test_known_imbalance_is_inverted_exactly():
    rng = RNG(3)
    s = _qpsk(rng, 5000).astype(np.complex64)
    r = S.core.add_iq_imbalance(s, 1.5, 4.0)
    assert np.allclose(S.correct_iq_imbalance(r, 1.5, 4.0), s, atol=1e-5)


@pytest.mark.parametrize("theta", [0.0, 0.7, 2.1])
@pytest.mark.parametrize("gain_db,phase_deg", [(1.0, 5.0), (3.0, 20.0)])
def test_blind_correction_removes_the_image_at_any_carrier_phase(theta, gain_db, phase_deg):
    """The blind root makes E[y^2] = 0 exactly, so for a proper signal the
    output is c * s for a complex constant c: the image is gone (to the
    noise) and nothing else is distorted. The 3 dB / 20 degree case is large
    enough that an approximate root (w ~ -E[r^2] / 2P, right only to first
    order) leaves a visible image."""
    rng = RNG(4)
    fs, n = 1e6, 200_000
    s = _tone(150e3, fs, n, ph=theta) + 0.3 * _tone(-40e3, fs, n) + 1e-3 * _noise(rng, n, 1.0)
    r = S.core.add_iq_imbalance(s, gain_db, phase_deg)
    y = S.correct_iq_imbalance(r).astype(np.complex128)
    after = _level_db(y, -150e3, fs) - _level_db(y, 150e3, fs)
    assert after < -70, after
    c = np.vdot(s, y) / np.vdot(s, s)                      # best scalar fit y ~ c*s
    resid = np.mean(np.abs(y - c * s) ** 2) / np.mean(np.abs(y) ** 2)
    assert 10 * np.log10(resid) < -55, 10 * np.log10(resid)


def test_iq_correction_edge_cases():
    rng = RNG(41)
    with pytest.raises(ValueError):
        S.correct_iq_imbalance(np.ones(4, np.complex64), gain_db=1.0)
    z = S.correct_iq_imbalance(np.zeros(100, np.complex64))
    assert np.all(z == 0) and np.all(np.isfinite(z))           # no 0/0
    proper = _noise(rng, 50_000, 1.0)                           # nothing to correct
    out = S.correct_iq_imbalance(proper)
    assert np.allclose(out, proper, atol=0.02)


# ----------------------------------------------------------------- BER
def test_bit_error_rate_finds_shift_and_inversion():
    rng = RNG(5)
    b = rng.integers(0, 2, 1000).astype(np.uint8)
    rx = np.r_[1, 0, 1, 1 - b]
    rx[100] ^= 1
    r = S.bit_error_rate(b, rx, max_shift=5, allow_inversion=True)
    assert (r.shift, r.inverted, r.errors, r.bits) == (3, True, 1, 1000)
    assert r.ber == pytest.approx(1e-3)
    assert S.bit_error_rate(b, b).ber == 0.0


def test_ber_theory_is_the_independently_written_formulas():
    """ber_theory and tests/test_ber_theory.py's closed forms were written
    separately; the demods are tested against the latter, so the library's
    curves must agree with them for every scheme."""
    import test_ber_theory as T
    e = np.array([0.0, 3.0, 6.0, 9.0, 12.0])
    g = 10 ** (e / 10)
    for name, (_, _, _, theory, _, _) in T.CASES.items():
        assert np.allclose(S.ber_theory(name, e), theory(g), rtol=1e-9), name
    assert np.allclose(S.ber_theory("ook_noncoherent", e), [T._ook_theory(x) for x in g],
                       rtol=1e-3)
    assert np.allclose(S.ber_theory("fsk_noncoherent", e), 0.5 * np.exp(-g / 2))
    assert np.allclose(S.ber_theory("fsk_coherent", e), T.Q(np.sqrt(g)))


def test_ber_theory_values():
    assert S.ber_theory("bpsk", 9.6) == pytest.approx(1.0e-5, rel=0.05)
    assert S.ber_theory("dbpsk", 0.0) == pytest.approx(0.5 * np.exp(-1))
    assert S.ber_theory("qpsk", [0, 10]).shape == (2,)
    with pytest.raises(ValueError):
        S.ber_theory("64qam", 10)


# --------------------------------------------------------------- squelch
def test_squelch_opens_on_signal_and_closes_on_noise():
    rng = RNG(6)
    n = 60_000
    x = _noise(rng, n, 1e-4)
    x[20_000:40_000] += _tone(1e3, 1e6, 20_000, 0.3)
    r = S.squelch(x, threshold_dbfs=-25, time_constant=200, hang=0)
    assert r.open[22_000:40_000].all()
    assert not r.open[:19_000].any() and not r.open[42_000:].any()
    assert np.all(r.output[~r.open] == 0) and r.output.dtype == np.complex64
    h = S.squelch(x, threshold_dbfs=-25, time_constant=200, hang=5000)
    assert h.open[40_000:44_000].all() and not h.open[47_000:].any()


def test_squelch_hysteresis_stops_chatter():
    rng = RNG(7)
    n = 50_000
    # a signal sitting right at the threshold: power wobbles +/- 1 dB
    amp = 10 ** ((-20 + np.sin(np.arange(n) / 300.0)) / 20)
    x = amp * np.exp(2j * np.pi * rng.random(n))
    flips = lambda m: int(np.count_nonzero(np.diff(m.astype(int))))  # noqa: E731
    assert flips(S.squelch(x, -20, 50, hysteresis_db=0).open) > 20
    assert flips(S.squelch(x, -20, 50, hysteresis_db=3).open) <= 1


# ---------------------------------------------------------------- coding
def test_line_and_differential_codes_round_trip():
    rng = RNG(8)
    b = rng.integers(0, 2, 999).astype(np.uint8)
    for conv in ("ieee", "thomas"):
        chips = S.manchester_encode(b, conv)
        assert len(chips) == 2 * len(b) and np.all(chips[::2] != chips[1::2])
        d = S.manchester_decode(np.r_[0, chips], conv)       # off by one chip
        assert d.offset == 1 and np.array_equal(d.bits, b) and not d.invalid.any()
    assert list(S.manchester_encode([0, 1])) == [1, 0, 0, 1]   # 802.3
    e = S.differential_encode(b)
    assert np.array_equal(S.differential_decode(e), b)
    assert np.array_equal(S.differential_decode(1 - e)[1:], b[1:])  # inversion-proof


def test_hamming_corrects_one_error_per_block():
    rng = RNG(9)
    b = rng.integers(0, 2, 400).astype(np.uint8)
    c = S.hamming74_encode(b)
    pos = rng.integers(0, 7, len(c) // 7) + 7 * np.arange(len(c) // 7)
    c[pos] ^= 1
    r = S.hamming74_decode(c)
    assert np.array_equal(r.bits, b) and r.corrected == 100


# information weight spectrum of the K=7 (171, 133) code: beta_d for the
# free distance 10 and the next terms (Proakis, Digital Communications,
# Table 8.2-1; Odenwalder 1970)
_K7_BETA = {10: 36, 12: 211, 14: 1404, 16: 11633}


def _q(x):
    from scipy.special import erfc
    return 0.5 * erfc(x / np.sqrt(2))


def test_viterbi_soft_decoding_meets_the_union_bound():
    """Soft-decision ML decoding: Pb <= sum_d beta_d Q(sqrt(2 d R Eb/N0)),
    tight at this SNR (1.7e-5 at 4 dB). A decoder that is not maximum
    likelihood, or that throws away the soft information, is far above it
    (hard decisions measure ~4e-3 here)."""
    rng = RNG(10)
    g = 10 ** 0.4
    bound = sum(v * _q(np.sqrt(2 * d * 0.5 * g)) for d, v in _K7_BETA.items())
    b = rng.integers(0, 2, 200_000).astype(np.uint8)
    c = S.conv_encode(b)
    assert len(c) == 2 * (len(b) + 6)
    y = (2.0 * c - 1) + np.sqrt(1.0 / g) * rng.standard_normal(len(c))   # Es=1, Eb=2Es
    errors = int(np.count_nonzero(S.viterbi_decode(y).bits != b))
    # Poisson: expect ~3.5 errors at the bound; 12 or more is p < 1e-3
    assert errors <= 12, (errors, bound * len(b))
    assert np.array_equal(S.viterbi_decode(c).bits, b)       # error-free channel


def test_viterbi_hard_decoding_is_within_its_union_bound():
    from math import comb
    rng = RNG(22)
    g = 10 ** 0.5                                            # 5 dB
    p = float(_q(np.sqrt(2 * 0.5 * g)))                      # code-bit error rate

    def pd(d):
        s = sum(comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range(d // 2 + 1, d + 1))
        return s + (0.5 * comb(d, d // 2) * (p * (1 - p)) ** (d // 2) if d % 2 == 0 else 0)
    bound = sum(v * pd(d) for d, v in _K7_BETA.items())
    b = rng.integers(0, 2, 100_000).astype(np.uint8)
    c = S.conv_encode(b)
    y = (2.0 * c - 1) + np.sqrt(1.0 / g) * rng.standard_normal(len(c))
    hard = float(np.mean(S.viterbi_decode((y > 0).astype(np.uint8)).bits != b))
    assert hard <= bound, (hard, bound)
    assert hard < 0.2 * p                                    # it does correct


def test_802_11_scrambler_sequence_and_scramblers():
    seq = "".join(map(str, S.lfsr_sequence(32)))
    assert seq == "00001110111100101100100100000010"
    assert np.array_equal(S.lfsr_sequence(127), S.lfsr_sequence(254)[127:])
    rng = RNG(11)
    b = rng.integers(0, 2, 500).astype(np.uint8)
    assert np.array_equal(S.whiten(S.whiten(b)), b)
    s = S.scramble(b)
    assert np.array_equal(S.descramble(s), b)
    wrong = S.descramble(s, seed=[1, 0, 1, 0, 1, 0, 1])
    assert np.array_equal(wrong[7:], b[7:])                  # self-synchronizing
    with pytest.raises(ValueError, match="all-zero"):
        S.lfsr_sequence(10, seed=[0] * 7)


# ------------------------------------------------------------ equalizers
_CH = np.array([0.25, 1.0, 0.4j, -0.15])


def _isi(rng, syms, snr_db):
    y = np.convolve(syms, _CH)[1: 1 + len(syms)]
    return y + _noise(rng, len(y), np.mean(np.abs(y) ** 2) * 10 ** (-snr_db / 10))


def test_lms_equalizer_recovers_qam16_through_multipath():
    rng = RNG(12)
    bits = rng.integers(0, 2, 4 * 6000).astype(np.uint8)
    tx = S.qam16_modulate(bits)
    rx = _isi(rng, tx, 25.0)
    raw = S.bit_error_rate(bits[4000:], S.qam16_demod(rx).bits[4000:]).ber
    eq = S.lms_equalize(rx, training=tx[:500], num_taps=11, mu=0.05, constellation="16qam")
    fixed = S.bit_error_rate(bits[4000:], S.qam16_demod(eq.output).bits[4000:]).ber
    # 25 dB SNR: Gray 16-QAM in AWGN is ~1e-8 there, so after convergence
    # the equalized stream should be error-free (residual ISI is far below
    # the noise); the unequalized one is not usable
    assert raw > 0.05 and fixed == 0.0, (raw, fixed)
    assert eq.error[-1000:].mean() < 0.3 * eq.error[:50].mean()


def test_cma_equalizer_opens_a_qpsk_eye_blind():
    rng = RNG(13)
    bits = rng.integers(0, 2, 2 * 20_000).astype(np.uint8)
    tx = S.qpsk_modulate(bits)
    rx = _isi(rng, tx, 25.0) * np.exp(1j * 0.4)
    eq = S.cma_equalize(rx, num_taps=11, mu=2e-3)
    tail = eq.output[-5000:]
    spread = lambda z: np.std(np.abs(z) ** 2)  # noqa: E731
    assert spread(tail) < 0.4 * spread(rx[-5000:] / np.sqrt(np.mean(np.abs(rx) ** 2)))
    # phase-blind: resolve the 4-fold ambiguity, then the bits are right
    best = min(S.bit_error_rate(bits[-10000:], S.qpsk_demod(
        S.carrier_recovery(tail, order=4) * 1j ** k).bits, max_shift=4).ber for k in range(4))
    assert best < 1e-3


# -------------------------------------------------------------- modulators
@pytest.mark.parametrize("name,k,mod,dem", [
    ("psk8", 3, S.psk8_modulate, lambda x: S.psk8_demod(x).bits),
    ("qam16", 4, S.qam16_modulate, lambda x: S.qam16_demod(x).bits),
    ("dbpsk", 1, S.dbpsk_modulate, lambda x: S.dbpsk_demod(x).bits),
    ("dqpsk", 2, S.dqpsk_modulate, lambda x: S.dqpsk_demod(x).bits),
])
def test_new_modulators_invert_their_demods(name, k, mod, dem):
    rng = RNG(14)
    b = rng.integers(0, 2, 120 * k).astype(np.uint8)
    for rot in (1.0, np.exp(1j * 1.1)) if name.startswith("d") else (1.0,):
        assert np.array_equal(dem(mod(b) * rot), b)
    with pytest.raises(ValueError):
        if k > 1:
            mod(b[:-1])
        else:
            raise ValueError
    assert np.isclose(np.mean(np.abs(mod(b)) ** 2), 1.0, atol=0.1)
    shaped = mod(b, 8, pulse_shaping=True)
    assert shaped.dtype == np.complex64 and len(shaped) >= 8 * (len(b) // k)


def test_library_modulators_match_the_theory_tests_reference_mappers():
    import test_ber_theory as T
    rng = RNG(15)
    b = rng.integers(0, 2, 240).astype(np.uint8)
    assert np.allclose(S.psk8_modulate(b), T._psk8(b), atol=1e-6)
    assert np.allclose(S.qam16_modulate(b), T._qam16(b), atol=1e-6)
    assert np.allclose(S.dbpsk_modulate(b), T._dbpsk(b), atol=1e-6)
    assert np.allclose(S.dqpsk_modulate(b), T._dqpsk(b), atol=1e-6)


def test_nask_and_nlevel_fsk_round_trip():
    rng = RNG(16)
    sym = rng.integers(0, 4, 500)
    lv = (0.0, 1 / 3, 2 / 3, 1.0)
    env = S.ook_envelope(S.nask_modulate(sym, 4, lv))
    assert np.array_equal(S.nask_slice(env, levels=lv)[::4], sym)
    devs = (-3e3, -1e3, 1e3, 3e3)
    iq = S.fsk_modulate_nlevel(sym, 64e3, 8, devs)
    got = S.fsk_demod_nlevel(iq, 64e3, thresholds=devs)
    assert np.array_equal(got[4::8][: len(sym)], sym)


@pytest.mark.parametrize("bt,want", [(0.25, 0.86), (0.5, 1.04), (None, 1.20)])
def test_gmsk_99_percent_bandwidth_matches_the_published_table(bt, want):
    """99 % power bandwidth / bit rate of GMSK (h = 0.5), from Murota &
    Hirade, IEEE Trans. Commun. 1981 (also Rappaport, Wireless
    Communications, Table 6.3): BT 0.25 -> 0.86, BT 0.5 -> 1.04, MSK (no
    Gaussian filter) -> 1.20. This checks gaussian_taps' sigma formula and
    the GFSK/MSK phase accumulation against an outside reference."""
    rng = RNG(17)
    fs, sps = 1e6, 10
    rb = fs / sps
    b = rng.integers(0, 2, 20_000).astype(np.uint8)
    x = (S.msk_modulate(b, fs, sps) if bt is None
         else S.gfsk_modulate(b, fs, sps, rb / 4, bt=bt))
    assert np.allclose(np.abs(x), 1, atol=1e-5)                 # constant envelope
    assert S.occupied_bandwidth(x, fs, 0.99) / rb == pytest.approx(want, abs=0.02)


def test_gfsk_demodulates():
    rng = RNG(17)
    fs, sps, dev = 1e6, 10, 25e3
    b = rng.integers(0, 2, 4000).astype(np.uint8)
    g = S.gfsk_modulate(b, fs, sps, dev, bt=0.5)
    got = S.fsk_demod(g, fs, smooth_samples=sps // 2)[sps // 2::sps][: len(b)]
    assert np.array_equal(got, b)
    taps = S.gaussian_taps(sps, 0.3)
    assert taps.sum() == pytest.approx(1.0) and len(taps) % 2 == 1


def test_msk_is_half_index_cpfsk():
    b = RNG(18).integers(0, 2, 200).astype(np.uint8)
    m = S.msk_modulate(b, 8e3, 8)
    assert np.allclose(m, S.fsk_modulate(b, 8e3, 8, 250.0))
    # phase advances exactly +/- pi/2 per symbol
    steps = np.angle(m[15::8] * np.conj(m[7:-8:8]))     # last sample of each symbol
    assert np.allclose(np.abs(steps), np.pi / 2, atol=1e-4)


# ------------------------------------------------------------ resamplers
@pytest.mark.parametrize("ratio", [0.853333, 1.37, 2.048 / 2.4 * 3])
def test_fractional_resampler_against_the_analytic_tone(ratio):
    fs, n, f = 1.0, 20_000, 0.06                       # f < fs/8
    x = _tone(f, fs, n)
    y = S.resample_fractional(x, ratio, antialias=False)
    t = np.arange(len(y)) / ratio
    ref = np.exp(2j * np.pi * f * t)
    core = slice(10, len(y) - 10)
    err_db = 10 * np.log10(np.mean(np.abs(y[core] - ref[core]) ** 2))
    assert err_db < -50, err_db
    assert len(y) == int(np.floor((n - 1) * ratio)) + 1


def test_fractional_decimation_antialiases():
    fs, n = 1.0, 40_000
    x = _tone(0.45, fs, n)                             # above the new Nyquist (0.25)
    y = S.resample_fractional(x, 0.5)
    assert 20 * np.log10(np.sqrt(np.mean(np.abs(y[200:-200]) ** 2))) < -40


def test_cic_decimator_response():
    fs, r, stages = 1.0, 16, 3
    dc = S.cic_decimate(np.ones(4000, np.complex64), r, stages)
    assert np.allclose(dc[10:], 1.0, atol=1e-6)
    null = S.cic_decimate(_tone(fs / r, fs, 64_000), r, stages)        # output-rate alias
    assert 20 * np.log10(np.abs(null[20:]).max() + 1e-30) < -100
    droop = S.cic_decimate(_tone(fs / r / 4, fs, 64_000), r, stages)
    assert 20 * np.log10(np.abs(droop[20:]).mean()) == pytest.approx(-2.7, abs=0.1)
    # identical to the explicit boxcar^N FIR
    x = _noise(RNG(19), 8000, 1.0)
    k = np.ones(r) / r
    kern = np.convolve(np.convolve(k, k), k)
    assert np.allclose(S.cic_decimate(x, r, stages), np.convolve(x, kern)[: len(x)][r - 1::r],
                       atol=1e-5)


# ----------------------------------------------------------- PSD and PLL
def test_psd_hold_modes():
    rng = RNG(20)
    fs, nfft = 1e6, 256
    x = _noise(rng, nfft * 200, 1e-3)
    x[nfft * 50: nfft * 51] += _tone(200e3, fs, nfft, 0.5)      # one-frame burst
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


def test_pll_locks_to_a_tone():
    fs, n = 1e5, 60_000
    rng = RNG(21)
    x = _tone(312.5, fs, n, ph=1.0) + 0.05 * _noise(rng, n, 1.0)
    r = S.pll(x, fs, loop_bw=0.01)
    assert np.mean(r.freq_hz[-10_000:]) == pytest.approx(312.5, abs=0.5)
    assert np.std(np.angle(r.output[-10_000:])) < 0.1


@pytest.mark.parametrize("loop_bw", [0.02, 0.05])
def test_pll_ramp_error_is_the_type_2_loop_theory(loop_bw):
    """A second-order (type 2) loop follows a frequency ramp of R rad/sample^2
    with a standing phase error of R / beta, beta being the integrator gain
    (carrier_recovery's loop-gain formula). Measured to 4 digits on the
    first audit, so a 2 % band catches any change to the loop gains."""
    fs, n = 1e5, 60_000
    t = np.arange(n) / fs
    rate = 500.0                                                  # Hz per second
    x = np.exp(2j * np.pi * (200 * t + 0.5 * rate * t ** 2)).astype(np.complex64)
    r = S.pll(x, fs, loop_bw=loop_bw, initial_hz=200)
    d = 0.707
    th = loop_bw / (d + 1 / (4 * d))
    beta = 4 * th * th / (1 + 2 * d * th + th * th)
    want = 2 * np.pi * rate / fs ** 2 / beta
    assert np.mean(r.error[-5000:]) == pytest.approx(want, rel=0.02)
    assert r.freq_hz[-1] == pytest.approx(200 + rate * t[-1], abs=0.5)


# --- mutation audit: paths of the coders no test exercised ------------------
def test_unterminated_viterbi_decodes_and_counts_corrections():
    rng = RNG(30)
    b = rng.integers(0, 2, 3000).astype(np.uint8)
    c = S.conv_encode(b, terminate=False)
    assert len(c) == 2 * len(b)
    flip = rng.choice(len(c) - 200, 40, replace=False) + 50   # sparse: all correctable
    rx = c.copy()
    rx[flip] ^= 1
    r = S.viterbi_decode(rx, terminated=False)
    # the last ~5 constraint lengths of an unterminated trellis are unprotected;
    # everything before them decodes exactly
    assert np.array_equal(r.bits[:-35], b[:-35])
    assert len(r.bits) == len(b)
    # maximum likelihood on an error-free stream returns EVERY bit, the
    # unprotected tail included (traceback starts from the best end state)
    assert np.array_equal(S.viterbi_decode(c, terminated=False).bits, b)
    t = S.viterbi_decode(np.where(S.conv_encode(b) == 1, 1, 0).astype(np.uint8) ^
                         np.isin(np.arange(2 * len(b) + 12), flip).astype(np.uint8))
    assert np.array_equal(t.bits, b) and t.corrected == len(flip)   # every flip found


def test_manchester_finds_either_chip_offset():
    b = RNG(31).integers(0, 2, 101).astype(np.uint8)
    chips = S.manchester_encode(b)
    for pre, off in ((np.zeros(0, np.uint8), 0), (np.array([1], np.uint8), 1)):
        d = S.manchester_decode(np.r_[pre, chips])
        assert d.offset == off and np.array_equal(d.bits, b)
    bad = chips.copy()
    bad[10] = bad[11]                                       # one pair with no transition
    d = S.manchester_decode(bad, offset=0)
    assert np.flatnonzero(d.invalid).tolist() == [5]


def test_differential_coding_initial_state():
    b = np.array([1, 0, 0, 1, 1], np.uint8)
    assert S.differential_encode(b, initial=1).tolist() == [0, 0, 0, 1, 0]
    enc = S.differential_encode(b, initial=1)
    assert S.differential_decode(enc, initial=1).tolist() == b.tolist()


def test_block_code_lengths_are_validated():
    with pytest.raises(ValueError, match="multiple of 4"):
        S.hamming74_encode(np.ones(5, np.uint8))
    with pytest.raises(ValueError, match="multiple of 7"):
        S.hamming74_decode(np.ones(8, np.uint8))
    assert S.lfsr_sequence(0).size == 0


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


# --- mutation audit: shaping, modulator and resampler paths -----------------
def _rrc_general(t, beta):
    return ((np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta)))
            / (np.pi * t * (1 - (4 * beta * t) ** 2)))


@pytest.mark.parametrize("sps,beta", [(4, 0.25), (8, 0.5), (8, 0.25), (4, 0.35)])
def test_rrc_is_unit_energy_and_root_nyquist(sps, beta):
    """RRC * RRC is a raised cosine, which is zero at every non-zero multiple
    of the symbol period (Nyquist's zero-ISI criterion; ~1e-3 left by the
    finite span). sps/(4*beta) integer puts a tap ON the formula's
    singularity t = 1/(4*beta), handled by the special case."""
    span = 16
    taps = S.rrc_taps(sps, span, beta)
    assert np.sum(taps ** 2) == pytest.approx(1.0)
    rc = np.convolve(taps, taps)
    c = len(rc) // 2
    isi = rc[c + sps::sps][: span - 2]
    assert np.max(np.abs(isi)) < 3e-3 * rc[c], np.max(np.abs(isi)) / rc[c]
    # the special-case value is the limit of the general formula there
    t0 = 1 / (4 * beta)
    if float(t0 * sps).is_integer():
        k = len(taps) // 2 + int(t0 * sps)
        scale = taps[len(taps) // 2] / (1 - beta + 4 * beta / np.pi)
        limit = 0.5 * (_rrc_general(t0 - 1e-6, beta) + _rrc_general(t0 + 1e-6, beta))
        assert taps[k] == pytest.approx(limit * scale, rel=1e-5)


def test_qpsk_binary_mapping_round_trips():
    b = RNG(40).integers(0, 2, 400).astype(np.uint8)
    for gray in (True, False):
        assert np.array_equal(S.qpsk_demod(S.qpsk_modulate(b, gray=gray), gray=gray).bits, b)
    # both are unit-power QPSK: four points of magnitude 1, one per quadrant
    for gray in (True, False):
        pts = S.qpsk_modulate([0, 0, 0, 1, 1, 0, 1, 1], gray=gray)
        assert np.allclose(np.abs(pts), 1.0, atol=1e-6)
        assert len({(np.sign(p.real), np.sign(p.imag)) for p in pts}) == 4
    # and the two mappings really differ (on the pairs 10 and 11)
    assert not np.allclose(S.qpsk_modulate([1, 1], gray=True), S.qpsk_modulate([1, 1], gray=False))


def test_ssb_modulate_is_the_analytic_signal():
    """usb of cos(w t) is exp(+j w t) (amplitude 1: the negative-frequency
    half removed and the positive half doubled); lsb is the conjugate; DC
    passes at 1x."""
    n, fs = 4800, 48e3
    t = np.arange(n) / fs
    m = np.cos(2 * np.pi * 1000 * t) + 0.25
    usb = S.core.ssb_modulate(m, "usb")
    assert np.allclose(usb, np.exp(2j * np.pi * 1000 * t) + 0.25, atol=1e-5)
    assert np.allclose(S.core.ssb_modulate(m, "lsb"), np.conj(usb), atol=1e-6)
    m_odd = m[:-1]                                       # odd length: no Nyquist bin
    assert np.allclose(S.core.ssb_modulate(m_odd, "usb").real, m_odd, atol=1e-5)


def test_fractional_decimation_passes_in_band_content():
    """The anti-alias filter (cutoff 0.45 * ratio) must not touch content well
    inside the new band."""
    x = _tone(0.08, 1.0, 40_000)
    y = S.resample_fractional(x, 0.5)
    assert 20 * np.log10(np.sqrt(np.mean(np.abs(y[200:-200]) ** 2))) == pytest.approx(0, abs=0.05)


# --- mutation audit: spectrogram axes, squelch timing, small utilities ------
def test_spectrogram_axes_and_hop():
    """Frames start every nfft*(1 - overlap) samples; times[k] is the frame
    centre (start + nfft/2) / fs; freqs carry center_freq."""
    fs, nfft, n = 1e6, 256, 10_000
    x = _tone(100e3, fs, n)
    f, t, sxx = S.spectrogram(x, fs, nfft=nfft, overlap=0.5, center_freq=915e6)
    hop = nfft // 2
    assert sxx.shape[0] == (n - nfft) // hop + 1 == len(t)
    assert np.allclose(t, (np.arange(len(t)) * hop + nfft / 2) / fs)
    assert f[np.argmax(sxx[0])] == pytest.approx(915e6 + 100e3, abs=fs / nfft)
    assert f[0] == pytest.approx(915e6 - fs / 2)


def test_squelch_opens_one_time_constant_law_after_a_step():
    """The power smoother is one-pole with time constant tc samples: after a
    step from silence to power P it reads P*(1 - exp(-k/tc)), so a threshold
    at P/2 (-3 dB) is crossed ln(2)*tc samples after the step."""
    tc, n0 = 400, 5000
    x = np.zeros(20_000, np.complex64)
    x[n0:] = 1.0
    r = S.squelch(x, threshold_dbfs=-3.0103, time_constant=tc, hysteresis_db=1.0)
    opened = int(np.argmax(r.open))
    assert opened - n0 == pytest.approx(np.log(2) * tc, abs=2)
    # hang counts samples after the last open one: open stays True for
    # exactly `hang` more samples
    y = np.r_[np.ones(3000), np.zeros(3000)].astype(np.complex64)
    h = S.squelch(y, -10, time_constant=1, hysteresis_db=0.0, hang=250)
    closed_at = int(np.argmax(~h.open[3000:])) + 3000
    raw = S.squelch(y, -10, time_constant=1, hysteresis_db=0.0, hang=0)
    assert closed_at - (int(np.argmax(~raw.open[3000:])) + 3000) == 250


def test_remove_dc_and_to_db_semantics():
    x = (np.exp(np.random.default_rng(0).standard_normal(1000)) + 2j).astype(np.complex64)  # skewed
    assert abs(np.mean(S.remove_dc(x))) < 1e-6                 # the mean, not the median
    # magnitudes: a negative real and a complex value of |x| = 0.5
    want = 20 * np.log10(0.5)
    got = S.to_db(np.array([-0.5 + 0j, 0.5j]), power=False)
    assert got == pytest.approx([want, want], abs=1e-6)
    assert S.to_db(np.array([0.25j]), power=True) == pytest.approx([10 * np.log10(0.25)], abs=1e-6)


@pytest.mark.parametrize("name,k,mod,dem", [
    ("bpsk", 1, S.bpsk_modulate, lambda x: S.bpsk_demod(x, normalize_phase=False).bits),
    ("qpsk", 2, S.qpsk_modulate, lambda x: S.qpsk_demod(x).bits),
    ("8psk", 3, S.psk8_modulate, lambda x: S.psk8_demod(x).bits),
])
def test_lms_equalizer_on_each_named_constellation(name, k, mod, dem):
    """Each built-in constellation must be the demod's own (unit power, same
    points), or decision-directed adaptation walks off after training."""
    rng = RNG(50)
    bits = rng.integers(0, 2, k * 6000).astype(np.uint8)
    tx = mod(bits)
    rx = _isi(rng, tx, 30.0)
    eq = S.lms_equalize(rx, training=tx[:300], num_taps=11, mu=0.05, constellation=name)
    got = dem(eq.output)
    assert S.bit_error_rate(bits[k * 2000:], got[k * 2000:]).ber == 0.0
    assert np.mean(np.abs(eq.output[-1000:]) ** 2) == pytest.approx(1.0, rel=0.05)


def test_gfsk_frequency_pulse_is_centred_on_its_bit():
    """The Gaussian filter is applied centred (its delay removed): a lone 1
    in a run of 0s pushes the instantaneous frequency highest at that bit's
    centre sample."""
    fs, sps = 1e6, 16
    b = np.zeros(21, np.uint8)
    b[10] = 1
    inst = np.diff(np.unwrap(np.angle(S.gfsk_modulate(b, fs, sps, 10e3, bt=0.5))))
    # inst[k] carries the smoothed frequency of nrz sample k + 1; the bit
    # spans samples 160..175, centre 167.5, so the pulse mirrors about it:
    # inst[166 - j] == inst[167 + j]
    j = np.arange(40)
    assert np.allclose(inst[166 - j], inst[167 + j], atol=1e-5)   # float32 floor ~1e-6
