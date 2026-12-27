"""Tests for the modulators.

The defining discipline: each modulator is the inverse of a demod, so the test
is the round-trip -- demod(modulate(x)) recovers x. Analog round-trips are
checked by correlation; digital ones are bit-exact (BER 0). Pulse shaping is
verified by the RRC matched-filter round-trip (root*root = zero-ISI).
"""

import numpy as np
import pytest

from sdr_dsp.core import (
    fm_modulate, am_modulate, ssb_modulate,
    ook_modulate, fsk_modulate, bpsk_modulate, qpsk_modulate,
    rrc_taps, upsample,
    fm_demod, am_demod, ssb_demod, ook_envelope, ook_slice,
    fsk_demod, bpsk_demod,
)
import sdr_dsp as S


def _corr(a, b, trim=200):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return np.corrcoef(a[trim:-trim], b[trim:-trim])[0, 1]


# -- analog round-trips -----------------------------------------------------

def test_fm_roundtrip():
    fs = 1e6
    msg = np.cos(2 * np.pi * 2000 * np.arange(20000) / fs)
    rec = fm_demod(fm_modulate(msg, fs, 75e3), fs, 75e3)
    assert _corr(msg, rec) > 0.99


def test_fm_constant_envelope():
    fs = 1e6
    msg = np.cos(2 * np.pi * 2000 * np.arange(5000) / fs)
    iq = fm_modulate(msg, fs, 75e3)
    assert np.allclose(np.abs(iq), 1.0, atol=1e-5)   # FM is constant-envelope


def test_am_roundtrip():
    fs = 1e6
    msg = np.cos(2 * np.pi * 2000 * np.arange(20000) / fs)
    rec = am_demod(am_modulate(msg, 0.5))
    assert _corr(msg, rec) > 0.99


def test_am_message_in_envelope():
    msg = np.cos(2 * np.pi * 0.01 * np.arange(1000))
    iq = am_modulate(msg, 0.5)
    # the envelope should be 1 + 0.5*msg
    assert np.allclose(np.abs(iq), np.abs(1 + 0.5 * msg), atol=1e-5)


def test_ssb_usb_roundtrip():
    fs = 1e6
    msg = np.cos(2 * np.pi * 2000 * np.arange(20000) / fs)
    rec = ssb_demod(ssb_modulate(msg, "usb"), fs, "usb")
    assert _corr(msg, rec) > 0.95


@pytest.mark.parametrize("n", [8, 9, 4096, 4097])
def test_ssb_modulate_is_the_analytic_signal(n):
    # ssb_modulate builds the analytic signal (message + j*Hilbert(message)),
    # so: a constant message must come back at 1x, not 2x (the DC bin was
    # being doubled along with the positive frequencies); a cosine must come
    # back as exp(j*w*t) -- real part the message, |iq| constant, and the
    # imaginary part the quadrature sine. Even and odd n cover both Nyquist
    # handling branches.
    const = ssb_modulate(np.ones(n), "usb")
    assert np.allclose(const.real, 1.0, atol=1e-5)
    assert np.allclose(const.imag, 0.0, atol=1e-5)

    t = np.arange(n)
    k = max(1, n // 8)                          # whole cycles, below Nyquist
    msg = np.cos(2 * np.pi * k * t / n)
    iq = ssb_modulate(msg, "usb")
    assert np.allclose(iq.real, msg, atol=1e-5)
    assert np.allclose(iq.imag, np.sin(2 * np.pi * k * t / n), atol=1e-5)
    assert np.allclose(np.abs(iq), 1.0, atol=1e-5)
    # lsb is the conjugate: same real part, negated quadrature
    lsb = ssb_modulate(msg, "lsb")
    assert iq.dtype == lsb.dtype == np.complex64
    assert np.allclose(lsb, np.conj(iq), atol=1e-6)


def test_ssb_invalid_sideband():
    with pytest.raises(ValueError):
        ssb_modulate(np.ones(10), "bogus")


# -- digital round-trips (bit-exact) ---------------------------------------

@pytest.fixture
def bits():
    return np.random.default_rng(0).integers(0, 2, 200)


def test_ook_roundtrip(bits):
    sps = 50
    rec = ook_slice(ook_envelope(ook_modulate(bits, sps)))
    rec_bits = rec[::sps][:len(bits)]
    assert np.mean(rec_bits != bits) == 0


def test_fsk_roundtrip(bits):
    fs = 1e6
    sps = 50
    iq = fsk_modulate(bits, fs, sps, 50e3)
    rec = fsk_demod(iq, fs)
    rec_bits = rec[sps // 2::sps][:len(bits)]   # sample mid-symbol
    assert np.mean(rec_bits != bits) == 0


def test_fsk_constant_envelope(bits):
    iq = fsk_modulate(bits, 1e6, 20, 50e3)
    assert np.allclose(np.abs(iq), 1.0, atol=1e-5)


def test_bpsk_roundtrip(bits):
    rec, _ = bpsk_demod(bpsk_modulate(bits, 1))
    assert np.mean(rec[:len(bits)] != bits) == 0


def test_bpsk_convention_matches_demod():
    # +1 must mean bit 1 (the demod's convention)
    iq = bpsk_modulate(np.array([1, 0]), 1)
    assert np.real(iq[0]) > 0 and np.real(iq[1]) < 0


def test_qpsk_refuses_an_odd_bit_count():
    # it used to drop the trailing bit silently -- data the caller thought it sent
    with pytest.raises(ValueError, match="even number of bits"):
        qpsk_modulate(np.array([1, 0, 1]), 1)
    assert len(qpsk_modulate(np.array([1, 0, 1, 1]), 1)) == 2


# -- pulse shaping ----------------------------------------------------------


def test_upsample_inserts_zeros():
    up = upsample(np.array([1, 2, 3], dtype=np.complex64), 4)
    assert len(up) == 12
    assert up[0] == 1 and up[4] == 2 and up[8] == 3
    assert up[1] == 0 and up[2] == 0


def test_pulse_shaped_bpsk_roundtrip(bits):
    # the RRC matched-filter round-trip: root*root = raised cosine, zero ISI
    sps = 8
    iq = bpsk_modulate(bits, sps, pulse_shaping=True)
    taps = rrc_taps(sps)
    matched = np.convolve(iq, taps, mode="same")
    syms = matched[::sps][:len(bits)]
    rec, _ = bpsk_demod(syms)
    assert np.mean(rec[:len(bits)] != bits) == 0


def test_pulse_shaped_is_bandlimited(bits):
    # shaped signal should have less high-frequency energy than rectangular
    sps = 8
    rect = bpsk_modulate(bits, sps, pulse_shaping=False)
    shaped = bpsk_modulate(bits, sps, pulse_shaping=True)
    # high-freq energy = energy above half-Nyquist
    def hf_frac(x):
        s = np.abs(np.fft.fft(x))
        return np.sum(s[len(s)//4:3*len(s)//4]) / np.sum(s)
    assert hf_frac(shaped) < hf_frac(rect)


def test_empty_inputs():
    assert len(fm_modulate(np.zeros(0), 1e6, 1e3)) == 0
    assert len(ook_modulate(np.zeros(0, dtype=int), 10)) == 0
    assert len(ssb_modulate(np.zeros(0))) == 0


def test_rrc_taps_rejects_misordered_or_bad_arguments():
    from sdr_dsp.core import rrc_taps
    with pytest.raises(ValueError, match="sps must be a positive integer"):
        rrc_taps(0.35, 8, 8)          # beta in the sps slot -> used to give NaN taps
    with pytest.raises(ValueError, match="beta"):
        rrc_taps(8, 8, 1.5)
    with pytest.raises(ValueError, match="span_symbols"):
        rrc_taps(8, 0, 0.35)
    assert np.isfinite(rrc_taps(8, 8, 0.35)).all()


# -------------------------------------------------------------- modulators
@pytest.mark.parametrize("name,k,mod,dem", [
    ("psk8", 3, S.psk8_modulate, lambda x: S.psk8_demod(x).bits),
    ("qam16", 4, S.qam16_modulate, lambda x: S.qam16_demod(x).bits),
    ("dbpsk", 1, S.dbpsk_modulate, lambda x: S.dbpsk_demod(x).bits),
    ("dqpsk", 2, S.dqpsk_modulate, lambda x: S.dqpsk_demod(x).bits),
])
def test_new_modulators_invert_their_demods(name, k, mod, dem):
    rng = np.random.default_rng(14)
    b = rng.integers(0, 2, 120 * k).astype(np.uint8)
    for rot in (1.0, np.exp(1j * 1.1)) if name.startswith("d") else (1.0,):
        assert np.array_equal(dem(mod(b) * rot), b)
    if k > 1:                       # a partial symbol is refused
        with pytest.raises(ValueError):
            mod(b[:-1])
    assert np.isclose(np.mean(np.abs(mod(b)) ** 2), 1.0, atol=0.1)
    shaped = mod(b, 8, pulse_shaping=True)
    assert shaped.dtype == np.complex64 and len(shaped) >= 8 * (len(b) // k)


def test_nask_and_nlevel_fsk_round_trip():
    rng = np.random.default_rng(16)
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
    rng = np.random.default_rng(17)
    fs, sps = 1e6, 10
    rb = fs / sps
    b = rng.integers(0, 2, 20_000).astype(np.uint8)
    x = (S.msk_modulate(b, fs, sps) if bt is None
         else S.gfsk_modulate(b, fs, sps, rb / 4, bt=bt))
    assert np.allclose(np.abs(x), 1, atol=1e-5)                 # constant envelope
    assert S.occupied_bandwidth(x, fs, 0.99) / rb == pytest.approx(want, abs=0.02)


def test_gfsk_demodulates():
    rng = np.random.default_rng(17)
    fs, sps, dev = 1e6, 10, 25e3
    b = rng.integers(0, 2, 4000).astype(np.uint8)
    g = S.gfsk_modulate(b, fs, sps, dev, bt=0.5)
    got = S.fsk_demod(g, fs, smooth_samples=sps // 2)[sps // 2::sps][: len(b)]
    assert np.array_equal(got, b)
    taps = S.gaussian_taps(sps, 0.3)
    assert taps.sum() == pytest.approx(1.0) and len(taps) % 2 == 1


def test_msk_is_half_index_cpfsk():
    b = np.random.default_rng(18).integers(0, 2, 200).astype(np.uint8)
    m = S.msk_modulate(b, 8e3, 8)
    assert np.allclose(m, S.fsk_modulate(b, 8e3, 8, 250.0))
    # phase advances exactly +/- pi/2 per symbol
    steps = np.angle(m[15::8] * np.conj(m[7:-8:8]))     # last sample of each symbol
    assert np.allclose(np.abs(steps), np.pi / 2, atol=1e-4)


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
    assert taps.size == sps * span + 1 and np.all(np.isfinite(taps))
    assert np.allclose(taps, taps[::-1]) and np.argmax(taps) == len(taps) // 2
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
    b = np.random.default_rng(40).integers(0, 2, 400).astype(np.uint8)
    for gray in (True, False):
        assert np.array_equal(S.qpsk_demod(S.qpsk_modulate(b, gray=gray), gray=gray).bits, b)
    # both are unit-power QPSK: four points of magnitude 1, one per quadrant
    for gray in (True, False):
        pts = S.qpsk_modulate([0, 0, 0, 1, 1, 0, 1, 1], gray=gray)
        assert np.allclose(np.abs(pts), 1.0, atol=1e-6)
        assert len({(np.sign(p.real), np.sign(p.imag)) for p in pts}) == 4
    # and the two mappings really differ (on the pairs 10 and 11)
    assert not np.allclose(S.qpsk_modulate([1, 1], gray=True), S.qpsk_modulate([1, 1], gray=False))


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


def test_cw_encode_uses_standard_morse_timing():
    from sdr_dsp import cw_encode
    assert cw_encode("E", 1).tolist() == [1]
    assert cw_encode("A", 1).tolist() == [1, 0, 1, 1, 1]          # dit, gap, dah
    assert cw_encode("EE", 1).tolist() == [1, 0, 0, 0, 1]         # character gap 3
    assert cw_encode("E E", 1).tolist() == [1] + [0] * 7 + [1]    # word gap 7
    # PARIS is the 50-unit standard word: 43 units plus the 7-unit word gap
    assert cw_encode("PARIS", 1).size == 43
    assert cw_encode("PARIS PARIS", 1).size == 43 + 7 + 43
    k = cw_encode("A", 4)
    assert k.dtype == np.uint8 and k.tolist() == [1] * 4 + [0] * 4 + [1] * 12


def test_cw_encode_round_trips_every_character_through_cw_decode():
    from sdr_dsp import cw_decode, cw_encode
    from sdr_dsp.core.demod.analog import _MORSE
    chars = "".join(sorted(_MORSE.values()))
    text = " ".join(chars[i:i + 5] for i in range(0, len(chars), 5))
    assert cw_decode(cw_encode(text, 6), 6) == text
    # case and runs of whitespace are normalized
    assert cw_decode(cw_encode("  de  ky4zr\n", 6), 6) == "DE KY4ZR"


def test_cw_encode_rejects_what_it_cannot_send():
    from sdr_dsp import cw_encode
    with pytest.raises(ValueError, match="'#'"):
        cw_encode("KY4ZR #1", 4)
    with pytest.raises(ValueError, match="samples_per_symbol"):
        cw_encode("E", 0)
    with pytest.raises(TypeError, match="text"):
        cw_encode(b"E", 4)
    assert cw_encode("", 4).size == 0 and cw_encode("   ", 4).size == 0
