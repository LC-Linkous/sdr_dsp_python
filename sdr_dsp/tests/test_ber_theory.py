"""Every digital demodulator against its closed-form bit error rate.

A demod can pass a noiseless round trip and still be several dB worse than
it should be: a threshold in the wrong place, a detector that ignores most
of the symbol's energy. Only a BER curve against theory shows that. Each
test here measures BER at two Eb/N0 points and requires it to sit inside
the band theory gives for Eb/N0 +/- TOL_DB, i.e. within TOL_DB of the
optimum detector for that scheme.

Bit counts are chosen for >= ~150 errors at each point (statistical spread
~ +/-10 %, well inside the band). The seeds are fixed, so the tests are
deterministic.

The first run of these tests (2026-12-24) found two demods far off theory,
both since fixed:
  * ook_slice's automatic threshold (midpoint of min and max): 4-6 dB off.
  * fsk_demod without band-limiting: ~6 dB off at 14 dB Eb/N0, however much
    it smoothed; channel_bw_hz puts it on theory.
The coherent and differential PSK/QAM demods were on theory from the start.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest
from scipy.special import erfc, i0e
from scipy.stats import ncx2

from sdr_dsp.core import (
    bpsk_demod, dbpsk_demod, dqpsk_demod, fsk_demod, fsk_demod_nlevel,
    nask_slice, ook_envelope, ook_slice, psk8_demod, qam16_demod, qpsk_demod,
)
from sdr_dsp.core.modulate.digital import (bpsk_modulate, fsk_modulate,
                                           ook_modulate, qpsk_modulate)
import sdr_dsp as S

TOL_DB = 0.5


def Q(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2))


def _awgn(rng, s, ebn0_db, bits_per_symbol, es=None):
    """Complex AWGN at the given Eb/N0; es is the mean symbol energy (taken
    from the signal unless given)."""
    es = float(np.mean(np.abs(s) ** 2)) if es is None else es
    n0 = es / (bits_per_symbol * 10 ** (ebn0_db / 10))
    n = len(s)
    return s + np.sqrt(n0 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def _in_band(measured, theory, ebn0_db, tol_db=TOL_DB):
    """measured BER must be between theory at Eb/N0 + tol and at Eb/N0 - tol."""
    best = theory(10 ** ((ebn0_db + tol_db) / 10))
    worst = theory(10 ** ((ebn0_db - tol_db) / 10))
    assert best <= measured <= worst, (
        f"BER {measured:.3e} at {ebn0_db} dB is outside theory's +/-{tol_db} dB "
        f"band [{best:.3e}, {worst:.3e}] (theory {theory(10 ** (ebn0_db / 10)):.3e})")


# --- reference mappers, written from the demods' documented conventions ---
_G8 = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
       (1, 1, 0), (1, 1, 1), (1, 0, 1), (1, 0, 0)]
_GQ = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
_GD = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}


def _psk8(bits):
    t = {v: i for i, v in enumerate(_G8)}
    return np.exp(1j * np.pi / 4 * np.array([t[tuple(x)] for x in bits.reshape(-1, 3)]))


def _qam16(bits):
    b = bits.reshape(-1, 4)
    return np.array([_GQ[(x[0], x[1])] + 1j * _GQ[(x[2], x[3])] for x in b]) / np.sqrt(10)


def _dbpsk(bits):
    return np.exp(1j * np.pi * np.cumsum(np.r_[0, bits]))


def _dqpsk(bits):
    q = [_GD[tuple(x)] for x in bits.reshape(-1, 2)]
    return np.exp(1j * np.pi / 2 * np.cumsum(np.r_[0, q]))


def _dqpsk_theory(g):
    # Gray-coded DQPSK, exact (Proakis): Marcum Q1(a, b) - I0(ab) e^-(a2+b2)/2 / 2
    a = np.sqrt(2 * g * (1 - 1 / np.sqrt(2)))
    b = np.sqrt(2 * g * (1 + 1 / np.sqrt(2)))
    return ncx2.sf(b ** 2, 2, a ** 2) - 0.5 * i0e(a * b) * np.exp(-(a - b) ** 2 / 2)


def _ook_theory(g):
    """Noncoherent OOK, envelope detection, optimum threshold; g is the
    AVERAGE Eb/N0 (on-symbols carry 2 Eb). Exact: Rayleigh vs Rician."""
    g = float(g)
    a = np.sqrt(4 * g)                    # A / sigma for the on-level
    ts = np.linspace(0.05, a, 400)
    pfa = np.exp(-ts ** 2 / 2)
    pmiss = 1 - ncx2.sf(ts ** 2, 2, a ** 2)
    return float(np.min(0.5 * (pfa + pmiss)))


CASES = {
    # name: (bits/symbol, modulate, demodulate -> bits, theory(Eb/N0), points, nbits)
    "bpsk": (1, bpsk_modulate, lambda r: bpsk_demod(r).bits,
             lambda g: Q(np.sqrt(2 * g)), (4.0, 7.0), 200_000),
    "qpsk": (2, qpsk_modulate, lambda r: qpsk_demod(r).bits,
             lambda g: Q(np.sqrt(2 * g)), (4.0, 7.0), 200_000),
    "8psk": (3, _psk8, lambda r: psk8_demod(r).bits,
             lambda g: 2 / 3 * Q(np.sqrt(6 * g) * np.sin(np.pi / 8)), (6.0, 9.0), 150_000),
    "16qam": (4, _qam16, lambda r: qam16_demod(r).bits,
              lambda g: 0.75 * Q(np.sqrt(0.8 * g)), (6.0, 9.0), 160_000),
    "dbpsk": (1, _dbpsk, lambda r: dbpsk_demod(r).bits,
              lambda g: 0.5 * np.exp(-g), (5.0, 8.0), 200_000),
    "dqpsk": (2, _dqpsk, lambda r: dqpsk_demod(r).bits, _dqpsk_theory, (6.0, 9.0), 200_000),
}


@pytest.mark.parametrize("name", list(CASES))
def test_symbol_demod_matches_theory(name):
    k, mod, dem, theory, points, nbits = CASES[name]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    for e in points:
        bits = rng.integers(0, 2, nbits // k * k).astype(np.uint8)
        r = _awgn(rng, np.asarray(mod(bits)), e, k)
        got = dem(r)
        _in_band(float(np.mean(got[: len(bits)] != bits)), theory, e)


def test_ook_matches_noncoherent_theory():
    rng = np.random.default_rng(11)
    for e in (8.0, 11.0):
        bits = rng.integers(0, 2, 200_000).astype(np.uint8)
        # average symbol energy 0.5 (half the symbols are off)
        r = _awgn(rng, ook_modulate(bits, 1), e, 1, es=0.5)
        got = ook_slice(ook_envelope(r))
        _in_band(float(np.mean(got != bits)), _ook_theory, e)


def test_fsk_with_channel_filter_matches_noncoherent_theory():
    """Orthogonal (h = 1) CPFSK at 8 samples/symbol through the discriminator,
    band-limited to Carson's bandwidth. Noncoherent BFSK: exp(-Eb/2N0)/2.
    The discriminator is not the optimum detector, so the band is +/-1 dB."""
    rng = np.random.default_rng(12)
    sps, fs, dev = 8, 8.0, 0.5
    carson = 2 * (dev + 0.5 * fs / sps)
    for e in (9.0, 12.0):
        bits = rng.integers(0, 2, 120_000).astype(np.uint8)
        r = _awgn(rng, fsk_modulate(bits, fs, sps, dev), e, 1, es=float(sps))
        d = fsk_demod(r, fs, smooth_samples=sps, channel_bw_hz=carson)
        got = d[sps // 2::sps][: len(bits)]
        _in_band(float(np.mean(got != bits)), lambda g: 0.5 * np.exp(-g / 2), e,
                 tol_db=1.0)


# (No test pins the unfiltered discriminator's ~6 dB loss: a test that asserts
# the library is BAD would fail the day someone improves it. fsk_demod's
# docstring records the measurement instead.)


def _ser(a, b):
    n = min(len(a), len(b))
    return float(np.mean(a[:n] != b[:n]))


def test_nask_automatic_levels_match_known_levels():
    """4-ASK at one sample per symbol: the automatic (k-means) levels must
    decide as well as the true levels. The old min..max spread placed the
    outer levels on noise peaks."""
    rng = np.random.default_rng(14)
    amps = np.array([0.0, 1.0, 2.0, 3.0])
    sym = rng.integers(0, 4, 100_000)
    s = amps[sym].astype(np.complex64)
    r = _awgn(rng, s, 12.0, 2)
    env = ook_envelope(r)
    auto = _ser(nask_slice(env, 4), sym)
    known = _ser(nask_slice(env, levels=amps), sym)
    assert auto <= 1.1 * known + 1e-3, (auto, known)


def test_nlevel_fsk_automatic_levels_match_known_levels():
    rng = np.random.default_rng(15)
    sps, fs = 8, 8.0
    devs = np.array([-0.75, -0.25, 0.25, 0.75])
    sym = rng.integers(0, 4, 30_000)
    f = np.repeat(devs[sym], sps)
    s = np.exp(2j * np.pi * np.cumsum(f) / fs)
    r = _awgn(rng, s, 14.0, 2, es=float(sps))
    bw = 2 * (0.75 + 0.5 * fs / sps)
    auto = fsk_demod_nlevel(r, fs, 4, smooth_samples=sps, channel_bw_hz=bw)
    known = fsk_demod_nlevel(r, fs, thresholds=devs, smooth_samples=sps, channel_bw_hz=bw)
    a, k = _ser(auto[sps // 2::sps], sym), _ser(known[sps // 2::sps], sym)
    assert a <= 1.1 * k + 1e-3, (a, k)


# --- the whole receive chain -------------------------------------------------
def _fracdelay(x, d):
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * d))


def _chain_ber(mod, dem, k, order, ebn0_db, seed, n_sym=30_000):
    """RRC pulses at 4 sps, a fractional timing offset, a carrier frequency
    and phase offset, AWGN; then matched filter -> Gardner -> Costas ->
    demod at the library defaults. The carrier loop's M-fold phase
    ambiguity and the timing loop's start-up are resolved against the
    known bits (a real link uses a preamble or differential coding)."""
    from sdr_dsp.core import carrier_recovery, fir_apply_centered, symbol_sync
    from sdr_dsp.core.modulate.shaping import rrc_taps
    rng = np.random.default_rng(seed)
    sps = 4
    bits = rng.integers(0, 2, n_sym * k).astype(np.uint8)
    tx = _fracdelay(mod(bits, sps, pulse_shaping=True), 1.37)
    tx = tx * np.exp(1j * (2 * np.pi * 5e-4 * np.arange(len(tx)) + 0.6))
    rx = _awgn(rng, tx, ebn0_db, k, es=float(np.mean(np.abs(tx) ** 2)) * sps)
    syms = symbol_sync(fir_apply_centered(rx, rrc_taps(sps)), sps)
    syms = carrier_recovery(syms, order=order)
    skip, best = 1000, 1.0
    for r in range(order):
        got = dem(syms * np.exp(2j * np.pi * r / order)).bits
        for sh in range(-3, 4):
            a, b = got[(skip + sh) * k:], bits[skip * k:]
            m = min(len(a), len(b)) - 10 * k
            best = min(best, float(np.mean(a[:m] != b[:m])))
    return best


@pytest.mark.parametrize("name,mod,dem,k,order", [
    ("bpsk", bpsk_modulate, bpsk_demod, 1, 2),
    ("qpsk", qpsk_modulate, qpsk_demod, 2, 4),
])
def test_full_receive_chain_is_within_a_db_of_theory(name, mod, dem, k, order):
    """Measured 2026-12-24: 0.2-0.5 dB from theory at the defaults, almost
    all of it the timing loop's jitter at loop_bw 0.01 (0.05 dB at 0.002).
    A 1 dB band leaves room for that and for statistics, and still fails on
    any real defect (a misplaced decision, a loop that does not settle)."""
    for e in (6.0, 8.0):
        ber = _chain_ber(mod, lambda r, d=dem: d(r), k, order, e, seed=int(e))
        _in_band(ber, lambda g: Q(np.sqrt(2 * g)), e, tol_db=1.0)


# ----------------------------------------------------------------- BER
def test_bit_error_rate_finds_shift_and_inversion():
    rng = np.random.default_rng(5)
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


def test_library_modulators_match_the_theory_tests_reference_mappers():
    import test_ber_theory as T
    rng = np.random.default_rng(15)
    b = rng.integers(0, 2, 240).astype(np.uint8)
    assert np.allclose(S.psk8_modulate(b), T._psk8(b), atol=1e-6)
    assert np.allclose(S.qam16_modulate(b), T._qam16(b), atol=1e-6)
    assert np.allclose(S.dbpsk_modulate(b), T._dbpsk(b), atol=1e-6)
    assert np.allclose(S.dqpsk_modulate(b), T._dqpsk(b), atol=1e-6)
