"""LMS and CMA equalizers: they open the eye through multipath, blind (CMA)
and trained (LMS), on each named constellation."""

import sdr_dsp as S
import numpy as np
import pytest
from helpers.signals import awgn


# ------------------------------------------------------------ equalizers
_CH = np.array([0.25, 1.0, 0.4j, -0.15])


def _isi(rng, syms, snr_db):
    y = np.convolve(syms, _CH)[1: 1 + len(syms)]
    return y + awgn(rng, len(y), np.mean(np.abs(y) ** 2) * 10 ** (-snr_db / 10))


def test_lms_equalizer_recovers_qam16_through_multipath():
    rng = np.random.default_rng(12)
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
    rng = np.random.default_rng(13)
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


@pytest.mark.parametrize("name,k,mod,dem", [
    ("bpsk", 1, S.bpsk_modulate, lambda x: S.bpsk_demod(x, normalize_phase=False).bits),
    ("qpsk", 2, S.qpsk_modulate, lambda x: S.qpsk_demod(x).bits),
    ("8psk", 3, S.psk8_modulate, lambda x: S.psk8_demod(x).bits),
])
def test_lms_equalizer_on_each_named_constellation(name, k, mod, dem):
    """Each built-in constellation must be the demod's own (unit power, same
    points), or decision-directed adaptation walks off after training."""
    rng = np.random.default_rng(50)
    bits = rng.integers(0, 2, k * 6000).astype(np.uint8)
    tx = mod(bits)
    rx = _isi(rng, tx, 30.0)
    eq = S.lms_equalize(rx, training=tx[:300], num_taps=11, mu=0.05, constellation=name)
    got = dem(eq.output)
    assert S.bit_error_rate(bits[k * 2000:], got[k * 2000:]).ber == 0.0
    assert np.mean(np.abs(eq.output[-1000:]) ** 2) == pytest.approx(1.0, rel=0.05)


def test_cma_converges_to_the_requested_modulus():
    """cma_equalize drives |output|^2 toward modulus (docstring). QPSK with
    mild ISI: the converged output power sits at the modulus, and the
    dispersion around it is small."""
    rng = np.random.default_rng(5)
    s = (rng.choice([1, -1], 30_000) + 1j * rng.choice([1, -1], 30_000)) / np.sqrt(2)
    rx = np.convolve(s, [1.0, 0.3j, -0.1])[: len(s)]
    for m in (1.0, 2.0):
        y = S.cma_equalize(rx, num_taps=7, mu=2e-3, modulus=m).output[-5000:]
        p = np.abs(y) ** 2
        assert np.mean(p) == pytest.approx(m, rel=0.03), m
        assert np.std(p) < 0.1 * m
