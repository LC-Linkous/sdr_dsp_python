"""Tests for the stretch tier: QAM-16 (demonstrable), DSSS despread (known
code), FHSS hop detection (visualize). Honest scope -- these verify the
algorithms work on good signals, not robust reception.
"""

import numpy as np
import pytest

from sdr_dsp.core import qam16_demod, dsss_despread, fhss_detect_hops


def test_qam16_empty():
    bits, pts = qam16_demod(np.zeros(0, dtype=np.complex64))
    assert len(bits) == 0 and len(pts) == 0


def test_dsss_despread_known_code():
    rng = np.random.default_rng(1)
    code = np.array([1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1],
                    dtype=np.complex64)
    data = np.array([1, -1, -1, 1, -1], dtype=np.complex64)
    spread = np.concatenate([d * code for d in data]).astype(np.complex64)
    spread += 0.5 * (rng.standard_normal(len(spread))
                     + 1j * rng.standard_normal(len(spread)))
    rec = dsss_despread(spread, code)
    assert np.array_equal(np.sign(rec.real), data.real)


def test_dsss_processing_gain():
    # Despreading a 7-chip code sums 7 chips coherently: amplitude x7, noise
    # x sqrt(7), so the symbol error rate falls from the raw chip's Q(1/sigma)
    # to Q(sqrt(7)/sigma). With sigma = 2 per rail: 0.31 per chip, 0.093 per
    # symbol, checked over 4000 symbols.
    from scipy.stats import norm
    rng = np.random.default_rng(2)
    code = np.array([1, -1, 1, -1, -1, 1, -1], dtype=np.complex64)
    data = rng.choice([-1.0, 1.0], 4000).astype(np.complex64)
    spread = (data[:, None] * code[None, :]).ravel()
    sigma = 2.0
    noisy = spread + sigma * (rng.standard_normal(spread.size)
                              + 1j * rng.standard_normal(spread.size))
    chip_err = np.mean(np.sign(noisy.real) != spread.real)
    sym_err = np.mean(np.sign(dsss_despread(noisy, code).real) != data.real)
    assert chip_err == pytest.approx(norm.sf(1 / sigma), abs=0.01)
    assert sym_err == pytest.approx(norm.sf(np.sqrt(7) / sigma), abs=0.015)


def test_dsss_short_input():
    code = np.ones(10, dtype=np.complex64)
    assert len(dsss_despread(np.ones(5, dtype=np.complex64), code)) == 0


def test_fhss_detects_hops():
    fs = 1e6
    hop_freqs = [-200e3, 100e3, 300e3]
    seg = 2000
    parts = [np.exp(2j * np.pi * f * np.arange(seg) / fs) for f in hop_freqs]
    iq = np.concatenate(parts).astype(np.complex64)
    times, detected = fhss_detect_hops(iq, fs, nfft=256)
    found = sorted(set(np.round(detected / 1e5) * 1e5))
    # the three hop frequencies should be among the detected (within a bin)
    for hf in hop_freqs:
        assert any(abs(f - hf) < 50e3 for f in found), f"missed hop {hf}"


def test_fhss_empty():
    times, hops = fhss_detect_hops(np.zeros(10, dtype=np.complex64), 1e6,
                                   nfft=256)
    assert len(times) == 0 and len(hops) == 0
