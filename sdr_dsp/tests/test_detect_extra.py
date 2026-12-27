"""Tests for correlate/convolve wrappers and the burst/CFO measurements."""

import numpy as np

from sdr_dsp.core import (correlate, convolve, find_bursts, estimate_cfo,
                          matched_filter)


def test_correlate_no_double_conjugation():
    # a complex template correlated against itself peaks at its energy, real.
    rng = np.random.default_rng(0)
    t = (rng.standard_normal(32) + 1j * rng.standard_normal(32))
    c = correlate(t, t, mode="valid")
    # peak magnitude == sum|t|^2 (no double-conjugation destroying it)
    assert abs(np.abs(c)[0] - np.sum(np.abs(t) ** 2)) < 1e-6


def test_convolve_matches_numpy():
    a = np.array([1, 2, 3], dtype=float)
    b = np.array([0, 1, 0.5], dtype=float)
    assert np.allclose(convolve(a, b), np.convolve(a, b))


def test_matched_filter_uses_correlate_correctly():
    # the matched filter and a manual correlate should agree on peak location
    rng = np.random.default_rng(1)
    t = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(
        np.complex64)
    t /= np.linalg.norm(t)
    sig = np.zeros(2000, dtype=np.complex64)
    sig[800:864] = t * 10
    assert abs(int(np.argmax(matched_filter(sig, t))) - 800) <= 2


def test_find_bursts_single():
    sig = np.zeros(10000, dtype=np.complex64)
    sig[3000:5000] = 1.0
    bursts = find_bursts(sig)
    assert len(bursts) == 1
    s, e = bursts[0]
    assert abs(s - 3000) < 50 and abs(e - 5000) < 50


def test_find_bursts_merge_gap():
    sig = np.zeros(10000, dtype=np.complex64)
    sig[1000:2000] = 1.0
    sig[2100:3000] = 1.0     # 100-sample gap
    merged = find_bursts(sig, min_gap=200)
    assert len(merged) == 1   # bridged into one


def test_find_bursts_min_len():
    sig = np.zeros(10000, dtype=np.complex64)
    sig[1000:1005] = 1.0      # tiny blip
    sig[3000:5000] = 1.0      # real burst
    bursts = find_bursts(sig, min_len=100)
    assert len(bursts) == 1   # blip rejected


def test_find_bursts_empty():
    assert find_bursts(np.zeros(100, dtype=np.complex64)) == []


def test_estimate_cfo_finds_offset():
    fs = 1e6
    tone = np.exp(2j * np.pi * 120e3 * np.arange(8192) / fs).astype(np.complex64)
    assert abs(estimate_cfo(tone, fs) - 120e3) < fs / 8192


def test_estimate_cfo_measures_does_not_apply():
    # estimate_cfo returns a number; the signal must be UNCHANGED (no auto-tune)
    fs = 1e6
    tone = np.exp(2j * np.pi * 80e3 * np.arange(4096) / fs).astype(np.complex64)
    before = tone.copy()
    _ = estimate_cfo(tone, fs)
    assert np.array_equal(tone, before)


def test_find_bursts_min_len_is_inclusive():
    # a burst of exactly min_len samples is kept; one shorter is dropped
    env = np.zeros(100, dtype=np.complex64)
    env[10:15] = 1.0                      # 5 samples
    env[50:54] = 1.0                      # 4 samples
    spans = find_bursts(env, threshold=0.5, min_len=5)
    assert [(int(a), int(b)) for a, b in spans] == [(10, 15)]
    assert len(find_bursts(env, threshold=0.5, min_len=4)) == 2


# --- mutation audit 2026-12-24 ----------------------------------------------
def test_find_bursts_spans_touching_the_record_edges():
    """A capture often starts or ends mid-burst: spans run [start, stop) with
    0 and len(iq) as the limits."""
    x = np.zeros(1000, np.complex64)
    x[:100] = 1.0
    x[400:500] = 1.0
    x[900:] = 1.0
    assert find_bursts(x, threshold=0.5) == [(0, 100), (400, 500), (900, 1000)]
    assert find_bursts(np.ones(50, np.complex64), threshold=0.5) == [(0, 50)]


def test_find_bursts_single_sample_spans_at_the_edges():
    x = np.zeros(100, np.complex64)
    x[0] = x[50] = x[-1] = 1.0
    assert find_bursts(x, threshold=0.5) == [(0, 1), (50, 51), (99, 100)]


def test_find_bursts_automatic_threshold_is_halfway_floor_to_peak():
    """threshold=None: floor (1st percentile) + (peak - floor)/2. Floor 0.2,
    peak 1.0 -> 0.6: a plateau at 0.7 is a burst, one at 0.5 is not."""
    env = np.full(2000, 0.2)
    env[100:200] = 1.0
    env[500:600] = 0.7
    env[900:1000] = 0.5
    assert find_bursts(env.astype(np.complex64)) == [(100, 200), (500, 600)]
