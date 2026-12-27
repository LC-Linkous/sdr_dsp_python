"""find_bursts and estimate_cfo (core/measure.py)."""

import numpy as np

from sdr_dsp.core import (find_bursts, estimate_cfo)
import pytest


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
    assert find_bursts(np.zeros(0, dtype=np.complex64)) == []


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


EMPTY = np.zeros(0, dtype=np.complex64)


FS = 1_000_000.0


def test_estimate_cfo_empty_is_zero():
    assert estimate_cfo(EMPTY, FS) == 0.0


def test_estimate_cfo_does_not_depend_on_the_tone_phase():
    from sdr_dsp.core import estimate_cfo
    fs = 1e6
    # on a bin of the 8192-point segments, so every segment sees the same
    # phase: a real-part spectrum would vanish at ph = pi/2
    f0 = 100 * fs / 8192
    for ph in (0.0, 1.7, 2.4, -2.4, np.pi / 2):     # pi/2: Re(X) = 0 at the tone
        x = np.exp(1j * (2 * np.pi * f0 * np.arange(65_536) / fs + ph))
        assert estimate_cfo(x, fs) == pytest.approx(f0, abs=fs / 8192)
