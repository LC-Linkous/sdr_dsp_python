"""tools/make_synthetic_sample.py: the fixture must match the numbers it states.

The file exists to be a measurement reference, so a wrong level in it is a
wrong reference. These tests measure the generated capture the way a
receiver would and compare against the module's own stated parameters.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from sdr_dsp.core import instantaneous_frequency

TOOL = Path(__file__).resolve().parent.parent / "tools" / "make_synthetic_sample.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_synthetic_sample", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preemphasis_has_unity_gain_at_dc():
    tool = _load()
    y = tool.preemphasize(np.ones(4000), tool.AUDIO_FS)
    assert abs(y[-1] - 1.0) < 1e-9


def test_preemphasis_inverts_the_one_pole_deemphasis():
    tool = _load()
    from scipy.signal import lfilter
    fs = tool.AUDIO_FS
    x = np.random.default_rng(1).standard_normal(5000)
    a = (1.0 / fs) / (75e-6 + 1.0 / fs)
    back = lfilter([a], [1.0, -(1.0 - a)], tool.preemphasize(x, fs))
    assert np.allclose(back, x, atol=1e-9)


def test_pilot_and_deviation_match_the_stated_parameters():
    tool = _load()
    i8, n = tool.make_capture(0.25)
    iq = (i8[0::2].astype(np.float64) + 1j * i8[1::2]) / 128.0
    fs = tool.FS
    f = instantaneous_frequency(iq, sample_rate=fs) - tool.CFO_HZ
    t = np.arange(f.size) / fs
    # amplitude of the 19 kHz component, by projection onto sin/cos
    w = 2 * np.pi * tool.PILOT_HZ * t
    pilot = 2 * np.hypot(np.mean(f * np.sin(w)), np.mean(f * np.cos(w)))
    frac = pilot / tool.DEVIATION
    # broadcast practice is 8-10 %; the stated level (0.09 before peak
    # normalization) must land there, not at the ~30 % an over-attenuated
    # pre-emphasis produced
    assert 0.07 < frac < 0.10, f"pilot at {100 * frac:.1f}% of peak deviation"
    # the peak deviation itself (robust to noise spikes via a percentile)
    peak = np.percentile(np.abs(f), 99.9)
    assert 0.85 * tool.DEVIATION < peak < 1.15 * tool.DEVIATION
