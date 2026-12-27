"""GainModel: auto-gain is not locked to the HackRF.

search_gain (the HackRF wrapper) is covered by test_gain_and_health.py. These
tests cover the abstraction it now delegates to -- GainStage/GainModel and the
generic search_gain_model engine -- and, crucially, prove the SAME engine drives
a NON-HackRF radio: a single-knob (RTL-SDR-like) tuner with no separate level
stage. The SNR-first guarantee (don't bless amplified noise) must hold there
too.
"""

import numpy as np
import pytest

from sdr_dsp.core import (GainStage, fm_pilot_excess_db,
                          hackrf_gain_model, rtlsdr_gain_model,
                          search_gain_model)
from sdr_dsp.core.gain_search import GainModel
from helpers.signals import fm_station

FS = 2_000_000


# ---------------------------------------------------------------------------
# 1. the abstraction
# ---------------------------------------------------------------------------
def test_hackrf_model_structure():
    m = hackrf_gain_model()
    assert {s.name for s in m.frontend} == {"lna", "amp"}
    assert [s.name for s in m.level] == ["vga"]
    assert m.level_stage().name == "vga"            # separate level knob


def test_hackrf_model_without_amp_drops_the_amp_stage():
    m = hackrf_gain_model(use_amp=False)
    assert {s.name for s in m.frontend} == {"lna"}


def test_rtlsdr_model_is_single_knob_no_level_stage():
    m = rtlsdr_gain_model()
    assert [s.name for s in m.frontend] == ["gain"]
    assert m.level == ()                            # no separate level stage
    assert m.level_stage().name == "gain"          # one knob does both


def test_gainstage_validates():
    with pytest.raises(ValueError):
        GainStage("x", (0, 1), "bogus")            # bad role
    with pytest.raises(ValueError):
        GainStage("x", (), "frontend")             # no steps


def test_amp_db_weight_used_for_tiebreak():
    m = hackrf_gain_model()
    amp = m.by_name("amp")
    assert amp.db(True) == 14.0 and amp.db(False) == 0.0


# ---------------------------------------------------------------------------
# 2. a NON-HackRF radio: one pre-ADC gain knob (RTL-SDR-like)
# ---------------------------------------------------------------------------
class MockTuner:
    """A single pre-ADC gain: signal and antenna noise scale with gain, while a
    fixed downstream (quantization) floor does not -- so SNR rises with gain
    until the antenna noise dominates, and too much gain clips. One knob sets
    both SNR and level, exactly the case the HackRF's separate VGA avoids."""

    def __init__(self, antenna_counts, ant_noise=0.02, floor=0.6, seed=3):
        self.ant = float(antenna_counts)
        self.an = float(ant_noise)
        self.floor = float(floor)
        rng = np.random.default_rng(seed)
        n = int(FS * 0.06)
        self._clean = fm_station(FS, n)
        self._noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)
                       ) / np.sqrt(2)
        self._floor = (rng.standard_normal(n) + 1j * rng.standard_normal(n)
                       ) / np.sqrt(2)

    def probe(self, gain):
        g = 10 ** (gain / 20)
        iq = (self.ant * g * self._clean + self.an * g * self._noise
              + self.floor * self._floor) / 128.0
        lim = 127 / 128
        return (np.clip(iq.real, -1.0, lim)
                + 1j * np.clip(iq.imag, -1.0, lim)).astype(np.complex64)


def _quality(iq):
    return fm_pilot_excess_db(iq, FS, nfft=8192)


def _rtl_probe(radio):
    return lambda s: radio.probe(s["gain"])


def test_single_knob_auto_gain_converges():
    r = search_gain_model(_rtl_probe(MockTuner(1.0)), rtlsdr_gain_model(),
                          quality=_quality)
    assert r["status"] == "ok", r
    assert 45 <= r["counts"] <= 110, r
    assert r["quality_db"] is not None and r["quality_db"] > 6, r
    # chosen gain is a legal step of the model
    assert r["settings"]["gain"] in rtlsdr_gain_model().by_name("gain").steps


def test_single_knob_dead_antenna_is_not_ok():
    """The SNR-first guarantee on a second radio: level may fill the window
    with amplified noise, but the search must NOT bless it."""
    r = search_gain_model(_rtl_probe(MockTuner(0.0)), rtlsdr_gain_model(),
                          quality=_quality)
    assert r["status"] == "too_weak", r
    assert r["quality_db"] is None or r["quality_db"] < 6


def test_single_knob_weak_antenna_reports_too_weak():
    r = search_gain_model(_rtl_probe(MockTuner(0.05)), rtlsdr_gain_model(),
                          quality=_quality)
    assert r["status"] == "too_weak", r


def test_single_knob_overload_reports_clipping():
    r = search_gain_model(_rtl_probe(MockTuner(400.0)), rtlsdr_gain_model(),
                          quality=_quality)
    assert r["status"] == "clipping", r


def test_single_knob_probes_stay_on_grid():
    steps = set(rtlsdr_gain_model().by_name("gain").steps)
    r = search_gain_model(_rtl_probe(MockTuner(1.0)), rtlsdr_gain_model(),
                          quality=_quality)
    for s, _c in r["probes"]:
        assert s["gain"] in steps


# -- walk on a non-uniform grid, and honest reporting (second audit) ---------

def test_level_walk_does_not_stall_on_a_non_uniform_grid():
    # The R820T grid is 0.5 dB near the bottom and ~4 dB elsewhere. A step
    # sized from the GLOBAL minimum gap snapped back onto the current value
    # and the walk probed 3.7 dB thirteen times before giving up, although
    # 7.7 dB was in the window.
    from sdr_dsp.core import search_gain_model, rtlsdr_gain_model

    def probe(s):
        return (np.ones(2000) * (40 * 10 ** ((s["gain"] - 3.7) / 20)) / 128).astype(np.complex64)

    r = search_gain_model(probe, rtlsdr_gain_model(),
                          quality=lambda iq: 10.0 if abs(iq[0]) * 128 < 45 else 5.0)
    assert r["status"] == "ok" and r["settings"]["gain"] == 7.7
    probed = [s["gain"] for s, _ in r["probes"]]
    assert probed.count(3.7) <= 2


def test_reported_counts_belong_to_reported_settings():
    # adjacent steps straddle the window: the walk alternates and runs out of
    # budget. It must report the best probe it TOOK -- settings and counts
    # from the same probe -- not the last counts against the next, untried
    # settings (which claimed 112 counts, "clipping", for vga=20 that reads 44)
    from sdr_dsp.core import search_gain

    def probe(lna, vga, amp):
        return (np.ones(2000) * ((44 if vga <= 20 else 112) / 128)).astype(np.complex64)

    r = search_gain(probe)
    assert (r["vga"], r["counts"], r["status"]) == (20, 44.0, "too_weak")
    assert (r["lna"], r["vga"], r["amp"], r["counts"]) in r["probes"]


def test_gain_model_validation_and_lookup():
    with pytest.raises(ValueError, match="at least one stage"):
        GainModel([])
    model = GainModel([GainStage("vga", (0, 2, 4), "level")])
    with pytest.raises(KeyError):
        model.by_name("lna")
    # no frontend stages: the grid is the single empty combination
    assert list(model.frontend_grid()) == [{}]
    assert model.frontend_db({}) == 0.0


def _const_probe(counts_fn):
    """A probe returning a real-valued record whose peak is counts_fn(settings)
    ADC counts (full scale 128), so the search's level logic can be steered."""
    def probe(settings):
        c = float(counts_fn(settings))
        return np.full(256, c / 128.0, dtype=np.complex64)
    return probe


def test_search_gain_skips_frontend_combos_quality_declines_to_score():
    from sdr_dsp.core.gain_search import hackrf_gain_model, search_gain_model
    model = hackrf_gain_model()
    r = search_gain_model(_const_probe(lambda s: 60.0), model,
                          quality=lambda iq: None)
    # every combo was scored "unknown": no front-end chosen by quality, and
    # the result reports that rather than inventing a score
    assert r["quality_db"] is None
    assert r["status"] == "ok"


def test_search_gain_dead_antenna_exhausts_frontend_then_reports_too_weak():
    from sdr_dsp.core.gain_search import hackrf_gain_model, search_gain_model
    model = hackrf_gain_model()
    r = search_gain_model(_const_probe(lambda s: 0.0), model,
                          max_level_probes=60)
    assert r["status"] == "too_weak"
    # it did try: every front-end stage ended at its top step
    for st in model.frontend:
        assert r["settings"][st.name] == st.steps[-1]


def test_search_gain_hot_but_not_clipping_backs_frontend_off():
    from sdr_dsp.core.gain_search import hackrf_gain_model, search_gain_model
    model = hackrf_gain_model()
    lna = model.by_name("lna")

    def counts(s):
        # with any front-end gain the record sits above the target window
        # (but below clip); at minimum front end it is too weak. There is no
        # setting that satisfies the window, so the search must back the
        # front end off and eventually give up with a definite status.
        return 115.0 if s["lna"] > lna.steps[0] or s["amp"] else 20.0

    r = search_gain_model(_const_probe(counts), model, max_level_probes=80)
    assert r["status"] in ("too_weak", "clipping")
    lna_trace = [p[0]["lna"] for p in r["probes"]]
    assert max(lna_trace) > lna.steps[0]           # it escalated the LNA ...
    i_up = lna_trace.index(max(lna_trace))
    assert lna.steps[0] in lna_trace[i_up:]        # ... and later backed it off


def test_search_gain_above_window_at_minimum_everything_is_clipping():
    from sdr_dsp.core.gain_search import hackrf_gain_model, search_gain_model
    # Even the quietest settings are hot: nothing left to turn down.
    r = search_gain_model(_const_probe(lambda s: 115.0), hackrf_gain_model())
    assert r["status"] == "clipping"
    assert r["settings"] == hackrf_gain_model().min_settings()
