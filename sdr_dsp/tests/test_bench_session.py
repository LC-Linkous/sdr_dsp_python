"""tools/bench_session.py without a radio: its measures, and a simulated run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import bench_session as bench
from sdr_dsp.io import load_iq

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "fm_2Msps.iq"


def test_composite_report_on_the_real_station():
    """The shipped 103.7 MHz capture, a stereo station. (Measured: pilot
    +16.9 dB, L-R +5.4 dB, 57 kHz +2.3 dB over the composite floor; this
    weak a 57 kHz level is not proof of RDS, so it is not asserted.)"""
    iq, _ = load_iq(str(SAMPLE))
    r = bench.composite_report(iq, 2e6)
    assert r["pilot_db"] > 10
    assert r["stereo_db"] > 3           # L-R sidebands present
    assert r["side_over_mono"] == pytest.approx(0.45, abs=0.05)   # LOG 2026-12-13
    assert r["pilot_phase_rms_rad"] < 0.2


def test_emptiness_ignores_the_dc_spike():
    """capture_health reads HackRF LO leakage as a carrier; this must not."""
    rng = np.random.default_rng(1)
    n = 1_000_000
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.02
    excess, narrow = bench.channel_emptiness(noise + (0.05 + 0.03j), 2e6)
    assert excess < 1.0 and narrow < 10.0
    iq, _ = load_iq(str(SAMPLE))                 # a station in the channel
    assert bench.channel_emptiness(iq, 2e6)[0] > 10.0


def test_burst_pulses_merge_into_key_presses():
    rate = 2e6
    x = np.full(int(rate), 1e-3, dtype=np.complex64)
    for t0 in (0.20, 0.205, 0.21, 0.60):          # three pulses, then one more
        x[int(t0 * rate): int((t0 + 0.002) * rate)] = 0.5
    b = bench.find_bursts(x, rate)
    assert [p["pulses"] for p in b] == [3, 1]
    assert b[0]["start_s"] == pytest.approx(0.20, abs=1e-3)


def test_gain_effects_reads_the_model():
    pts = ([{"series": "lna", "lna": ln, "vga": 20, "amp": False,
             "adc_counts": 20 + ln, "clip_fraction": 0.0, "pilot_db": 10 + ln / 4}
            for ln in (8, 16, 24, 32)]
           + [{"series": "vga", "lna": 24, "vga": vg, "amp": False,
               "adc_counts": 10 + vg, "clip_fraction": 0.0, "pilot_db": 16.0 + vg / 100}
              for vg in (10, 20, 30)]
           + [{"series": "amp", "lna": 24, "vga": 20, "amp": True,
               "adc_counts": 90, "clip_fraction": 0.0, "pilot_db": 20.0},
              {"series": "vga", "lna": 24, "vga": 60, "amp": False,   # clipped:
               "adc_counts": 128, "clip_fraction": 0.2, "pilot_db": 0.0}])  # ignored
    e = bench.gain_effects(pts)
    assert e["pilot_change_over_lna_db"] == pytest.approx(6.0)
    assert e["vga_pilot_range_db"] == pytest.approx(0.2)
    assert e["amp_effect_db"] == pytest.approx(4.0)
    assert e["usable_points"] == 8


def test_simulated_bench_session(tmp_path):
    out = tmp_path / "bench"
    rc = bench.main(["--simulate", "--quick", "--station", "98.5e6", "--ism433",
                     "--antenna-off", "--out", str(out)])
    rep = json.loads((out / "report.json").read_text())
    assert rep["schema"] == bench.SCHEMA
    assert [c["id"] for c in rep["checks"]] == [
        "environment", "live_stream", "quiet", "gain_model", "antenna_off", "ism433"]
    live = next(c for c in rep["checks"] if c["id"] == "live_stream")
    assert live["data"]["seconds_received"] == pytest.approx(3.0)
    assert live["data"]["late_blocks"] == 0
    # the chain sees LIVE_BLOCK blocks whatever size the pipe delivers
    assert live["data"]["block_samples_median"] == bench.LIVE_BLOCK
    assert live["data"]["pipe_pieces"] > 0
    gm = next(c for c in rep["checks"] if c["id"] == "gain_model")
    for st in gm["data"].get("stations", []):
        lna_pts = [p for p in st["points"] if p["series"] == "lna"]
        # total gain held across the LNA series
        assert len({p["lna"] + p["vga"] for p in lna_pts
                    if 0 < p["vga"] < 62}) <= 1
    assert live["data"]["composite"]["pilot_phase_rms_rad"] < 0.05
    assert (out / "live_mono.wav").stat().st_size > 1000
    assert (out / "stereo.wav").stat().st_size > 1000
    ism = next(c for c in rep["checks"] if c["id"] == "ism433")
    assert ism["data"]["strongest"]["symbol_rate_baud"] == pytest.approx(2000, rel=0.05)
    for f in rep["files"]:
        assert (out / f["path"]).stat().st_size == f["bytes"]
    assert list(out.glob("bench_*.zip"))
    assert not (out / "tmp").exists()
    assert rc == 0


def test_named_station_that_is_not_received_still_writes_a_report(tmp_path):
    out = tmp_path / "bench"
    rc = bench.main(["--simulate", "--quick", "--station", "101.1e6",
                     "--out", str(out)])
    rep = json.loads((out / "report.json").read_text())
    assert rc == 1
    c = rep["checks"][-1]
    assert c["status"] == "FAIL"
    assert "not received" in c["summary"]
    # the failure says why: the measured pilot, and what the sweep did see
    # (the simulated band has stations, so it names them instead of
    # blaming the antenna)
    assert c["data"]["station_hz"] == 101.1e6
    assert c["data"]["band_peak_db"] - c["data"]["band_floor_db"] >= 10
    assert c["data"]["strongest_hz"]
    assert any(n.startswith("pilot ") for n in c["notes"])
    assert any(n.startswith("strongest in the sweep") for n in c["notes"])
    assert not any("antenna" in n for n in c["notes"])


def test_a_receiver_spur_does_not_disqualify_a_quiet_frequency():
    """The bench run's candidates all carried a narrow line ~15-20 dB up; the
    no-antenna capture showed the same kind of line (96.0 MHz, +18.6 dB), so
    it is the receiver's. Broadband energy or a pilot still disqualifies."""
    rng = np.random.default_rng(2)
    n, fs = 1_000_000, 2e6
    t = np.arange(n) / fs
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.02
    spur = 0.0035 * np.exp(2j * np.pi * -99.6e3 * t)     # ~18 dB over a bin
    excess, narrow = bench.channel_emptiness(noise + spur, fs)
    assert 10 < narrow < 25 and excess < 2
    assert bench.quiet_enough(excess, narrow, 0.0, 1.0)
    assert not bench.quiet_enough(excess, 30.0, 0.0, 1.0)     # a real carrier
    assert not bench.quiet_enough(8.6, narrow, 0.0, 2.1)      # 89.77 MHz: occupied
    assert not bench.quiet_enough(1.1, narrow, 0.0, 9.0)      # a pilot


def test_reports_are_utf8(tmp_path):
    """report.md came back from Windows in cp1252 (the em dash in each
    heading): reports are written as UTF-8 regardless of the platform."""
    out = tmp_path / "bench"
    bench.main(["--simulate", "--quick", "--station", "98.5e6", "--skip",
                "live_stream,gain_model,quiet", "--out", str(out)])
    text = (out / "report.md").read_bytes().decode("utf-8")
    assert "\u2014" in text


def test_drive_vga_reaches_a_usable_adc_level():
    """Bench run 2 measured its LNA series at 2-9 counts; the grid now finds
    the VGA that drives the ADC first. Counts scale with gain and clip at
    128, as on the board."""
    def model(offset_db):
        def measure(vga):
            n = min(128.0, round(10 ** ((vga + offset_db) / 20)))
            return {"adc_counts": n, "clip_fraction": 0.2 if n >= 128 else 0.0}
        return measure
    for offset, start in ((0.0, 8), (-20.0, 8), (25.0, 40), (10.0, 0)):
        vga, row = bench.drive_vga(model(offset), start)
        assert 20 <= model(offset)(vga)["adc_counts"] <= 110, (offset, start, vga)


def test_a_flat_band_sweep_points_at_the_antenna(tmp_path, monkeypatch):
    """No stations anywhere in the sweep (the 2026-12-26 bench run: antenna
    loose, or the board busy) is a different failure from one weak station,
    and the report says so."""
    def flat(h, lo, hi):
        f = np.arange(lo, hi, 100e3)
        return f, np.full(f.shape, -60.0) + 0.5 * np.sin(f / 1e6)
    monkeypatch.setattr(bench.pf, "sweep_band", flat)
    out = tmp_path / "bench"
    assert bench.main(["--simulate", "--quick", "--station", "101.1e6", "--out", str(out)]) == 1
    c = json.loads((out / "report.json").read_text())["checks"][-1]
    assert any("check the antenna" in n for n in c["notes"])
