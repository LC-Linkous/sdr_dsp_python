"""tools/hackrf_diagnostics.py, without a radio.

Two layers:
  - the measurements, on synthetic and on the shipped real capture;
  - whole sessions: against the simulated radio, and against FAKE
    hackrf_info / hackrf_transfer binaries driven through the real hackrfpy
    (>= 1.3), so its buffer_stats, overrun warnings and Windows newline
    repair run as they would on hardware (POSIX only: the fakes are shebang
    scripts). hackrfpy's own suite tests its stderr parser.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import hackrf_diagnostics as diag
from sdr_dsp.io import load_iq

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "fm_2Msps.iq"


# --- measurements -------------------------------------------------------
def _real():
    iq, _ = load_iq(str(SAMPLE))
    return iq, 2e6


def test_orientation_catches_swapped_iq_on_a_real_station():
    iq, fs = _real()
    shifted = diag.tune_to_baseband(iq, fs, -300e3)      # station now at +300k
    assert diag.iq_orientation(shifted, fs, 300e3)["verdict"] == "correct"
    swapped = (shifted.imag + 1j * shifted.real).astype(np.complex64)
    assert diag.iq_orientation(swapped, fs, 300e3)["verdict"] == "mirrored"


def test_pilot_track_reads_a_known_clock_error():
    sim = diag.make_simulated_radio(ppm=12.0)
    iq = sim._synth(98.5e6 - 300e3, 2e6, 1_000_000, lna=8, vga=0)
    a = diag.analyze_station(iq, 2e6, 300e3, 98.5e6)
    assert a["clock_ppm"] == pytest.approx(12.0, abs=0.1)
    assert a["lo_ppm"] == pytest.approx(12.0, abs=0.1)


def test_pilot_phase_rises_when_samples_are_lost_on_real_audio():
    # the numbers quoted in pilot_track's docstring
    iq, fs = _real()
    x, r = diag.channelize(iq, fs, 0.0)
    clean = diag.pilot_track(x, r)[1]
    keep = np.ones(iq.size, bool)
    for s in range(200_000, iq.size - 10_000, 400_000):
        keep[s:s + 1000] = False
    x, r = diag.channelize(iq[keep], fs, 0.0)
    gapped = diag.pilot_track(x, r)[1]
    assert clean < 0.2
    assert gapped > 2 * clean + 0.05          # the path-comparison threshold


def test_noise_report_measures_imbalance_and_dc():
    rng = np.random.default_rng(0)
    n = 1_000_000
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05
    x = x + 0.03 * np.conj(x) + (0.01 + 0.005j)
    r = diag.noise_report(x.astype(np.complex64), 2e6)
    assert r["image_rejection_db"] == pytest.approx(20 * np.log10(0.03), abs=0.5)
    assert r["dc_dbfs"] == pytest.approx(20 * np.log10(abs(0.01 + 0.005j)), abs=0.2)
    assert r["iq_estimate_valid"]
    assert len(r["band_shape_db"]) == 32


def test_choose_offset_avoids_an_occupied_mirror():
    f = np.arange(88e6, 108e6, 100e3)
    p = np.full(f.size, -80.0)
    p[np.argmin(np.abs(f - 97.9e6))] = -30      # a station at station-600k
    assert diag.choose_offset(f, p, 98.5e6) == -300e3
    p[:] = -80.0
    p[np.argmin(np.abs(f - 99.1e6))] = -30      # ...or at station+600k
    assert diag.choose_offset(f, p, 98.5e6) == 300e3


def test_encode_is_the_inverse_of_decode():
    raw = np.arange(-128, 128, dtype=np.int8).tobytes()
    assert diag._encode(diag._decode(raw)) == raw


# --- whole session, simulated radio ---------------------------------------
def test_simulated_session_writes_a_complete_report(tmp_path):
    out = tmp_path / "run"
    rc = diag.main(["--simulate", "--quick", "--quiet", "89.3e6",
                    "--out", str(out)])
    assert rc == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["schema"] == diag.SCHEMA
    ids = [c["id"] for c in rep["checks"]]
    assert ids == ["environment", "band", "gain_ladder", "frequency", "quiet",
                   "rate_ladder", "capture_paths", "repeatability"]
    freq = next(c for c in rep["checks"] if c["id"] == "frequency")
    assert freq["data"]["lo_ppm"] == pytest.approx(7.0, abs=0.2)
    # every saved snippet loads and matches its recorded hash
    import hashlib
    for f in rep["files"]:
        data = (out / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
        iq, meta = load_iq(str(out / f["path"]))
        assert iq.size == f["bytes"] // 2
        assert meta["global"]["core:description"].startswith("SIMULATED")
    assert (out / "report.md").read_text().startswith("# HackRF diagnostics (SIMULATED)")
    assert list(out.glob("diagnostics_*.zip"))
    assert not (out / "tmp").exists()


def test_simulated_pipe_drops_are_caught(tmp_path, monkeypatch):
    real = diag.make_simulated_radio
    monkeypatch.setattr(diag, "make_simulated_radio",
                        lambda: real(pipe_drop_every_s=0.05))
    out = tmp_path / "run"
    diag.main(["--simulate", "--quick", "--station", "98.5e6", "--quiet",
               "89.3e6", "--skip", "gain_ladder,rate_ladder,frequency,quiet,"
               "repeatability", "--path-rates", "2", "--out", str(out)])
    rep = json.loads((out / "report.json").read_text())
    paths = next(c for c in rep["checks"] if c["id"] == "capture_paths")
    assert paths["status"] == "FAIL"
    bad = [r for r in paths["data"]["rows"] if r.get("problems")]
    assert [r["path"] for r in bad] == ["array"]


# --- whole session, fake hackrf-tools through the real hackrfpy -------------
FAKE_TRANSFER = r'''
import os, signal, sys
import numpy as np
a = sys.argv[1:]
if "-h" in a:
    # hackrfpy asks for the usage text to learn whether -B exists; like the
    # real tool, it prints to stdout and exits 0
    print("Usage: hackrf_transfer ... [-n num_samples]"
          + ("" if os.environ.get("FAKE_NO_B") else " [-B]"))
    sys.exit(0)
opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("-") and a[i] != "-B"}
fs, lo = float(opt["-s"]), float(opt["-f"])
n_total = int(opt.get("-n", 0)) or None          # None: run until stopped
e = 7e-6                                         # 7 ppm crystal error
off = (98.5e6 - lo) - 98.5e6 * e
rng = np.random.default_rng(int(lo) % 1000)
target = opt["-r"]
pipe = target == "-"
out = sys.stdout.buffer if pipe else open(target, "wb")
k0, sent, CH = 0, 0, 1 << 18
ov = int(os.environ.get("FAKE_PIPE_OVERRUNS" if pipe else "FAKE_FILE_OVERRUNS", "0"))


def summary():
    sys.stderr.write("%.1f MB / 1.000 sec = %.1f MB/second, average power -20.0 dBfs\n"
                     % (2 * sent / 1e6, 2 * sent / 1e6))
    if "-B" in a:
        sys.stderr.write("Transfer statistics:\n%d bytes transferred by M0\n"
                         "%d bytes transferred by M4\n%d overruns, longest %d bytes\n"
                         % (2 * sent, 2 * sent, ov, 16384 if ov else 0))
    sys.stderr.flush()


def on_sigint(*_):
    # the real tool prints its statistics on the way out after Ctrl-C
    summary()
    os._exit(0)


signal.signal(signal.SIGINT, on_sigint)
try:
    while n_total is None or sent < n_total:
        n = CH if n_total is None else min(CH, n_total - sent)
        t = (k0 + np.arange(n)) / fs
        # FM: phase = 2pi*(dev*integral(msg) + off*t), integral done analytically
        w1, w2 = 2 * np.pi * 600 / (1 + e), 2 * np.pi * 19000 / (1 + e)
        integ = 0.6 * (1 - np.cos(w1 * t)) / w1 + 0.09 * (1 - np.cos(w2 * t)) / w2
        ph = 2 * np.pi * (75e3 / (1 + e) * integ + off * t)
        x = (60 * np.exp(1j * ph) * (abs(off) < fs / 2)
             + 2 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))
        i8 = np.empty(2 * n, np.int8)
        i8[0::2] = np.clip(np.rint(x.real), -128, 127)
        i8[1::2] = np.clip(np.rint(x.imag), -128, 127)
        if pipe and os.environ.get("FAKE_PIPE_SWAP"):
            i8 = i8.reshape(-1, 2)[:, ::-1].ravel()
        data = i8.tobytes()
        if pipe and os.environ.get("FAKE_PIPE_CRLF"):
            data = data.replace(b"\n", b"\r\n")    # Windows text-mode stdout
        out.write(data)
        k0 += n
        sent += n
    out.flush()
except BrokenPipeError:
    os._exit(0)
if not pipe:
    out.close()
summary()
'''

FAKE_INFO = '''
print("hackrf_info version: 2024.02.1")
print("libhackrf version: 2024.02.1 (0.9)")
print("Found HackRF")
print("Index: 0")
print("Serial number: 0000000000000000457863c82b4f3f")
print("Board ID Number: 2 (HackRF One)")
print("Firmware Version: 2024.02.1 (API:1.08)")
print("Part ID Number: 0xa000cb3c 0x004f4762")
print("Hardware Revision: r9")
'''


@pytest.fixture
def fake_tools(tmp_path):
    if os.name == "nt":
        pytest.skip("fake tools are POSIX shebang scripts")
    pytest.importorskip("hackrfpy")
    d = tmp_path / "tools"
    d.mkdir()
    for name, body in (("hackrf_transfer", FAKE_TRANSFER),
                       ("hackrf_info", FAKE_INFO)):
        p = d / name
        p.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return d


def _run_fake(tmp_path, tools, *extra):
    out = tmp_path / "run"
    rc = diag.main(["--tools-dir", str(tools), "--station", "98.5e6",
                    "--quiet", "90.1e6", "--lna", "16", "--vga", "20",
                    "--rates", "2,8", "--rate-seconds", "0.4",
                    "--path-rates", "2", "--path-seconds", "0.4",
                    "--repeats", "1", "--quick", "--out", str(out), *extra])
    return rc, json.loads((out / "report.json").read_text())


def _check(rep, cid):
    return next(c for c in rep["checks"] if c["id"] == cid)


def test_fake_tools_session_reads_the_boards_own_counters(tmp_path, fake_tools):
    rc, rep = _run_fake(tmp_path, fake_tools)
    assert rep["environment"]["serial"] == "0000000000000000457863c82b4f3f"
    assert rep["hackrf_transfer_B"] is True
    rates = _check(rep, "rate_ladder")
    assert [r["overruns"] for r in rates["data"]["rows"]] == [0, 0]
    assert rates["status"] == "PASS"
    paths = _check(rep, "capture_paths")
    got = {r["path"]: r for r in paths["data"]["rows"]}
    assert set(got) == {"file", "array", "receiver"}
    assert all(r["overruns"] == 0 for r in got.values())
    assert all(r["orientation"]["verdict"] == "correct" for r in got.values())
    assert all(r["short_by"] == 0 for r in got.values())
    assert paths["status"] == "PASS"
    assert _check(rep, "frequency")["data"]["lo_ppm"] == pytest.approx(7.0, abs=0.3)
    assert rc == 0


def test_fake_tools_overruns_on_the_pipe_fail_the_path_check(tmp_path, fake_tools,
                                                             monkeypatch):
    monkeypatch.setenv("FAKE_PIPE_OVERRUNS", "5")
    rc, rep = _run_fake(tmp_path, fake_tools, "--skip",
                        "gain_ladder,rate_ladder,frequency,quiet,repeatability")
    paths = _check(rep, "capture_paths")
    bad = {r["path"] for r in paths["data"]["rows"] if r.get("problems")}
    # capture_array's count covers exactly what it returned: a failure.
    # open_receiver's also covers the read()-to-close() gap (seen on the
    # Windows run: one overrun at 8 and 10 Msps, clean samples), so with
    # samples that match the file capture it is a warning, not a failure.
    assert bad == {"array"}
    assert any("after the last read()" in n for n in paths["notes"])
    assert rc == 1


def test_fake_tools_swapped_pipe_is_reported_as_mirrored(tmp_path, fake_tools,
                                                         monkeypatch):
    monkeypatch.setenv("FAKE_PIPE_SWAP", "1")
    _, rep = _run_fake(tmp_path, fake_tools, "--skip",
                       "gain_ladder,rate_ladder,frequency,quiet,repeatability")
    rows = _check(rep, "capture_paths")["data"]["rows"]
    mirrored = {r["path"] for r in rows
                if r["orientation"]["verdict"] == "mirrored"}
    # both pipe paths see the swap; the file path does not
    assert mirrored == {"array", "receiver"}


def test_fake_tools_windows_newline_damage_is_repaired_and_reported(
        tmp_path, fake_tools, monkeypatch):
    """The Windows bug hackrfpy 1.3 fixed: text-mode stdout turns every 0x0A
    into 0x0D 0x0A, swapping I and Q from there on. With the repair on (as it
    is on Windows) the pipe paths come back clean and say they were repaired;
    with it off, the same stream is damaged -- which is what 1.2 delivered."""
    import hackrfpy._newlines as nl
    monkeypatch.setenv("FAKE_PIPE_CRLF", "1")
    skip = ["--skip", "gain_ladder,rate_ladder,frequency,quiet,repeatability"]

    monkeypatch.setattr(nl, "ENABLED", True)
    _, rep = _run_fake(tmp_path / "on", fake_tools, *skip)
    rows = {r["path"]: r for r in _check(rep, "capture_paths")["data"]["rows"]}
    for k in ("array", "receiver"):
        assert rows[k]["newline_repair"]["translated"] is True
        assert rows[k]["short_by"] == 0
        assert rows[k]["orientation"]["verdict"] == "correct"
    assert _check(rep, "capture_paths")["status"] == "PASS"

    monkeypatch.setattr(nl, "ENABLED", False)
    _, rep = _run_fake(tmp_path / "off", fake_tools, *skip)
    rows = {r["path"]: r for r in _check(rep, "capture_paths")["data"]["rows"]}
    assert rows["file"]["orientation"]["verdict"] == "correct"
    assert _check(rep, "capture_paths")["status"] == "FAIL"


def test_fake_tools_without_b_still_run_and_say_so(tmp_path, fake_tools,
                                                   monkeypatch):
    monkeypatch.setenv("FAKE_NO_B", "1")
    _, rep = _run_fake(tmp_path, fake_tools, "--skip",
                       "gain_ladder,capture_paths,frequency,quiet,repeatability")
    assert rep["hackrf_transfer_B"] is False
    rates = _check(rep, "rate_ladder")
    assert [r["overruns"] for r in rates["data"]["rows"]] == [None, None]
    assert rates["status"] == "WARN"


# --- found on the first real run (2026-12-23) -------------------------------
def _sim_capture(sim, freq, n=400_000):
    return sim._synth(freq, 2e6, n, lna=0, vga=10)


def test_pipe_vs_file_comparison_needs_no_station():
    # board features only (DC offset, imbalance, noise): no station in range
    sim = diag.make_simulated_radio()
    ref, same = _sim_capture(sim, 120e6), _sim_capture(sim, 120e6)
    assert diag.compare_to_reference(same, ref, 2e6)["verdict"] in ("same", "uninformative")
    swapped = (same.imag + 1j * same.real).astype(np.complex64)
    assert diag.compare_to_reference(swapped, ref, 2e6)["verdict"] == "mirrored"
    # what hackrfpy < 1.3 delivered on Windows: 0x0A -> 0x0D 0x0A, unrepaired
    raw = diag._encode(same)
    damaged = diag._decode(raw.replace(b"\n", b"\r\n")[:len(raw)])
    assert diag.compare_to_reference(damaged, ref, 2e6)["verdict"] == "different"


def test_pipe_vs_file_comparison_with_a_station():
    sim = diag.make_simulated_radio()
    ref = _sim_capture(sim, 98.5e6 - 300e3)
    x = _sim_capture(sim, 98.5e6 - 300e3)
    assert diag.compare_to_reference(x, ref, 2e6)["verdict"] == "same"
    sw = (x.imag + 1j * x.real).astype(np.complex64)
    assert diag.compare_to_reference(sw, ref, 2e6)["verdict"] == "mirrored"


def test_station_off_the_sweep_bin_centre_is_found_before_scoring():
    """The real bug: a station at 95.1 MHz in a 1 MHz sweep bin was scored at
    the bin centre (95.5) and rejected. Refining first finds it."""
    import preflight_collection as pf
    sim = pf.SimulatedRadio({95.1e6: 6.0})
    assert pf.refine_station(sim, 95.4e6) == pytest.approx(95.1e6)
    got = pf.score_station(sim, 95.4e6)
    assert got["freq"] == pytest.approx(95.1e6)
    assert got["pilot_db"] > PILOT_OK
    # a named station is scored where it was named, not moved
    assert pf.score_station(sim, 95.4e6, refine=False)["freq"] == 95.4e6


def test_sweep_uses_channel_bins_and_collection_gains():
    import preflight_collection as pf
    seen = {}

    class Spy:
        def sweep_collect(self, lo, hi, **k):
            seen.update(k)
            return [{"hz_low": lo, "hz_high": hi, "bin_width": k["bin_width"],
                     "db": [-70.0] * int((hi - lo) / k["bin_width"])}]
    f, _ = pf.sweep_band(Spy(), 88e6, 108e6)
    assert seen["bin_width"] == 100e3
    assert (seen["lna"], seen["vga"]) == (32, 28)
    assert np.median(np.diff(f)) == 100e3


PILOT_OK = diag.PILOT_OK_DB


def test_named_station_not_received_skips_station_checks(tmp_path):
    # the Windows run asked for 103.7 MHz, which is not on the air there
    out = tmp_path / "run"
    diag.main(["--simulate", "--quick", "--station", "101.1e6", "--quiet",
               "89.3e6", "--skip", "rate_ladder,gain_ladder", "--out", str(out)])
    rep = json.loads((out / "report.json").read_text())
    band = next(c for c in rep["checks"] if c["id"] == "band")
    assert band["status"] == "FAIL" and not band["data"]["station_ok"]
    assert band["data"]["receivable"], "should name stations that do come in"
    assert "--station" in " ".join(band["notes"])
    freq = next(c for c in rep["checks"] if c["id"] == "frequency")
    assert freq["status"] == "SKIP"
    repeat = next(c for c in rep["checks"] if c["id"] == "repeatability")
    assert "cfo_drift_hz" not in repeat["data"]
    paths = next(c for c in rep["checks"] if c["id"] == "capture_paths")
    assert all("I/Q mirrored" not in " ".join(r.get("problems", []))
               for r in paths["data"]["rows"])
