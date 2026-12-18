"""tools/hackrf_diagnostics.py, without a radio.

Three layers:
  - the measurements, on synthetic and on the shipped real capture;
  - hackrf_transfer's stderr parser, on text in the tools' own format;
  - whole sessions: against the simulated radio, and against FAKE
    hackrf_info / hackrf_transfer binaries driven through the real hackrfpy,
    so the raw -B path and every hackrfpy capture path run as they would on
    hardware (POSIX only: the fakes are shebang scripts).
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


# --- stderr parser ------------------------------------------------------
_SEC = "16.0 MB / 1.000 sec = 16.0 MB/second, average power {p} dBfs"
_BUF = ", {free} bytes free in buffer, {ov} overruns, longest {lg} bytes"
NEW_TOOLS_B = """call hackrf_set_sample_rate(8000000 Hz/8.000 MHz)
Stop with Ctrl-C
""" + (_SEC.format(p=-21.3) + _BUF.format(free=14336, ov=0, lg=0) + "\n"
       + _SEC.format(p=-21.4) + _BUF.format(free=12288, ov=3, lg=16384)) + """

Exiting...
Total time: 2.00071 s
hackrf_stop_rx() done
Transfer statistics:
32000000 bytes transferred by M0
31950848 bytes transferred by M4
3 overruns, longest 16384 bytes
exit
"""

OLD_TOOLS = """ 3.9 MiB / 1.000 sec =  3.9 MiB/second, average power -40.1 dBfs
Couldn't transfer any bytes for one second.
Total time: 1.5 s
"""


def test_parser_reads_buffer_statistics():
    s = diag.parse_transfer_stats(NEW_TOOLS_B)
    assert s["overruns"] == 3
    assert s["totals"] == {"m0_bytes": 32000000, "m4_bytes": 31950848,
                           "overruns": 3, "longest_bytes": 16384}
    assert [r["power_dbfs"] for r in s["seconds"]] == [-21.3, -21.4]
    assert s["seconds"][1]["shortfalls"] == 3
    assert s["total_time_s"] == pytest.approx(2.00071)
    assert not s["stalled"]


def test_parser_without_b_reports_unknown_not_zero():
    s = diag.parse_transfer_stats(OLD_TOOLS)
    assert s["overruns"] is None          # unknown is not "none lost"
    assert s["seconds"][0]["unit"] == "MiB"
    assert s["stalled"]


def test_parser_falls_back_to_the_per_second_counter():
    text = NEW_TOOLS_B.split("\nExiting")[0]          # no end summary
    assert diag.parse_transfer_stats(text)["overruns"] == 3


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
    assert [r["path"] for r in bad] == ["hrf_array"]


# --- whole session, fake hackrf-tools through the real hackrfpy -------------
FAKE_TRANSFER = r'''
import os, signal, sys
import numpy as np
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
a = sys.argv[1:]
opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("-") and a[i] != "-B"}
if "-B" in a and os.environ.get("FAKE_NO_B"):
    sys.stderr.write("hackrf_transfer: invalid option -- 'B'\nUsage: ...\n")
    sys.exit(1)
fs, lo = float(opt["-s"]), float(opt["-f"])
n_total = int(opt.get("-n", 0)) or None          # None: run until stopped
e = 7e-6                                         # 7 ppm crystal error
off = (98.5e6 - lo) - 98.5e6 * e
rng = np.random.default_rng(int(lo) % 1000)
target = opt["-r"]
pipe = target == "-"
out = sys.stdout.buffer if pipe else open(target, "wb")
k0, sent, CH = 0, 0, 1 << 18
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
        out.write(i8.tobytes())
        k0 += n
        sent += n
    out.flush()
except BrokenPipeError:
    os._exit(0)
if not pipe:
    out.close()
ov = int(os.environ.get("FAKE_PIPE_OVERRUNS" if pipe else "FAKE_FILE_OVERRUNS", "0"))
sys.stderr.write("%.1f MB / 1.000 sec = %.1f MB/second, average power -20.0 dBfs\n"
                 % (2 * sent / 1e6, 2 * sent / 1e6))
if "-B" in a:
    sys.stderr.write("Transfer statistics:\n%d bytes transferred by M0\n"
                     "%d bytes transferred by M4\n%d overruns, longest %d bytes\n"
                     % (2 * sent, 2 * sent, ov, 16384 if ov else 0))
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
    assert set(got) == {"raw_file", "raw_pipe", "hrf_capture", "hrf_array",
                        "hrf_receiver"}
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
    assert bad == {"raw_pipe"}
    assert rc == 1


def test_fake_tools_swapped_pipe_is_reported_as_mirrored(tmp_path, fake_tools,
                                                         monkeypatch):
    monkeypatch.setenv("FAKE_PIPE_SWAP", "1")
    _, rep = _run_fake(tmp_path, fake_tools, "--skip",
                       "gain_ladder,rate_ladder,frequency,quiet,repeatability")
    rows = _check(rep, "capture_paths")["data"]["rows"]
    mirrored = {r["path"] for r in rows
                if r["orientation"]["verdict"] == "mirrored"}
    # every pipe path, the raw one and both of hackrfpy's, sees the swap
    assert mirrored == {"raw_pipe", "hrf_array", "hrf_receiver"}


def test_fake_tools_without_b_still_run_and_say_so(tmp_path, fake_tools,
                                                   monkeypatch):
    monkeypatch.setenv("FAKE_NO_B", "1")
    _, rep = _run_fake(tmp_path, fake_tools, "--skip",
                       "gain_ladder,capture_paths,frequency,quiet,repeatability")
    assert rep["hackrf_transfer_B"] is False
    rates = _check(rep, "rate_ladder")
    assert [r["overruns"] for r in rates["data"]["rows"]] == [None, None]
    assert rates["status"] == "WARN"
