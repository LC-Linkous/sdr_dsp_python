#! /usr/bin/python3
"""hackrf_diagnostics.py -- measure a HackRF One end to end, in one session.

Plug in the board and antenna, run this, and send back the bundle it writes.
It is RECEIVE-ONLY: it never transmits and never touches firmware.

    uv run python tools/hackrf_diagnostics.py                  # finds a station
    uv run python tools/hackrf_diagnostics.py --station 98.5e6 --quiet 91.3e6
    uv run python tools/hackrf_diagnostics.py --quick          # ~1 minute
    uv run python tools/hackrf_diagnostics.py --simulate       # no radio

What it measures, each as a check with PASS / WARN / FAIL and the numbers:

  environment   OS, Python, package versions, hackrf-tools, board serial,
                firmware, hackrf_info's own warnings (e.g. a shared USB bus)
  band          a sweep of the FM band; picks the station and a quiet spot
                (or uses --station / --quiet)
  gain_ladder   ADC level, clipping and pilot quality across LNA, VGA and amp
  rate_ladder   2/4/8/10/20 Msps through hackrf_transfer with -B: the board's
                own overrun count (samples lost before they reached the host),
                exact sample count, and signal quality after decimation
  capture_paths the same station through every way of getting samples:
                hackrf_transfer to a file and to a pipe (both with -B), and
                hackrfpy's capture(), capture_array() and open_receiver().
                This is the experiment that settles the Windows 8 Msps
                corruption (docs/TODO.md): overruns on the raw pipe point at
                pipe throughput; a clean raw pipe but damage through
                hackrfpy point at hackrfpy
  frequency     carrier offset (LO error) and 19 kHz pilot frequency (sample
                clock error), both in ppm. One crystal drives both on a
                HackRF One, so the two should agree; the station's own
                tolerance bounds the accuracy
  quiet         noise floor, DC spike, I/Q imbalance, image rejection and
                spurs at a frequency with nothing on it
  repeatability the same capture several times at the start and the end of
                the session: level spread, spin-up time, frequency drift as
                the board warms

Every station capture is tuned OFF-CENTRE (the station sits at +/-300 kHz, on
whichever side has the emptier mirror), so the DC spike stays out of the
channel and a swapped I/Q shows up as the station appearing on the wrong side.

Output (in --out, default ./diagnostics/<timestamp>/):
  report.json   every number, machine-readable (schema below)
  report.md     the same, for reading
  iq/           short ci8 snippets of each capture, plus two longer
                references (2 s of the station and 0.5 s of the quiet spot,
                at 2 Msps), each with a SigMF sidecar carrying its sha256 and
                settings; load any of them with sdr_dsp.io.load_iq
  band_sweep.csv
  diagnostics_<timestamp>.zip   all of the above (--no-iq-in-bundle leaves the
                IQ out, for a report-only bundle under 1 MB)

Temporary full-length captures go to <out>/tmp and are deleted as soon as
they are measured; the 20 Msps rate test needs ~120 MB free there, briefly.
That temp folder is on the same disk as --out on purpose: at high rates the
file path is only as fast as the disk, and the rate ladder measures that too.

Needs hackrfpy + hackrf-tools (not for --simulate). The overrun counts need
hackrf-tools with `hackrf_transfer -B` (2023 releases and later, with
matching firmware); older tools still run, and the report says the counts are
unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import io as _io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from importlib import metadata as _md
from pathlib import Path

import numpy as np

from sdr_dsp.core import (
    capture_health,
    decimate,
    design_lowpass,
    estimate_fm_cfo,
    estimate_iq_imbalance,
    fir_apply,
    fm_pilot_excess_db,
    instantaneous_frequency,
    psd,
    tune_to_baseband,
)

SCHEMA = "sdr_dsp.hackrf_diagnostics/1"

BASE_RATE = 2_000_000        # rate for everything that is not about rates
CHAN_RATE = 500_000          # FM channel rate after decimation: divides
                             # 2/4/8/10/20 Msps, and is what the library's
                             # pilot and CFO measures want (>= 400 kHz)
CHAN_HALF_BW = 110_000       # channel filter: the station, not its neighbours
OFFSET_HZ = 300_000          # how far off-centre the station is tuned
PILOT_HZ = 19_000.0
PILOT_OK_DB = 6.0            # pilot excess that means "a station is here"
RATES = (2e6, 4e6, 8e6, 10e6, 20e6)
DEFAULT_GAIN = {"lna": 32, "vga": 28, "amp": False}   # hackrfpy RECOMMENDED_*


# ===========================================================================
# hackrf_transfer's own statistics
# ===========================================================================
# Per-second line (newer tools print MB, older MiB), with the -B buffer
# fields appended when -B is given:
#   "16.0 MB / 1.000 sec = 16.0 MB/second, average power -21.3 dBfs,
#    14336 bytes free in buffer, 0 overruns, longest 0 bytes"
# (the numbers are printf-padded, e.g. "=  3.9 MiB", hence the \s+)
_SEC_RE = re.compile(
    r"([\d.]+)\s+(MiB|MB)\s+/\s+([\d.]+)\s+sec\s+=\s+([\d.]+)\s+"
    r"(?:MiB|MB)/second,\s+average power\s+(-?inf|-?[\d.]+)\s+dBfs"
    r"(?:,\s+(-?\d+) bytes (?:free|filled) in buffer,\s+(\d+) "
    r"(?:overruns|underruns),\s+longest\s+(\d+) bytes)?")
# End-of-run summary, printed with -B:
_TOTAL_RE = re.compile(
    r"Transfer statistics:\s*(\d+) bytes transferred by M0\s*"
    r"(\d+) bytes transferred by M4\s*(\d+) (?:overruns|underruns), "
    r"longest (\d+) bytes")
_DROP_RE = re.compile(r"dropped frames: \[(\d+)\]")
_TIME_RE = re.compile(r"Total time: ([\d.]+) s")
_BAD_OPT_RE = re.compile(r"invalid option|unrecognized option|illegal option",
                         re.IGNORECASE)


def parse_transfer_stats(text):
    """Pull hackrf_transfer's own counters out of its stderr.

    Returns a dict. ``overruns`` is the number of times the board's buffer
    filled because the host was not reading fast enough -- each one is
    samples lost before they reached the host -- or None when the tools did
    not report it (no -B, or tools that predate it).
    """
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    text = text or ""
    seconds = []
    for m in _SEC_RE.finditer(text):
        row = {"mb": float(m.group(1)), "unit": m.group(2),
               "secs": float(m.group(3)), "mb_per_s": float(m.group(4)),
               "power_dbfs": float(m.group(5))}
        if m.group(6) is not None:
            row.update(buffer_bytes=int(m.group(6)),
                       shortfalls=int(m.group(7)),
                       longest_bytes=int(m.group(8)))
        seconds.append(row)
    totals = None
    m = _TOTAL_RE.search(text)
    if m:
        totals = {"m0_bytes": int(m.group(1)), "m4_bytes": int(m.group(2)),
                  "overruns": int(m.group(3)),
                  "longest_bytes": int(m.group(4))}
    if totals is not None:
        overruns = totals["overruns"]
    else:
        per = [r["shortfalls"] for r in seconds if "shortfalls" in r]
        overruns = max(per) if per else None    # the counter is cumulative
    drops = [int(x) for x in _DROP_RE.findall(text)]
    t = _TIME_RE.search(text)
    return {
        "overruns": overruns,
        "totals": totals,
        "seconds": seconds,
        "dropped_frames": sum(drops) if drops else 0,
        "stalled": "Couldn't transfer any bytes" in text,
        "total_time_s": float(t.group(1)) if t else None,
    }


# ===========================================================================
# measurements (pure: numpy in, numbers out; tested without hardware)
# ===========================================================================
_CHAN_TAPS = design_lowpass(CHAN_RATE, CHAN_HALF_BW, num_taps=129)


def channelize(iq, sample_rate, offset_hz, out_rate=CHAN_RATE):
    """Move the station at +offset_hz to 0 Hz, decimate to ~out_rate, and
    keep only its channel (+/-110 kHz), so a neighbouring station cannot
    reach the discriminator."""
    x = tune_to_baseband(iq, sample_rate, offset_hz)
    d = max(1, int(round(sample_rate / out_rate)))
    if d > 1:
        x = decimate(x, d)
    rate = sample_rate / d
    taps = (_CHAN_TAPS if rate == CHAN_RATE
            else design_lowpass(rate, min(CHAN_HALF_BW, 0.4 * rate), num_taps=129))
    x = fir_apply(x, taps)[len(taps):]          # drop the start-up transient
    return x, rate


def band_power_db(iq, sample_rate, center_hz, width_hz, nfft=4096):
    """Mean PSD (dB) over center_hz +/- width_hz/2."""
    f, p = psd(iq, sample_rate, nfft=nfft)
    sel = np.abs(f - center_hz) <= width_hz / 2
    return float(10 * np.log10(np.mean(10 ** (p[sel] / 10))))


def iq_orientation(iq, sample_rate, offset_hz, width_hz=180e3):
    """Is the station where it should be (+offset_hz) or mirrored (-offset_hz)?

    A swapped I and Q conjugates the signal, which mirrors the spectrum: the
    station then appears at -offset_hz. The power ratio between the two slots
    says which. When the mirror slot is empty this ratio is also the
    receiver's image rejection measured on a real signal.
    """
    want = band_power_db(iq, sample_rate, offset_hz, width_hz)
    mirror = band_power_db(iq, sample_rate, -offset_hz, width_hz)
    ratio = want - mirror
    if ratio >= 6.0:
        verdict = "correct"
    elif ratio <= -6.0:
        verdict = "mirrored"
    else:
        verdict = "ambiguous"
    return {"expected_db": round(want, 2), "mirror_db": round(mirror, 2),
            "ratio_db": round(ratio, 2), "verdict": verdict}


def pilot_track(x, rate, pilot_hz=PILOT_HZ):
    """Follow the 19 kHz pilot's phase: its frequency and its continuity.

    Demodulate, mix the pilot to 0 Hz, narrow to +/-~400 Hz, and fit a
    straight line to its phase. Returns (offset_hz, residual_rms_rad), or
    (None, None) if the record is too short.

    offset_hz: how far the pilot sits from 19 kHz in nominal-rate Hz, i.e.
    the sample clock's error (resolves well under 0.01 Hz in a second).

    residual_rms_rad: how far the phase wanders from that line. A broadcast
    pilot is a continuous tone, so lost or repeated samples show up as phase
    steps of 2*pi*19 kHz*gap/fs (mod 2*pi). Measured on the shipped 103.7 MHz
    capture: 0.13 rad clean; 0.19 with ten 7-sample gaps, 0.38 with 20-sample
    gaps, 2.6 with 1000-sample gaps. A gap that happens to be a whole number
    of pilot cycles leaves no step, so this can miss drops; the hackrf_transfer
    overrun count cannot, which is why the raw paths report it.
    """
    f = instantaneous_frequency(x, sample_rate=rate)
    f = f - np.mean(f)
    t = np.arange(f.size) / rate
    z = f * np.exp(-2j * np.pi * pilot_hz * t)
    zr = rate
    for d in (25, 20):
        if zr / d < 500:
            break
        z = decimate(z, d)
        zr /= d
    if z.size < 50:
        return None, None
    lo, hi = int(0.05 * z.size), int(0.95 * z.size)
    ph = np.unwrap(np.angle(z[lo:hi]))
    tt = np.arange(ph.size) / zr
    fit = np.polyfit(tt, ph, 1)
    resid = ph - np.polyval(fit, tt)
    return float(fit[0] / (2 * np.pi)), float(np.sqrt(np.mean(resid ** 2)))


def analyze_station(iq, sample_rate, offset_hz, station_hz):
    """Everything worth knowing about one off-centre capture of a station."""
    h = capture_health(iq, sample_rate)
    x, rate = channelize(iq, sample_rate, offset_hz)
    out = {
        "samples": int(iq.size),
        "adc_counts": round(float(h["adc_counts"]), 2),
        "clip_fraction": float(h["clip_fraction"]),
        "rms_dbfs": round(float(10 * np.log10(np.mean(np.abs(iq) ** 2) + 1e-20)), 2),
        "orientation": iq_orientation(iq, sample_rate, offset_hz),
    }
    pilot = fm_pilot_excess_db(x, rate)
    out["pilot_db"] = None if pilot is None else round(float(pilot), 2)
    cfo = estimate_fm_cfo(x, rate)
    out["cfo_hz"] = None if cfo is None else round(float(cfo), 2)
    out["lo_ppm"] = (None if cfo is None
                     else round(-float(cfo) / station_hz * 1e6, 3))
    df, rms = (pilot_track(x, rate) if (pilot or 0) >= PILOT_OK_DB
               else (None, None))
    out["pilot_offset_hz"] = None if df is None else round(df, 4)
    out["pilot_phase_rms_rad"] = None if rms is None else round(rms, 3)
    out["clock_ppm"] = None if df is None else round(-df / PILOT_HZ * 1e6, 3)
    return out


def noise_report(iq, sample_rate, nfft=4096, n_spurs=8):
    """Noise floor, DC spike, I/Q imbalance and spurs of an empty frequency."""
    iq = np.asarray(iq)
    dc = complex(np.mean(iq))
    x = iq - dc
    p_noise = float(np.mean(np.abs(x) ** 2)) + 1e-20
    out = {
        "noise_dbfs": round(10 * np.log10(p_noise), 2),
        "dc_dbfs": round(20 * np.log10(abs(dc) + 1e-12), 2),
        "dc_over_noise_db": round(20 * np.log10(abs(dc) + 1e-12)
                                  - 10 * np.log10(p_noise), 2),
        "adc_counts": round(float(capture_health(iq, sample_rate)["adc_counts"]), 2),
    }
    c = np.mean(x ** 2) / p_noise
    out["image_rejection_db"] = round(float(20 * np.log10(abs(c) / 2 + 1e-12)), 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g, ph = estimate_iq_imbalance(x)
    out["iq_gain_db"] = round(float(g), 3)
    out["iq_phase_deg"] = round(float(ph), 3)
    out["iq_estimate_valid"] = not any(issubclass(i.category, RuntimeWarning)
                                       for i in w)
    f, p = psd(x, sample_rate, nfft=nfft)
    floor = float(np.median(p))
    # spurs: local maxima well above the floor, away from DC
    peak = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > floor + 10)
    idx = np.nonzero(peak)[0] + 1
    idx = idx[np.abs(f[idx]) > 2 * sample_rate / nfft]
    idx = idx[np.argsort(p[idx])[::-1][:n_spurs]]
    out["spurs"] = [{"offset_hz": round(float(f[i]), 1),
                     "above_floor_db": round(float(p[i] - floor), 1)}
                    for i in sorted(idx, key=lambda i: f[i])]
    # coarse band shape: 32 bins relative to the floor (shows the baseband
    # filter roll-off and any slope across the capture)
    edges = np.linspace(0, p.size, 33).astype(int)
    out["band_shape_db"] = [round(float(np.mean(p[a:b]) - floor), 1)
                            for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return out


# ===========================================================================
# capturing
# ===========================================================================
def _snap_baseband(sample_rate):
    from hackrfpy import constants as C
    target = sample_rate * C.BASEBAND_AUTO_FRACTION
    return min(C.BASEBAND_FILTER_BW_HZ, key=lambda o: abs(o - target))


class Radio:
    """The two ways this script gets samples from a board, both measured.

    ``raw_*`` runs hackrf_transfer directly with -B, so its own overrun
    counters come back. hackrfpy 1.2 does not pass -B or return those
    counters (see the report's notes), which is why this does not go through
    hackrfpy for the raw rows. ``hrf_*`` goes through hackrfpy's public API
    exactly as library users do.
    """

    def __init__(self, h, workdir, serial=None, log=print):
        self.h = h
        self.tmp = Path(workdir)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.serial = serial
        self.log = log
        self.has_raw = hasattr(h, "resolve") and hasattr(h, "validate_rx")
        self.stats_supported = None          # learnt on the first -B run

    # ---- raw hackrf_transfer --------------------------------------------
    def _argv(self, target, freq, rate, n, lna, vga, amp, stats):
        f, r, ln, vg = self.h.validate_rx(freq, rate, lna, vga)
        argv = [self.h.resolve("transfer")]
        if self.serial:
            argv += ["-d", str(self.serial)]
        argv += ["-r", target, "-f", str(int(f)), "-s", str(int(r)),
                 "-l", str(ln), "-g", str(vg), "-a", "1" if amp else "0",
                 "-b", str(int(_snap_baseband(r))), "-n", str(int(n))]
        if stats:
            argv.append("-B")
        return argv, {"freq": f, "rate": r, "lna": ln, "vga": vg,
                      "amp": bool(amp)}

    def _run_raw(self, target, freq, rate, n, gains, reader=None):
        use_b = self.stats_supported is not False
        stats = {}
        for attempt in range(3):
            argv, used = self._argv(target, freq, rate, n, gains["lna"],
                                    gains["vga"], gains["amp"], use_b)
            t0 = time.perf_counter()
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
            err_parts = []
            drain = threading.Thread(
                target=lambda sink=err_parts, p=proc: sink.append(p.stderr.read()),
                daemon=True)
            drain.start()
            try:
                payload = reader(proc.stdout) if reader else proc.stdout.read()
                proc.wait(timeout=n / rate + 20)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3)
                if proc.poll() is None:
                    proc.kill()
                raise
            drain.join(timeout=5)
            wall = time.perf_counter() - t0
            err = b"".join(err_parts).decode(errors="replace")
            text = err + (payload.decode(errors="replace")
                          if isinstance(payload, bytes) and target != "-" else "")
            if proc.returncode != 0 and use_b and _BAD_OPT_RE.search(text):
                self.stats_supported = False
                use_b = False
                self.log("   (this hackrf_transfer has no -B; overrun counts "
                         "unavailable)")
                continue
            if proc.returncode != 0 and "busy" in text.lower() and attempt < 2:
                time.sleep(1.0 + attempt)
                continue
            if use_b and self.stats_supported is None:
                self.stats_supported = True
            stats = parse_transfer_stats(text)
            stats["returncode"] = proc.returncode
            stats["wall_s"] = round(wall, 3)
            stats["stderr_tail"] = text.strip().splitlines()[-6:]
            return payload, stats, used
        raise RuntimeError("hackrf_transfer kept failing: "
                           + " | ".join(stats.get("stderr_tail", [])))

    def raw_file(self, freq, rate, n, gains, name="cap"):
        path = self.tmp / f"{name}.iq"
        _, stats, used = self._run_raw(str(path), freq, rate, n, gains,
                                       reader=lambda s: s.read())
        return path, stats, used

    def raw_pipe(self, freq, rate, n, gains):
        def read_all(stream):
            parts, need = [], 2 * int(n)
            have = 0
            while have < need:
                chunk = stream.read1(1 << 18) if hasattr(stream, "read1") \
                    else stream.read(1 << 18)
                if not chunk:
                    break
                parts.append(chunk)
                have += len(chunk)
            parts.append(stream.read())       # whatever is left, then EOF
            return b"".join(parts)
        data, stats, used = self._run_raw("-", freq, rate, n, gains,
                                          reader=read_all)
        return _decode(data[: 2 * int(n)]), stats, used, len(data) // 2

    # ---- hackrfpy's public API ------------------------------------------
    def hrf_capture(self, freq, rate, n, gains, name="hrf"):
        path = self.tmp / f"{name}.iq"
        t0 = time.perf_counter()
        res = self.h.capture(freq, rate, num_samples=int(n), out=str(path),
                             sigmf=False, lna=gains["lna"], vga=gains["vga"],
                             amp=gains["amp"])
        wall = time.perf_counter() - t0
        stats = None
        if isinstance(res, tuple) and len(res) == 3:   # (stdout, stderr, rc)
            stats = parse_transfer_stats(res[1])
            stats["wall_s"] = round(wall, 3)
        return path, stats, wall

    def hrf_array(self, freq, rate, n, gains):
        t0 = time.perf_counter()
        iq = self.h.capture_array(freq, rate, int(n), lna=gains["lna"],
                                  vga=gains["vga"], amp=gains["amp"])
        return np.asarray(iq), time.perf_counter() - t0

    def hrf_receiver(self, freq, rate, n, gains):
        if not hasattr(self.h, "open_receiver"):
            return None, None
        t0 = time.perf_counter()
        with self.h.open_receiver(freq, rate, lna=gains["lna"],
                                  vga=gains["vga"], amp=gains["amp"]) as rx:
            iq = rx.read(int(n))
        return np.asarray(iq), time.perf_counter() - t0

    # ---- one entry point the checks use ---------------------------------
    def file_capture(self, freq, rate, n, gains, name):
        """A file capture with stats when the tools allow it."""
        if self.has_raw:
            return self.raw_file(freq, rate, n, gains, name)
        path, stats, _ = self.hrf_capture(freq, rate, n, gains, name)
        return path, stats, {"freq": freq, "rate": rate, **gains}


def _decode(raw):
    a = np.frombuffer(raw[: len(raw) - len(raw) % 2], dtype=np.int8)
    return ((a[0::2].astype(np.float32) + 1j * a[1::2].astype(np.float32))
            / 128.0).astype(np.complex64)


def _encode(iq):
    """complex64 -> interleaved ci8, the exact inverse of _decode (and of
    hackrfpy's decode_iq): x128, round to nearest, clip to int8."""
    out = np.empty(2 * iq.size, dtype=np.int8)
    out[0::2] = np.clip(np.rint(iq.real * 128), -128, 127)
    out[1::2] = np.clip(np.rint(iq.imag * 128), -128, 127)
    return out.tobytes()


def _read_window(path, rate, max_secs, skip_secs=0.1):
    """Read up to max_secs from a ci8 file, skipping the start-up transient."""
    n_total = path.stat().st_size // 2
    start = min(int(skip_secs * rate), max(0, n_total - 1))
    count = min(n_total - start, int(max_secs * rate))
    raw = np.fromfile(path, dtype=np.int8, count=2 * count, offset=2 * start)
    return _decode(raw.tobytes()), n_total


# ===========================================================================
# saved data
# ===========================================================================
class Saver:
    """Writes the small ci8 snippets + SigMF sidecars the report points to."""

    def __init__(self, out_dir, env, enabled=True, snippet_ms=50):
        self.dir = Path(out_dir) / "iq"
        self.enabled = enabled
        self.snippet_ms = snippet_ms
        self.env = env
        self.files = []
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, name, iq_or_path, rate, used, note, secs=None, skip=0.1):
        """Save ``secs`` (default: the snippet length) of a capture."""
        if not self.enabled:
            return None
        secs = self.snippet_ms / 1000 if secs is None else secs
        n = int(secs * rate)
        if isinstance(iq_or_path, Path):
            total = iq_or_path.stat().st_size // 2
            start = min(int(skip * rate), max(0, total - n))
            raw = np.fromfile(iq_or_path, dtype=np.int8, count=2 * n,
                              offset=2 * start).tobytes()
        else:
            iq = np.asarray(iq_or_path)
            start = min(int(skip * rate), max(0, iq.size - n))
            raw = _encode(iq[start:start + n])
        data = self.dir / f"{name}.iq"
        data.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        meta = {
            "global": {
                "core:datatype": "ci8",
                "core:sample_rate": float(rate),
                "core:hw": "HackRF One" + (f" (serial {self.env.get('serial')})"
                                           if self.env.get("serial") else ""),
                "core:version": "1.0.0",
                "core:recorder": "sdr_dsp tools/hackrf_diagnostics.py "
                                 f"(hackrf-tools {self.env.get('tools_version')}, "
                                 f"firmware {self.env.get('firmware')})",
                "core:description": note,
                "core:extensions": [{"name": "hackrf", "version": "1.0.0",
                                     "optional": True}],
                "sdr_dsp:sha256": sha,
                "hackrf:lna_gain_db": used.get("lna"),
                "hackrf:vga_gain_db": used.get("vga"),
                "hackrf:amp_enabled": bool(used.get("amp")),
            },
            "captures": [{
                "core:sample_start": 0,
                "core:frequency": float(used.get("freq", 0.0)),
                "core:datetime": _dt.datetime.now(_dt.timezone.utc)
                                   .isoformat(timespec="seconds"),
            }],
            "annotations": [],
        }
        if self.env.get("simulated"):
            meta["global"]["core:description"] = "SIMULATED. " + note
        (self.dir / f"{name}.sigmf-meta").write_text(
            json.dumps(meta, indent=2) + "\n", newline="\n")
        rec = {"path": f"iq/{name}.iq", "bytes": len(raw), "sha256": sha,
               "seconds": round(len(raw) / 2 / rate, 4)}
        self.files.append(rec)
        return rec["path"]


# ===========================================================================
# checks
# ===========================================================================
def _check(cid, title):
    return {"id": cid, "title": title, "status": "PASS", "summary": "",
            "data": {}, "files": [], "notes": []}


def _worse(a, b):
    order = ["PASS", "SKIP", "WARN", "FAIL"]
    return a if order.index(a) >= order.index(b) else b


def _version(name):
    try:
        return _md.version(name)
    except _md.PackageNotFoundError:
        return None


def check_environment(h, args, out_dir):
    c = _check("environment", "Board, tools and software")
    env = {
        "simulated": bool(args.simulate),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "packages": {p: _version(p) for p in
                     ("sdr-dsp", "numpy", "scipy", "hackrfpy")},
        "disk_free_mb": round(shutil.disk_usage(out_dir).free / 1e6),
    }
    det = h.detect() if hasattr(h, "detect") else {}
    boards = det.get("boards") or []
    b0 = boards[0] if boards else {}
    env.update(
        ready=bool(det.get("ready")),
        tools_version=det.get("tools_version"),
        libhackrf_version=det.get("libhackrf_version"),
        boards=boards,
        serial=b0.get("serial"),
        firmware=b0.get("firmware"),
        hackrf_info_warnings=det.get("warnings") or [],
    )
    if hasattr(h, "info") and not args.simulate:
        with contextlib.suppress(Exception):
            env["hackrf_info"] = h.info(raw=True)
    c["data"] = env
    if not env["ready"]:
        c["status"] = "FAIL"
        c["summary"] = det.get("problem") or "no HackRF found"
        return c, env
    if len(boards) > 1 and not args.serial:
        c["status"] = "WARN"
        c["notes"].append("more than one board attached: pass --serial so "
                          "every capture uses the same one")
    if any(b.get("firmware_stale") for b in boards):
        c["status"] = "WARN"
        c["notes"].append("firmware predates 2021: update it (and "
                          "hackrf-tools) before trusting high-rate results")
    for w in env["hackrf_info_warnings"]:
        c["status"] = _worse(c["status"], "WARN")
        c["notes"].append(f"hackrf_info: {w}")
    c["summary"] = (f"{b0.get('name') or 'board'}, serial {env['serial']}, "
                    f"firmware {env['firmware']}, hackrf-tools "
                    f"{env['tools_version']}")
    return c, env


def _sweep(h, lo, hi):
    import preflight_collection as pf
    rows = h.sweep_collect(lo, hi, num_sweeps=4)
    return pf.spectrum_from_sweep(rows)


def check_band(h, args, radio):
    """Pick the station, the quiet spot and the gain, and record the sweep."""
    import preflight_collection as pf
    c = _check("band", "FM band, station and quiet frequency")
    lo, hi = pf.REGIONS[args.region]
    freqs, power = (np.array([]), np.array([]))
    if hasattr(h, "sweep_collect"):
        with contextlib.suppress(Exception):
            freqs, power = _sweep(h, lo - 2e6, hi)
    c["data"]["sweep_points"] = int(freqs.size)

    station, quiet, gains, scored = args.station, args.quiet, None, None
    if station is None or quiet is None:
        buf = _io.StringIO()
        ok, rep = pf.run_preflight(h, (lo, hi), candidates=args.candidates,
                                   out=buf)
        c["data"]["preflight_log"] = buf.getvalue().splitlines()
        best = rep.get("best") if ok else None     # preflight's own choice
        if station is None and best:
            station = best["freq"]
            gains = {k: best[k] for k in ("lna", "vga", "amp")}
        if quiet is None:
            quiet = rep.get("quiet_hz")
    if station is not None and gains is None:
        scored = pf.score_station(h, station)
        if scored and (scored.get("pilot_db") or 0) >= PILOT_OK_DB:
            gains = {k: scored[k] for k in ("lna", "vga", "amp")}
    if args.lna is not None:
        gains = {"lna": args.lna, "vga": args.vga, "amp": args.amp}

    if station is None:
        c["status"] = "FAIL"
        c["summary"] = ("no station with a stereo pilot was found; fix the "
                        "antenna or pass --station")
        return c, None, quiet, None, (freqs, power)
    if gains is None:
        gains = dict(DEFAULT_GAIN)
        c["status"] = "WARN"
        c["notes"].append("the gain search found no clean pilot at "
                          f"{station / 1e6:.2f} MHz; using lna 32 / vga 28")
    offset = choose_offset(freqs, power, station)
    c["data"].update(station_hz=station, quiet_hz=quiet, gains=gains,
                     offset_hz=offset)
    if quiet is None:
        c["status"] = _worse(c["status"], "WARN")
        c["notes"].append("no verified quiet frequency: the quiet check is "
                          "skipped (pass --quiet to force one)")
    c["summary"] = (f"station {station / 1e6:.2f} MHz at lna {gains['lna']} / "
                    f"vga {gains['vga']} / amp {'on' if gains['amp'] else 'off'}"
                    f"; quiet {'%.2f MHz' % (quiet / 1e6) if quiet else 'none'}")
    return c, station, quiet, gains, (freqs, power)


def choose_offset(freqs, power, station, offset=OFFSET_HZ):
    """Put the station on the side whose MIRROR slot is emptier.

    With the LO at station - offset the mirror of the station is at
    station - 2*offset; with the LO at station + offset it is at
    station + 2*offset. The orientation test needs that slot empty.
    Returns the offset of the station from the LO (+ or -).
    """
    if freqs is None or len(freqs) == 0:
        return offset

    def level(f):
        sel = np.abs(freqs - f) <= 100e3
        return float(np.max(power[sel])) if sel.any() else -np.inf
    below, above = level(station - 2 * offset), level(station + 2 * offset)
    return offset if below <= above else -offset


def _station_capture(radio, station, offset, rate, secs, gains, name):
    lo = station - offset
    path, stats, used = radio.file_capture(lo, rate, int(rate * secs), gains,
                                           name)
    return path, stats, used


def check_gain_ladder(radio, saver, station, offset, gains, quick):
    c = _check("gain_ladder", "Level and quality across LNA, VGA and amp")
    pts = []
    lnas = (0, 16, 32, 40) if quick else (0, 8, 16, 24, 32, 40)
    vgas = (8, 28, 48) if quick else (4, 12, 20, 28, 36, 44, 52, 62)
    for ln in lnas:
        pts.append({"lna": ln, "vga": gains["vga"], "amp": False})
    for vg in vgas:
        pts.append({"lna": gains["lna"], "vga": vg, "amp": False})
    pts.append({"lna": gains["lna"], "vga": gains["vga"], "amp": True})
    seen, rows = set(), []
    for g in pts:
        key = (g["lna"], g["vga"], g["amp"])
        if key in seen:
            continue
        seen.add(key)
        name = f"gain_l{g['lna']}_v{g['vga']}_a{int(g['amp'])}"
        path, stats, used = _station_capture(radio, station, offset, BASE_RATE,
                                             0.4, g, name)
        iq, _ = _read_window(path, BASE_RATE, 0.25)
        a = analyze_station(iq, BASE_RATE, offset, station)
        row = {**g, "adc_counts": a["adc_counts"],
               "clip_fraction": a["clip_fraction"], "rms_dbfs": a["rms_dbfs"],
               "pilot_db": a["pilot_db"],
               "power_dbfs_tools": _mean_power(stats)}
        rows.append(row)
        f = saver.save(name, path, BASE_RATE, used,
                       f"gain ladder point at the station "
                       f"({station / 1e6:.2f} MHz, tuned {offset / 1e3:+g} kHz "
                       f"off centre)")
        if f:
            c["files"].append(f)
        path.unlink(missing_ok=True)
    c["data"]["points"] = rows
    here = next((r for r in rows if (r["lna"], r["vga"], r["amp"])
                 == (gains["lna"], gains["vga"], gains["amp"])), None)
    clip_at = [r for r in rows if r["clip_fraction"] > 1e-3]
    if here and here["clip_fraction"] > 1e-3:
        c["status"] = "WARN"
        c["notes"].append("the chosen gain clips; lower it")
    c["summary"] = (f"{len(rows)} settings; clipping at {len(clip_at)} of them"
                    + (f"; chosen gain peaks at {here['adc_counts']:.0f}/128, "
                       f"pilot {here['pilot_db']} dB" if here else ""))
    return c


def _mean_power(stats):
    if not stats or not stats.get("seconds"):
        return None
    return round(float(np.mean([s["power_dbfs"] for s in stats["seconds"]])), 2)


def check_rate_ladder(radio, saver, station, offset, gains, rates, secs):
    c = _check("rate_ladder", "Sample rates: lost samples and quality")
    rows = []
    for rate in rates:
        n = int(rate * secs)
        name = f"rate_{rate / 1e6:g}Msps"
        try:
            path, stats, used = _station_capture(radio, station, offset, rate,
                                                 secs, gains, name)
        except Exception as e:                       # noqa: BLE001
            rows.append({"rate": rate, "error": str(e)})
            c["status"] = "FAIL"
            continue
        got = path.stat().st_size // 2
        iq, _ = _read_window(path, rate, min(0.5, secs))
        a = analyze_station(iq, rate, offset, station)
        row = {"rate": rate, "requested": n, "received": got,
               "short_by": n - got,
               "overruns": stats.get("overruns") if stats else None,
               "dropped_frames": stats.get("dropped_frames") if stats else None,
               "stalled": stats.get("stalled") if stats else None,
               "mb_per_s": [s["mb_per_s"] for s in (stats or {}).get("seconds", [])],
               "wall_s": stats.get("wall_s") if stats else None,
               "pilot_db": a["pilot_db"],
               "pilot_phase_rms_rad": a["pilot_phase_rms_rad"],
               "orientation": a["orientation"]["verdict"],
               "adc_counts": a["adc_counts"]}
        bad = []
        if row["short_by"] > 0:
            bad.append(f"{row['short_by']} samples short")
        if row["overruns"]:
            bad.append(f"{row['overruns']} overruns")
        if row["dropped_frames"]:
            bad.append(f"{row['dropped_frames']} dropped frames")
        if row["stalled"]:
            bad.append("stalled")
        if row["orientation"] == "mirrored":
            bad.append("I/Q mirrored")
        row["problems"] = bad
        rows.append(row)
        if bad:
            c["status"] = "FAIL"
        f = saver.save(name, path, rate, used,
                       f"rate ladder, {rate / 1e6:g} Msps, station "
                       f"{station / 1e6:.2f} MHz tuned {offset / 1e3:+g} kHz "
                       f"off centre")
        if f:
            c["files"].append(f)
        path.unlink(missing_ok=True)
    c["data"]["seconds_per_rate"] = secs
    c["data"]["rows"] = rows
    clean = [r["rate"] for r in rows if "error" not in r and not r["problems"]]
    if radio.stats_supported is False or not radio.has_raw:
        c["status"] = _worse(c["status"], "WARN")
        c["notes"].append("no overrun counts (hackrf_transfer -B unavailable): "
                          "lost samples can only be inferred from the pilot phase")
    c["summary"] = ("clean at " + (", ".join(f"{r / 1e6:g}" for r in clean)
                                   or "no rate") + " Msps")
    return c


def check_capture_paths(radio, saver, station, offset, gains, rates, secs):
    c = _check("capture_paths", "Every way of getting samples, compared")
    lo = station - offset
    rows = []
    for rate in rates:
        n = int(rate * secs)
        ways = []
        if radio.has_raw:
            ways += [("raw_file", "hackrf_transfer -> file (-B)"),
                     ("raw_pipe", "hackrf_transfer -> pipe (-B)")]
        ways += [("hrf_capture", "hackrfpy capture() -> file"),
                 ("hrf_array", "hackrfpy capture_array() (pipe)"),
                 ("hrf_receiver", "hackrfpy open_receiver().read() (pipe)")]
        for key, label in ways:
            row = {"rate": rate, "path": key, "label": label, "requested": n}
            try:
                stats, wall = None, None
                if key == "raw_file":
                    p, stats, used = radio.raw_file(lo, rate, n, gains,
                                                    f"path_{key}")
                    iq = _decode(p.read_bytes())
                    p.unlink(missing_ok=True)
                elif key == "raw_pipe":
                    iq, stats, used, _got = radio.raw_pipe(lo, rate, n, gains)
                elif key == "hrf_capture":
                    p, stats, wall = radio.hrf_capture(lo, rate, n, gains,
                                                       f"path_{key}")
                    iq = _decode(p.read_bytes())
                    p.unlink(missing_ok=True)
                elif key == "hrf_array":
                    iq, wall = radio.hrf_array(lo, rate, n, gains)
                else:
                    iq, wall = radio.hrf_receiver(lo, rate, n, gains)
                    if iq is None:
                        row["skipped"] = "this radio has no open_receiver"
                        rows.append(row)
                        continue
            except Exception as e:                   # noqa: BLE001
                row["error"] = f"{type(e).__name__}: {e}"
                rows.append(row)
                continue
            skip = int(0.1 * rate)
            a = analyze_station(iq[skip:], rate, offset, station)
            row.update(received=int(iq.size), short_by=n - int(iq.size),
                       overruns=stats.get("overruns") if stats else None,
                       wall_s=(stats or {}).get("wall_s", wall and round(wall, 3)),
                       pilot_db=a["pilot_db"],
                       pilot_phase_rms_rad=a["pilot_phase_rms_rad"],
                       orientation=a["orientation"], rms_dbfs=a["rms_dbfs"])
            rows.append(row)
            if rate == min(rates):
                f = saver.save(f"path_{key}_{rate / 1e6:g}Msps", iq, rate,
                               {"freq": lo, **gains},
                               f"capture-path comparison: {label}")
                if f:
                    c["files"].append(f)
    c["data"]["rows"] = rows
    c["data"]["seconds"] = secs
    # verdict: each path against the raw file (or hackrfpy's file capture)
    problems = []
    for rate in rates:
        rs = [r for r in rows if r["rate"] == rate and "orientation" in r]
        ref = next((r for r in rs if r["path"] in ("raw_file", "hrf_capture")),
                   None)
        for r in rs:
            why = []
            if r["short_by"] > 0:
                why.append(f"{r['short_by']} samples short")
            if r.get("overruns"):
                why.append(f"{r['overruns']} overruns")
            if r["orientation"]["verdict"] == "mirrored":
                why.append("I/Q mirrored")
            if ref is not None and r is not ref:
                base, mine = ref["pilot_phase_rms_rad"], r["pilot_phase_rms_rad"]
                if base is not None and mine is not None and mine > 2 * base + 0.05:
                    why.append(f"pilot phase wanders {mine} rad vs {base} on "
                               f"the file path (lost or repeated samples)")
                if (ref["pilot_db"] is not None and r["pilot_db"] is not None
                        and r["pilot_db"] < ref["pilot_db"] - 6):
                    why.append(f"pilot {r['pilot_db']} dB vs "
                               f"{ref['pilot_db']} dB on the file path")
            if why:
                r["problems"] = why
                problems.append(f"{r['label']} @ {rate / 1e6:g} Msps: "
                                + ", ".join(why))
    errors = [r for r in rows if "error" in r]
    if problems or errors:
        c["status"] = "FAIL"
    c["notes"] += problems + [f"{r['label']} @ {r['rate'] / 1e6:g} Msps: "
                              f"{r['error']}" for r in errors]
    c["summary"] = ("all paths agree" if not (problems or errors)
                    else f"{len(problems) + len(errors)} path problem(s)")
    return c


def check_frequency(radio, saver, station, offset, gains):
    c = _check("frequency", "Frequency accuracy (LO and sample clock)")
    path, stats, used = _station_capture(radio, station, offset, BASE_RATE,
                                         2.2, gains, "freq_ref")
    iq, _ = _read_window(path, BASE_RATE, 2.0)
    a = analyze_station(iq, BASE_RATE, offset, station)
    f = saver.save("station_reference_2Msps", path, BASE_RATE, used,
                   f"2 s reference of {station / 1e6:.2f} MHz at 2 Msps, tuned "
                   f"{offset / 1e3:+g} kHz off centre (station at "
                   f"{offset / 1e3:+g} kHz in the file)", secs=2.0)
    if f:
        c["files"].append(f)
    path.unlink(missing_ok=True)
    c["data"] = a
    lo_ppm, clk = a["lo_ppm"], a["clock_ppm"]
    if lo_ppm is None or clk is None:
        c["status"] = "WARN"
        c["summary"] = "pilot too weak to measure the sample clock"
        return c, a
    c["data"]["disagreement_ppm"] = round(lo_ppm - clk, 3)
    c["summary"] = (f"LO {lo_ppm:+.2f} ppm, sample clock {clk:+.2f} ppm "
                    f"(carrier offset {a['cfo_hz']:+.0f} Hz)")
    if max(abs(lo_ppm), abs(clk)) > 25:
        c["status"] = "WARN"
        c["notes"].append("more than 25 ppm off: outside a typical crystal's "
                          "tolerance, or the station itself is off")
    if abs(lo_ppm - clk) > 3:
        c["status"] = "WARN"
        c["notes"].append("LO and sample clock disagree by more than 3 ppm; "
                          "both come from one crystal, so suspect the "
                          "station's carrier or pilot, and repeat on another "
                          "station")
    return c, a


def check_quiet(radio, saver, quiet, gains):
    c = _check("quiet", "Noise floor, DC, I/Q balance and spurs")
    if quiet is None:
        c["status"] = "SKIP"
        c["summary"] = "no quiet frequency"
        return c
    path, stats, used = radio.file_capture(quiet, BASE_RATE,
                                           int(BASE_RATE * 0.7), gains,
                                           "quiet")
    iq, _ = _read_window(path, BASE_RATE, 0.5)
    r = noise_report(iq, BASE_RATE)
    f = saver.save("quiet_reference_2Msps", path, BASE_RATE, used,
                   f"0.5 s at {quiet / 1e6:.2f} MHz, a frequency the band "
                   f"sweep found empty, at the station's gain", secs=0.5)
    if f:
        c["files"].append(f)
    path.unlink(missing_ok=True)
    c["data"] = r
    c["summary"] = (f"noise {r['noise_dbfs']:.1f} dBFS, DC "
                    f"{r['dc_over_noise_db']:+.1f} dB over it, image rejection "
                    f"{r['image_rejection_db']:.1f} dB, {len(r['spurs'])} spurs")
    loud = [s for s in r["spurs"] if s["above_floor_db"] > 25]
    if loud:
        c["status"] = "WARN"
        c["notes"].append(f"{len(loud)} narrow signal(s) >25 dB over the floor:"
                          " either spurs or the spot is not quiet")
    if not r["iq_estimate_valid"]:
        c["status"] = "WARN"
        c["notes"].append("I/Q imbalance estimate unreliable here (something "
                          "non-noise-like dominates)")
    return c


def check_repeatability(radio, station, offset, gains, n_reps, label):
    rows = []
    for k in range(n_reps):
        t0 = time.perf_counter()
        path, stats, used = _station_capture(radio, station, offset, BASE_RATE,
                                             0.6, gains, f"rep_{label}_{k}")
        wall = time.perf_counter() - t0
        iq, _ = _read_window(path, BASE_RATE, 0.5)
        path.unlink(missing_ok=True)
        a = analyze_station(iq, BASE_RATE, offset, station)
        rows.append({"t_utc": _dt.datetime.now(_dt.timezone.utc)
                     .isoformat(timespec="seconds"),
                     "wall_s": round(wall, 3), "rms_dbfs": a["rms_dbfs"],
                     "pilot_db": a["pilot_db"], "cfo_hz": a["cfo_hz"],
                     "overruns": stats.get("overruns") if stats else None})
    return rows


def summarize_repeatability(first, last, station):
    c = _check("repeatability", "Repeatability and warm-up drift")

    def spread(rows, k):
        v = [r[k] for r in rows if r[k] is not None]
        return round(float(np.ptp(v)), 3) if v else None
    allr = first + last
    c["data"] = {"start": first, "end": last,
                 "rms_spread_db": spread(allr, "rms_dbfs"),
                 "pilot_spread_db": spread(allr, "pilot_db"),
                 "wall_s_per_0_6s_capture": round(float(np.median(
                     [r["wall_s"] for r in allr])), 3)}
    cf = [r["cfo_hz"] for r in first if r["cfo_hz"] is not None]
    cl = [r["cfo_hz"] for r in last if r["cfo_hz"] is not None]
    if cf and cl:
        drift = float(np.mean(cl) - np.mean(cf))
        c["data"]["cfo_drift_hz"] = round(drift, 2)
        c["data"]["cfo_drift_ppm"] = round(-drift / station * 1e6, 3)
    sp = c["data"]["rms_spread_db"]
    if sp is not None and sp > 1.0:
        c["status"] = "WARN"
        c["notes"].append("level varies by more than 1 dB between identical "
                          "captures (AGC-like behaviour, fading, or a loose "
                          "connection)")
    c["summary"] = (f"level spread {sp} dB, drift "
                    f"{c['data'].get('cfo_drift_hz', 'n/a')} Hz over the "
                    f"session, {c['data']['wall_s_per_0_6s_capture']} s wall "
                    f"per 0.6 s capture")
    return c


# ===========================================================================
# report
# ===========================================================================
def write_markdown(rep, path):
    L = []
    sim = rep["environment"].get("simulated")
    L.append("# HackRF diagnostics" + (" (SIMULATED)" if sim else ""))
    L.append("")
    L.append(f"- created: {rep['created_utc']} ({rep['duration_s']:.0f} s)")
    env = rep["environment"]
    L.append(f"- board: serial {env.get('serial')}, firmware "
             f"{env.get('firmware')}; hackrf-tools {env.get('tools_version')}")
    L.append(f"- host: {env.get('platform')}, Python {env.get('python')}; "
             + ", ".join(f"{k} {v}" for k, v in env["packages"].items()))
    L.append(f"- command: `{rep['command']}`")
    L.append("")
    L.append("| check | status | summary |")
    L.append("|---|---|---|")
    for c in rep["checks"]:
        L.append(f"| {c['title']} | **{c['status']}** | {c['summary']} |")
    L.append("")
    for c in rep["checks"]:
        L.append(f"## {c['title']} — {c['status']}")
        L.append("")
        L.append(c["summary"])
        for n in c["notes"]:
            L.append(f"- {n}")
        L.append("")
        d = c["data"]
        if c["id"] == "gain_ladder" and d.get("points"):
            L.append("| lna | vga | amp | peak counts | clip | rms dBFS | pilot dB |")
            L.append("|---|---|---|---|---|---|---|")
            for r in d["points"]:
                L.append(f"| {r['lna']} | {r['vga']} | {int(r['amp'])} | "
                         f"{r['adc_counts']} | {r['clip_fraction']:.4f} | "
                         f"{r['rms_dbfs']} | {r['pilot_db']} |")
            L.append("")
        if c["id"] == "rate_ladder" and d.get("rows"):
            L.append("| Msps | received/requested | overruns | MB/s | pilot dB "
                     "| pilot phase rms | I/Q | problems |")
            L.append("|---|---|---|---|---|---|---|---|")
            for r in d["rows"]:
                if "error" in r:
                    L.append(f"| {r['rate'] / 1e6:g} | error: {r['error']} "
                             "| | | | | | |")
                    continue
                L.append(f"| {r['rate'] / 1e6:g} | {r['received']}/"
                         f"{r['requested']} | {r['overruns']} | "
                         f"{', '.join(str(x) for x in r['mb_per_s']) or '-'} | "
                         f"{r['pilot_db']} | {r['pilot_phase_rms_rad']} | "
                         f"{r['orientation']} | {'; '.join(r['problems']) or '-'} |")
            L.append("")
        if c["id"] == "capture_paths" and d.get("rows"):
            L.append("| Msps | path | received/requested | overruns | pilot dB "
                     "| pilot phase rms | I/Q | wall s |")
            L.append("|---|---|---|---|---|---|---|---|")
            for r in d["rows"]:
                if "orientation" not in r:
                    L.append(f"| {r['rate'] / 1e6:g} | {r['label']} | "
                             f"{r.get('error') or r.get('skipped')} | | | | | |")
                    continue
                L.append(f"| {r['rate'] / 1e6:g} | {r['label']} | "
                         f"{r['received']}/{r['requested']} | {r['overruns']} | "
                         f"{r['pilot_db']} | {r['pilot_phase_rms_rad']} | "
                         f"{r['orientation']['verdict']} "
                         f"({r['orientation']['ratio_db']:+.0f} dB) | "
                         f"{r['wall_s']} |")
            L.append("")
        if c["id"] == "quiet" and d.get("spurs") is not None:
            L.append(f"- I/Q imbalance: {d['iq_gain_db']} dB, "
                     f"{d['iq_phase_deg']} deg")
            L.append("- spurs: " + (", ".join(
                f"{s['offset_hz'] / 1e3:+.1f} kHz (+{s['above_floor_db']} dB)"
                for s in d["spurs"]) or "none"))
            L.append("")
        if c["files"]:
            L.append("files: " + ", ".join(f"`{f}`" for f in c["files"]))
            L.append("")
    L.append("## Notes on method")
    L.append("")
    for n in rep["method_notes"]:
        L.append(f"- {n}")
    L.append("")
    Path(path).write_text("\n".join(L), newline="\n")


METHOD_NOTES = [
    "Station captures are tuned off-centre; 'I/Q' compares the power at the "
    "expected side with the mirror side. 'mirrored' means I and Q are "
    "swapped somewhere between the board and the analysis.",
    "Overruns come from hackrf_transfer -B: the board's buffer filled because "
    "the host did not read in time. Each one is samples lost on the board.",
    "Pilot phase rms is how far the 19 kHz pilot's phase wanders from a "
    "straight line: lost samples add steps to it. It depends on the station, "
    "so compare paths on the same station, and treat it as a hint: a gap of "
    "a whole number of pilot cycles leaves no step. The overrun count is the "
    "authority where it exists.",
    "LO ppm = -(carrier offset) / station frequency; clock ppm = -(pilot "
    "offset) / 19 kHz. Both assume the station is exactly on frequency; "
    "broadcast tolerances are looser than the board's, so a single station "
    "bounds rather than proves the accuracy.",
]


def make_bundle(out_dir, stamp, include_iq):
    zpath = Path(out_dir) / f"diagnostics_{stamp}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(out_dir).rglob("*")):
            if p.is_dir() or p == zpath or "tmp" in p.relative_to(out_dir).parts:
                continue
            if p.suffix == ".iq" and not include_iq:
                continue
            z.write(p, p.relative_to(out_dir).as_posix())
    return zpath


# ===========================================================================
# simulation (the tests drive this)
# ===========================================================================
def make_simulated_radio(ppm=7.0, pipe_drop_every_s=0.0):
    """A SimulatedRadio (from preflight) with a crystal error, a DC offset,
    a little I/Q imbalance, and optionally a pipe path that drops chunks."""
    import preflight_collection as pf

    class DiagSimRadio(pf.SimulatedRadio):
        def __init__(self):
            super().__init__({94.1e6: 8.0, 98.5e6: 25.0, 104.3e6: 0.9})
            self.ppm = ppm
            self.pipe_drop_every_s = pipe_drop_every_s

        def detect(self):
            return {"ready": True, "tools_version": "simulated",
                    "boards": [{"serial": "SIM0000", "name": "HackRF One (sim)",
                                "firmware": "simulated", "is_hackrf": True,
                                "firmware_stale": False}],
                    "warnings": []}

        def _synth(self, freq, rate, n, lna=16, vga=20, amp=False):
            e = self.ppm * 1e-6
            rng = np.random.default_rng(self.seed + int(freq) % 100003)
            n = int(n)
            t = np.arange(n) / rate
            g = 10 ** ((lna + (14 if amp else 0) + vga) / 20)
            iq = np.zeros(n, dtype=np.complex128)
            for f, counts in self.stations.items():
                off = (f - freq) - f * e        # LO error moves the station
                if abs(off) > rate / 2:
                    continue
                msg = (0.6 * np.sin(2 * np.pi * 600 / (1 + e) * t)
                       + 0.09 * np.sin(2 * np.pi * 19_000 / (1 + e) * t))
                ph = 2 * np.pi * (75e3 / (1 + e) * np.cumsum(msg) / rate
                                  + off * t)
                iq += counts * g * np.exp(1j * ph)
            iq += (self.noise_counts * 10 ** (vga / 20) + 0.7) * (
                rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
            iq += 1.5 + 0.8j                                   # LO leakage
            iq = iq + 0.02 * np.conj(iq)                       # I/Q imbalance
            iq /= 128.0
            lim = 127 / 128
            return (np.clip(iq.real, -1, lim)
                    + 1j * np.clip(iq.imag, -1, lim)).astype(np.complex64)

        def capture_array(self, freq, rate, n, lna=16, vga=20, amp=False, **k):
            iq = self._synth(freq, rate, n, lna, vga, amp)
            if self.pipe_drop_every_s:
                step, gap = int(self.pipe_drop_every_s * rate), 4096
                keep = np.ones(iq.size, bool)
                for s in range(step, iq.size, step):
                    keep[s:s + gap] = False
                iq = iq[keep]
                iq = np.concatenate([iq, self._synth(freq + 1, rate,
                                                     n - iq.size, lna, vga, amp)])
            return iq

        def capture(self, freq, rate, num_samples=None, out=None, lna=16,
                    vga=20, amp=False, sigmf=False, **k):
            iq = self._synth(freq, rate, int(num_samples), lna, vga, amp)
            i8 = np.empty(2 * iq.size, dtype=np.int8)
            i8[0::2] = np.clip(np.round(iq.real * 128), -128, 127)
            i8[1::2] = np.clip(np.round(iq.imag * 128), -128, 127)
            i8.tofile(out)
            return None

    return DiagSimRadio()


# ===========================================================================
# main
# ===========================================================================
def _parse_hz(s):
    return float(s)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Measure a HackRF One end to end (RECEIVE-ONLY).")
    p.add_argument("--station", type=_parse_hz, default=None,
                   help="known strong FM station, Hz (default: found by sweep)")
    p.add_argument("--quiet", type=_parse_hz, default=None,
                   help="an empty frequency, Hz (default: found by sweep)")
    p.add_argument("--region", choices=("americas", "world"),
                   default="americas")
    p.add_argument("--candidates", type=int, default=3)
    p.add_argument("--lna", type=int, default=None,
                   help="force the gain instead of searching (with --vga)")
    p.add_argument("--vga", type=int, default=28)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--rates", default="2,4,8,10,20",
                   help="Msps for the rate ladder (default 2,4,8,10,20)")
    p.add_argument("--rate-seconds", type=float, default=3.0,
                   help="length of each rate-ladder capture (default 3 s)")
    p.add_argument("--path-rates", default="2,8",
                   help="Msps for the capture-path comparison (default 2,8)")
    p.add_argument("--path-seconds", type=float, default=1.0)
    p.add_argument("--repeats", type=int, default=4,
                   help="captures at the start and end for repeatability")
    p.add_argument("--quick", action="store_true",
                   help="shorter ladders and captures (~1 minute)")
    p.add_argument("--skip", default="",
                   help="comma list of checks to skip: gain_ladder, "
                        "rate_ladder, capture_paths, frequency, quiet, "
                        "repeatability")
    p.add_argument("--out", type=Path, default=None,
                   help="output folder (default ./diagnostics/<timestamp>)")
    p.add_argument("--snippet-ms", type=int, default=50,
                   help="length of each saved IQ snippet (default 50 ms)")
    p.add_argument("--no-iq", action="store_true",
                   help="save no IQ at all, only the report")
    p.add_argument("--no-iq-in-bundle", action="store_true",
                   help="keep the IQ on disk but leave it out of the zip")
    p.add_argument("--serial", default=None,
                   help="board serial, when more than one is attached")
    p.add_argument("--tools-dir", default=None,
                   help="hackrf-tools folder, if not on PATH")
    p.add_argument("--simulate", action="store_true",
                   help="run against a simulated radio (no hardware)")
    args = p.parse_args(argv)

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or Path("diagnostics") / stamp
    out.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    rates = tuple(float(r) * 1e6 for r in args.rates.split(","))
    path_rates = tuple(float(r) * 1e6 for r in args.path_rates.split(","))
    rate_secs, path_secs, reps = args.rate_seconds, args.path_seconds, args.repeats
    if args.quick:
        rate_secs, path_secs, reps = min(rate_secs, 1.5), min(path_secs, 0.5), 2
    if args.simulate:                     # keep the synthetic data small
        rates = tuple(r for r in rates if r <= 10e6)
        rate_secs, path_secs = min(rate_secs, 0.3), min(path_secs, 0.3)
        reps = min(reps, 2)

    if args.simulate:
        h = make_simulated_radio()
        print("[SIMULATED radio: stations at 94.1, 98.5, 104.3 MHz, 7 ppm "
              "crystal error]\n")
    else:
        try:
            from hackrfpy import HackRF
        except ModuleNotFoundError:
            print("ERROR: hackrfpy is not installed:\n"
                  "    uv sync --extra examples-hackrf", file=sys.stderr)
            return 2
        h = HackRF(tools_dir=args.tools_dir, verbose=False,
                   serial=args.serial)

    t_start = time.perf_counter()
    rep = {"schema": SCHEMA,
           "created_utc": _dt.datetime.now(_dt.timezone.utc)
                            .isoformat(timespec="seconds"),
           "command": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None
                                                           else sys.argv[1:])),
           "checks": [], "method_notes": METHOD_NOTES}

    def step(title):
        print(f"\n== {title} ==", flush=True)

    def done(c):
        rep["checks"].append(c)
        print(f"   {c['status']}: {c['summary']}")
        for n in c["notes"]:
            print(f"   - {n}")

    step("environment")
    c_env, env = check_environment(h, args, out)
    rep["environment"] = env
    done(c_env)
    saver = Saver(out, env, enabled=not args.no_iq, snippet_ms=args.snippet_ms)
    radio = Radio(h, out / "tmp", serial=args.serial,
                  log=lambda s: print(s, flush=True))
    if args.simulate:
        radio.has_raw = False

    try:
        if c_env["status"] != "FAIL":
            step("band, station and quiet frequency")
            c_band, station, quiet, gains, (sf, sp) = check_band(h, args, radio)
            done(c_band)
            if len(sf):
                with open(out / "band_sweep.csv", "w", newline="\n") as fh:
                    fh.write("freq_hz,power_db\n")
                    for f, pw in zip(sf, sp, strict=True):
                        fh.write(f"{f:.0f},{pw:.2f}\n")
            if station is not None:
                offset = c_band["data"]["offset_hz"]
                first = []
                if "repeatability" not in skip:
                    step("repeatability (start)")
                    first = check_repeatability(radio, station, offset, gains,
                                                reps, "start")
                if "gain_ladder" not in skip:
                    step("gain ladder")
                    done(check_gain_ladder(radio, saver, station, offset,
                                           gains, args.quick))
                if "frequency" not in skip:
                    step("frequency accuracy")
                    done(check_frequency(radio, saver, station, offset,
                                         gains)[0])
                if "quiet" not in skip:
                    step("quiet frequency")
                    done(check_quiet(radio, saver, quiet, gains))
                if "rate_ladder" not in skip:
                    step("rate ladder")
                    done(check_rate_ladder(radio, saver, station, offset,
                                           gains, rates, rate_secs))
                if "capture_paths" not in skip:
                    step("capture paths")
                    done(check_capture_paths(radio, saver, station, offset,
                                             gains, path_rates, path_secs))
                if "repeatability" not in skip:
                    step("repeatability (end)")
                    last = check_repeatability(radio, station, offset, gains,
                                               reps, "end")
                    done(summarize_repeatability(first, last, station))
    except KeyboardInterrupt:
        rep["interrupted"] = True
        print("\n[interrupted: writing what was measured so far]")
    finally:
        shutil.rmtree(out / "tmp", ignore_errors=True)

    rep["duration_s"] = round(time.perf_counter() - t_start, 1)
    rep["hackrf_transfer_B"] = radio.stats_supported
    rep["files"] = saver.files
    overall = "PASS"
    for c in rep["checks"]:
        overall = _worse(overall, c["status"])
    rep["overall"] = overall
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=_jsonable)
                                     + "\n", newline="\n")
    write_markdown(rep, out / "report.md")
    z = make_bundle(out, stamp, include_iq=not args.no_iq_in_bundle)
    print(f"\n== {overall} ==  report: {out / 'report.md'}")
    print(f"   bundle to send back: {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return 0 if overall in ("PASS", "WARN") else 1


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main())
