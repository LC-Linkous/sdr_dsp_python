#! /usr/bin/python3
"""bench_session.py -- the bench measurements that are still missing, in one go.

RECEIVE-ONLY: nothing here transmits or touches firmware. Run from sdr_dsp/:

    uv run python tools/bench_session.py --station 95.1e6
    uv run python tools/bench_session.py --station 95.1e6 --antenna-off --ism433
    uv run python tools/bench_session.py --simulate          # no radio

Then LISTEN to live_mono.wav and stereo.wav, and send back the zip it prints.

The parts (each one a check in report.json / report.md):

  live_stream  N seconds (default 20) of open_receiver().blocks() through the
               live listener's own chain (examples/live_fm_listen.FMStream),
               processed block by block as it arrives, exactly as the live
               example does, written to live_mono.wav. Measured: processing
               time per block against the block's duration (does the chain
               keep up on this computer?), samples received against the wall
               clock, the board's overrun count, and hackrfpy's newline repair.
               The first few seconds of raw IQ are kept and decoded offline by
               examples/fm_receiver.py --stereo into stereo.wav, with the
               pilot phase continuity, the stereo side/mono ratio, and the
               38 kHz (stereo) and 57 kHz (RDS) subcarrier levels.
  gain_model   The assumption the gain search rests on (core.gain_search):
               signal quality improves with LNA gain and the amp, until
               clipping, and NOT with VGA gain. Measured on up to --stations
               received stations of different strengths, pilot excess on an
               LNA / amp / VGA grid. So far this has only been checked on FM at
               one location.
  quiet        A wider search for an empty frequency, 76-108 MHz (below the FM
               band is often clear), each candidate captured and verified at
               the station's gain; the full noise / DC / I/Q / spur report of
               the first one that is really empty.
  antenna_off  (--antenna-off; asks you to unplug the antenna, then to plug it
               back in) The quiet and station captures again with no antenna:
               the receiver's own noise floor against what the antenna brings.
  ism433       (--ism433; asks you to press a 433 MHz remote -- garage, car
               key, doorbell, weather station) Five seconds at 433.92 MHz; the
               bursts found, and the strongest saved as a real OOK recording
               for decoder tests.

Output (in --out, default ./bench/<timestamp>/): report.json, report.md,
live_mono.wav, stereo.wav, iq/ (ci8 + SigMF sidecars with sha256), the
sweep, and bench_<timestamp>.zip. Needs hackrfpy >= 1.3.1 and hackrf-tools
(not for --simulate).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "examples"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hackrf_diagnostics as diag          # noqa: E402  (sibling tool)
import preflight_collection as pf          # noqa: E402

from sdr_dsp.core import (                 # noqa: E402
    capture_health,
    estimate_symbol_rate,
    fm_demod,
    fm_pilot_excess_db,
    fm_stereo_decode,
    ook_envelope,
    ook_slice,
    psd,
)

SCHEMA = "sdr_dsp.bench_session/1"
RATE = 2_000_000
PILOT_OK_DB = diag.PILOT_OK_DB
GRID_COUNTS = 45                  # gain grid's centre ADC level (peak counts)
AMP_DB = 14                       # the amp's gain; bench runs: 95.1 MHz 9 -> 45
                                  # counts, 97.9 MHz 12 -> 59 (~14 dB)
LIVE_BLOCK = 250_000              # the live listener's block (0.125 s)
FM_BAND = (88e6, 108e6)
QUIET_BAND = (76e6, 108e6)
ISM_FREQ = 433.92e6


def _rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def _band_db(f, p, lo, hi):
    sel = (f >= lo) & (f < hi)
    return float(10 * np.log10(np.mean(10 ** (p[sel] / 10)))) if sel.any() else None


# ===========================================================================
# measurements (pure)
# ===========================================================================
def composite_report(iq, rate):
    """Stereo and RDS health of a station centred in the capture.

    Demodulates the channel to the FM composite (500 kHz) and reports levels
    above the composite's own floor (100-120 kHz, above every subcarrier):
      pilot_db  19 kHz +/-200 Hz
      stereo_db 23-53 kHz, the L-R double sideband around 38 kHz
      rds_db    57 kHz +/-2.4 kHz
    plus the decoded side/mono ratio (0 for a mono station) and the pilot
    phase continuity (diag.pilot_track; ~0.01 rad on a clean strong station).
    """
    x, r = diag.channelize(iq, rate, 0.0)
    comp = fm_demod(x, r, 75e3)
    f, p = psd(comp - np.mean(comp), r, nfft=8192)
    floor = _band_db(f, p, 100e3, 120e3)
    out = {"composite_rate": r}
    for key, lo, hi in (("pilot_db", 18.8e3, 19.2e3),
                        ("stereo_db", 23e3, 53e3),
                        ("rds_db", 54.6e3, 59.4e3)):
        v = _band_db(f, p, lo, hi)
        out[key] = None if v is None or floor is None else round(v - floor, 1)
    try:
        left, right = fm_stereo_decode(comp, r)
        n = len(left) // 10                 # skip the decoder's settling
        mono, side = (left + right)[n:] / 2, (left - right)[n:] / 2
        out["side_over_mono"] = round(_rms(side) / (_rms(mono) + 1e-12), 3)
    except Exception as e:                  # noqa: BLE001
        out["side_over_mono"] = None
        out["stereo_error"] = f"{type(e).__name__}: {e}"
    _, rms = diag.pilot_track(x, r)
    out["pilot_phase_rms_rad"] = None if rms is None else round(rms, 4)
    return out


def audio_tilt_db(audio, rate):
    """Low (100 Hz-3 kHz) minus mid (8-15 kHz) level of demodulated audio:
    program audio leans low (positive), demodulated noise does not."""
    f, p = psd(np.asarray(audio, dtype=np.float64), rate, nfft=4096)
    lo, hi = _band_db(f, p, 100, 3_000), _band_db(f, p, 8_000, 15_000)
    return None if lo is None or hi is None else round(lo - hi, 1)


def channel_emptiness(iq, rate, half_bw=100e3, nfft=4096):
    """How much the centre channel stands above the capture's noise floor,
    with the DC offset removed and the DC bins left out.

    capture_health's channel check cannot be used to call a frequency empty
    on a HackRF: the LO leakage sits in the centre channel and reads as a
    carrier (it passed an empty 103.7 MHz on the bench). Returns
    (channel_excess_db, strongest_narrow_signal_db), both relative to the
    median of the whole spectrum.
    """
    x = np.asarray(iq) - np.mean(iq)
    f, p = psd(x, rate, nfft=nfft)
    floor = float(np.median(p))
    ch = (np.abs(f) <= half_bw) & (np.abs(f) > 3 * rate / nfft)
    excess = float(10 * np.log10(np.mean(10 ** (p[ch] / 10)))) - floor
    return round(excess, 2), round(float(np.max(p[ch]) - floor), 1)


def quiet_enough(channel_excess_db, narrow_db, clip_fraction, pilot_db):
    """Is this frequency empty enough to be a negative control?

    Judged on BROADBAND energy in the channel. A narrow line 10-25 dB up is
    usually the receiver's own spur: the bench board shows one at 96.0 MHz,
    +18.6 dB, with no antenna attached, and the first version of this check
    rejected every candidate for lines like it. A spur is there at any
    frequency, so it cannot disqualify a negative control; stronger than
    25 dB is treated as a real carrier.
    """
    return (channel_excess_db < 2.0 and narrow_db < 25.0 and clip_fraction < 1e-3
            and (pilot_db is None or pilot_db < PILOT_OK_DB))


def find_bursts(iq, rate, win_s=1e-3, above_db=10.0, gap_s=0.02):
    """Bursts = runs of 1 ms windows more than above_db over the median."""
    w = max(1, int(win_s * rate))
    n = (len(iq) // w) * w
    pw = np.mean(np.abs(iq[:n].reshape(-1, w)) ** 2, axis=1)
    floor = float(np.median(pw)) + 1e-20
    hot = 10 * np.log10(pw / floor) > above_db
    bursts, start = [], None
    for k, h in enumerate(np.append(hot, False)):
        if h and start is None:
            start = k
        elif not h and start is not None:
            seg = pw[start:k]
            bursts.append({"start_s": round(start * win_s, 4),
                           "dur_ms": round((k - start) * win_s * 1e3, 1),
                           "peak_db": round(float(10 * np.log10(seg.max() / floor)), 1)})
            start = None
    # one key press is a train of OOK pulses: merge pulses closer than gap_s
    merged = []
    for b in bursts:
        if merged and b["start_s"] - (merged[-1]["start_s"]
                                      + merged[-1]["dur_ms"] / 1e3) < gap_s:
            m = merged[-1]
            m["dur_ms"] = round((b["start_s"] - m["start_s"]) * 1e3 + b["dur_ms"], 1)
            m["peak_db"] = max(m["peak_db"], b["peak_db"])
            m["pulses"] += 1
        else:
            merged.append({**b, "pulses": 1})
    return merged


def _even(v):
    return int(max(0, min(62, round(v / 2) * 2)))


def drive_vga(measure, vga, target=None, tries=3):
    """Walk the VGA until ``measure(vga)["adc_counts"]`` is near ``target``.

    ADC counts scale with gain, so each probe moves the VGA by
    20*log10(target/counts) (12 dB down from a clipped capture). Returns
    (vga, last row).
    """
    target = target or GRID_COUNTS
    vga, row = _even(vga), None
    for _ in range(tries):
        row = measure(vga)
        n = row["adc_counts"]
        if row["clip_fraction"] >= 1e-3 or n >= 127:
            step = -12.0
        elif n > 0:
            step = 20 * np.log10(target / n)
        else:
            step = 20.0
        if abs(step) < 3:
            break
        nv = _even(vga + step)
        if nv == vga:
            break
        vga = nv
    return vga, row


def gain_effects(rows):
    """Summarize one station's LNA / amp / VGA grid.

    Only points with a usable ADC level count (20-110 peak counts, no
    clipping): an under-driven or clipped point measures the ADC, not the
    front end. The first bench run (2026-12-23) put the floor there: the
    pilot kept rising with VGA up to ~10-20 counts, then went flat.
    """
    ok = [r for r in rows if 20 <= r["adc_counts"] <= 110 and r["clip_fraction"] < 1e-3
          and r["pilot_db"] is not None]

    def spread(pts, key):
        if len(pts) < 2:
            return None
        pts = sorted(pts, key=lambda r: r[key])
        return round(pts[-1]["pilot_db"] - pts[0]["pilot_db"], 1)
    vga = [r for r in ok if r["series"] == "vga"]
    lna = [r for r in ok if r["series"] == "lna" and not r["amp"]]
    amp_on = [r for r in ok if r["series"] == "amp"]
    amp_off = [r for r in lna if amp_on and r["lna"] == amp_on[0]["lna"]]
    return {
        "usable_points": len(ok),
        "pilot_change_over_lna_db": spread(lna, "lna"),
        "pilot_change_over_vga_db": spread(vga, "vga"),
        "vga_pilot_range_db": (round(max(r["pilot_db"] for r in vga)
                                     - min(r["pilot_db"] for r in vga), 1)
                               if len(vga) >= 2 else None),
        "amp_effect_db": (round(amp_on[0]["pilot_db"] - amp_off[0]["pilot_db"], 1)
                          if amp_on and amp_off else None),
    }


# ===========================================================================
# radio helpers
# ===========================================================================
def _open_kw(h):
    import inspect
    try:
        params = inspect.signature(h.open_receiver).parameters
    except (TypeError, ValueError, AttributeError):
        return {}
    return {"buffer_stats": True} if "buffer_stats" in params else {}


def _capture(radio, freq, secs, gains, name, keep=0.5):
    path, stats, used = radio.file_capture(freq, RATE, int(RATE * (secs + 0.1)),
                                           gains, name)
    iq, _ = diag._read_window(path, RATE, keep)
    return path, iq, stats, used


def _prompt(text, interactive=True):
    if not interactive:
        return
    input(f"\n   >>> {text}, then press Enter ")


# ===========================================================================
# checks
# ===========================================================================
def check_live(h, saver, out, station, gains, secs, raw_secs):
    from hackrf_capture import reblock
    from live_fm_listen import FMStream
    c = diag._check("live_stream", "Live stream through the live chain")
    stream = FMStream(sample_rate=RATE)
    raw_n = int(raw_secs * RATE)
    audio, proc, sizes, pieces, raw, got = [], [], [], [], [], 0
    kw = _open_kw(h)

    def counted(it):
        for p in it:
            pieces.append(len(p))
            yield p
    t0 = time.perf_counter()
    with h.open_receiver(station, RATE, lna=gains["lna"], vga=gains["vga"],
                         amp=gains["amp"], read_samples=LIVE_BLOCK, **kw) as rx:
        # the chain gets LIVE_BLOCK blocks, as HackRFCapture gives the live
        # listener; hackrfpy's own pieces (~2,500 samples on Windows) are
        # only counted (bench run 2, 2026-12-24: the chain on the raw
        # pieces used 63 % of real time)
        for blk in reblock(counted(rx.blocks()), LIVE_BLOCK):
            t1 = time.perf_counter()
            audio.append(stream.process(blk))
            proc.append(time.perf_counter() - t1)
            sizes.append(len(blk))
            if got < raw_n:
                raw.append(np.asarray(blk[: raw_n - got]))
            got += len(blk)
            if got >= secs * RATE:
                break
        wall = time.perf_counter() - t0
    stats = dict(getattr(rx, "transfer_stats", None) or {}) or None
    repair = getattr(rx, "newline_repair", None)
    audio = np.concatenate(audio) if audio else np.zeros(0)
    aud_rate = stream.audio_rate
    # the first half second is the chain filling its delay lines
    trim = audio[int(0.5 * aud_rate):]
    diag_wav = out / "live_mono.wav"
    from sdr_dsp.sinks import write_wav
    if trim.size:
        write_wav(str(diag_wav), trim, aud_rate)
        c["files"].append(diag_wav.name)
    # time each block against its own length (the last may be short)
    durs = np.asarray(sizes, dtype=float) / RATE
    block_s = float(np.median(durs)) if sizes else LIVE_BLOCK / RATE
    d = {
        "seconds_requested": secs, "samples": got,
        "seconds_received": round(got / RATE, 3), "wall_s": round(wall, 3),
        "block_s": round(block_s, 6), "blocks": len(proc),
        "block_samples_median": int(np.median(sizes)) if sizes else None,
        "pipe_pieces": len(pieces),
        "pipe_piece_samples_median": int(np.median(pieces)) if pieces else None,
        "proc_ms_mean": round(1e3 * float(np.mean(proc)), 2) if proc else None,
        "proc_ms_max": round(1e3 * float(np.max(proc)), 2) if proc else None,
        "realtime_load": round(float(np.sum(proc)) / (got / RATE), 3) if got else None,
        "late_blocks": int(np.sum(np.asarray(proc) > durs)) if sizes else 0,
        "overruns": stats.get("overruns") if stats else None,
        "newline_repair": repair,
        "audio_tilt_db": audio_tilt_db(trim, aud_rate) if trim.size else None,
    }
    c["data"] = d
    rawiq = np.concatenate(raw) if raw else np.zeros(0, np.complex64)
    f = saver.save("live_raw", rawiq, RATE, {"freq": station, **gains},
                   f"first {raw_secs:g} s of the live stream (open_receiver"
                   f".blocks()), {station / 1e6:.2f} MHz centred", secs=raw_secs,
                   skip=0.0)
    if f:
        c["files"].append(f)
        c["data"]["composite"] = composite_report(rawiq, RATE)
        st = out / "stereo.wav"
        r = subprocess.run([sys.executable, str(HERE.parent / "examples" / "fm_receiver.py"),
                            str(out / f), "--stereo", "--out", str(st)],
                           capture_output=True, text=True, timeout=300)
        c["data"]["fm_receiver_log"] = (r.stdout + r.stderr).strip().splitlines()[-12:]
        if r.returncode == 0 and st.exists():
            c["files"].append(st.name)
        else:
            c["status"] = "WARN"
            c["notes"].append("fm_receiver.py --stereo did not write stereo.wav")
    # verdicts
    # one slow block is absorbed by the pipe and hackrf_transfer's buffers;
    # what matters is the average load and whether samples were lost
    if d["late_blocks"]:
        c["notes"].append(f"{d['late_blocks']} of {d['blocks']} blocks took longer "
                          f"to process than they last (buffered; see overruns)")
    if d["realtime_load"] and d["realtime_load"] > 0.5:
        c["status"] = diag._worse(c["status"], "WARN")
        c["notes"].append(f"the chain used {d['realtime_load']:.0%} of real time "
                          f"on {d['block_samples_median']}-sample blocks: it is "
                          f"near its limit on this computer")
    if d["overruns"]:
        c["status"] = "FAIL"
        c["notes"].append(f"{d['overruns']} overruns: samples were lost while "
                          f"streaming (the count includes the moment between "
                          f"the last block and close)")
    comp = c["data"].get("composite") or {}
    if (comp.get("pilot_phase_rms_rad") or 0) > 0.1:
        c["status"] = "FAIL"
        c["notes"].append(f"pilot phase wanders {comp['pilot_phase_rms_rad']} rad "
                          f"in the raw stream: lost or damaged samples")
    if d["audio_tilt_db"] is not None and d["audio_tilt_db"] < 4:
        c["status"] = diag._worse(c["status"], "WARN")
        c["notes"].append("the live audio has no low-frequency tilt: it may be "
                          "noise (is the station received?)")
    c["summary"] = (f"{d['seconds_received']} s streamed, chain load "
                    f"{d['realtime_load']} of real time, {d['late_blocks']} late "
                    f"blocks, overruns {d['overruns']}; side/mono "
                    f"{comp.get('side_over_mono')}, RDS {comp.get('rds_db')} dB")
    return c


def check_gain_model(radio, station, freqs, power, max_stations, quick):
    c = diag._check("gain_model", "Gain model: LNA, amp and VGA vs signal quality")
    # candidates from the sweep, refined, scored at collection gains
    cand = [f for f, _ in pf.find_stations(freqs, power)
            if FM_BAND[0] <= f < FM_BAND[1]] if len(freqs) else []
    seen, scored = [], []
    for f0 in [station] + cand[: 3 * max_stations]:
        f = pf.refine_station(radio.h, f0) if f0 != station else f0
        if any(abs(f - g) < 250e3 for g in seen):
            continue
        seen.append(f)
        path, iq, _, _ = _capture(radio, f - diag.OFFSET_HZ, 0.3,
                                  dict(diag.DEFAULT_GAIN), "gm_probe")
        path.unlink(missing_ok=True)
        a = diag.analyze_station(iq, RATE, diag.OFFSET_HZ, f)
        if (a["pilot_db"] or 0) >= PILOT_OK_DB:
            scored.append((f, a["pilot_db"]))
        if len(scored) >= 3 * max_stations:
            break
    if not scored:
        c["status"] = "SKIP"
        c["summary"] = "no received station to measure on"
        return c
    # strongest, weakest and in between: a weak station shows gain effects a
    # strong one hides (its pilot excess saturates)
    scored.sort(key=lambda s: -s[1])
    picks = [scored[i] for i in sorted(set(np.linspace(0, len(scored) - 1,
                                                       min(max_stations, len(scored)))
                                           .round().astype(int)))]
    results = []
    for f, p0 in picks:
        def probe(series, ln, vg, amp, f=f):
            g = {"lna": ln, "vga": vg, "amp": amp}
            path, iq, _, _ = _capture(radio, f - diag.OFFSET_HZ, 0.3, g,
                                      f"gm_{series}")
            path.unlink(missing_ok=True)
            a = diag.analyze_station(iq, RATE, diag.OFFSET_HZ, f)
            return {"series": series, **g, "adc_counts": a["adc_counts"],
                    "clip_fraction": a["clip_fraction"], "pilot_db": a["pilot_db"]}
        # Centre on this station's working LNA, without the amp, and find
        # the VGA that drives the ADC to ~GRID_COUNTS. Bench run 2
        # (2026-12-24) centred on the search's gain (VGA 8 + amp on 95.1
        # MHz); without the amp every LNA point then sat at 2-9 counts and
        # measured the ADC, not the LNA.
        s = pf.score_station(radio.h, f, refine=False) or {}
        bl = int(s.get("lna", 24)) // 8 * 8
        bv, _ = drive_vga(lambda vg, bl=bl: probe("drive", bl, vg, False),
                          int(s.get("vga", 20)) + (AMP_DB if s.get("amp") else 0))
        # LNA and amp points hold the total gain, so the ADC level stays put
        # and only the front end's noise figure changes
        lnas = sorted({max(0, min(40, bl + d)) // 8 * 8
                       for d in ((-16, 0, 16) if quick else (-24, -16, -8, 0, 8, 16))}
                      | {bl})
        vgas = sorted({max(0, min(62, bv + d)) // 2 * 2
                       for d in ((-12, 0, 12) if quick else (-18, -12, -6, 0, 6, 12, 18))})
        grid = ([("lna", ln, _even(bv - (ln - bl)), False) for ln in lnas]
                + [("vga", bl, vg, False) for vg in vgas]
                + [("amp", bl, _even(bv - AMP_DB), True)])
        rows = [probe(*pt) for pt in grid]
        eff = gain_effects(rows)
        results.append({"freq_hz": f, "pilot_at_32_28_db": round(p0, 1),
                        "working_gain": {"lna": bl, "vga": bv},
                        "search_gain": {k: s.get(k) for k in ("lna", "vga", "amp")},
                        "effects": eff, "points": rows})
        if eff["usable_points"] < 3:
            c["notes"].append(f"{f / 1e6:.1f} MHz: only {eff['usable_points']} grid "
                              f"points had a usable ADC level; not enough to judge")
        v = eff["vga_pilot_range_db"]
        if v is not None and v > 6:
            c["status"] = "WARN"
            c["notes"].append(f"{f / 1e6:.1f} MHz: pilot moved {v} dB across VGA "
                              f"settings with a usable ADC level; the model says "
                              f"VGA should not change it")
    c["data"]["stations"] = results
    c["summary"] = "; ".join(
        f"{r['freq_hz'] / 1e6:.1f} MHz: LNA {r['effects']['pilot_change_over_lna_db']}"
        f" dB, VGA range {r['effects']['vga_pilot_range_db']} dB, amp "
        f"{r['effects']['amp_effect_db']} dB" for r in results)
    return c


def check_quiet_wide(radio, saver, h, gains, tries):
    c = diag._check("quiet", "Quiet frequency, 76-108 MHz")
    try:
        freqs, power = pf.sweep_band(h, *QUIET_BAND)
    except Exception as e:                   # noqa: BLE001
        c["status"] = "SKIP"
        c["summary"] = f"sweep failed: {e}"
        return c, None, (np.array([]), np.array([]))
    keep = (freqs >= QUIET_BAND[0]) & (freqs < QUIET_BAND[1])
    freqs, power = freqs[keep], power[keep]
    exclude = list(pf.find_stations(freqs, power))
    found, tried = None, []
    for k in range(tries):
        cand = pf.find_quiet(freqs, power, exclude)
        if cand is None:
            break
        path, iq, _, used = _capture(radio, cand, 0.6, gains, f"quiet_{k}")
        hl = capture_health(iq, RATE)
        pil = fm_pilot_excess_db(iq, RATE)
        rpt = diag.noise_report(iq, RATE)
        excess, narrow = channel_emptiness(iq, RATE)
        empty = quiet_enough(excess, narrow, hl["clip_fraction"], pil)
        tried.append({"freq_hz": cand, "verdict": hl["verdict"],
                      "adc_counts": round(float(hl["adc_counts"]), 1),
                      "pilot_db": None if pil is None else round(pil, 1),
                      "channel_excess_db": excess, "narrow_signal_db": narrow,
                      "empty": empty})
        if empty:
            found = cand
            f = saver.save("quiet_reference", path, RATE, used,
                           f"0.5 s at {cand / 1e6:.2f} MHz, verified empty at "
                           f"the station's gain", secs=0.5)
            c["data"]["noise"] = rpt
            if f:
                c["files"].append(f)
            path.unlink(missing_ok=True)
            break
        path.unlink(missing_ok=True)
        exclude.append((cand, 0.0))
    c["data"]["candidates"] = tried
    c["data"]["quiet_hz"] = found
    if found is None:
        c["status"] = "WARN"
        c["summary"] = f"no empty frequency among {len(tried)} candidates"
    else:
        r = c["data"]["noise"]
        c["summary"] = (f"{found / 1e6:.2f} MHz: noise {r['noise_dbfs']} dBFS, "
                        f"DC {r['dc_over_noise_db']:+.1f} dB, image rejection "
                        f"{r['image_rejection_db']} dB")
    return c, found, (freqs, power)


def check_antenna_off(radio, saver, station, quiet, gains, on_noise, interactive):
    c = diag._check("antenna_off", "No antenna: the receiver's own floor")
    _prompt("Unplug the ANTENNA from the HackRF (leave USB connected)", interactive)
    try:
        rows = {}
        for name, f in (("quiet", quiet or station + 1e6), ("station", station)):
            path, iq, _, used = _capture(radio, f, 0.6, gains, f"noant_{name}")
            r = diag.noise_report(iq, RATE)
            rows[name] = {"freq_hz": f, "noise_dbfs": r["noise_dbfs"],
                          "dc_dbfs": r["dc_dbfs"], "adc_counts": r["adc_counts"],
                          "pilot_db": (None if (p := fm_pilot_excess_db(iq, RATE)) is None
                                       else round(p, 1)),
                          "spurs": r["spurs"]}
            fp = saver.save(f"no_antenna_{name}", path, RATE, used,
                            f"antenna disconnected, {f / 1e6:.2f} MHz", secs=0.25)
            if fp:
                c["files"].append(fp)
            path.unlink(missing_ok=True)
    finally:
        _prompt("Plug the antenna BACK IN", interactive)
    c["data"] = rows
    if on_noise is not None:
        c["data"]["antenna_adds_db"] = round(on_noise - rows["quiet"]["noise_dbfs"], 2)
    if (rows["station"]["pilot_db"] or 0) >= PILOT_OK_DB:
        c["status"] = "WARN"
        c["notes"].append("the station's pilot is still there with no antenna: "
                          "it is leaking in (strong local signal or a cable)")
    c["summary"] = (f"floor {rows['quiet']['noise_dbfs']} dBFS without the "
                    f"antenna" + (f"; the antenna adds {c['data']['antenna_adds_db']} dB"
                                  if on_noise is not None else ""))
    return c


def check_ism(radio, saver, interactive, secs=5.0):
    c = diag._check("ism433", "433.92 MHz remote (OOK)")
    _prompt("Get a 433 MHz remote ready. After Enter, press it a few times "
            f"during the next {secs:g} seconds", interactive)
    g = {"lna": 24, "vga": 20, "amp": False}
    path, stats, used = radio.file_capture(ISM_FREQ, RATE, int(RATE * secs), g,
                                           "ism")
    iq, _ = diag._read_window(path, RATE, secs, skip_secs=0.0)
    bursts = find_bursts(iq, RATE)
    c["data"] = {"bursts": bursts[:50], "count": len(bursts),
                 "adc_counts": round(float(capture_health(iq, RATE)["adc_counts"]), 1)}
    if not bursts:
        c["status"] = "WARN"
        c["summary"] = "no bursts: the remote was not heard (wrong band, or too far)"
        path.unlink(missing_ok=True)
        return c
    best = max(bursts, key=lambda b: (b["dur_ms"] >= 5, b["peak_db"]))
    s0 = max(0.0, best["start_s"] - 0.05)
    seg = iq[int(s0 * RATE): int((s0 + 0.6) * RATE)]
    f, p = psd(seg - seg.mean(), RATE, nfft=4096)
    c["data"]["strongest"] = {**best,
                              "carrier_offset_hz": round(float(f[np.argmax(p)]), 0)}
    try:
        bits = ook_slice(ook_envelope(seg))
        sps, baud = estimate_symbol_rate(bits, RATE)    # (samples/symbol, Hz)
        c["data"]["strongest"]["symbol_rate_baud"] = round(float(baud), 1)
        c["data"]["strongest"]["samples_per_symbol"] = round(float(sps), 1)
    except Exception as e:                   # noqa: BLE001
        c["data"]["strongest"]["symbol_rate_error"] = str(e)
    fp = saver.save("ism433_burst", seg, RATE, used,
                    f"433.92 MHz remote burst ({best['dur_ms']} ms, "
                    f"{best['peak_db']} dB over the floor); real OOK, no ground "
                    f"truth bits", secs=len(seg) / RATE, skip=0.0)
    if fp:
        c["files"].append(fp)
    path.unlink(missing_ok=True)
    c["summary"] = (f"{len(bursts)} burst(s); strongest {best['dur_ms']} ms, "
                    f"+{best['peak_db']} dB, carrier "
                    f"{c['data']['strongest']['carrier_offset_hz'] / 1e3:+.1f} kHz")
    return c


# ===========================================================================
# simulation (tests)
# ===========================================================================
def make_simulated_radio():
    """The diagnostics simulator, plus a continuous open_receiver() and an
    ISM band with one OOK burst."""
    sim = diag.make_simulated_radio()

    class _Rx:
        def __init__(self, freq, rate, gains, read_samples):
            self.args = (freq, rate, gains)
            self.read_samples = read_samples
            self.transfer_stats = None
            self.newline_repair = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def blocks(self):
            freq, rate, g = self.args
            iq = sim._synth(freq, rate, int(rate * 4), **g)   # one continuous run
            k = 0
            while True:
                yield iq[k:k + self.read_samples]
                k += self.read_samples
                if k + self.read_samples > iq.size:
                    k = 0

    def open_receiver(freq, rate, lna=16, vga=20, amp=False, read_samples=262144,
                      **k):
        return _Rx(freq, rate, {"lna": lna, "vga": vga, "amp": amp}, read_samples)

    base_capture = sim.capture

    def capture(freq, rate, num_samples=None, out=None, **k):
        if abs(freq - ISM_FREQ) < 1e6:            # one OOK burst at 1.0 s
            n = int(num_samples)
            rng = np.random.default_rng(4)
            x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01
            t = np.arange(n) / rate
            bits = np.repeat(rng.integers(0, 2, 60), int(rate / 2000))
            s0 = int(1.0 * rate)
            seg = slice(s0, s0 + bits.size)
            x[seg] += 0.5 * bits * np.exp(2j * np.pi * 40e3 * t[seg])
            i8 = np.empty(2 * n, np.int8)
            i8[0::2] = np.clip(np.rint(x.real * 128), -128, 127)
            i8[1::2] = np.clip(np.rint(x.imag * 128), -128, 127)
            i8.tofile(out)
            return None
        return base_capture(freq, rate, num_samples=num_samples, out=out, **k)

    sim.open_receiver = open_receiver
    sim.capture = capture
    return sim


# ===========================================================================
# report
# ===========================================================================
def write_markdown(rep, path):
    L = ["# Bench session" + (" (SIMULATED)" if rep["environment"].get("simulated")
                              else ""), ""]
    env = rep["environment"]
    L += [f"- created: {rep['created_utc']} ({rep['duration_s']:.0f} s)",
          f"- board: serial {env.get('serial')}, firmware {env.get('firmware')}; "
          f"hackrf-tools {env.get('tools_version')}; "
          + ", ".join(f"{k} {v}" for k, v in env["packages"].items()),
          f"- station: {rep['station_hz'] / 1e6:.2f} MHz at {rep['gains']}",
          f"- command: `{rep['command']}`", "",
          "| check | status | summary |", "|---|---|---|"]
    L += [f"| {c['title']} | **{c['status']}** | {c['summary']} |"
          for c in rep["checks"]]
    L.append("")
    for c in rep["checks"]:
        L += [f"## {c['title']} — {c['status']}", "", c["summary"]]
        L += [f"- {n}" for n in c["notes"]]
        d = c["data"]
        if c["id"] == "live_stream":
            comp = d.get("composite") or {}
            L += ["", f"- chain: mean {d.get('proc_ms_mean')} ms / max "
                  f"{d.get('proc_ms_max')} ms per {d.get('block_s', 0) * 1e3:.0f} ms "
                  f"block; {d.get('seconds_received')} s of samples in "
                  f"{d.get('wall_s')} s wall",
                  f"- hackrfpy delivered {d.get('pipe_pieces')} pipe pieces "
                  f"(median {d.get('pipe_piece_samples_median')} samples)",
                  f"- audio tilt {d.get('audio_tilt_db')} dB; composite: pilot "
                  f"{comp.get('pilot_db')} dB, stereo {comp.get('stereo_db')} dB, "
                  f"RDS {comp.get('rds_db')} dB, side/mono "
                  f"{comp.get('side_over_mono')}, pilot phase rms "
                  f"{comp.get('pilot_phase_rms_rad')} rad"]
        if c["id"] == "gain_model":
            for s in d.get("stations", []):
                L += ["", f"**{s['freq_hz'] / 1e6:.1f} MHz** (pilot "
                      f"{s['pilot_at_32_28_db']} dB at 32/28): {s['effects']}", "",
                      "| series | lna | vga | amp | counts | clip | pilot dB |",
                      "|---|---|---|---|---|---|---|"]
                L += [f"| {r['series']} | {r['lna']} | {r['vga']} | {int(r['amp'])} "
                      f"| {r['adc_counts']} | {r['clip_fraction']:.4f} | "
                      f"{r['pilot_db']} |" for r in s["points"]]
        if c["id"] == "quiet":
            L += [""] + [f"- {t['freq_hz'] / 1e6:.2f} MHz: channel "
                         f"{t['channel_excess_db']:+.1f} dB, narrow signal "
                         f"{t['narrow_signal_db']:+.1f} dB, {t['adc_counts']}/128, "
                         f"pilot {t['pilot_db']}: "
                         f"{'EMPTY' if t['empty'] else 'occupied'}"
                         for t in d.get("candidates", [])]
        if c["files"]:
            L += ["", "files: " + ", ".join(f"`{f}`" for f in c["files"])]
        L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8", newline="\n")


# ===========================================================================
# main
# ===========================================================================
class _NoStation(Exception):
    """No usable station: stop measuring, still write the report."""


def main(argv=None):
    p = argparse.ArgumentParser(description="Bench measurements (RECEIVE-ONLY).")
    p.add_argument("--station", type=float, default=None,
                   help="a strong local FM station, Hz (default: found)")
    p.add_argument("--lna", type=int, default=None)
    p.add_argument("--vga", type=int, default=28)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--live-seconds", type=float, default=20.0)
    p.add_argument("--raw-seconds", type=float, default=3.0,
                   help="raw IQ kept from the live stream (default 3 s, 12 MB)")
    p.add_argument("--stations", type=int, default=3,
                   help="stations for the gain-model check (default 3)")
    p.add_argument("--quiet-tries", type=int, default=6)
    p.add_argument("--antenna-off", action="store_true",
                   help="include the no-antenna captures (asks you to unplug)")
    p.add_argument("--ism433", action="store_true",
                   help="include the 433 MHz remote capture (asks you to press)")
    p.add_argument("--skip", default="",
                   help="comma list: live_stream, gain_model, quiet")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--no-iq-in-bundle", action="store_true")
    p.add_argument("--tools-dir", default=None)
    p.add_argument("--serial", default=None)
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args(argv)
    interactive = not args.simulate and sys.stdin.isatty()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or Path("bench") / stamp
    out.mkdir(parents=True, exist_ok=True)
    if args.simulate:
        h = make_simulated_radio()
        args.live_seconds = min(args.live_seconds, 3.0)
        args.raw_seconds = min(args.raw_seconds, 1.0)
    else:
        try:
            from hackrfpy import HackRF
        except ModuleNotFoundError:
            print("ERROR: hackrfpy is not installed: uv sync", file=sys.stderr)
            return 2
        have = tuple(int(x) for x in
                     __import__("re").findall(r"\d+", diag._version("hackrfpy") or "0")[:3])
        if have < diag.MIN_HACKRFPY:
            print(f"ERROR: needs hackrfpy >= {'.'.join(map(str, diag.MIN_HACKRFPY))}"
                  ": uv sync --upgrade-package hackrfpy", file=sys.stderr)
            return 2
        h = HackRF(tools_dir=args.tools_dir, verbose=False, serial=args.serial)

    t_start = time.perf_counter()
    rep = {"schema": SCHEMA,
           "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "command": " ".join([Path(sys.argv[0]).name]
                               + (argv if argv is not None else sys.argv[1:])),
           "checks": []}

    def done(c):
        rep["checks"].append(c)
        print(f"   {c['status']}: {c['summary']}")
        for n in c["notes"]:
            print(f"   - {n}")

    print("\n== environment ==")
    ns = argparse.Namespace(simulate=args.simulate, serial=args.serial)
    c_env, env = diag.check_environment(h, ns, out)
    rep["environment"] = env
    done(c_env)
    if c_env["status"] == "FAIL":
        rep.update(station_hz=0.0, gains={}, duration_s=0.0, overall="FAIL", files=[])
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=diag._jsonable),
                                         encoding="utf-8")
        return 1
    saver = diag.Saver(out, env, enabled=True)
    radio = diag.Radio(h, out / "tmp")

    try:
        print("\n== band sweep and station ==")
        freqs, power = pf.sweep_band(h, FM_BAND[0] - 2e6, FM_BAND[1])
        keep = (freqs >= FM_BAND[0]) & (freqs < FM_BAND[1])
        freqs, power = freqs[keep], power[keep]
        station = args.station
        sc = pf.score_station(h, station, refine=False) if station else None
        if station is None:
            for f, _ in pf.find_stations(freqs, power)[:6]:
                s = pf.score_station(h, f)
                if s and (s["pilot_db"] or 0) >= PILOT_OK_DB and \
                        (sc is None or s["pilot_db"] > sc["pilot_db"]):
                    sc, station = s, s["freq"]
        if station is None or sc is None or (sc["pilot_db"] or 0) < PILOT_OK_DB:
            c = diag._check("band", "Station")
            c["status"] = "FAIL"
            what = ("no station found" if station is None
                    else f"{station / 1e6:.2f} MHz is not received")
            c["summary"] = f"{what}; pass --station with a strong local one"
            # say WHY: what the station measured, and whether the sweep saw
            # any stations at all (none at all points at the antenna)
            p_db = np.asarray(power, dtype=float)              # sweep_band gives dB
            floor, peak = float(np.median(p_db)), float(np.max(p_db))
            cands = [(float(f), round(float(d), 1))
                     for f, d in pf.find_stations(freqs, power)[:6]]
            c["data"] = {"station_hz": station, "score": sc,
                         "band_floor_db": round(floor, 1),
                         "band_peak_db": round(peak, 1),
                         "strongest_hz": [f for f, _ in cands]}
            if sc is not None:
                c["notes"].append(f"pilot {sc.get('pilot_db')} dB (needs {PILOT_OK_DB}) at "
                                  f"LNA {sc.get('lna')} / VGA {sc.get('vga')} / "
                                  f"amp {sc.get('amp')}")
            if peak - floor < 10:
                c["notes"].append(f"the band sweep shows no stations at all (strongest only "
                                  f"{peak - floor:.1f} dB over the floor): check the antenna "
                                  "connection and that nothing else has the board")
            elif cands:
                c["notes"].append("strongest in the sweep: " +
                                  ", ".join(f"{f / 1e6:.1f} MHz" for f, _ in cands))
            rep["station_hz"] = station or 0.0
            done(c)
            raise _NoStation
        gains = ({"lna": args.lna, "vga": args.vga, "amp": args.amp}
                 if args.lna is not None else
                 {k: sc[k] for k in ("lna", "vga", "amp")})
        rep["station_hz"], rep["gains"] = station, gains
        print(f"   {station / 1e6:.2f} MHz, pilot {sc['pilot_db']:+.1f} dB, "
              f"gains {gains}")

        if "live_stream" not in skip:
            print(f"\n== live stream ({args.live_seconds:g} s) ==")
            done(check_live(h, saver, out, station, gains, args.live_seconds,
                            args.raw_seconds))
        quiet, on_noise = None, None
        if "quiet" not in skip:
            print("\n== quiet frequency, 76-108 MHz ==")
            cq, quiet, (qf, qp) = check_quiet_wide(radio, saver, h, gains,
                                                   args.quiet_tries)
            done(cq)
            on_noise = (cq["data"].get("noise") or {}).get("noise_dbfs")
            if len(qf):
                with open(out / "sweep_76_108.csv", "w", encoding="utf-8",
                          newline="\n") as fh:
                    fh.write("freq_hz,power_db\n")
                    fh.writelines(f"{a:.0f},{b:.2f}\n" for a, b in zip(qf, qp, strict=True))
        if "gain_model" not in skip:
            print("\n== gain model ==")
            done(check_gain_model(radio, station, freqs, power, args.stations,
                                  args.quick))
        if args.antenna_off:
            print("\n== no antenna ==")
            done(check_antenna_off(radio, saver, station, quiet, gains, on_noise,
                                   interactive))
        if args.ism433:
            print("\n== 433 MHz remote ==")
            done(check_ism(radio, saver, interactive))
    except _NoStation:
        pass
    except KeyboardInterrupt:
        rep["interrupted"] = True
        print("\n[interrupted: writing what was measured so far]")
    finally:
        import shutil
        shutil.rmtree(out / "tmp", ignore_errors=True)

    rep.setdefault("station_hz", 0.0)
    rep.setdefault("gains", {})
    rep["duration_s"] = round(time.perf_counter() - t_start, 1)
    rep["files"] = saver.files
    overall = "PASS"
    for c in rep["checks"]:
        overall = diag._worse(overall, c["status"])
    rep["overall"] = overall
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=diag._jsonable)
                                     + "\n", encoding="utf-8", newline="\n")
    write_markdown(rep, out / "report.md")
    z = out / f"bench_{stamp}.zip"
    import zipfile
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(out.rglob("*")):
            if fp.is_dir() or fp == z or (fp.suffix == ".iq" and args.no_iq_in_bundle):
                continue
            zf.write(fp, fp.relative_to(out).as_posix())
    print(f"\n== {overall} ==  report: {out / 'report.md'}")
    print(f"   listen to: {out / 'live_mono.wav'} and {out / 'stereo.wav'}")
    print(f"   bundle to send back: {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return 0 if overall in ("PASS", "WARN", "SKIP") else 1


if __name__ == "__main__":
    raise SystemExit(main())
