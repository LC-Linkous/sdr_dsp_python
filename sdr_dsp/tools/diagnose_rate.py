#! /usr/bin/python3
"""Diagnose native-capture-rate quality: same station, same gain, several
hardware sample rates, software-decimated to a common 2 Msps for an
apples-to-apples pilot measurement.

Run with the radio attached, pointed at a station the sweep likes:

    uv run python tools/diagnose_rate.py 95.3e6
    uv run python tools/diagnose_rate.py 95.3e6 --lna 32 --vga 20

Interpretation:
  - pilot LOW at native 2 Msps but HIGH at 8+ Msps  ->  the HackRF's
    low-rate capture path is the problem; capture at >= 8 Msps and
    decimate in software.
  - pilot LOW at EVERY rate  ->  not a rate problem: USB drops, overload,
    or the station is genuinely marginal. Try a different USB port or hub
    (preflight lists other devices sharing the bus) and rerun.
  - pilot HIGH everywhere  ->  the earlier failure was transient; rerun
    the preflight.

Captures go through a temporary file (tools/_hackrf.py), not capture_array:
before hackrfpy 1.3.0 the stdout-pipe path swapped I/Q on Windows, which
would fake exactly the failure this tool looks for. (That was the cause of
the 2026-09 "high-rate" failure, not the sample rate; this tool is kept for
the record and can be retired.)

SAFETY: receive-only; short captures at fixed gain.
"""

import argparse

from _hackrf import hackrf_probe_capture

from sdr_dsp.core import capture_health, decimate, fm_pilot_excess_db

RATES = (2e6, 4e6, 8e6, 10e6, 20e6)
SECONDS = 0.4


def _fmt(v):
    return "   n/a " if v is None else f"{v:+6.1f}"


def to_2msps(iq, rate):
    """Software-decimate any integer-multiple rate down to 2 Msps.

    decimate() brings its own anti-alias filter, sized to the factor; a short
    fixed filter here would fold out-of-channel energy into the very pilot
    band this tool compares across rates."""
    decim = int(rate // 2e6)
    if decim <= 1:
        return iq, rate
    return decimate(iq, decim), 2e6


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("freq", type=float, help="station Hz, e.g. 95.3e6")
    p.add_argument("--lna", type=int, default=32,
                   help="fixed LNA dB (default 32)")
    p.add_argument("--vga", type=int, default=20,
                   help="fixed VGA dB (default 20)")
    p.add_argument("--amp", action="store_true", help="enable the RF amp")
    p.add_argument("--tools-dir", default=None)
    args = p.parse_args()

    from hackrfpy import HackRF
    h = HackRF(tools_dir=args.tools_dir, verbose=False)

    print(f"station {args.freq / 1e6:g} MHz, "
          f"lna={args.lna} vga={args.vga} amp={'on' if args.amp else 'off'}, "
          f"{SECONDS:g}s per capture\n")
    print("native rate | counts | channel   | pilot @native | pilot @2M-decim")
    print("------------+--------+-----------+---------------+----------------")
    for rate in RATES:
        try:
            iq = hackrf_probe_capture(h, rate, args.freq, int(rate * SECONDS),
                                      lna=args.lna, vga=args.vga, amp=args.amp)
        except Exception as e:                                # noqa: BLE001
            print(f"{rate / 1e6:9.0f} M | capture failed: {e}")
            continue
        health = capture_health(iq, rate, channel_bw_hz=200e3)
        p_native = fm_pilot_excess_db(iq, rate)
        dec, dec_rate = to_2msps(iq, rate)
        p_dec = fm_pilot_excess_db(dec, dec_rate)
        print(f"{rate / 1e6:9.0f} M | {health['adc_counts']:5.1f}  | "
              f"{_fmt(health['channel_excess_db'])} dB | {_fmt(p_native)} dB     "
              f"| {_fmt(p_dec)} dB")
    print("\nIf 8 M+ rows show a clear pilot and the 2 M row does not, "
          "capture at\n>= 8 Msps and decimate in software.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
