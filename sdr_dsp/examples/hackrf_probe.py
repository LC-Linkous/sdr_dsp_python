#!/usr/bin/env python3
"""HackRF One probe captures through a file: the HackRF version of
sdr_dsp.sources.probe.

A probe is a short capture taken to measure something (a gain search, a
station check). sdr_dsp.sources.probe captures probes through a temporary
file instead of a pipe -- see that module for why it matters -- and is
device-agnostic: it only needs a ``capture_to_file`` callable. This file is
that callable for a HackRF One driven by hackrfpy, plus two helpers with the
HackRF's own ``lna, vga, amp`` gain names. Porting to another radio means
writing the equivalent of ``hackrf_capture_to_file`` (three lines) and
nothing else.

Import it from another example or tool:

    from hackrf_probe import hackrf_probe_capture, make_hackrf_prober

    iq = hackrf_probe_capture(h, 2e6, 98.5e6, 100_000, lna=24, vga=20)
    result = search_gain(make_hackrf_prober(h, 2e6, 98.5e6, 100_000),
                         quality=lambda iq: fm_pilot_excess_db(iq, 2e6))

Or run it for a quick look at what the radio hears on one frequency:

    uv run python examples/hackrf_probe.py --freq 98.5e6
    uv run python examples/hackrf_probe.py --freq 98.5e6 --search-gain

Needs a HackRF One, hackrfpy (the examples-hackrf extra) and the hackrf-tools
binaries. This module itself does not import hackrfpy -- the handle ``h`` is
passed in -- so importing it never requires the hardware stack.
"""

from __future__ import annotations

import argparse
import sys

from sdr_dsp.core import capture_health, fm_pilot_excess_db, search_gain
from sdr_dsp.sources.probe import probe_capture

HACKRF_LOGGERS = ("hackrfpy",)       # whose repeated warnings to collapse


def hackrf_capture_to_file(h):
    """The ``capture_to_file`` callable sdr_dsp.sources.probe expects, for a
    hackrfpy ``HackRF`` handle: hackrf_transfer writes ci8 straight to
    ``path``, with no SigMF sidecar (a probe file is thrown away)."""
    def capture_to_file(path, sample_rate, center_freq, num_samples, **gains):
        h.capture(center_freq, sample_rate, num_samples=num_samples, out=path,
                  sigmf=False, **gains)
    return capture_to_file


def hackrf_probe_capture(h, sample_rate, center_freq, num_samples, *,
                         lna=16, vga=20, amp=False, tmp_dir=None):
    """Capture num_samples from a HackRF via the file path; returns complex64.

    Drop-in replacement for ``h.capture_array(...)`` wherever the samples
    feed a measurement. Argument order follows the library: sample rate, then
    frequency.
    """
    return probe_capture(hackrf_capture_to_file(h), sample_rate, center_freq,
                         num_samples, tmp_dir=tmp_dir,
                         quiet_loggers=HACKRF_LOGGERS,
                         lna=lna, vga=vga, amp=amp)


def make_hackrf_prober(h, sample_rate, center_freq, num_samples, *, tmp_dir=None):
    """A ``probe(lna, vga, amp)`` callable for ``search_gain``, bound to one
    rate and frequency."""
    def probe(lna, vga, amp):
        return hackrf_probe_capture(h, sample_rate, center_freq, num_samples,
                                    lna=lna, vga=vga, amp=amp, tmp_dir=tmp_dir)
    return probe


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--freq", type=float, required=True, help="center frequency, Hz")
    p.add_argument("--rate", type=float, default=2e6, help="sample rate, Hz (default 2e6)")
    p.add_argument("--seconds", type=float, default=0.1, help="probe length (default 0.1)")
    p.add_argument("--lna", type=int, default=16)
    p.add_argument("--vga", type=int, default=20)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--channel-bw", type=float, default=200e3,
                   help="full channel width for the carrier check, Hz (default 200e3)")
    p.add_argument("--search-gain", action="store_true",
                   help="search for gain settings first (scored by the FM stereo pilot)")
    args = p.parse_args(argv)

    try:
        from hackrfpy import HackRF
    except ModuleNotFoundError:
        print("error: this example needs hackrfpy "
              "(uv sync --extra examples-hackrf)", file=sys.stderr)
        return 2
    h = HackRF()
    n = int(args.rate * args.seconds)
    lna, vga, amp = args.lna, args.vga, args.amp

    if args.search_gain:
        r = search_gain(make_hackrf_prober(h, args.rate, args.freq, int(args.rate * 0.05)),
                        quality=lambda iq: fm_pilot_excess_db(iq, args.rate))
        lna, vga, amp = r["lna"], r["vga"], r["amp"]
        print(f"[*] gain search: {r['status']}  lna={lna} vga={vga} amp={amp}  "
              f"({len(r['probes'])} probes)")

    iq = hackrf_probe_capture(h, args.rate, args.freq, n, lna=lna, vga=vga, amp=amp)
    health = capture_health(iq, args.rate, channel_bw_hz=args.channel_bw)
    pilot = fm_pilot_excess_db(iq, args.rate)
    print(f"[*] {len(iq):,} samples at {args.freq / 1e6:g} MHz, lna={lna} vga={vga} amp={amp}")
    print(f"    verdict: {health['verdict']}   peak {health['adc_counts']:.0f}/128 counts   "
          f"clip {100 * health['clip_fraction']:.2f}%")
    if health["channel_excess_db"] is not None:
        print(f"    channel {health['channel_excess_db']:+.1f} dB above the floor")
    if pilot is not None:
        print(f"    19 kHz pilot {pilot:+.1f} dB "
              f"({'broadcast FM' if pilot >= 6 else 'no pilot'})")
    for reason in health["reasons"]:
        print(f"    [!] {reason}")
    return 0 if health["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
