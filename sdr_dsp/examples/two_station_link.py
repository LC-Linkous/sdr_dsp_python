#! /usr/bin/python3
"""two_station_link.py -- two SDRs exchanging acked messages.

The capstone of the software TX arc: station A sends messages to station B over
a link, B acknowledges each, and A retransmits anything that doesn't get acked.
This runs the real chain -- frame -> FSK modulate -> simulated channel -> demod
-> find frame -> ARQ -- entirely in software. A forced frame drop shows a
retransmit; then the whole exchange is saved and REPLAYED with zero transmission,
which is how you demo it repeatedly without keying a radio.

Library deps only (numpy). No hardware.

Usage:
    python examples/two_station_link.py
    python examples/two_station_link.py --window 4 --snr 20
    python examples/two_station_link.py --window 4 --save exchange.json
    python examples/two_station_link.py --window 4 --replay exchange.json

Replay must use the same --window the exchange was recorded with: a receiver
with a smaller window discards the frames that arrived ahead of order.
"""
import argparse
import functools
import sys

import numpy as np

from sdr_dsp.core import (build_frame, find_frames, apply_channel,
                          fsk_modulate, fsk_demod, sample_symbols)
from sdr_dsp.link import (ARQ, run_link, replay, EventLog,
                               make_channel_transport)

FS = 1e6
SPS = 20

def build_transport(snr_db, drop_first=False):
    state = {"used": False}

    def maybe_drop():
        if drop_first and not state["used"]:
            state["used"] = True
            return True
        return False

    def modulate(payload):
        # pad_symbols: guard silence so the frame's first/last symbols don't
        # sit at the buffer edges (edge effects + delay corrupt them there).
        return fsk_modulate(build_frame(payload), FS, SPS, 50e3, pad_symbols=4)

    def demodulate(iq):
        # The hardware-robust chain: smooth the instantaneous frequency
        # (~sps/2 = a cheap matched filter), threshold at the weighted mean
        # ("auto" -- self-centers under carrier offset between two radios),
        # then sample symbol CENTERS with the phase estimated from the
        # transitions (arbitrary delay-safe), masking the phase estimate to
        # where there's actually signal.
        raw = fsk_demod(iq, FS, threshold_hz="auto", smooth_samples=SPS // 2,
                        channel_bw_hz=2 * (50e3 + FS / SPS / 2))   # Carson
        env = np.abs(iq)[: len(raw)]
        active = env > 0.25 * env.max() if env.max() > 0 else None
        bits = sample_symbols(raw, SPS, active=active)
        return find_frames(bits)

    channel = functools.partial(apply_channel, sample_rate=FS, snr_db=snr_db,
                                seed=1)
    return make_channel_transport(modulate, demodulate, channel,
                                  drop_predicate=maybe_drop)

def main():
    p = argparse.ArgumentParser(description="Two-station acked message exchange.")
    p.add_argument("--window", type=int, default=1,
                   help="1 = stop-and-wait, N = sliding window")
    p.add_argument("--snr", type=float, default=25)
    p.add_argument("--save", default=None, help="save the event log to JSON")
    p.add_argument("--replay", default=None,
                   help="replay a saved log instead of transmitting")
    args = p.parse_args()

    # --- replay mode: reproduce a saved exchange, zero TX -----------------
    if args.replay:
        log = EventLog.load(args.replay)
        B = ARQ(window_size=args.window)
        produced = replay(log, B, "B")
        delivered = [i[1] for i in produced if i[0] == "deliver"]
        print(f"[*] replayed {args.replay} ({len(log)} records), zero TX")
        for d in delivered:
            print(f"    B received: {d!r}")
        seen = {r.get("seq") for r in log.records
                if r["dir"] == "rx" and r["station"] == "B"
                and r.get("type") == "DATA" and r.get("crc_ok")}
        if len(delivered) < len(seen):
            print(f"[!] only {len(delivered)} of the {len(seen)} messages B "
                  f"received were delivered. Was the exchange recorded with "
                  f"a different --window? (this replay used "
                  f"--window {args.window})", file=sys.stderr)
            return 1
        return 0

    # --- live(ish) sim mode -----------------------------------------------
    messages = [b"CQ CQ", b"DE SDR", b"MSG 3", b"73"]
    mode = "stop-and-wait" if args.window == 1 else f"sliding window N={args.window}"
    print(f"[*] {mode}, FSK over a {args.snr:g} dB channel, one forced drop\n")

    # run_link is the library's readable entry point: it builds the two ARQ
    # engines, queues the messages, and drives run_sim -- exactly what this
    # example used to hand-wire. (replay mode above still uses ARQ directly,
    # since it reconstructs one station from a saved log rather than sending.)
    transport = build_transport(args.snr, drop_first=True)
    received, log = run_link(messages, window_size=args.window,
                             transport=transport, timeout_ticks=3,
                             max_retries=10, max_ticks=500)

    print(f"[A] sent:     {messages}")
    print(f"[B] received: {received}")
    print(f"[*] all delivered: {received == messages}")

    # count retransmits from the log (tx records beyond the first per seq)
    tx_recs = [r for r in log.records if r["dir"] == "tx" and r.get("type") == "DATA"]
    retx = len(tx_recs) - len(messages)
    print(f"[*] {len(tx_recs)} DATA transmissions for {len(messages)} messages "
          f"({retx} retransmit{'s' if retx != 1 else ''})")

    if args.save:
        log.save(args.save)
        print(f"\n[*] saved exchange to {args.save}")
        print(f"    replay it with: python examples/two_station_link.py "
              f"--window {args.window} --replay {args.save}")
    print("\n[*] this is the software-provable two-SDR exchange; "
          "sdr_dsp.link.LiveLink runs the same ARQ over a real radio")
    return 0

if __name__ == "__main__":
    sys.exit(main())
