#! /usr/bin/python3
"""cw_beacon.py -- a Morse (MCW) identification beacon for an FM receiver.

Sends "VVV DE <callsign>" in Morse as a keyed 700 Hz tone on an FM carrier
(MCW), which any 2 m / 70 cm FM handheld hears as Morse. It is the simplest
end-to-end test of the transmit path: cw_encode -> soft keying -> fm_modulate
-> interpolate and frequency shift, block by block -> HackRFSink.

  *** TRANSMITTING NEEDS A LICENCE AND A CLEAR FREQUENCY ***
  This is for licensed amateurs on an amateur band, sending their own
  callsign (which also satisfies station identification: every repeat
  carries it). Pick a simplex frequency your local band plan allows for
  MCW/experimental use, listen first, keep the power low, and stay within
  your licence. The default 145.550 MHz sits in the US 2 m band plan's
  145.5-145.8 MHz "miscellaneous and experimental modes" segment, clear of the
  repeater sub-bands and of the 146.52 MHz calling frequency; check yours.

Without --transmit nothing is keyed: the script builds the signal, checks it
by demodulating it with the library (the decoded text must match), and writes
the audio the handheld should play (WAV); --save-iq also writes the IQ as
SigMF (about 200 MB per cycle at 2 Msps, cf32).

The HackRF's own LO leaks a small carrier at its tuned frequency, so the
radio is tuned 100 kHz above the signal (--lo-offset): the leak lands at
145.650 MHz by default, still inside the experimental segment, instead of on
top of the signal.

Run (from sdr_dsp/):
    uv run python examples/cw_beacon.py --call KY4ZR                 # build + check only
    uv run --extra examples-hackrf python examples/cw_beacon.py --call KY4ZR --transmit
"""

import argparse
import sys

import numpy as np

from sdr_dsp import (cw_decode, cw_encode, design_lowpass, fir_apply, fm_demod,
                     fm_modulate, occupied_bandwidth, tune_to_baseband)
from sdr_dsp.stream import (StreamingDecimator, StreamingFIR, StreamingMixer,
                            StreamingResampler)

TX_RATE = 2_000_000          # HackRF's lowest recommended sample rate
AUDIO_RATE = 50_000          # TX_RATE / 40: the message and FM are built here
UP = TX_RATE // AUDIO_RATE
DEFAULT_FREQ_HZ = 145.550e6
DEFAULT_LO_OFFSET_HZ = 100e3


def message(call):
    return f"VVV DE {call.upper()}"


def build(text, *, wpm=15, tone_hz=700.0, deviation_hz=3_000.0, lead_s=0.5,
          tail_s=0.3, gap_s=2.0, lo_offset_hz=DEFAULT_LO_OFFSET_HZ, level=0.9):
    """One beacon cycle at TX_RATE, centred lo_offset_hz BELOW the radio's LO.

    Carrier on for lead_s (opens the receiver's squelch), the Morse as a keyed
    tone, carrier on for tail_s, then off for gap_s (squelch closes before
    the next repeat). The keying is shaped with 5 ms raised-cosine edges so
    the tone does not click, and the carrier itself ramps on and off over
    5 ms. Returns (iq, audio_keying, unit_samples_at_audio).
    """
    unit = int(round(AUDIO_RATE * 1.2 / wpm))        # one dit, in audio samples
    keyed = cw_encode(text, unit).astype(np.float64)
    edge = int(0.005 * AUDIO_RATE)
    ramp = np.hanning(2 * edge + 1)
    keyed = np.convolve(keyed, ramp / ramp.sum(), mode="same")   # soft keying
    lead, tail = np.zeros(int(lead_s * AUDIO_RATE)), np.zeros(int(tail_s * AUDIO_RATE))
    env = np.concatenate([lead, keyed, tail])
    t = np.arange(env.size) / AUDIO_RATE
    audio = env * np.sin(2 * np.pi * tone_hz * t)
    fm = fm_modulate(audio, AUDIO_RATE, deviation_hz)            # unit magnitude
    rise = np.sin(0.5 * np.pi * np.linspace(0, 1, edge)) ** 2    # carrier on/off
    fm[:edge] *= rise                                            # over 5 ms too
    fm[-edge:] *= rise[::-1]
    # Up to TX_RATE and down to -lo_offset_hz in one-second blocks: the
    # streaming stages give the same samples as interpolate() and
    # frequency_shift() on the whole record, without holding float64
    # temporaries for ~20 million samples at once.
    up = StreamingResampler(UP, 1)
    mix = StreamingMixer(TX_RATE, -lo_offset_hz)
    out = np.zeros(fm.size * UP + int(gap_s * TX_RATE), dtype=np.complex64)
    pos = 0
    blocks = [up(fm[i:i + AUDIO_RATE]) for i in range(0, fm.size, AUDIO_RATE)]
    for block in blocks + [up.flush()]:
        shifted = mix(block)
        out[pos:pos + shifted.size] = shifted
        pos += shifted.size
    peak = float(np.max(np.abs(out)))
    out *= np.float32(level / peak)
    return out, env, unit


def self_check(iq, text, unit, *, tone_hz=700.0, deviation_hz=3_000.0,
               lo_offset_hz=DEFAULT_LO_OFFSET_HZ):
    """Receive the cycle with the library and decode the Morse back.

    Returns (decoded_text, audio, occupied_bw_hz). Raises if it does not match.
    """
    # receive it the way a radio would, one second at a time: back to 0 Hz,
    # channel filter, down to AUDIO_RATE, then demodulate
    mix = StreamingMixer(TX_RATE, lo_offset_hz)
    chan_filter = StreamingFIR(design_lowpass(TX_RATE, 15e3))
    down = StreamingDecimator(UP)
    chan = np.concatenate([down(chan_filter(mix(iq[i:i + TX_RATE])))
                           for i in range(0, iq.size, TX_RATE)])
    bw = occupied_bandwidth(tune_to_baseband(iq[:2 * TX_RATE], TX_RATE,
                                             -lo_offset_hz), TX_RATE)
    on = np.flatnonzero(np.abs(chan) > 0.05)
    chan = chan[on[0]:on[-1] + 1]                    # the keyed part, not the gap
    audio = fm_demod(chan, deviation_hz=deviation_hz, sample_rate=AUDIO_RATE)
    t = np.arange(audio.size) / AUDIO_RATE
    env = np.abs(fir_apply(audio * np.exp(-2j * np.pi * tone_hz * t),
                           design_lowpass(AUDIO_RATE, 100.0, num_taps=501)))
    keyed = (env > 0.5 * env.max()).astype(np.uint8)
    decoded = cw_decode(keyed, unit)
    if decoded != text:
        raise RuntimeError(f"self-check failed: sent {text!r}, decoded {decoded!r}")
    return decoded, audio, bw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--call", required=True, help="your callsign (sent in every repeat)")
    p.add_argument("--freq", type=float, default=DEFAULT_FREQ_HZ,
                   help="signal frequency in Hz (default 145.550 MHz)")
    p.add_argument("--lo-offset", type=float, default=DEFAULT_LO_OFFSET_HZ,
                   help="tune the radio this far above the signal (Hz)")
    p.add_argument("--wpm", type=float, default=15.0)
    p.add_argument("--tone", type=float, default=700.0, help="Morse tone (Hz)")
    p.add_argument("--deviation", type=float, default=3_000.0,
                   help="FM deviation in Hz (3 kHz suits wide and narrow FM)")
    p.add_argument("--tx-gain", type=int, default=10,
                   help="HackRF TX VGA gain, dB (0-47); start low")
    p.add_argument("--amp", action="store_true", help="enable the +14 dB RF amp")
    p.add_argument("--duration", type=float, default=30.0,
                   help="seconds to keep repeating (max 300)")
    p.add_argument("--out", default="cw_beacon", help="prefix for the WAV (and IQ) files")
    p.add_argument("--save-iq", action="store_true",
                   help="also write the cycle's IQ as SigMF (large)")
    p.add_argument("--transmit", action="store_true",
                   help="actually key the HackRF (otherwise build and check only)")
    a = p.parse_args(argv)
    if not 0 < a.duration <= 300:
        p.error("--duration must be in (0, 300] seconds")

    text = message(a.call)
    iq, _, unit = build(text, wpm=a.wpm, tone_hz=a.tone, deviation_hz=a.deviation,
                        lo_offset_hz=a.lo_offset)
    decoded, audio, bw = self_check(iq, text, unit, tone_hz=a.tone,
                                    deviation_hz=a.deviation, lo_offset_hz=a.lo_offset)
    cycle_s = iq.size / TX_RATE
    print(f"[*] message      : {text!r} at {a.wpm:g} wpm, {a.tone:g} Hz tone, "
          f"{a.deviation / 1e3:g} kHz deviation")
    print(f"[*] self-check   : decoded {decoded!r}; occupied bandwidth "
          f"{bw / 1e3:.1f} kHz; cycle {cycle_s:.1f} s")
    print(f"[*] signal on    : {a.freq / 1e6:.4f} MHz (radio LO at "
          f"{(a.freq + a.lo_offset) / 1e6:.4f} MHz)")

    from sdr_dsp.sinks import write_wav
    write_wav(f"{a.out}_audio.wav", 0.5 * audio, AUDIO_RATE)
    print(f"[*] wrote        : {a.out}_audio.wav (what the handheld should play)")
    if a.save_iq:
        from sdr_dsp.io import save_iq
        save_iq(f"{a.out}.iq", iq, TX_RATE, center_freq=a.freq + a.lo_offset)
        print(f"[*] wrote        : {a.out}.iq (+ .sigmf-meta)")

    if not a.transmit:
        print("[*] dry run: nothing transmitted. Add --transmit to key the HackRF.")
        return 0

    from hackrf_sink import HackRFSink          # examples/ is the script's own folder
    print(f"[!] TRANSMITTING for {a.duration:g} s at TX gain {a.tx_gain} dB"
          f"{' with the RF amp' if a.amp else ''}. Ctrl-C stops it.")
    sink = HackRFSink(TX_RATE, a.freq + a.lo_offset, tx_gain=a.tx_gain,
                      amp=a.amp, armed=True)
    try:
        sink.transmit(iq, repeat=True, max_duration=a.duration)
    except KeyboardInterrupt:
        print("\n[*] stopped by Ctrl-C; the transmitter is off.")
        return 130
    print("[*] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
