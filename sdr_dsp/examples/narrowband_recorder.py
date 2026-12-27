#! /usr/bin/python3
"""narrowband_recorder.py -- record one narrow channel as a small SigMF file.

For captures you want to keep or send: a CW, SSB or AM signal needs a few kHz,
not the HackRF's 2 MHz minimum. This tunes the radio --lo-offset above the
target (keeping the LO leak out of the channel), and streams the capture
through the library -- mix the target to 0 Hz, filter and decimate in two
stages, 2 Msps -> 125 kHz -> 25 kHz -- writing complex IQ centred on --freq.
At 25 kHz a minute is about 12 MB (cf32), against ~480 MB of raw 2 Msps ci8.

The file plays straight into the library's demodulators: ssb_demod for SSB
(sideband "usb" or "lsb"), am_demod for AM (WWV), and ook_envelope +
cw_decode for CW. Receive only.

Run (from sdr_dsp/):
    uv run --extra examples-hackrf python examples/narrowband_recorder.py --freq 10e6 --seconds 60
    uv run python examples/narrowband_recorder.py --file wide.sigmf-meta --freq 7.0475e6
"""

import argparse
import sys

import numpy as np

from sdr_dsp import design_lowpass
from sdr_dsp.core import capture_health
from sdr_dsp.stream import Pipeline, StreamingDecimator, StreamingFIR, StreamingMixer

SAMPLE_RATE = 2_000_000
STAGE1, STAGE2 = 16, 5                    # 2 Msps -> 125 kHz -> 25 kHz
OUT_RATE = SAMPLE_RATE // (STAGE1 * STAGE2)
DEFAULT_LO_OFFSET_HZ = 100e3
BLOCK = 1 << 18


def recorder_chain(source, target_hz, center_hz):
    """A Pipeline from 2 Msps IQ tuned to center_hz to 25 kHz IQ centred on
    target_hz (+-10 kHz passband)."""
    mid = SAMPLE_RATE // STAGE1
    return (Pipeline(source)
            .add(StreamingMixer(SAMPLE_RATE, -(target_hz - center_hz)), "to 0 Hz")
            .add(StreamingFIR(design_lowpass(SAMPLE_RATE, 40e3, num_taps=8 * STAGE1 + 1)),
                 "anti-alias 1")
            .add(StreamingDecimator(STAGE1), "to 125 kHz")
            .add(StreamingFIR(design_lowpass(mid, 10e3, num_taps=101)), "anti-alias 2")
            .add(StreamingDecimator(STAGE2), "to 25 kHz"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--freq", type=float, required=True, help="target frequency, Hz")
    p.add_argument("--seconds", type=float, default=60.0, help="how long (max 1800)")
    p.add_argument("--file", help="a 2 Msps SigMF capture to cut the channel from, "
                                  "instead of the radio")
    p.add_argument("--lo-offset", type=float, default=DEFAULT_LO_OFFSET_HZ,
                   help="tune the radio this far above the target (Hz)")
    p.add_argument("--lna", type=int, default=32)
    p.add_argument("--vga", type=int, default=30)
    p.add_argument("--amp", action="store_true", help="the +14 dB RF amp (often needed on HF)")
    p.add_argument("--out", help="output name (default: rec_<freq in kHz>.iq)")
    a = p.parse_args(argv)
    if not 0 < a.seconds <= 1800:
        p.error("--seconds must be in (0, 1800]")
    out = a.out or f"rec_{a.freq / 1e3:.1f}kHz.iq"

    if a.file:
        from sdr_dsp.sources import FileSource
        src = FileSource(a.file, block_size=BLOCK)
        if abs(src.sample_rate - SAMPLE_RATE) > 1:
            p.error(f"{a.file} is {src.sample_rate:g} sps; this needs {SAMPLE_RATE:g}")
        center = src.center_freq
        if abs(a.freq - center) > 0.9 * SAMPLE_RATE / 2:
            p.error(f"--freq is outside {a.file} (centre {center / 1e6:g} MHz)")
        snap = FileSource(a.file, count=SAMPLE_RATE // 10).iq
    else:
        from hackrf_capture import HackRFCapture          # examples/ helper
        center = a.freq + a.lo_offset
        src = HackRFCapture(SAMPLE_RATE, center, lna=a.lna, vga=a.vga, amp=a.amp,
                            block_size=BLOCK)
        snap = src.capture_array(SAMPLE_RATE // 10)
    h = capture_health(snap, SAMPLE_RATE)
    print(f"[*] ADC peak {h['adc_counts']:.0f} of 128 counts ({h['verdict']}); "
          f"LO at {center / 1e6:.4f} MHz")
    if h["adc_counts"] < 20:
        print(f"[!] the ADC is barely used ({h['adc_counts']:.0f} of 128 counts): "
              "raise --lna / --vga, or add --amp")
    if h["adc_counts"] >= 127:
        print("[!] the ADC is clipping: lower --lna / --vga, or drop --amp")

    blocks = int(np.ceil(a.seconds * SAMPLE_RATE / BLOCK))
    print(f"[*] recording {a.freq / 1e6:.4f} MHz for {a.seconds:g} s ...")
    if a.file:
        pieces = recorder_chain(src, a.freq, center).run(max_blocks=blocks)
    else:
        with src:
            pieces = recorder_chain(src, a.freq, center).run(max_blocks=blocks)
    iq = np.concatenate(pieces).astype(np.complex64) if pieces else np.zeros(0, np.complex64)

    from sdr_dsp.io import save_iq
    data, meta = save_iq(out, iq, OUT_RATE, center_freq=a.freq)
    level = 10 * np.log10(np.mean(np.abs(iq) ** 2) + 1e-20) if iq.size else float("nan")
    print(f"[*] wrote {data} (+ {meta}): {iq.size / OUT_RATE:.1f} s at "
          f"{OUT_RATE / 1e3:g} kHz, mean level {level:.1f} dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
