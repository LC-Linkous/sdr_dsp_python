#! /usr/bin/python3
"""noaa_weather_radio.py -- NOAA Weather Radio: find the station, record it,
decode its SAME alert headers.

NOAA Weather Radio (NWR) broadcasts on seven channels, 162.400-162.550 MHz in
25 kHz steps, as narrowband FM voice. One HackRF capture tuned to 162.300 MHz
holds all seven 100-250 kHz above the radio's own LO leak, so the script:

  1. takes a short snapshot, measures each channel above the noise floor,
     and checks the ADC level (capture_health);
  2. records the strongest channel (or --freq) for --seconds through a
     streaming chain -- mix to 0 Hz, filter and decimate to 50 kHz, FM
     demodulate, down to 12.5 kHz audio -- and writes the audio as WAV;
  3. decodes SAME (Specific Area Message Encoding) headers in the audio:
     the data bursts before and after every alert and the routine weekly
     test. SAME is 520.83 bit/s AFSK, mark 2083.3 Hz = 1, space 1562.5 Hz = 0,
     bytes least significant bit first, sixteen 0xAB preamble bytes, then
     "ZCZC-ORG-EEE-PSSCCC+TTTT-JJJHHMM-LLLLLLLL-" (sent three times) or
     "NNNN" (end of message). The decoder is the library's fsk_demod on the
     audio, shifted so the two tones straddle 0 Hz.

Voice is on the air all the time; SAME bursts only come with alerts and the
weekly test, so most recordings have none. --file runs the same chain on a
SigMF capture instead of the radio.

De-emphasis is off by default: no published NWR pre-emphasis figure was
found. --deemphasis-us 750 applies the usual land-mobile value if the audio
sounds harsh.

Run (from sdr_dsp/):
    uv run --extra examples-hackrf python examples/noaa_weather_radio.py
    uv run --extra examples-hackrf python examples/noaa_weather_radio.py --seconds 120
    uv run python examples/noaa_weather_radio.py --file capture.sigmf-meta
"""

import argparse
import re
import sys

import numpy as np

from sdr_dsp import design_lowpass, fsk_demod, psd
from sdr_dsp.core import capture_health
from sdr_dsp.stream import (Pipeline, StreamingDecimator, StreamingDeemphasis,
                            StreamingFIR, StreamingFMDemod, StreamingMixer)

CHANNELS_HZ = [162.400e6 + 25e3 * k for k in range(7)]
CENTER_HZ = 162.300e6            # all seven channels 100-250 kHz above the LO
SAMPLE_RATE = 2_000_000
CHANNEL_DECIM = 40               # 2 Msps -> 50 kHz
CHANNEL_RATE = SAMPLE_RATE // CHANNEL_DECIM
AUDIO_DECIM = 4                  # 50 kHz -> 12.5 kHz (24 samples per SAME bit)
AUDIO_RATE = CHANNEL_RATE // AUDIO_DECIM
DEVIATION_HZ = 5_000.0           # narrowband FM voice
BLOCK = 1 << 18                  # 131 ms at 2 Msps

SAME_BAUD = 520.0 + 5.0 / 6.0
SAME_MARK_HZ = 2083.0 + 1.0 / 3.0
SAME_SPACE_HZ = 1562.5
SAME_CENTER_HZ = (SAME_MARK_HZ + SAME_SPACE_HZ) / 2
SAME_HEADER = re.compile(r"ZCZC-([A-Z]{3})-([A-Z]{3})((?:-\d{6})+)\+(\d{4})-(\d{7})-([^-]{1,8})-")

ORIGINATORS = {"WXR": "National Weather Service", "EAS": "EAS participant (broadcaster)",
               "CIV": "civil authorities", "PEP": "Primary Entry Point system"}
EVENTS = {"RWT": "Required Weekly Test", "RMT": "Required Monthly Test",
          "NPT": "National Periodic Test", "DMO": "Practice/Demo",
          "ADR": "Administrative Message", "SPS": "Special Weather Statement",
          "TOR": "Tornado Warning", "TOA": "Tornado Watch",
          "SVR": "Severe Thunderstorm Warning", "SVA": "Severe Thunderstorm Watch",
          "FFW": "Flash Flood Warning", "FFA": "Flash Flood Watch",
          "FLW": "Flood Warning", "FLA": "Flood Watch",
          "WSW": "Winter Storm Warning", "BZW": "Blizzard Warning",
          "HUW": "Hurricane Warning", "HUA": "Hurricane Watch",
          "SMW": "Special Marine Warning", "CEM": "Civil Emergency Message",
          "EAN": "Emergency Action Notification"}


# --- the channel survey ----------------------------------------------------

def channel_table(iq, sample_rate=SAMPLE_RATE, center_hz=CENTER_HZ):
    """Each channel's strength: the strongest 6 kHz of it against the median
    power density of the whole capture (the noise floor). Returns a list of
    (channel_hz, excess_db), in channel order."""
    f, p = psd(iq, sample_rate, nfft=8192, window="hann")
    floor = np.median(p)
    rows = []
    for ch in CHANNELS_HZ:
        band = np.abs(f - (ch - center_hz)) <= 6e3
        rows.append((ch, float(np.max(p[band]) - floor)))
    return rows


# --- the receive chain ------------------------------------------------------

def receive_chain(source, channel_hz, center_hz=CENTER_HZ, *, deemphasis_us=0.0,
                  channel_tap=None):
    """A Pipeline from wideband IQ to 12.5 kHz audio for one channel.

    channel_tap(block) sees the 50 kHz channel IQ (to save it, or meter it).
    """
    pipe = (Pipeline(source)
            .add(StreamingMixer(SAMPLE_RATE, -(channel_hz - center_hz)), "to 0 Hz")
            .add(StreamingFIR(design_lowpass(SAMPLE_RATE, 15e3, num_taps=8 * CHANNEL_DECIM + 1)),
                 "anti-alias")
            .add(StreamingDecimator(CHANNEL_DECIM), "to 50 kHz"))
    if channel_tap is not None:
        pipe = pipe.tap(channel_tap, "channel IQ")
    pipe = (pipe
            .add(StreamingFIR(design_lowpass(CHANNEL_RATE, 8e3, num_taps=101)), "channel filter")
            .add(StreamingFMDemod(CHANNEL_RATE, DEVIATION_HZ), "FM demod"))
    if deemphasis_us:
        pipe = pipe.add(StreamingDeemphasis(CHANNEL_RATE, deemphasis_us), "de-emphasis")
    return (pipe
            .add(StreamingFIR(design_lowpass(CHANNEL_RATE, 4e3, num_taps=101)), "audio filter")
            .add(StreamingDecimator(AUDIO_DECIM), "to 12.5 kHz"))


# --- SAME -------------------------------------------------------------------

def decode_same(audio, sample_rate=AUDIO_RATE):
    """Find SAME headers ("ZCZC-...") and end-of-message markers ("NNNN").

    The audio is shifted by -1822.9 Hz so mark and space sit at +-260 Hz, and
    fsk_demod turns it into a 0/1 stream (1 = mark). The bit clock is found
    by trying every sampling phase and every byte alignment for the preamble
    + ZCZC/NNNN pattern -- robust against the voice around the bursts, which
    would bias a clock estimated from the whole stream. Hits from different
    phases of one burst are merged by majority vote.

    Returns a list of {"text", "time_s", "copies"} in time order: time_s is
    where the first copy's "ZCZC" (or "NNNN") starts, and "copies" counts how
    many of the (normally three) repeats were read.
    """
    sps = sample_rate / SAME_BAUD
    if abs(sps - round(sps)) > 1e-6 or round(sps) < 8:
        raise ValueError(f"sample_rate must be a multiple of the SAME bit rate "
                         f"(e.g. 12500 Hz, 24 samples per bit), got {sample_rate}")
    sps = int(round(sps))
    x = np.asarray(audio, dtype=np.float64)
    n = np.arange(x.size)
    bb = x * np.exp(-2j * np.pi * SAME_CENTER_HZ * n / sample_rate)
    raw = fsk_demod(bb, sample_rate, threshold_hz=0.0, smooth_samples=sps // 2,
                    channel_bw_hz=2 * (SAME_MARK_HZ - SAME_SPACE_HZ))
    hits = []                                         # (time_s, text)
    for phase in range(sps):
        bits = raw[phase::sps]
        for align in range(8):
            usable = (bits.size - align) // 8 * 8
            if usable <= 0:
                continue
            data = np.packbits(bits[align:align + usable], bitorder="little").tobytes()
            for marker in (b"\xab\xab\xab\xabZCZC", b"\xab\xab\xab\xabNNNN"):
                start = data.find(marker)
                while start >= 0:
                    text = _printable_run(data, start + 4)
                    t = (((start + 4) * 8 + align) * sps + phase) / sample_rate
                    hits.append((t, _clean(text)))
                    start = data.find(marker, start + 1)
    return _merge(hits, merge_window_s=0.5, bit_s=1 / SAME_BAUD)


def _printable_run(data, start, limit=268):
    end = start
    while end < len(data) and end - start < limit and 0x20 <= data[end] < 0x7F:
        end += 1
    return data[start:end].decode("ascii")


def _clean(text):
    if text.startswith("NNNN"):
        return "NNNN"
    m = SAME_HEADER.match(text)
    return m.group(0) if m else text


def _merge(hits, merge_window_s, bit_s):
    """Group hits closer than merge_window_s (one burst read at several
    phases), keep each group's most common text, then fold repeats of the
    same text into one entry."""
    hits.sort()
    groups, current = [], []
    for t, text in hits:
        if current and t - current[-1][0] > merge_window_s:
            groups.append(current)
            current = []
        current.append((t, text))
    if current:
        groups.append(current)
    out = []
    for g in groups:
        texts = [text for _, text in g]
        best = max(set(texts), key=lambda s: (texts.count(s), bool(SAME_HEADER.match(s))))
        t0 = min(t for t, text in g if text == best)
        for entry in out:
            if entry["text"] == best:
                entry["copies"] += 1
                break
        else:
            out.append({"text": best, "time_s": round(t0, 3), "copies": 1})
    return out


def parse_same(text):
    """Split a SAME header into its fields; None if it is not one."""
    m = SAME_HEADER.match(text)
    if not m:
        return None
    org, event, locs, purge, issued, sender = m.groups()
    return {"originator": org, "originator_name": ORIGINATORS.get(org, "?"),
            "event": event, "event_name": EVENTS.get(event, "?"),
            "locations": locs.strip("-").split("-"),
            "valid_for": f"{purge[:2]}h{purge[2:]}m",
            "issued_utc": f"day {issued[:3]}, {issued[3:5]}:{issued[5:]}",
            "sender": sender}


# --- main --------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--file", help="a SigMF capture at 2 Msps tuned to 162.300 MHz, "
                                  "instead of the radio")
    p.add_argument("--freq", type=float,
                   help="channel in MHz (162.400-162.550); default: the strongest")
    p.add_argument("--seconds", type=float, default=30.0, help="how long to record")
    p.add_argument("--lna", type=int, default=32)
    p.add_argument("--vga", type=int, default=28)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--deemphasis-us", type=float, default=0.0,
                   help="FM de-emphasis time constant (0 = off; try 750)")
    p.add_argument("--out", default="noaa", help="prefix for the output files")
    p.add_argument("--save-channel", action="store_true",
                   help="also save the 50 kHz channel IQ (SigMF, ~400 kB/s)")
    p.add_argument("--scan-only", action="store_true",
                   help="print the channel table and stop")
    a = p.parse_args(argv)
    if not 0 < a.seconds <= 3600:
        p.error("--seconds must be in (0, 3600]")

    # 1. snapshot: channel strengths and ADC level
    snap_n = SAMPLE_RATE // 4
    if a.file:
        from sdr_dsp.sources import FileSource
        src = FileSource(a.file, block_size=BLOCK)
        if abs(src.sample_rate - SAMPLE_RATE) > 1 or abs(src.center_freq - CENTER_HZ) > 1:
            p.error(f"{a.file} is {src.sample_rate:g} sps at {src.center_freq / 1e6:g} MHz; "
                    f"this needs {SAMPLE_RATE:g} sps at {CENTER_HZ / 1e6:g} MHz")
        snap = FileSource(a.file, count=snap_n).iq
    else:
        from hackrf_capture import HackRFCapture          # examples/ helper
        src = HackRFCapture(SAMPLE_RATE, CENTER_HZ, lna=a.lna, vga=a.vga, amp=a.amp,
                            block_size=BLOCK)
        snap = src.capture_array(snap_n)
    health = capture_health(snap, SAMPLE_RATE)
    table = channel_table(snap)
    print(f"[*] ADC peak {health['adc_counts']:.0f} of 128 counts "
          f"({health['verdict']})")
    print("[*] channel      above noise")
    best = max(table, key=lambda r: r[1])
    if health["adc_counts"] < 20:
        print(f"[!] the ADC is barely used ({health['adc_counts']:.0f} of 128 counts): "
              "raise --lna (to 40) and --vga (to 40+). At a few counts the "
              "HackRF's own DC offset and the 8-bit steps swamp the signal.")
    for ch, ex in table:
        print(f"    {ch / 1e6:.3f} MHz  {ex:6.1f} dB{'   <- strongest' if ch == best[0] else ''}")
    if a.scan_only:
        return 0
    if a.freq:
        channel = a.freq * 1e6
        if min(abs(channel - c) for c in CHANNELS_HZ) > 1e3:
            p.error("--freq must be one of the seven NWR channels, 162.400-162.550 MHz")
    else:
        channel = best[0]
        if best[1] < 10:
            print("[!] no channel is 10 dB above the noise, and FM needs about "
                  "10-12 dB before the static clears: raise the gain if the ADC "
                  "is barely used, else try a better antenna or spot (a 2 m "
                  "antenna works; NWR is just above the 2 m band)")

    # 2. record the channel
    saved = []
    tap = saved.append if a.save_channel else None
    blocks = int(np.ceil(a.seconds * SAMPLE_RATE / BLOCK))
    print(f"[*] recording {channel / 1e6:.3f} MHz for {a.seconds:g} s ...")
    if a.file:
        audio_blocks = receive_chain(src, channel, deemphasis_us=a.deemphasis_us,
                                     channel_tap=tap).run(max_blocks=blocks)
    else:
        with src:
            audio_blocks = receive_chain(src, channel, deemphasis_us=a.deemphasis_us,
                                         channel_tap=tap).run(max_blocks=blocks)
    audio = np.concatenate(audio_blocks) if audio_blocks else np.zeros(0)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    from sdr_dsp.sinks import write_wav
    write_wav(f"{a.out}.wav", 0.8 * audio / peak if peak else audio, AUDIO_RATE)
    print(f"[*] wrote        : {a.out}.wav ({audio.size / AUDIO_RATE:.1f} s at "
          f"{AUDIO_RATE / 1e3:g} kHz)")
    if saved:
        from sdr_dsp.io import save_iq
        save_iq(f"{a.out}_channel.iq", np.concatenate(saved), CHANNEL_RATE,
                center_freq=channel)
        print(f"[*] wrote        : {a.out}_channel.iq (+ .sigmf-meta), 50 kHz channel IQ")

    # 3. SAME
    found = decode_same(audio)
    if not found:
        print("[*] SAME         : none in this recording (bursts only come with "
              "alerts and the weekly test)")
    for entry in found:
        fields = parse_same(entry["text"])
        print(f"[*] SAME at {entry['time_s']:7.2f} s (x{entry['copies']}): {entry['text']}")
        if fields:
            print(f"      {fields['event']} = {fields['event_name']}, from "
                  f"{fields['originator_name']}, areas {', '.join(fields['locations'])}, "
                  f"valid {fields['valid_for']}, issued {fields['issued_utc']} UTC, "
                  f"sender {fields['sender']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
