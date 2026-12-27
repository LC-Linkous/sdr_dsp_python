#! /usr/bin/python3
"""ble_receiver.py -- receive Bluetooth Low Energy advertisements with the library.

The receive-side twin of ble_beacon.py, and a test of the digital receive
path on real signals: real transmitters, with real frequency error, timing
and noise. It records advertising channel 37 (2402 MHz), finds each packet
burst, demodulates it (fsk_demod with an automatic threshold, which absorbs
the transmitter's frequency offset; sample_symbols for the bit clock), finds
the access address, de-whitens, checks the CRC-24 and parses the PDU with
ble_beacon's packet layer. It prints every packet and a per-device summary.

Phones, watches, earbuds and laptops nearby advertise too, so expect more
than the device you are testing. Most phones advertise with a random address
and no name; a device under test usually sets a name (--name filters on it).

Receive only: nothing is transmitted.

Run (from sdr_dsp/):
    uv run --extra examples-hackrf python examples/ble_receiver.py --seconds 3
    uv run --extra examples-hackrf python examples/ble_receiver.py --name ESP32
    uv run python examples/ble_receiver.py --file capture.sigmf-meta
"""

import argparse
import sys

import numpy as np

from ble_beacon import (ADV_ACCESS_ADDRESS, BT, CHANNEL_HZ, DEFAULT_LO_OFFSET_HZ,
                        DEVIATION_HZ, SYMBOL_RATE, bits_lsb_first, parse_packet)
from sdr_dsp import (design_lowpass, find_bursts, fir_apply_centered, fsk_demod,
                     gfsk_modulate, instantaneous_frequency, sample_symbols,
                     tune_to_baseband)

SPS = 4
SAMPLE_RATE = SYMBOL_RATE * SPS          # 4 Msps
AA_BITS = bits_lsb_first(ADV_ACCESS_ADDRESS.to_bytes(4, "little"))
MIN_PACKET_US = 80                        # shortest advertising packet: 80 bits
DETECT_DB = 12.0                          # burst threshold above the noise floor


def decode_capture(iq, *, channel=37, sample_rate=SAMPLE_RATE,
                   lo_offset_hz=DEFAULT_LO_OFFSET_HZ):
    """Every advertising packet in a capture tuned lo_offset_hz above the
    channel. Returns a list of dicts: parse_packet's fields plus time_s,
    level_dbfs (burst power) and cfo_khz (its mean frequency offset)."""
    sps = int(round(sample_rate / SYMBOL_RATE))
    x = tune_to_baseband(np.asarray(iq, np.complex64), sample_rate, -lo_offset_hz)
    x = fir_apply_centered(x, design_lowpass(sample_rate, 0.8e6, num_taps=4 * sps + 1))
    mag = np.abs(x)
    floor = float(np.median(mag)) or 1e-12
    spans = find_bursts(x, threshold=floor * 10 ** (DETECT_DB / 20),
                        min_gap=4 * sps, min_len=MIN_PACKET_US * sps)
    packets = []
    for start, stop in spans:
        lo, hi = max(0, start - 2 * sps), min(x.size, stop + 2 * sps)
        burst = x[lo:hi]
        raw = fsk_demod(burst, sample_rate, threshold_hz=None, smooth_samples=sps // 2,
                        channel_bw_hz=2 * (DEVIATION_HZ + SYMBOL_RATE / 2))
        bits = sample_symbols(raw, sps)
        k = _find(bits, AA_BITS)
        if k < 0:
            continue
        got = parse_packet(bits[k:], channel)
        if got is None:
            continue
        cfo = _frequency_offset(burst, bits, k, got["length"], sample_rate, sps)
        got.update(time_s=start / sample_rate,
                   level_dbfs=float(10 * np.log10(np.mean(mag[start:stop] ** 2) + 1e-20)),
                   cfo_khz=float(cfo) / 1e3)
        packets.append(got)
    return packets


def _frequency_offset(burst, bits, k, length, sample_rate, sps):
    """Data-aided frequency offset of one packet, in Hz.

    Regenerates the clean GFSK frequency trajectory of the bits just decoded
    (access address through CRC), aligns it with the burst's instantaneous
    frequency, and takes the median difference. A plain mean, or the midpoint
    of the 1 and 0 frequencies, is biased by the data: with BT 0.5 the
    Gaussian's intersymbol interference does not average out over one short
    packet (40 kHz read as 47-65 kHz in testing).
    """
    n_bits = min(len(bits) - k, 32 + 16 + 8 * length + 24)
    ref = instantaneous_frequency(
        gfsk_modulate(bits[k:k + n_bits], sample_rate, sps, DEVIATION_HZ, bt=BT),
        sample_rate=sample_rate)
    meas = instantaneous_frequency(burst, sample_rate=sample_rate)
    if meas.size < ref.size:
        return float(np.median(meas))
    score = np.correlate(meas - meas.mean(), ref - ref.mean(), mode="valid")
    lag = int(np.argmax(score))
    trim = 2 * sps                                 # skip the filter's edges
    diff = meas[lag + trim:lag + ref.size - trim] - ref[trim:-trim]
    return float(np.median(diff))


def describe(fields):
    """A one-line description of what a packet advertises: its name, else the
    payload kind (iBeacon with UUID/major/minor, manufacturer data with the
    company ID, 16-bit service data or UUIDs)."""
    from ble_beacon import AD_COMPLETE_NAME, AD_SHORT_NAME
    for t in (AD_COMPLETE_NAME, AD_SHORT_NAME):
        if t in fields:
            return fields[t].decode("utf-8", "replace")
    mfr = fields.get(0xFF)
    if mfr is not None and len(mfr) >= 2:
        company = int.from_bytes(mfr[:2], "little")
        if company == 0x004C and mfr[2:4] == b"\x02\x15" and len(mfr) >= 25:
            u = mfr[4:20].hex()
            uuid = f"{u[:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:]}"
            major, minor = int.from_bytes(mfr[20:22], "big"), int.from_bytes(mfr[22:24], "big")
            return f"iBeacon {uuid} major {major} minor {minor}"
        return f"manufacturer data, company 0x{company:04X}"
    svc = fields.get(0x16)
    if svc is not None and len(svc) >= 2:
        return f"service data, UUID 0x{int.from_bytes(svc[:2], 'little'):04X}"
    for t in (0x02, 0x03):
        if t in fields and len(fields[t]) >= 2:
            return f"service UUID 0x{int.from_bytes(fields[t][:2], 'little'):04X}"
    return ""


def _find(bits, pattern):
    n = len(pattern)
    for k in range(len(bits) - n + 1):
        if np.array_equal(bits[k:k + n], pattern):
            return k
    return -1


def summarize(packets):
    """Per transmitting device (by address): packet and CRC counts, and from
    the good-CRC packets only, the name, mean level and frequency offset (a
    corrupted packet's name or level can be garbage). Sorted by packet count."""
    devices = {}
    for p in packets:
        if p["address"] is None:
            continue
        d = devices.setdefault(p["address"], {"address": p["address"], "packets": 0,
                                              "crc_ok": 0, "names": [], "levels": [],
                                              "cfos": [], "kinds": [], "infos": []})
        d["packets"] += 1
        if p["crc_ok"]:
            d["crc_ok"] += 1
            d["names"].append(p["name"])
            d["kinds"].append(p["pdu_name"])
            d["infos"].append(describe(p["fields"]))
            d["levels"].append(p["level_dbfs"])
            d["cfos"].append(p["cfo_khz"])
    out = sorted(devices.values(), key=lambda d: -d["packets"])
    for d in out:
        names, kinds, infos = d.pop("names"), d.pop("kinds"), d.pop("infos")
        d["name"] = max(set(names), key=names.count) if names else ""
        d["pdu"] = max(set(kinds), key=kinds.count) if kinds else ""
        d["info"] = max(set(infos), key=infos.count) if infos else ""
        levels, cfos = d.pop("levels"), d.pop("cfos")
        d["level_dbfs"] = float(np.mean(levels)) if levels else None
        d["cfo_khz"] = float(np.mean(cfos)) if cfos else None
    return out


def _addr(a):
    return ":".join(f"{b:02X}" for b in a) if a is not None else "-"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--file", help="a SigMF capture at 4 Msps, tuned 1 MHz above the channel")
    p.add_argument("--seconds", type=float, default=3.0, help="how long to record (max 20)")
    p.add_argument("--channel", type=int, default=37, choices=sorted(CHANNEL_HZ))
    p.add_argument("--name", default="",
                   help="only show devices whose name or payload description contains "
                        "this (e.g. ESP32, iBeacon, a UUID)")
    p.add_argument("--lna", type=int, default=24)
    p.add_argument("--vga", type=int, default=20)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--save", help="also save the capture as SigMF under this name")
    p.add_argument("--all", action="store_true", help="list every packet, not just the summary")
    a = p.parse_args(argv)
    if not 0 < a.seconds <= 20:
        p.error("--seconds must be in (0, 20]")
    center = CHANNEL_HZ[a.channel] + DEFAULT_LO_OFFSET_HZ

    if a.file:
        from sdr_dsp.sources import FileSource
        src = FileSource(a.file)
        if abs(src.sample_rate - SAMPLE_RATE) > 1 or abs(src.center_freq - center) > 1:
            p.error(f"{a.file} is {src.sample_rate:g} sps at {src.center_freq / 1e6:g} MHz; "
                    f"this needs {SAMPLE_RATE:g} sps at {center / 1e6:g} MHz")
        iq = src.iq
    else:
        from hackrf_capture import HackRFCapture          # examples/ helper
        print(f"[*] recording channel {a.channel} ({CHANNEL_HZ[a.channel] / 1e6:.0f} MHz) "
              f"for {a.seconds:g} s, LO at {center / 1e6:.3f} MHz ...")
        iq = HackRFCapture(SAMPLE_RATE, center, lna=a.lna, vga=a.vga,
                           amp=a.amp).capture_array(int(a.seconds * SAMPLE_RATE))
    if a.save:
        from sdr_dsp.io import save_iq
        save_iq(a.save, iq, SAMPLE_RATE, center_freq=center)
        print(f"[*] saved {a.save}")

    packets = decode_capture(iq, channel=a.channel)
    every = summarize(packets)
    devices = [d for d in every if a.name.lower() in d["info"].lower()]
    keep = {d["address"] for d in devices}
    shown = [q for q in packets if not a.name or q["address"] in keep]
    good = sum(q["crc_ok"] for q in packets)
    peak = float(np.max(np.abs(iq))) * 128 if len(iq) else 0.0
    print(f"[*] {len(packets)} packets with the advertising access address, "
          f"{good} with a good CRC; ADC peak {peak:.0f} of 128 counts")
    if peak < 20:
        print("[!] the ADC is barely used: raise --lna / --vga")
    if a.all:
        for q in shown:
            print(f"    {q['time_s'] * 1e3:9.2f} ms  {q['pdu_name']:15} {_addr(q['address'])}  "
                  f"CRC {'ok ' if q['crc_ok'] else 'BAD'} {q['level_dbfs']:6.1f} dBFS  "
                  f"{q['cfo_khz']:+6.1f} kHz  {describe(q['fields']) or '-'}")
    print("[*] devices (good-CRC packets only for level, offset and payload):")
    print("    address            packets  CRC ok   level        offset     "
          "type             payload")
    for d in devices:
        lvl = f"{d['level_dbfs']:6.1f} dBFS" if d["level_dbfs"] is not None else "      -     "
        cfo = f"{d['cfo_khz']:+6.1f} kHz" if d["cfo_khz"] is not None else "     -    "
        print(f"    {_addr(d['address'])}  {d['packets']:7d} {d['crc_ok']:7d}  {lvl}  "
              f"{cfo}  {d['pdu']:15}  {d['info'] or '-'}")
    if a.name and not devices and every:
        print(f"[!] no device matches {a.name!r}; {len(every)} other(s) were heard. "
              "Many beacons send no name (an iBeacon, for one): run without --name "
              "to see them all.")
    if not packets:
        print("[!] nothing decoded: is anything advertising nearby, and is the ADC "
              "level reasonable (raise --lna / --vga if the peak is a few counts)?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
