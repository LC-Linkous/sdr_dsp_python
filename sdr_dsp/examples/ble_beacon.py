#! /usr/bin/python3
"""ble_beacon.py -- a Bluetooth Low Energy advertising beacon a phone can see.

Builds a BLE 1M advertising packet (ADV_NONCONN_IND, non-connectable) whose
device name is whatever you pass with --name, and repeats it on advertising
channel 37 (2402 MHz). A phone running a BLE scanner (nRF Connect, LightBlue)
lists it by that name, with its RSSI. It tests the digital transmit path
end to end: packet bits -> CRC-24 and whitening -> GFSK (BT 0.5, modulation
index 0.5, 1 Msym/s) -> frequency shift -> HackRFSink.

The packet layer follows the Bluetooth Core Specification, Vol 6, Part B:
  preamble 0xAA | access address 0x8E89BED6 | PDU (header, AdvA, AdvData) |
  CRC-24 (poly 0x00065B, init 0x555555), all sent least significant bit
  first except the CRC (most significant first), with the PDU and CRC
  whitened by the x^7 + x^4 + 1 LFSR seeded from the channel index.
tests/test_ble_beacon.py checks the CRC and whitening against independent
reference values.

  *** TRANSMITTING ***
  2.4 GHz is an unlicensed (ISM) band, but power limits apply, and a beacon
  should not crowd a shared band. Keep the HackRF's gain low (the default,
  with the RF amp off, is plenty for a phone across a room) and the run short.

The radio is tuned 1 MHz above the channel (--lo-offset), so the HackRF's
LO leakage sits outside the 2 MHz advertising channel rather than in the
middle of the packet. Only channel 37 is used: one LO cannot reach 38 or 39
at the same time, and scanners visit every advertising channel in turn.

Without --transmit nothing is keyed: the script builds the packet, receives
it with the library (fsk_demod, sample_symbols), checks the CRC and the name,
and reports the occupied bandwidth.

Run (from sdr_dsp/):
    uv run python examples/ble_beacon.py --name KY4ZR                  # build + check only
    uv run --extra examples-hackrf python examples/ble_beacon.py --name KY4ZR --transmit
"""

import argparse
import hashlib
import sys

import numpy as np

from sdr_dsp import (fsk_demod, gfsk_modulate, occupied_bandwidth,
                     sample_symbols, tune_to_baseband)

SYMBOL_RATE = 1_000_000                  # BLE 1M PHY
SPS = 8
TX_RATE = SYMBOL_RATE * SPS              # 8 Msps
DEVIATION_HZ = 250e3                     # modulation index 0.5
BT = 0.5
CHANNEL_HZ = {37: 2402e6, 38: 2426e6, 39: 2480e6}
DEFAULT_LO_OFFSET_HZ = 1e6

PREAMBLE = 0xAA                          # for an access address whose LSB is 0
ADV_ACCESS_ADDRESS = 0x8E89BED6
CRC_INIT_ADV = 0x555555
ADV_NONCONN_IND = 0x2
PDU_TYPES = {0x0: "ADV_IND", 0x1: "ADV_DIRECT_IND", 0x2: "ADV_NONCONN_IND",
             0x3: "SCAN_REQ", 0x4: "SCAN_RSP", 0x5: "CONNECT_IND",
             0x6: "ADV_SCAN_IND"}
CARRIES_ADV_DATA = {0x0, 0x2, 0x4, 0x6}       # AdvA then AdvData
AD_FLAGS, AD_SHORT_NAME, AD_COMPLETE_NAME = 0x01, 0x08, 0x09


# --- packet layer -----------------------------------------------------------

def bits_lsb_first(data):
    """Bytes as air-order bits: each byte least significant bit first."""
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")


def crc24(pdu_bits, init=CRC_INIT_ADV):
    """BLE CRC-24 over the PDU bits (air order). Returns 24 bits, air order.

    Spec 3.1.1: polynomial x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1, the
    register preset with init (its LSB in position 0), the CRC sent from
    position 23 down (most significant bit first).
    """
    r = [(init >> i) & 1 for i in range(24)]
    for b in pdu_bits:
        fb = r[23] ^ int(b)
        r = [fb] + r[:23]
        for tap in (1, 3, 4, 6, 9, 10):
            r[tap] ^= fb
    return np.array(r[::-1], dtype=np.uint8)


def whiten(bits, channel):
    """BLE data whitening (spec 3.2); applying it twice restores the bits.

    7-bit LFSR, x^7 + x^4 + 1: position 0 preset to 1, positions 1..6 to the
    channel index (MSB in position 1); position 6 is XORed with each bit.
    """
    r = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]
    out = np.empty(len(bits), np.uint8)
    for i, b in enumerate(bits):
        o = r[6]
        out[i] = int(b) ^ o
        r = [o, r[0], r[1], r[2], r[3] ^ o, r[4], r[5]]
    return out


def random_static_address(name):
    """A stable random static device address derived from the name.

    Random static addresses have the two most significant bits set (spec
    Vol 6, Part B, 1.3.2.1). Returned as 6 bytes, most significant first.
    """
    a = bytearray(hashlib.sha256(name.encode()).digest()[:6])
    a[0] |= 0xC0
    return bytes(a)


def adv_pdu(name, address):
    """ADV_NONCONN_IND PDU: header, AdvA (sent LSB byte first), AdvData.

    AdvData: Flags (LE General Discoverable, BR/EDR not supported) and the
    Complete Local Name.
    """
    raw = name.encode("utf-8")
    ad = bytes([2, AD_FLAGS, 0x06, len(raw) + 1, AD_COMPLETE_NAME]) + raw
    if len(ad) > 31:
        raise ValueError(f"name too long: AdvData is {len(ad)} bytes, max 31 "
                         f"(names up to 26 bytes fit)")
    payload = address[::-1] + ad
    header = bytes([ADV_NONCONN_IND | 0x40, len(payload)])   # TxAdd=1: random
    return header + payload


def packet_bits(pdu, channel):
    """Air-order bits of one packet: preamble, access address, whitened
    PDU + CRC."""
    pdu_bits = bits_lsb_first(pdu)
    body = np.concatenate([pdu_bits, crc24(pdu_bits)])
    return np.concatenate([bits_lsb_first([PREAMBLE]),
                           bits_lsb_first(ADV_ACCESS_ADDRESS.to_bytes(4, "little")),
                           whiten(body, channel)])


def parse_packet(bits, channel):
    """Inverse of packet_bits from the access address on. Returns a dict with
    the PDU fields, the name, and whether the CRC checks; None if too short.

    Any advertising-channel PDU parses; the AdvA address and AdvData fields
    are filled for the types that carry them (ADV_IND, ADV_NONCONN_IND,
    SCAN_RSP, ADV_SCAN_IND) and None otherwise."""
    aa = bits_lsb_first(ADV_ACCESS_ADDRESS.to_bytes(4, "little"))
    if len(bits) < 32 + 16 or not np.array_equal(bits[:32], aa):
        return None
    head = whiten(bits[32:32 + 16], channel)
    length = int(np.packbits(head[8:16], bitorder="little")[0])
    total = 16 + 8 * length + 24
    if len(bits) < 32 + total:
        return None
    body = whiten(bits[32:32 + total], channel)
    pdu_bits, crc_bits = body[:-24], body[-24:]
    pdu = np.packbits(pdu_bits, bitorder="little").tobytes()
    kind = pdu[0] & 0x0F
    fields = {}
    if kind in CARRIES_ADV_DATA:
        ad, i = pdu[8:], 0
        while i + 1 < len(ad) and ad[i]:          # length, type, data (bounded:
            fields[ad[i + 1]] = ad[i + 2:i + 1 + ad[i]]   # a bad CRC can mean garbage)
            i += 1 + ad[i]
    name = fields.get(AD_COMPLETE_NAME, fields.get(AD_SHORT_NAME, b""))
    return {"pdu_type": kind, "pdu_name": PDU_TYPES.get(kind, f"type {kind}"),
            "tx_random": bool(pdu[0] & 0x40),
            "address": pdu[2:8][::-1] if kind in CARRIES_ADV_DATA else None,
            "flags": fields.get(AD_FLAGS), "fields": fields,
            "name": name.decode("utf-8", "replace"), "length": length,
            "crc_ok": bool(np.array_equal(crc24(pdu_bits), crc_bits))}


# --- modulation --------------------------------------------------------------

def build(name, *, channel=37, interval_s=0.02, lo_offset_hz=DEFAULT_LO_OFFSET_HZ,
          level=0.9):
    """One advertising interval at TX_RATE: the packet, then silence.

    The packet is GFSK at baseband, ramped up and down over 2 us of plain
    carrier on either side (no on/off splatter), then shifted to
    -lo_offset_hz. Returns (iq, bits, pdu).
    """
    pdu = adv_pdu(name, random_static_address(name))
    bits = packet_bits(pdu, channel)
    burst = gfsk_modulate(bits, TX_RATE, SPS, DEVIATION_HZ, bt=BT)
    ramp = np.sin(0.5 * np.pi * np.linspace(0, 1, 2 * SPS)) ** 2
    burst = np.concatenate([burst[0] * ramp, burst, burst[-1] * ramp[::-1]])
    iq = np.zeros(int(round(interval_s * TX_RATE)), np.complex64)
    iq[:burst.size] = level * burst
    return tune_to_baseband(iq, TX_RATE, lo_offset_hz).astype(np.complex64), bits, pdu


def receive(iq, *, channel=37, lo_offset_hz=DEFAULT_LO_OFFSET_HZ):
    """Receive one interval with the library and parse the packet.

    Returns (parsed_packet_or_None, occupied_bw_hz).
    """
    base = tune_to_baseband(iq, TX_RATE, -lo_offset_hz)       # channel to 0 Hz
    on = np.flatnonzero(np.abs(base) > 0.1)
    burst = base[on[0]:on[-1] + 1]
    bw = occupied_bandwidth(burst, TX_RATE)
    raw = fsk_demod(burst, TX_RATE, smooth_samples=SPS // 2,
                    channel_bw_hz=2 * (DEVIATION_HZ + SYMBOL_RATE / 2))
    bits = sample_symbols(raw, SPS)
    aa = bits_lsb_first(ADV_ACCESS_ADDRESS.to_bytes(4, "little"))
    pre = bits_lsb_first([PREAMBLE])
    sync = np.concatenate([pre, aa])
    for k in range(len(bits) - len(sync)):
        if np.array_equal(bits[k:k + len(sync)], sync):
            return parse_packet(bits[k + 8:], channel), bw
    return None, bw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", required=True,
                   help="the device name a scanner will show (up to 26 bytes)")
    p.add_argument("--channel", type=int, default=37, choices=sorted(CHANNEL_HZ))
    p.add_argument("--interval", type=float, default=0.02,
                   help="advertising interval in seconds (0.02-10.24)")
    p.add_argument("--lo-offset", type=float, default=DEFAULT_LO_OFFSET_HZ,
                   help="tune the radio this far above the channel (Hz)")
    p.add_argument("--tx-gain", type=int, default=20,
                   help="HackRF TX VGA gain, dB (0-47)")
    p.add_argument("--amp", action="store_true", help="enable the +14 dB RF amp")
    p.add_argument("--duration", type=float, default=60.0,
                   help="seconds to keep advertising (max 600)")
    p.add_argument("--transmit", action="store_true",
                   help="actually key the HackRF (otherwise build and check only)")
    a = p.parse_args(argv)
    if not 0.02 <= a.interval <= 10.24:
        p.error("--interval must be 0.02 to 10.24 s (the BLE range)")
    if not 0 < a.duration <= 600:
        p.error("--duration must be in (0, 600] seconds")

    iq, bits, pdu = build(a.name, channel=a.channel, interval_s=a.interval,
                          lo_offset_hz=a.lo_offset)
    got, bw = receive(iq, channel=a.channel, lo_offset_hz=a.lo_offset)
    if got is None or not got["crc_ok"] or got["name"] != a.name:
        raise RuntimeError(f"self-check failed: received {got}")
    addr = ":".join(f"{b:02X}" for b in got["address"])
    freq = CHANNEL_HZ[a.channel]
    print(f"[*] packet       : ADV_NONCONN_IND, name {got['name']!r}, address {addr} "
          f"(random static), {len(bits)} bits = {len(bits)} us on air")
    print(f"[*] PDU          : {pdu.hex()}")
    print(f"[*] self-check   : demodulated, CRC ok, name matches; occupied "
          f"bandwidth {bw / 1e6:.2f} MHz")
    print(f"[*] channel      : {a.channel} at {freq / 1e6:.0f} MHz (radio LO at "
          f"{(freq + a.lo_offset) / 1e6:.3f} MHz), every {a.interval * 1e3:g} ms")

    if not a.transmit:
        print("[*] dry run: nothing transmitted. Add --transmit to key the HackRF.")
        return 0

    from hackrf_sink import HackRFSink          # examples/ is the script's own folder
    print(f"[!] TRANSMITTING for {a.duration:g} s at TX gain {a.tx_gain} dB"
          f"{' with the RF amp' if a.amp else ''}. Look for {a.name!r} in a BLE "
          "scanner app. Ctrl-C stops it.")
    sink = HackRFSink(TX_RATE, freq + a.lo_offset, tx_gain=a.tx_gain, amp=a.amp,
                      armed=True)
    try:
        sink.transmit(iq, repeat=True, max_duration=a.duration)
    except KeyboardInterrupt:
        print("\n[*] stopped by Ctrl-C; the transmitter is off.")
        return 130
    print("[*] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
