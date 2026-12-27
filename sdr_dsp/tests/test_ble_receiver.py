"""examples/ble_receiver.py: packets from several synthetic devices -- with
their own frequency offsets and levels, one corrupted, one without
advertising data -- are found, checked and summarized."""

import numpy as np
import pytest

from helpers.scripts import load_script
from sdr_dsp import gfsk_modulate
from sdr_dsp.io import save_iq

rx = load_script("examples/ble_receiver.py", dir_on_path=True)
ble = load_script("examples/ble_beacon.py", dir_on_path=True)
FS = rx.SAMPLE_RATE


def _packet_iq(pdu, *, amp=0.5, cfo_hz=0.0, flip_bit=None):
    bits = ble.packet_bits(pdu, 37)
    if flip_bit is not None:
        bits = bits.copy()
        bits[flip_bit] ^= 1
    iq = gfsk_modulate(bits, FS, rx.SPS, ble.DEVIATION_HZ, bt=ble.BT)
    n = np.arange(iq.size)
    return (amp * iq * np.exp(2j * np.pi * cfo_hz * n / FS)).astype(np.complex64)


def _adv_ind(name, address):
    pdu = bytearray(ble.adv_pdu(name, address))
    pdu[0] = (pdu[0] & 0xF0) | 0x0                     # ADV_IND, connectable
    return bytes(pdu)


ESP = bytes.fromhex("24A16012ABCD")
SCAN_REQ = bytes([0x43, 12]) + bytes(range(12))       # ScanA + AdvA, no AdvData


def _capture(seed=0):
    """60 ms of channel 37, tuned 1 MHz above it, with five packets."""
    rng = np.random.default_rng(seed)
    x = 0.004 * (rng.standard_normal(int(0.06 * FS))
                 + 1j * rng.standard_normal(int(0.06 * FS))).astype(np.complex64)
    beacon = ble.adv_pdu("KY4ZR", ble.random_static_address("KY4ZR"))
    plan = [(0.005, _packet_iq(beacon, cfo_hz=40e3)),
            (0.015, _packet_iq(_adv_ind("ESP32-KY4ZR", ESP), cfo_hz=-60e3)),
            (0.025, _packet_iq(_adv_ind("ESP32-KY4ZR", ESP), amp=0.05, cfo_hz=-60e3)),
            (0.035, _packet_iq(beacon, flip_bit=8 + 32 + 70)),        # corrupted
            (0.045, _packet_iq(SCAN_REQ))]
    for t, burst in plan:
        i = int(t * FS)
        x[i:i + burst.size] += burst
    n = np.arange(x.size)
    return (x * np.exp(-2j * np.pi * rx.DEFAULT_LO_OFFSET_HZ * n / FS)).astype(np.complex64)


def test_decode_capture_finds_every_packet_with_its_offset_and_level():
    pk = rx.decode_capture(_capture())
    assert [p["pdu_name"] for p in pk] == ["ADV_NONCONN_IND", "ADV_IND", "ADV_IND",
                                           "ADV_NONCONN_IND", "SCAN_REQ"]
    assert [p["crc_ok"] for p in pk] == [True, True, True, False, True]
    assert [round(p["time_s"] * 1e3) for p in pk] == [5, 15, 25, 35, 45]
    assert pk[0]["name"] == "KY4ZR" and pk[1]["name"] == "ESP32-KY4ZR"
    assert pk[1]["address"] == ESP
    assert pk[4]["address"] is None and pk[4]["name"] == ""   # SCAN_REQ: no AdvData
    assert pk[0]["cfo_khz"] == pytest.approx(40, abs=2)
    assert pk[1]["cfo_khz"] == pytest.approx(-60, abs=2)
    assert pk[2]["cfo_khz"] == pytest.approx(-60, abs=5)       # the weak copy
    assert pk[1]["level_dbfs"] - pk[2]["level_dbfs"] == pytest.approx(20, abs=1)


def test_summarize_groups_by_device():
    devices = rx.summarize(rx.decode_capture(_capture()))
    by_name = {d["name"]: d for d in devices}
    esp, beacon = by_name["ESP32-KY4ZR"], by_name["KY4ZR"]
    assert (esp["packets"], esp["crc_ok"]) == (2, 2)
    assert (beacon["packets"], beacon["crc_ok"]) == (2, 1)    # one corrupted
    assert esp["cfo_khz"] == pytest.approx(-60, abs=3)
    assert len(devices) == 2                                  # SCAN_REQ has no AdvA


def test_noise_alone_decodes_nothing():
    rng = np.random.default_rng(5)
    noise = 0.004 * (rng.standard_normal(FS // 20) + 1j * rng.standard_normal(FS // 20))
    assert rx.decode_capture(noise.astype(np.complex64)) == []


def test_main_on_a_file_prints_the_devices(tmp_path, capsys):
    cap = tmp_path / "ble.iq"
    save_iq(cap, _capture(), FS, center_freq=2402e6 + 1e6)
    assert rx.main(["--file", str(cap), "--all"]) == 0
    out = capsys.readouterr().out
    assert "5 packets with the advertising access address, 4 with a good CRC" in out
    assert "ESP32-KY4ZR" in out and "24:A1:60:12:AB:CD" in out and "CRC BAD" in out
    assert rx.main(["--file", str(cap), "--name", "esp32"]) == 0
    out = capsys.readouterr().out.split("devices")[1]
    assert "ESP32-KY4ZR" in out and "KY4ZR " not in out.replace("ESP32-KY4ZR", "")


def test_main_rejects_a_capture_at_the_wrong_tuning(tmp_path):
    cap = tmp_path / "other.iq"
    save_iq(cap, np.zeros(1000, np.complex64), 4e6, center_freq=2402e6)
    with pytest.raises(SystemExit):
        rx.main(["--file", str(cap)])


# the manufacturer data of a real ESP32 iBeacon, captured 2026-12-27
ESP32_IBEACON = bytes.fromhex("4c000215f0b0f0b000004000800000000000000100010001c5")


@pytest.mark.parametrize("fields, text", [
    ({0x09: b"ESP32-KY4ZR", 0xFF: ESP32_IBEACON}, "ESP32-KY4ZR"),       # a name wins
    ({0x08: b"ESP"}, "ESP"),                                            # short name
    ({0xFF: ESP32_IBEACON},
     "iBeacon f0b0f0b0-0000-4000-8000-000000000001 major 1 minor 1"),
    ({0xFF: bytes.fromhex("e5021122")}, "manufacturer data, company 0x02E5"),
    ({0x16: bytes.fromhex("f3fe4a17")}, "service data, UUID 0xFEF3"),
    ({0x03: bytes.fromhex("aafe")}, "service UUID 0xFEAA"),
    ({}, ""),
])
def test_describe_names_the_payload(fields, text):
    assert rx.describe(fields) == text


def test_main_explains_an_empty_name_filter_and_describes_nameless_devices(tmp_path, capsys):
    iq = np.zeros(int(0.02 * FS), np.complex64)
    rng = np.random.default_rng(7)
    iq += 0.004 * (rng.standard_normal(iq.size) + 1j * rng.standard_normal(iq.size))
    pdu = bytes([0x46, 6 + 2 + len(ESP32_IBEACON)]) + ESP[::-1] + \
        bytes([len(ESP32_IBEACON) + 1, 0xFF]) + ESP32_IBEACON      # ADV_SCAN_IND, iBeacon
    burst = _packet_iq(pdu, cfo_hz=8e3)
    iq[2000:2000 + burst.size] += burst
    n = np.arange(iq.size)
    iq = (iq * np.exp(-2j * np.pi * rx.DEFAULT_LO_OFFSET_HZ * n / FS)).astype(np.complex64)
    cap = tmp_path / "ibeacon.iq"
    save_iq(cap, iq, FS, center_freq=2403e6)
    assert rx.main(["--file", str(cap)]) == 0
    out = capsys.readouterr().out
    assert "ADV_SCAN_IND" in out and "iBeacon f0b0f0b0-0000-4000-8000-000000000001" in out
    assert rx.main(["--file", str(cap), "--name", "ESP32"]) == 0
    assert "no device matches 'ESP32'; 1 other(s) were heard" in capsys.readouterr().out
    assert rx.main(["--file", str(cap), "--name", "ibeacon"]) == 0
    assert "major 1 minor 1" in capsys.readouterr().out
    assert "barely used" not in out             # a 0.5-amplitude burst is ~64 counts


def test_main_warns_when_the_adc_is_barely_used(tmp_path, capsys):
    cap = tmp_path / "quiet.iq"
    rng = np.random.default_rng(8)
    quiet = 0.01 * (rng.standard_normal(FS // 50) + 1j * rng.standard_normal(FS // 50))
    save_iq(cap, quiet.astype(np.complex64), FS, center_freq=2403e6)
    assert rx.main(["--file", str(cap)]) == 0
    assert "the ADC is barely used" in capsys.readouterr().out
