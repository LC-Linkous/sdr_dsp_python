"""examples/ble_beacon.py: the BLE packet layer against independent reference
values, and the modulated packet received back through the library.

A phone accepts a packet only if every bit is right, so the CRC and the
whitening are checked against values computed by code that is not ours:
  - CRC-24: scapy's BTLE.compute_crc (scapy.layers.bluetooth4LE);
  - whitening: the per-channel XOR table of the JiaoXianjun/BTLE project
    (host/btle-tools/src/scramble_table.h), a HackRF BLE transmitter.
"""

import numpy as np
import pytest

from helpers.scripts import load_script
from helpers.signals import noise
from sdr_dsp import instantaneous_frequency

ble = load_script("examples/ble_beacon.py", dir_on_path=True)


def _crc_bytes(pdu_hex):
    bits = ble.crc24(ble.bits_lsb_first(bytes.fromhex(pdu_hex)))
    return np.packbits(bits, bitorder="little").tobytes().hex()


@pytest.mark.parametrize("pdu, crc", [
    ("4210525a34594bc002010606094b59345a52", "ddbd4a"),   # an ADV_NONCONN_IND
    ("40060102030405c0", "655808"),                       # ADV_IND, AdvA only
    ("4225" + "ff" * 37, "3fbe13"),                       # longest legacy PDU
    ("0000", "1db538"),                                   # empty PDU
])
def test_crc24_matches_scapy(pdu, crc):
    # the three bytes as they follow the PDU in the packet (scapy's layout)
    assert _crc_bytes(pdu) == crc


@pytest.mark.parametrize("channel, first_bytes", [
    (0, [64, 178, 188, 195, 31, 55, 74, 95, 133, 246, 156, 154]),
    (37, [141, 210, 87, 161, 61, 167, 102, 176, 117, 49, 17, 72]),
    (38, [214, 197, 68, 32, 89, 222, 225, 143, 27, 165, 175, 66]),
    (39, [31, 55, 74, 95, 133, 246, 156, 154, 193, 214, 197, 68]),
])
def test_whitening_sequence_matches_the_reference_table(channel, first_bytes):
    seq = ble.whiten(np.zeros(8 * len(first_bytes), np.uint8), channel)
    assert np.packbits(seq, bitorder="little").tolist() == first_bytes


def test_whitening_is_its_own_inverse():
    bits = np.random.default_rng(1).integers(0, 2, 300).astype(np.uint8)
    assert np.array_equal(ble.whiten(ble.whiten(bits, 37), 37), bits)
    assert not np.array_equal(ble.whiten(bits, 37), ble.whiten(bits, 38))


def test_adv_pdu_layout():
    addr = bytes.fromhex("C04B59345A52")
    pdu = ble.adv_pdu("KY4ZR", addr)
    assert pdu.hex() == "4210525a34594bc002010606094b59345a52"
    assert pdu[0] == 0x42                      # ADV_NONCONN_IND, TxAdd = random
    assert pdu[1] == len(pdu) - 2              # header length field
    assert ble.random_static_address("KY4ZR")[0] >> 6 == 0b11
    assert ble.random_static_address("KY4ZR") == ble.random_static_address("KY4ZR")
    with pytest.raises(ValueError, match="too long"):
        ble.adv_pdu("x" * 27, addr)
    ble.adv_pdu("x" * 26, addr)                # the longest name that fits


def test_packet_starts_with_preamble_and_access_address_and_parses_back():
    pdu = ble.adv_pdu("KY4ZR", ble.random_static_address("KY4ZR"))
    bits = ble.packet_bits(pdu, 37)
    assert bits.size == 8 * (1 + 4 + len(pdu) + 3)
    # preamble alternates into the access address (0x8E89BED6, LSB first)
    assert bits[:8].tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert bits[8] == 0 and bits[7] == 1
    got = ble.parse_packet(bits[8:], 37)
    assert got["crc_ok"] and got["name"] == "KY4ZR" and got["tx_random"]
    assert got["pdu_type"] == ble.ADV_NONCONN_IND
    bad = bits.copy()
    bad[8 + 32 + 60] ^= 1                      # one bit of the AdvData
    assert ble.parse_packet(bad[8:], 37)["crc_ok"] is False
    assert ble.parse_packet(bits[8:], 38)["crc_ok"] is False   # wrong channel
    assert ble.parse_packet(bits[8:20], 37) is None


def test_modulated_packet_is_ble_1m_gfsk():
    iq, bits, _ = ble.build("KY4ZR")
    base = ble.tune_to_baseband(iq, ble.TX_RATE, -ble.DEFAULT_LO_OFFSET_HZ)
    on = np.flatnonzero(np.abs(base) > 1e-6)
    assert on[0] <= 1                          # packet at the start of the interval
    # the bits, plus a 2 us ramp either side (whose end samples are zero)
    assert on[-1] - on[0] + 1 == (bits.size + 4) * ble.SPS - 2
    # modulation index 0.5: a run of equal bits settles at +-250 kHz
    f = instantaneous_frequency(base[on[0]:on[-1]], sample_rate=ble.TX_RATE)
    assert np.max(np.abs(f)) == pytest.approx(ble.DEVIATION_HZ, rel=0.03)
    assert np.max(np.abs(iq)) <= 1.0           # within the DAC's full scale


def test_receive_recovers_the_packet_with_noise_and_a_frequency_error():
    iq, _, _ = ble.build("KY4ZR")
    got, bw = ble.receive(iq)
    assert got["crc_ok"] and got["name"] == "KY4ZR"
    assert 0.9e6 < bw < 1.2e6                  # ~1 MHz occupied
    # a HackRF is within ~20 ppm: about 50 kHz at 2.4 GHz. Add that and noise
    n = np.arange(iq.size)
    off = (iq * np.exp(2j * np.pi * 50e3 * n / ble.TX_RATE)).astype(np.complex64)
    noisy = off + noise(iq.size, sigma=0.05, seed=4)
    got, _ = ble.receive(noisy)
    assert got is not None and got["crc_ok"] and got["name"] == "KY4ZR"


def test_main_dry_run_and_transmit_wiring(monkeypatch, capsys):
    assert ble.main(["--name", "KY4ZR"]) == 0
    assert "dry run" in capsys.readouterr().out
    calls = []

    class FakeSink:
        def __init__(self, rate, freq, **kw):
            calls.append(("init", rate, freq, kw))

        def transmit(self, iq, **kw):
            calls.append(("transmit", iq.size, kw))

    import hackrf_sink                          # examples/ is on sys.path (dir_on_path)
    monkeypatch.setattr(hackrf_sink, "HackRFSink", FakeSink)
    assert ble.main(["--name", "KY4ZR", "--transmit", "--duration", "5"]) == 0
    (_, rate, freq, kw), (_, size, tkw) = calls
    assert rate == ble.TX_RATE and freq == 2402e6 + 1e6
    assert kw == {"tx_gain": 20, "amp": False, "armed": True}
    assert size == int(0.02 * ble.TX_RATE)
    assert tkw == {"repeat": True, "max_duration": 5.0}


def test_ctrl_c_while_transmitting_exits_cleanly(monkeypatch, capsys):
    class InterruptedSink:
        def __init__(self, *a, **kw):
            pass

        def transmit(self, iq, **kw):
            raise KeyboardInterrupt          # HackRFSink re-raises after stopping

    import hackrf_sink
    monkeypatch.setattr(hackrf_sink, "HackRFSink", InterruptedSink)
    assert ble.main(["--name", "KY4ZR", "--transmit"]) == 130
    assert "stopped by Ctrl-C" in capsys.readouterr().out
