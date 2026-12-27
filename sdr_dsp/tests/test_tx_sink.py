"""Tests for the transmit-side device seam.

What CAN be tested in software: the TXSink protocol, the LoopbackSink, the
LiveLink wiring (protocol genuinely drives a sink), and the device-adapter
safety guard. What CANNOT: actual over-the-air transmission, timing, and
regulatory behavior -- those need a bench and are not asserted here.
"""

import numpy as np
import pytest

from sdr_dsp.sinks import TXSink, LoopbackSink
from sdr_dsp.link import ARQ, LiveLink, EventLog
from sdr_dsp.core import build_frame, find_frames, fsk_modulate, fsk_demod
from sdr_dsp.link.protocol import TYPE_DATA
from sdr_dsp.link.protocol import pack_payload
from helpers.signals import bytes_modulate, bytes_demodulate

FS = 1e6
SPS = 20


def _modulate(payload):
    return fsk_modulate(build_frame(payload), FS, SPS, 50e3)


def _demodulate(iq):
    bits = fsk_demod(iq, FS)[SPS // 2::SPS]
    return find_frames(np.asarray(bits, dtype=np.uint8))


# -- protocol conformance ---------------------------------------------------

def test_loopback_satisfies_txsink():
    assert isinstance(LoopbackSink(FS), TXSink)


def test_loopback_buffers_transmitted_iq():
    sink = LoopbackSink(FS)
    sink.transmit(np.ones(100, dtype=np.complex64))
    sink.transmit(np.ones(50, dtype=np.complex64))
    assert len(sink.buffer) == 150
    assert sink.transmit_count == 2


def test_loopback_clear():
    sink = LoopbackSink(FS)
    sink.transmit(np.ones(10, dtype=np.complex64))
    sink.clear()
    assert len(sink.buffer) == 0 and sink.transmit_count == 0


# -- LiveLink wiring (the seam genuinely drives a sink) --------------------


def test_livelink_full_exchange_through_loopback():
    # two stations, each a LiveLink over its own LoopbackSink; shuttle the IQ
    a_eng = ARQ(window_size=1, timeout_ticks=3, max_retries=10)
    b_eng = ARQ(window_size=1, timeout_ticks=3, max_retries=10)
    sink_a, sink_b = LoopbackSink(FS), LoopbackSink(FS)
    A = LiveLink(a_eng, sink_a, _modulate, _demodulate, station="A")
    B = LiveLink(b_eng, sink_b, _modulate, _demodulate, station="B")

    A.send(b"HELLO")
    delivered = []
    for _ in range(30):
        if len(sink_a.buffer):
            iq = sink_a.buffer
            sink_a.clear()
            delivered += [o[1] for o in B.on_rx_iq(iq) if o[0] == "deliver"]
        if len(sink_b.buffer):
            iq = sink_b.buffer
            sink_b.clear()
            A.on_rx_iq(iq)
        if a_eng.idle and b_eng.idle:
            break
        A.tick()
        B.tick()
    assert delivered == [b"HELLO"]
    assert a_eng.idle                      # A got its ACK


def test_livelink_records_log():
    eng = ARQ(window_size=1)
    sink = LoopbackSink(FS)
    log = EventLog()
    link = LiveLink(eng, sink, _modulate, _demodulate, log=log, station="A")
    link.send(b"X")
    # the transmission was logged as a structured record
    tx_recs = [r for r in log.records if r["dir"] == "tx"]
    assert len(tx_recs) == 1 and tx_recs[0]["type"] == "DATA"


# -- device-adapter safety guard -------------------------------------------

def test_hackrf_sink_guard_prevents_accidental_tx():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    from hackrf_sink import HackRFSink
    sink = HackRFSink(FS, 433.92e6)         # not armed
    assert isinstance(sink, TXSink)
    with pytest.raises(RuntimeError):
        sink.transmit(np.ones(10, dtype=np.complex64))   # refuses when unarmed


# -- the TX adapter's contract until the bench phase enables it --------------

def test_armed_hackrf_sink_refuses_to_pretend():
    # HackRFSink.transmit() is a guarded STUB: unarmed it raises RuntimeError
    # (above); armed, it must raise NotImplementedError rather than return as
    # if something had gone out. The real device call is enabled on the bench,
    # with an attenuated/wired setup, and this test is then replaced by a
    # hardware-marked one that keys the radio. (An unconditional pytest.skip
    # used to sit here, which tested nothing.)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    import hackrf_sink
    sink = hackrf_sink.HackRFSink(FS, 433.92e6, armed=True)
    sink._dev = object()                       # do not touch a real device
    sink._open = lambda: None
    with pytest.raises(NotImplementedError, match="bench"):
        sink.transmit(np.ones(10, dtype=np.complex64))


def test_loopback_sink_repr():
    sink = LoopbackSink(FS)
    sink.transmit(np.ones(5, dtype=np.complex64))
    assert "5 samples buffered" in repr(sink) and "1 transmits" in repr(sink)


def test_livelink_tick_advances_and_logs(tmp_path):
    log = EventLog()
    eng = ARQ(window_size=1, timeout_ticks=1, max_retries=1)
    sink = LoopbackSink(FS)
    link = LiveLink(eng, sink, bytes_modulate, bytes_demodulate, log=log, station="A")
    link.send(b"Q")
    assert sink.transmit_count == 1
    out1 = link.tick()                           # timeout -> retransmit
    assert sink.transmit_count == 2
    out2 = link.tick()                           # retries exhausted -> failed
    outputs = out1 + out2
    assert any(o[0] == "failed" for o in outputs)
    # the app-level outcome was recorded in the log with a note
    app = [r for r in log.records if r["dir"] == "app"]
    assert app and "failed" in app[-1]["note"]


def test_livelink_logs_received_frames():
    log = EventLog()
    eng = ARQ(window_size=1)
    sink = LoopbackSink(FS)
    link = LiveLink(eng, sink, bytes_modulate, bytes_demodulate, log=log, station="B")
    payload = pack_payload(TYPE_DATA, 0, b"hello")
    link.on_rx_iq(bytes_modulate(payload))
    rx = [r for r in log.records if r["dir"] == "rx"]
    assert rx and rx[-1]["type"] == "DATA" and rx[-1]["crc_ok"] is True
