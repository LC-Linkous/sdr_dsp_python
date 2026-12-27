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
# -- the armed TX path, against a fake hackrfpy device ------------------------

class _FakeHandle:
    """Stands in for hackrfpy's transmit handle (a running hackrf_transfer)."""
    def __init__(self, alive_for=None):
        self.alive_for = alive_for          # polls before it exits by itself
        self.polls = 0
        self.stopped = False

    def is_alive(self):
        self.polls += 1
        return self.alive_for is None or self.polls <= self.alive_for

    def stop(self):
        self.stopped = True
        return (b"", b"", 0)


class _FakeHackRF:
    """Records what HackRFSink asks hackrfpy to do; transmits nothing."""
    def __init__(self, handle=None):
        self.calls = []
        self.handle = handle or _FakeHandle()

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))

    def transmit(self, freq, sample_rate, path, **kw):
        with open(path, "rb") as f:
            self.calls.append(("transmit", freq, sample_rate, f.read(), kw))
        if kw.get("repeat"):                # hackrfpy: open-ended -> a handle
            import logging
            log = logging.getLogger("hackrfpy")
            log.warning("[!] open-ended repeat transmit with no max_duration; "
                        "caller must .stop() the returned handle.")
            log.warning("[!] some other hackrfpy warning")
            return self.handle
        return (b"", b"", 0)


def _armed_sink(handle=None, **kw):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    import hackrf_sink
    sink = hackrf_sink.HackRFSink(FS, 145.55e6, armed=True, **kw)
    sink._dev = _FakeHackRF(handle)
    return sink, hackrf_sink


def test_armed_hackrf_sink_switches_to_tx_and_sends_the_encoded_buffer():
    hackrfpy = pytest.importorskip("hackrfpy")
    iq = (0.5 * np.exp(2j * np.pi * np.arange(64) / 16)).astype(np.complex64)
    sink, _ = _armed_sink(tx_gain=12)
    assert sink.transmit(iq) == (b"", b"", 0)
    (mode, (op, freq, rate, data, kw)) = sink._dev.calls
    assert mode == ("set_mode", "tx")               # hackrfpy's arming step
    assert (op, freq, rate) == ("transmit", 145.55e6, FS)
    assert data == hackrfpy.encode_iq(iq)            # the samples, int8 interleaved
    assert kw == {"txvga": 12, "amp": False, "num_samples": 64}


def test_armed_hackrf_sink_loops_only_with_a_time_limit_and_enforces_it(monkeypatch):
    pytest.importorskip("hackrfpy")
    sink, mod = _armed_sink()
    with pytest.raises(ValueError, match="max_duration"):
        sink.transmit(np.ones(8, np.complex64) * 0.5, repeat=True)
    assert sink._dev.calls == []                     # refused before the device
    monkeypatch.setattr(mod, "POLL_S", 0.001)
    assert sink.transmit(np.ones(8, np.complex64) * 0.5, repeat=True,
                         max_duration=0.05) == (b"", b"", 0)
    kw = sink._dev.calls[-1][-1]
    assert kw == {"txvga": 20, "amp": False, "repeat": True}   # a handle, bounded here
    assert sink._dev.handle.stopped and sink._dev.handle.polls > 5


def test_ctrl_c_stops_a_looping_transmit_at_once_and_is_re_raised(monkeypatch):
    pytest.importorskip("hackrfpy")
    sink, mod = _armed_sink()

    def ctrl_c(_):
        raise KeyboardInterrupt
    monkeypatch.setattr(mod.time, "sleep", ctrl_c)   # Ctrl-C during the first wait
    with pytest.raises(KeyboardInterrupt):
        sink.transmit(np.ones(8, np.complex64) * 0.5, repeat=True, max_duration=600)
    assert sink._dev.handle.stopped                   # the transmitter is off


def test_a_loop_that_ends_by_itself_is_still_stopped_and_reaped(monkeypatch):
    pytest.importorskip("hackrfpy")
    sink, mod = _armed_sink(handle=_FakeHandle(alive_for=3))
    monkeypatch.setattr(mod, "POLL_S", 0.001)
    sink.transmit(np.ones(8, np.complex64) * 0.5, repeat=True, max_duration=600)
    assert sink._dev.handle.polls == 4 and sink._dev.handle.stopped


def test_only_hackrfpys_open_ended_warning_is_silenced(monkeypatch, caplog):
    pytest.importorskip("hackrfpy")
    import logging
    sink, mod = _armed_sink(handle=_FakeHandle(alive_for=0))
    with caplog.at_level(logging.WARNING, logger="hackrfpy"):
        sink.transmit(np.ones(8, np.complex64) * 0.5, repeat=True, max_duration=1)
        logging.getLogger("hackrfpy").warning("[!] open-ended repeat transmit, later")
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["[!] some other hackrfpy warning",
                        "[!] open-ended repeat transmit, later"]   # filter removed after


def test_armed_hackrf_sink_refuses_iq_beyond_full_scale_and_empty_buffers():
    pytest.importorskip("hackrfpy")
    sink, _ = _armed_sink()
    with pytest.raises(ValueError, match="unit circle"):
        sink.transmit(np.full(8, 1.5, np.complex64))
    with pytest.raises(ValueError, match="empty"):
        sink.transmit(np.zeros(0, np.complex64))
    assert sink._dev.calls == []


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
