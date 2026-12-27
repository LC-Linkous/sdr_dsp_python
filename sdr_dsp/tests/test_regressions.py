"""Regression tests for defects found in review before the first release.

Each test pins one defect that was reproduced against the code and that the
rest of the suite could not see. The docstrings say what used to happen, so a
failure here reads as "this bug is back", not as an unexplained assertion.
The FM stereo reference phase is pinned in test_stereo_decode.py.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

import sdr_dsp as S
from sdr_dsp import core as C

FS = 1_000_000.0
RNG = np.random.default_rng(1234)
IQ = (RNG.standard_normal(8192) + 1j * RNG.standard_normal(8192)).astype(np.complex64)


# --------------------------------------------------------------------------
# sample_rate is validated everywhere it is accepted
# --------------------------------------------------------------------------
def _sample_rate_functions():
    names = sorted(set(S.__all__) | set(C.__all__))
    out = []
    for n in names:
        f = getattr(S, n, None) or getattr(C, n, None)
        if inspect.isfunction(f) and "sample_rate" in inspect.signature(f).parameters:
            out.append(n)
    return out


@pytest.mark.parametrize("name", _sample_rate_functions())
@pytest.mark.parametrize("bad, exc", [(-1e6, ValueError), (0.0, ValueError),
                                      ("1e6", TypeError)])
def test_every_sample_rate_is_validated(name, bad, exc):
    """25 of 34 functions taking sample_rate accepted a negative or zero rate
    (psd(iq, -1e6) returned a reversed axis; 0 died in a ZeroDivisionError
    deep inside numpy).
    Every one must now refuse with the shared message naming the parameter."""
    f = getattr(S, name, None) or getattr(C, name, None)
    sig = inspect.signature(f)
    kwargs = {}
    for p in sig.parameters.values():
        if p.name == "sample_rate":
            kwargs[p.name] = bad
        elif p.default is inspect.Parameter.empty and p.kind in (
                p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY):
            kwargs[p.name] = _plausible(name, p.name)
    if name == "fm_demod":
        kwargs["deviation_hz"] = 75e3     # scaling is both-or-neither
    with pytest.raises(exc, match="sample_rate"):
        f(**kwargs)


def _plausible(func: str, param: str):
    if param in ("iq", "composite", "x", "signal"):
        return IQ.real.astype(np.float64) if func in ("deemphasis", "fm_stereo_decode") else IQ
    if param == "audio":
        return IQ.real.astype(np.float64)
    if param in ("bits",):
        return np.array([0, 1, 1, 0])
    if param == "message":
        return IQ.real.astype(np.float64)
    if param in ("samples_per_symbol", "n_channels", "nfft", "num_taps"):
        return 8
    if param == "signal_band_hz":
        return (-1e3, 1e3)
    if param.endswith("_hz") or param in ("deviation",):
        return 1e3
    if param == "impairments":
        return C.make_device_impairments(seed=0)
    return 1.0


# --------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------
def test_deemphasis_rejects_complex():
    """deemphasis cast complex input to float64 and dropped the imaginary
    part with only a ComplexWarning."""
    with pytest.raises(TypeError, match="real audio"):
        S.deemphasis(IQ, 48_000)


def test_short_signals_keep_their_length_through_centered_filters():
    """np.convolve(mode="same") returns max(len(x), len(taps)) samples, so a
    3-symbol BPSK burst shaped at 8 sps came back 65 samples long, and
    fm_stereo_decode on 300 samples died in a broadcast error."""
    assert len(S.bpsk_modulate(np.array([1, 0, 1]), 8, pulse_shaping=True)) == 24
    assert len(S.pulse_shape(np.array([1 + 0j]), 4)) == 4
    assert len(S.fir_apply_centered(np.ones(50), np.ones(101) / 101)) == 50
    left, right = S.fm_stereo_decode(RNG.standard_normal(300), 250_000)
    assert len(left) == len(right) == 300


def test_centered_filter_matches_numpy_same_for_long_signals():
    x = RNG.standard_normal(1000)
    taps = RNG.standard_normal(31)
    assert np.allclose(S.fir_apply_centered(x, taps), np.convolve(x, taps, "same"))


@pytest.mark.parametrize("sps, span", [(3, 5), (5, 3), (4, 8)])
def test_rrc_has_a_centre_tap_and_decodes_on_the_symbol_grid(sps, span):
    """sps*span odd gave an even tap count with no t=0 tap: shaped-then-
    matched symbols sat half a sample off the grid (rms error 0.3-0.5 at the
    nominal instant, the best instant one sample away)."""
    taps = S.rrc_taps(sps, span)
    assert len(taps) % 2 == 1
    sym = RNG.choice([-1.0, 1.0], 400) + 0j
    rx = S.fir_apply_centered(S.pulse_shape(sym, sps, span), taps)
    errs = {off: np.sqrt(np.mean(np.abs(rx[sps * 20 + off: -sps * 20: sps]
                                        - sym[20:len(rx[sps * 20 + off: -sps * 20: sps]) + 20])
                                 ** 2))
            for off in (-1, 0, 1)}
    assert min(errs, key=errs.get) == 0, errs


def test_symbol_sync_keeps_the_first_symbol():
    """The loop started sampling one full symbol in, so symbol 0 -- two bits
    for QPSK -- was dropped from every burst: 200 sent, 199 back, = bits[1:]."""
    bits = RNG.integers(0, 2, 200)
    tx = S.bpsk_modulate(bits, 8, pulse_shaping=True)
    rx = S.fir_apply_centered(tx, S.rrc_taps(8))
    sym = S.symbol_sync(rx, 8)
    got, _ = S.bpsk_demod(sym)
    assert len(got) == 200
    assert np.array_equal(got, bits)


def test_estimate_cfo_sees_the_whole_capture():
    """Only the first 8192 samples were examined, so a carrier later in the
    capture was invisible (a +123 kHz burst at 50k-150k read as -9 kHz)."""
    n = 200_000
    x = (0.1 * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))).astype(np.complex64)
    t = np.arange(50_000, 150_000)
    x[50_000:150_000] += np.exp(2j * np.pi * 123e3 * t / FS).astype(np.complex64)
    assert abs(S.estimate_cfo(x, FS) - 123e3) < FS / 8192


@pytest.mark.parametrize("set_db", [0.0, 10.0, 20.0])
def test_snr_db_recovers_what_add_noise_set(set_db):
    """snr_db returned mean in-band over mean out-of-band density, i.e.
    (S+N)/N per bin: QPSK set to 0 dB read +8.4 dB, a tone +20 dB."""
    sym = RNG.choice([-1, 1], 4096) + 1j * RNG.choice([-1, 1], 4096)
    x = S.pulse_shape(sym / np.sqrt(2), 8)
    noisy = S.add_noise(x, set_db, seed=3)
    got = S.snr_db(noisy, FS, signal_band_hz=(-85e3, 85e3), nfft=1024)
    assert abs(got - set_db) < 0.5, got


def test_snr_db_is_minus_inf_without_a_signal():
    noise = (RNG.standard_normal(16384) + 1j * RNG.standard_normal(16384)).astype(np.complex64)
    noise_only = S.snr_db(noise, FS, (-1e3, 1e3))
    assert noise_only < -20 or noise_only == float("-inf")


def test_integer_inputs_do_not_overflow():
    """numpy keeps integer arithmetic in the input dtype: an int8 matched
    filter peaked at 96 instead of 100000, np.abs(int8 -128) stayed -128, and
    find_bursts on int8 swapped burst and silence."""
    a = np.full(100, 100, np.int8)
    assert C.matched_filter(a, np.full(10, 100, np.int8)).max() == 100_000
    assert C.correlate(np.full(10, 300, np.int16), np.full(10, 300, np.int16),
                       "valid")[0] == 900_000
    assert list(S.ook_envelope(np.array([-128, 10], np.int8))) == [128.0, 10.0]
    burst = np.array([0] * 10 + [-128] * 10 + [0] * 10, np.int8)
    assert S.find_bursts(burst) == [(10, 20)]


def test_agc_rms_mode_holds_rms_not_mean_magnitude():
    """rms mode smoothed |x|, which on Gaussian noise sits ~1 dB below rms:
    the output came out 1.06 dB hot."""
    x = (RNG.standard_normal(200_000) + 1j * RNG.standard_normal(200_000)).astype(np.complex64)
    y, _gain = S.agc(x, mode="rms", target=1.0, attack=0.01, decay=0.01)
    assert abs(np.sqrt(np.mean(np.abs(y[50_000:]) ** 2)) - 1.0) < 0.03


@pytest.mark.parametrize("kw", [{"attack": 2.0}, {"attack": -0.1}, {"decay": 0.0},
                                {"target": 0.0}, {"max_gain": -1.0}, {"mode": "avg"}])
def test_agc_rejects_divergent_constants(kw):
    """attack=2 drove the gain to 0 and held it; attack=-0.1 ran it away."""
    with pytest.raises(ValueError):
        S.agc(np.ones(100, np.complex64), **kw)
    with pytest.raises(ValueError):
        C.AGC(**kw)


def test_cw_decode_has_no_stray_spaces():
    """Leading and trailing word-length silence emitted spaces: ' SOS '."""
    unit = 10
    morse = {"S": "...", "O": "---"}
    on = []

    def gap(n):
        on.extend([0] * (n * unit))
    gap(7)
    for i, ch in enumerate("SOS"):
        for j, el in enumerate(morse[ch]):
            on.extend([1] * ((1 if el == "." else 3) * unit))
            if j < len(morse[ch]) - 1:
                gap(1)
        if i < 2:
            gap(3)
    gap(7)
    assert S.cw_decode(np.array(on, float), unit) == "SOS"


@pytest.mark.parametrize("call, msg", [
    (lambda: S.spectrogram(IQ, FS, overlap=1.0), "overlap"),
    (lambda: S.spectrogram(IQ, FS, overlap=-1), "overlap"),
    (lambda: S.spectrogram(IQ, FS, nfft=0), "nfft"),
    (lambda: S.psd(IQ, FS, nfft=256, window=np.ones(128)), "window"),
    (lambda: C.add_delay(IQ, 2.7), "delay_samples"),
    (lambda: S.build_frame(b"x", sync=[2, 3, 4]), "sync"),
    (lambda: S.find_frames(np.zeros(64, int), sync=[2, 3]), "sync"),
    (lambda: S.normalize(np.zeros(0), mode="bogus"), "mode"),
])
def test_remaining_validation_gaps(call, msg):
    """Each of these used to return garbage silently (overlap=1 gave one
    spectrogram row per sample; sync=[2,3,4] was emitted inside the 'bit'
    array; add_delay(2.7) delayed by 2)."""
    with pytest.raises(ValueError, match=msg):
        call()


# --------------------------------------------------------------------------
# io / stream / link / sources / sinks
# --------------------------------------------------------------------------
def test_dotted_names_do_not_collide(tmp_path):
    """Any short letter-led suffix was stripped: save_iq('run.v1') and
    save_iq('run.v2') both wrote run.sigmf-*, the second over the first."""
    a, b = IQ[:10], 2 * IQ[:10]
    S.io.save_iq(tmp_path / "run.v1", a, 1e6)
    S.io.save_iq(tmp_path / "run.v2", b, 1e6)
    assert np.array_equal(S.io.load_iq(tmp_path / "run.v1")[0], a)
    assert np.array_equal(S.io.load_iq(tmp_path / "run.v2")[0], b)
    # known capture extensions are still stripped
    S.io.save_iq(tmp_path / "cap.iq", a, 1e6)
    assert (tmp_path / "cap.sigmf-meta").exists()


def test_save_iq_refuses_to_override_core_keys(tmp_path):
    """extra_global={'core:datatype': 'ci8'} produced a sidecar that misread
    its own cf32 data (10 samples came back as 40 of garbage)."""
    with pytest.raises(ValueError, match="core:datatype"):
        S.io.save_iq(tmp_path / "x", IQ[:10], 1e6, extra_global={"core:datatype": "ci8"})
    assert not list(tmp_path.iterdir())


def test_unserializable_metadata_leaves_the_old_recording_intact(tmp_path):
    """json.dump raised halfway through, AFTER the data file was written:
    a full new data file, a truncated sidecar, the old recording gone."""
    S.io.save_iq(tmp_path / "x", IQ[:10], 1e6)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(TypeError):
        S.io.save_iq(tmp_path / "x", IQ[10:30], 1e6, extra_global={"hw:gain": np.int64(3)})
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_sidecar_without_datatype_is_an_error(tmp_path):
    """A sidecar with no core:datatype silently decoded the data as ci8."""
    IQ[:10].astype(np.complex64).tofile(tmp_path / "x.sigmf-data")
    (tmp_path / "x.sigmf-meta").write_text(json.dumps(
        {"global": {"core:sample_rate": 1e6}, "captures": [{}]}))
    with pytest.raises(ValueError, match="core:datatype"):
        S.io.load_iq(tmp_path / "x")


def test_negative_counts_are_errors(tmp_path):
    """numpy's count=-1 means 'everything': load_iq(count=-1) read the whole
    file, ArraySource.read(-1) returned all but the last sample."""
    S.io.save_iq(tmp_path / "x", IQ[:10], 1e6)
    with pytest.raises(ValueError, match="count"):
        S.io.load_iq(tmp_path / "x", count=-1)
    from sdr_dsp.sources import ArraySource, FileSource
    with pytest.raises(ValueError, match="n_samples"):
        ArraySource(IQ, 1e6).read(-1)
    for kw in ({"block_size": 0}, {"block_size": -1}, {"count": -3}):
        with pytest.raises(ValueError):
            FileSource(tmp_path / "x.sigmf-data", **kw)


class _Counting:
    """A live-like source: an endless counter that records every block pulled."""

    sample_rate = 1.0
    center_freq = 0.0

    def __init__(self):
        self.n = 0
        self._it = self._gen()

    def _gen(self):
        while True:
            self.n += 1
            yield np.full(4, self.n - 1, np.complex64)

    def blocks(self):
        return self._it


def test_max_blocks_does_not_pull_an_extra_block():
    """The limit was checked after the next block arrived, so each run
    consumed and discarded one block: two run(max_blocks=3) on one live
    stream gave blocks 0,1,2 then 4,5,6."""
    src = _Counting()
    p = S.Pipeline(src)
    first = p.run(max_blocks=3)
    second = p.run(max_blocks=3)
    got = [int(b[0].real) for b in first + second]
    assert got == [0, 1, 2, 3, 4, 5]
    assert src.n == 6
    assert p.run(max_blocks=0) == [] and src.n == 6
    assert [int(b[0].real) for b in p.stream(max_blocks=2)] == [6, 7]
    assert src.n == 8


def test_arq_send_rejects_an_oversized_message_before_queueing():
    """A >253-byte message was queued as outstanding, then build_frame
    rejected it: never sent, but 'retransmitted' until the link failed."""
    from sdr_dsp.link.arq import ARQ
    a = ARQ()
    with pytest.raises(ValueError, match="253"):
        a.send(b"x" * 254)
    assert a.idle


def test_livelink_does_not_redeliver_frames_from_the_carry():
    """A frame wholly inside the carried tail was delivered again on every
    call it stayed there; a stale ACK0 then acknowledged m3 (also seq 0)
    after m3's DATA was lost, and the sender reported it done."""
    from sdr_dsp.link import LiveLink
    from sdr_dsp.link.arq import ARQ
    from sdr_dsp.sinks import LoopbackSink

    reg: list[bytes] = []

    def mod(p):
        reg.append(p)
        return np.array([len(reg)], dtype=np.complex64)   # 1-sample frame token

    def demod(iq):
        return [{"payload": reg[int(v.real) - 1], "crc_ok": True}
                for v in iq if v.real > 0]

    sink = LoopbackSink(1e6)
    a = LiveLink(ARQ(), sink, mod, demod, carry_samples=3)
    b = ARQ()
    outs = a.send(b"m1") + a.send(b"m2") + a.send(b"m3")
    seen = 0
    for _ in range(2):                  # B hears m1, then m2, and ACKs each
        for v in sink.buffer[seen:]:
            b.on_event(("rx", reg[int(v.real) - 1], True))
        seen = len(sink.buffer)
        acks = [mod(i[1])[0] for i in b.poll() if i[0] == "tx"]
        outs += a.on_rx_iq(np.array(acks or [0], dtype=np.complex64))
    outs += a.on_rx_iq(np.zeros(1, np.complex64))   # m3 was lost: only noise
    dones = [o for o in outs if o[0] == "done"]
    assert len(dones) == 2, outs
    assert not a.engine.idle             # m3 still outstanding, will retransmit


def test_replay_reproduces_unknown_types_exactly():
    """Unknown-type records were rebuilt as DATA seq 0, so replay delivered
    a message the live engine had ignored."""
    from sdr_dsp.link import LiveLink
    from sdr_dsp.link.arq import ARQ
    from sdr_dsp.link.drivers import EventLog, replay
    from sdr_dsp.sinks import LoopbackSink

    log = EventLog()
    a = LiveLink(ARQ(), LoopbackSink(1e6), lambda p: np.zeros(1, np.complex64),
                 lambda iq: [{"payload": bytes([7, 0]) + b"zz", "crc_ok": True},
                             {"payload": b"\x00", "crc_ok": True}],
                 station="A", log=log)
    live = a.on_rx_iq(np.zeros(4, np.complex64))
    assert live == []
    assert replay(log, ARQ(), "A") == []


def test_streaming_fm_demod_validates_like_fm_demod():
    """Half-specified scaling silently returned rad/sample (~1e5x too
    quiet); a negative deviation silently inverted the audio."""
    with pytest.raises(ValueError, match="BOTH"):
        S.stream.StreamingFMDemod(deviation_hz=5e3)
    with pytest.raises(ValueError, match="deviation_hz"):
        S.stream.StreamingFMDemod(deviation_hz=-5e3, sample_rate=1e6)
    assert "StreamingPSD" in S.stream.stages.__all__


def test_loopback_sink_keeps_what_was_sent():
    """transmit() stored a reference: reusing the buffer rewrote history."""
    from sdr_dsp.sinks import LoopbackSink
    sink = LoopbackSink(1e6)
    buf = np.ones(4, np.complex64)
    sink.transmit(buf)
    buf[:] = 7
    sink.transmit(buf)
    assert list(sink.buffer.real) == [1, 1, 1, 1, 7, 7, 7, 7]


def test_write_wav_rejects_complex(tmp_path):
    with pytest.raises(TypeError, match="real audio"):
        S.sinks.write_wav(tmp_path / "x.wav", np.array([1 + 1j, 0.5j]), 8000)


# --------------------------------------------------------------------------
# second pass: found by reading the library end to end
# --------------------------------------------------------------------------
def test_one_knob_gain_search_sweeps_the_knob():
    """With a quality metric and a single-stage radio (RTL-SDR), stage 1 forced
    the 'level' knob to its minimum -- but that knob IS the stage being swept,
    so all 29 probes were taken at 0 dB, the quality score was the noise
    floor's, and a perfectly good signal was reported too_weak."""
    seen = []

    def probe(settings):
        seen.append(settings["gain"])
        g = 10 ** (settings["gain"] / 20)
        return np.full(64, min(0.01 * g, 1.0) + 0j, np.complex64)

    def quality(iq):
        return float(20 * np.log10(abs(iq[0]) / 0.01))

    model = C.rtlsdr_gain_model()
    res = C.search_gain_model(probe, model, quality=quality)
    n_steps = len(model.by_name("gain").steps)
    assert sorted(set(seen[:n_steps])) == sorted(model.by_name("gain").steps)
    assert res["status"] == "ok"
    assert res["quality_db"] > 20


def test_recovery_loops_return_the_same_samples_with_and_without_diagnostics():
    """The lock trace is skipped when no diagnostics are requested (it cost
    ~5x the loop itself); the recovered samples must not depend on that."""
    bits = RNG.integers(0, 2, 300)
    rx = S.fir_apply_centered(S.bpsk_modulate(bits, 8, pulse_shaping=True), S.rrc_taps(8))
    plain = S.symbol_sync(rx, 8)
    with_diag, diag = S.symbol_sync(rx, 8, diagnostics=True)
    assert np.array_equal(plain, with_diag) and len(diag.lock) == len(plain)
    x = (S.bpsk_modulate(bits) * np.exp(0.4j)).astype(np.complex64)
    plain = S.carrier_recovery(x)
    with_diag, diag = S.carrier_recovery(x, diagnostics=True)
    assert np.array_equal(plain, with_diag) and len(diag.lock) == len(x)


def test_window_may_be_a_plain_list():
    """A list of window weights died in a dict lookup (unhashable type)."""
    w = [1.0] * 8
    assert np.array_equal(C.get_window(w, 8), np.ones(8))
    _, a = S.psd(IQ, FS, nfft=8, window=w)
    _, b = S.psd(IQ, FS, nfft=8, window=None)
    assert np.allclose(a, b)
    with pytest.raises(TypeError, match="nfft"):
        S.psd(IQ, FS, nfft=2.7)          # used to be truncated to 2


def test_silence_measures_as_silence():
    """psd() floors its output at 1e-20, so an all-zero record read as a flat
    spectrum: occupied bandwidth ~the whole span, SNR about -170 dB."""
    z = np.zeros(4096, np.complex64)
    assert S.occupied_bandwidth(z, FS) == 0.0
    assert S.snr_db(z, FS, (-1e4, 1e4)) == float("-inf")


def test_sidecars_are_read_as_utf8(tmp_path, monkeypatch):
    """SigMF metadata is UTF-8. Opened with the platform default encoding
    (cp1252 on Windows), a non-ASCII description came back as mojibake."""
    S.io.save_iq(tmp_path / "x", IQ[:10], 1e6)
    meta_p = tmp_path / "x.sigmf-meta"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["global"]["core:description"] = "café — antenna on the roof"
    meta_p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    import builtins
    real_open = builtins.open

    def windows_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs and len(args) < 2:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", windows_open)
    assert (S.io.read_meta(tmp_path / "x")["global"]["core:description"]
            == "café — antenna on the roof")


def test_wav_rate_is_rounded_not_truncated(tmp_path):
    """A rate computed as fs / decim can land a hair under the integer;
    int() wrote 47999 into the header."""
    import wave
    path = S.sinks.write_wav(tmp_path / "x.wav", np.sin(np.arange(100.0)), 47999.99999)
    with wave.open(path) as w:
        assert w.getframerate() == 48000


def test_streaming_stages_validate_like_their_functions():
    with pytest.raises(TypeError, match="real audio"):
        S.stream.StreamingDeemphasis(48_000)(IQ[:8])
    with pytest.raises(ValueError, match="sample_rate"):
        S.stream.StreamingMixer(0, 1e3)


def test_stereo_decode_needs_a_rate_that_carries_the_subcarrier():
    """At an audio rate the 38 kHz subcarrier is not in the input at all; the
    decoder ran anyway and returned noise as the difference channel."""
    with pytest.raises(ValueError, match="sample_rate"):
        S.fm_stereo_decode(RNG.standard_normal(2000), 48_000)


def test_calibration_refuses_an_empty_reference_and_saves_atomically(tmp_path):
    with pytest.raises(ValueError, match="empty or all zeros"):
        S.compute_cal_offset(np.zeros(0), -30.0)
    with pytest.raises(ValueError, match="empty or all zeros"):
        S.compute_cal_offset(np.zeros(100, np.complex64), -30.0)
    cal = S.compute_cal_offset(IQ, -30.0, conditions={"lna": 16})
    path = tmp_path / "cal.json"
    cal.save(path)
    before = path.read_bytes()
    bad = S.Calibration(offset_db=1.0, conditions={"lna": np.int64(16)})
    with pytest.raises(TypeError):
        bad.save(path)                   # used to truncate the file first
    assert path.read_bytes() == before


def test_channelizer_argument_errors_name_the_argument():
    with pytest.raises(ValueError, match="channel_bw_hz"):
        S.channelize(IQ, FS, 0.0, 2 * FS)
    with pytest.raises(ValueError, match="n_channels"):
        S.channelize_bank(IQ, FS, 1)


def test_feature_estimators_are_quiet_on_empty_input():
    import warnings
    empty = np.zeros(0, np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert C.iq_image_ratio(empty) == 0.0
        assert np.isnan(C.estimate_phase_noise_variance(empty))
        vec, _names = C.fingerprint_vector(empty, FS, 915e6)
    assert len(vec) == len(C.FEATURE_NAMES)


def test_complex_taps_are_refused_not_truncated():
    """Complex filter taps were cast to float64, dropping the imaginary part
    with only a ComplexWarning: a different filter from the one passed in."""
    taps = np.exp(2j * np.pi * 0.1 * np.arange(31)) / 31
    for apply in (S.fir_apply, S.fir_apply_centered):
        with pytest.raises(TypeError, match="taps must be real"):
            apply(IQ, taps)
    with pytest.raises(TypeError, match="taps must be real"):
        S.stream.StreamingFIR(taps)


@pytest.mark.parametrize("nfft", [256, 1024])
def test_occupied_bandwidth_of_white_noise_is_the_fraction_of_fs(nfft):
    """Full-band white noise: the 99 % bandwidth is 0.99 * fs. The span is
    counted inclusively (hi - lo + one bin), which lands within a bin of it;
    an exclusive count would be two bins short."""
    from sdr_dsp.core import occupied_bandwidth
    rng = np.random.default_rng(7)
    fs, n = 1e6, 1 << 21
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    assert abs(occupied_bandwidth(x, fs, 0.99, nfft=nfft) - 0.99 * fs) < 0.75 * fs / nfft


def test_estimate_cfo_does_not_depend_on_the_tone_phase():
    from sdr_dsp.core import estimate_cfo
    fs = 1e6
    # on a bin of the 8192-point segments, so every segment sees the same
    # phase: a real-part spectrum would vanish at ph = pi/2
    f0 = 100 * fs / 8192
    for ph in (0.0, 1.7, 2.4, -2.4, np.pi / 2):     # pi/2: Re(X) = 0 at the tone
        x = np.exp(1j * (2 * np.pi * f0 * np.arange(65_536) / fs + ph))
        assert estimate_cfo(x, fs) == pytest.approx(f0, abs=fs / 8192)
