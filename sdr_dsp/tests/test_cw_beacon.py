"""examples/cw_beacon.py: the MCW beacon decodes back to its text, stays in an
FM channel, sits where it says, and is wired to the sink as documented."""

import numpy as np
import pytest

from helpers.scripts import load_script
from sdr_dsp import psd

cw = load_script("examples/cw_beacon.py", dir_on_path=True)


def _psd_levels(iq, centre_hz):
    from scipy.signal import get_window
    nfft = 1 << 15
    f, p = psd(iq, cw.TX_RATE, nfft=nfft, window=get_window("blackmanharris", nfft))

    def level(fc, half=6e3):
        m = np.abs(f - fc) <= half
        return 10 * np.log10(np.sum(10 ** (p[m] / 10)))
    return level


def test_message_carries_the_callsign():
    assert cw.message("ky4zr") == "VVV DE KY4ZR"


def test_beacon_decodes_back_to_its_text_and_fits_an_fm_channel():
    text = "DE KY4ZR"
    iq, env, unit = cw.build(text, wpm=40, gap_s=0.2)
    decoded, audio, bw = cw.self_check(iq, text, unit)
    assert decoded == text
    assert bw < 12.5e3                     # inside a narrowband FM channel
    assert np.max(np.abs(iq)) == pytest.approx(0.9, rel=1e-3)   # below full scale
    # the cycle ends with gap_s of silence (the receiver's squelch closes)
    gap = int(0.2 * cw.TX_RATE)
    assert np.all(iq[-gap:] == 0)
    # ... after the carrier ramps down over 5 ms (no click on the carrier)
    ramp = int(0.005 * cw.TX_RATE)
    mag = np.abs(iq[-gap - 2 * ramp:-gap])
    assert mag[0] == pytest.approx(0.9, rel=0.01) and mag[-1] < 0.01
    assert np.all(np.diff(mag[ramp // 2:]) < 1e-3)        # falls smoothly


def test_self_check_refuses_a_signal_that_does_not_decode_to_the_text():
    iq, _, unit = cw.build("DE KY4ZR", wpm=40, gap_s=0.1)
    with pytest.raises(RuntimeError, match="self-check failed"):
        cw.self_check(iq, "DE KY4ZQ", unit)


def test_signal_sits_below_the_lo_and_its_images_are_down_60_db():
    iq, _, _ = cw.build("VVV", wpm=40, gap_s=0.0, lo_offset_hz=100e3)
    level = _psd_levels(iq, -100e3)
    sig = level(-100e3)
    assert sig - level(0.0) > 60           # nothing of ours at the LO itself
    # interpolating 50 kHz -> 2 MHz leaves images every 50 kHz; they must be
    # well down (spurious emissions)
    for k in (1, 2, 3):
        assert sig - level(-100e3 + 50e3 * k) > 60
        assert sig - level(-100e3 - 50e3 * k) > 60


def test_main_dry_run_writes_the_audio_and_transmit_is_wired(tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "cw")
    assert cw.main(["--call", "KY4ZR", "--wpm", "40", "--out", out]) == 0
    assert (tmp_path / "cw_audio.wav").stat().st_size > 1000
    text = capsys.readouterr().out
    assert "decoded 'VVV DE KY4ZR'" in text and "dry run" in text
    calls = []

    class FakeSink:
        def __init__(self, rate, freq, **kw):
            calls.append(("init", rate, freq, kw))

        def transmit(self, iq, **kw):
            calls.append(("transmit", iq.size, kw))

    import hackrf_sink                      # examples/ is on sys.path (dir_on_path)
    monkeypatch.setattr(hackrf_sink, "HackRFSink", FakeSink)
    assert cw.main(["--call", "KY4ZR", "--wpm", "40", "--out", out, "--transmit",
                    "--duration", "20", "--tx-gain", "5"]) == 0
    (_, rate, freq, kw), (_, _, tkw) = calls
    assert rate == cw.TX_RATE
    assert freq == pytest.approx(145.55e6 + 100e3)          # LO above the signal
    assert kw == {"tx_gain": 5, "amp": False, "armed": True}
    assert tkw == {"repeat": True, "max_duration": 20.0}


def test_main_refuses_an_unbounded_run():
    with pytest.raises(SystemExit):
        cw.main(["--call", "KY4ZR", "--duration", "0"])
    with pytest.raises(SystemExit):
        cw.main(["--call", "KY4ZR", "--duration", "301"])


def test_ctrl_c_while_transmitting_exits_cleanly(tmp_path, monkeypatch, capsys):
    class InterruptedSink:
        def __init__(self, *a, **kw):
            pass

        def transmit(self, iq, **kw):
            raise KeyboardInterrupt          # HackRFSink re-raises after stopping

    import hackrf_sink
    monkeypatch.setattr(hackrf_sink, "HackRFSink", InterruptedSink)
    assert cw.main(["--call", "KY4ZR", "--wpm", "40", "--out",
                    str(tmp_path / "cw"), "--transmit"]) == 130
    assert "stopped by Ctrl-C" in capsys.readouterr().out
