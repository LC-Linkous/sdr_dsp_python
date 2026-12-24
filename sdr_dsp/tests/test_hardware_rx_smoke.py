"""Hardware RX smoke: a real HackRF, a real station, through the library chain.

Receive only -- nothing here transmits. Auto-skips without a board or the
hackrf-tools binaries, so it is harmless in CI; on the bench it turns "did
the receive path actually work today" into one command:

    uv run pytest -m hardware tests/test_hardware_rx_smoke.py -v

Pick the station with SDR_DSP_TEST_FM_HZ (defaults to 103.7 MHz, the station
the shipped sample came from, which is not receivable everywhere); set
SDR_DSP_TEST_LNA / _VGA / _AMP=1 to override the gains (default 32 / 28 /
off, hackrfpy's RECOMMENDED_* collection gains). For example, in PowerShell:

    $env:SDR_DSP_TEST_FM_HZ = "95.1e6"

A failing pilot test with healthy counts means the frequency is wrong for
your location, not that the chain is broken. The tests that need a station
(5 and 6) skip in that case instead of failing on noise, so the pilot test
is the one failure you see.

What is asserted, in order of what each proves:

1. hackrfpy detects a board (tools present, USB works).
2. The reference IQSource adapter (examples/hackrf_capture.py) opens,
   streams, closes, and the samples are complex64 in [-1, 1).
3. capture_health passes at the chosen gains: the ADC is driven (not a 3-bit
   capture), not clipping, and something stands out of the noise -- the
   failure modes that produced dead sample data in September. It does not
   prove a station: on the 2026-12-23 bench run it passed on an empty
   103.7 MHz (the DC spike sits in the centre channel). Test 4 decides that.
4. fm_pilot_excess_db > 6 dB: the 19 kHz pilot is there, so this is a real
   FM broadcast and not amplified noise. Amplified noise can hump a channel;
   it cannot manufacture a pilot.
5. The streaming chain (StreamingFIR -> decimate -> StreamingFMDemod) on the
   live blocks produces audio with the broadcast low-frequency tilt, the
   same property test_real_demod_e2e proves on the recorded sample.
6. The pipe path and the file path agree: pilot excess from blocks() over
   the pipe is within 6 dB of a file-path probe at the same settings. This
   is the A/B from the 2026-09-20 log, automated. A large gap here is the
   Windows pipe corruption (newline translation, repaired by hackrfpy since
   1.3.0); its I/Q swap shows as a mirrored channel and a vanished pilot.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from sdr_dsp.core import (capture_health, fm_pilot_excess_db, design_lowpass,
                          psd)
from hackrf_probe import hackrf_probe_capture   # examples/ (on sys.path via conftest)
from sdr_dsp.stream import StreamingFIR, StreamingDecimator, StreamingFMDemod

pytestmark = pytest.mark.hardware

hackrfpy = pytest.importorskip("hackrfpy")

FREQ = float(os.environ.get("SDR_DSP_TEST_FM_HZ", 103.7e6))
RATE = 2_000_000
LNA = int(os.environ.get("SDR_DSP_TEST_LNA", 32))
VGA = int(os.environ.get("SDR_DSP_TEST_VGA", 28))
AMP = os.environ.get("SDR_DSP_TEST_AMP", "0") == "1"
SECONDS = 1.0
CHANNEL_BW = 200e3


@pytest.fixture(scope="module")
def radio():
    from hackrfpy import HackRF
    h = HackRF(verbose=False)
    det = h.detect()
    if not det["ready"]:
        pytest.skip(f"no usable HackRF: {det['problem']}")
    return h


@pytest.fixture(scope="module")
def HackRFCapture():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
    try:
        from hackrf_capture import HackRFCapture
    finally:
        sys.path.pop(0)
    return HackRFCapture


@pytest.fixture(scope="module")
def live_iq(radio, HackRFCapture):
    """One second of IQ from the adapter's blocks() -- the pipe path."""
    got, have = [], 0
    with HackRFCapture(RATE, FREQ, lna=LNA, vga=VGA, amp=AMP) as src:
        assert src.sample_rate == RATE and src.center_freq == FREQ
        for blk in src.blocks():
            got.append(blk)
            have += len(blk)
            if have >= SECONDS * RATE:
                break
    return np.concatenate(got)[:int(SECONDS * RATE)]


@pytest.fixture(scope="module")
def file_iq(radio):
    """The same second via the file path (examples/hackrf_probe.py), the trusted one."""
    return hackrf_probe_capture(radio, RATE, FREQ, int(SECONDS * RATE),
                                lna=LNA, vga=VGA, amp=AMP)


@pytest.fixture(scope="module")
def station(file_iq):
    """Skip a station-dependent test when no station is received: measuring
    audio tilt or comparing pilots on noise would fail (or pass) on noise,
    which says nothing about the chain. test_station_has_a_stereo_pilot
    reports the missing station itself."""
    db = fm_pilot_excess_db(file_iq, RATE)
    if db is None or db <= 6.0:
        pytest.skip(f"no station at {FREQ/1e6:.1f} MHz (pilot "
                    f"{'n/a' if db is None else f'{db:+.1f} dB'}); set "
                    "SDR_DSP_TEST_FM_HZ to a local station")
    return db


def test_board_detected(radio):
    det = radio.detect()
    assert det["ready"] and det["boards"], det


def test_adapter_streams_normalized_complex64(live_iq):
    assert live_iq.dtype == np.complex64
    assert len(live_iq) == int(SECONDS * RATE)
    assert np.max(np.abs(live_iq.real)) <= 1.0 and np.max(np.abs(live_iq.imag)) <= 1.0
    assert np.all(np.isfinite(live_iq))


def test_capture_is_healthy_at_these_gains(file_iq):
    h = capture_health(file_iq, RATE, channel_bw_hz=CHANNEL_BW)
    assert h["ok"], (f"capture_health failed at lna={LNA} vga={VGA} amp={AMP}: {h}. "
                     "Under-driven ADC or no channel energy -- adjust gains or "
                     "SDR_DSP_TEST_FM_HZ.")


def test_station_has_a_stereo_pilot(file_iq):
    db = fm_pilot_excess_db(file_iq, RATE)
    assert db > 6.0, (f"pilot excess {db:+.1f} dB at {FREQ/1e6:.1f} MHz: no FM "
                      "broadcast here. Set SDR_DSP_TEST_FM_HZ to a local station.")


def test_streaming_chain_recovers_broadcast_audio(live_iq, station):
    dec = 8                                 # 2 Msps -> 250 kHz
    taps = design_lowpass(RATE, CHANNEL_BW / 2, num_taps=201)
    fir, decim, demod = StreamingFIR(taps), StreamingDecimator(dec), \
        StreamingFMDemod(RATE / dec, 75e3)
    audio = np.concatenate([demod(decim(fir(b)))
                            for b in np.array_split(live_iq, 16)])
    assert len(audio) > 0 and np.all(np.isfinite(audio))
    assert np.std(audio) > 1e-3, "demodulated silence"
    # broadcast program audio tilts toward low frequencies; noise is flat
    f, p = psd(audio, RATE / dec, nfft=4096)
    low = np.mean(p[(f > 100) & (f < 3_000)])
    mid = np.mean(p[(f > 8_000) & (f < 15_000)])
    assert low - mid > 4.0, f"no low-frequency tilt (low-mid = {low-mid:.1f} dB)"


def test_pipe_path_matches_file_path(live_iq, file_iq, station):
    """The 2026-09-20 A/B, automated. Both captures are of the same station
    seconds apart at identical settings; their pilot excess should agree."""
    pipe_db = fm_pilot_excess_db(live_iq, RATE)
    file_db = fm_pilot_excess_db(file_iq, RATE)
    assert abs(pipe_db - file_db) < 6.0, (
        f"pipe path pilot {pipe_db:+.1f} dB vs file path {file_db:+.1f} dB. "
        "A large gap means the stdout-pipe path is corrupting samples "
        "(see sources/probe.py; on Windows, check hackrfpy is >= 1.3.1).")
