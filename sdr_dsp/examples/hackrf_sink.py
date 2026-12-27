#! /usr/bin/python3
"""hackrf_sink.py -- a HackRF transmit adapter (TXSink), the RX-side mirror.

This is the transmit counterpart to hackrf_capture.py: it implements the TXSink
protocol from OUTSIDE the library, so the device-agnostic core can transmit
through a HackRF without knowing anything about it. Pair it with the LiveLink
driver to run the ARQ protocol over real radio, or call transmit() directly
(examples/cw_beacon.py and examples/ble_beacon.py do).

  *** READ THIS BEFORE TRANSMITTING ***
  Transmitting over the air is legally regulated. You are responsible for
  operating within the law: frequency, power, and licensing rules apply, and
  many bands are off-limits. The safest bench setup is WIRED -- TX -> coax ->
  attenuator -> RX -- which exercises the full system without radiating. Do not
  connect an antenna and transmit unless you know the band is permitted and you
  are licensed where required.

Three guards stand between a call and the antenna:
  - armed=False (the default) refuses every transmit;
  - hackrfpy refuses to transmit until set_mode("tx"), which prints its
    safety banner (this adapter makes that call, once armed);
  - repeat=True (loop the buffer) requires max_duration, so a looping
    transmission always ends by itself.

IQ must lie within the unit circle: hackrfpy.encode_iq maps 1.0 to the DAC's
full scale, and anything beyond it would clip into splatter. transmit()
refuses it rather than clipping.

Stopping: Ctrl-C ends a looping transmit within about a second, on every OS.
The loop runs as a hackrfpy process handle; this adapter enforces
max_duration itself, waiting in short sleeps (which Ctrl-C interrupts), and
stops the handle on the deadline, on Ctrl-C, or on any error. hackrfpy's own
time-bounded transmit waits in a call that, on Windows, does not see Ctrl-C
until the bound expires. The handle also carries hackrfpy's backstops: an
OS-level dead-man and an exit hook stop the transmitter if Python dies.
"""

import logging
import os
import tempfile
import time

import numpy as np


class HackRFSink:
    """A TXSink that transmits complex64 IQ through a HackRF.

    Implements the TXSink protocol (sample_rate, center_freq, transmit). The
    constructor is safe; transmit() is guarded by `armed` so the device is never
    keyed unless you explicitly arm it -- a deliberate safety gate against
    accidental transmission.

    Args:
        sample_rate: sample rate (Hz).
        center_freq: TX center frequency (Hz). YOUR responsibility to ensure
                     this is legal for your location and license.
        tx_gain:     TX VGA gain in dB (hackrfpy's txvga, 0-47).
        amp:         the HackRF's +14 dB RF amplifier. Default off.
        armed:       must be True to actually transmit. Default False.
    """

    def __init__(self, sample_rate, center_freq, *, tx_gain=20, amp=False,
                 armed=False):
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self.tx_gain = int(tx_gain)
        self.amp = bool(amp)
        self.armed = bool(armed)
        self._dev = None

    def _open(self):
        try:
            from hackrfpy import HackRF
        except ImportError as e:
            raise ImportError(
                "HackRFSink needs hackrfpy 1.3.1 or later. Install with "
                "'uv sync --extra examples-hackrf'.") from e
        self._dev = HackRF()

    def transmit(self, iq, *, repeat=False, max_duration=None):
        """Transmit one buffer of complex64 IQ -- GUARDED.

        Raises RuntimeError unless `armed` is True. With repeat=False the buffer
        goes out once; with repeat=True it loops until max_duration seconds
        (required) have passed, or until Ctrl-C (KeyboardInterrupt, re-raised
        once the transmitter has stopped). Returns hackrfpy's transfer result:
        (stdout, stderr, returncode).
        """
        iq = np.asarray(iq, dtype=np.complex64)
        if not self.armed:
            raise RuntimeError(
                "HackRFSink is not armed: refusing to transmit. Set armed=True "
                "only when you have confirmed a legal (ideally wired) setup.")
        if repeat and not max_duration:
            raise ValueError("repeat=True needs max_duration (seconds), so the "
                             "transmission ends by itself")
        if iq.size == 0:
            raise ValueError("nothing to transmit: iq is empty")
        peak = float(np.max(np.abs(iq)))
        if peak > 1.0 + 1e-6:
            raise ValueError(f"iq must lie within the unit circle (the DAC's full "
                             f"scale), got a peak of {peak:.3f}; scale it down")
        from hackrfpy import encode_iq
        if self._dev is None:
            self._open()
        fd, path = tempfile.mkstemp(suffix=".cs8")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(encode_iq(iq))
            self._dev.set_mode("tx")
            if not repeat:                 # one pass, ends with the file
                return self._dev.transmit(
                    self.center_freq, self.sample_rate, path, txvga=self.tx_gain,
                    amp=self.amp, num_samples=int(iq.size))
            with _quiet_open_ended_warning():
                handle = self._dev.transmit(
                    self.center_freq, self.sample_rate, path, txvga=self.tx_gain,
                    amp=self.amp, repeat=True)
            return _run_until(handle, float(max_duration))
        finally:
            os.unlink(path)


POLL_S = 0.1          # how often the loop wakes to check the clock and Ctrl-C


def _run_until(handle, seconds):
    """Let a hackrfpy transmit handle run for `seconds`, then stop it.

    Sleeps in POLL_S steps, so KeyboardInterrupt lands within POLL_S on every
    OS; the handle is stopped whatever happens (deadline, Ctrl-C, error).
    """
    deadline = time.monotonic() + seconds
    try:
        while handle.is_alive() and time.monotonic() < deadline:
            time.sleep(POLL_S)
    finally:
        result = handle.stop()
    return result


class _quiet_open_ended_warning:
    """Drop hackrfpy's "open-ended repeat transmit" warning, and only that,
    for one call: this adapter bounds the loop itself (_run_until)."""

    class _Filter(logging.Filter):
        def filter(self, record):
            return "open-ended repeat transmit" not in record.getMessage()

    def __enter__(self):
        self._filter = self._Filter()
        logging.getLogger("hackrfpy").addFilter(self._filter)

    def __exit__(self, *exc):
        logging.getLogger("hackrfpy").removeFilter(self._filter)


def demo():
    """Show that the sink wires into the protocol (without transmitting)."""
    from sdr_dsp.sinks import TXSink
    sink = HackRFSink(2e6, 433.92e6)            # safe: not armed
    print(f"[*] {sink.__class__.__name__} satisfies TXSink protocol: "
          f"{isinstance(sink, TXSink)}")
    print("[*] constructing a sink is safe; transmit() refuses until armed=True, "
          "and a looping transmit needs max_duration.")
    print("[*] to put something on the air: examples/cw_beacon.py (Morse on 2 m "
          "FM) or examples/ble_beacon.py (a BLE advertisement).")
    print("[*] for the full software-provable exchange, use LoopbackSink "
          "(see examples/two_station_link.py).")


if __name__ == "__main__":
    demo()
