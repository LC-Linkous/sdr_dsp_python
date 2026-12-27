#! /usr/bin/python3
"""HackRF capture helper for the examples -- NOT part of the sdr_dsp library.

This lives in examples/ on purpose. The sdr_dsp library knows nothing about any
device: its job starts when it receives complex64 + a sample rate. Acquiring
those samples from a HackRF is an APPLICATION concern, so it lives here, in the
example code, and uses the separately-installed `hackrfpy` package.

It doubles as the reference for the library's modularity: this class implements
sdr_dsp's IQSource protocol from OUTSIDE the library. Anyone wiring in a
different SDR writes a class shaped like this one -- the DSP core consumes it
unchanged. "We provide the hooks; you provide the hardware."

Requires (examples only, not the library):
    pip install hackrfpy            # plus the hackrf-tools binaries (OS level)
"""

from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np


def reblock(pieces: Iterable[np.ndarray], size: int) -> Iterator[np.ndarray]:
    """Regroup an iterable of sample arrays into blocks of exactly ``size``
    (a shorter last one if the input ends)."""
    parts: list[np.ndarray] = []
    have = 0
    for piece in pieces:
        parts.append(piece)
        have += len(piece)
        while have >= size:
            joined = np.concatenate(parts) if len(parts) > 1 else parts[0]
            yield joined[:size]
            rest = joined[size:]
            parts, have = ([rest] if rest.size else []), rest.size
    if have:
        yield np.concatenate(parts)


class HackRFCapture:
    """A live HackRF source shaped to sdr_dsp's IQSource protocol.

    sample_rate / center_freq attributes + a blocks() generator is the entire
    contract sdr_dsp cares about. Use as a context manager so the device is
    released:

        from hackrf_capture import HackRFCapture
        from sdr_dsp.core import psd

        with HackRFCapture(2e6, 100e6) as src:
            for block in src.blocks():
                freqs, p = psd(block, src.sample_rate, center_freq=src.center_freq)
                ...
    """

    def __init__(self, sample_rate, center_freq, *, lna=32, vga=28, amp=False,
                 block_size=262144, tools_dir=None):
        # lna/vga default to 32/28, higher than hackrfpy's own 16/20: on a
        # typical antenna 16/20 gave captures spanning only a few int8 codes
        # (effectively 3-bit recordings). Tune per band; capture_health() on
        # a short snapshot tells you if the ADC is under-driven or clipping.
        try:
            from hackrfpy import HackRF
        except ImportError as e:
            raise ImportError(
                "HackRFCapture needs the hackrfpy package, which isn't "
                "installed. Install it with:\n"
                "    uv sync --extra examples-hackrf   (or: pip install hackrfpy)\n"
                "Live capture also needs the hackrf-tools binaries at the OS "
                "level (see https://pypi.org/project/hackrfpy/). The file-based "
                "examples don't need any of this."
            ) from e
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)
        self._h = HackRF(tools_dir=tools_dir)
        self._lna, self._vga, self._amp = lna, vga, amp
        self._rx = None

    def __enter__(self):
        if self._rx is not None:
            raise RuntimeError("HackRFCapture is already open; it cannot be "
                               "entered twice")
        self._rx = self._h.open_receiver(
            self.center_freq, self.sample_rate,
            lna=self._lna, vga=self._vga, amp=self._amp,
            read_samples=self.block_size,
        ).__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._rx is not None:
            self._rx.__exit__(exc_type, exc, tb)
            self._rx = None
        return False

    def blocks(self) -> Iterator[np.ndarray]:
        """Yield blocks of exactly ``block_size`` samples (a shorter last
        one if the stream ends).

        hackrfpy's own ``blocks()`` yields whatever each pipe read returned.
        On Windows that is ~2,500 samples (measured 2026-12-23: 15,858
        pieces in 20 s at 2 Msps), and a per-block DSP chain then spends
        most of its time on call overhead: the live FM chain ran at 64 % of
        real time on those pieces against ~1 % on 0.125 s blocks. Re-blocking
        here gives every consumer the block size it asked for.
        """
        if self._rx is None:
            raise RuntimeError("use `with HackRFCapture(...) as src:`")
        yield from reblock(self._rx.blocks(), self.block_size)

    def read(self, n_samples: int) -> np.ndarray:
        if self._rx is None:
            raise RuntimeError("use `with HackRFCapture(...) as src:`")
        return self._rx.read(int(n_samples))

    def capture_array(self, n_samples):
        """Convenience: grab a fixed number of samples without a context block.

        Opens the receiver, reads n_samples, closes. Returns complex64. Inside
        an open ``with`` block it reads from the receiver that is already
        open (opening a second one would orphan the first process).
        """
        if self._rx is not None:
            return self._rx.read(int(n_samples))
        with self:
            return self._rx.read(int(n_samples))
