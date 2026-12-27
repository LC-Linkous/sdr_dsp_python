"""Stateful streaming stages: the pure DSP core, made block-continuous.

A block boundary is not a signal boundary. The functions in ``sdr_dsp.core``
are stateless on purpose (arrays in, arrays out, easy to verify), but calling
them once per block in a live chain restarts every delay line at every block:
a FIR ramps up from empty taps, a mixer's local oscillator jumps back to phase
zero, the FM discriminator differences the first sample against nothing, and a
resampler zero-pads both ends. The result is a click, a phase glitch, or a
spectral splatter at every seam -- at 50 k-sample blocks, several times a
second.

Each class here wraps one core function and carries exactly the state that
function needs between calls, so a stream processed block by block produces
the same samples as the whole record processed at once (the tests pin this to
float precision). They are plain callables, so they drop straight into a
``Pipeline``::

    chain = (Pipeline(source)
             .add(StreamingFIR(taps), "channel")
             .add(StreamingDecimator(8), "decimate")
             .add(StreamingFMDemod(fs / 8, 75e3), "fm_demod")
             .add(StreamingResampler(48_000, int(fs / 8)), "audio"))

Every stage has ``reset()`` (forget history, e.g. on retune). The stages that
hold samples back for look-ahead (``StreamingResampler``) also have
``flush()`` to drain what remains when the stream ends.

The whole-record functions remain the reference: a stage must never implement
DSP of its own, only bookkeeping around a call into ``sdr_dsp.core``.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from ..core._validate import positive
from ..core.filters import fir_apply, _real_taps
from ..core.demod.phase import instantaneous_frequency
from ..core.resample import resample_poly, _antialias_taps
from ..core.spectral import psd

__all__ = [
    "StreamingFIR",
    "StreamingIIR",
    "StreamingDecimator",
    "StreamingMixer",
    "StreamingFMDemod",
    "StreamingResampler",
    "StreamingDeemphasis",
    "StreamingPSD",
]


def _roll_tail(tail: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The last len(tail) samples of (tail + new)."""
    n = len(tail)
    if n == 0:
        return tail
    if new.size >= n:
        return new[-n:].copy()
    return np.concatenate([tail[new.size:], new])


class StreamingFIR:
    """``fir_apply`` with its delay line carried across blocks (overlap-save).

    Output for a stream of blocks is identical to ``fir_apply`` on the
    concatenated stream: the previous block's last ``len(taps) - 1`` samples
    are prepended, filtered, and discarded, which is exactly the history a
    causal FIR has at that point.

    Delay: causal, like ``fir_apply`` -- (len(taps) - 1) / 2 samples for a
    linear-phase filter. It is not compensated (a block-by-block filter
    cannot see the future); account for it downstream if alignment matters.
    """

    def __init__(self, taps: np.ndarray) -> None:
        self.taps = _real_taps(taps)
        self._tail: np.ndarray | None = None

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._tail = None

    def __call__(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block)
        m = len(self.taps) - 1
        if self._tail is None:
            self._tail = np.zeros(m, dtype=block.dtype)
        elif self._tail.dtype != block.dtype:
            # A dtype change mid-stream is a caller-side event (a source that
            # switched from complex64 to complex128, say). Carry the history
            # across it rather than silently zeroing it -- that reset put a
            # filter-length click into the output at the switch -- but refuse
            # to throw away an imaginary part.
            if np.iscomplexobj(self._tail) and not np.iscomplexobj(block):
                raise TypeError(
                    "StreamingFIR: stream changed from complex to real "
                    f"({self._tail.dtype} -> {block.dtype}); call reset() if "
                    "this is a new stream")
            self._tail = self._tail.astype(block.dtype)
        if block.size == 0:
            return block
        out = fir_apply(np.concatenate([self._tail, block]), self.taps)[m:]
        self._tail = _roll_tail(self._tail, block)
        return out


class StreamingIIR:
    """``iir_apply`` with the second-order sections' state carried across
    blocks. Output for a stream of blocks is identical to ``iir_apply`` on
    the concatenated stream (both start from rest)."""

    def __init__(self, sos: np.ndarray) -> None:
        from ..core.filters import _sos
        self.sos = _sos(sos)
        self._zi: np.ndarray | None = None

    def reset(self) -> None:
        """Forget the filter state, e.g. after a retune."""
        self._zi = None

    def __call__(self, block: np.ndarray) -> np.ndarray:
        from scipy.signal import sosfilt
        block = np.asarray(block)
        cplx = np.iscomplexobj(block)
        x = block.astype(np.complex128 if cplx else np.float64)
        if self._zi is None:
            self._zi = np.zeros((self.sos.shape[0], 2), dtype=x.dtype)
        elif cplx and not np.iscomplexobj(self._zi):
            self._zi = self._zi.astype(np.complex128)
        if x.size == 0:
            return x.astype(np.complex64 if cplx else np.float64)
        y, self._zi = sosfilt(self.sos, x, zi=self._zi)
        return y.astype(np.complex64) if cplx else y


class StreamingDecimator:
    """Keep every ``factor``-th sample, with the sampling phase carried.

    Plain ``block[::factor]`` restarts the phase at each block, so unless every
    block length is a multiple of ``factor`` the output has a different
    (and drifting) sample grid from ``whole[::factor]``. This remembers how
    many samples into the stride the last block ended. No filtering -- put a
    ``StreamingFIR`` (or use ``StreamingResampler``) in front of it.
    """

    def __init__(self, factor: int) -> None:
        self.factor = int(factor)
        if self.factor < 1:
            raise ValueError("factor must be >= 1")
        self._skip = 0           # samples to drop at the start of the next block

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._skip = 0

    def __call__(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block)
        if block.size <= self._skip:
            self._skip -= block.size
            return block[:0]
        out = block[self._skip::self.factor]
        # index (relative to this block) of the sample after the last kept one
        last_kept = self._skip + (len(out) - 1) * self.factor
        self._skip = last_kept + self.factor - block.size
        return out


class StreamingMixer:
    """``frequency_shift`` with a phase-continuous local oscillator.

    ``frequency_shift`` builds its LO from ``t = arange(n) / fs``, so every
    block starts the oscillator at phase 0 -- a phase step at every seam that
    smears energy across the band. This tracks the absolute sample index and
    continues the LO from where the previous block left it. Output matches
    ``frequency_shift`` on the whole record.
    """

    def __init__(self, sample_rate: float, shift_hz: float) -> None:
        self.shift_hz = float(shift_hz)
        self.sample_rate = positive("sample_rate", sample_rate)
        self._n0 = 0

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._n0 = 0

    def __call__(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.complex64)
        n = block.size
        if n == 0:
            return block
        # the phase is computed in float64 from the absolute sample index and
        # reduced modulo 2*pi before exp(), so precision does not degrade as
        # the stream gets long
        idx = np.arange(self._n0, self._n0 + n, dtype=np.float64)
        phase = 2.0 * np.pi * self.shift_hz * idx / self.sample_rate
        lo = np.exp(1j * np.mod(phase, 2.0 * np.pi)).astype(np.complex64)
        self._n0 += n
        return (block * lo).astype(np.complex64)


class StreamingFMDemod:
    """``fm_demod`` with the previous sample carried.

    The discriminator differences consecutive phases, so the first output of a
    block needs the last input of the block before it. The very first block
    has no predecessor and yields ``len(block) - 1`` samples; every later block
    yields ``len(block)``, so the concatenated stream equals ``fm_demod`` on the
    whole record (which is one shorter than its input).

    ``deviation_hz`` and ``sample_rate`` follow ``fm_demod``: both given scales
    to roughly normalized audio, otherwise raw radians/sample.
    """

    def __init__(
        self,
        sample_rate: float | None = None,
        deviation_hz: float | None = None,
    ) -> None:
        if (deviation_hz is None) != (sample_rate is None):
            raise ValueError(
                "StreamingFMDemod: pass BOTH deviation_hz and sample_rate (scaled "
                "output) or NEITHER (raw radians/sample)")
        if deviation_hz is not None:
            positive("deviation_hz", deviation_hz)
            positive("sample_rate", sample_rate)
        self.deviation_hz = deviation_hz
        self.sample_rate = sample_rate
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._prev = None

    def __call__(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.complex64)
        if block.size == 0:
            return np.zeros(0, dtype=np.float64)
        primed = block if self._prev is None else np.concatenate([self._prev, block])
        self._prev = block[-1:].copy()
        if primed.size < 2:
            return np.zeros(0, dtype=np.float64)
        if self.deviation_hz and self.sample_rate:
            return (instantaneous_frequency(primed, sample_rate=self.sample_rate)
                    / float(self.deviation_hz))
        return instantaneous_frequency(primed)


class StreamingResampler:
    """``resample_poly`` made block-continuous.

    ``resample_poly`` is zero-phase: it compensates the anti-alias filter's
    group delay, so an output sample depends on input both behind and AHEAD
    of it. A streaming version therefore needs history on both sides. Past
    context is carried from the previous block; future context is obtained by
    holding the newest samples back until the next block arrives, instead of
    letting the filter see zeros there. The price is ``latency_samples`` of
    input delay (a fraction of a millisecond at audio rates); the payoff is
    output identical to resampling the whole stream at once, apart from the
    held-back tail, which ``flush()`` emits when the stream ends.

    ``up``/``down`` are the output/input rates (any common factor is removed).
    """

    def __init__(
        self,
        up: int,
        down: int,
        half_len: int = 10,
        window: str = "hamming",
    ) -> None:
        up, down = int(up), int(down)
        if up < 1 or down < 1:
            raise ValueError("up and down must be >= 1")
        g = gcd(up, down)
        self.up, self.down = up // g, down // g
        self.half_len, self.window = half_len, window
        # resample_poly's filter spans ntaps samples at the UPSAMPLED rate;
        # that is `need` input samples. Round the context up to a whole number
        # of `down` so the output accounting is exact rather than drifting on
        # a rounding.
        if self.up == 1 and self.down == 1:
            self.hist = self.ahead = 0        # pass-through, no filter
        else:
            ntaps = len(_antialias_taps(self.up, self.down, half_len=half_len,
                                        window=window))
            need = (ntaps + self.up - 1) // self.up
            self.hist = ((need + self.down - 1) // self.down) * self.down
            self.ahead = self.hist
        self._buf: np.ndarray | None = None
        self._started = False

    @property
    def latency_samples(self) -> int:
        """Input samples held back for look-ahead (output lags by this much)."""
        return self.ahead

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._buf = None
        self._started = False

    def _emit(self, buf: np.ndarray, k: int) -> np.ndarray:
        chunk = buf[:self.hist + k + self.ahead]
        drop = self.hist * self.up // self.down
        keep = (self.hist + k) * self.up // self.down
        return resample_poly(chunk, self.up, self.down,
                             half_len=self.half_len, window=self.window)[drop:keep]

    def __call__(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block)
        if self.up == 1 and self.down == 1:
            return block
        if self._buf is None:
            # zeros as the history of a stream that has not started: the same
            # thing resample_poly's own startup transient sees
            self._buf = np.zeros(self.hist, dtype=block.dtype)
        if block.size == 0:
            return block[:0]
        buf = np.concatenate([self._buf, block])
        avail = buf.size - self.hist - self.ahead
        if avail < self.down:
            self._buf = buf
            return block[:0]
        k = (avail // self.down) * self.down
        out = self._emit(buf, k)
        self._buf = buf[k:]
        return out

    def flush(self) -> np.ndarray:
        """Emit the output for samples still held back for look-ahead.

        Pads the future with zeros, exactly as ``resample_poly`` does at the
        end of a whole record; call once when the stream ends.
        """
        if self._buf is None or self.up == 1 and self.down == 1:
            return np.zeros(0)
        buf = self._buf
        rem = buf.size - self.hist               # input not yet accounted for
        if rem <= 0:
            return buf[:0]
        pad = np.zeros(self.ahead, dtype=buf.dtype)
        full = np.concatenate([buf, pad])
        drop = self.hist * self.up // self.down
        n_out = int(np.ceil(rem * self.up / self.down))
        out = resample_poly(full, self.up, self.down,
                            half_len=self.half_len, window=self.window)[drop:drop + n_out]
        self._buf = buf[-self.hist:].copy()      # history only; nothing pending
        return out


class StreamingDeemphasis:
    """``deemphasis`` carried across blocks, exactly.

    The de-emphasis filter is a first-order IIR (see deemphasis_coefficients);
    its state is carried with scipy's ``lfilter`` ``zi``/``zf`` mechanism, so
    the streamed output is identical to the whole-record one rather than
    close to it, with no warm-up region to discard.
    """

    def __init__(self, sample_rate: float, tau_us: float = 75.0) -> None:
        from sdr_dsp.core.demod.analog import deemphasis_coefficients
        self.sample_rate = float(sample_rate)
        self.tau_us = float(tau_us)
        self._b, self._a = deemphasis_coefficients(self.sample_rate, self.tau_us)
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1)

    def reset(self) -> None:
        """Forget all carried history, e.g. after a retune or a stream restart."""
        self._zi = np.zeros_like(self._zi)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        if np.iscomplexobj(block):
            raise TypeError("StreamingDeemphasis expects real audio (the output "
                            "of a demodulator), got complex input")
        block = np.asarray(block, dtype=np.float64)
        if block.size == 0:
            return block
        out, self._zi = lfilter(self._b, self._a, block, zi=self._zi)
        return out



class StreamingPSD:
    """``psd`` over a live stream: one averaged spectrum per ``avg`` frames.

    Feed blocks of any size; the stage buffers them and computes ``psd()`` of
    every complete run of ``avg * nfft`` samples (the math is ``core.psd``
    itself, not a copy, so the numbers are the ones ``psd()`` gives on the
    same samples -- to the bit). A call returns the NEWEST spectrum completed
    by that block, or None if none completed; every spectrum the call
    completed is in ``.last_batch`` (usually zero or one entry; several when a
    block is larger than ``avg * nfft``). A display wants the return value; an
    analysis that must see every spectrum reads ``last_batch``. The buffer
    never holds more than ``avg * nfft - 1`` samples between calls. (A first
    version computed at most one spectrum per call, so a stream delivering
    64k-sample blocks to a 1024-point stage buffered ~63k samples per call
    without bound.)

    nfft, window, scaling: as for ``psd``; scaling defaults to "dbfs" because
      a display is the usual consumer (see ``psd`` for the two scales).
    avg: frames per emitted spectrum (Welch averaging depth). 1 = every frame.
    sample_rate, center_freq: for the frequency axis. With sample_rate None the
      axis is in cycles/sample and only "dbfs" scaling is allowed ("density"
      needs the rate).

    ``frames_emitted`` counts every spectrum ever computed.
    ``retune(center_freq)`` relabels ``.freqs`` and keeps the buffered
    samples, for a DISPLAY retune where the samples this stage sees have not
    changed (the mixer sits downstream of the spectrum tap, say) or where a
    one-frame blend across the seam is acceptable; pass ``drop_buffer=True``
    (or call ``reset()``) when the RF centre actually moved, so a spectrum
    never straddles two centre frequencies.
    """

    def __init__(
        self,
        nfft: int = 1024,
        avg: int = 1,
        window: str | np.ndarray | None = "hann",
        scaling: str = "dbfs",
        sample_rate: float | None = None,
        center_freq: float = 0.0,
    ) -> None:
        if int(avg) < 1:
            raise ValueError(f"avg must be >= 1, got {avg!r}")
        if sample_rate is None and scaling == "density":
            raise ValueError("StreamingPSD: 'density' scaling needs sample_rate")
        self.nfft = int(nfft)
        self.avg = int(avg)
        self.window = window
        self.scaling = scaling
        self.sample_rate = None if sample_rate is None else float(sample_rate)
        self.center_freq = float(center_freq)
        self._fs = 1.0 if self.sample_rate is None else self.sample_rate
        self.frames_emitted = 0
        self.last_batch: list[np.ndarray] = []
        self._buf = np.zeros(0, dtype=np.complex64)
        # the axis never changes, so compute it once via psd on a dummy frame
        self.freqs, _ = psd(np.zeros(self.nfft, dtype=np.complex64), self._fs,
                            nfft=self.nfft, window=window,
                            center_freq=self.center_freq, scaling=scaling)

    def reset(self) -> None:
        """Drop buffered samples (e.g. after an RF retune). Keeps the axis/config."""
        self._buf = np.zeros(0, dtype=np.complex64)

    def retune(self, center_freq: float, drop_buffer: bool = False) -> None:
        """Move the frequency axis to a new centre; optionally drop the buffer.

        The axis is a pure relabel (same bins, same spacing), so the buffered
        samples carry over and the next spectrum is still a full ``avg``-frame
        average. Set drop_buffer=True when the samples arriving from now on
        are from a different RF centre than the ones already buffered.
        """
        self.center_freq = float(center_freq)
        self.freqs, _ = psd(np.zeros(self.nfft, dtype=np.complex64), self._fs,
                            nfft=self.nfft, window=self.window,
                            center_freq=self.center_freq, scaling=self.scaling)
        if drop_buffer:
            self.reset()

    def __call__(self, block: np.ndarray) -> np.ndarray | None:
        block = np.asarray(block, dtype=np.complex64)
        if block.size:
            self._buf = np.concatenate([self._buf, block])
        need = self.avg * self.nfft
        batch: list[np.ndarray] = []
        while self._buf.size >= need:
            chunk, self._buf = self._buf[:need], self._buf[need:]
            _, spectrum_db = psd(chunk, self._fs, nfft=self.nfft,
                                 window=self.window,
                                 center_freq=self.center_freq,
                                 scaling=self.scaling)
            batch.append(spectrum_db)
        self.frames_emitted += len(batch)
        self.last_batch = batch
        return batch[-1] if batch else None
