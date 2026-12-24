"""Probe captures that go through a FILE, never a pipe. OUR code.

A probe is a short capture taken to MEASURE something -- a gain search, a
station survey, a health check -- rather than to keep. This module captures
probes the reliable way: the radio's own tool writes straight to a temporary
file, the file is loaded, the file is deleted.

Device-agnostic by construction. Nothing here imports or names a radio
library. You describe your radio with one callable,

    capture_to_file(path, sample_rate, center_freq, num_samples, **settings)

which must write ``num_samples`` of raw IQ at that rate and frequency to
``path`` and return when the file is complete. ``settings`` is whatever your
radio calls its gain controls (``lna=24, vga=8, amp=True`` on a HackRF,
``gain=32.8`` on an RTL-SDR); they are passed through untouched. The file is
read with ``loader`` (default ``load_ci8``: interleaved int8, the HackRF and
many other tools' native format -- pass your own for cu8, ci16, ...).

    iq = probe_capture(capture_to_file, 2e6, 98.5e6, 100_000, gain=32.8)

    probe = make_prober(capture_to_file, 2e6, 98.5e6, 100_000)
    result = search_gain_model(probe, rtlsdr_gain_model(), quality=...)

``examples/hackrf_probe.py`` is the HackRF One version: the three-line
``capture_to_file`` for hackrfpy, plus ``hackrf_probe_capture`` and
``make_hackrf_prober`` with the familiar ``lna, vga, amp`` signature.

Why a file -- the short version of a real debugging session. A file depends
on nothing but the tool writing bytes to disk; a stream from a tool's stdout
also depends on how that tool and the OS treat its stdout, and on the Python
reader keeping up. On Windows, hackrf_transfer's `-r -` output went through
the C runtime's text mode, which writes every 0x0A byte as 0x0D 0x0A; each
inserted byte swaps I and Q for everything after it. FM lives in phase, so
the demodulated noise floor rose ~15-20 dB and the 19 kHz stereo pilot
drowned, while counts, tuning and the power spectrum all still looked
healthy. (It was first blamed on dropped samples; hackrfpy 1.3.0 found the
real cause and repairs the stream.) Measured on Windows with a HackRF One,
same board, antenna, station and gain, minutes apart:

    pipe capture:            channel  +7.2 dB   pilot  +1.4 dB
    capture to file:         channel +17.5 dB   pilot +19.4 dB
    reference file (by ear): channel +20.6 dB   pilot +26.5 dB

So every probe that feeds a measurement is captured the way a trusted
recording is made: written straight to disk and loaded afterwards. That stays
the rule even with the repair in place: it holds for any radio's tool, and a
file's length can be checked against what was asked for.

``dedup_warnings`` is the companion for probe loops: a gain search takes ~16
probes, and a capture tool that prints the same notice on each one buries
the results.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TextIO

import numpy as np

# Warning lines already printed once this process. A gain search makes ~16
# probes, and an identical "[!] sample_rate=... below the recommended..." line
# on every one of them buries the actual probe results (a real preflight
# printed it 50+ times). First occurrence passes through; repeats are
# dropped. Only lines starting with the warning prefix are ever filtered --
# everything else streams through untouched.
_seen_warnings: set = set()


class _DedupWarnings(io.TextIOBase):
    def __init__(self, real: TextIO, prefix: str) -> None:
        self._real = real
        self._prefix = prefix
        self._buf = ""

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.startswith(self._prefix):
                if line in _seen_warnings:
                    continue
                _seen_warnings.add(line)
            self._real.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        if self._buf:
            self._real.write(self._buf)
            self._buf = ""
        self._real.flush()


class _WarnDedupFilter(logging.Filter):
    """Drop repeated WARNING+ records from a logger, once per process.

    Attached to the named loggers by ``dedup_warnings``. Runs at record-
    dispatch time, before handlers, so it collapses duplicates regardless of
    how the record eventually reaches stderr. Keeps its own memory (separate
    from the stream wrapper's ``_seen_warnings``) so the first, legitimate
    occurrence is never mistaken for a repeat by the other layer.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seen: set = set()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return True  # leave INFO/progress chatter untouched
        msg = record.getMessage()
        if msg in self._seen:
            return False
        self._seen.add(msg)
        return True


# one filter per logger name, kept for the life of the process so "already
# shown" is remembered from one probe to the next
_logger_filters: dict[str, _WarnDedupFilter] = {}


@contextlib.contextmanager
def dedup_warnings(loggers: Iterable[str] = (), prefix: str = "[!]") -> Iterator[None]:
    """Suppress repeated warning lines for the duration of the block.

    Warnings reach the console two different ways, so this collapses both:

    * Lines written straight to stdout/stderr that start with ``prefix``
      (``"[!]"`` by default) are shown the first time and dropped after
      that. Every other line passes through untouched.
    * For each logger named in ``loggers`` (the capture library's logger,
      e.g. ``("hackrfpy",)``), repeated WARNING-or-higher records are dropped
      *before they reach any handler*. A stream redirect alone cannot do
      this: once anything installs a handler bound to the real ``sys.stderr``
      (a plain ``logging.basicConfig`` is enough), the redirect no longer
      sees the record. INFO progress messages on the same logger, which
      legitimately repeat per probe, are left alone.

    "Repeated" is remembered for the life of the process, so a notice shown
    during one probe is not shown again during the next.
    """
    if isinstance(loggers, str):
        loggers = (loggers,)
    out, err = _DedupWarnings(sys.stdout, prefix), _DedupWarnings(sys.stderr, prefix)
    attached = []
    for name in loggers:
        flt = _logger_filters.setdefault(name, _WarnDedupFilter())
        logging.getLogger(name).addFilter(flt)
        attached.append((name, flt))
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            yield
        finally:
            out.flush()
            err.flush()
            for name, flt in attached:
                logging.getLogger(name).removeFilter(flt)


def load_ci8(path: str | os.PathLike[str], max_samples: int | None = None) -> np.ndarray:
    """Load an interleaved ci8 IQ file as complex64 normalized by 128.

    A trailing odd byte (half an I/Q pair) is dropped. This is the default
    ``loader`` for ``probe_capture``; a loader for another format has the
    same signature, ``loader(path, max_samples) -> complex64 array``.
    """
    count = -1 if max_samples is None else 2 * int(max_samples)
    raw = np.fromfile(path, dtype=np.int8, count=count)
    n = raw.size - (raw.size % 2)
    return ((raw[0:n:2].astype(np.float32)
             + 1j * raw[1:n:2].astype(np.float32)) / 128.0)


def probe_capture(
    capture_to_file: Callable[..., Any],
    sample_rate: float,
    center_freq: float,
    num_samples: int,
    *,
    tmp_dir: str | os.PathLike[str] | None = None,
    loader: Callable[..., np.ndarray] = load_ci8,
    suffix: str = ".iq",
    quiet_loggers: Iterable[str] = (),
    **settings: Any,
) -> np.ndarray:
    """Capture num_samples of IQ via a temporary FILE and return complex64.

    capture_to_file: your radio, as a callable
        ``capture_to_file(path, sample_rate, center_freq, num_samples,
        **settings)`` that writes the raw capture to ``path`` and returns
        once the file is complete (see the module docstring).
    sample_rate, center_freq, num_samples: what to capture.
    tmp_dir:  where the temporary file goes (default: the system temp dir).
    loader:   ``loader(path, max_samples) -> complex64`` for the file format
              your radio writes. Default ``load_ci8``.
    suffix:   file extension for the temporary file, for tools that care.
    quiet_loggers: logger names whose repeated warnings to collapse while
              capturing (see ``dedup_warnings``).
    **settings: gain and any other per-capture settings, passed through to
              ``capture_to_file`` by keyword.

    Slightly slower per probe than reading a pipe (a file lands on disk and
    is deleted), and worth it: the samples are the ones a recording made the
    same way would hold. The temporary file is removed even if the capture
    raises.
    """
    num_samples = int(num_samples)
    fd, path = tempfile.mkstemp(suffix=suffix, dir=tmp_dir)
    os.close(fd)
    try:
        with dedup_warnings(quiet_loggers):
            capture_to_file(path, sample_rate, center_freq, num_samples, **settings)
        return loader(path, num_samples)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def make_prober(
    capture_to_file: Callable[..., Any],
    sample_rate: float,
    center_freq: float,
    num_samples: int,
    **probe_kwargs: Any,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """A ``probe(settings) -> iq`` callable for ``search_gain_model``, bound to
    one rate and frequency, capturing via the file path.

    ``settings`` is the ``{stage name: value}`` dict the gain search proposes;
    its entries reach ``capture_to_file`` as keyword arguments, so the stage
    names in your ``GainModel`` must be the keyword names your radio's
    capture takes. ``probe_kwargs`` (tmp_dir, loader, suffix, quiet_loggers)
    go to ``probe_capture``.
    """
    def probe(settings: dict[str, Any]) -> np.ndarray:
        return probe_capture(capture_to_file, sample_rate, center_freq, num_samples,
                             **probe_kwargs, **settings)
    return probe
