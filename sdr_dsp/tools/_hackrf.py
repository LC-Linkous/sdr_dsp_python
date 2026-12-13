"""HackRF One probe captures for the collection tools.

The tools' own copy of the hackrfpy adapter, so each tool depends only on
sdr_dsp and hackrfpy and can import this as a sibling module (no sys.path
setup, no dependency on examples/). The device-agnostic part -- capture to a
temporary file instead of a pipe, and why -- is sdr_dsp.sources.probe.
examples/hackrf_probe.py is the commented version of the same adapter for
people writing their own; if hackrfpy's ``capture`` signature changes, change
both (tests/test_probe.py checks each against the installed hackrfpy).
"""

from __future__ import annotations

from sdr_dsp.sources.probe import probe_capture

HACKRF_LOGGERS = ("hackrfpy",)       # whose repeated warnings to collapse


def hackrf_capture_to_file(h):
    """The ``capture_to_file`` callable sdr_dsp.sources.probe expects, for a
    hackrfpy ``HackRF`` handle (ci8 to ``path``, no SigMF sidecar)."""
    def capture_to_file(path, sample_rate, center_freq, num_samples, **gains):
        h.capture(center_freq, sample_rate, num_samples=num_samples, out=path,
                  sigmf=False, **gains)
    return capture_to_file


def hackrf_probe_capture(h, sample_rate, center_freq, num_samples, *,
                         lna=16, vga=20, amp=False, tmp_dir=None):
    """Capture num_samples from a HackRF via the file path; returns complex64."""
    return probe_capture(hackrf_capture_to_file(h), sample_rate, center_freq,
                         num_samples, tmp_dir=tmp_dir,
                         quiet_loggers=HACKRF_LOGGERS,
                         lna=lna, vga=vga, amp=amp)
