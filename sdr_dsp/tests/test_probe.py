"""sdr_dsp.sources.probe: probes must go through a file, and prove it.

Why: a capture streamed through a stdout pipe can drop samples at high
rates, which corrupts every phase-based measurement while leaving power
statistics looking healthy (full story in the module docstring). These
tests pin the file contract: what the radio wrote to disk is exactly, to
the int8 grid, what the probe hands to the measurement -- no pipe, no
resampling, no silent truncation -- and the temp file never outlives the
probe. They also pin that the module is device-agnostic (any
``capture_to_file`` callable, any gain names, any file format) and that the
HackRF version in examples/hackrf_probe.py maps onto hackrfpy's call.
"""

import glob

import numpy as np
import pytest

from sdr_dsp.sources.probe import load_ci8, make_prober, probe_capture
from sdr_dsp.sources.probe import dedup_warnings
import io
from contextlib import redirect_stdout
import logging


def _write_ci8(path, n, rng):
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.2
    i8 = np.empty(2 * n, dtype=np.int8)
    i8[0::2] = np.clip(np.round(iq.real * 128), -128, 127).astype(np.int8)
    i8[1::2] = np.clip(np.round(iq.imag * 128), -128, 127).astype(np.int8)
    i8.tofile(path)
    return ((i8[0::2].astype(np.float32) + 1j * i8[1::2].astype(np.float32))
            / 128.0).astype(np.complex64)


class FileRadio:
    """Any radio, as the library sees it: a capture_to_file callable that
    records what it was asked for."""

    def __init__(self, seed=0):
        self.calls = []
        self._rng = np.random.default_rng(seed)
        self.last_iq = None

    def __call__(self, path, sample_rate, center_freq, num_samples, **settings):
        self.calls.append(dict(path=path, rate=sample_rate, freq=center_freq,
                               n=num_samples, settings=settings))
        self.last_iq = _write_ci8(path, int(num_samples), self._rng)


class HackRFLike:
    """Speaks hackrfpy's h.capture contract (frequency first, keyword-only
    gains, sigmf flag); what examples/hackrf_probe.py adapts."""

    def __init__(self, seed=0):
        self.calls = []
        self._rng = np.random.default_rng(seed)
        self.last_iq = None

    def capture(self, freq, sample_rate, *, num_samples=None, out=None,
                lna=16, vga=20, amp=False, sigmf=True, **k):
        self.calls.append(dict(freq=freq, rate=sample_rate, n=num_samples,
                               out=out, lna=lna, vga=vga, amp=amp, sigmf=sigmf))
        self.last_iq = _write_ci8(out, int(num_samples), self._rng)


def test_probe_round_trips_the_file_exactly(tmp_path):
    radio = FileRadio()
    iq = probe_capture(radio, 2e6, 98.5e6, 5000, tmp_dir=tmp_path)
    assert iq.dtype == np.complex64 and len(iq) == 5000
    np.testing.assert_array_equal(iq, radio.last_iq)
    call = radio.calls[0]
    assert (call["rate"], call["freq"], call["n"]) == (2e6, 98.5e6, 5000)


def test_settings_pass_through_under_the_radios_own_names(tmp_path):
    """Nothing in the library knows what a gain is called: HackRF-style and
    single-knob settings both arrive as the keywords they were given."""
    radio = FileRadio()
    probe_capture(radio, 2e6, 98.5e6, 100, tmp_dir=tmp_path, lna=24, vga=8, amp=True)
    probe_capture(radio, 2e6, 98.5e6, 100, tmp_dir=tmp_path, gain=32.8)
    assert radio.calls[0]["settings"] == {"lna": 24, "vga": 8, "amp": True}
    assert radio.calls[1]["settings"] == {"gain": 32.8}


def test_loader_and_suffix_are_the_callers_choice(tmp_path):
    """A radio that writes unsigned 8-bit (RTL-SDR) brings its own loader."""
    def capture_cu8(path, sample_rate, center_freq, num_samples, **_):
        assert path.endswith(".cu8")
        np.full(2 * num_samples, 255, dtype=np.uint8).tofile(path)

    def load_cu8(path, max_samples):
        raw = np.fromfile(path, dtype=np.uint8, count=2 * max_samples)
        return ((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)).astype(np.complex64) / 127.5

    iq = probe_capture(capture_cu8, 2.4e6, 100e6, 64, tmp_dir=tmp_path,
                       loader=load_cu8, suffix=".cu8")
    assert len(iq) == 64 and np.allclose(iq, 1 + 1j)


def test_probe_cleans_up_its_temp_file(tmp_path):
    probe_capture(FileRadio(), 2e6, 98.5e6, 1000, tmp_dir=tmp_path)
    assert glob.glob(str(tmp_path / "*")) == [], "temp capture left behind"


def test_probe_cleans_up_even_when_capture_fails(tmp_path):
    def broken(path, sample_rate, center_freq, num_samples, **_):
        raise RuntimeError("device busy")

    with pytest.raises(RuntimeError, match="device busy"):
        probe_capture(broken, 2e6, 98.5e6, 1000, tmp_dir=tmp_path)
    assert glob.glob(str(tmp_path / "*")) == []


def test_make_prober_feeds_the_generic_gain_search(tmp_path):
    """make_prober returns probe(settings_dict), the search_gain_model
    signature, and the dict's entries reach the radio as keywords."""
    from sdr_dsp.core import rtlsdr_gain_model, search_gain_model
    radio = FileRadio()
    probe = make_prober(radio, 2e6, 103.7e6, 4096, tmp_dir=tmp_path)
    iq = probe({"gain": 12.5})
    assert len(iq) == 4096
    assert radio.calls[0]["freq"] == 103.7e6 and radio.calls[0]["settings"] == {"gain": 12.5}
    result = search_gain_model(probe, rtlsdr_gain_model())
    assert set(result["settings"]) == {"gain"}
    assert all(set(c["settings"]) == {"gain"} for c in radio.calls)


def test_load_ci8_handles_odd_trailing_byte(tmp_path):
    p = tmp_path / "odd.iq"
    np.array([64, -64, 32, -32, 127], dtype=np.int8).tofile(p)   # 2.5 pairs
    iq = load_ci8(p)
    assert len(iq) == 2, "a split I/Q pair must be dropped, not misaligned"
    assert iq[0] == np.complex64(0.5 - 0.5j)


# ---------------------------------------------------------------------------
# the HackRF version (examples/hackrf_probe.py)
# ---------------------------------------------------------------------------
def test_hackrf_probe_maps_onto_hackrfpys_capture(tmp_path):
    from hackrf_probe import hackrf_probe_capture
    h = HackRFLike()
    iq = hackrf_probe_capture(h, 2e6, 98.5e6, 5000, lna=24, vga=8, amp=True,
                              tmp_dir=tmp_path)
    np.testing.assert_array_equal(iq, h.last_iq)
    call = h.calls[0]
    # library order in (sample_rate, center_freq); hackrfpy order out (freq, rate)
    assert (call["freq"], call["rate"], call["n"]) == (98.5e6, 2e6, 5000)
    assert (call["lna"], call["vga"], call["amp"]) == (24, 8, True)
    assert call["sigmf"] is False, "probe files don't need sidecars"
    assert glob.glob(str(tmp_path / "*")) == []


def test_tools_copy_behaves_like_the_example(tmp_path):
    """tools/_hackrf.py and examples/hackrf_probe.py must not drift apart."""
    import _hackrf
    import hackrf_probe
    a, b = HackRFLike(seed=3), HackRFLike(seed=3)
    x = hackrf_probe.hackrf_probe_capture(a, 2e6, 98.5e6, 500, lna=8, vga=30, tmp_dir=tmp_path)
    y = _hackrf.hackrf_probe_capture(b, 2e6, 98.5e6, 500, lna=8, vga=30, tmp_dir=tmp_path)
    np.testing.assert_array_equal(x, y)
    strip = lambda c: {k: v for k, v in c.items() if k != "out"}   # noqa: E731
    assert strip(a.calls[0]) == strip(b.calls[0])
    assert _hackrf.HACKRF_LOGGERS == hackrf_probe.HACKRF_LOGGERS


def test_make_hackrf_prober_has_the_search_gain_signature(tmp_path):
    from hackrf_probe import make_hackrf_prober
    h = HackRFLike()
    probe = make_hackrf_prober(h, 2e6, 103.7e6, 4096, tmp_dir=tmp_path)
    iq = probe(32, 20, False)                    # search_gain's probe(lna, vga, amp)
    assert len(iq) == 4096
    assert h.calls[0]["freq"] == 103.7e6
    assert (h.calls[0]["lna"], h.calls[0]["vga"]) == (32, 20)


@pytest.mark.parametrize("module", ["hackrf_probe", "_hackrf"])
def test_hackrf_adapter_call_binds_to_the_installed_hackrfpy(module, tmp_path):
    """The adapter is written against hackrfpy's HackRF.capture; check the
    call it makes against the real signature, without a board. There are two
    copies -- examples/hackrf_probe.py and the tools' own tools/_hackrf.py --
    and both are checked."""
    import importlib
    import inspect
    hackrfpy = pytest.importorskip("hackrfpy", reason="dev group installs hackrfpy")
    hackrf_capture_to_file = importlib.import_module(module).hackrf_capture_to_file

    class Recorder:
        def capture(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    rec = Recorder()
    hackrf_capture_to_file(rec)(str(tmp_path / "p.iq"), 2e6, 98.5e6, 1000,
                                lna=24, vga=8, amp=True)
    bound = inspect.signature(hackrfpy.HackRF.capture).bind(None, *rec.args, **rec.kwargs)
    assert bound.arguments["freq"] == 98.5e6 and bound.arguments["sample_rate"] == 2e6
    assert bound.arguments["sigmf"] is False and bound.arguments["num_samples"] == 1000


# ---------------------------------------------------------------------------
# 3. warning dedupe
# ---------------------------------------------------------------------------
def test_repeated_bang_warnings_collapse_to_one():
    buf = io.StringIO()
    with redirect_stdout(buf):
        for _ in range(16):
            with dedup_warnings(("hackrfpy",)):
                print("[!] sample_rate=2e+06 is below the recommended 8e+06")
                print("    probe lna=8 -> 70 counts")
    text = buf.getvalue()
    assert text.count("[!]") == 1
    assert text.count("probe lna=8") == 16


def test_distinct_warnings_each_shown_once():
    buf = io.StringIO()
    with redirect_stdout(buf):
        with dedup_warnings(("hackrfpy",)):
            print("[!] warning A")
            print("[!] warning B")
            print("[!] warning A")
    text = buf.getvalue()
    assert text.count("warning A") == 1
    assert text.count("warning B") == 1


def test_non_bang_lines_never_filtered():
    """Only [!]-prefixed lines dedupe; identical normal lines all pass."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        with dedup_warnings(("hackrfpy",)):
            print("same line")
            print("same line")
    assert buf.getvalue().count("same line") == 2


def test_logging_warnings_dedupe_through_bound_handler():
    """The real path: hackrfpy warns via logging, not a direct print.

    A StreamHandler bound to the true stderr (what any logging.basicConfig or
    hackrfpy's own setup installs) bypasses redirect_stderr entirely, so the
    stream wrapper alone let the same warning print once per probe. The
    logging-layer filter must collapse it to one across many probes.
    """
    log = logging.getLogger("hackrfpy")
    sink = io.StringIO()
    handler = logging.StreamHandler(sink)  # bound to sink now, before redirect
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    prev_propagate = log.propagate
    prev_level = log.level
    log.propagate = False
    log.setLevel(logging.INFO)  # let INFO through the level gate so the
    #                             filter's level scoping is what's under test
    try:
        for _ in range(16):  # ~one probe each
            with dedup_warnings(("hackrfpy",)):
                log.warning("[!] sample_rate=2e+06 is below the recommended 8e+06")
                log.info("probe lna=8 -> 70 counts")  # INFO must NOT dedupe
    finally:
        log.removeHandler(handler)
        log.propagate = prev_propagate
        log.setLevel(prev_level)
    text = sink.getvalue()
    assert text.count("[!]") == 1, "warning should collapse to one across probes"
    assert text.count("probe lna=8") == 16, "INFO progress must not be filtered"


def test_dedup_filter_removed_after_context():
    """dedup_warnings must not leave its filter attached to the logger."""
    log = logging.getLogger("hackrfpy")
    before = list(log.filters)
    with dedup_warnings(("hackrfpy",)):
        pass
    assert list(log.filters) == before
