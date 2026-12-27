"""sdr_dsp: a personal, fully-functional DSP library for SDR IQ.

The radio DSP is the library's own code; scipy designs filter taps and numpy
provides the FFT. The core operates on complex64 arrays and knows nothing about
where they came from: IQ arrives through a source that satisfies the IQSource
protocol (ArraySource / FileSource ship here; device sources live in your own
application code) and analysis comes back out. The library provides the hooks;
you provide the hardware.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import core as core  # noqa: F401  (importable attribute; not in __all__)
from .core import (
    to_db, from_db, normalize, DB_EPSILON, DemodResult,
    instantaneous_phase, instantaneous_frequency,
    fsk_demod, ssb_demod, bpsk_demod,
    dsb_sc_demod, cw_decode, nask_slice, fsk_demod_nlevel,
    fm_stereo_decode,
    dbpsk_demod, dqpsk_demod, qpsk_demod, psk8_demod,
    qam16_demod, dsss_despread, fhss_detect_hops,
    correlate, convolve,
    design_lowpass, design_bandpass, design_highpass,
    fir_apply, fir_apply_centered,
    resample_poly, decimate, interpolate,
    psd, spectrogram,
    frequency_shift, tune_to_baseband, remove_dc,
    power_dbfs, power_dbm, Calibration, compute_cal_offset, agc, AGC, channelize,
    channelize_bank, snr_db, occupied_bandwidth, find_bursts, estimate_cfo,
    estimate_fm_cfo, correct_fm_cfo,
    fm_demod, am_demod, ook_envelope, ook_slice,
    edges, estimate_symbol_rate, slice_to_symbols, sample_symbols, deemphasis,
    build_frame, find_frames, crc16,
    apply_channel, add_noise, add_cfo, add_delay,
    fm_modulate, am_modulate, ssb_modulate, cw_encode,
    ook_modulate, fsk_modulate, bpsk_modulate, qpsk_modulate,
    rrc_taps, upsample, pulse_shape,
    matched_filter, detect_peak,
    carrier_recovery, symbol_sync, LoopDiagnostics,
    design_bandstop, design_iir, iir_apply, iir_apply_zero_phase, notch,
    frequency_response, FrequencyResponse, resample_fractional, cic_decimate, correct_iq_imbalance,
    bit_error_rate, BERResult, ber_theory, squelch, SquelchResult,
    manchester_encode, manchester_decode, ManchesterResult, differential_encode,
    differential_decode,
    hamming74_encode, hamming74_decode, FECResult, conv_encode, viterbi_decode,
    lfsr_sequence, whiten, scramble, descramble, lms_equalize,
    cma_equalize, EqualizerResult, pll, PLLResult, psk8_modulate,
    qam16_modulate, dbpsk_modulate, dqpsk_modulate, nask_modulate, fsk_modulate_nlevel,
    gfsk_modulate, msk_modulate, gaussian_taps,
)
from .sources import IQSource, ArraySource, FileSource

# Resolved from the installed package metadata (pyproject.toml is the single
# source of truth), with a fallback for an uninstalled checkout. A hard-coded
# string here had drifted to 0.1.0 while pyproject said 0.2.0.
try:
    from importlib.metadata import version as _pkg_version, PackageNotFoundError
    try:
        __version__ = _pkg_version("sdr_dsp")
    except PackageNotFoundError:          # pragma: no cover - uninstalled tree
        __version__ = "0.0.0+unknown"
    del _pkg_version, PackageNotFoundError
except ImportError:                       # pragma: no cover
    __version__ = "0.0.0+unknown"

# io, sinks, stream, link and Pipeline are imported LAZILY (PEP 562) so that importing
# the package -- or a submodule like `from sdr_dsp.core import demod` -- never
# force-loads them during package initialization. Eagerly importing them here
# created an import-ordering cycle on some platforms (the package was still
# partially initialized when `stream` was pulled in). Lazy access keeps
# `sdr_dsp.io`, `sdr_dsp.sinks`, `sdr_dsp.stream`, `sdr_dsp.link`, and `sdr_dsp.Pipeline` working
# identically while removing the fragility.
# Type checkers do not run __getattr__, so without this they would see
# `sdr_dsp.Pipeline` as Any; the block is never executed at runtime.
if TYPE_CHECKING:
    from . import io as io, link as link, sinks as sinks, stream as stream
    from .stream import Pipeline as Pipeline


def __getattr__(name: str) -> Any:
    if name in ("io", "sinks", "stream", "link"):
        import importlib
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name == "Pipeline":
        from .stream import Pipeline
        globals()["Pipeline"] = Pipeline
        return Pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Submodules are NOT in __all__: `from sdr_dsp import *` must not shadow the
# standard library's `io` (it did). They remain importable as attributes and
# as `import sdr_dsp.io`; `Pipeline` is the one lazily-loaded name kept here
# because it is a class, not a module.
__all__ = [
    "Pipeline",
    "design_bandstop", "design_iir", "iir_apply", "iir_apply_zero_phase", "notch",
    "frequency_response", "FrequencyResponse", "resample_fractional", "cic_decimate",
    "correct_iq_imbalance", "bit_error_rate", "BERResult", "ber_theory", "squelch",
    "SquelchResult", "manchester_encode", "manchester_decode", "ManchesterResult",
    "differential_encode", "differential_decode", "hamming74_encode", "hamming74_decode",
    "FECResult", "conv_encode", "viterbi_decode", "lfsr_sequence", "whiten", "scramble",
    "descramble", "lms_equalize", "cma_equalize", "EqualizerResult", "pll", "PLLResult",
    "psk8_modulate", "qam16_modulate", "dbpsk_modulate", "dqpsk_modulate", "nask_modulate",
    "fsk_modulate_nlevel", "gfsk_modulate", "msk_modulate", "gaussian_taps",
    "IQSource", "ArraySource", "FileSource",
    "design_lowpass", "design_bandpass", "design_highpass",
    "fir_apply", "fir_apply_centered",
    "to_db", "from_db", "normalize", "DB_EPSILON",
    "instantaneous_phase", "instantaneous_frequency",
    "fsk_demod", "ssb_demod", "bpsk_demod",
    "dsb_sc_demod", "cw_decode", "nask_slice", "fsk_demod_nlevel",
    "fm_stereo_decode",
    "dbpsk_demod", "dqpsk_demod", "qpsk_demod", "psk8_demod",
    "qam16_demod", "dsss_despread", "fhss_detect_hops", "DemodResult",
    "correlate", "convolve",
    "resample_poly", "decimate", "interpolate",
    "psd", "spectrogram",
    "frequency_shift", "tune_to_baseband", "remove_dc",
    "power_dbfs", "power_dbm", "Calibration", "compute_cal_offset", "agc", "AGC",
    "channelize", "channelize_bank", "snr_db", "occupied_bandwidth",
    "find_bursts", "estimate_cfo",
    "estimate_fm_cfo", "correct_fm_cfo",
    "fm_demod", "am_demod", "ook_envelope", "ook_slice",
    "edges", "estimate_symbol_rate", "slice_to_symbols", "sample_symbols", "deemphasis",
    "build_frame", "find_frames", "crc16",
    "apply_channel", "add_noise", "add_cfo", "add_delay",
    "fm_modulate", "am_modulate", "ssb_modulate", "cw_encode",
    "ook_modulate", "fsk_modulate", "bpsk_modulate", "qpsk_modulate",
    "rrc_taps", "upsample", "pulse_shape",
    "matched_filter", "detect_peak",
    "carrier_recovery", "symbol_sync", "LoopDiagnostics",
]
